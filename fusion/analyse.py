"""One participant, two runs. Exploratory maps in the test T1 physical frame."""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy import stats
from scipy.spatial.transform import Rotation

from .fetch import fetch

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
root = Path("cache")
out = Path("results")
tasks = ["Finger", "Foot", "Lips"]
visits = ["test", "retest"]
LPS = np.diag([-1, -1, 1, 1])


def read(visit, suffix, subject="sub-01"):
    im = nib.load(root / f"{subject}_ses-{visit}_{suffix}.nii.gz")
    if im.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Expected millimetres")
    return im.get_fdata(dtype="f"), im.affine


def warp(x, a, b, shape, order=1):
    return ndi.affine_transform(
        x, np.linalg.inv(a) @ b, output_shape=shape, order=order
    )


def rigid(p, center):
    m = np.eye(4)
    r = Rotation.from_rotvec(p[3:]).as_matrix()
    m[:3, :3] = r
    m[:3, 3] = center - r @ center + p[:3]
    return m


def realign(data, a):
    # Iteratively linearise against a fixed smoothed within-run reference.
    mid = np.median(data[..., 4:24], axis=3)
    ref = ndi.gaussian_filter(mid, 0.75)
    idx = np.argwhere(ndi.binary_dilation(ref > 400, iterations=1))
    idx = idx[::3].T
    xyz = (a[:3, :3] @ idx + a[:3, 3, None]).T
    center = xyz.mean(0)
    g = np.stack([z[tuple(idx)] for z in np.gradient(ref)], 1) @ np.linalg.inv(
        a[:3, :3]
    )
    J = np.c_[g, np.cross(xyz - center, g)]
    pinv = np.linalg.pinv(J)
    ia = np.linalg.inv(a)
    output = np.empty_like(data)
    params = []
    for i, frame in enumerate(np.moveaxis(data, -1, 0)):
        sm = ndi.gaussian_filter(frame, 0.75)
        p = np.zeros(6)
        for _ in range(8):
            tr = ia @ rigid(p, center) @ a
            residual = ref[tuple(idx)] - ndi.map_coordinates(
                sm, tr[:3, :3] @ idx + tr[:3, 3, None], order=1
            )
            update = pinv @ np.clip(residual, -200, 200)
            p += update
            if np.linalg.norm(update[:3]) + 50 * np.linalg.norm(update[3:]) < 0.003:
                break
        params.append(p)
        output[..., i] = warp(frame, a, rigid(p, center) @ a, frame.shape)
    return output, np.asarray(params)


def design(motion):
    meta = json.loads((root / "task-fingerfootlips_bold.json").read_text())
    tr = meta["RepetitionTime"]
    n = len(motion)
    dt = tr / 20
    time = np.arange(20 * n) * dt
    h = np.arange(0, 32, dt)
    kernel = stats.gamma.pdf(h, 6) - stats.gamma.pdf(h, 16) / 6
    kernel /= kernel.sum()
    task = np.zeros((n, 3))
    with (root / "task-fingerfootlips_events.tsv").open() as f:
        events = list(csv.DictReader(f, delimiter="\t"))
    for j, name in enumerate(tasks):
        stim = np.zeros_like(time)
        for r in events:
            if r["trial_type"] == name:
                onset = float(r["onset"])
                stim[(time >= onset) & (time < onset + float(r["duration"]))] = float(
                    r["weight"]
                )
        task[:, j] = np.convolve(stim, kernel)[: len(time)][10::20]
    drift = np.cos(np.pi * (np.arange(n)[:, None] + 0.5) * np.arange(8) / n)
    return np.c_[task, drift, motion]


def model(data, motion):
    X = design(motion)[4:]
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Design is rank deficient")
    avg = data[..., 4:].mean(3)
    blobs, n = ndi.label(avg > 550)
    mask = blobs == (np.bincount(blobs.ravel())[1:].argmax() + 1)
    mask = ndi.binary_fill_holes(mask) & (avg > 400)
    y = ndi.gaussian_filter(data, (0.6, 0.6, 0.6, 0))[mask, 4:].T
    beta = np.linalg.pinv(X) @ y
    sd = np.sqrt(((y - X @ beta) ** 2).sum(0) / (len(X) - X.shape[1]))
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)))[:3, None] * sd
    t = np.zeros((3, *avg.shape), "f")
    t[:, mask] = beta[:3] / np.maximum(se, 1e-6)
    return avg, mask, t


def itk(x, a):
    m = LPS @ a
    im = sitk.GetImageFromArray(np.ascontiguousarray(x.T))
    sp = np.linalg.norm(m[:3, :3], axis=0)
    im.SetOrigin(m[:3, 3])
    im.SetSpacing(sp)
    im.SetDirection((m[:3, :3] / sp).ravel())
    return im


def register(fixed, fa, moving, ma, anatomy=False):
    # Estimate a physical mapping from fixed coordinates to moving coordinates.
    fix = itk(fixed, fa)
    mov = itk(moving, ma)
    tx = sitk.Euler3DTransform()
    fc = fix.TransformContinuousIndexToPhysicalPoint((np.array(fixed.shape) - 1) * 0.5)
    tx.SetCenter(fc)
    if anatomy:
        tx.SetTranslation(
            np.array(
                mov.TransformContinuousIndexToPhysicalPoint(
                    (np.array(moving.shape) - 1) * 0.5
                )
            )
            - fc
        )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(48)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.5, minStep=0.01, numberOfIterations=120, relaxationFactor=0.65
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2] if anatomy else [2, 1])
    reg.SetSmoothingSigmasPerLevel([3, 1.5] if anatomy else [3, 1.8])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(tx, inPlace=True)
    reg.Execute(fix, mov)
    m = np.eye(4)
    m[:3, :3] = np.array(tx.GetMatrix()).reshape(3, 3)
    m[:3, 3] = tx.TransformPoint((0.0, 0.0, 0.0))
    return LPS @ m @ LPS


def nmi(x, y):
    h = np.histogram2d(x.ravel(), y.ravel(), bins=48, range=((0, 2500), (0, 2500)))[0]

    def entropy(v):
        p = v[v > 0] / v.sum()
        return -p @ np.log(p)

    return (entropy(h.sum(0)) + entropy(h.sum(1))) / entropy(h)


def process(subject, out, work):
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    base, b = read("test", "T1w", subject)
    info = {}
    for session in visits:
        print(session, flush=True)
        mri, a = read(session, "T1w", subject)
        epi, e = read(session, "task-fingerfootlips_bold", subject)
        if (
            epi.shape != (64, 64, 30, 184)
            or not np.isfinite(epi).all()
            or not np.isfinite(mri).all()
        ):
            raise ValueError("Check input shape and intensities")
        motion_data, p = realign(epi, e)
        avg, mask, t = model(motion_data, p)
        np.savetxt(
            out / (session + "_motion.csv"),
            p,
            delimiter=",",
            header="tx_mm,ty_mm,tz_mm,rx_rad,ry_rad,rz_rad",
            comments="",
        )
        local = register(avg, e, mri, a)
        align = np.eye(4) if session == "test" else register(mri, a, base, b, True)
        full = align @ local @ e
        smooth = ndi.gaussian_filter(mri, 1.5)
        quality = [
            nmi(avg, warp(smooth, a, tx @ e, avg.shape)) for tx in [np.eye(4), local]
        ]
        info[session] = dict(
            epi_to_own_T1=local.tolist(),
            T1_to_test_T1=align.tolist(),
            epi_voxel_to_common=full.tolist(),
            nmi_header_fit=quality,
            volumes=len(p),
        )
        print("NMI", quality, "EPI to T1", local, "T1 to base", align, flush=True)
        np.savez_compressed(
            work / (session + ".npz"), t=t, avg=avg, mask=mask, a=full, e=e
        )
    (out / "transforms.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    fetch()
    process("sub-01", out, root)
