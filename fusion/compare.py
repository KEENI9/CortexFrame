"""Measure repeatability on a common 4 mm lattice, prepare 2 mm display derivatives."""

import csv
import json

import nibabel as nib
import numpy as np
import vtk
from scipy import ndimage as ndi
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .analyse import out, read, root, tasks, visits, warp

origin = [-100, -108, -112]
shape = (100, 112, 92)


def grid(step):
    m = np.diag([step, step, step, 1.0])
    m[:3, 3] = origin
    return m


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum()) if a.any() or b.any() else None


def measure(a, b, mask):
    x, y = a[mask], b[mask]
    return dict(
        correlation=float(np.corrcoef(x, y)[0, 1]),
        dice3=dice(x > 3, y > 3),
        dice4=dice(x > 4, y > 4),
        dice5=dice(x > 5, y > 5),
        n_test=int(sum(x > 3)),
        n_retest=int(sum(y > 3)),
    )


def mesh(mask):
    volume = vtk.vtkImageData()
    volume.SetDimensions(*shape)
    volume.GetPointData().SetScalars(
        numpy_to_vtk(
            ndi.gaussian_filter(mask.astype("f"), 1.4).ravel(order="F"), deep=True
        )
    )
    iso = vtk.vtkFlyingEdges3D()
    iso.SetInputData(volume)
    iso.SetValue(0, 0.5)
    dec = vtk.vtkQuadricDecimation()
    dec.SetInputConnection(iso.GetOutputPort())
    dec.SetTargetReduction(0.94)
    dec.Update()
    poly = dec.GetOutput()
    verts = vtk_to_numpy(poly.GetPoints().GetData())
    ids = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return dict(
        vertices=verts.round(2).astype(float).round(2).tolist(), faces=ids.tolist()
    )


def process(subject, out, work):
    b = grid(2)
    mri, a = read("test", "T1w", subject)
    x = warp(mri, a, b, shape)
    data = {"mri": np.clip(x / 1050 * 255, 0, 255).round().astype("u1")}
    v = []
    masks = []
    for i, visit in enumerate(visits):
        with np.load(work / (visit + ".npz")) as z:
            mask = warp(z["mask"].astype("u1"), z["a"], b, shape, 0) > 0
            masks.append(mask)
            avg = warp(z["avg"], z["a"], b, shape)
            data["epi" + str(i)] = (
                np.clip(avg / 2000 * 255, 0, 255).round().astype("u1")
            )
            data["header" + str(i)] = (
                np.clip(warp(z["avg"], z["e"], b, shape) / 2000 * 255, 0, 255)
                .round()
                .astype("u1")
                if i == 0
                else np.clip(
                    warp(
                        z["avg"],
                        np.array(
                            json.loads((out / "transforms.json").read_text())[visit][
                                "T1_to_test_T1"
                            ]
                        )
                        @ z["e"],
                        b,
                        shape,
                    )
                    / 2000
                    * 255,
                    0,
                    255,
                )
                .round()
                .astype("u1")
            )
            maps = np.stack([warp(t, z["a"], b, shape) * mask for t in z["t"]])
            v.append(maps)
            for j in range(3):
                data["t" + str(i) + str(j)] = np.ceil(
                    np.clip(maps[j] * 10, -127, 127)
                ).astype("i1")
    common = masks[0] & masks[1]
    if not common.any():
        raise ValueError("Empty signal intersection")
    sub = np.s_[::2, ::2, ::2]

    def save(name, volume):
        img = nib.Nifti1Image(volume, grid(4))
        img.header.set_xyzt_units("mm")
        img.set_qform(grid(4), 1)
        img.set_sform(grid(4), 1)
        nib.save(img, out / (name + ".nii.gz"))

    save("common_mask", common[sub].astype("u1"))
    for j in range(3):
        for i, k in enumerate(visits):
            save(k + "_" + tasks[j].lower(), v[i][j][sub])
    rows = []
    for j, name in enumerate(tasks):
        rows.append(dict(task=name, **measure(v[0][j][sub], v[1][j][sub], common[sub])))
    with open(out / "repeatability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(rows)
    data["shared"] = common.astype("u1")
    # Centre each inspection view on the strongest smoothed positive first-visit feature.
    focus = [
        np.unravel_index(ndi.gaussian_filter(t, 1.3).argmax(), shape) for t in v[0]
    ]
    meta = dict(
        shape=shape,
        grid=b.tolist(),
        n=int(common[sub].sum()),
        focus=np.asarray(focus).tolist(),
        scores=rows,
    )
    (out / "comparison.json").write_text(json.dumps(meta, indent=2))
    surface = mesh(masks[0])
    print(len(surface["vertices"]), len(surface["faces"]), meta["focus"])
    (out / "surface.json").write_text(json.dumps(surface, separators=(",", ":")))
    np.savez_compressed(out / "display.npz", **data)


if __name__ == "__main__":
    process("sub-01", out, root)
