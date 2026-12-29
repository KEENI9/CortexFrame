"""Post-hoc sensitivity to V3's bounded 4 mm lattice. Fits are unchanged."""

from pathlib import Path

import nibabel as nib
import numpy as np

from .compare import grid, measure, warp
from .summarise import SUBJECTS, TASKS, summarize, write


def run():
    rows = []
    for name in SUBJECTS:
        work = Path("cache") / name
        dest = Path("results/cohort") / name
        base = grid(4)
        big = base.copy()
        big[:3, 3] -= 64
        shape = (82, 88, 78)
        volumes = []
        masks = []
        for visit in ("test", "retest"):
            with np.load(work / (visit + ".npz")) as z:
                masks.append(warp(z["mask"].astype("u1"), z["a"], big, shape, 0) > 0)
                volumes.append([warp(v, z["a"], big, shape) for v in z["t"]])
        mask = masks[0] & masks[1]
        assert not any(mask.take([0, -1], axis=dim).any() for dim in range(3))
        mid = np.s_[16:-16, 16:-16, 16:-16]
        np.testing.assert_array_equal(
            mask[mid], nib.load(dest / "common_mask.nii.gz").get_fdata()
        )
        for i, t in enumerate(TASKS):
            scores = measure(volumes[0][i], volumes[1][i], mask)
            for j, visit in enumerate(("test", "retest")):
                v = nib.load(dest / (visit + "_" + t.lower() + ".nii.gz")).get_fdata()
                np.testing.assert_allclose(
                    v[mask[mid]], volumes[j][i][mid][mask[mid]], atol=1e-5
                )
            rows.append(
                dict(
                    subject=name,
                    task=t,
                    shared_wide=mask.sum(),
                    extra=mask.sum() - mask[mid].sum(),
                    **scores,
                )
            )
    write("wider_grid", rows)
    write("wider_summary", summarize(rows, "all") + summarize(rows[3:], "extension"))


if __name__ == "__main__":
    run()
