"""Resample people as complete paired observations. No voxel-level inference."""

import csv
import json
from pathlib import Path

import numpy as np

from .run import SUBJECTS

P = Path("results")
METRICS = ("correlation", "dice3", "dice4", "dice5")
TASKS = ("Finger", "Foot", "Lips")


def write(name, rows):
    with (P / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize(rows, group):
    n = len(rows) // 3
    assert len(rows) == 3 * n
    values = np.array([[r[k] for k in METRICS] for r in rows], float).reshape(n, 3, 4)
    draws = np.random.default_rng(20261229).integers(n, size=(10000, n))
    estimates = np.nanmedian(values[draws], axis=1)
    result = []
    for i, task in enumerate(TASKS):
        for j, k in enumerate(METRICS):
            val = values[:, i, j]
            clean = val[np.isfinite(val)]
            if len(clean) == 0:
                raise ValueError("No valid comparisons")
            lo, hi = np.nanpercentile(estimates[:, i, j], [2.5, 97.5])
            result.append(
                dict(
                    group=group,
                    task=task,
                    metric=k,
                    n=len(clean),
                    median=np.median(clean),
                    lo=lo,
                    hi=hi,
                    minimum=clean.min(),
                    maximum=clean.max(),
                )
            )
    return result


def main():
    rows = []
    qc = []
    for name in SUBJECTS:
        folder = P / "cohort" / name
        info = json.loads((folder / "comparison.json").read_text())
        transforms = json.loads((folder / "transforms.json").read_text())
        if not info["n"] or [r["task"] for r in info["scores"]] != list(TASKS):
            raise ValueError(name)
        for r in info["scores"]:
            if not np.isfinite(r["correlation"]):
                raise ValueError(name)
            rows.append(
                dict(
                    subject=name,
                    role="pilot" if name == SUBJECTS[0] else "extension",
                    shared_voxels=info["n"],
                    **r,
                )
            )
        for visit in ("test", "retest"):
            p = np.loadtxt(folder / (visit + "_motion.csv"), delimiter=",", skiprows=1)
            if p.shape != (184, 6) or not np.isfinite(p).all():
                raise ValueError(name)
            diff = np.abs(np.diff(p, axis=0))
            movement = diff[:, :3].sum(1) + 50 * diff[:, 3:].sum(1)
            x, y = transforms[visit]["nmi_header_fit"]
            qc.append(
                dict(
                    subject=name,
                    visit=visit,
                    frames=len(p),
                    in_model=len(p) - 4,
                    shared_voxels=info["n"],
                    nmi_before=x,
                    nmi_after=y,
                    nmi_change=y - x,
                    mean_step_mm=movement.mean(),
                    max_step_mm=movement.max(),
                )
            )
    summary = summarize(rows, "all") + summarize(rows[3:], "extension")
    for k, v in [("participant_scores", rows), ("quality", qc), ("summary", summary)]:
        write(k, v)
    obj = dict(rows=rows, qc=qc, summary=summary)
    (P / "cohort.json").write_text(json.dumps(obj, indent=2, allow_nan=False))
    for row in summary:
        print(
            row["group"],
            row["task"],
            row["metric"],
            row["n"],
            *(round(row[k], 3) for k in ("median", "lo", "hi", "minimum", "maximum")),
        )
    print(
        len(qc), "visits.", sum(r["nmi_change"] <= 0 for r in qc), "non-increasing NMI."
    )


if __name__ == "__main__":
    main()
