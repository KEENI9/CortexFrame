"""Simulate optical calibration faults on a virtual bench. Units are mm."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def fit(a, b):
    x, y = a.mean(0), b.mean(0)
    u, s, v = np.linalg.svd((a - x).T @ (b - y))
    if s[1] < 1e-8:
        raise ValueError("Insufficient marker geometry")
    rot = v.T @ np.diag([1, 1, np.linalg.det(v.T @ u.T)]) @ u.T
    return rot, y - rot @ x


def main():
    with open("results/arm.csv") as f:
        raw = list(csv.DictReader(f))
    rng = np.random.default_rng(42)
    anchors = np.array(
        [
            [-15, -75, 0],
            [185, -75, 0],
            [195, 80, 0],
            [-10, 90, 0],
            [5, 30, 95],
            [140, -75, 75],
        ]
    )
    frames = []
    for i, row in enumerate(raw):
        theta = i * np.pi / 120
        rot = Rotation.from_rotvec([0.35, 0.2, 0.3 + 0.02 * np.sin(theta)]).as_matrix()
        offset = np.array([300, 115, 415])
        seen = anchors @ rot.T + offset + rng.normal(0, 0.19, anchors.shape)
        tip = np.array([float(row[k]) for k in "xyz"])
        obs = rot @ tip + offset + rng.normal(0, 0.16, 3)
        scenario = "Nominal"
        age = 18
        if 50 <= i < 75:
            seen[1] += [12, -10, 5]
            scenario = "Marker outlier"
        if 105 <= i < 130:
            age = 360
            scenario = "Stale sample"
            past = np.array([float(raw[i - 7][k]) for k in "xyz"])
            obs = rot @ past + offset + rng.normal(0, 0.16, 3)
        if 165 <= i < 195:
            obs[0] += 6
            scenario = "Tool bias"
        r, t = fit(anchors, seen)
        rms = np.sqrt(np.mean(np.sum((anchors @ r.T + t - seen) ** 2, axis=1)))
        estimate = r.T @ (obs - t)
        reason = "Stale" if age > 150 else "Outlier" if rms > 1.5 else "Accepted"
        frames.append(
            dict(
                ms=i * 50,
                age=age,
                rms=round(float(rms), 5),
                estimated=estimate.round(5).tolist(),
                error=round(float(np.linalg.norm(tip - estimate)), 5),
                gate=reason,
                scenario=scenario,
                arm=[float(k) for k in list(row.values())[4:]],
                joints=[float(row[k]) for k in ("yaw", "shoulder", "elbow")],
            )
        )
    summary = {}
    for name in dict.fromkeys(f["scenario"] for f in frames):
        rows = [f for f in frames if f["scenario"] == name]
        summary[name] = dict(
            n=len(rows),
            accepted=sum(f["gate"] == "Accepted" for f in rows),
            median_error=np.median([f["error"] for f in rows]),
            max_error=max(f["error"] for f in rows),
        )
    print(summary)
    Path("results/trace.json").write_text(
        json.dumps(dict(frames=frames, summary=summary), separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
