"""Reproduce the simulated tracking experiment in an isolated folder."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build(folder, name):
    binary = Path(folder) / name
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    str(ROOT / "robot" / (name + ".cpp")), "-o", str(binary)], check=True)
    return binary


def simulate(folder):
    results = Path(folder) / "results"
    results.mkdir()
    with (results / "arm.csv").open("w") as out:
        subprocess.run([build(folder, "arm")], stdout=out, check=True)
    subprocess.run([sys.executable, ROOT / "robot/tracker.py"], cwd=folder,
                   stdout=subprocess.DEVNULL, check=True)
    return json.loads((results / "trace.json").read_text())["frames"]


def score(binary, frames):
    # Only timestamp, gate and estimated coordinates cross the detector boundary.
    data = "".join("{} {} {} {} {}\n".format(
        f["ms"], int(f["gate"] == "Accepted"), *f["estimated"]) for f in frames)
    rows = subprocess.run([binary], input=data, text=True, capture_output=True,
                          check=True).stdout.splitlines()
    return [None if x == "NA" else float(x) for x in rows]


def report(out):
    with tempfile.TemporaryDirectory() as folder:
        frames = simulate(folder)
        scores = score(build(folder, "innovation"), frames)
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["threshold_mm", "nominal_alerts", "nominal_scored",
                     "bias_alerts", "bias_scored", "alert_frames_zero_based"])
    for threshold in (1, 2, 3, 5, 8):
        alerts = []
        counts = {"Nominal": [0, 0], "Tool bias": [0, 0]}
        for i, (frame, value) in enumerate(zip(frames, scores, strict=True)):
            if value is None:
                continue
            count = counts[frame["scenario"]]
            count[1] += 1
            if value > threshold:
                count[0] += 1
                alerts.append(str(i))
        writer.writerow([threshold, *counts["Nominal"], *counts["Tool bias"], " ".join(alerts)])


if __name__ == "__main__":
    report(sys.stdout)
