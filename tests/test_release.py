"""Public release checks. No external scans needed for the default run."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
from fusion.analyse import itk, rigid, warp
from fusion.compare import dice, grid, measure
from fusion.run import SUBJECTS
from fusion.summarise import METRICS, TASKS, summarize
from robot.bag import verify
from robot.tracker import fit

root = Path(__file__).resolve().parents[1]
results = root / "results"


def read(name):
    with (results / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Study(unittest.TestCase):
    def test_hash_manifest(self):
        manifest = json.loads((root / "fusion/cohort_sources.json").read_text())
        self.assertEqual(len(set(manifest.values())), 44)

    def test_subjects(self):
        expected = [(s, t) for s in SUBJECTS for t in TASKS]
        for table in ("participant_scores", "wider_grid"):
            self.assertEqual([(r["subject"], r["task"]) for r in read(table)], expected)

    def test_acquisitions(self):
        q = read("quality")
        self.assertEqual(len(q), 20)
        self.assertEqual(sum(int(r["frames"]) for r in q), 3680)
        self.assertEqual(sum(int(r["in_model"]) for r in q), 3600)

    def test_bootstrap(self):
        for scores, summary in [("participant_scores", "summary"), ("wider_grid", "wider_summary")]:
            rows = read(scores)
            stats = summarize(rows, "all") + summarize(rows[3:], "extension")
            for actual, expected in zip(stats, read(summary), strict=True):
                for k, v in actual.items():
                    if isinstance(v, str):
                        self.assertEqual(v, expected[k])
                    else:
                        self.assertAlmostEqual(v, float(expected[k]), places=7)

    def test_coverage(self):
        for w, r in zip(read("wider_grid"), read("participant_scores"), strict=True):
            self.assertEqual(int(w["shared_wide"]), int(r["shared_voxels"]) + int(w["extra"]))
            if int(w["extra"]) == 0:
                for k in METRICS:
                    self.assertAlmostEqual(float(r[k]), float(w[k]))

    def test_lps(self):
        p = itk(np.zeros((8, 8, 8), dtype="f"), grid(4))
        np.testing.assert_allclose(p.TransformIndexToPhysicalPoint((1, 2, 3)), [96, 100, -100])

    def test_warp(self):
        x = np.zeros((4, 5, 6))
        x[1, 2, 3] = 1
        a = np.eye(4)
        a[0, 3] = 1
        self.assertEqual(warp(x, a, np.eye(4), x.shape)[2, 2, 3], 1)

    def test_rotation(self):
        c = np.array([4, 8, 5])
        p = np.array([1., 2., 3., .2, -.3, .1])
        m = rigid(p, c)
        np.testing.assert_allclose((m @ np.r_[c, 1])[:3], c + p[:3])

    def test_dice(self):
        x = np.array([True, False])
        self.assertEqual(dice(x, x), 1)
        self.assertEqual(dice(x, ~x), 0)
        self.assertIsNone(dice(x & ~x, x & ~x))

    @unittest.skipUnless((results / "cohort").is_dir(), "Run fusion.run first for local image checks")
    def test_all_generated_maps(self):
        for row in read("participant_scores"):
            d = results / "cohort" / row["subject"]
            mask = nib.load(d / "common_mask.nii.gz").get_fdata() > 0
            self.assertEqual(int(mask.sum()), int(row["shared_voxels"]))
            maps = []
            for v in ("test", "retest"):
                im = nib.load(d / (v + "_" + row["task"].lower() + ".nii.gz"))
                np.testing.assert_allclose(im.affine, grid(4))
                maps.append(im.get_fdata())
            for k, x in measure(*maps, mask).items():
                self.assertAlmostEqual(float(row[k]), x, places=7)


class Simulation(unittest.TestCase):
    def test_fit(self):
        a = np.eye(3)
        r, t = fit(a, a + [3, 4, 5])
        np.testing.assert_allclose(t, [3, 4, 5])
        self.assertAlmostEqual(np.linalg.det(r), 1)

    def test_reject_collinear(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((3, 3)), np.eye(3))

    def test_simulation_and_bag(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "results"
            out.mkdir()
            exe = Path(td) / "arm_demo"
            subprocess.run(["g++", "-std=c++17", "-O2", str(root / "robot/arm.cpp"), "-o", str(exe)], check=True)
            (out / "arm.csv").write_bytes(subprocess.check_output([str(exe)]))
            for program in ("tracker.py", "bag.py"):
                subprocess.run([sys.executable, str(root / "robot" / program)], cwd=td, check=True, capture_output=True)
            frames = json.loads((out / "trace.json").read_text())["frames"]
            self.assertEqual(len(frames), 240)
            self.assertEqual(sum(f["gate"] == "Accepted" for f in frames), 190)
            for f in frames:
                self.assertEqual(f["gate"] == "Accepted", f["scenario"] in ("Nominal", "Tool bias"))
            self.assertEqual(sum(f["error"] > 5 and f["gate"] == "Accepted" for f in frames), 30)
            self.assertEqual(verify(frames, out / "bench_ros2"), 670)
