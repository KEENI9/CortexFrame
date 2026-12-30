import io
import subprocess
import tempfile
import unittest

from robot.replay import ROOT, build, report


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.binary = build(folder.name, "innovation")

    def replay(self, data):
        return subprocess.run([self.binary], input=data, text=True,
                              capture_output=True, check=True).stdout.splitlines()

    def test_constant_velocity_and_step(self):
        rows = "".join(f"{i*50} 1 {i} {2*i} {z}\n"
                       for i, z in enumerate([0, 0, 0, 6, 6, 6]))
        self.assertEqual(self.replay(rows), ["NA", "NA", "0", "6", "6", "0"])

    def test_rejection_and_time_gap_restart_history(self):
        rows = "".join(f"{ms} {int(ms != 100)} 0 0 0\n"
                       for ms in [0, 50, 100, 150, 200, 250, 350, 400, 450])
        self.assertEqual(self.replay(rows), ["NA"] * 5 + ["0", "NA", "NA", "0"])

    def test_invalid_input(self):
        for row in ["0 1 1 2 3", "50 1 nan 0 0", "50 2 1 2 3", "50 1 1 2", "50 1 1 2 3 extra"]:
            with self.subTest(row=row), self.assertRaises(subprocess.CalledProcessError):
                self.replay("0 1 0 0 0\n" + row + "\n")

    def test_published_sweep(self):
        out = io.StringIO()
        report(out)
        self.assertEqual(out.getvalue(), (ROOT / "results/innovation.csv").read_text())
