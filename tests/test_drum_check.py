import tempfile
import unittest
from pathlib import Path

import numpy as np

from docs.drum_check import check, measure
from towel_features import data


class DrumChecks(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(0, .56, 15), np.linspace(0, .4, 11))
        self.flat = np.stack([x, y, x * 0], axis=-1)

    def test_parallel_and_crossing(self):
        v = self.flat
        row = measure([v, v + [0, 0, .01], v + [0, 0, .5]])
        self.assertAlmostEqual(row["stretch"]["p99"], 1)
        self.assertEqual(row["contact_components"], 2)
        self.assertEqual(row["inter_hits"] + row["self_hits"], 0)
        row = measure([v, v[..., [2, 1, 0]] + [.145, 0, -.055]])
        self.assertGreater(row["inter_hits"], 0)
        self.assertEqual(row["below_floor_towels"], 1)

    def test_nonfinite_report(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "physics/000.json"
            data.write_json(path, dict(count=1, phase="test", time_s=0, run_id=10))
            np.savez(path.with_suffix(".npz"), coarse=[self.flat * np.nan])
            self.assertEqual(check(root, 1)["nonfinite"], 1)
            self.assertTrue(data.read_json(root / "diagnostics.json")["diagnostic_only"])
