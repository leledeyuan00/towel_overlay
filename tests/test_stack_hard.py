import unittest
from collections import Counter

import numpy as np

from docs import stack_hard
from towel_features import cloth, cloth_render
from towel_features.stack_quality import check_stack


class HardStackTests(unittest.TestCase):
    def test_arc_lengths_and_layout(self):
        path = stack_hard.spiral(56, 6, .041, .007)
        np.testing.assert_allclose(np.linalg.norm(np.diff(path, axis=0), axis=1), .01)
        self.assertLess(np.ptp(path[:, 0]), .16)
        self.assertGreater(np.ptp(path[:, 1]), .06)
        counts = Counter(stack_hard.family_at(i) for i in range(100, 150))
        self.assertEqual(counts, {"roll": 10, "double_roll": 20, "crumple": 20})

    def test_release_on_original_topology(self):
        for family in ("roll", "double_roll", "crumple"):
            with self.subTest(family=family):
                xyz, _ = stack_hard.prepare(family, np.random.default_rng(17))
                self.assertEqual(xyz.shape, (1, *cloth.canonical()[0].shape))
                stats = check_stack(xyz)
                self.assertGreater(stats["min_z_m"], 0)
                self.assertEqual(stats["self_intersections"], 0)
                self.assertTrue(.92 <= stats["min_stretch"] <= stats["max_stretch"] <= 1.08)
                np.testing.assert_array_equal(
                    xyz, stack_hard.prepare(family, np.random.default_rng(17))[0])
        with self.assertRaises(ValueError):
            stack_hard.prepare("unknown", np.random.default_rng())

    def test_double_roll_all_tips_occluded(self):
        rng = np.random.default_rng([174, 100, 0])
        xyz, yaw = stack_hard.prepare("double_roll", rng)
        bases, hidden = stack_hard.views(xyz[0], yaw, rng, "double_roll")
        self.assertEqual(hidden, [4, 4])
        self.assertFalse(np.allclose(bases[0][2], bases[1][2]))
        _, faces, _, topology = cloth.canonical()
        for basis in np.asarray(bases):
            self.assertAlmostEqual(np.linalg.det(basis), 1.)
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
            screen = xyz[0] @ basis.T
            tips = screen[[c["vertex"] for c in topology["corners"]]]
            first_hit = cloth_render.ray_depths(screen, faces, tips[:, :2])
            self.assertTrue(np.all(tips[:, 2] - first_hit > .002))
