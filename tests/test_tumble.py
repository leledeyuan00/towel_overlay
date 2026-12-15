import unittest
from collections import Counter

import numpy as np

from docs import tumble
from towel_features import cloth, cloth_render
from towel_features.stack_quality import check_stack


class TumbleTests(unittest.TestCase):
    def test_reproducible_start_and_time_limited_compression(self):
        for family in ("tucked", "bundle", "loose"):
            rng = np.random.default_rng(57)
            initial, velocity, details = tumble.release(family, rng)
            repeat = tumble.release(family, np.random.default_rng(57))
            np.testing.assert_array_equal(initial, repeat[0])
            np.testing.assert_array_equal(velocity, repeat[1])
            np.testing.assert_allclose(velocity.mean(axis=1), 0., atol=1e-6)
            self.assertEqual(details, repeat[2])
            self.assertEqual(initial.shape, (1, 2451, 3))
            self.assertGreater(initial[0, :, 2].min(), .07)
            self.assertEqual(check_stack(initial)["self_intersections"], 0)
            force = tumble.impulse(family, rng)
            self.assertTrue(0 < force["frames"] < 15)
            self.assertTrue(min(force["kx"], force["ky"]) > 0)
        with self.assertRaises(ValueError):
            tumble.release("unknown", rng)

    def test_irregular_folds_and_pose_measurement(self):
        rest = cloth.canonical()[0]
        xyz, details = tumble.flaps(rest, np.random.default_rng(12))
        normals = np.array([f["normal"] for f in details["folds"]])
        self.assertGreater(abs(np.linalg.det(normals)), .2)
        self.assertLess(tumble.radius(xyz), tumble.radius(rest))
        self.assertAlmostEqual(tumble.radius(xyz), tumble.radius(xyz + [2., -1., 4.]))
        xyz, details = tumble.underfold(rest, np.random.default_rng(25), 4)
        self.assertEqual(len({f["radius"] for f in details["folds"]}), 4)
        self.assertEqual(check_stack(xyz[None])["self_intersections"], 0)

    def test_view_selection_matches_full_tip_rays(self):
        rest, faces, _, topology = cloth.canonical()
        rng = np.random.default_rng(7)
        xyz, _ = tumble.underfold(rest, rng, 4)
        cameras, counts = tumble.views(xyz, rng)
        self.assertGreater(max(counts), 0)
        self.assertLess(cameras[0][2][2], cameras[1][2][2])
        for matrix, count in zip(cameras, counts):
            screen = xyz @ np.asarray(matrix).T
            tips = screen[[item["vertex"] for item in topology["corners"]]]
            depth = cloth_render.ray_depths(screen, faces, tips[:, :2])
            self.assertEqual(count, (depth + .002 < tips[:, 2]).sum())

    def test_balanced_starts_and_background_pairs(self):
        pairs = Counter((tumble.family_at(i), 2 * i % 3) for i in range(60))
        self.assertEqual(len(pairs), 9)
        self.assertEqual(set(Counter(tumble.family_at(i) for i in range(60)).values()), {20})
