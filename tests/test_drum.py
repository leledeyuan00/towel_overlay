import unittest

import numpy as np

from docs import drum
from towel_features import cloth


class PileTests(unittest.TestCase):
    def test_initial_load_and_motion(self):
        for n in drum.COUNTS:
            config = drum.configure(n, 614)
            xyz = drum.load_towels(config)
            self.assertEqual(xyz.shape, (n, 609, 3))
            self.assertLess(np.abs(xyz[..., 1]).max(), config["half_length"])
            radial = np.hypot(xyz[..., 0], xyz[..., 2] - config["center_z"])
            self.assertLess(radial.max(), config["radius"] - .075)
            np.testing.assert_array_equal(xyz, drum.load_towels(config))
            self.assertFalse(np.array_equal(xyz, drum.load_towels(drum.configure(n, 615))))
            self.assertEqual(drum.motion(2., config)[-1], 0.)
            self.assertEqual(drum.motion(3., config)[-1], 1.)
            self.assertGreater(drum.motion(3., config)[0], 0.)
        for n in (9, 101):
            with self.assertRaises(ValueError):
                drum.configure(n, 614)

    def test_original_material_grid(self):
        base, _ = drum.grid(29, 21)
        fine = drum.fine_grid(base.reshape(1, 21, 29, 3))
        np.testing.assert_allclose(fine[0] + [.28, .2, 0], cloth.canonical()[0], atol=1.e-7)

    def test_unreleased_and_suspended_load_rejected(self):
        q = np.zeros((2, 1, 21, 29, 3))
        speeds = np.array([1., .03])
        drum.check_landing(q, [0., 1.], speeds)
        with self.assertRaises(ValueError):
            drum.check_landing(q, [0., .99], speeds)
        with self.assertRaises(ValueError):
            drum.check_landing(q, [0., 1.], np.array([1., .15]))
        q[-1, ..., 2] = .6
        with self.assertRaises(ValueError):
            drum.check_landing(q, [0., 1.], speeds)
