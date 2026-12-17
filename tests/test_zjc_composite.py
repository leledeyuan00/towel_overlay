import unittest
from unittest.mock import patch

import numpy as np

from docs import zjc_composite as zjc


class ZjcCompositeTest(unittest.TestCase):
    def test_occluded_tip_removes_entire_corner(self):
        flags = np.zeros((50, 60), np.uint8)
        flags[10:35, 10:45] = 1 | 2 | 4 | 16
        known = np.zeros_like(flags)
        hand = np.zeros_like(flags)
        mat = np.eye(2, 3)
        _, visible = zjc.project(flags, [(10, 10)], mat, known, hand)
        self.assertEqual(visible["corner"][25, 25], 255)
        hand[:12, :12] = 1
        owner, masks = zjc.project(flags, [(10, 10)], mat, known, hand)
        self.assertFalse(masks["corner"].any())
        self.assertFalse(owner[hand > 0].any())
        self.assertEqual(masks["ignore"][0, 49], 255)
        self.assertEqual(masks["ignore"][12, 12], 255)
        for key in ("outer", "inner"):
            self.assertEqual(masks[key][25, 25], 255)
            self.assertFalse(masks[key][masks["ignore"] > 0].any())

    def test_uncertain_background_and_camera_shape(self):
        scene = next(iter(zjc.PLATES))
        with patch.object(zjc.data, "read_rgb", return_value=np.zeros((530, 848, 3), "u1")):
            with self.assertRaisesRegex(ValueError, "calibration"):
                zjc.plate(scene, "global")
            _, _, known, hand = zjc.plate(scene, "right_open")
            self.assertFalse(known[:, 600:].any())
            self.assertTrue(hand[380, 312])
            _, _, known, _ = zjc.plate(scene, "left_open")
            self.assertFalse(known[:130].any())
            self.assertTrue(known[240, 400])

    def test_pinch_boundaries_hide_foreground(self):
        scene = next(iter(zjc.PLATES))
        flags = np.ones((100, 130), np.uint8) * 3
        asset = (np.full_like(flags, 195), flags, [], True, None)
        with patch.object(zjc.data, "read_rgb", return_value=np.zeros((530, 848, 3), "u1")):
            for view in ("left_pinch", "right_pinch"):
                bg = zjc.plate(scene, view)
                _, masks, owner, _ = zjc.compose(asset, bg, view, np.random.default_rng(12))
                self.assertFalse(owner[bg[3] > 0].any())
                self.assertTrue(owner[294:337, 403:498].any())
                self.assertFalse(masks["outer"][owner == 0].any())
