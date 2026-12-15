import unittest

import numpy as np

from towel_features.field import variant


class FieldTests(unittest.TestCase):
    def test_masks_ignore_and_seed(self):
        rgb = np.full((100, 100, 3), 180, np.uint8)
        mask = np.zeros((100, 100), np.uint8)
        mask[25:75, 35:65] = 255
        valid = 255 - mask
        masks = dict(outer=mask, inner=valid, corner=mask, ignore=mask)
        for replace in (True, False):
            image, layers, keep = variant(rgb, masks, mask, 48, 112, replace)
            duplicate = variant(rgb, masks, mask, 48, 112, replace)
            for left, right in zip((image, layers, keep), duplicate):
                np.testing.assert_array_equal(left, right)
            self.assertEqual(image.shape, layers.shape)
            self.assertEqual(image.dtype, np.uint8)
            self.assertTrue(np.any(layers[:, :, 0]))
            self.assertTrue(np.isin(layers, [0, 255]).all())
            np.testing.assert_array_equal(layers[:, :, 0], layers[:, :, 2])
            self.assertFalse(np.any(keep[layers[:, :, 0] != 0]))
            self.assertTrue(np.any(keep))
            other = {k: np.zeros_like(v) for k, v in masks.items()}
            # Supervision must never be burned into the RGB.
            np.testing.assert_array_equal(variant(rgb, other, mask, 48, 112, replace)[0], image)

    def test_reject_empty_foreground(self):
        with self.assertRaises(ValueError):
            variant(np.zeros((32, 32, 3), np.uint8), {}, np.zeros((32, 32)), 1)
