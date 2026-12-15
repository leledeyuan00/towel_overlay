import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from docs.feature_gallery import _overlay, gallery
from towel_features import data


class FeatureGalleryTests(unittest.TestCase):
    def test_comparisons_with_and_without_dino(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("test", "real", "piles"):
                for i in range(8):
                    folder = root / "previews" / group / str(i)
                    folder.mkdir(parents=True)
                    Image.new("RGB", (48, 24), "white").save(folder / "rgb.png")
                    Image.new("RGB", (48, 24), (0, 255, 0)).save(folder / "resnet.png")
                    if group == "test":
                        Image.new("RGB", (48, 24), (255, 0, 0)).save(folder / "truth.png")
                    if group != "real":
                        Image.new("RGB", (48, 24), (0, 0, 255)).save(folder / "dino.png")
            sheets = gallery(root)
            for group, ncols in (("test", 4), ("real", 2), ("piles", 3)):
                self.assertEqual(sheets[group], ["0", "1", "3", "4", "6", "7"])
                with Image.open(root / f"{group}.jpg") as page:
                    self.assertEqual(page.size, (44 + ncols * 588, 108 + 6 * (288 + 44)))
                    if group == "test":
                        for i, layer in enumerate(("outer", "inner", "corner"), 1):
                            pixel = page.getpixel((316 + i * 588, 252))
                            np.testing.assert_allclose(pixel, 0.7 * np.array(data.COLORS[layer]) + 76.5,
                                                       atol=3)

    def test_reject_wrong_size_channels_and_soft_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.png"
            rgb = np.zeros((12, 12, 3), np.uint8)
            for image in (Image.new("RGB", (10, 12)), Image.new("L", (12, 12)),
                          Image.new("RGB", (12, 12), (128, 0, 0))):
                image.save(path)
                with self.assertRaisesRegex(ValueError, "binary masks"):
                    _overlay(rgb, path)
