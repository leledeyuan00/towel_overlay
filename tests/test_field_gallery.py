import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from docs.field_gallery import gallery
from towel_features import data


class FieldGalleryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old, self.new, self.out = [Path(tmp.name) / name for name in ("old", "new", "out")]
        for root, color in ((self.old, (0, 255, 0)), (self.new, (0, 0, 255))):
            for group in ("real", "test"):
                for i in range(8):
                    folder = root / group / str(i)
                    folder.mkdir(parents=True)
                    Image.new("RGB", (40, 20), "white").save(folder / "rgb.png")
                    Image.new("RGB", (40, 20), color).save(folder / "resnet.png")
                    if group == "test":
                        Image.new("RGB", (40, 20), (255, 0, 0)).save(folder / "truth.png")

    def test_paired_sampling_layout_and_model_order(self):
        selection = gallery(self.old, self.new, self.out)
        for group, layers in (("test", ["outer", "inner", "corner"]), ("real", ["inner", "corner"])):
            self.assertEqual(selection[group], ["0", "1", "3", "4", "6", "7"])
            with Image.open(self.out / f"{group}.jpg") as page:
                self.assertEqual(page.size, (36 + 452 * (len(layers) + 1), 96 + 6 * 256))
                for i, layer in enumerate(layers, start=1):
                    pixel = page.getpixel((244 + i * 452, 206))
                    np.testing.assert_allclose(pixel, 76.5 + np.array(data.COLORS[layer]) * 0.7, atol=3)

    def test_reject_mismatched_samples_rgb_or_labels(self):
        for name in ("rgb.png", "truth.png"):
            with self.subTest(name=name):
                path = self.new / "test" / "0" / name
                original = path.read_bytes()
                Image.new("RGB", (40, 20), "black").save(path)
                with self.assertRaisesRegex(ValueError, "different"):
                    gallery(self.old, self.new, self.out)
                self.assertFalse(self.out.exists())
                path.write_bytes(original)
        (self.new / "real" / "extra").mkdir()
        with self.assertRaisesRegex(ValueError, "matching sample"):
            gallery(self.old, self.new, self.out)
