import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from towel_features.terry import build_texture


class TextureTests(unittest.TestCase):
    def test_texture_reproducible_and_registered(self):
        with tempfile.TemporaryDirectory() as root:
            rng = np.random.default_rng(7)
            for name, width in (("Weixin Image_20261214154541_39_140.jpg", 1414),
                                ("20261213-221050.jpg", 1440)):
                height = 960 if width == 1414 else 1080
                noise = rng.integers(160, 241, (height, width), dtype=np.uint8)
                Image.fromarray(noise).save(Path(root) / name)
            atlas, info = build_texture(root)
            self.assertEqual(atlas.shape, (800, 1120, 3))
            self.assertEqual(atlas.dtype, np.uint8)
            self.assertGreater(atlas[50:-50, 50:-50].std(), 5)
            self.assertEqual(info, json.loads(json.dumps(info)))
            for source in info["sources"]:
                path = Path(root) / source["name"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), source["sha256"])
            self.assertTrue(np.array_equal(atlas, build_texture(root)[0]))
            for field, width in ((atlas, 10), (atlas.transpose(1, 0, 2), 20)):
                for edge in (field, field[::-1]):
                    self.assertLess(edge[width - 1:width + 1].mean(), edge[40:50].mean() - 8)

    def test_reject_uncalibrated_source_dimensions(self):
        with tempfile.TemporaryDirectory() as root:
            Image.new("RGB", (100, 100)).save(Path(root) / "Weixin Image_20261214154541_39_140.jpg")
            with self.assertRaisesRegex(ValueError, "calibrated"):
                build_texture(root)
