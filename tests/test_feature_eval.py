import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from docs.feature_eval import evaluate
from towel_features import data, simulation


class FeatureEvalTests(unittest.TestCase):
    def test_original_size_and_negative_corner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for i in range(3):
                rgb = np.full((16, 32, 3), i, np.uint8)
                rgb[4:8, 4:8] = 255
                band = rgb[..., 0] == 255
                zero = np.zeros_like(band)
                frame = simulation.SimulationFrame(
                    rgb, band, band, band if i == 0 else zero, band if i == 2 else zero
                )
                sid = simulation.import_frame(root, frame)
                items.append(dict(root=str(root), sid=sid, source_version="v5"))
            # Only the reference is visualized; its masks are never read.
            ref = root / "real"
            data.write_json(ref / "metadata/real.json", dict(source="real"))
            (ref / "images").mkdir()
            (ref / "images/real.png").write_bytes((root / f"images/{sid}.png").read_bytes())
            with patch("docs.feature_eval.REAL", ref):
                for name in ("dino", "resnet"):
                    report = evaluate(torch.nn.Identity(), items, root / "out", name, 32)
                    self.assertEqual(data.read_json(root / f"out/{name}/test.json"), report)
                    total = report["overall"]
                    self.assertEqual(total["count"], 3)
                    self.assertEqual(total["classes"]["outer"]["f1"], 1)
                    self.assertEqual(total["corner_matches"], 1)
                    self.assertEqual(total["corner_spurious"], 1)
                    self.assertEqual(total["no_corner_images"], 2)
                    self.assertEqual(total["no_corner_fpr"], .5)
                    self.assertEqual(total["corner_localization_error_px"], 0)
                    for row in items:
                        folder = root / "out/previews/test" / row["sid"]
                        for fn in ["rgb", "truth", name]:
                            self.assertEqual(data.read_rgb(folder / f"{fn}.png").shape, rgb.shape)
                    self.assertTrue((root / f"out/previews/real/real/{name}.png").exists())
                    self.assertFalse((root / "out/previews/real/real/truth.png").exists())

    def test_v5_only(self):
        row = dict(source_version="v4", sid="other")
        with self.assertRaisesRegex(ValueError, "V5"):
            evaluate(torch.nn.Identity(), [row], Path("."), "model")
