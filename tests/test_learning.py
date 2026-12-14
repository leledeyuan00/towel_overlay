import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from towel_features.data import rasterize, save_sample
from towel_features.learning import (
    MaskedLoss,
    Predictor,
    ResNetUNet,
    TowelDataset,
    load_checkpoint,
    save_checkpoint,
)
from towel_features.metrics import corner_errors, counts, scores


class LearningTests(unittest.TestCase):
    def test_valid_pixels_and_weights(self):
        cfg = {"pos_weight": [2, 2, 5], "class_weight": [1, 1, 1]}
        criterion = MaskedLoss(cfg)
        logits = torch.zeros(1, 3, 2, 2, requires_grad=True)
        target = torch.ones_like(logits)
        valid = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
        loss = criterion(logits, target, valid, torch.ones(1))
        loss.backward()
        self.assertFalse(logits.grad[:, :, 1, 1].any())
        self.assertTrue((logits.grad[:, :, 0, 0] < 0).all())
        self.assertTrue(logits.grad[0, 2, 0, 0] < logits.grad[0, 0, 0, 0])
        half = criterion(logits, target, valid, torch.tensor([0.5]))
        self.assertAlmostEqual(loss.item(), 2 * half.item())
        self.assertEqual(criterion(logits, target, valid * 0, torch.ones(1)).item(), 0.0)

    def test_dataset_padding(self):
        cfg = {"size": 64, "source_weight": {"synthetic": 0.5}, "review_weight": {"pending": 0.4}}
        rgb = np.full((16, 32, 3), 255, np.uint8)
        annotation = {"shapes": [{"type": "corner", "radius": 3, "points": [[16, 8]]}]}
        masks = rasterize(rgb.shape[:2], annotation)
        with tempfile.TemporaryDirectory() as directory:
            meta = {
                "sample_id": "a",
                "source": "synthetic",
                "parent_sample_id": None,
                "generation_prompt": None,
                "review_status": "pending",
                "label_source": "test",
                "image_size": [32, 16],
            }
            save_sample(directory, rgb, masks, annotation, meta)
            image, target, valid, weight = TowelDataset(directory, ["a"], cfg)[0]
        self.assertAlmostEqual(weight, 0.2)
        self.assertEqual(image.shape, target.shape)
        self.assertEqual(target[2, 32, 32].item(), 1)
        self.assertEqual(valid.sum().item(), 64 * 32)
        self.assertEqual(valid[:, :16].sum().item(), 0)
        self.assertTrue((image[:, 32, 32] > 0).all())

    def test_predict_shapes_and_probabilities(self):
        images = [np.zeros((65, 36, 3), np.uint8), np.zeros((21, 43, 3), np.uint8)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            cfg = {"size": 64, "learning_rate": 0.001}
            save_checkpoint({"model": ResNetUNet().state_dict(), "config": cfg}, path)
            self.assertEqual(load_checkpoint(path)["config"], cfg)
            results = Predictor(path, "cpu").predict_batch(images)
        self.assertEqual(len(results), len(images))
        for rgb, output in zip(images, results):
            self.assertEqual(set(output), {"outer", "inner", "corner"})
            for value in output.values():
                self.assertEqual(value.shape, rgb.shape[:2])
                self.assertTrue(((value >= 0) & (value <= 1)).all())

    def test_known_pixels_and_matched_corners(self):
        truth = np.zeros((100, 100), bool)
        truth[15:20, 30:35] = True
        pred = truth.copy()
        pred[:3, :] = True
        valid = np.ones_like(truth)
        valid[:4] = False
        result = scores(counts(pred, truth, valid))
        self.assertEqual(result["boundary_f1"], 1)
        self.assertEqual(result["iou"], 1)
        shifted = np.roll(truth, 2, axis=1)
        shifted[65:70, 30:35] = True
        self.assertEqual(corner_errors(shifted, truth, valid), ([2.0], 2, 1))
        self.assertEqual(corner_errors(truth & False, truth, valid), ([], 0, 1))


if __name__ == "__main__":
    unittest.main()
