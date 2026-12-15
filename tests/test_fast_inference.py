import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from towel_features.fast_inference import FastPredictor, _Letterbox
from towel_features.learning import CHANNELS, prepare


class FastInferenceTests(unittest.TestCase):
    def test_preprocessing_matches_letterbox(self):
        rng = np.random.default_rng(31)
        for shape in ((64, 64), (57, 79), (97, 54), (31, 29)):
            with self.subTest(shape=shape):
                frame = rng.integers(256, size=(*shape, 3), dtype=np.uint8)
                expected, box = prepare(frame, 64)
                transform = _Letterbox(shape, 64, "cpu")
                actual = transform(torch.from_numpy(frame))
                self.assertEqual(transform.box, box)
                self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))
                self.assertEqual(actual.dtype, torch.float16)
                # OpenCV and PyTorch can differ by one intensity unit on rounding.
                torch.testing.assert_close(actual[0].float(), expected, rtol=0, atol=0.019)

    def test_restore_independent_probabilities_after_padding(self):
        shape = (41, 77)
        transform = _Letterbox(shape, 64, "cpu")
        y, x, h, w = transform.box
        logits = torch.linspace(-2, 3, 3 * 64 * 64).reshape(1, 3, 64, 64).half()
        probs = logits[0].float().sigmoid().numpy()
        expected = [cv2.resize(p[y:y+h, x:x+w], shape[::-1]) for p in probs]
        restored = transform.restore(logits)
        self.assertEqual(restored.dtype, torch.float32)
        np.testing.assert_allclose(restored.numpy(), expected, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_replay_does_not_overwrite_previous_result(self):
        with patch("towel_features.fast_inference.Predictor") as predictor:
            predictor.return_value.model = torch.nn.Identity()
            predictor.return_value.size = 64
            fast = FastPredictor(None, (57, 79))
        rgb = np.zeros((57, 79, 3), dtype=np.uint8)
        first = fast.predict_cuda(torch.from_numpy(rgb).cuda())
        snapshot = first.clone()
        result = fast.predict(rgb + 255)
        self.assertEqual(tuple(result), CHANNELS)
        self.assertTrue(torch.equal(first, snapshot))
        self.assertTrue(np.all(result["corner"] > first[2].cpu().numpy()))
        with self.assertRaises(ValueError):
            fast.predict(rgb[:, :-1])
        with self.assertRaises(ValueError):
            fast.predict_cuda(torch.from_numpy(rgb))
