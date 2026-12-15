import unittest
from unittest.mock import patch

import torch

from docs.compare_v5 import Batches, checked_split
from towel_features.learning import ResNetUNet


class CompareTests(unittest.TestCase):
    def test_paired_augmentation_and_validation(self):
        mask = torch.arange(2 * 3 * 4 * 4).float().view(2, 3, 4, 4) % 5 == 0
        tensors = mask.float(), mask, ~mask[:, :1], torch.ones(2)
        first = next(iter(Batches(tensors, 2, 42)))
        torch.rand(100)
        repeat = next(iter(Batches(tensors, 2, 42)))
        for left, right in zip(first, repeat):
            torch.testing.assert_close(left, right)
        self.assertTrue(torch.equal(first[0] > .5, first[1]))
        self.assertTrue(torch.equal(~first[1][:, :1], first[2]))
        for original, val in zip(tensors, next(iter(Batches(tensors, 2)))):
            torch.testing.assert_close(original, val)

    def test_reject_group_leak_or_non_simulation(self):
        split = {"train": ["a"], "val": ["b"], "test": ["c"]}
        rows = {k: dict(source="simulation", label_source="simulation", review_status="pending",
                        simulation=dict(family="tucked", stack_id=k)) for k in "abc"}
        with patch("docs.compare_v5.data.metadata_index", return_value=rows), \
                patch("docs.compare_v5.data.load_split", return_value=split):
            self.assertEqual(checked_split("mock"), split)
            rows["b"]["simulation"]["stack_id"] = "a"
            with self.assertRaises(ValueError):
                checked_split("mock")
            rows["b"]["simulation"]["stack_id"] = "b"
            rows["a"]["label_source"] = "pseudo"
            with self.assertRaises(ValueError):
                checked_split("mock")

    def test_frozen_dino_and_identical_initial_logits(self):
        try:
            import timm
        except ImportError:
            self.skipTest("Optional timm not installed")
        from towel_features.dino import DinoContext
        model = ResNetUNet().eval()
        x = torch.randn(1, 3, 56, 56)
        with torch.no_grad():
            original = model(x)
        model.context = DinoContext().train()
        self.assertFalse(model.context.backbone.training)
        self.assertFalse(any(p.requires_grad for p in model.context.backbone.parameters()))
        result = model(x)
        torch.testing.assert_close(original, result)
        result.mean().backward()
        self.assertGreater(model.context.projection.weight.grad.abs().sum().item(), 0.)
