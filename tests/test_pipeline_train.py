import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from docs import pipeline_train as pipeline
from towel_features import data, learning


class _SmallModel(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.encoder = nn.Conv2d(3, 3, 1)
        self.decoder = nn.Conv2d(3, 3, 1)
        self.head = nn.Conv2d(3, 3, 1)

    def forward(self, x):
        return self.head(self.decoder(self.encoder(x)))


class PipelineTrainTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "resnet"

    def test_train_only_lazy_cache(self):
        cfg = dict(size=32, batch_size=1, seed=23, source_weight={"simulation": 1., "augmented": .8},
                   review_weight={"pending": .6})
        rgb = np.full((26, 32, 3), 127, dtype=np.uint8)
        masks = {k: np.zeros((26, 32), dtype=np.uint8) for k in data.LAYERS}
        masks["ignore"][:, :8] = 255
        meta = dict(instance_id="example.png", review_status="pending", source="simulation")
        fake = (rgb, np.ones_like(rgb), 255-masks["ignore"])
        with (patch.object(data, "load_sample", return_value=(rgb, masks, {}, meta)),
              patch.object(learning, "load_sample", return_value=(rgb, masks, {}, meta)),
              patch.object(pipeline.cv2, "imread", return_value=np.ones((26, 32))),
              patch.object(pipeline.field, "variant", return_value=fake) as variant):
            cpu = torch.device("cpu")
            train = pipeline._Batches(self.root, ["train"], cfg, 0, cpu, self.out)
            val = pipeline._Batches(self.root, ["val"], cfg, 0, cpu)
            self.assertEqual(len(train.dataset), 2)
            self.assertEqual(len(val.dataset), 1)
            self.assertEqual(variant.call_count, 0)
            self.assertEqual(len(list(val)), 1)
            self.assertEqual(variant.call_count, 0)
            for _ in range(2):
                stream = list(train)
                self.assertEqual(len(stream), 2)
                for image, target, valid, weight in stream:
                    self.assertEqual(image.shape, (1, 3, 32, 32))
                    self.assertEqual(valid.sum().item(), 26 * 24)
                    self.assertAlmostEqual(weight.item(), .48 if target.any() else .6)
            self.assertEqual(variant.call_count, 1)

    def test_first_epoch_restart_and_drift(self):
        cfg = dict(epochs=2, workers=0, seed=43, dataset_sha256="known")
        self.out.mkdir()
        data.write_json(self.out / "config.json", cfg)
        self.assertIsNone(pipeline._open_run(self.out, dict(cfg, workers=1), resume=True))
        for changed in (dict(seed=44), dict(dataset_sha256="different"), dict(epochs=1)):
            with self.assertRaisesRegex(ValueError, "changed"):
                pipeline._open_run(self.out, dict(cfg, **changed), resume=True)
        data.write_json(self.out / "fit.json", {"best_epoch": 3})
        with self.assertRaisesRegex(ValueError, "Missing last.pt"):
            pipeline._open_run(self.out, cfg, resume=True)
        with self.assertRaises(FileExistsError):
            pipeline._open_run(self.out, cfg, resume=False)

    def test_fingerprint_includes_each_source_file(self):
        split = dict(train=["one"], val=["two"], test=["three"])
        index = {"one": {"instance_id": "foreground.png"}}
        root = self.root / "dataset"
        with patch.object(Path, "read_bytes", return_value=b"first") as read:
            original = pipeline._fingerprint(root, split, index)
            self.assertEqual(read.call_count, 2 + 3 * 7 + 1)
        for suffix in ("foreground.png", "splits/split.json", "masks/ignore/two.png", "images/one.png"):
            def changed(path):
                return b"changed" if path.as_posix().endswith(suffix) else b"first"

            with patch.object(Path, "read_bytes", new=changed):
                self.assertNotEqual(pipeline._fingerprint(root, split, index), original)

    def test_cpu_epoch_resume_matches_continuous(self):
        data.write_json(self.root / "audit.json", {})
        sample = (torch.linspace(0, 1, 192).view(3, 8, 8), torch.zeros(3, 8, 8), torch.ones(1, 8, 8), .6)
        split = dict(train=["a"], val=["b"], test=["c"])
        options = dict(batch_size=1, workers=0, seed=43)
        continuous = self.root / "continuous"
        with (patch.object(pipeline, "check_sources"),
              patch.object(data, "load_split", return_value=split),
              patch.object(pipeline, "_fingerprint", return_value="mock"),
              patch.object(learning, "pretrained_path", return_value="mock"),
              patch.object(learning, "device_for", return_value=torch.device("cpu")),
              patch.object(learning, "ResNetUNet", _SmallModel),
              patch.object(learning, "TowelDataset", return_value=[sample]),
              patch.object(pipeline, "_Variants", return_value=[sample]),
              patch.object(learning, "plot_history")):
            pipeline.train(self.root, continuous, epochs=2, resume=False, **options)
            pipeline.train(self.root, self.out, epochs=1, resume=False, **options)
            pipeline.train(self.root, self.out, epochs=2, resume=True, **options)
            expected = learning.load_checkpoint(continuous / "last.pt")
            got = learning.load_checkpoint(self.out / "last.pt")
            self.assertEqual(expected["history"], got["history"])
            for key, value in expected["model"].items():
                self.assertTrue(torch.equal(value, got["model"][key]))
            self.assertEqual(got["fit"]["peak_allocated_bytes"], 0)
            self.assertEqual(learning.load_checkpoint(self.out / "best.pt")["epoch"], got["best_epoch"])
            modified = (self.out / "best.pt").stat().st_mtime_ns
            pipeline._open_run(self.out, got["config"], resume=True)
            self.assertEqual((self.out / "best.pt").stat().st_mtime_ns, modified)
