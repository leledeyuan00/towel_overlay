import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from towel_features import data, mesh_dataset
from towel_features.learning import TowelDataset, prepare


class MeshDatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        atlas = np.full((64, 90, 3), 215, np.uint8)
        texture = {"atlas_rgb_sha256": hashlib.sha256(atlas.tobytes()).hexdigest()}
        fake = patch.object(mesh_dataset.terry, "build_texture", return_value=(atlas, texture))
        fake.start()
        self.addCleanup(fake.stop)

    def generate(self, count):
        return mesh_dataset.generate_mesh(self.root, None, count=count, size=192)

    def test_roundtrip_split_and_rgb_only_loader(self):
        self.generate(1)
        first = data.list_ids(self.root)[0]
        result = self.generate(5)
        self.assertEqual(result["samples"], 5)
        self.assertGreaterEqual(result["multi_layer_images"], 1)
        self.assertLess(result["max_depth_error_m"], 1e-7)
        self.assertLess(result["max_uv_error"], 1e-8)
        self.assertTrue((self.root / "audit/page_01.jpg").is_file())
        self.assertEqual(mesh_dataset.validate_mesh(self.root), result)
        parts = data.split(self.root, source="simulation")
        self.assertEqual([len(v) for v in parts.values()], [3, 1, 1])
        self.assertEqual(data.validate(self.root), 5)
        self.assertIn(first, data.list_ids(self.root))
        cfg = data.read_json("configs/train_unet.json")
        cfg["size"] = 192
        ds = TowelDataset(self.root, parts["train"], cfg)
        rgb, masks, _, meta = data.load_sample(self.root, ds.ids[0])
        self.assertEqual(meta["review_status"], "pending")
        image, target, valid, weight = ds[0]
        np.testing.assert_array_equal(image.numpy(), prepare(rgb, 192)[0].numpy())
        for i, k in enumerate(("outer", "inner", "corner")):
            np.testing.assert_array_equal(target[i].numpy(), masks[k] > 0)
        self.assertTrue(valid.all())
        self.assertEqual(weight, cfg["review_weight"]["pending"])
        with self.assertRaisesRegex(ValueError, "unsplit"):
            self.generate(6)

    def test_replay_rejects_consistent_but_wrong_label_and_uv(self):
        self.generate(1)
        sid, = data.list_ids(self.root)
        rgb, masks, _, meta = data.load_sample(self.root, sid)
        masks["corner"][0, 0] = 255
        data.save_sample(self.root, rgb, masks, data.from_masks(masks), meta)
        self.assertEqual(data.validate(self.root), 1)
        with self.assertRaisesRegex(ValueError, "mask or corner"):
            mesh_dataset.validate_mesh(self.root)
        mesh = self.root / meta["mesh"]
        with np.load(mesh) as archive:
            arrays = dict(archive)
        arrays["uv"][1] = 0
        np.savez_compressed(mesh, **arrays)
        with self.assertRaisesRegex(ValueError, "changed UV"):
            mesh_dataset.validate_mesh(self.root)

    def test_preserve_foreign_data_and_require_pilot(self):
        with self.assertRaisesRegex(ValueError, "pilot"):
            self.generate(100)
        data.write_json(self.root / "user.json", {"keep": True})
        with self.assertRaisesRegex(ValueError, "empty"):
            self.generate(1)
        self.assertEqual(data.read_json(self.root / "user.json"), {"keep": True})
        self.assertFalse(data.list_ids(self.root))

    def test_resume_between_scenes_and_reject_wrong_pilot(self):
        scene = mesh_dataset._scene

        def interrupt(root, atlas, config, index):
            if index == 1:
                raise InterruptedError
            return scene(root, atlas, config, index)

        with patch.object(mesh_dataset, "_scene", side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                self.generate(2)
        self.assertEqual(mesh_dataset.validate_mesh(self.root)["samples"], 1)
        self.assertEqual(self.generate(2)["samples"], 2)
        data.write_json(self.root / "audit/check_20.json", {"samples": [{"sample_id": "x"}] * 20})
        with self.assertRaisesRegex(ValueError, "pilot report"):
            self.generate(21)
