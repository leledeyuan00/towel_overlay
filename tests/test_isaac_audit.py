import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from docs.isaac_audit import audit
from docs.isaac_render import digest
from towel_features import cloth_render, data, mesh_dataset


class IsaacAuditTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.source = Path(workspace.name) / "source"
        self.output = Path(workspace.name) / "render"
        self.target = self.output / "dataset"
        self.rgb = self.output / "rgb"
        self.silhouette = self.output / "silhouette"
        self.rgb.mkdir(parents=True)
        self.silhouette.mkdir()
        (self.output / "scenes").mkdir()
        for name in ("atlas.png", "normal.png"):
            (self.output / name).touch()
        atlas = np.full((48, 64, 3), 215, np.uint8)
        texture = {"atlas_rgb_sha256": hashlib.sha256(atlas.tobytes()).hexdigest()}
        with patch.object(mesh_dataset.terry, "build_texture", return_value=(atlas, texture)):
            mesh_dataset.generate_mesh(self.source, None, count=3, size=192)
        self.parts = data.split(self.source)
        scenes = []
        for i, sid in enumerate(data.read_json(self.source / "mesh_config.json")["sample_ids"]):
            rgb, _, _, meta = data.load_sample(self.source, sid)
            scene = meta["simulation"]
            with np.load(self.source / meta["mesh"]) as archive:
                screen = cloth_render.project(archive["xyz"], scene["camera"])
                surface = cloth_render.rasterize(screen, archive["faces"], 192)
            mask = np.zeros((192, 192), np.uint8)
            mask.flat[surface.pixel] = 190
            mask.flat[surface.pixel[0]] = 0
            Image.fromarray(mask).save(self.silhouette / f"{i:03}.png")
            Image.fromarray(rgb // 2).save(self.rgb / f"{i:03}.png")
            (self.output / f"scenes/{i:03}.usdc").touch()
            self.capture(i, sid)
            scenes.append(dict(sample_id=sid, index=i, kind=scene["deformation"]["kind"],
                               camera=scene["camera"]))
        data.write_json(self.output / "scenes.json", scenes)

    def capture(self, i, sid):
        inputs = dict(sample_id=sid, version="test", exposure=9,
                      silhouette="instance_id_segmentation_fast",
                      scene=digest(self.output / f"scenes/{i:03}.usdc"),
                      textures={k: digest(self.output / k) for k in ("atlas.png", "normal.png")})
        images = {k: digest(self.output / k / f"{i:03}.png") for k in ("rgb", "silhouette")}
        data.write_json(self.output / f"captures/{i:03}.json",
                        dict(inputs=inputs, images=images, mode="RealTimePathTracing"))

    def test_partial_check_import_and_preserve_review(self):
        audit(self.source, self.output, 1, check_only=True)
        self.assertFalse(self.target.exists())
        audit(self.source, self.output, 1)
        summary = audit(self.source, self.output, 3)
        self.assertEqual(summary["split_counts"], {"train": 1, "test": 1, "val": 1})
        self.assertEqual(data.validate(self.target), 3)
        self.assertTrue((self.output / "overview.jpg").is_file())
        self.assertTrue((self.output / "INDEX.md").is_file())
        for part, ids in data.load_split(self.target).items():
            rgb, masks, _, meta = data.load_sample(self.target, ids[0])
            self.assertIn(meta["simulation"]["source_sample_id"], self.parts[part])
            self.assertEqual(np.count_nonzero(masks["ignore"]), 1)
            self.assertEqual(meta["review_status"], "pending")
            self.assertEqual(data.sample_id(rgb), ids[0])
        meta["review_status"] = "reviewed"
        path = self.target / "metadata" / (ids[0] + ".json")
        data.write_json(path, meta)
        with self.assertRaisesRegex(ValueError, "edited sample"):
            audit(self.source, self.output, 3)
        self.assertEqual(data.read_json(path)["review_status"], "reviewed")

    def test_reject_duplicate_and_displaced_view_before_import(self):
        ids = data.read_json(self.source / "mesh_config.json")["sample_ids"]
        Image.fromarray(data.read_rgb(self.rgb / "000.png")).save(self.rgb / "001.png")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            audit(self.source, self.output, 2)
        self.capture(1, ids[1])
        with self.assertRaisesRegex(ValueError, "duplicate RGB"):
            audit(self.source, self.output, 2)
        mask = self.silhouette / "000.png"
        Image.fromarray(np.roll(data.read_rgb(mask), 4, axis=1)).save(mask)
        self.capture(0, ids[0])
        with self.assertRaisesRegex(ValueError, "IoU"):
            audit(self.source, self.output, 1)
        self.assertFalse(self.target.exists())
