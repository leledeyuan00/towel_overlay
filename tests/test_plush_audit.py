import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from docs import plush_audit as audit
from towel_features import cloth, cloth_render, data, plush


class PlushPublishingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        for name in ("physics", "rgb", "instances", "silhouette", "scenes"):
            (root / name).mkdir()
        rest = cloth.canonical()[0]
        camera = dict(size=192, pixels_per_m=260., origin_m=[.28, .2, 1],
                      world_to_camera=np.diag([1., -1., -1.]).tolist())
        scenes = []
        for i in range(3):
            mid = rest + [0., 0., i * .001]
            shell, faces, uv = plush.shell_mesh(mid, .004)
            hits = cloth_render.rasterize(cloth_render.project(shell, camera), faces, 192)
            ids = np.zeros((192, 192), np.uint8)
            ids.flat[hits.pixel] = 1
            meta = dict(camera=camera, family="local", background="warm_table",
                        close=False, thickness_m=.004)
            data.write_json(root / f"physics/{i:03}.json", meta)
            np.savez(root / f"physics/{i:03}.npz", mid=mid, shell=shell, triangles=faces, uv=uv)
            scene = f"scenes/{i:03}.usdc"
            (root / scene).write_bytes(bytes([i]))
            sid = f"plush_{i:03}"
            scenes.append(dict(index=i, camera=camera, scene=scene, sample_id=sid))
            images = {}
            for name, pixels in (("instances", ids), ("silhouette", ids * 255),
                                 ("rgb", np.repeat(ids[..., None] * (160 + i), 3, axis=2))):
                path = root / f"{name}/{i:03}.png"
                Image.fromarray(pixels).save(path)
                images[name] = audit.digest(path)
            inputs = dict(sample_id=sid, textures={}, scene=audit.digest(root / scene))
            data.write_json(root / f"captures/{i:03}.json",
                            dict(mode="RealTimePathTracing", inputs=inputs, images=images))
        data.write_json(root / "scenes.json", scenes)

    def run_audit(self, *args):
        with patch("sys.argv", ["audit", "--root", str(self.root), "--count", "3",
                                "--workers", "1", *args]):
            audit.main()

    def test_staged_retrial(self):
        root = self.root
        args = ("--staged", "--version", "V10")
        self.run_audit(*args, "--check-only")
        self.assertFalse(list(root.glob(".dataset-*")))
        self.assertFalse((root / "audit.json").exists())
        link = os.link

        def interrupted(source, destination):
            if source.name == "INDEX.md":
                raise OSError("interrupted")
            link(source, destination)

        with patch.object(audit.os, "link", interrupted), self.assertRaisesRegex(OSError, "interrupted"):
            self.run_audit(*args)
        self.assertFalse((root / "dataset").exists())
        staging = next(root.glob(".dataset-*"))
        self.assertTrue((root / "rgb_3.zip").is_file())
        self.run_audit(*args)
        self.assertTrue(staging.is_dir())
        self.assertEqual(data.validate(root / "dataset"), 3)
        self.assertIn("V10", (root / "INDEX.md").read_text(encoding="utf8"))
        with ZipFile(root / "rgb_3.zip") as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(len(archive.namelist()), 3)
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            self.run_audit(*args)

    def test_refuses_conflicting_report(self):
        report = self.root / "INDEX.md"
        report.write_bytes(b"notes")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.run_audit("--staged")
        self.assertEqual(report.read_bytes(), b"notes")
        self.assertFalse((self.root / "dataset").exists())
        self.assertFalse((self.root / "audit.json").exists())

    def test_legacy(self):
        self.run_audit()
        self.assertIn("V9", (self.root / "INDEX.md").read_text(encoding="utf8"))
        self.assertEqual(data.validate(self.root / "dataset"), 3)
