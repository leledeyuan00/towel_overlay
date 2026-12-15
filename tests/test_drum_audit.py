import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from docs.drum_audit import audit
from docs.isaac_render import digest
from towel_features import data


class PilePreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        for name in ("captures", "scenes", "rgb", "instances", "silhouette"):
            (root / name).mkdir()
        textures = {}
        for name in ("atlas.png", "normal.png", "belt.png"):
            Image.new("RGB", (4, 4)).save(root / name)
            textures[name] = digest(root / name)
        scenes = []
        for i in range(20):
            group, view = divmod(i, 4)
            total = (10, 20, 40, 70, 100)[group]
            scene = dict(index=i, camera={"size": 24}, run_id=f"load_{total:03}_{615 + view}",
                         time_s=6., sample_id=f"pile_{i}", count=total, view=view, phase="pile",
                         background="green_belt", surface_map="belt.png")
            scenes.append(scene)
            usd = root / f"scenes/{i:03}.usdc"
            usd.write_bytes(bytes([i]))
            inputs = dict(version="6.2.0.0", sample_id=scene["sample_id"], exposure=9,
                          textures=textures, scene=digest(usd),
                          silhouette="instance_id_segmentation_fast")
            ids = np.zeros((24, 24), dtype=np.uint8)
            ids[4:10, 4:10], ids[12:18, 12:18] = 1, total
            rgb = np.zeros((24, 24, 3), dtype=np.uint8)
            rgb[ids > 0] = (180, i, 160)
            images = {}
            for key, pixels in (("rgb", rgb), ("instances", ids), ("silhouette", (ids > 0) * 255)):
                path = root / key / f"{i:03}.png"
                Image.fromarray(pixels.astype(np.uint8)).save(path)
                images[key] = digest(path)
            data.write_json(root / f"captures/{i:03}.json",
                            dict(inputs=inputs, mode="RealTimePathTracing", images=images))
        data.write_json(root / "scenes.json", scenes)

    def replace_first(self, key, pixels):
        path = self.root / key / "000.png"
        Image.fromarray(pixels).save(path, compress_level=0)
        capture = self.root / "captures/000.json"
        record = data.read_json(capture)
        record["images"][key] = digest(path)
        data.write_json(capture, record)

    def test_occlusion_preview_and_rgb_archive(self):
        root = self.root
        summary = audit(root, check_only=True)
        self.assertEqual(summary["partially_visible_frames"], 20)
        self.assertEqual(summary["phases"], {"pile": 20})
        self.assertEqual(summary["runs"], 20)
        self.assertEqual(summary["towel_counts"], {str(n): 4 for n in (10, 20, 40, 70, 100)})
        self.assertFalse((root / "audit.json").exists())
        self.assertFalse((root / "rgb_20.zip").exists())
        self.assertEqual(audit(root), summary)
        self.assertFalse((root / "dataset").exists())
        last = data.read_json(root / "audit.json")["frames"][-1]
        self.assertEqual(last["visible_instances"], 2)
        self.assertEqual(last["instance_pixels"], {"1": 36, "100": 36})
        with Image.open(root / "overview.jpg") as image:
            self.assertEqual(image.size, (1630, 2396))
        index = (root / "INDEX.md").read_text(encoding="utf8")
        self.assertEqual(index.count("[RGB]("), 20)
        self.assertNotIn("滚筒", index)
        self.assertNotIn("时间", index)
        self.assertIn("|load_100_618|019|3|", index)
        with ZipFile(root / "rgb_20.zip") as archive:
            self.assertEqual(archive.namelist(), [f"{i:03}.png" for i in range(20)])
            for name in archive.namelist():
                self.assertEqual(archive.read(name), (root / "rgb" / name).read_bytes())

    def test_reject_duplicate_pixels_despite_reencoding(self):
        self.replace_first("rgb", data.read_rgb(self.root / "rgb/001.png"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(self.root)
        self.assertFalse((self.root / "rgb_20.zip").exists())

    def test_reject_checksum_and_capture_mismatch(self):
        for name, error in (("scenes/000.usdc", "scene mismatch"), ("belt.png", "texture"),
                            ("instances/000.png", "checksum"), ("rgb/000.png", "checksum")):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, error):
                    audit(self.root, check_only=True)
                path.write_bytes(original)

    def test_reject_invalid_ids_masks_and_blank_rgb(self):
        ids = np.zeros((24, 24), dtype=np.uint8)
        ids[4:10, 4:10], ids[12:18, 12:18] = 1, 11
        self.replace_first("instances", ids)
        with self.assertRaisesRegex(ValueError, "invalid towel IDs"):
            audit(self.root)
        ids[12:18, 12:18] = 10
        self.replace_first("instances", ids)
        self.replace_first("silhouette", np.zeros_like(ids))
        with self.assertRaisesRegex(ValueError, "silhouette"):
            audit(self.root)
        self.replace_first("instances", np.zeros_like(ids))
        with self.assertRaisesRegex(ValueError, "invalid towel IDs"):
            audit(self.root)
        self.replace_first("rgb", np.zeros((24, 24, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "blank"):
            audit(self.root)

    def test_reject_inconsistent_runs(self):
        path = self.root / "scenes.json"
        scenes = data.read_json(path)
        for key, value in (("count", 20), ("phase", "pour"), ("time_s", 5), ("view", 2)):
            with self.subTest(key=key):
                data.write_json(path, [dict(scenes[0], **{key: value}), *scenes[1:]])
                with self.assertRaisesRegex(ValueError, "invalid final pile"):
                    audit(self.root, check_only=True)
        data.write_json(path, [dict(scenes[0], run_id=scenes[1]["run_id"]), *scenes[1:]])
        with self.assertRaisesRegex(ValueError, "Duplicate run_id"):
            audit(self.root, check_only=True)
