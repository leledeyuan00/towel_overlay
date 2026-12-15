import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from docs.isaac_render import digest
from docs.stack_audit import BACKGROUNDS, _labels, audit
from towel_features import cloth, data


class StackAuditTests(unittest.TestCase):
    def setUp(self):
        self.view = dict(size=128, pixels_per_m=150, origin_m=[0.28, 0.20, 1.0],
                         world_to_camera=np.diag([1, -1, -1]).tolist(), model="orthographic")
        self.base, _, _, _ = cloth.canonical()

    def pair(self, dx):
        xyz = np.stack([self.base, self.base + [dx / 150, 0, 0.015]])
        # Independent projection for two flat 84 x 60 pixel rectangles.
        observed = np.zeros((128, 128), np.uint8)
        observed[34:94, 22:106] = 1
        observed[34:94, 22 + dx:106 + dx] = 2
        return xyz, observed

    def test_fully_hidden_towel(self):
        xyz, observed = self.pair(0)
        masks, stats = _labels(xyz, self.view, observed)
        self.assertEqual(stats["visible_corners"], 4)
        self.assertEqual(stats["visible_instances"], 1)
        self.assertEqual(stats["overlap_px"], 84 * 60)
        self.assertEqual(stats["instances"][0]["foreground_px"], 0)
        self.assertFalse(any(c["visible"] for c in stats["instances"][0]["corners"].values()))
        self.assertFalse(masks["ignore"].any())
        self.assertTrue(masks["corner"][34, 22] and masks["outer"][34, 22])

    def test_partial_occlusion_and_mismatch(self):
        xyz, observed = self.pair(15)
        masks, stats = _labels(xyz, self.view, observed)
        self.assertEqual(stats["visible_corners"], 6)
        self.assertEqual(stats["visible_instances"], 2)
        self.assertFalse(masks["outer"][64, 105] or masks["inner"][64, 105])
        self.assertEqual(masks["outer"][64, 37], 255)
        self.assertEqual(masks["corner"][34, 105], 0)
        observed[64, 37] = 0
        masks, stats = _labels(xyz, self.view, observed)
        self.assertEqual(stats["ignore_px"], 1)
        self.assertEqual(masks["ignore"][64, 37], 255)
        self.assertEqual(masks["outer"][64, 37], 0)
        with self.assertRaisesRegex(ValueError, "instance alignment"):
            _labels(xyz, self.view, np.where(observed, 3 - observed, 0))

    def folded(self, reveal_tip=False):
        # Tuck both ends below the middle. In the second case a subpixel
        # sliver projects beyond the cover without hitting any pixel centre.
        xyz = self.base.copy()
        u = self.base[:, 0]
        left, right = u < 0.10, u > 0.46
        xyz[left, 0] = 0.20 - u[left]
        xyz[right, 0] = 0.92 - u[right]
        xyz[~(left | right), 2] = 0.02
        if reveal_tip:
            xyz[u == 0, 0] = 0.099
        observed = np.zeros((128, 128), np.uint8)
        observed[34:94, 37:91] = 1
        return xyz[None], observed

    def test_empty_patch_does_not_prove_zero_corners(self):
        for reveal in (False, True):
            xyz, observed = self.folded(reveal)
            masks, stats = _labels(xyz, self.view, observed)
            self.assertFalse(masks["corner"].any())
            self.assertEqual(stats["training_corners"], 0)
            self.assertEqual(stats["zero_corner_frame"], not reveal)
            self.assertEqual(stats["ray_visible_corners"], 2 if reveal else 0)
            self.assertEqual(stats["unsupported_tips"], 2 if reveal else 0)

    def make_captures(self, tumbled=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for folder in ("scenes", "physics", "instances", "rgb", "silhouette"):
            (root / folder).mkdir()
        records = []
        families = ["loose", "tucked", "bundle"] if tumbled else ["drop", "crumple", "double_roll"]
        for i in range(18 if tumbled else 6):
            stack, view = divmod(i, 2)
            if tumbled:
                xyz, observed = self.folded(reveal_tip=(stack % 3 != 2))
            else:
                xyz, observed = self.pair(10 + stack) if stack < 2 else self.folded()
            if not view:
                np.savez_compressed(root / f"physics/{stack:03}.npz", xyz=xyz)
            sid = f"stack_{stack:03}_{view}"
            records.append(dict(index=i, count=len(xyz), view=view, stack_id=stack, camera=self.view,
                                sample_id=sid, background=list(BACKGROUNDS)[i % 3],
                                family=families[stack % 3]))
            scene = root / f"scenes/{i:03}.usdc"
            scene.touch()
            inputs = dict(version="test", exposure=9, sample_id=sid, scene=digest(scene), textures={})
            images = {}
            for name, value in (("rgb", observed * 70 + i), ("instances", observed),
                                ("silhouette", np.uint8(observed > 0) * 255)):
                path = root / name / f"{i:03}.png"
                Image.fromarray(value).save(path)
                images[name] = digest(path)
            data.write_json(root / f"captures/{i:03}.json", dict(
                mode="RealTimePathTracing", inputs=inputs, images=images))
        data.write_json(root / "scenes.json", records)
        return root

    def test_pack_tumbled_rgb_and_strictly_hidden_without_overwriting(self):
        root = self.make_captures(tumbled=True)
        with self.assertRaisesRegex(ValueError, "full dataset audit"):
            audit(root, 18, check_only=True, pack=True)
        result = audit(root, 18, pack=True)
        self.assertEqual(result["families"], dict(loose=6, tucked=6, bundle=6))
        self.assertEqual(result["zero_corner_frames"], 6)
        self.assertEqual(result["multi_visible_frames"], 0)
        index = (root / "INDEX.md").read_text(encoding="utf8")
        self.assertIn("单条烘干", index)
        with Image.open(root / "overview.jpg") as image:
            self.assertEqual(image.size, (3 * 432 + 2 * 12 + 56, 88 + 3 * (432 + 48)))
        for name, ids in (("rgb_18.zip", range(18)), ("no_corners_6.zip", [4, 5, 10, 11, 16, 17])):
            self.assertIn(name, index)
            with ZipFile(root / name) as archive:
                self.assertEqual(archive.namelist(), [f"{i:03}.png" for i in ids])
                for entry in archive.namelist():
                    self.assertEqual(archive.read(entry), (root / "rgb" / entry).read_bytes())
        self.assertEqual(audit(root, 18, pack=True), result)
        with ZipFile(root / "rgb_18.zip", "a") as archive:
            archive.writestr("keep.png", b"user data")
        with self.assertRaisesRegex(ValueError, "does not match audited"):
            audit(root, 18, pack=True)
        with ZipFile(root / "rgb_18.zip") as archive:
            self.assertEqual(archive.read("keep.png"), b"user data")

    def test_import_keeps_views_together_and_refuses_edited_data(self):
        root = self.make_captures()
        target = root / "dataset"
        self.assertEqual(audit(root, 1, check_only=True)["visible_corners"], 6)
        self.assertFalse(target.exists())
        result = audit(root, 6)
        self.assertEqual(result["split_counts"], {"train": 2, "val": 2, "test": 2})
        self.assertEqual(result["backgrounds"], {name: 2 for name in BACKGROUNDS})
        self.assertEqual(result["families"], dict(drop=2, crumple=2, double_roll=2))
        self.assertEqual(result["zero_corner_frames"], 2)
        self.assertEqual(result["warning_frames"], [])
        self.assertTrue((root / "no_corners.jpg").is_file())
        self.assertIn("no_corners.jpg", (root / "INDEX.md").read_text(encoding="utf8"))
        self.assertTrue((root / "overview.jpg").is_file())
        metadata = data.metadata_index(target)
        for split in data.load_split(target).values():
            stack = {metadata[sid]["simulation"]["stack_id"] for sid in split}
            self.assertEqual(len(stack), 1)
            self.assertEqual(len({data.lineage(metadata, sid) for sid in split}), 1)
        sid = next(iter(metadata))
        metadata[sid]["review_status"] = "reviewed"
        data.write_json(target / f"metadata/{sid}.json", metadata[sid])
        with self.assertRaisesRegex(ValueError, "edited sample"):
            audit(root, 6)
