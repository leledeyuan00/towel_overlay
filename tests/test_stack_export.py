import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from towel_features import cloth, cloth_render, data


@unittest.skipUnless(find_spec("pxr") and find_spec("maillage"), "Requires OpenUSD and Maillage")
class StackExportTests(unittest.TestCase):
    def test_background_mesh_and_projection(self):
        from docs.stack_export import BACKGROUNDS, _build, _camera, _verify

        rng = np.random.default_rng(17)
        self.assertEqual(BACKGROUNDS, ("black_belt", "green_belt", "white_table"))
        rest, faces, uv, _ = cloth.canonical()
        lower = rest - np.array([0.32, 0.21, -0.002])
        upper, _ = cloth.deform(rest, uv, "partial_fold", rng)
        upper -= np.array([0.23, 0.17, -0.007])
        xyz = np.stack((lower, upper))
        with tempfile.TemporaryDirectory() as folder:
            for kind in BACKGROUNDS:
                with self.subTest(kind=kind):
                    camera = _camera(xyz, kind, rng)
                    stage = _build(xyz, faces, uv, camera, kind, 100)
                    self.assertTrue(stage.GetPrimAtPath("/World/Set/Surface"))
                    self.assertFalse(stage.GetPrimAtPath("/World/Towel"))
                    self.assertEqual(stage.GetPrimAtPath("/World/Set/Rollers").IsValid(),
                                     kind.endswith("_belt"))
                    path = Path(folder) / f"{kind}.usdc"
                    self.assertTrue(stage.GetRootLayer().Export(str(path)))
                    self.assertLess(_verify(path, xyz, camera, faces, uv), 1e-4)

    def test_closeups_keep_camera_basis_and_crop(self):
        from docs.stack_export import _camera

        rng = np.random.default_rng(12)
        rest = cloth.canonical()[0]
        xyz = (rest - [0.34, 0.15, -0.02])[None]
        angled = np.array([[0, -0.8, 0.6], [-1, 0, 0], [0, -0.6, -0.8]])
        for family in ("crumple", "double_roll", "roll"):
            camera = _camera(xyz, "green_belt", rng, family, angled.tolist())
            np.testing.assert_array_equal(camera["world_to_camera"], angled)
            projected = cloth_render.project(xyz.reshape(-1, 3), camera)
            self.assertTrue((projected[:, :2] > 0).all())
            self.assertTrue((projected[:, :2] < camera["size"]).all())
            fraction = np.ptp(projected[:, :2], axis=0).max() / camera["size"]
            self.assertGreaterEqual(fraction, 0.70)
            self.assertLessEqual(fraction, 0.83)
            xyz[:, :, 1] *= 0.2
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            _camera(xyz, "white_table", rng, "roll", np.ones((3, 3)))

    def test_export_view_order_and_backgrounds(self):
        from docs.stack_export import BACKGROUNDS, export
        from PIL import Image
        import hashlib

        rest, _, _, topology = cloth.canonical()
        xyz = (rest - [0.28, 0.2, -0.002])[None]
        bases = [np.diag([1, -1, -1]).tolist(), np.diag([-1, 1, -1]).tolist()]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = root / "source"
            data.write_json(ref / "topology.json", topology)
            image = np.full((16, 16, 3), 224, np.uint8)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            data.write_json(ref / "mesh_config.json", {"texture": {"atlas_rgb_sha256": digest}})
            Image.fromarray(image).save(ref / "atlas.png")
            for i in range(3):
                meta = {"family": "roll", "camera_bases": bases} if i == 1 else {}
                data.write_json(root / f"physics/{i:03}.json", meta)
                np.savez(root / f"physics/{i:03}.npz", xyz=xyz)
            export(root, 3, source=ref)
            records = data.read_json(root / "scenes.json")
            self.assertEqual([r["background"] for r in records], list(BACKGROUNDS) * 2)
            self.assertEqual([r["family"] for r in records], ["drop", "drop", "roll", "roll", "drop", "drop"])
            self.assertEqual([r["camera"]["world_to_camera"] for r in records[2:4]], bases)
