import hashlib
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image

from towel_features import cloth, cloth_render, data, plush


@unittest.skipUnless(find_spec("pxr") and find_spec("maillage"), "Requires OpenUSD and Maillage")
class PlushExportTests(unittest.TestCase):
    def test_rounded_hem_normals(self):
        from docs.plush_export import _normals

        rest = cloth.canonical()[0]
        shell, triangles, _ = plush.shell_mesh(rest, .004)
        normals = _normals(shell, triangles)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-6)
        np.testing.assert_allclose(normals[1000], [0, 0, 1])
        np.testing.assert_allclose(normals[1000 + len(rest)], [0, 0, -1])
        self.assertLess(normals[24, 1], -.5)
        self.assertGreater(normals[24, 2], .5)

    def test_incremental_cropped_export(self):
        from docs.plush_export import SURFACES, TEXTURES, export
        from pxr import Usd, UsdGeom

        rng = np.random.default_rng(45)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "reference"
            atlas = rng.integers(188, 245, (64, 80, 3), dtype=np.uint8)
            sha = hashlib.sha256(atlas.tobytes()).hexdigest()
            data.write_json(source / "mesh_config.json", {"texture": {"atlas_rgb_sha256": sha}})
            Image.fromarray(atlas).save(source / "atlas.png")
            rest, _, uv, _ = cloth.canonical()
            poses = []
            for i, background in enumerate(SURFACES):
                xyz, _ = cloth.deform(rest, uv, "wave", rng)
                shell, faces, st = plush.shell_mesh(xyz, .003 + .0005*i)
                camera = plush.camera(shell, rng, close=True)
                projection = cloth_render.project(shell, camera)
                self.assertGreater(np.ptp(projection[:, :2], axis=0).max(), camera["size"])
                data.write_json(root / f"physics/{i:03}.json", dict(camera=camera, background=background))
                np.savez(root / f"physics/{i:03}.npz", shell=shell, triangles=faces, uv=st)
                poses.append((shell, faces, camera))
            export(root, 1, source)
            paths = [root / name for name in (*TEXTURES, "scenes/000.usdc")]
            before = [path.stat().st_mtime_ns for path in paths]
            with self.assertRaises(FileNotFoundError):
                export(root, len(SURFACES) + 1, source)
            export(root, len(SURFACES), source)
            self.assertEqual(before, [path.stat().st_mtime_ns for path in paths])
            records = data.read_json(root / "scenes.json")
            self.assertEqual([r["background"] for r in records], list(SURFACES))
            # Hard stops on either side of the verified USD rename.
            data.write_json(root / "scenes.json", records[:1])
            pending = root / "scenes/002.usdc"
            pending.rename(pending.with_suffix(".tmp.usdc"))
            export(root, len(SURFACES), source)
            self.assertEqual(records, data.read_json(root / "scenes.json"))
            self.assertTrue(pending.exists())
            for i, row in enumerate(records):
                shell, faces, camera = poses[i]
                self.assertEqual(row["stack_id"], i)
                self.assertEqual(row["camera"], camera)
                self.assertLess(row["max_reprojection_error_px"], 1e-4)
                stage = Usd.Stage.Open(str(root / row["scene"]))
                meshes = {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
                self.assertEqual(meshes, {"/World/Set/Surface", "/World/Towel_0"})
                mesh = UsdGeom.Mesh.Get(stage, "/World/Towel_0")
                np.testing.assert_array_equal(mesh.GetPointsAttr().Get(), shell)
                np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel())
            data.write_json(root / "physics/000.json", dict(camera=camera, background="warm_table"))
            with self.assertRaisesRegex(ValueError, "Existing frame"):
                export(root, 1, source)
            data.write_json(root / "scenes.json", [])
            with self.assertRaisesRegex(ValueError, "Interrupted frame"):
                export(root, 1, source)
            receipt = root / "scenes/.verified/000.json"
            receipt.rename(receipt.with_suffix(".saved"))
            with self.assertRaisesRegex(ValueError, "Untracked scene"):
                export(root, 1, source)
            Image.fromarray(atlas).save(root / "normal.png")
            with self.assertRaisesRegex(ValueError, "Existing textures"):
                export(root, 1, source)
