import hashlib
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image

from towel_features import cloth, cloth_render, data


@unittest.skipUnless(find_spec("pxr") and find_spec("maillage"), "Requires OpenUSD and Maillage")
class DrumExportTests(unittest.TestCase):
    def test_four_uncropped_views(self):
        from docs.drum_export import _camera

        xyz = np.array([[[0., 0., 0.1], [0., 0.2, 0.01], [0.4, -1., 0.85]]])
        directions = []
        for view in range(4):
            camera = _camera(xyz, dict(view=view))
            basis = np.array(camera["world_to_camera"])
            directions.append(tuple(basis[2]))
            self.assertLess(basis[2, 2], 0)
            projected = cloth_render.project(xyz[0], camera)
            self.assertAlmostEqual(np.ptp(projected[:, :2], axis=0).max(), 640 * 0.87)
            self.assertTrue((projected[:, :2] > 40).all())
            self.assertTrue((projected[:, :2] < 600).all())
        self.assertEqual(len(set(directions)), 4)

    def test_offline_roundtrip(self):
        from docs.drum_export import BACKGROUNDS, export
        from pxr import Usd, UsdGeom

        rest, _, _, topology = cloth.canonical()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ref = root / "ref"
            image = np.full((16, 16, 3), 222, np.uint8)
            sha = hashlib.sha256(image.tobytes()).hexdigest()
            data.write_json(ref / "topology.json", topology)
            data.write_json(ref / "mesh_config.json", {"texture": {"atlas_rgb_sha256": sha}})
            Image.fromarray(image).save(ref / "atlas.png")
            configs = []
            for i in range(4):
                meta = dict(count=2, phase="pile", time_s=6., background=BACKGROUNDS[i % 3],
                            run_id="test", view=i)
                configs.append(meta)
                data.write_json(root / f"physics/{i:03}.json", meta)
                lower = rest + [-0.28, -0.2, 0.002]
                xyz = np.stack((lower, lower + [0.1, -0.18, 0.025]))
                np.savez(root / f"physics/{i:03}.npz", xyz=xyz)
            export(root, 4, source=ref)
            records = data.read_json(root / "scenes.json")
            self.assertEqual(len(records), 4)
            for i, row in enumerate(records):
                with self.subTest(index=i):
                    self.assertEqual(row["stack_id"], i)
                    self.assertEqual({k: row[k] for k in configs[i]}, configs[i])
                    self.assertLess(row["max_reprojection_error_px"], 1e-4)
                    stage = Usd.Stage.Open(str(root / row["scene"]))
                    for name in ("Towel_0", "Towel_1", "Key", "Fill", "Camera"):
                        self.assertTrue(stage.GetPrimAtPath("/World/" + name))
                    support = UsdGeom.Mesh.Get(stage, "/World/Set/Surface")
                    vertices = np.array(support.GetPointsAttr().Get())
                    self.assertTrue((np.abs(vertices[:, :2]) >= 3).all())
                    self.assertTrue((vertices[:, 2] == 0.).all())
                    meshes = {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
                    self.assertEqual(meshes, {"/World/Set/Surface", "/World/Towel_0", "/World/Towel_1"})
            data.write_json(root / "physics/000.json", dict(configs[0], phase="pour"))
            with self.assertRaisesRegex(ValueError, "Invalid pile metadata"):
                export(root, 1, source=ref)
