import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from towel_features import cloth, cloth_render


@unittest.skipUnless(find_spec("pxr") and find_spec("maillage"), "Requires OpenUSD and Maillage")
class IsaacExportTests(unittest.TestCase):
    def test_folded_usdc_roundtrip(self):
        from pxr import Gf, Usd, UsdGeom

        from docs.isaac_export import make_stage

        rng = np.random.default_rng(42)
        rest, faces, uv, _ = cloth.canonical()
        xyz, _ = cloth.deform(rest, uv, "partial_fold", rng)
        view = cloth_render.make_camera(xyz, 640, rng)
        stage = make_stage(xyz, faces, uv, view, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "fold.usdc")
            self.assertTrue(stage.GetRootLayer().Export(path))
            stage = Usd.Stage.Open(path)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1.0)

            mesh = UsdGeom.Mesh.Get(stage, "/World/Towel")
            self.assertTrue(mesh.GetDoubleSidedAttr().Get())
            self.assertEqual(mesh.GetSubdivisionSchemeAttr().Get(), UsdGeom.Tokens.none)
            np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel())
            st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            self.assertEqual(st.GetInterpolation(), UsdGeom.Tokens.vertex)
            np.testing.assert_allclose(st.ComputeFlattened(), np.c_[uv[:, 0], 1 - uv[:, 1]], atol=1e-7)

            normals = np.asarray(mesh.GetNormalsAttr().Get())
            self.assertEqual(mesh.GetNormalsInterpolation(), UsdGeom.Tokens.vertex)
            self.assertEqual(normals.shape, xyz.shape)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
            self.assertLess(normals[:, 2].min(), -0.9)
            self.assertGreater(normals[:, 2].max(), 0.9)

            camera = UsdGeom.Camera.Get(stage, "/World/Camera").GetCamera()
            self.assertEqual(camera.projection, Gf.Camera.Orthographic)
            frustum = camera.frustum
            points = np.asarray(mesh.GetPointsAttr().Get())
            world = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            # Gf row vectors use -Z forward; image coordinates use +Y down.
            eye = np.c_[points, np.ones(len(points))] @ np.asarray(world * frustum.ComputeViewMatrix())
            clip = eye @ np.asarray(frustum.ComputeProjectionMatrix())
            ndc = clip[:, :3] / clip[:, 3:]
            self.assertLess(np.abs(ndc).max(), 1)
            pixels = (ndc[:, :2] * [1, -1] + 1) * view["size"] / 2 - 0.5
            expected = cloth_render.project(xyz, view)
            np.testing.assert_allclose(pixels, expected[:, :2], rtol=0, atol=1e-4)
            np.testing.assert_allclose(-eye[:, 2], expected[:, 2], rtol=0, atol=1e-7)
