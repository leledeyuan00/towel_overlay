import unittest

import numpy as np

from docs.plush_audit import labels
from towel_features import cloth, cloth_render, plush


class PlushTests(unittest.TestCase):
    def test_closed_shell_and_material(self):
        rest, faces, uv, _ = cloth.canonical()
        xyz, triangles, tex = plush.shell_mesh(rest, .004)
        np.testing.assert_allclose(tex[:len(rest)], uv)
        np.testing.assert_array_equal(tex[len(rest):], tex[:len(rest)])
        np.testing.assert_array_equal(triangles[:len(faces)], faces)
        self.assertAlmostEqual(xyz[:, 2].max(), .004, places=6)
        edges = np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=2).reshape(-1, 2)
        counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1]
        self.assertTrue((counts == 2).all())
        self.assertFalse(cloth._self_intersects(xyz.astype(float), triangles))

    def test_corner_cropping_is_not_occlusion(self):
        rest = cloth.canonical()[0]
        xyz, triangles, uv = plush.shell_mesh(rest, .004)
        for scale, visible in [(360., 4), (820., 0)]:
            camera = dict(size=240, pixels_per_m=scale, origin_m=[.28, .2, 1],
                          world_to_camera=np.diag([1., -1., -1.]))
            screen = cloth_render.project(xyz, camera)
            hits = cloth_render.rasterize(screen, triangles, 240)
            mask = np.zeros((240, 240), bool)
            mask.flat[hits.pixel] = True
            layers, result = labels(xyz, triangles, uv, camera, mask)
            self.assertEqual(result["visible_tips"], visible)
            self.assertEqual(layers["corner"].any(), bool(visible))
            self.assertFalse(result["hidden"])
            self.assertEqual(list(result["corners"].values()).count("cropped"), 4 - visible)
            with self.assertRaises(ValueError):
                labels(xyz, triangles, uv, camera, ~mask)

    def test_flat_or_unsettled_rejected(self):
        rest = cloth.canonical()[0]
        self.assertEqual(plush.settle(({}, rest, 0.)), "motion_or_flat")
        self.assertEqual(plush.settle(({}, rest + [0., 0., .04], .1)), "motion_or_flat")
