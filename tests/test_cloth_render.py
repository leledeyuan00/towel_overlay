import unittest

import numpy as np

from towel_features import cloth
from towel_features import cloth_render as render


class ClothRenderTests(unittest.TestCase):
    def setUp(self):
        self.size = 17
        self.uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        self.screen = np.column_stack([self.uv * 16, np.full(4, 2.)])
        self.faces = np.array([[0, 1, 2], [2, 3, 0]])
        self.topology = {
            "length": 1., "width": 1., "outer_width": 2 / 16,
            "inner_width": 2 / 16, "corner_radius": 3 / 16,
            "edges": [{"id": f"E{i}"} for i in range(4)],
            "corners": [{"id": f"C{i}", "vertex": i, "uv": uv.tolist()}
                        for i, uv in enumerate(self.uv)],
        }

    def test_shared_diagonal_and_material_bands(self):
        surface = render.rasterize(self.screen, self.faces, self.size)
        np.testing.assert_array_equal(surface.pixel, np.arange(self.size ** 2))
        self.assertFalse(surface.overlap.any())
        self.assertFalse(surface.face.reshape(17, 17).diagonal().any())
        uv = surface.interpolate(self.faces, self.uv)
        y, x = np.indices((17, 17))
        np.testing.assert_allclose(uv, np.column_stack([x.ravel(), y.ravel()]) / 16)
        masks, stats = render.label_surface(
            surface, uv, self.screen, self.faces, self.topology, self.size)
        d = np.minimum.reduce([x, y, 16 - x, 16 - y])
        np.testing.assert_array_equal(masks["outer"], 255 * (d < 2))
        np.testing.assert_array_equal(masks["inner"], 255 * ((d >= 2) & (d < 4)))
        self.assertTrue(all(c["visible"] for c in stats["corners"].values()))
        self.assertEqual(masks["corner"][0, 0], 255)
        self.assertEqual(masks["corner"][2, 2], 255)
        self.assertEqual(masks["corner"][8, 8], 0)

    def test_foreground_interior_hides_hem_and_physical_tip(self):
        # The top triangle covers C0 but not its entire radius-three disk.
        screen = np.vstack([self.screen, [0., 0., 1.], [0., 2., 1.], [2., 0., 1.]])
        faces = np.vstack([self.faces, [4, 5, 6]])
        uv = np.vstack([self.uv, [.4, .4], [.4, .6], [.6, .4]])
        surface = render.rasterize(screen, faces, self.size)
        material = surface.interpolate(faces, uv)
        masks, stats = render.label_surface(
            surface, material, screen, faces, self.topology, self.size)
        self.assertEqual(stats["overlap_px"], 6)
        self.assertFalse(stats["corners"]["C0"]["visible"])
        self.assertEqual(stats["corners"]["C0"]["pixels"], 0)
        self.assertEqual(masks["corner"][0, 3], 0)
        self.assertEqual(masks["outer"][0, 3], 255)
        self.assertEqual(masks["corner"][0, 16], 255)
        covered = surface.pixel[surface.overlap]
        np.testing.assert_allclose(surface.depth[surface.overlap], 1.)
        for key in ("outer", "inner", "corner"):
            self.assertFalse(masks[key].flat[covered].any())

    def test_grazing_faces_and_backside_rgb_uv(self):
        edge_on = self.screen.copy()
        edge_on[:, 0] = 4
        self.assertFalse(render.rasterize(edge_on, self.faces, self.size).pixel.size)
        self.assertTrue(np.isinf(render.ray_depths(edge_on, self.faces, [[4, 3]])[0]))

        # Asymmetric atlas: red on the right, green at the bottom.
        atlas = np.zeros((8, 8, 3), np.uint8)
        atlas[:, 4:, 0] = 200
        atlas[4:, :, 1] = 200
        xyz = self.screen * [1., -1., 0.]
        camera = {"size": self.size, "pixels_per_m": 1., "origin_m": [8., -8., 2.],
                  "world_to_camera": np.diag([1., -1., -1.])}
        screen = render.project(xyz, camera)
        np.testing.assert_allclose(screen, self.screen)
        for faces in (self.faces, self.faces[:, ::-1]):
            surface = render.rasterize(screen, faces, self.size)
            uv = surface.interpolate(faces, self.uv)
            rgb = render.shade(surface, uv, xyz, faces, camera, atlas, seed=10)
            self.assertGreater(rgb[4, 12, 0], 150)
            self.assertLess(rgb[4, 12, 1], 10)
            self.assertGreater(rgb[12, 4, 1], 150)
            self.assertLess(rgb[12, 4, 0], 10)

    def test_fold_depth_matches_independent_rays(self):
        rng = np.random.default_rng(832)
        vertices, faces, uv, _ = cloth.canonical()
        xyz, _ = cloth.deform(vertices, uv, "partial_fold", rng)
        camera = render.make_camera(xyz, 160, rng)
        screen = render.project(xyz, camera)
        surface = render.rasterize(screen, faces, camera["size"])
        for selected in (surface.overlap, ~surface.overlap):
            self.assertTrue(selected.any())
            indices = rng.choice(np.flatnonzero(selected), 30, replace=False)
            y, x = np.divmod(surface.pixel[indices], camera["size"])
            rays = render.ray_depths(screen, faces, np.column_stack([x, y]))
            np.testing.assert_allclose(rays, surface.depth[indices], atol=1e-9, rtol=0)
