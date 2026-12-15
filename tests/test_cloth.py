import json
import unittest

import numpy as np

from towel_features import cloth


class ClothTests(unittest.TestCase):
    def test_material_rings_and_connectivity(self):
        v, f, uv, t = cloth.canonical()
        np.testing.assert_allclose(uv * [t["length"], t["width"]], v[:, :2])
        np.testing.assert_array_equal(uv[[c["vertex"] for c in t["corners"]]],
                                      [[0, 0], [1, 0], [1, 1], [0, 1]])
        directed = np.stack((f, f[:, [1, 2, 0]]), axis=-1).reshape(-1, 2)
        pairs, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
        self.assertEqual(len(v) - len(pairs) + len(f), 1)
        self.assertEqual(counts.max(), 2)
        boundary = set(map(tuple, pairs[counts == 1]))
        for i, (edge, seam) in enumerate(zip(t["edges"], t["seams"], strict=True)):
            self.assertEqual(edge["type"], ["long", "short"][i % 2])
            self.assertEqual(edge["corners"], [f"C{i}", f"C{(i + 1) % 4}"])
            self.assertEqual(edge["id"], seam["edge_id"])
            vertices = edge["vertices"]
            self.assertEqual(vertices[0], t["corners"][i]["vertex"])
            self.assertEqual(vertices[-1], t["corners"][(i + 1) % 4]["vertex"])
            for a, b in zip(vertices, vertices[1:]):
                boundary.remove(tuple(sorted((a, b))))
            self.assertEqual(seam["vertices"][-1], t["seams"][(i + 1) % 4]["vertices"][0])
            axis = 1 - i % 2
            delta = v[seam["vertices"], axis] - v[vertices[0], axis]
            np.testing.assert_allclose(abs(delta), seam["offset"])
        self.assertFalse(boundary)
        self.assertEqual(json.loads(json.dumps(t)), t)
        self.assertEqual(cloth.check_mesh(v, f, v)["connected_components"], 1)

    def test_deformations_reproducible_and_valid(self):
        v, f, uv, _ = cloth.canonical()
        for kind in cloth.KINDS:
            with self.subTest(kind=kind):
                xyz, params = cloth.deform(v, uv, kind, np.random.default_rng(23))
                replay, _ = cloth.deform(v, uv, kind, np.random.default_rng(23))
                other, _ = cloth.deform(v, uv, kind, np.random.default_rng(82))
                self.assertEqual(json.loads(json.dumps(params)), params)
                np.testing.assert_array_equal(replay, xyz)
                self.assertFalse(np.allclose(xyz, other))
                self.assertGreater(np.ptp(xyz[:, 2]), 0.01)
                self.assertEqual(cloth.check_mesh(xyz, f, v)["self_intersections"], 0)
                if kind == "partial_fold":
                    a, b, c = xyz[f].transpose(1, 0, 2)
                    nz = np.cross(b - a, c - a)[:, 2]
                    self.assertLess(nz.min(), 0)
                    self.assertGreater(nz.max(), 0)
        for actual, original in zip((v, f, uv), cloth.canonical()):
            np.testing.assert_array_equal(actual, original)

    def test_mesh_rejects_faults(self):
        v, f, _, _ = cloth.canonical()
        with self.assertRaisesRegex(ValueError, "topology"):
            cloth.check_mesh(v, f[:-1], v)
        with self.assertRaisesRegex(ValueError, "table"):
            cloth.check_mesh(v - [0, 0, 0.001], f, v)
        with self.assertRaisesRegex(ValueError, "stretch"):
            cloth.check_mesh(v * 1.09, f, v)
        collapsed = v.copy()
        collapsed[0] = v[1]
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            cloth.check_mesh(collapsed, f, v)
        folded = v.copy()
        folded[:, 0] = abs(folded[:, 0] - 0.28)
        with self.assertRaisesRegex(ValueError, "self-intersection"):
            cloth.check_mesh(folded, f, v)

    def test_contact_beyond_shared_vertices(self):
        base = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]

        def intersects(extra, second):
            xyz = np.asarray(base + extra, float)
            return cloth._self_intersects(xyz, np.array([(0, 1, 2), second]))

        self.assertTrue(intersects([(0.1, 0.1, 0)], (1, 0, 3)))
        self.assertFalse(intersects([(0.1, -0.1, 0)], (1, 0, 3)))
        self.assertTrue(intersects([(0.2, 0.2, 1), (0.2, 0.2, -1)], (0, 3, 4)))
        self.assertFalse(intersects([(-0.2, 0.2, 1), (-0.2, 0.2, -1)], (0, 3, 4)))
        self.assertTrue(intersects([(0.2, 0.2, 1), (0.2, 0.2, -1), (2, 1, 0)], (3, 4, 5)))
        self.assertTrue(intersects([(0.1, 0.1, 0), (0.1, 0.2, 0), (0.2, 0.1, 0)], (3, 4, 5)))
        self.assertFalse(intersects([(1, 0.2, 0), (0.2, 1, 0), (1, 1, 0)], (3, 4, 5)))
