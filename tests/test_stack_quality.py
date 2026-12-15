import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import numpy as np

from towel_features import cloth
from towel_features.stack_quality import check_stack, reject


class StackQualityTests(unittest.TestCase):
    def setUp(self):
        self.flat = cloth.canonical()[0]

    def test_contacts_and_clearances(self):
        v = self.flat
        result = check_stack([v, v + [0, 0, .009], v + [0, 0, .018]])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["contact_pairs"], [[0, 1], [1, 2]])
        self.assertGreaterEqual(result["inter_contacts"], 2 * len(v))
        self.assertEqual(result["self_contacts"], 0)
        self.assertEqual(result["self_intersections"], 0)
        self.assertEqual(result["intersections"], 0)
        self.assertEqual(result["grounded_count"], 2)
        self.assertAlmostEqual(result["min_stretch"], 1)
        self.assertAlmostEqual(result["max_stretch"], 1)
        self.assertEqual(result["degenerate_faces"], 0)
        np.testing.assert_allclose(result["xy_max_m"], [.56, .4])
        self.assertFalse(check_stack([v + [0, 0, .1]])["grounded"])

    def test_crossing_and_coplanar(self):
        v = self.flat
        other = v[:, [2, 1, 0]] + [.143, .005, -.133]
        result = check_stack([v, other])
        self.assertEqual(result["intersecting_pairs"], [[0, 1]])
        self.assertLess(result["min_z_m"], 0)
        self.assertEqual(result["self_intersections"], 0)
        self.assertEqual(check_stack([v, v])["intersections"], 1)
        # Both the cloth boxes and individual triangle boxes overlap.
        slanted = v.copy()
        slanted[:, 2] = .6 * slanted[:, 0]
        slanted[:, 0] *= .8
        result = check_stack([slanted, slanted + [0, 0, .004]])
        self.assertEqual(result["intersections"], 0)
        self.assertGreater(result["inter_contacts"], 0)

    def test_self_fold_separate_from_inter_towel_collision(self):
        folded = self.flat.copy()
        folded[:, 0] = abs(folded[:, 0] - .28)
        result = check_stack([folded, self.flat + [0, 0, .03]])
        self.assertGreater(result["self_contacts"], 0)
        self.assertEqual(result["self_intersecting_ids"], [0])
        self.assertEqual(result["intersections"], 0)
        self.assertEqual(result["inter_contacts"], 0)

    def test_bad_frames_are_not_certified(self):
        v = self.flat
        v[0] = v[1]
        result = check_stack([v])
        self.assertGreater(result["degenerate_faces"], 0)
        self.assertIsNone(result["intersections"])
        self.assertEqual(reject(result, 0), "degenerate")
        for bad in ([], v, [v[:-1]], [v, v[:-1]], [v * np.nan]):
            report = check_stack(bad)
            self.assertFalse(report["finite"])
            json.dumps(report, allow_nan=False)
            self.assertEqual(reject(report, 0), "degenerate")

    def test_drop_acceptance_boundaries(self):
        q = check_stack([self.flat - [.28, .2, 0]])
        self.assertIsNone(reject(q, 0))
        self.assertIsNone(reject(dict(q, min_stretch=.92, max_stretch=1.08, max_z_m=.18), .059))
        for reason, updates in (
            ("crossing", dict(self_intersections=1)),
            ("crossing", dict(intersections=1)),
            ("floor", dict(grounded=False)),
            ("floor", dict(min_z_m=-.0001)),
            ("floor", dict(max_z_m=.181)),
            ("sides", dict(xy_min_m=[-.515, -.2])),
            ("sides", dict(xy_max_m=[.285, .465])),
            ("stretch", dict(min_stretch=.919)),
            ("stretch", dict(max_stretch=1.081)),
        ):
            with self.subTest(updates=updates):
                self.assertEqual(reject(dict(q, **updates), 0), reason)
        for speed in (np.nan, np.inf, .06):
            self.assertEqual(reject(q, speed), "motion")

    def test_reject_disconnected_drop_but_accept_indirect_contact(self):
        v = self.flat - [.28, .2, 0]
        q = check_stack([v, v + [0, 0, .009], v + [0, 0, .018]])
        self.assertIsNone(reject(q, .01))
        q["contact_pairs"].reverse()
        self.assertIsNone(reject(q, .01))
        self.assertEqual(reject(dict(q, contact_pairs=[[1, 2]]), .01), "separate")
        self.assertEqual(reject(dict(q, contact_pairs=[[0, 1]]), .01), "separate")


@unittest.skipUnless(find_spec("warp") and find_spec("warp.sim"), "Requires Warp with warp.sim")
class DropSetupTests(unittest.TestCase):
    def test_seeded_release_does_not_overlap_or_touch_table(self):
        from docs.stack_drop import release

        xyz, names = release(3, np.random.default_rng(94))
        repeat, names2 = release(3, np.random.default_rng(94))
        np.testing.assert_array_equal(xyz, repeat)
        self.assertEqual(names, names2)
        self.assertEqual(xyz.shape, (3, len(cloth.canonical()[0]), 3))
        self.assertGreater(xyz[0, :, 2].min(), .0449)
        self.assertTrue(np.all(xyz[1:, :, 2].min(1) - xyz[:-1, :, 2].max(1) > .0249))

    def test_instance_parameters_and_double_buffer_step(self):
        from docs import stack_drop

        p = dict(stack_drop.PARAMS, dt=.001, drag=.991, edge_ke=.01)
        with (patch.object(stack_drop.wp.sim, "ModelBuilder") as builder,
              patch.object(stack_drop.wp.sim, "VBDIntegrator") as integrate,
              patch.object(stack_drop.wp, "launch") as launch):
            model = builder.return_value.finalize.return_value
            a, b = Mock(), Mock()
            model.state.side_effect = [a, b]
            drop = stack_drop.Drop(2, p)
            self.assertEqual(builder.return_value.add_cloth_mesh.call_count, 2)
            self.assertEqual(builder.return_value.add_cloth_mesh.call_args.kwargs["edge_ke"], p["edge_ke"])
            integrate.assert_called_once_with(model, p["iterations"], handle_self_contact=True)
            drop.step()
            self.assertIs(drop.a, a)
            self.assertIs(drop.b, b)
            self.assertEqual(drop.solver.simulate.call_count, 10)
            self.assertEqual(launch.call_count, 10)
            drop.solver.simulate.assert_called_with(model, b, a, p["dt"])
            self.assertEqual(launch.call_args.kwargs["inputs"], [a.particle_qd, p["drag"]])
