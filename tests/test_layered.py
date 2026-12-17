from collections import Counter
import unittest

import numpy as np

from docs import layered, pipeline
from docs.prelabel_compare import Totals
from towel_features import data


class LayeredTests(unittest.TestCase):
    def test_production_plan(self):
        jobs = layered.plan(10000, 10231)
        self.assertEqual(jobs, layered.plan(10000, 10231))
        self.assertEqual(Counter(j[1] for j in jobs), dict(train=7000, val=1500, test=1500))
        self.assertEqual(Counter(j[2] for j in jobs), {k: v*100 for k, v in layered.QUOTAS.items()})
        self.assertEqual(len(set(j[-1] for j in jobs)), 10000)
        args = pipeline.command("audit", "root", dict(scene="layered", count=10000, seed=10231))
        self.assertIn("docs.layered", args)
        self.assertNotIn("docs.plush_sim", args)

    def test_source_isolation_even_for_combinations(self):
        original = dict(train=["a", "b"], val=["c"], test=["d"])
        split = dict(train=["x"], val=["y"], test=["z"])
        rows = [dict(sample_id=split[k][0], part=k, sources=original[k].copy()) for k in split]
        layered.check_lineage(rows, split, original)
        rows[-1]["sources"].append("b")
        with self.assertRaisesRegex(ValueError, "leaked"):
            layered.check_lineage(rows, split, original)

    def test_only_the_occluded_tip_disappears(self):
        flags = np.full((5, 5), 17, dtype="u1")
        flags[3:] = 33
        owner = np.ones_like(flags)
        owner[1, 1], flags[1, 1] = 2, 1
        corner = layered.retain_tips(flags, owner, [[(1, 1), (2, 4)], []])
        self.assertFalse(corner[:3].any())
        self.assertTrue(corner[3:].all())

    def test_false_positive_count_excludes_ignored_region(self):
        masks = {k: np.zeros((30, 30), np.uint8) for k in data.LAYERS}
        masks["ignore"][0] = 255
        pred = {k: masks["ignore"] > 0 for k in data.LAYERS[:3]}
        total, group = Totals(), Totals()
        total.update(pred, masks, group)
        pred["outer"][3] = True
        total.update(pred, masks, group)
        self.assertEqual(group.scores()["marked_images"], 1)
        self.assertEqual(group.scores()["images"], 2)
        self.assertEqual(group.scores(), total.scores())
