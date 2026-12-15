import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from docs.template_edges import evaluate, summarize
from towel_features.data import write_json
from towel_features.hem_match import HemMatcher, flat_template
from towel_features.template_matching import BatchTemplate


class HemMatchingTests(unittest.TestCase):
    corners = [[80, 80], [1200, 80], [1200, 880], [80, 880]]

    def reference(self, long=10, short=25):
        rgb = np.full((960, 1280, 3), 230, np.uint8)
        rgb[[80, 80 + long, 880 - long, 880], 80:1200] = 110
        rgb[80:880, [80, 80 + short, 1200 - short, 1200]] = 110
        return flat_template(rgb, self.corners)

    def setUp(self):
        outer = np.zeros((640, 640), np.float32)
        outer[30:50] = 1
        self.matcher = HemMatcher(outer)
        self.edge = dict(point=[80, 40], inward_direction=[0, 1], local_tangent=[1, 0],
                         direction_confidence=.9, pixel_length=40)
        self.rgb = np.full((640, 640, 3), 220, np.uint8)

    def test_batch_template_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.json"
            write_json(path, asdict(self.reference()))
            fit = BatchTemplate.load(path).topology["hem_ratios"]
        self.assertEqual(fit, {"long": .5, "short": 1.25})

    def test_equal_length_fragments_differ_only_in_seam(self):
        template = self.reference()
        for depth, expected in ((10, "long"), (25, "short")):
            rgb = self.rgb.copy()
            rgb[29 + depth:31 + depth] = 140
            result = self.matcher.classify(rgb, self.edge, template)
            self.assertEqual(result.edge_type, expected)
            self.assertEqual(self.matcher.classify(rgb, self.edge, self.reference(25, 10)).edge_type,
                             "short" if expected == "long" else "long")

    def test_missing_information_abstains(self):
        template = self.reference()
        classify = self.matcher.classify
        self.assertEqual(classify(self.rgb, self.edge, template).edge_type, "unknown")
        self.rgb[39:41] = 140
        self.assertEqual(classify(self.rgb, self.edge, self.reference(10, 10)).edge_type, "unknown")
        for change in (dict(inward_direction=None), dict(pixel_length=8), dict(point=[80, 5])):
            self.assertEqual(classify(self.rgb, self.edge | change, template).edge_type, "unknown")

    def test_bad_corners_rejected(self):
        with self.assertRaises(ValueError):
            flat_template(self.rgb, [[0, 0], [300, 0], [0, 300], [300, 300]])

    def test_missing_and_unmatched_fragments_in_metrics(self):
        truth = np.zeros((100, 100), np.uint8)
        truth[0, :] = 1
        truth[90, :] = 2
        edges = [dict(polyline=[[0, y], [99, y]], edge_type=k)
                 for y, k in [(0, "long"), (45, "long"), (90, "unknown")]]
        stats = summarize(evaluate(edges, truth))
        self.assertEqual(stats["unmatched_long"], 1)
        self.assertEqual(stats["accuracy"], .5)
        self.assertEqual(stats["coverage"], 2 / 3)
        self.assertEqual(stats["correct_coverage_6px"], .5)
        empty = summarize(evaluate([], truth))
        self.assertIsNone(empty["accuracy"])
        self.assertEqual(empty["correct_coverage_6px"], 0)
