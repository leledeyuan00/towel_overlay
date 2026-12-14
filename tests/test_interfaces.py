import tempfile
import unittest
from pathlib import Path

import numpy as np

from towel_features import data, simulation
from towel_features.geometry import geometry
from towel_features.template_matching import BatchTemplate
from towel_features.topology import EdgeGraph


class InterfaceTests(unittest.TestCase):
    def test_template_and_fragment_identity(self):
        template = BatchTemplate.load(
            Path(__file__).parents[1] / "templates/example_towel/template.yaml"
        )
        self.assertIsNone(template.dimensions.length_mm)
        probs = {k: np.zeros((64, 100), np.float32) for k in ("outer", "inner", "corner")}
        probs["outer"][15:20, 10:90] = 1
        probs["inner"][20:24, 10:90] = 1
        probs["corner"][16:20, 10:14] = 1
        result = geometry(probs)
        graph = EdgeGraph.from_prediction(result)
        self.assertTrue(graph.edges)
        self.assertEqual(len(graph.nodes), len(graph.edges) * 2 + 1)
        for edge in result["edges"]:
            fragment = graph.edges[edge["edge_id"]]
            self.assertEqual(fragment["edge_type"], "unknown")
            self.assertEqual(fragment["polyline"], edge["polyline"])

    def test_adapter_roundtrip(self):
        rgb = np.zeros((10, 10, 3), np.uint8)
        m = np.eye(10, dtype=bool)
        frame = simulation.SimulationFrame(rgb, m, ~m, m, mesh="mesh.obj")
        with tempfile.TemporaryDirectory() as root:
            sid = simulation.import_frame(root, frame)
            self.assertEqual(data.validate(root), 1)
            _, masks, _, meta = data.load_sample(root, sid)
            self.assertTrue(np.array_equal(masks["outer"], m * 255))
            self.assertFalse(masks["ignore"].any())
            self.assertEqual(meta["mesh"], "mesh.obj")
            with self.assertRaises(ValueError):
                simulation.import_frame(root, frame)
            frame.rgb[0] = 1
            frame.corner = m[:2]
            with self.assertRaises(ValueError):
                simulation.import_frame(root, frame)
