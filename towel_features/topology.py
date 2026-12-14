"""Stage 2 unconnected observations and future reasoning contract."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from .template_matching import BatchTemplate, TextureMatch


@dataclass
class Decision:
    edge_type: Literal["long", "short", "unknown"] = "unknown"
    confidence: float = 0.0
    evidence: dict = field(default_factory=dict)


@dataclass
class EdgeGraph:
    nodes: dict[str, dict] = field(default_factory=dict)
    edges: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def from_prediction(cls, result):
        """Do not merge coincident endpoints, even with a nearby corner."""
        graph = cls()
        for corner in result["corners"]:
            graph.nodes["corner:" + corner["corner_id"]] = dict(corner, kind="corner")
        for edge in result["edges"]:
            eid = edge["edge_id"]
            ends = [f"end:{eid}:{i}" for i in range(2)]
            for node, point in zip(ends, edge["endpoints"], strict=True):
                graph.nodes[node] = {"kind": "endpoint", "point": point}
            graph.edges[eid] = dict(edge, nodes=ends, edge_type="unknown")
        return graph


class Reasoner(Protocol):
    def classify(
        self, graph: EdgeGraph, template: BatchTemplate, matches: dict[str, TextureMatch]
    ) -> dict[str, Decision]: ...
