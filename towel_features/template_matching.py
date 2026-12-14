"""Stage 2 batch descriptions and future appearance matching contract."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class Dimensions:
    length_mm: float | None = None
    width_mm: float | None = None
    thickness_mm: float | None = None


@dataclass
class Hem:
    reference_images: list[str] = field(default_factory=list)
    hem_width_mm: float | None = None
    description: str | None = None


@dataclass
class BatchTemplate:
    template_id: str
    dimensions: Dimensions
    long_edge: Hem
    short_edge: Hem
    topology: dict
    full_front: str | None = None
    full_back: str | None = None
    corner: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path):
        text = Path(path).read_text(encoding="utf-8-sig")
        try:
            spec = json.loads(text)
        except json.JSONDecodeError:
            import yaml  # Optional for non-JSON YAML.

            spec = yaml.safe_load(text)
        spec["dimensions"] = Dimensions(**spec["dimensions"])
        for k in ("long_edge", "short_edge"):
            spec[k] = Hem(**spec[k])
        return cls(**spec)


@dataclass
class TextureMatch:
    long_similarity: float | None = None
    short_similarity: float | None = None
    confidence: float = 0.0


class Matcher(Protocol):
    def match(self, rgb: np.ndarray, edge: dict, template: BatchTemplate) -> TextureMatch:
        """Use the Stage 1 fragment and high-resolution, unannotated RGB."""
        ...
