"""Simulator-independent adapter for externally rendered, visibility-aware samples."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import data


@dataclass
class SimulationFrame:
    rgb: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    corner: np.ndarray
    ignore: np.ndarray | None = None
    parent_sample_id: str | None = None
    instance_id: str | None = None
    uv_coordinate: str | None = None
    mesh: str | None = None
    extra: dict = field(default_factory=dict)


class SimulationSource(Protocol):
    def frames(self) -> Iterable[SimulationFrame]: ...


def import_frame(root, frame: SimulationFrame):
    """Masks must already exclude invisible material. Paths in metadata are references."""
    rgb = frame.rgb
    sid = data.sample_id(rgb)
    # A directory scan per frame is quadratic for large simulation imports.
    if data._path(root, sid, "metadata").exists():
        raise ValueError(f"Refusing to replace annotations for {sid}")
    if frame.parent_sample_id is not None and not data._path(root, frame.parent_sample_id, "metadata").is_file():
        raise ValueError("Import the parent frame first")
    masks = {}
    for key in data.LAYERS:
        a = getattr(frame, key)
        if a is None and key == "ignore":
            a = np.zeros(rgb.shape[:2], np.uint8)
        if a.shape != rgb.shape[:2] or not np.isin(a, [0, 1, 255]).all():
            raise ValueError(f"Expected a binary {key} mask at RGB resolution")
        masks[key] = (a != 0).astype(np.uint8) * 255
    meta = {
        "sample_id": sid,
        "source": "simulation",
        "review_status": "pending",
        "parent_sample_id": frame.parent_sample_id,
        "label_source": "simulation",
        "generation_prompt": None,
        "image_size": list(rgb.shape[1::-1]),
        "instance_id": frame.instance_id,
        "uv_coordinate": frame.uv_coordinate,
        "mesh": frame.mesh,
        "simulation": frame.extra,
    }
    return data.save_sample(Path(root), rgb, masks, data.from_masks(masks), meta)


def import_simulation(root, source: SimulationSource):
    return [import_frame(root, frame) for frame in source.frames()]
