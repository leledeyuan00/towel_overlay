"""Post-segmentation hem matching from a flat, four-corner batch reference."""

from dataclasses import asdict

import cv2
import numpy as np
from scipy.signal import find_peaks

from .geometry import geometry
from .template_matching import BatchTemplate, Dimensions, Hem, TextureMatch
from .topology import Decision


def _hem_spacing(strip):
    """Look for the outer rim and inner row of stitches in a rectified strip."""
    widths = []
    for x in range(0, strip.shape[1] - 79, 80):
        profile = strip[:, x:x + 80].mean(axis=1)
        peaks, props = find_peaks(-profile, prominence=1.8, distance=6)
        if len(peaks) < 2:
            continue
        a, b = sorted(peaks[props["prominences"].argsort()[-2:]])
        if 8 <= a <= 41 and 32 <= b <= 65:
            widths.append(int(b - a))
    return widths


def flat_template(rgb, corners, template_id="flat"):
    """Corners in perimeter order, with the first pair a confirmed long side."""
    src = np.float32(corners)
    if (src.shape != (4, 2) or not np.isfinite(src).all() or not cv2.isContourConvex(src)
            or (src < 0).any() or (src >= rgb.shape[1::-1]).any()):
        raise ValueError("Expected four ordered corners in the reference image")
    sides = np.linalg.norm(np.roll(src, -1, axis=0) - src, axis=1)
    ratio = sides[::2].sum() / sides[1::2].sum()
    if not 1.05 <= ratio <= 5 or sides.min() < 240:
        raise ValueError("Use a well-resolved near-frontal template, long side first")
    w = round(800 * ratio)
    dst = np.float32([[80, 80], [80 + w, 80], [80 + w, 880], [80, 880]])
    flat = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                               cv2.getPerspectiveTransform(src, dst), (w + 160, 960),
                               borderMode=cv2.BORDER_REPLICATE)
    sides = []
    for _ in range(4):
        sides.append(_hem_spacing(flat[50:130, 170:-170]))
        flat = np.rot90(flat)
    # The V5 outer band spans 1/40 of the flat short side. This is a label
    # convention, not a claim that metric dimensions are known at inference.
    fit = {}
    for key, i in (("long", 0), ("short", 1)):
        measurements = sides[i] + sides[i + 2]
        fit[key] = float(np.median(measurements) / 20) if len(measurements) >= 4 else None
    spec = dict(shape="rectangle", corners=src.tolist(), strip_widths=sides, hem_ratios=fit)
    return BatchTemplate(template_id, Dimensions(), Hem(), Hem(), spec)


def _strip(rgb, outer, edge):
    if edge.get("inward_direction") is None or edge["direction_confidence"] < .45:
        return None
    span = min(36., edge["pixel_length"] * .8)
    if span < 13:
        return None
    tangent = np.asarray(edge["local_tangent"])
    normal = np.asarray(edge["inward_direction"])
    pos = edge["point"] + np.linspace(-span / 2, span / 2, 25)[:, None] * tangent
    radius = max(16, round(min(outer.shape) * .05))
    coords = pos[:, None] + np.arange(-radius, radius + 1)[:, None] * normal
    band = cv2.remap(outer, coords.astype(np.float32), None, cv2.INTER_LINEAR) >= .5
    band[:, [0, -1]] = False
    # Ignore nearby, disconnected strips belonging to another layer.
    left = .5 - (~band[:, radius::-1]).argmax(axis=1)
    right = (~band[:, radius:]).argmax(axis=1) - .5
    width = right - left
    good = (width >= 4) & (width < radius * .85) & (left < 0)
    if good.sum() < 16 or np.std(width[good]) > .25 * np.median(width[good]):
        return None
    t = np.arange(0, 1.85, .05)
    depth = left[good, None] + width[good, None] * t
    coords = pos[good, None] + depth[..., None] * normal
    if (coords < 0).any() or (coords >= np.array(outer.shape[::-1]) - 1).any():
        return None
    return cv2.remap(rgb, coords.astype(np.float32), None, cv2.INTER_LINEAR)


class HemMatcher:
    """Use only the predicted outer band for local scale and RGB for the stitch."""

    def __init__(self, outer):
        self.outer = np.asarray(outer, dtype=np.float32)

    def match(self, rgb, edge, template):
        fit = template.topology.get("hem_ratios", {})
        centers = [fit.get(t) for t in ("long", "short")]
        if None in centers or abs(centers[0] - centers[1]) < .25:
            return TextureMatch()
        patch = _strip(rgb, self.outer, edge)
        if patch is None:
            return TextureMatch()
        profile = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).mean(axis=0)
        # Seek a dark stitch relative to both flanks, not the background jump.
        response = np.minimum(profile[:-10], profile[10:]) - profile[5:-5]
        index = int(np.argmax(response[2:23])) + 2
        strength = response[index]
        ratio = (index + 5) / 20
        scores = np.exp(-.5 * ((np.asarray(centers) - ratio) / .27) ** 2)
        confidence = abs(scores[0] - scores[1]) * np.clip((strength - .7) / 3, 0, 1)
        return TextureMatch(float(scores[0]), float(scores[1]), float(confidence))

    def classify(self, rgb, edge, template):
        match = self.match(rgb, edge, template)
        result = Decision(confidence=match.confidence, evidence=asdict(match))
        if match.confidence >= .35:
            result.edge_type = "long" if match.long_similarity > match.short_similarity else "short"
        return result


def classify_edges(rgb, probs, template):
    """Keep Stage 1 edge IDs and allow unknown independently on every fragment."""
    matcher = HemMatcher(probs["outer"])
    records = []
    for edge in geometry(probs)["edges"]:
        decision = matcher.classify(rgb, edge, template)
        records.append(dict(edge, edge_type=decision.edge_type, match=asdict(decision)))
    return records
