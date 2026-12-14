"""Local, conservative 2-D geometry. No inferred instance links or robot actions."""

from itertools import pairwise

import cv2
import numpy as np


def suppress_frame(probs, threshold=0.5, border_fraction=0.06):
    """Remove foreground connected to the crop line, only within a narrow rim.

    A real hem may also meet the image border. Don't propagate the exclusion
    into the rest of that component in the image interior.
    """
    if not 0 <= border_fraction < 0.5:
        raise ValueError("border_fraction must be in [0, .5)")
    h, w = probs["outer"].shape
    rim = round(min(h, w) * border_fraction)
    if not rim:
        return probs
    fg = np.maximum.reduce(list(probs.values())) >= threshold
    fg[rim:-rim, rim:-rim] = False
    _, labels = cv2.connectedComponents(np.uint8(fg))
    touch = max(1, round(0.006 * min(h, w)))
    ids = np.unique(
        np.concatenate(
            [a.ravel() for a in (labels[:touch], labels[-touch:], labels[:, :touch], labels[:, -touch:])]
        )
    )
    rejected = np.isin(labels, ids[ids > 0])
    return {k: np.where(rejected, 0.0, v) for k, v in probs.items()}


def _chains(skeleton):
    """Split the skeleton at junctions. Never bridge disconnected components."""
    points = set(zip(*np.nonzero(skeleton.T)))
    graph = {}
    for x, y in sorted(points):
        # Suppress diagonals which would cut an existing right-angle path.
        graph[x, y] = [
            (x + i, y + j)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (i or j)
            and (x + i, y + j) in points
            and not (i * j and ((x + i, y) in points or (x, y + j) in points))
        ]
    visited = set()
    for p in sorted(graph, key=lambda k: len(graph[k]) == 2):
        for q in graph[p]:
            if (p, q) in visited:
                continue
            path = [p, q]
            visited.update(((p, q), (q, p)))
            while len(graph[path[-1]]) == 2:
                a, b = graph[path[-1]]
                prev = path[-1]
                cur = a if b == path[-2] else b
                if (prev, cur) in visited:
                    break
                visited.update(((cur, prev), (prev, cur)))
                path.append(cur)
            if len(path) >= 7:
                yield np.float32(path)


def _inward(points, tangent, outer, inner, components, distance, threshold):
    """Require a nearby inner component on one consistent side of several normals."""
    h, w = inner.shape
    normal = np.array([-tangent[1], tangent[0]])
    radii = np.arange(1, distance + 1)
    scores = []
    for sign in (-1, 1):
        xy = np.rint(points[:, None] + normal * sign * radii[:, None]).astype(int)
        x, y = xy.transpose(2, 0, 1)
        valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        hit = valid & (inner[y, x] >= threshold) & (inner[y, x] > outer[y, x])
        # Reject gaps between bands and intervening outer bands.
        gap = (outer[y, x] < threshold) & ~hit
        hit &= gap.cumsum(axis=1) <= max(1, distance // 10)
        rows = np.flatnonzero(hit.any(axis=1))
        if not len(rows):
            scores.append(0.0)
            continue
        col = hit.argmax(axis=1)[rows]
        ids = components[y[rows, col], x[rows, col]]
        common = ids == np.bincount(ids).argmax()
        conf = inner[y[rows, col], x[rows, col]]
        scores.append(float(common.sum() / len(points) * conf[common].mean()))
    if max(scores) < threshold * 0.7 or min(scores) >= 0.45 * max(scores):
        return None, 0.0
    return (normal if scores[1] > scores[0] else -normal).tolist(), max(scores) - min(scores)


def geometry(probs, threshold=0.5, max_distance=None, offset_px=12, max_candidates=8):
    from skimage.morphology import skeletonize

    outer, inner, corner = (probs[k] for k in ("outer", "inner", "corner"))
    h, w = outer.shape
    scale = min(1.0, 512 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))

    def small(p):
        return cv2.resize(p, size, interpolation=cv2.INTER_AREA)

    outer, inner, corner = map(small, (outer, inner, corner))
    _, ids = cv2.connectedComponents(np.uint8(inner >= threshold))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(np.uint8(corner >= threshold))
    corners = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 4:
            continue
        region = np.s_[y : y + bh, x : x + bw]
        confidence = float(corner[region][labels[region] == i].mean())
        corners.append(
            {"corner_id": f"c{i}", "point": (centers[i] / scale).tolist(), "confidence": confidence}
        )
    skeleton = skeletonize(outer >= threshold)
    distance = max(2, int((max_distance if max_distance is not None else 0.055 * min(h, w)) * scale))
    edges, candidates = [], []
    for chain in _chains(skeleton):
        # Keep curves local so one tangent is meaningful even on curved cloth.
        cuts = np.linspace(0, len(chain) - 1, int(np.ceil(len(chain) / 32)) + 1).astype(int)
        for a, b in pairwise(cuts):
            part = chain[a : b + 1]
            tangent = part[-1] - part[0]
            if np.linalg.norm(tangent) < 0.55 * len(part):
                continue
            tangent /= np.linalg.norm(tangent)
            points = part[np.linspace(1, len(part) - 2, 5).astype(int)]
            direction, reliability = _inward(points, tangent, outer, inner, ids, distance, threshold)
            x, y = points.astype(int).T
            edge_conf = float(outer[y, x].mean())
            mid = points[2] / scale
            length = float(np.linalg.norm(np.diff(part, axis=0), axis=1).sum() / scale)
            poly = cv2.approxPolyDP(part, 1, False)[:, 0] / scale
            edge = {
                "edge_id": f"e{len(edges)}",
                "polyline": poly.tolist(),
                "endpoints": poly[[0, -1]].tolist(),
                "pixel_length": length,
                "local_tangent": tangent.tolist(),
                "inward_direction": direction,
                "direction_confidence": reliability,
                "confidence": edge_conf,
                "point": mid.tolist(),
            }
            edges.append(edge)
            if direction is None:
                continue
            p = mid + np.array(direction) * offset_px
            if not (0 <= p[0] < w and 0 <= p[1] < h):
                continue
            u, v = np.minimum(np.rint(p * scale).astype(int), np.array(size) - 1)
            if max(outer[v, u], inner[v, u]) < threshold:
                continue
            score = reliability * edge_conf * (0.8 + 0.2 * float(corner[y, x].max()))
            candidates.append(
                {
                    "edge_id": edge["edge_id"],
                    "point": p.tolist(),
                    "direction": direction,
                    "confidence": score,
                }
            )
    kept = []
    for c in sorted(candidates, key=lambda c: -c["confidence"]):
        if len(kept) >= max_candidates:
            break
        if all(np.linalg.norm(np.subtract(c["point"], v["point"])) > 0.055 * min(w, h) for v in kept):
            kept.append(c)
    return {"edges": edges, "corners": corners, "grasps": kept}
