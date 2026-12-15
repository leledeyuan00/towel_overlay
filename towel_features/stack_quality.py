"""Independent, metre-scale checks of final stacked towel configurations."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from . import cloth


_CONTACT = 0.012
_NONLOCAL = 0.04


def reject(quality, speed):
    """Return the first unmet stability or geometry constraint, or None."""
    if not quality["finite"] or quality["degenerate_faces"]:
        return "degenerate"
    if quality["intersections"] or quality["self_intersections"]:
        return "crossing"
    if not quality["grounded"] or quality["min_z_m"] < 0 or quality["max_z_m"] > 0.18:
        return "floor"
    if np.any(np.abs([quality["xy_min_m"], quality["xy_max_m"]]) >= [0.515, 0.465]):
        return "sides"
    if not np.isfinite(speed) or speed >= 0.06:
        return "motion"
    seen = {0}
    for _ in range(quality["count"]):
        for i, j in quality["contact_pairs"]:
            if i in seen or j in seen:
                seen.update((i, j))
    if len(seen) != quality["count"]:
        return "separate"
    if quality["min_stretch"] < 0.92 or quality["max_stretch"] > 1.08:
        return "stretch"
    return None


def _contacts(xyz, rest):
    # Nearby vertices along the same flat material are not self contacts.
    flat = xyz.reshape(-1, 3)
    a, b = cKDTree(flat).query_pairs(_CONTACT, output_type="ndarray").T
    close = np.sum((flat[a] - flat[b]) ** 2, axis=1) < _CONTACT ** 2
    ia, ib = a // len(rest), b // len(rest)
    same = close & (ia == ib)
    offsets = rest[a[same] % len(rest)] - rest[b[same] % len(rest)]
    self_count = np.count_nonzero(np.sum(offsets ** 2, axis=1) >= _NONLOCAL ** 2 - 1e-12)
    across = close & (ia != ib)
    pairs = np.unique(np.column_stack((ia[across], ib[across])), axis=0)
    return int(self_count), int(across.sum()), pairs.tolist()


def _bounds(triangles):
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    return low, high, cKDTree((low + high) / 2), (high - low).max() / 2


def _intersecting_pairs(triangles, normals):
    # Compare two distinct meshes without excluding equal local vertex IDs.
    eps = cloth._EPS
    bounds = [_bounds(tris) for tris in triangles]
    for i, j in combinations(range(len(triangles)), 2):
        low_i, high_i, tree_i, ri = bounds[i]
        low_j, high_j, tree_j, rj = bounds[j]
        if ((high_i.max(axis=0) + eps < low_j.min(axis=0)).any()
                or (high_j.max(axis=0) + eps < low_i.min(axis=0)).any()):
            continue
        pairs = tree_i.sparse_distance_matrix(tree_j, ri + rj + eps, p=np.inf, output_type="ndarray")
        a, b = pairs["i"], pairs["j"]
        keep = ((low_i[a] <= high_j[b] + eps) & (low_j[b] <= high_i[a] + eps)).all(axis=1)
        a, b = a[keep], b[keep]
        if not len(a):
            continue
        # Test all six edges, including coplanar overlap; contacts do not imply
        # a crossing and are never used to cull candidate triangles.
        for src, dst, left, right in ((i, j, a, b), (j, i, b, a)):
            ends = triangles[src][left]
            if any(cloth._hits_triangle(ends[:, [k, (k + 1) % 3]], triangles[dst][right],
                                        normals[dst][right]).any() for k in range(3)):
                yield [i, j]
                break


def check_stack(xyz):
    """Measure a stack of canonical meshes; report failures rather than filtering here.

    Intersection counts refer to towels and towel pairs, contact counts to
    nearby vertex pairs. No claim is made about collisions between frames.
    """
    rest, faces, _, _ = cloth.canonical()
    result = dict(
        finite=False, count=0, min_stretch=None, max_stretch=None,
        min_area_m2=None, degenerate_faces=None, min_z_m=None, max_z_m=None,
        xy_min_m=None, xy_max_m=None, self_intersections=None, intersections=None,
        self_contacts=None, inter_contacts=None, grounded=False, grounded_count=0,
        self_intersecting_ids=[], intersecting_pairs=[], contact_pairs=[],
    )
    try:
        xyz = np.asarray(xyz, np.float64)
    except (TypeError, ValueError):
        return result
    if xyz.ndim != 3 or not len(xyz) or xyz.shape[1:] != rest.shape:
        return result
    result["count"] = len(xyz)
    if not np.isfinite(xyz).all():
        return result
    triangles = xyz[:, faces]
    edges = triangles[:, :, [1, 2, 0]] - triangles
    reference = rest[faces[:, [1, 2, 0]]] - rest[faces]
    stretch = np.linalg.norm(edges, axis=-1) / np.linalg.norm(reference, axis=-1)
    normals = np.cross(edges[:, :, 0], edges[:, :, 1])
    area = np.linalg.norm(normals, axis=2) / 2
    collapsed = int(np.sum(area < cloth._STEP ** 2 * 1e-5))
    low = xyz.min(axis=(0, 1))
    high = xyz.max(axis=(0, 1))
    grounded = xyz[:, :, 2].min(axis=1) <= _CONTACT
    result.update(
        finite=True, min_stretch=float(stretch.min()), max_stretch=float(stretch.max()),
        min_area_m2=float(area.min()), degenerate_faces=collapsed,
        min_z_m=float(low[2]), max_z_m=float(high[2]),
        xy_min_m=low[:2].tolist(), xy_max_m=high[:2].tolist(),
        grounded=bool(grounded.any()), grounded_count=int(grounded.sum()),
    )
    # A collapsed face has no plane normal. Do not certify such stacks as clean.
    if collapsed:
        return result
    normals /= 2 * area[:, :, None]
    self_ids = [i for i, positions in enumerate(xyz) if cloth._self_intersects(positions, faces)]
    collisions = list(_intersecting_pairs(triangles, normals))
    local, across, pairs = _contacts(xyz, rest)
    result.update(
        self_intersections=len(self_ids), self_intersecting_ids=self_ids,
        intersections=len(collisions), intersecting_pairs=collisions,
        self_contacts=local, inter_contacts=across, contact_pairs=pairs,
    )
    return result
