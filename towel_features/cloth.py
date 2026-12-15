"""Fixed material coordinates, analytic bends and mesh checks for RGB synthesis."""

import numpy as np
from scipy.spatial import cKDTree


KINDS = ("wave", "wrinkle", "partial_fold", "twist", "drape")
_STEP = 0.01
_EPS = 1e-9


def _ring(grid):
    return grid[0], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]


def canonical():
    """Return positions (metres), CCW faces, normalized UV and stable material IDs."""
    # Two half steps capture the narrower stitching along the long sides.
    x, y = np.meshgrid(np.arange(57), np.r_[0, 0.5, 1:40, 39.5, 40])
    grid = np.arange(x.size, dtype=np.int32).reshape(x.shape)
    uv = np.column_stack((x.ravel() / 56, y.ravel() / 40))
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) * _STEP
    cells = grid[:-1, :-1].reshape(-1, 1)
    faces = (cells + np.array([0, 1, 58, 0, 58, 57], np.int32)).reshape(-1, 3)
    topology = {
        "template_id": "terry_v2",
        "units": "m",
        "dimensions_measured": False,
        "grid_shape": list(grid.shape),
        "length": 56 * _STEP,
        "width": 40 * _STEP,
        "outer_width": _STEP,
        "inner_width": _STEP,
        "corner_radius": 2 * _STEP,
        "corners": [],
        "edges": [],
        "seams": [],
    }
    for i, (edge, seam) in enumerate(zip(_ring(grid), _ring(grid[1:-1, 1:-1]))):
        vertex = int(edge[0])
        topology["corners"].append(
            {"id": f"C{i}", "vertex": vertex, "uv": uv[vertex].tolist()}
        )
        topology["edges"].append({
            "id": f"E{i}", "type": "long" if i % 2 == 0 else "short",
            "corners": [f"C{i}", f"C{(i + 1) % 4}"], "vertices": edge.tolist(),
        })
        topology["seams"].append({
            "id": f"S{i}", "edge_id": f"E{i}", "vertices": seam.tolist(),
            "offset": _STEP / 2 if i % 2 == 0 else _STEP,
        })
    return vertices, faces, uv, topology


def _bend(s, kind, rng, params):
    # Integrate a unit tangent along material arc length, not a height field.
    # Angles beyond pi/2 produce genuine overlapping layers in projection.
    steps = np.linspace(s.min(), s.max(), 2049)
    t = (steps[1:] + steps[:-1]) / 2
    if kind == "partial_fold":
        center = rng.uniform(0.045, 0.105)
        radius = rng.uniform(0.016, 0.026)
        theta = np.clip(np.pi / 2 + (t - center) / radius, 0, np.pi)
        params.update(center=center, radius=radius)
    elif kind == "drape":
        center = rng.uniform(-0.035, 0.035)
        span = rng.uniform(0.06, 0.12)
        slope = rng.uniform(0.95, 1.4)
        d = t - center
        theta = -0.5 * slope * (np.tanh((d + span) / 0.04) + np.tanh((d - span) / 0.04))
        params.update(center=center, half_span=span, slope_rad=slope)
    else:
        period = rng.uniform(0.29, 0.49) if kind == "wave" else rng.uniform(0.105, 0.16)
        angle = rng.uniform(0.48, 0.82)
        phase = rng.uniform(0, 2 * np.pi)
        theta = angle * np.sin(t * 2 * np.pi / period + phase)
        if kind == "wrinkle":
            theta *= 0.65 + 0.35 * np.cos(t * 16 + phase)
            theta += 0.26 * np.sin(t * 23 - phase)
        params.update(period=period, angle_rad=angle, phase_rad=phase)
    curve = np.column_stack((np.cos(theta), np.sin(theta)))
    curve = np.vstack(([0, 0], curve.cumsum(axis=0) * (steps[1] - steps[0])))
    return np.interp(s, steps, curve[:, 0]), np.interp(s, steps, curve[:, 1])


def deform(vertices, uv, kind, rng):
    """Change positions only; the returned vertex order stays identical to the input."""
    if kind not in KINDS:
        raise ValueError(f"Unknown deformation: {kind}")
    params = {"kind": kind}
    xy = vertices[:, :2] - vertices[:, :2].mean(axis=0)
    if kind == "twist":
        angle = rng.uniform(0.65, 1.08) * float(rng.choice([-1, 1]))
        params.update(angle_rad=angle)
        theta = angle * (uv[:, 0] - 0.5)
        x, y = xy.T
        xyz = np.column_stack((x, y * np.cos(theta), y * np.sin(theta)))
    else:
        if kind == "partial_fold":
            angle = rng.uniform(-0.32, 0.32) + rng.integers(2) * np.pi
        elif kind == "drape":
            angle = rng.uniform(1.3, 1.85)
        else:
            angle = rng.uniform(-1.4, 1.4)
        params.update(axis_rad=angle)
        axis = np.array([np.cos(angle), np.sin(angle)])
        s = xy @ axis
        along, z = _bend(s, kind, rng, params)
        # Slight crosswise variation avoids a perfectly extruded profile.
        across = xy @ np.array([-axis[1], axis[0]])
        phase = rng.uniform(0, 2 * np.pi)
        params.update(ripple_phase_rad=phase)
        z += 0.003 * np.sin(19 * across + phase)
        xyz = np.column_stack((xy + (along - s)[:, None] * axis, z))
    xyz[:, :2] += vertices[:, :2].mean(axis=0) - xyz[:, :2].mean(axis=0)
    xyz[:, 2] -= xyz[:, 2].min()
    return xyz, params


def _hits_triangle(segments, triangles, normals):
    # Clip each segment against the triangle's three sides and two plane bounds.
    # The same interval test handles both transverse and coplanar intersections.
    edges = triangles[:, [1, 2, 0]] - triangles
    sides = np.cross(normals[:, None], edges)
    sides /= np.linalg.norm(sides, axis=2, keepdims=True)

    def distances(points):
        delta = points[:, None] - triangles
        side = np.einsum("ijk,ijk->ij", delta, sides)
        plane = np.einsum("ij,ij->i", delta[:, 0], normals)
        return np.column_stack((side, plane, -plane)) + _EPS

    start = distances(segments[:, 0])
    end = distances(segments[:, 1])
    crossing = (start < 0) != (end < 0)
    t = np.divide(start, start - end, out=np.zeros_like(start), where=crossing)
    entry = np.where(start < 0, t, 0).max(axis=1)
    exit_ = np.where(end < 0, t, 1).min(axis=1)
    return (entry <= exit_) & ~((start < 0) & (end < 0)).any(axis=1)


def _self_intersects(xyz, faces):
    """Detect nonlocal contact and overlap beyond a shared vertex or edge."""
    triangles = xyz[faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    tree = cKDTree((low + high) / 2)
    # Overlapping boxes cannot differ by more than the maximum box extent.
    pairs = tree.query_pairs((high - low).max() + _EPS, p=np.inf, output_type="ndarray")
    a, b = pairs.T
    overlap = ((low[a] <= high[b] + _EPS) & (low[b] <= high[a] + _EPS)).all(axis=1)
    a, b = a[overlap], b[overlap]
    common = faces[a, :, None] == faces[b, None, :]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # With consistent winding, adjacent faces overlap iff folded flat onto each other.
    shared = common.sum(axis=(1, 2)) == 2
    if (np.linalg.norm(normals[a[shared]] + normals[b[shared]], axis=1) <= _EPS).any():
        return True
    # A pair sharing only one vertex may intersect farther along the same ray.
    # Test the opposite edges in both directions, ignoring only incident edges.
    for src, dst, incident in ((a, b, common.any(axis=2)), (b, a, common.any(axis=1))):
        row, i = np.nonzero(~(incident | incident[:, [1, 2, 0]]))
        seg = triangles[src[row, None], np.column_stack((i, (i + 1) % 3))]
        target = dst[row]
        hit = ((seg.min(axis=1) <= high[target] + _EPS)
               & (seg.max(axis=1) >= low[target] - _EPS)).all(axis=1)
        if _hits_triangle(seg[hit], triangles[target[hit]], normals[target[hit]]).any():
            return True
    return False


def check_mesh(xyz, faces, vertices):
    """Require the exact canonical connectivity, not just a matching vertex count."""
    reference, expected, _, _ = canonical()
    if (vertices.shape != reference.shape or not np.allclose(vertices, reference, rtol=0, atol=1e-7)
            or faces.dtype.kind not in "iu" or not np.array_equal(faces, expected)):
        raise ValueError("Canonical topology or vertex order changed")
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape != vertices.shape or not np.isfinite(xyz).all():
        raise ValueError("Invalid mesh positions")
    z_min = float(xyz[:, 2].min())
    if z_min < -_EPS:
        raise ValueError("Mesh penetrates the table")
    edges = xyz[faces[:, [1, 2, 0]]] - xyz[faces]
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2
    if (area < _STEP ** 2 * 1e-5).any():
        raise ValueError("Degenerate mesh face")
    rest = reference[faces[:, [1, 2, 0]]] - reference[faces]
    stretch = np.linalg.norm(edges, axis=2) / np.linalg.norm(rest, axis=2)
    if stretch.min() < 0.92 or stretch.max() > 1.08:
        raise ValueError("Mesh edge stretch outside [0.92, 1.08]")
    if _self_intersects(xyz, faces):
        raise ValueError("Mesh self-intersection")
    return {
        "vertices": len(xyz), "faces": len(faces), "connected_components": 1,
        "min_stretch": float(stretch.min()), "max_stretch": float(stretch.max()),
        "min_area_m2": float(area.min()), "min_z_m": z_min,
        "degenerate_faces": 0, "self_intersections": 0,
    }
