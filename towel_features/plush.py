"""Material-preserving terry shell and calibrated close-up views."""

import numpy as np

from . import cloth


def settle(candidate):
    """Limit local strain after XPBD, then reject invalid surfaces."""
    meta, xyz, rms = candidate
    if rms >= .06 or xyz[:, 2].min() < 0 or xyz[:, 2].max() < .024:
        return "motion_or_flat"
    rest, faces, _, _ = cloth.canonical()
    y = xyz.astype(float)
    # Jacobi projection on each mesh edge (both incident faces contribute).
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    base = np.linalg.norm(rest[a] - rest[b], axis=1)
    for _ in range(24):
        delta = y[a] - y[b]
        length = np.linalg.norm(delta, axis=1)
        err = length - np.clip(length, .98 * base, 1.02 * base)
        active = abs(err) > 1.e-7
        if not active.any():
            break
        offset = .104 * delta[active] * (err[active] / length[active])[:, None]
        np.add.at(y, a[active], -offset)
        np.add.at(y, b[active], offset)
    correction = float(np.linalg.norm(y - xyz, axis=1).max())
    if correction > .004:
        return "correction"
    y = y.astype(np.float32)
    try:
        quality = cloth.check_mesh(y, faces, rest)
    except ValueError as error:
        return str(error)
    rng = np.random.default_rng([meta["seed"], meta["candidate"], 9])
    thick = rng.uniform(.0032, .0054)
    shell, triangles, uv = shell_mesh(y, thick)
    if cloth._self_intersects(shell.astype(float), triangles):
        return "shell"
    close = bool(rng.random() < .52)
    cam = camera(shell, rng, close)
    background = str(rng.choice(["warm_table", "white_table", "black_belt", "green_belt"],
                                p=[.43, .23, .17, .17]))
    meta.update(rms_m_s=float(rms), correction_m=correction, quality=quality, thickness_m=thick,
                close=close, camera=cam, background=background)
    return meta, dict(mid=y, simulated=xyz, shell=shell, triangles=triangles, uv=uv)


def shell_mesh(xyz, thickness):
    """Thicken the mid-surface without reordering its material points."""
    rest, faces, uv, topo = cloth.canonical()
    if xyz.shape != rest.shape or not .001 <= thickness <= .008:
        raise ValueError("Expected canonical towel and thickness in metres")
    normals = np.zeros_like(xyz, dtype=float)
    a, b, c = xyz[faces].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    for col in faces.T:
        np.add.at(normals, col, n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    if (length < 1e-10).any():
        raise ValueError("Invalid surface normals")
    edge_dist = np.min(np.minimum(uv, 1 - uv) * [.56, .40], axis=1)
    # Compress the fabric along the stitched rim.
    offset = normals / length * (.5 * thickness) * np.clip(.68 + 24 * edge_dist, .68, 1)[:, None]
    vertices = np.concatenate([xyz + offset, xyz - offset]).astype(np.float32)
    vertices[:, 2] -= vertices[:, 2].min()
    ring = np.concatenate([e["vertices"][:-1] for e in topo["edges"]])
    nxt = np.roll(ring, -1)
    count = len(xyz)
    sides = np.column_stack([ring, ring + count, nxt + count, ring, nxt + count, nxt])
    triangles = np.concatenate([faces, faces[:, ::-1] + count, sides.reshape(-1, 3)]).astype(np.int32)
    return vertices, triangles, np.tile(uv, (2, 1)).astype(np.float32)


def camera(shell, rng, close):
    azimuth = rng.uniform(-np.pi, np.pi)
    tilt = rng.uniform(.15, 1.02 if close else .84)
    right = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
    forward = np.array([-right[1]*np.sin(tilt), right[0]*np.sin(tilt), -np.cos(tilt)])
    basis = np.stack([right, np.cross(forward, right), forward])
    projected = shell @ basis.T
    center = (projected.max(axis=0) + projected.min(axis=0)) / 2
    span = np.ptp(projected[:, :2], axis=0).max()
    window = span / (rng.uniform(1.10, 1.53) if close else rng.uniform(.77, .93))
    if close:
        center[:2] += rng.uniform(-.1, .1, 2) * window
    center[2] = projected[:, 2].min() - 2
    return dict(model="orthographic", size=640, pixels_per_m=640 / window,
                origin_m=(center @ basis).tolist(), world_to_camera=basis.tolist(),
                pixel_center="integer", depth="positive forward, metres")
