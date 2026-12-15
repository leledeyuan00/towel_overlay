"""Orthographic CPU rasterizer. One visible material point drives RGB and all labels."""

from dataclasses import dataclass

import cv2
import numpy as np


def make_camera(xyz, size, rng):
    azimuth, tilt = rng.uniform(-np.pi, np.pi), rng.uniform(0.16, 0.78)
    right = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    forward = np.array([-right[1] * np.sin(tilt), right[0] * np.sin(tilt), -np.cos(tilt)])
    basis = np.stack([right, np.cross(forward, right), forward])
    view = xyz @ basis.T
    scale = rng.uniform(0.79, 0.92) * size / np.ptp(view[:, :2], axis=0).max()
    center = (view.max(axis=0) + view.min(axis=0)) / 2
    center[2] -= 1.0
    return {
        "model": "orthographic", "size": size, "pixels_per_m": scale,
        "origin_m": (center @ basis).tolist(), "world_to_camera": basis.tolist(),
        "pixel_center": "integer", "depth": "positive forward, metres",
    }


def project(xyz, camera):
    view = (xyz - camera["origin_m"]) @ np.asarray(camera["world_to_camera"]).T
    view[:, :2] *= camera["pixels_per_m"]
    view[:, :2] += (camera["size"] - 1) / 2
    return view


@dataclass
class Surface:
    pixel: np.ndarray
    face: np.ndarray
    weights: np.ndarray
    depth: np.ndarray
    overlap: np.ndarray

    def interpolate(self, faces, values):
        return np.einsum("ij,ijk->ik", self.weights, values[faces[self.face]])


def rasterize(screen, faces, size):
    """Rasterize both sides at integer pixel centres, selecting minimum camera Z."""
    triangles = screen[faces]
    start = np.maximum(0, np.ceil(triangles[:, :, :2].min(axis=1))).astype(int)
    stop = np.minimum(size, np.floor(triangles[:, :, :2].max(axis=1)) + 1).astype(int)
    width, height = np.maximum(stop - start, 0).T
    counts = width * height
    # Expand the small per-face bounding boxes together, not a faces x H x W grid.
    tri = np.repeat(np.arange(len(faces)), counts)
    offset = np.arange(len(tri)) - np.repeat(counts.cumsum() - counts, counts)
    x = start[tri, 0] + offset % width[tri]
    y = start[tri, 1] + offset // width[tri]
    a, b, c = triangles.transpose(1, 2, 0)
    dx, dy = x - a[0, tri], y - a[1, tri]
    bx, by, bz = b - a
    cx, cy, cz = c - a
    det = bx * cy - by * cx
    good = abs(det) > 1e-10
    det[~good] = 1
    s = (dx * cy[tri] - dy * cx[tri]) / det[tri]
    t = (dy * bx[tri] - dx * by[tri]) / det[tri]
    hit = good[tri] & (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10)
    tri, s, t, pixel = tri[hit], s[hit], t[hit], (y * size + x)[hit]
    depth = a[2, tri] + s * bz[tri] + t * cz[tri]
    near, far = np.full(size**2, np.inf), np.full(size**2, -np.inf)
    np.minimum.at(near, pixel, depth)
    np.maximum.at(far, pixel, depth)
    winners = np.flatnonzero(depth == near[pixel])
    # The lower face ID wins exact ties on shared edges.
    owner = np.full(size**2, len(tri), dtype=int)
    np.minimum.at(owner, pixel[winners], winners)
    index = np.flatnonzero(owner < len(tri))
    selected = owner[index]
    s, t = s[selected], t[selected]
    return Surface(index, tri[selected], np.column_stack([1 - s - t, s, t]),
                   near[index], far[index] - near[index] > 1e-6)


def ray_hits(screen, faces, points):
    """Independent subpixel visibility queries by solving each projected triangle."""
    tri = screen[faces]
    basis = (tri[:, 1:, :2] - tri[:, :1, :2]).transpose(0, 2, 1)
    good = abs(np.linalg.det(basis)) > 1e-10
    origin = tri[good, 0]
    inv = np.linalg.inv(basis[good])
    ids = np.flatnonzero(good)
    dz = tri[good, 1:, 2] - origin[:, 2:3]
    depths, owners, weights = [], [], []
    for point in points:
        st = np.einsum("ijk,ik->ij", inv, point - origin[:, :2])
        hit = (st >= -1e-9).all(axis=1) & (st.sum(axis=1) <= 1 + 1e-9)
        z = origin[hit, 2] + (st[hit] * dz[hit]).sum(axis=1)
        if z.size:
            i = np.flatnonzero(hit)[z.argmin()]
            depths.append(z.min())
            owners.append(ids[i])
            weights.append([1 - st[i].sum(), *st[i]])
        else:
            depths.append(np.inf)
            owners.append(-1)
            weights.append([0, 0, 0])
    return np.asarray(depths), np.asarray(owners), np.asarray(weights)


def ray_depths(screen, faces, points):
    return ray_hits(screen, faces, points)[0]


def label_surface(surface, material, screen, faces, topology, size):
    dims = np.array([topology["length"], topology["width"]])
    xy = material * dims
    x, y = xy.T
    distance = np.stack([y, dims[0] - x, dims[1] - y, x])
    edge = distance.argmin(axis=0)
    d = distance.min(axis=0)
    w = topology["outer_width"]
    bands = {"outer": d < w, "inner": (d >= w) & (d < w + topology["inner_width"])}
    stats = {
        "foreground_px": len(x), "overlap_px": int(surface.overlap.sum()),
        "bands_px": {
            entry["id"]: {name: int(np.sum(active & (edge == i))) for name, active in bands.items()}
            for i, entry in enumerate(topology["edges"])
        },
        "corners": {},
    }
    tips = screen[[c["vertex"] for c in topology["corners"]]]
    front = ray_depths(screen, faces, tips[:, :2])
    corner = np.zeros(len(x), bool)
    for item, point, depth in zip(topology["corners"], tips, front):
        visible = bool(np.isclose(point[2], depth, atol=1e-7, rtol=0))
        patch = ((xy - item["uv"] * dims) ** 2).sum(axis=1) <= topology["corner_radius"] ** 2
        patch &= visible
        corner |= patch
        stats["corners"][item["id"]] = {
            "xy_px": point[:2].tolist(), "visible": visible, "pixels": int(patch.sum()),
        }
    masks = {}
    for key, mask in {**bands, "corner": corner}.items():
        image = np.zeros((size, size), np.uint8)
        image.flat[surface.pixel] = mask.astype(np.uint8) * 255
        masks[key] = image
    return masks, stats


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def shade(surface, material, xyz, faces, camera, atlas, seed):
    """Two-sided fabric, diffuse key light, soft table shadows and local occlusion."""
    size = camera["size"]
    rng = np.random.default_rng(seed)
    direction = rng.uniform(-np.pi, np.pi)
    light = _unit(np.array([np.cos(direction), np.sin(direction), rng.uniform(1, 2)]))
    table = rng.choice([[197, 194, 188], [137, 151, 155], [94, 102, 100], [174, 168, 159]])
    # Project onto z=0 along the light direction. This affects appearance only.
    floor = xyz - xyz[:, 2:] * light / light[2]
    shadow = np.zeros((size, size), np.float32)
    points = np.rint(project(floor, camera)[:, :2]).astype(np.int32)
    for tri in points[faces]:
        cv2.fillConvexPoly(shadow, tri, 1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), size * 0.016)
    silhouette = np.zeros_like(shadow)
    silhouette.flat[surface.pixel] = 1
    contact = cv2.GaussianBlur(silhouette, (0, 0), size * 0.009)
    rgb = (1 - 0.18 * shadow - 0.23 * contact)[:, :, None] * table

    a, b, c = xyz[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    summed = np.zeros_like(xyz)
    for col in faces.T:
        np.add.at(summed, col, normals)
    n = _unit(surface.interpolate(faces, _unit(summed)))
    facing = normals @ camera["world_to_camera"][2]
    n[facing[surface.face] > 0] *= -1
    diffuse = np.clip(n @ light, 0, 1)
    # Attenuate lower layers near a depth discontinuity, not at background pixels.
    depth = np.zeros_like(shadow)
    depth.flat[surface.pixel] = surface.depth
    nearby = cv2.GaussianBlur(depth, (0, 0), size * 0.009)
    delta = surface.depth * contact.flat[surface.pixel] - nearby.flat[surface.pixel]
    ambient = 1 - np.clip(13 * delta, 0, 0.25)
    coords = material * np.array(atlas.shape[1::-1]) - 0.5
    # Remap in image coordinates to stay within OpenCV's per-axis size limit.
    field = np.zeros((size * size, 2), np.float32)
    field[surface.pixel] = coords
    tex = cv2.remap(atlas, field.reshape(size, size, 2), None, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    brightness = (0.61 + 0.46 * diffuse) * ambient
    rgb.reshape(-1, 3)[surface.pixel] = tex.reshape(-1, 3)[surface.pixel] * brightness[:, None]
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    falloff = 1 - 0.04 * (x * x + y * y) + rng.uniform(-0.04, 0.04) * x
    rgb *= falloff[:, :, None] * rng.uniform(0.965, 1.045, 3)
    rgb += rng.normal(0, 1.6, rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)
