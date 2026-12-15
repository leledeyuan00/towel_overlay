"""Read-only coarse cloth diagnostics; not training labels or a collision certificate."""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from towel_features import cloth, data


def _contacts(xyz, per, radius):
    # Bound neighbourhood sizes even when a badly collapsed mesh is supplied.
    tree = cKDTree(xyz)
    links = np.zeros((len(xyz) // per,) * 2, bool)
    for start in range(0, len(xyz), 2048):
        points = xyz[start:start + 2048]
        _, near = tree.query(points, k=16, distance_upper_bound=radius)
        row, col = np.where(near < len(xyz))
        links[(start + row) // per, near[row, col] // per] = True
    np.fill_diagonal(links, False)
    links |= links.T
    n, labels = connected_components(links, directed=False)
    return dict(contact_radius_m=radius, contact_components=int(n),
                largest_component=int(np.bincount(labels).max()),
                isolated=int((~links.any(axis=1)).sum()), contact_pairs=int(links.sum() // 2))


def _probe(xyz, faces, per):
    tri = xyz[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    valid = area2 > 2e-9
    normal[valid] /= area2[valid, None]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    centers = (lo + hi) / 2
    # Test distinct, nonincident face pairs in deterministic spatial samples.
    rows = np.random.default_rng(42).choice(len(faces), min(1536, len(faces)), replace=False)
    _, near = cKDTree(centers).query(centers[rows], k=min(len(faces), 48))
    a, b = np.repeat(rows, near.shape[1]), near.ravel()
    keep = (valid[a] & valid[b] & (a != b) & (lo[a] <= hi[b] + 1e-9).all(1)
            & (lo[b] <= hi[a] + 1e-9).all(1))
    pairs = np.unique(np.sort(np.column_stack((a[keep], b[keep])), axis=1), axis=0)
    a, b = pairs.T
    nonincident = ~(faces[a, :, None] == faces[b, None, :]).any(axis=(1, 2))
    a, b = a[nonincident], b[nonincident]
    hit = np.zeros(len(a), bool)
    for src, dst in ((a, b), (b, a)):
        for k in range(3):
            hit |= cloth._hits_triangle(tri[src][:, [k, (k + 1) % 3]], tri[dst], normal[dst])
    same = faces[a, 0] // per == faces[b, 0] // per
    return dict(degenerate_faces=int((~valid).sum()), sampled_faces=len(rows), tested_pairs=len(a),
                self_hits=int((hit & same).sum()), inter_hits=int((hit & ~same).sum()))


def measure(coarse):
    grid = np.asarray(coarse, dtype=np.float64)
    if grid.ndim != 4 or grid.shape[-1] != 3 or not len(grid) or min(grid.shape[1:3]) < 2:
        raise ValueError("Expected N x ny x nx x 3")
    n, ny, nx, _ = grid.shape
    result = dict(finite=bool(np.isfinite(grid).all()), grid_shape=[ny, nx], count=n)
    if not result["finite"]:
        return result
    dx, dy = .56 / (nx - 1), .40 / (ny - 1)
    diagonal = float(np.hypot(dx, dy))
    edges = (np.diff(grid, axis=2), np.diff(grid, axis=1), grid[:, 1:, 1:] - grid[:, :-1, :-1])
    ratios = np.concatenate([(np.linalg.norm(e, axis=-1) / length).ravel()
                             for e, length in zip(edges, (dx, dy, diagonal))])
    z = grid[..., 2]
    low = z.min(axis=(1, 2))
    result.update(min_z_m=float(z.min()), max_z_m=float(z.max()),
                  below_floor_vertices=int((z < 0).sum()), below_floor_towels=int((low < 0).sum()),
                  elevated_towels=int((low > .012).sum()),
                  stretch=dict(zip(("min", "p01", "p50", "p99", "max"),
                                   np.percentile(ratios, [0, 1, 50, 99, 100]).tolist())))
    xyz = grid.reshape(-1, 3)
    cells = np.arange(len(xyz), dtype=np.int32).reshape(n, ny, nx)[:, :-1, :-1]
    faces = (cells.reshape(-1, 1) + [0, 1, nx + 1, 0, nx + 1, nx]).reshape(-1, 3)
    result.update(_contacts(xyz, ny * nx, .75 * diagonal))
    result.update(_probe(xyz, faces, ny * nx))
    return result


def check(root, count):
    root = Path(root)
    if count <= 0:
        raise ValueError("Expected positive count")
    frames = []
    for i in range(count):
        path = root / "physics" / f"{i:03}.npz"
        meta = data.read_json(path.with_suffix(".json"))
        with np.load(path, allow_pickle=False) as archive:
            row = measure(archive["coarse"])
        if row["count"] != meta["count"]:
            raise ValueError(f"{i:03}: wrong towel count")
        frames.append(dict(index=i, **row, **{k: meta[k] for k in ("run_id", "phase", "time_s")}))
    summary = dict(count=count, nonfinite=sum(not r["finite"] for r in frames),
                   **{k: sum(r.get(k, 0) for r in frames)
                      for k in ("degenerate_faces", "below_floor_vertices", "self_hits", "inter_hits")})
    data.write_json(root / "diagnostics.json", dict(
        summary=summary, frames=frames, diagnostic_only=True,
        method="16 nearest vertex proximity; sampled nonincident triangle pairs, 48 nearest centroids; z=0 floor"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v6_piles"))
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    print(check(args.root, args.count))
