"""Drum geometry, sampling and material coordinates for the preview runs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

from towel_features import cloth, data


COUNTS = (10, 20, 40, 70, 100)
ROOT = Path("outputs/isaac_v6_piles")


def grid(nx, ny):
    x, y = np.meshgrid(np.linspace(-.28, .28, nx), np.linspace(-.20, .20, ny))
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    ids = np.arange(x.size, dtype=np.int32).reshape(y.shape)
    faces = ids[:-1, :-1].reshape(-1, 1) + np.array([0, 1, nx + 1, 0, nx + 1, nx], np.int32)
    return xyz, faces.reshape(-1, 3)


def fine_grid(coarse):
    """Evaluate a tensor spline on the original nonuniform terry UV grid."""
    _, ny, nx, _ = coarse.shape
    uv = cloth.canonical()[2]
    u, v = np.unique(uv[:, 0]), np.unique(uv[:, 1])
    a, b = np.linspace(0., 1., ny), np.linspace(0., 1., nx)
    return np.array([np.stack([RectBivariateSpline(a, b, t[:, :, k])(v, u)
                               for k in range(3)], axis=-1).reshape(-1, 3)
                     for t in coarse], dtype=np.float32)


def configure(count, seed):
    if not 10 <= count <= 100:
        raise ValueError("Expected 10 to 100 towels")
    cols = 2 if count > 44 else 1
    rows = 2 if count > 20 else 1
    layers = (count + rows * cols - 1) // (rows * cols)
    xy = (.315 if cols == 2 else 0.) + .35
    radius = max(.53, np.hypot(xy, .019 * layers) + .106)
    nx, ny = 29, 21
    spin_scale = float(np.random.default_rng([seed, count, 6]).uniform(.85, 1.12))
    return dict(count=count, seed=seed, radius=float(radius), center_z=radius + .8,
                spin_scale=spin_scale,
                half_length=.58 if rows == 2 else .46, cols=cols, rows=rows,
                layers=layers, nx=nx, ny=ny)


def load_towels(cfg):
    rng = np.random.default_rng([cfg["seed"], cfg["count"]])
    base, _ = grid(cfg["nx"], cfg["ny"])
    cols, rows = cfg["cols"], cfg["rows"]
    poses = []
    for i in range(cfg["count"]):
        layer, cell = divmod(i, cols * rows)
        row, col = divmod(cell, cols)
        phi = rng.uniform(-.16, .16) if rows > 1 else rng.uniform(-.85, .85)
        x, y, _ = base.T
        z = cfg["center_z"] + (layer - (cfg["layers"] - 1) / 2) * .038
        ripple = .006 * np.sin(rng.uniform(13, 25) * x + rng.uniform(-11, 11) * y + phi * 12)
        poses.append(np.column_stack([
            x * np.cos(phi) - y * np.sin(phi) + (col - (cols - 1) / 2) * .636,
            x * np.sin(phi) + y * np.cos(phi) + (row - (rows - 1) / 2) * .54,
            z + ripple]))
    return np.asarray(poses, dtype=np.float32)


def motion(t, cfg):
    """Smoothly tip the drum, then keep it pitched down until empty."""
    u = min(1., max(0., (t - 2.5) / 1.05))
    tilt = 1.36 * u * u * (3 - 2 * u)
    pitch_rate = 1.36 * 6 * u * (1 - u) / 1.05
    speed = np.sqrt(4.45 / cfg["radius"]) * cfg["spin_scale"]
    spin = speed * (t - .5 * 1.05 * (u ** 3 - .5 * u ** 4) - .5 * max(0., t - 3.55))
    return (tilt, pitch_rate, spin, speed * (1 - .5 * u * u * (3 - 2 * u)),
            float(t >= 3.0))


def check_landing(trajectory, released, speeds):
    if not np.isfinite(trajectory).all() or not np.isfinite(speeds).all():
        raise ValueError("Non-finite motion")
    if (released[-1] != 1 or speeds[-1] > .08 or
            trajectory[-1, ..., 2].max() > .45 or trajectory[-1, ..., 2].min() < 0):
        raise ValueError("Load has not reached the receiving surface")


def extract(root, counts):
    out = root / "physics"
    out.mkdir(parents=True, exist_ok=True)
    for run, n in enumerate(counts):
        for view in range(4):
            source = root / "discharge" / f"{n:03}_{view}.npz"
            meta = data.read_json(source.with_suffix(".json"))
            cfg = meta["config"]
            with np.load(source, allow_pickle=False) as archive:
                tr, releases, speeds = (archive[k] for k in ("trajectory", "released", "speeds"))
            check_landing(tr, releases, speeds)
            if cfg["count"] != n or tr.shape[1:] != (n, cfg["ny"], cfg["nx"], 3):
                raise ValueError("Unexpected number or shape of towels")
            background = ("green_belt", "black_belt", "white_table")[(run + view) % 3]
            row = dict(**cfg, phase="pile", time_s=(len(tr) - 1) / meta["fps"],
                       run_id=f"load_{n:03}_{cfg['seed']}", view=view, background=background,
                       released_fraction=float(releases[-1]), rms_m_s=float(speeds[-1]))
            coarse = tr[-1]
            xyz = fine_grid(coarse)
            if xyz[:, :, 2].min() < 0:
                raise ValueError("Interpolated cloth penetrates the floor")
            path = out / f"{run * 4 + view:03}.npz"
            np.savez_compressed(path, coarse=coarse, xyz=xyz)
            data.write_json(path.with_suffix(".json"), row)
        print(f"Extracted four independent piles of {n}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--counts", nargs="+", type=int, default=COUNTS)
    args = parser.parse_args()
    extract(args.root, args.counts)
