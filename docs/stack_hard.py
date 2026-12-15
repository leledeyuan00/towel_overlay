"""Settle pre-rolled towels and deep pleats on the same cloth topology."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from towel_features import cloth, cloth_render, data
from towel_features.stack_quality import check_stack


def spiral(segments, lip, radius, pitch):
    # Integrate the unit tangent at half steps, preserving the grid edge length.
    theta = 0.
    angles = []
    for i in range(segments):
        turn = 0. if i < lip else 0.01 / max(0.012, radius - pitch * theta / (2 * np.pi))
        angles.append(theta + turn / 2)
        theta += turn
    return profile(angles)


def profile(angles):
    steps = np.column_stack([np.cos(angles), np.sin(angles)]) * 0.01
    return np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])


def prepare(family, rng):
    rest, _, _, topo = cloth.canonical()
    rows, cols = topo["grid_shape"]
    x, y = (rest[:, :2] - [0.28, 0.2]).T
    if family == "double_roll":
        left, right = [spiral(28, rng.integers(5, 10), rng.uniform(.023, .031),
                              rng.uniform(.006, .009)) for _ in range(2)]
        path = np.vstack([left[:0:-1] * [-1, 1], right])
        taper = np.clip((np.abs(x) - .12) / .16, 0, 1) * .045
    elif family == "roll":
        path = spiral(56, rng.integers(1, 18), rng.uniform(.034, .048), rng.uniform(.006, .009))
        taper = np.clip((x + .1) / .38, 0, 1) * .025
    elif family == "crumple":
        phase = rng.uniform(0, 2 * np.pi)
        periods = rng.uniform(2.6, 4.2)
        angle = np.linspace(phase, phase + periods * 2 * np.pi, cols - 1)
        path = profile(np.sin(angle) * rng.uniform(1.55, 1.92) + .18 * np.cos(angle * .45))
        taper = 0.
    else:
        raise ValueError(f"Unknown family: {family}")
    path -= path.mean(axis=0)
    u, v = np.tile(path, (rows, 1)).T
    twist = y * rng.uniform(-.65, .65)
    xyz = np.column_stack([u * np.cos(twist) - v * np.sin(twist), y * (1 - taper),
                           v * np.cos(twist) + u * np.sin(twist)])
    yaw = rng.uniform(-np.pi, np.pi)
    tilt = .59 if family == "crumple" else .035
    rot = Rotation.from_euler("xyz", [rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), yaw])
    xyz = rot.apply(xyz)
    clearance = rng.uniform(.045, .12) if family == "crumple" else rng.uniform(.005, .018)
    xyz[:, 2] += clearance - xyz[:, 2].min()
    return xyz[None].astype(np.float32), yaw


def basis(azimuth, tilt, roll):
    right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.])
    forward = np.array([np.cos(azimuth) * np.sin(tilt), np.sin(azimuth) * np.sin(tilt),
                        -np.cos(tilt)])
    axes = np.stack([right, np.cross(forward, right), forward])
    return Rotation.from_euler("z", roll).as_matrix() @ axes


def views(xyz, yaw, rng, family):
    _, faces, _, topo = cloth.canonical()
    tips = [c["vertex"] for c in topo["corners"]]
    results = []
    for side in [0., np.pi]:
        candidates = []
        offsets = [0., -.06, .06, -.18, .18, -.4, .4, -.8, .8, 1.4]
        tilts = [.12, .36, .61, .84, 1.04]
        if family == "roll" and side:
            offsets, tilts = [rng.uniform(1.05, 1.5)], [rng.uniform(.8, 1.12)]
        for offset in offsets:
            for tilt in tilts:
                camera = basis(yaw + side + offset, tilt, rng.uniform(-1.5, 1.5))
                screen = xyz.astype(float) @ camera.T
                # Only triangles straddling the tip along the image X axis can hide it.
                x = screen[faces, 0]
                lo, hi = x.min(axis=1), x.max(axis=1)
                relevant = np.logical_or.reduce([(lo <= p) & (hi >= p) for p in screen[tips, 0]])
                depth = cloth_render.ray_depths(screen, faces[relevant], screen[tips, :2])
                gaps = screen[tips, 2] - depth
                n = int(np.sum(gaps > .002))
                candidates.append((n, camera))
        best = max(n for n, _ in candidates)
        options = [m for n, m in candidates if n == best]
        results.append((best, options[rng.integers(len(options))].tolist()))
    return [m for _, m in results], [n for n, _ in results]


def family_at(index):
    # A period coprime to the number of backgrounds avoids coupling pose to surface.
    return ("double_roll", "roll", "crumple", "double_roll", "crumple")[index % 5]


def main():
    import warp as wp
    from docs.stack_drop import PARAMS, Drop, reject

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v4"))
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stacks", type=int, default=150, help="Exclusive end index")
    parser.add_argument("--seed", type=int, default=174)
    args = parser.parse_args()
    out = args.root / "physics"
    out.mkdir(parents=True, exist_ok=True)
    wp.init()
    wp.set_device("cuda:0")
    solvers = {}
    for index in range(args.start, args.stacks):
        family = family_at(index)
        path = out / f"{index:03}.npz"
        curled = family != "crumple"
        params = (dict(PARAMS, edge_ke=.002, roll_spring=3200., drag=.975)
                  if curled else dict(PARAMS, edge_ke=.00025))
        if path.exists():
            prior = data.read_json(path.with_suffix(".json"))
            if (prior["solver"], prior["seed"], prior.get("family")) != (params, args.seed, family):
                raise ValueError(f"Configuration mismatch for {path}")
            continue
        if curled not in solvers:
            solvers[curled] = Drop(1, params)
        rejected = []
        for attempt in range(30):
            rng = np.random.default_rng([args.seed, index, attempt])
            poses, yaw = prepare(family, rng)
            initial = check_stack(poses)
            if (initial["self_intersections"] or initial["min_stretch"] < .92
                    or initial["max_stretch"] > 1.08):
                rejected.append(dict(attempt=attempt, reason="initial", quality=initial))
                continue
            tr, rms = solvers[curled].run(poses)
            xyz = tr[-1]
            stats = check_stack(xyz)
            reason = reject(stats, rms)
            if not reason and stats["max_z_m"] < (.04 if curled else .025):
                reason = "flat"
            if not reason:
                cameras, hidden = views(xyz[0], yaw, rng, family)
                if family == "double_roll" and min(hidden) != 4:
                    reason = "exposed"
            print(index, family, attempt, reason or "OK", f"height={stats['max_z_m']:.3f}",
                  f"rms={rms:.3f}", flush=True)
            if reason:
                rejected.append(dict(attempt=attempt, reason=reason, quality=stats, rms_m_s=rms))
                continue
            sample = dict(seed=args.seed, index=index, family=family, initial=[family],
                          solver=params, attempt=attempt, warp=wp.__version__, rejected=rejected,
                          seconds=(len(tr)-1)/10, rms_m_s=rms, quality=stats,
                          camera_bases=cameras, hidden_tips_2mm=hidden)
            tmp = path.with_suffix(".npz.tmp")
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, trajectory=tr)
            data.write_json(path.with_suffix(".json"), sample)
            tmp.replace(path)
            break
        else:
            raise RuntimeError(f"No acceptable {family} for {index}")


if __name__ == "__main__":
    main()
