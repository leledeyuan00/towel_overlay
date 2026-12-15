"""Unconstrained settling of towels released with uneven, converging velocities."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from docs.stack_hard import basis
from towel_features import cloth, cloth_render, data
from towel_features.stack_quality import check_stack, reject


def bend(xyz, normal, start, radius, angle):
    distance = np.maximum(0., xyz[:, :2] @ normal - start)
    theta = np.minimum(distance / radius, angle)
    tail = distance - theta * radius
    along = radius * np.sin(theta) + tail * np.cos(theta)
    xyz[:, :2] += (along - distance)[:, None] * normal
    xyz[:, 2] -= radius * (1. - np.cos(theta)) + tail * np.sin(theta)
    return dict(normal=normal.tolist(), start=start, radius=radius, angle=angle)


def flaps(rest, rng):
    """Asymmetric, nonparallel partial folds with unequal amounts of overhang."""
    xyz = rest - rest.mean(axis=0)
    params = []
    for sign in [-1, 1]:
        slope = rng.uniform(.13, .49)
        normal = np.array([sign * np.cos(slope), np.sin(slope)])
        params.append(bend(xyz, normal, rng.uniform(.104, .162),
                           rng.uniform(.027, .049), rng.uniform(1.9, 3.1)))
    return xyz, dict(kind="flaps", folds=params)


def underfold(rest, rng, n):
    """Round independent oblique folds into a subset of material corners."""
    xyz = rest - rest.mean(axis=0)
    corners = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    dims = np.array([.28, .2])
    params = []
    for sign in rng.permutation(corners)[:n]:
        intercept = rng.uniform([.14, .117], [.275, .196])
        normal = sign / intercept
        normal /= np.linalg.norm(normal)
        start = normal @ (sign * (dims - [intercept[0], 0.]))
        radius, angle = rng.uniform(.018, .029), rng.uniform(2.23, 3.04)
        params.append(bend(xyz, normal, start, radius, angle))
    return xyz, dict(kind="underfold", folds=params)


def release(family, rng):
    rest, _, uv, _ = cloth.canonical()
    if family == "tucked":
        kind = "underfold"
        squeeze, twist, tilt = rng.uniform(3., 6.), 1.7, .28
    elif family == "loose":
        kind = str(rng.choice(["wave", "wrinkle", "partial_fold", "underfold", "flaps"]))
        squeeze, twist, tilt = rng.uniform(2.5, 5.), 2.4, .95
    elif family == "bundle":
        kind = "flaps"
        squeeze, twist, tilt = rng.uniform(5., 8.), 2.6, .43
    else:
        raise ValueError(f"Unknown towel release: {family}")
    if kind == "underfold":
        xyz, params = underfold(rest, rng, 4 if family == "tucked" else rng.integers(2, 5))
    elif kind == "flaps":
        xyz, params = flaps(rest, rng)
    else:
        xyz, params = cloth.deform(rest, uv, kind, rng)
    xyz -= xyz.mean(axis=0)
    # Unequal convergence along two axes, with the outer material moving under
    # the centre. This is an initial impulse, not an ongoing attraction.
    phase = rng.uniform(-np.pi, np.pi)
    axis = np.array([np.cos(phase), np.sin(phase)])
    material = rest[:, :2] - [.28, .2]
    xy = xyz[:, :2]
    radial = np.sum((material / [.28, .2]) ** 2, axis=1)
    speed = squeeze * (1 + rng.uniform(.08, .32) * np.sin(13 * (material @ axis) + phase))
    v = -xy * speed[:, None]
    v += (xy @ axis)[:, None] * axis * rng.uniform(-1.5, 1.5)
    v += np.column_stack([-xy[:, 1], xy[:, 0]]) * rng.uniform(-twist, twist)
    height = (.65 - radial) * rng.uniform(.35, 1.1)
    height += rng.uniform(.06, .32) * np.sin(18 * (material @ axis) - phase)
    velocity = np.column_stack([v, height])
    rotation = Rotation.from_euler("xyz", [*rng.uniform(-tilt, tilt, 2), rng.uniform(-np.pi, np.pi)])
    xyz = rotation.apply(xyz)
    velocity = rotation.apply(velocity - velocity.mean(axis=0))
    xyz[:, 2] += rng.uniform(.08, .21) - xyz[:, 2].min()
    params.update(squeeze=squeeze, phase=phase)
    return xyz[None].astype(np.float32), velocity[None].astype(np.float32), params


def views(xyz, rng):
    _, faces, _, topo = cloth.canonical()
    corners = [c["vertex"] for c in topo["corners"]]
    az = rng.uniform(-np.pi, np.pi)
    chosen = []
    for tilt in [rng.uniform(.06, .49), rng.uniform(.55, .99)]:
        options = []
        for angle in az + np.arange(24) * np.pi / 12:
            camera = basis(angle, tilt, rng.uniform(-np.pi, np.pi))
            screen = xyz @ camera.T
            tips = screen[corners]
            depth = cloth_render.ray_depths(screen, faces, tips[:, :2])
            gaps = tips[:, 2] - depth
            options.append((int((gaps > .002).sum()), camera.tolist()))
        best = max(n for n, _ in options)
        preferred = [m for n, m in options if n == best]
        chosen.append((best, preferred[rng.integers(len(preferred))]))
    return [m for _, m in chosen], [n for n, _ in chosen]


def family_at(index):
    # Rotate the families between background pairs in successive triplets.
    return ("loose", "tucked", "bundle")[(index + index // 3) % 3]


def impulse(family, rng):
    low, high = {"loose": (14, 37), "tucked": (53, 99), "bundle": (86, 145)}[family]
    return dict(frames=int(rng.integers(10, 15)), kx=rng.uniform(low, high),
                ky=rng.uniform(low * .68, high))


def radius(xyz):
    xy = xyz[..., :2].reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1))))


def main():
    import warp as wp
    from docs.stack_drop import PARAMS, Drop

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v5"))
    parser.add_argument("--stacks", type=int, default=60)
    parser.add_argument("--seed", type=int, default=921)
    args = parser.parse_args()
    out = args.root / "physics"
    out.mkdir(parents=True, exist_ok=True)
    wp.init()
    wp.set_device("cuda:0")
    params = dict(PARAMS, edge_ke=.018)
    drop = Drop(1, params)
    for index in range(args.stacks):
        path = out / f"{index:03}.npz"
        family = family_at(index)
        if path.exists():
            old = data.read_json(path.with_suffix(".json"))
            if (old["seed"], old["solver"], old.get("family")) != (args.seed, params, family):
                raise ValueError(f"Cannot reuse an incompatible pose: {path}")
            continue
        rejected = []
        for attempt in range(40):
            rng = np.random.default_rng([args.seed, index, attempt])
            start, v, shape = release(family, rng)
            initial = check_stack(start)
            if (initial["self_intersections"] or initial["min_stretch"] < .92
                    or initial["max_stretch"] > 1.08):
                rejected.append(dict(attempt=attempt, reason="initial"))
                continue
            force = impulse(family, rng)
            velocity = v * .4
            trajectory, rms = drop.run(start, velocity, force)
            xyz = trajectory[-1]
            stats = check_stack(xyz)
            r = radius(xyz)
            reason = reject(stats, rms)
            if not reason and family == "bundle" and (r > .155 or stats["max_z_m"] < .05):
                reason = "spread"
            if not reason and family == "loose" and r < .158:
                reason = "compact"
            if not reason and family == "tucked" and stats["max_z_m"] < .035:
                reason = "flat"
            if not reason:
                cameras, hidden = views(xyz[0], rng)
                if family == "tucked" and max(hidden) != 4:
                    reason = "exposed"
            print(index, family, attempt, reason or "OK", f"r={r:.3f} h={stats['max_z_m']:.3f}",
                  flush=True)
            if reason:
                rejected.append(dict(attempt=attempt, reason=reason, quality=stats, rms_m_s=rms))
                continue
            sample = dict(index=index, seed=args.seed, attempt=attempt, family=family,
                          warp=wp.__version__, solver=params, compression=force, initial=shape,
                          seconds=(len(trajectory) - 1) / 10, rms_m_s=rms, radius_m=r,
                          quality=stats, camera_bases=cameras, hidden_tips_2mm=hidden,
                          rejected=rejected)
            tmp = path.with_suffix(".npz.tmp")
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, trajectory=trajectory, velocity=velocity)
            data.write_json(path.with_suffix(".json"), sample)
            tmp.replace(path)
            break
        else:
            raise RuntimeError(f"Insufficient acceptable samples for {index}: {family}")


if __name__ == "__main__":
    main()
