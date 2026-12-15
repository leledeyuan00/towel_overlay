"""Batched Warp XPBD cloth with a tipping, ribbed rotating drum boundary."""

import argparse
from pathlib import Path

import numpy as np
import warp as wp
import warp.sim

from docs import drum
from docs.stack_drop import damp
from towel_features import data


@wp.kernel
def wall(positions: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3),
         released: wp.array(dtype=int), clock: wp.array(dtype=int),
         animation: wp.array2d(dtype=float), radius: float, half: float, height: float):
    i = wp.tid()
    if released[i] != 0:
        return
    step = clock[0]
    pitch = animation[step, 0]
    spin = animation[step, 2]
    axis = wp.vec3(0., -wp.cos(pitch), -wp.sin(pitch))
    up = wp.vec3(0., -wp.sin(pitch), wp.cos(pitch))
    pos = positions[i] - wp.vec3(0., 0., height)
    axial = wp.dot(pos, axis)
    opened = animation[step, 4] > 0.5
    if opened and axial > half + 0.016:
        released[i] = 1
        return
    shift = wp.vec3()
    if axial < -half:
        shift = (-half - axial) * axis
    if not opened and axial > half:
        shift = (half - axial) * axis
    radial = pos - axial * axis
    r = wp.length(radial)
    if r > radius - 0.08:
        # Three raised lifters travel with the cylinder.
        angle = wp.atan2(wp.dot(radial, up), pos[0]) - spin
        dist = (1.0 - wp.cos(3.0 * angle)) * radius * radius
        ridge = 0.075 * wp.exp(-dist / 0.012)
        excess = r - radius + ridge
        if excess > 0.0:
            n = radial / r
            slope = -ridge * 3.0 * radius * wp.sin(3.0 * angle) / 0.012
            shift = shift - excess * (n + slope * wp.cross(axis, n)) / (1.0 + slope * slope)
    if wp.length(shift) > 0.0:
        omega = animation[step, 1] * wp.vec3(1., 0., 0.) + animation[step, 3] * axis
        wall_speed = wp.cross(omega, pos)
        rel = velocities[i] - wall_speed
        normal = wp.normalize(shift)
        vn = wp.min(wp.dot(rel, normal), 0.0)
        tangent = rel - vn * normal
        friction = wp.min(1.0, -0.65 * vn / (wp.length(tangent) + 1.e-6))
        positions[i] = positions[i] + shift
        velocities[i] = wall_speed + (1.0 - friction) * tangent


@wp.kernel
def tick(clock: wp.array(dtype=int)):
    clock[0] = clock[0] + 1


HZ = 480
FPS = 20
SECONDS = 6


def cloth_model(cfg, params):
    """Mass-spring cloth with axial, bias and bend links and spatial contacts."""
    builder = wp.sim.ModelBuilder(up_vector=(0., 0., 1.), gravity=-9.81)
    nx, ny = cfg["nx"], cfg["ny"]
    rest, _ = drum.grid(nx, ny)
    mass = .4 * .56 * .40 / len(rest)
    for cloth in range(cfg["count"]):
        base = cloth * len(rest)
        for p in rest:
            builder.add_particle(wp.vec3(p), wp.vec3(), mass, radius=params["radius"])
        for j in range(ny):
            for i in range(nx):
                a = base + j * nx + i
                for dx, dy, stiffness in [(1, 0, .18), (0, 1, .18), (1, 1, .08),
                                          (-1, 1, .08), (2, 0, .01), (0, 2, .01)]:
                    if 0 <= i + dx < nx and j + dy < ny:
                        builder.add_spring(a, a + dx + dy * nx,
                                           stiffness * mass * params.get("hz", HZ)**2, 0., 0.)
    model = builder.finalize()
    model.ground = True
    # Warp 1.8.2's particle friction damps even common translation of a
    # contacting pair. Keep normal contacts and the separate wall/floor friction.
    model.particle_mu = 0.
    model.particle_cohesion = 0.
    model.soft_contact_mu = .55
    return model


def simulate(cfg, target):
    nx, ny, count = cfg["nx"], cfg["ny"], cfg["count"]
    params = dict(method="XPBD", dt=1 / HZ, iterations=8, drag=.9993,
                  radius=.415 * .56 / (nx - 1))
    model = cloth_model(cfg, params)
    solver = wp.sim.XPBDIntegrator(iterations=params["iterations"], soft_contact_relaxation=.48)
    positions = drum.load_towels(cfg)
    a, b = model.state(), model.state()
    for state in (a, b):
        state.particle_q.assign(positions.reshape(-1, 3))
        state.particle_qd.zero_()
        state.clear_forces()
    model.particle_grid.build(a.particle_q, params["radius"] * 2.5)
    animated = np.asarray([drum.motion(i / HZ, cfg) for i in range(SECONDS * HZ)], np.float32)
    animation = wp.array(animated, dtype=float)
    clock = wp.zeros(1, dtype=int)
    size = count * nx * ny
    mask = wp.zeros(size, dtype=int)
    args = [mask, clock, animation, float(cfg["radius"] - .006),
            cfg["half_length"] - .006, float(cfg["center_z"])]
    with wp.ScopedCapture() as capture:
        for _ in range(8):
            model.particle_grid.build(a.particle_q, params["radius"] * 2.5)
            solver.simulate(model, a, b, params["dt"])
            wp.launch(wall, dim=size, inputs=[b.particle_q, b.particle_qd, *args])
            wp.launch(damp, dim=size, inputs=[b.particle_qd, params["drag"]])
            wp.launch(tick, dim=1, inputs=[clock])
            a, b = b, a
    trajectory, speeds, released = [positions], [0.], [0.]
    for frame in range(1, SECONDS * FPS + 1):
        for _ in range(HZ // FPS // 8):
            wp.capture_launch(capture.graph)
        q = a.particle_q.numpy().reshape(positions.shape)
        rms = float(np.sqrt((a.particle_qd.numpy() ** 2).sum(1).mean()))
        if not np.isfinite(q).all() or not np.isfinite(rms) or np.abs(q).max() > 8:
            raise ValueError(f"Unstable integration at frame {frame}")
        trajectory.append(q)
        speeds.append(rms)
        released.append(float(mask.numpy().mean()))
        if frame % 20 == 0:
            print(count, frame / FPS, f"z={q[...,2].min():.4f}..{q[...,2].max():.3f}",
                  f"released={released[-1]:.3f} speed={rms:.3f}", flush=True)
    assert int(clock.numpy()[0]) == SECONDS * HZ
    data.write_json(target.with_suffix(".json"), dict(config=cfg, params=params,
                                                      fps=FPS, version=wp.__version__))
    np.savez_compressed(target, trajectory=np.stack(trajectory).reshape(-1, count, ny, nx, 3),
                        speeds=speeds, released=released)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=drum.ROOT)
    parser.add_argument("--counts", nargs="+", type=int, default=drum.COUNTS)
    parser.add_argument("--seed", type=int, default=614)
    args = parser.parse_args()
    out = args.root / "discharge"
    out.mkdir(parents=True, exist_ok=True)
    wp.init()
    wp.set_device("cuda:0")
    for n in args.counts:
        for view in range(4):
            cfg = drum.configure(n, args.seed + view)
            target = out / f"{n:03}_{view}.npz"
            if target.exists():
                if data.read_json(target.with_suffix(".json"))["config"] != cfg:
                    raise ValueError("Existing run uses different parameters")
                continue
            simulate(cfg, target)


if __name__ == "__main__":
    main()
