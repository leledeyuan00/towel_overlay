"""Offline gravitational cloth drops with the Warp VBD self-contact solver."""

import argparse
import time
from pathlib import Path

import numpy as np
import warp as wp
import warp.sim
from scipy.spatial.transform import Rotation

from towel_features import cloth, data
from towel_features.stack_quality import check_stack, reject


PARAMS = dict(dt=1 / 600, iterations=5, gravity=-9.81, density=0.4,
              tri_ke=320., tri_ka=320., tri_kd=0.00001, edge_ke=0.006,
              edge_kd=0.00001, radius=0.002, contact=0.0028, margin=0.004,
              contact_ke=450., contact_kd=0.0001, friction=0.55, drag=0.997)


@wp.kernel
def damp(velocity: wp.array(dtype=wp.vec3), factor: float):
    i = wp.tid()
    velocity[i] = velocity[i] * factor


@wp.kernel
def gather(q: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3), gain: wp.vec2):
    i = wp.tid()
    velocity[i] = velocity[i] - wp.vec3(q[i][0] * gain[0], q[i][1] * gain[1], 0.)


@wp.kernel
def displacement(q: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
                 center: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    wp.atomic_add(center, 0, (q[i] - rest[i]) / float(q.shape[0]))


@wp.kernel
def retain_roll(q: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
                center: wp.array(dtype=wp.vec3), velocity: wp.array(dtype=wp.vec3),
                gain: float):
    i = wp.tid()
    velocity[i] = velocity[i] + gain * (rest[i] + center[0] - q[i])


def release(count, rng):
    rest, _, uv, _ = cloth.canonical()
    poses, kinds = [], []
    floor = rng.uniform(0.045, 0.10)
    for layer in range(count):
        kind = str(rng.choice(["wrinkle", "drape", "partial_fold", "wave", "partial_fold"]))
        xyz, _ = cloth.deform(rest, uv, kind, rng)
        angle = rng.uniform(-np.pi, np.pi)
        tilt = rng.uniform(0.05, 1.22 if count == 1 else 0.73) * rng.choice([-1, 1])
        rot = Rotation.from_euler("xyz", [rng.uniform(-0.28, 0.28), tilt, angle])
        xyz = rot.apply(xyz - xyz.mean(axis=0))
        xyz[:, :2] += rng.uniform(-0.068, 0.068, 2)
        xyz[:, 2] += floor - xyz[:, 2].min()
        floor = xyz[:, 2].max() + rng.uniform(0.025, 0.07)
        poses.append(xyz)
        kinds.append(kind)
    return np.array(poses, dtype=np.float32), kinds


class Drop:
    def __init__(self, count, params=None):
        self.params = p = PARAMS if params is None else params
        rest, faces, _, _ = cloth.canonical()
        builder = wp.sim.ModelBuilder(up_vector=(0., 0., 1.), gravity=p["gravity"])
        for i in range(count):
            builder.add_cloth_mesh(
                pos=wp.vec3(0., 0., 0.1 * i), rot=wp.quat_identity(), scale=1.,
                vertices=[wp.vec3(v) for v in rest], indices=faces.ravel(),
                vel=wp.vec3(), particle_radius=p["radius"],
                **{k: p[k] for k in ("density", "tri_ke", "tri_ka", "tri_kd", "edge_ke", "edge_kd")},
            )
        builder.color()
        model = builder.finalize()
        model.ground = True
        model.soft_contact_ke = p["contact_ke"]
        model.soft_contact_kd = p["contact_kd"]
        model.soft_contact_mu = p["friction"]
        model.soft_contact_radius = p["contact"]
        model.soft_contact_margin = p["margin"]
        self.solver = wp.sim.VBDIntegrator(model, p["iterations"], handle_self_contact=True)
        self.a, self.b = model.state(), model.state()
        self.model = model
        self.graph = None
        if p.get("roll_spring", 0):
            if count != 1:
                raise ValueError("The roll constraint is for individual towels")
            self.rest = wp.empty_like(self.a.particle_q)
            self.center = wp.zeros(1, dtype=wp.vec3)

    def step(self):
        # An even number of substeps leaves the latest state in buffer a.
        for _ in range(10):
            if self.params.get("roll_spring", 0):
                # The template follows translation; no vertex is pinned to the world.
                self.center.zero_()
                args = [self.a.particle_q, self.rest, self.center]
                wp.launch(displacement, dim=self.model.particle_count, inputs=args)
                gain = self.params["dt"] * self.params["roll_spring"]
                wp.launch(retain_roll, dim=self.model.particle_count,
                          inputs=[*args, self.a.particle_qd, gain])
            self.solver.simulate(self.model, self.a, self.b, self.params["dt"])
            wp.launch(damp, dim=self.model.particle_count, inputs=[self.b.particle_qd, self.params["drag"]])
            self.a, self.b = self.b, self.a

    def run(self, poses, velocity=None, squeeze=None):
        if self.params.get("roll_spring", 0):
            self.rest.assign(poses.reshape(-1, 3))
        for state in (self.a, self.b):
            state.particle_q.assign(poses.reshape(-1, 3))
            if velocity is None:
                state.particle_qd.zero_()
            else:
                state.particle_qd.assign(velocity.reshape(-1, 3))
            state.clear_forces()
        if self.graph is None:
            self.solver.rebuild_bvh(self.a)
            with wp.ScopedCapture() as capture:
                self.step()
            self.graph = capture.graph
        trajectory = [poses]
        for frame in range(300):
            if squeeze and frame < squeeze["frames"]:
                gain = wp.vec2(squeeze["kx"] / 60., squeeze["ky"] / 60.)
                wp.launch(gather, dim=self.model.particle_count,
                          inputs=[self.a.particle_q, self.a.particle_qd, gain])
            wp.capture_launch(self.graph)
            if (frame + 1) % 6 == 0:
                xyz = self.a.particle_q.numpy().reshape(poses.shape)
                trajectory.append(xyz)
                rms = float(np.sqrt(np.mean(np.sum(self.a.particle_qd.numpy() ** 2, axis=1))))
                if frame >= 59 and rms < 0.045 and xyz[:, :, 2].max() < 0.15:
                    break
        return np.stack(trajectory), rms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v4"))
    parser.add_argument("--stacks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=94)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    out = args.root / "physics"
    out.mkdir(parents=True, exist_ok=True)
    solvers = {}
    for index in range(args.start, args.stacks):
        path = out / f"{index:03}.npz"
        if path.exists():
            prior = data.read_json(path.with_suffix(".json"))
            if prior["solver"] != PARAMS or prior["seed"] != args.seed:
                raise ValueError("Existing sample uses different solver or seed")
            continue
        start = time.monotonic()
        count = (1, 2, 3, 2, 3)[index % 5]
        if count not in solvers:
            solvers[count] = Drop(count)
        rejected = []
        for attempt in range(30):
            poses, kinds = release(count, np.random.default_rng([args.seed, index, attempt]))
            trajectory, rms = solvers[count].run(poses)
            xyz = trajectory[-1]
            stats = check_stack(xyz)
            reason = reject(stats, rms)
            sample = dict(seed=args.seed, index=index, initial=kinds, solver=PARAMS, attempt=attempt,
                          warp=wp.__version__, seconds=(len(trajectory)-1)/10, rms_m_s=rms, quality=stats)
            print(index, attempt, reason or "OK", f"{time.monotonic()-start:.1f}s",
                  f"speed={rms:.3f} stretch={stats['min_stretch']},{stats['max_stretch']}", flush=True)
            if reason:
                rejected.append(dict(reason=reason, **sample))
                continue
            tmp = path.with_suffix(".npz.tmp")
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, trajectory=trajectory)
            data.write_json(path.with_suffix(".json"), dict(rejected=rejected, **sample))
            tmp.replace(path)
            break
        else:
            raise RuntimeError(f"Failed to obtain a stable scene for {index}")


if __name__ == "__main__":
    main()
