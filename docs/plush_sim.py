"""Generate independent towel drops in spatially separated GPU lanes."""

import argparse
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import warp as wp
import warp.sim

from docs import drum_sim, tumble
from docs.stack_drop import damp
from towel_features import cloth, data, plush


@wp.kernel
def squeeze(q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
            origins: wp.array(dtype=wp.vec3), gains: wp.array(dtype=wp.vec3), frame: int):
    i = wp.tid()
    lane = i // 2337
    delta = q[i] - origins[lane]
    g = gains[lane]
    if float(frame) < g[2]:
        v[i] = v[i] - wp.vec3(delta[0] * g[0], delta[1] * g[1], 0.) / 60.


class Simulator:
    def __init__(self, lanes):
        self.lanes = lanes
        origins = np.array([[(i % 5)*1.5, (i // 5)*1.5, 0.] for i in range(lanes)], np.float32)
        self.centers = origins
        self.origins = wp.array(origins, dtype=wp.vec3)
        self.model = drum_sim.cloth_model(dict(nx=57, ny=41, count=lanes),
                                          dict(radius=.00485, hz=1200))
        solver = wp.sim.XPBDIntegrator(iterations=10, soft_contact_relaxation=.48)
        a, b = self.model.state(), self.model.state()
        self.model.particle_grid.build(a.particle_q, .011)
        with wp.ScopedCapture() as capture:
            for _ in range(20):
                self.model.particle_grid.build(a.particle_q, .011)
                solver.simulate(self.model, a, b, 1/1200.)
                wp.launch(damp, dim=self.model.particle_count, inputs=[b.particle_qd, .9975])
                a, b = b, a
        self.a, self.b, self.graph = a, b, capture.graph

    def run(self, starts, velocities, forces):
        pos = np.asarray(starts, np.float32) + self.centers[:, None]
        for state in (self.a, self.b):
            state.particle_q.assign(pos.reshape(-1, 3))
            state.particle_qd.assign(np.asarray(velocities, np.float32).reshape(-1, 3))
            state.clear_forces()
        gains = wp.array(np.asarray(forces, np.float32), dtype=wp.vec3)
        for frame in range(90):
            if frame < 15:
                wp.launch(squeeze, dim=self.model.particle_count,
                          inputs=[self.a.particle_q, self.a.particle_qd, self.origins, gains, frame])
            wp.capture_launch(self.graph)
            if frame in (14, 29, 59, 89):
                pos = self.a.particle_q.numpy().reshape(pos.shape) - self.centers[:, None]
                if not np.isfinite(pos).all() or np.max(abs(pos[:, :, :2])) > .70:
                    raise ValueError("Escaped lane")
        speed = self.a.particle_qd.numpy().reshape(pos.shape)
        rms = np.sqrt(np.mean((speed**2).sum(axis=2), axis=1))
        p = pos.reshape(self.lanes, 41, 57, 3)
        mesh = np.concatenate([p[:, :1], p[:, :2].mean(1, keepdims=True), p[:, 1:-1],
                               p[:, -2:].mean(1, keepdims=True), p[:, -1:]], axis=1)
        return mesh.reshape(self.lanes, -1, 3), rms


def batch(sim, seed, first):
    starts, velocities, gains, records = [], [], [], []
    keep = np.repeat(np.r_[0, 2:41, 42], 57) * 57 + np.tile(np.arange(57), 41)
    for index in range(first, first + sim.lanes):
        family = ("loose", "bundle", "tucked", "local")[index % 4]
        rng = np.random.default_rng([seed, index])
        kind = "loose" if family == "local" else family
        p, v, shape = tumble.release(kind, rng)
        if family == "local":
            for _ in range(24):
                if shape["kind"] in ("underfold", "partial_fold"):
                    break
                p, v, shape = tumble.release(kind, rng)
        force = tumble.impulse(kind, rng)
        starts.append(p[0, keep])
        velocities.append(.38 * v[0, keep])
        gains.append([force["kx"], force["ky"], force["frames"]])
        records.append(dict(seed=seed, candidate=index, family=family, initial=shape, impulse=force))
    xyz, speeds = sim.run(starts, velocities, gains)
    return zip(records, xyz, speeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v9"))
    parser.add_argument("--seed", type=int, default=9281)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    out = args.root / "physics"
    out.mkdir(parents=True, exist_ok=True)
    lanes = 20
    sim = Simulator(lanes)
    index, first = 0, 0
    rejects = Counter()
    while (out / f"{index:03}.npz").exists():
        meta = data.read_json(out / f"{index:03}.json")
        if meta["seed"] != args.seed:
            raise ValueError("Unexpected seed")
        first, rejects = meta["candidate"] + 1, Counter(meta["rejects"])
        index += 1
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        while index < args.count:
            if first > args.count * 10 + 100:
                raise ValueError("Low acceptance rate")
            for result in pool.map(plush.settle, batch(sim, args.seed, first)):
                first += 1
                if isinstance(result, str):
                    rejects[result] += 1
                    continue
                meta, surface = result
                path = out / f"{index:03}.npz"
                temp = path.with_suffix(".npz.tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **surface)
                data.write_json(path.with_suffix(".json"), dict(index=index, warp=wp.__version__,
                                                                rejects=dict(rejects), **meta))
                temp.replace(path)
                index += 1
                if index == args.count:
                    break
            print(index, first, dict(rejects), flush=True)


if __name__ == "__main__":
    main()
