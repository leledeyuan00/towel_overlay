"""Export calibrated USD stills of landed V6 towel piles."""

import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom, UsdLux, UsdShade

from docs.isaac_export import T, _textures
from docs.stack_export import BACKGROUNDS, _build, _finish, _surface, _verify
from towel_features import cloth, data


def _camera(xyz, meta):
    view = meta["view"]
    yaw = (0.35, -0.76, -0.42, 0.89)[view]
    elevation = (1.25, 0.61, 1.48, 0.77)[view]
    right = np.array([np.cos(yaw), np.sin(yaw), 0.])
    forward = np.array([-right[1]*np.cos(elevation), right[0]*np.cos(elevation), -np.sin(elevation)])
    basis = np.stack([right, np.cross(forward, right), forward])
    projected = xyz.reshape(-1, 3) @ basis.T
    low, high = projected.min(axis=0), projected.max(axis=0)
    center = (low + high) * 0.5
    window = (high - low)[:2].max() / 0.87
    center[2] = low[2] - 2.
    return dict(model="orthographic", size=640, pixels_per_m=640 / window,
                origin_m=(center @ basis).tolist(), world_to_camera=basis.tolist(),
                pixel_center="integer", depth="positive forward, metres")


def _scene(xyz, faces, uv, camera, meta, seed):
    background = meta["background"]
    stage = _build(xyz, faces, uv, camera, background, seed)
    stage.RemovePrim("/World/Set")
    UsdGeom.Scope.Define(stage, "/World/Set")
    _surface(stage, background, (-4., 4., -4., 4.), 0.)
    surface = UsdGeom.Mesh.Get(stage, "/World/Set/Surface")
    UsdGeom.PrimvarsAPI(surface).GetPrimvar("st").Set([(0, 0), (4, 0), (4, 8), (0, 8)])
    tex = UsdShade.Shader.Get(stage, "/World/Looks/Surface/Albedo")
    for axis in ("S", "T"):
        tex.CreateInput("wrap" + axis, T.Token).Set("repeat")

    scale = max(1., camera["size"] / camera["pixels_per_m"])
    target = np.mean(xyz, axis=(0, 1))
    position = target + np.array([-0.41, -0.72, 0.74])*scale
    light = UsdLux.RectLight.Get(stage, "/World/Key")
    light.GetWidthAttr().Set(0.7*scale)
    light.GetHeightAttr().Set(0.5*scale)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    light.GetOrderedXformOps()[0].Set(transform.GetInverse())
    return stage


def export(root, count, source=Path("outputs/mesh_v2_rerun")):
    if count < 1:
        raise ValueError("At least one pile frame is required")
    rest, faces, uv, topology = cloth.canonical()
    if data.read_json(source / "topology.json") != topology:
        raise ValueError("Template does not match V2 topology")
    (root / "scenes").mkdir(parents=True, exist_ok=True)
    _textures(source, root, data.read_json(source / "mesh_config.json"))
    for background in BACKGROUNDS:
        _finish(root, background)
    records = []
    for index in range(count):
        meta = data.read_json(root / f"physics/{index:03}.json")
        with np.load(root / f"physics/{index:03}.npz", allow_pickle=False) as frame:
            xyz = np.asarray(frame["xyz"], dtype=np.float64)
        if (meta["phase"] != "pile" or meta["background"] not in BACKGROUNDS
                or meta["view"] not in range(4) or not meta["run_id"] or not np.isfinite(meta["time_s"])):
            raise ValueError(f"Invalid pile metadata for frame {index}")
        if (xyz.shape != (meta["count"], *rest.shape) or not len(xyz) or not np.isfinite(xyz).all()):
            raise ValueError(f"Invalid cloth array for frame {index}")
        camera = _camera(xyz, meta)
        seed = 6240 + index
        stage = _scene(xyz, faces, uv, camera, meta, seed)
        path = root / f"scenes/{index:03}.usdc"
        if not stage.GetRootLayer().Export(str(path)):
            raise OSError(path)
        error = _verify(path, xyz, camera, faces, uv)
        records.append(dict(meta, index=index, stack_id=index, kind="pile",
                            sample_id=f"pile_{index:03}", camera=camera, light_seed=seed,
                            scene=path.relative_to(root).as_posix(),
                            surface_map=f"{meta['background']}.png", max_reprojection_error_px=error))
        print(f"Exported {index:03} {meta['phase']} ({len(xyz)} towels)", flush=True)
    data.write_json(root / "scenes.json", records)
    print("Maximum projection error:", max(r["max_reprojection_error_px"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v6_piles"))
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    export(args.root, args.count)
