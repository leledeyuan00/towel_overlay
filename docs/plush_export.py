"""Export fixed plush towel shells and calibrated, possibly cropped RGB views."""

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from docs.isaac_export import T, make_stage
from docs.isaac_render import digest
from docs.stack_export import BACKGROUNDS, _finish, _surface
from towel_features import cloth_render, data


SURFACES = (*BACKGROUNDS, "warm_table")
TEXTURES = ("atlas.png", "normal.png", *(f"{name}.png" for name in SURFACES))


def _warm_table(path):
    rng = np.random.default_rng(953)
    h, w = 1024, 2048
    grain = rng.normal(0, 1.9, (h, w)).astype(np.float32)
    wear = cv2.resize(rng.normal(0, 1.7, (24, 48)).astype(np.float32), (w, h),
                      interpolation=cv2.INTER_CUBIC)
    for _ in range(360):
        a = rng.integers([w, h])
        b = a + rng.integers([-85, -37], [85, 37])
        cv2.line(wear, a, b, float(rng.uniform(-22, -5)))
        cv2.line(wear, a + 1, b + 1, float(rng.uniform(3, 9)))
    field = grain + cv2.GaussianBlur(wear, (3, 3), 0.55)
    rgb = np.clip(field[..., None] + [226, 218, 202], 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def _textures(source, root):
    manifest = root / "plush_textures.json"
    atlas = data.read_rgb(source / "atlas.png")
    expected = data.read_json(source / "mesh_config.json")["texture"]["atlas_rgb_sha256"]
    if hashlib.sha256(atlas.tobytes()).hexdigest() != expected:
        raise ValueError("Reference fabric atlas has changed")
    if manifest.exists():
        checksums = {name: digest(root / name) for name in TEXTURES}
        if checksums != data.read_json(manifest) or checksums["atlas.png"] != digest(source / "atlas.png"):
            raise ValueError("Existing textures differ from the original export")
        return
    if any((root / name).exists() for name in TEXTURES) or (root / "scenes.json").exists():
        raise ValueError("Refusing to replace untracked textures")
    shutil.copyfile(source / "atlas.png", root / "atlas.png")
    # Photographic loop contrast plus fine fibres, not measured displacement.
    gray = cv2.cvtColor(atlas, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    relief = gray - cv2.GaussianBlur(gray, (0, 0), 3.0)
    rng = np.random.default_rng(908)
    fuzz = rng.normal(0, 0.012, gray.shape).astype(np.float32)
    dy, dx = np.gradient(6.0 * relief + 4.0 * fuzz)
    normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    Image.fromarray(np.rint(127.5 * (1 + normal)).astype(np.uint8)).save(root / "normal.png")
    for name in BACKGROUNDS:
        _finish(root, name)
    _warm_table(root / "warm_table.png")
    data.write_json(manifest, {name: digest(root / name) for name in TEXTURES})


def _normals(shell, faces):
    # Weight by corner angle rather than area: the thin sidewall triangles
    # still contribute to the rounded hem even on a comparatively coarse grid.
    pts = shell[faces]
    edges = np.roll(pts, -1, axis=1) - pts
    lengths = np.linalg.norm(edges, axis=2, keepdims=True)
    if lengths.min() <= 0:
        raise ValueError("Collapsed shell edge")
    edges /= lengths
    normals = np.cross(edges[:, 0], edges[:, 1])
    area = np.linalg.norm(normals, axis=1, keepdims=True)
    if area.min() <= 0:
        raise ValueError("Degenerate shell face")
    normals /= area
    cosines = -np.sum(edges * np.roll(edges, 1, axis=1), axis=2)
    angles = np.arccos(np.clip(cosines, -1, 1))
    result = np.zeros_like(shell)
    for i in range(3):
        np.add.at(result, faces[:, i], angles[:, i, None] * normals)
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    if lengths.min() <= 0:
        raise ValueError("Invalid shell normals")
    return result / lengths


def _build(shell, faces, uv, camera, background, seed):
    stage = make_stage(shell, faces, uv, camera, seed)
    layer = stage.GetRootLayer()
    Sdf.CopySpec(layer, "/World/Towel", layer, "/World/Towel_0")
    stage.RemovePrim("/World/Towel")
    stage.RemovePrim("/World/Table")
    mesh = UsdGeom.Mesh.Get(stage, "/World/Towel_0")
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(_normals(shell, faces)))
    rng = np.random.default_rng(seed)
    fabric = UsdShade.Shader.Get(stage, "/World/Looks/Fabric/Preview")
    fabric.GetInput("roughness").Set(float(rng.uniform(0.82, 0.97)))
    for name in ("normal", "diffuseColor"):
        tex = UsdShade.Shader.Get(stage, "/World/Looks/Fabric/" + name)
        for axis in ("S", "T"):
            tex.CreateInput("wrap" + axis, T.Token).Set("clamp")

    UsdGeom.Scope.Define(stage, "/World/Set")
    _surface(stage, background, (-3., 3., -3., 3.), 0.)
    surface = UsdGeom.Mesh.Get(stage, "/World/Set/Surface")
    offset = rng.uniform(-0.19, 0.19, 2)
    coords = np.array([[-1., -2.5], [2., -2.5], [2., 3.5], [-1., 3.5]]) + offset
    UsdGeom.PrimvarsAPI(surface).GetPrimvar("st").Set(Vt.Vec2fArray.FromNumpy(coords.astype(np.float32)))
    tex = UsdShade.Shader.Get(stage, "/World/Looks/Surface/Albedo")
    for axis in ("S", "T"):
        tex.CreateInput("wrap" + axis, T.Token).Set("repeat")

    key = UsdLux.RectLight.Get(stage, "/World/Key")
    angle = rng.uniform(-np.pi, np.pi)
    reach = rng.uniform(0.36, 0.68)
    target = shell.mean(axis=0, dtype=np.float64)
    position = target + [reach*np.cos(angle), reach*np.sin(angle), rng.uniform(0.66, 0.89)]
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position), Gf.Vec3d(*target), Gf.Vec3d(0, 1, 0))
    key.GetOrderedXformOps()[0].Set(transform.GetInverse())
    width, height = rng.uniform([0.46, 0.37], [0.83, 0.63])
    key.GetWidthAttr().Set(float(width))
    key.GetHeightAttr().Set(float(height))
    key.GetIntensityAttr().Set(float(rng.uniform(2.7, 3.6) / (width * height)))
    key.CreateColorTemperatureAttr().Set(float(rng.uniform(4750, 7100)))
    key.CreateEnableColorTemperatureAttr().Set(True)
    UsdLux.DomeLight.Get(stage, "/World/Fill").GetIntensityAttr().Set(float(rng.uniform(0.25, 0.44)))
    return stage


def _verify(path, shell, faces, uv, camera):
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.Mesh.Get(stage, "/World/Towel_0")
    loaded = np.asarray(mesh.GetPointsAttr().Get())
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()
    if (not np.array_equal(loaded, shell)
            or not np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel())
            or not np.array_equal(st, np.column_stack([uv[:, 0], 1 - uv[:, 1]]))):
        raise ValueError(f"USD geometry mismatch: {path}")
    frustum = UsdGeom.Camera.Get(stage, "/World/Camera").GetCamera().frustum
    transform = np.asarray(frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix())
    clip = np.column_stack((loaded, np.ones(len(loaded)))) @ transform
    ndc = clip[:, :3] / clip[:, 3:]
    # The supplied crop is intentional; only the near/far planes must be clear.
    if np.abs(ndc[:, 2]).max() >= 1:
        raise ValueError(f"Depth clipping in {path}")
    pixels = (ndc[:, :2] * [1, -1] + 1) * camera["size"] / 2 - 0.5
    error = float(np.max(np.abs(pixels - cloth_render.project(shell, camera)[:, :2])))
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError(f"Reprojection error {error}: {path}")
    return error


def export(root, count, source=Path("outputs/mesh_v2_rerun")):
    if count < 1:
        raise ValueError("At least one plush frame required")
    (root / "scenes").mkdir(parents=True, exist_ok=True)
    _textures(source, root)
    manifest = root / "scenes.json"
    records = data.read_json(manifest) if manifest.exists() else []
    old = len(records)
    try:
        for i in range(count):
            physical = root / f"physics/{i:03}.npz"
            meta = data.read_json(physical.with_suffix(".json"))
            camera, background = meta["camera"], meta["background"]
            if background not in SURFACES or camera["model"] != "orthographic":
                raise ValueError(f"Unexpected camera or background for frame {i}")
            path = root / f"scenes/{i:03}.usdc"
            record = dict(index=i, stack_id=i, kind="plush", count=1, sample_id=f"plush_{i:03}",
                          camera=camera, background=background, surface_map=f"{background}.png",
                          scene=path.relative_to(root).as_posix(), physics_sha256=digest(physical),
                          light_seed=9000+i)
            if i < old:
                if (any(records[i].get(k) != v for k, v in record.items())
                        or records[i]["scene_sha256"] != digest(path)):
                    raise ValueError(f"Existing frame {i} has changed; choose a fresh output")
                continue
            temp = path.with_suffix(".tmp.usdc")
            receipt = path.parent / ".verified" / f"{i:03}.json"
            if (root / f"captures/{i:03}.json").exists():
                raise ValueError(f"Untracked scene or capture: {path}")
            if receipt.exists():
                # The process may have stopped on either side of the USD rename,
                # before the combined manifest was committed.
                saved = data.read_json(receipt)
                candidate = path if path.exists() else temp
                if (any(saved.get(k) != v for k, v in record.items())
                        or not candidate.is_file() or candidate.is_symlink()
                        or saved["scene_sha256"] != digest(candidate)):
                    raise ValueError(f"Interrupted frame {i} has changed; choose a fresh output")
                if candidate == temp:
                    temp.rename(path)
                records.append(saved)
                continue
            if path.exists() or path.is_symlink():
                raise ValueError(f"Untracked scene or capture: {path}")
            with np.load(physical, allow_pickle=False) as archive:
                shell, faces, uv = (archive[k] for k in ("shell", "triangles", "uv"))
            if (shell.shape != (4902, 3) or uv.shape != (4902, 2)
                    or shell.dtype != np.float32 or uv.dtype != np.float32
                    or faces.dtype != np.int32 or faces.ndim != 2 or faces.shape[1] != 3
                    or not len(faces) or faces.min() < 0 or faces.max() >= len(shell)
                    or not np.isfinite(shell).all() or not np.isfinite(uv).all()):
                raise ValueError(f"Invalid plush mesh: {physical}")
            stage = _build(shell, faces, uv, camera, background, record["light_seed"])
            if not stage.GetRootLayer().Export(str(temp)):
                raise OSError(path)
            error = _verify(temp, shell, faces, uv, camera)
            saved = dict(record, max_reprojection_error_px=error, scene_sha256=digest(temp))
            data.write_json(receipt, saved)
            temp.replace(path)
            records.append(saved)
            if (i + 1) % 100 == 0:
                print(f"Exported {i+1} plush scenes", flush=True)
    finally:
        # Keep verified frames resumable when a later input is missing.
        if len(records) != old:
            data.write_json(manifest, records)
    print(f"Verified {count} scenes, reused {min(old, count)}; max projection error (px):",
          max(row["max_reprojection_error_px"] for row in records[:count]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v9"))
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    export(args.root, args.count)
