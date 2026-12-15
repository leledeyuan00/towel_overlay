"""Export frozen cloth stacks to two calibrated industrial RTX views per stack."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from docs.isaac_export import T, _material, _mesh, _textures, make_stage
from towel_features import cloth, cloth_render, data


BACKGROUNDS = ("black_belt", "green_belt", "white_table")
COLORS = {"black_belt": [44, 47, 49], "green_belt": [30, 127, 89],
          "white_table": [224, 225, 223]}


def _finish(root, name):
    """Fixed-size matte PVC and laminate swatches. Colour input is sRGB."""
    rng = np.random.default_rng(417 + BACKGROUNDS.index(name))
    h, w = 1024, 2048
    grain = rng.normal(size=(h, w)).astype(np.float32)
    smudge = cv2.resize(rng.normal(size=(32, 64)), (w, h), interpolation=cv2.INTER_CUBIC)
    field = grain * 2 + smudge * 1.3
    if name != "white_table":
        y, x = np.ogrid[:h, :w]
        field += 2.5 * np.sin(y * 1.1) * np.sin(x * 1.4)
        field += cv2.GaussianBlur(grain, (51, 1), 8) * 6
        field[:, 1525:1529] -= 8
        field[:, 1530:1532] += 7
        field[[8, 9, -9, -10]] -= 10
    for _ in range(180):
        x, y = rng.integers([w, h])
        cv2.line(field, (x, y), (x + int(rng.integers(4, 100)), y + int(rng.integers(-8, 8))),
                 float(rng.uniform(-18, 12)))
    rgb = np.clip(COLORS[name] + field[:, :, None], 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(root / f"{name}.png")


def _surface(stage, background, bounds, z):
    x0, x1, y0, y1 = bounds
    material, shader = _material(stage, "Surface", (0.7, 0.7, 0.7), 0.74)
    st = UsdShade.Shader.Define(stage, "/World/Looks/Surface/ST")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", T.String).Set("st")
    st.CreateOutput("result", T.Float2)
    tex = UsdShade.Shader.Define(stage, "/World/Looks/Surface/Albedo")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath(f"../{background}.png"))
    tex.CreateInput("sourceColorSpace", T.Token).Set("sRGB")
    tex.CreateInput("st", T.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", T.Float3)
    shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    points = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    mesh = _mesh(stage, "Set/Surface", points, np.array([[0, 1, 2], [0, 2, 3]]), material)
    coords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", T.TexCoord2fArray, UsdGeom.Tokens.vertex)
    coords.Set([(0, 0), (1, 0), (1, 1), (0, 1)])


def _blocks(stage, name, boxes, material):
    """Batch the stiffeners, slats and rails in one prim per finish."""
    boxes = np.asarray(boxes)
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    xyz = boxes[:, None, :3] + corners * (boxes[:, None, 3:] / 2)
    quads = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4],
                      [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    faces = triangles + np.arange(len(boxes))[:, None, None] * 8
    _mesh(stage, "Set/" + name, xyz.reshape(-1, 3), faces.reshape(-1, 3), material)


def _cylinders(stage, name, parts, material, axis, segments=24):
    """Closed cylinders for rollers and recessed hex fasteners."""
    t = np.arange(segments) * 2 * np.pi / segments
    ring = np.stack([np.cos(t), np.sin(t), np.ones_like(t)], axis=1)
    ends = np.vstack([ring * [1, 1, -1], ring, [[0, 0, -1], [0, 0, 1]]])
    parts = np.asarray(parts)
    sizes = np.column_stack((parts[:, 3], parts[:, 3], parts[:, 4] / 2))
    xyz = parts[:, None, :3] + np.roll(ends * sizes[:, None, :], axis + 1, axis=-1)
    i = np.arange(segments)
    j = (i + 1) % segments
    faces = np.column_stack([i, j, j + segments, i, j + segments, i + segments,
                             j, i, i * 0 + 2 * segments,
                             i + segments, j + segments, i * 0 + 2 * segments + 1])
    faces = faces.reshape(-1, 3) + np.arange(len(parts))[:, None, None] * len(ends)
    _mesh(stage, "Set/" + name, xyz.reshape(-1, 3), faces.reshape(-1, 3), material)


def _conveyor(stage, background, metal, rubber):
    _surface(stage, background, (-1.36, 0.595, -0.48, 0.48), 0)
    _blocks(stage, "Underlay", [(-0.3825, 0, -0.032, 1.955, 0.96, 0.063)], rubber)
    _cylinders(stage, "Rollers", [(0.632 + 0.08 * i, 0, -0.036, 0.035, 0.97)
                                  for i in range(10)], metal, axis=1, segments=48)
    rails, seals, heads = [], [], []
    for side in (-1, 1):
        rails.extend([(0, side * 0.508, -0.041, 2.72, 0.047, 0.101),
                      (0, side * 0.489, 0.012, 2.72, 0.009, 0.007),
                      (0, side * 0.527, 0.012, 2.72, 0.009, 0.007)])
        seals.append((0, side * 0.537, -0.041, 2.72, 0.010, 0.102))
        heads.extend((x, side * 0.508, 0.011, 0.009, 0.004)
                     for x in np.arange(-1.27, 1.36, 0.16))
    _blocks(stage, "Frame", rails, metal)
    _blocks(stage, "Gaskets", seals, rubber)
    _cylinders(stage, "Fasteners", heads, metal, axis=2, segments=12)
    _cylinders(stage, "Sockets", [(x, y, 0.0132, 0.004, 0.0006) for x, y, *_ in heads],
               rubber, axis=2, segments=6)


def _set(stage, background):
    UsdGeom.Scope.Define(stage, "/World/Set")
    metal, steel = _material(stage, "Steel", (0.53, 0.56, 0.60), 0.31)
    steel.GetInput("metallic").Set(0.66)
    rubber, _ = _material(stage, "Rubber", (0.018, 0.021, 0.023), 0.68)
    floor, _ = _material(stage, "Floor", (0.23, 0.245, 0.26))
    _blocks(stage, "Floor", [(0, 0, -0.56, 8, 8, 0.02)], floor)
    if background.endswith("_belt"):
        _conveyor(stage, background, metal, rubber)
    elif background == "white_table":
        _surface(stage, "white_table", (-0.94, 0.94, -0.58, 0.58), 0)
        _blocks(stage, "Bench", [(0, 0, -0.022, 1.88, 1.16, 0.043),
                                 (0, 0.586, -0.014, 1.88, 0.012, 0.030),
                                 (0, -0.586, -0.014, 1.88, 0.012, 0.030)], metal)
        _blocks(stage, "Edge", [(0, 0, -0.046, 1.89, 1.18, 0.008)], rubber)
    else:
        raise ValueError(f"Unknown background: {background}")


def _basis(points, background, rng):
    azimuth = rng.uniform(-0.6, 0.6) + np.pi * rng.integers(2)
    if background == "black_belt":
        angle = rng.uniform(0.03, 0.48)
    elif background == "green_belt":
        angle = rng.uniform(0.61, 1.05)
    else:
        azimuth = rng.uniform(-np.pi, np.pi)
        angle = rng.uniform(0.04, 0.96)

    right = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    if background.endswith("_belt"):
        # Keep even the lowest material points visible over the steel rail.
        y_bound = 0.483 - np.abs(points[:, 1]).max()
        angle = min(angle, np.arctan(y_bound / 0.016))
    forward = np.array([-right[1] * np.sin(angle), right[0] * np.sin(angle), -np.cos(angle)])
    return np.stack([right, np.cross(forward, right), forward])


def _camera(xyz, background, rng, family="drop", basis=None):
    points = xyz.reshape(-1, 3)
    close_up = family != "drop" or basis is not None
    if basis is None:
        basis = _basis(points, background, rng)
    else:
        basis = np.asarray(basis, dtype=float)
        if (basis.shape != (3, 3) or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-6)
                or np.linalg.det(basis) < 0):
            raise ValueError("Expected an orthonormal right/down/forward camera basis")
    view = points @ basis.T
    center = (view.max(axis=0) + view.min(axis=0)) / 2
    if close_up:
        # Keep the chosen line of sight; a narrow roll benefits from a tighter crop.
        extent = np.ptp(view[:, :2], axis=0)
        fill = rng.uniform(0.79 if extent.min() < 0.5 * extent.max() else 0.70, 0.83)
        window = extent.max() / fill
        center[:2] += rng.uniform(-0.028, 0.028, 2) * window
    else:
        if background.endswith("_belt"):
            center[:2] *= 0.70
            window = rng.uniform(0.94, 1.17) * (1 if background == "black_belt" else 0.91)
        else:
            window = rng.uniform(0.75, 1.06)
        center[:2] += rng.uniform(-0.024, 0.024, size=2)
        window = max(window, np.abs(view[:, :2] - center[:2]).max() * 2.22)
    center[2] -= 1.8
    return dict(model="orthographic", size=640, pixels_per_m=640 / window,
                origin_m=(center @ basis).tolist(), world_to_camera=basis.tolist(),
                pixel_center="integer", depth="positive forward, metres")


def _build(xyz, faces, uv, camera, background, light_seed):
    stage = make_stage(xyz[0], faces, uv, camera, light_seed)
    layer = stage.GetRootLayer()
    for i, points in enumerate(xyz):
        target = f"/World/Towel_{i}"
        Sdf.CopySpec(layer, "/World/Towel", layer, target)
        mesh = UsdGeom.Mesh.Get(stage, target)
        packed = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
        mesh.GetPointsAttr().Set(packed)
        mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(packed))
        a, b, c = points[faces].transpose(1, 0, 2)
        normals = np.zeros_like(points)
        face_normals = np.cross(b - a, c - a)
        for col in faces.T:
            np.add.at(normals, col, face_normals)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        if not np.isfinite(normals).all():
            raise ValueError("Invalid cloth normals")
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    stage.RemovePrim("/World/Towel")
    stage.RemovePrim("/World/Table")
    rng = np.random.default_rng(light_seed)
    _set(stage, background)
    # The V3 lamp aims at the corner-origin template. Re-centre at the pile.
    key = UsdLux.RectLight.Get(stage, "/World/Key")
    azimuth = rng.uniform(-np.pi, np.pi)
    pos = Gf.Vec3d(0.44 * np.cos(azimuth), 0.44 * np.sin(azimuth), 0.80)
    transform = Gf.Matrix4d().SetLookAt(pos, Gf.Vec3d(0, 0, 0.04), Gf.Vec3d(0, 1, 0))
    key.GetOrderedXformOps()[0].Set(transform.GetInverse())
    key.GetIntensityAttr().Set(float(rng.uniform(8.5, 11.3)))
    UsdLux.DomeLight.Get(stage, "/World/Fill").GetIntensityAttr().Set(float(rng.uniform(0.31, 0.42)))
    return stage


def _verify(path, xyz, camera, faces, uv):
    stage = Usd.Stage.Open(str(path))
    frustum = UsdGeom.Camera.Get(stage, "/World/Camera").GetCamera().frustum
    transform = np.asarray(frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix())
    max_error = 0
    for i, points in enumerate(xyz):
        mesh = UsdGeom.Mesh.Get(stage, f"/World/Towel_{i}")
        loaded = np.asarray(mesh.GetPointsAttr().Get())
        np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel())
        st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        np.testing.assert_allclose(st.Get(), np.c_[uv[:, 0], 1 - uv[:, 1]], atol=1e-7, rtol=0)
        clip = np.column_stack([loaded, np.ones(len(loaded))]) @ transform
        ndc = clip[:, :3] / clip[:, 3:]
        if np.abs(ndc).max() >= 1:
            raise ValueError("Cropped stack")
        pixel = (ndc[:, :2] * [1, -1] + 1) * camera["size"] / 2 - 0.5
        expected = cloth_render.project(points, camera)
        max_error = max(max_error, float(np.abs(pixel - expected[:, :2]).max()))
    if max_error > 1e-4:
        raise ValueError(f"Projection error {max_error}: {path}")
    return max_error


def export(root, stacks, source=Path("outputs/mesh_v2_rerun")):
    if stacks < 1:
        raise ValueError("At least one stack is required")
    rest, faces, uv, topology = cloth.canonical()
    if data.read_json(source / "topology.json") != topology:
        raise ValueError("Template does not match V2 topology")
    (root / "scenes").mkdir(parents=True, exist_ok=True)
    _textures(source, root, data.read_json(source / "mesh_config.json"))
    for name in COLORS:
        _finish(root, name)
    records = []
    for stack in range(stacks):
        meta = data.read_json(root / f"physics/{stack:03}.json")
        family = meta.get("family", "drop")
        bases = meta.get("camera_bases", [None, None])
        if len(bases) != 2:
            raise ValueError(f"Expected two camera bases for stack {stack}")
        with np.load(root / f"physics/{stack:03}.npz", allow_pickle=False) as archive:
            xyz = np.asarray(archive["xyz"], dtype=np.float64)
        if xyz.ndim != 3 or xyz.shape[1:] != rest.shape or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid physical stack {stack}")
        if (np.abs(xyz[:, :, :2]) >= [0.53, 0.48]).any() or xyz[:, :, 2].min() < -1e-6:
            raise ValueError(f"Stack {stack} penetrates or leaves the support")
        for view in range(2):
            index = 2 * stack + view
            background = BACKGROUNDS[index % len(BACKGROUNDS)]
            rng = np.random.default_rng([4021, index])
            camera = _camera(xyz, background, rng, family, bases[view])
            seed = int(rng.integers(2**32))
            stage = _build(xyz, faces, uv, camera, background, seed)
            path = root / f"scenes/{index:03}.usdc"
            if not stage.GetRootLayer().Export(str(path)):
                raise OSError(path)
            error = _verify(path, xyz, camera, faces, uv)
            records.append(dict(index=index, sample_id=f"stack_{stack:03}_{view}", stack_id=stack,
                                background=background, view=view, count=len(xyz), camera=camera,
                                light_seed=seed, scene=path.relative_to(root).as_posix(),
                                surface_map=f"{background}.png", family=family,
                                kind="stack", max_reprojection_error_px=error))
        if (stack + 1) % 10 == 0:
            print(f"Exported {len(records)} views", flush=True)
    data.write_json(root / "scenes.json", records)
    print("Maximum projection error:", max(r["max_reprojection_error_px"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v4"))
    parser.add_argument("--stacks", type=int, default=150)
    args = parser.parse_args()
    export(args.root, args.stacks)
