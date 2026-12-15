"""Export the validated Maillage-compatible V2 meshes for offline RTX rendering."""

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import maillage
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from docs.maillage_render import convert
from towel_features import cloth, cloth_render, data


T = Sdf.ValueTypeNames


def _material(stage, name, color, roughness=0.9, emission=0):
    path = "/World/Looks/" + name
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", T.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", T.Float).Set(roughness)
    shader.CreateInput("metallic", T.Float).Set(0.0)
    if emission:
        shader.CreateInput("emissiveColor", T.Color3f).Set(Gf.Vec3f(emission))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, shader


def _fabric(stage):
    material, shader = _material(stage, "Fabric", (0.76, 0.74, 0.72))
    path = str(material.GetPath())
    reader = UsdShade.Shader.Define(stage, path + "/ST")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", T.String).Set("st")
    reader.CreateOutput("result", T.Float2)
    for param, file in (("diffuseColor", "atlas.png"), ("normal", "normal.png")):
        texture = UsdShade.Shader.Define(stage, path + "/" + param)
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", T.Asset).Set(Sdf.AssetPath("../" + file))
        texture.CreateInput("st", T.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if param == "normal":
            texture.CreateInput("sourceColorSpace", T.Token).Set("raw")
            texture.CreateInput("bias", T.Float4).Set(Gf.Vec4f(-1))
            texture.CreateInput("scale", T.Float4).Set(Gf.Vec4f(2))
            shader.CreateInput("normal", T.Normal3f)
        else:
            texture.CreateInput("sourceColorSpace", T.Token).Set("sRGB")
        texture.CreateOutput("rgb", T.Float3)
        shader.GetInput(param).ConnectToSource(texture.ConnectableAPI(), "rgb")
    return material


def _mesh(stage, name, xyz, faces, material):
    mesh = UsdGeom.Mesh.Define(stage, "/World/" + name)
    points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz, dtype=np.float32))
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def make_stage(xyz, faces, uv, camera, seed):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Looks")
    fabric = _mesh(stage, "Towel", xyz, faces, _fabric(stage))
    st = UsdGeom.PrimvarsAPI(fabric).CreatePrimvar("st", T.TexCoord2fArray, UsdGeom.Tokens.vertex)
    coords = np.column_stack((uv[:, 0], 1 - uv[:, 1]))
    st.Set(Vt.Vec2fArray.FromNumpy(coords.astype(np.float32)))
    a, b, c = xyz[faces].transpose(1, 0, 2)
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(xyz)
    for col in faces.T:
        np.add.at(normals, col, face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    fabric.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    fabric.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    # USD camera axes are right/up/back. Apertures are tenths of a stage unit.
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    aperture = 10 * camera["size"] / camera["pixels_per_m"]
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag([1, -1, -1]) @ camera["world_to_camera"]
    matrix[3, :3] = camera["origin_m"]
    cam.AddTransformOp().Set(Gf.Matrix4d(matrix.tolist()))

    rng = np.random.default_rng(seed)
    palette = [(0.23, 0.26, 0.26), (0.12, 0.16, 0.17), (0.42, 0.39, 0.34),
               (0.22, 0.28, 0.34), (0.35, 0.34, 0.32)]
    base, _ = _material(stage, "Counter", palette[rng.integers(len(palette))], 0.72)
    corners = np.array([[-3, -3], [3, -3], [3, 3], [-3, 3]])
    _mesh(stage, "Table", np.column_stack((corners, np.full(4, -0.001))),
          np.array([[0, 1, 2], [0, 2, 3]]), base)
    sky = UsdLux.DomeLight.Define(stage, "/World/Fill")
    sky.CreateIntensityAttr(float(rng.uniform(0.25, 0.45)))
    key = UsdLux.RectLight.Define(stage, "/World/Key")
    key.CreateWidthAttr(0.65)
    key.CreateHeightAttr(0.48)
    key.CreateIntensityAttr(float(rng.uniform(9, 13)))
    angle = rng.uniform(0, 2 * np.pi)
    position = Gf.Vec3d(0.28 + 0.45 * np.cos(angle), 0.2 + 0.45 * np.sin(angle), 0.72)
    key.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
        position, Gf.Vec3d(0.28, 0.2, 0), Gf.Vec3d(0, 1, 0)).GetInverse())
    key.CreateColorAttr(Gf.Vec3f(1, 0.98, float(rng.uniform(0.92, 1.03))))
    return stage


def _calibration(scene_path, mask_path):
    # Geometry and camera are referenced from the actual scene, never duplicated.
    layer = Sdf.Layer.CreateAnonymous("silhouette.usda")
    layer.subLayerPaths = ["../scenes/" + scene_path.name]
    if not layer.Export(str(mask_path)):
        raise OSError(mask_path)
    stage = Usd.Stage.Open(str(mask_path))
    for light in ("Fill", "Key"):
        stage.GetPrimAtPath("/World/" + light).SetActive(False)
    for name, emission in (("Towel", 4), ("Table", 0)):
        mat, _ = _material(stage, name + "Mask", (0, 0, 0), emission=emission)
        UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/" + name)).Bind(mat)
    stage.GetRootLayer().Save()


def _textures(source, output, config):
    rgb = data.read_rgb(source / "atlas.png")
    if hashlib.sha256(rgb.tobytes()).hexdigest() != config["texture"]["atlas_rgb_sha256"]:
        raise ValueError("Unexpected fabric atlas")
    shutil.copyfile(source / "atlas.png", output / "atlas.png")
    # Fine local contrast approximates surface relief, not measured fibre heights.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    dy, dx = np.gradient(gray)
    normals = np.stack([-3 * dx, 3 * dy, np.ones_like(dx)], axis=-1)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    Image.fromarray(np.rint((1 + normals) * 127.5).astype(np.uint8)).save(output / "normal.png")


def _verify(path, xyz, camera):
    stage = Usd.Stage.Open(str(path))
    cam = UsdGeom.Camera.Get(stage, "/World/Camera").GetCamera()
    frustum = cam.frustum
    mesh = UsdGeom.Mesh.Get(stage, "/World/Towel")
    points = np.asarray(mesh.GetPointsAttr().Get())
    homogeneous = np.column_stack((points, np.ones(len(points))))
    view = homogeneous @ np.asarray(frustum.ComputeViewMatrix())
    ndc = view @ np.asarray(frustum.ComputeProjectionMatrix())
    xy = ndc[:, :2] / ndc[:, 3:] * [1, -1]
    xy = (xy + 1) * camera["size"] / 2 - 0.5
    expected = cloth_render.project(xyz, camera)
    np.testing.assert_allclose(-view[:, 2], expected[:, 2], rtol=0, atol=1e-7)
    np.testing.assert_allclose(xy, expected[:, :2], rtol=0, atol=1e-4)
    return float(np.max(np.abs(xy - expected[:, :2])))


def export(source, output, count, verify_only=False):
    config = data.read_json(source / "mesh_config.json")
    if not 0 < count <= len(config["sample_ids"]):
        raise ValueError("Invalid scene count")
    asset = maillage.generate_scene(
        "bath_towel", formats="56x40", topology="grid", vertices=2337, seed=42, count=1,
        variations=maillage.Variations(size=False, cut=False, corners=False, fabric=False, color=False),
    ).pieces[0]
    rest, faces, uv, topology = convert(asset)
    if topology != data.read_json(source / "topology.json"):
        raise ValueError("Source does not match Maillage topology")
    for folder in ("scenes", "mask_scenes"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    if not verify_only:
        _textures(source, output, config)
    records = []
    for index, sid in enumerate(config["sample_ids"][:count]):
        meta = data.read_json(source / f"metadata/{sid}.json")
        frame = meta["simulation"]
        if (meta["source"] != "simulation" or meta["review_status"] not in ("pending", "reviewed")
                or frame["index"] != index or frame["camera"]["model"] != "orthographic"):
            raise ValueError(f"Inconsistent frame {sid}")
        with np.load(source / f"meshes/{sid}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["faces"], faces)
            np.testing.assert_allclose(archive["uv"], uv, atol=1e-12, rtol=0)
            xyz = archive["xyz"]
        cloth.check_mesh(xyz, faces, rest)
        path = output / "scenes" / f"{index:03}.usdc"
        mask_path = output / "mask_scenes" / f"{index:03}.usda"
        if not verify_only:
            stage = make_stage(xyz, faces, uv, frame["camera"], frame["light_seed"])
            if not stage.GetRootLayer().Export(str(path)):
                raise OSError(path)
            _calibration(path, mask_path)
        errors = [_verify(p, xyz, frame["camera"]) for p in (path, mask_path)]
        records.append({"index": index, "sample_id": sid, "kind": frame["deformation"]["kind"],
                        "scene": path.relative_to(output).as_posix(),
                        "mask_scene": mask_path.relative_to(output).as_posix(),
                        "max_reprojection_error_px": max(errors),
                        "camera": frame["camera"], "light_seed": frame["light_seed"]})
        if index == 4 or index == count - 1:
            print(f"Verified {index + 1} USD scene pairs", flush=True)
    print("Maximum reprojection error (px):", max(r["max_reprojection_error_px"] for r in records))
    data.write_json(output / "scenes.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/mesh_v2_rerun"))
    parser.add_argument("--output", type=Path, default=Path("outputs/isaac_v3"))
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    export(args.source, args.output, args.count)
