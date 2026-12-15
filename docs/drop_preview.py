"""Export and assemble a fixed-camera preview of an actual V4 trajectory."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from docs.isaac_render import digest
from towel_features import cloth, data
from towel_features.report import font


FPS = 10
SIZE = 640


def fixed_camera(trajectory):
    # Fit all time steps jointly so no re-framing follows the falling towels.
    azimuth, tilt = np.deg2rad([-22, 58])
    right = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
    forward = np.array([-right[1] * np.sin(tilt), right[0] * np.sin(tilt), -np.cos(tilt)])
    basis = np.stack([right, np.cross(forward, right), forward])
    view = trajectory.reshape(-1, 3) @ basis.T
    center = (view.min(axis=0) + view.max(axis=0)) / 2
    center[2] -= 1.8
    window = 1.16 * np.ptp(view[:, :2], axis=0).max()
    return dict(model="orthographic", size=SIZE, pixels_per_m=SIZE / window,
                origin_m=(center @ basis).tolist(), world_to_camera=basis.tolist(),
                pixel_center="integer", depth="positive forward, metres")


def export(source, out):
    from pxr import Gf, UsdLux

    from docs.isaac_export import _textures
    from docs.stack_export import _build, _finish, _verify

    index = int(source.stem)
    with np.load(source, allow_pickle=False) as archive:
        xyz = archive["trajectory"].astype(float)
        np.testing.assert_array_equal(xyz[-1], archive["xyz"])
    metadata = data.read_json(source.with_suffix(".json"))
    if abs(metadata["seconds"] * FPS - (len(xyz) - 1)) > 1e-6:
        raise ValueError("Unexpected trajectory frame interval")
    if (out / "captures").exists():
        raise ValueError("Use a fresh output directory for export")
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    ref = Path("outputs/mesh_v2_rerun")
    _textures(ref, out, data.read_json(ref / "mesh_config.json"))
    _finish(out, "green_belt")
    camera = fixed_camera(xyz)
    _, faces, uv, _ = cloth.canonical()
    scenes = []
    for i, points in enumerate(xyz):
        stage = _build(points, faces, uv, camera, "green_belt", 931)
        # Move the key off the release column, above the maximum initial height.
        key = UsdLux.RectLight.Get(stage, "/World/Key")
        transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.78, 0.57, 1.14),
                                            Gf.Vec3d(0, 0, 0.13), Gf.Vec3d(0, 1, 0))
        key.GetOrderedXformOps()[0].Set(transform.GetInverse())
        key.GetIntensityAttr().Set(20.)
        path = out / f"scenes/{i:03}.usdc"
        if not stage.GetRootLayer().Export(str(path)):
            raise OSError(path)
        error = _verify(path, points, camera, faces, uv)
        scenes.append(dict(index=i, sample_id=f"drop_{index:03}_{i:03}", stack_id=index,
                           kind="drop", count=len(points), camera=camera, time_s=i / FPS,
                           scene=path.relative_to(out).as_posix(), background="green_belt",
                           light_seed=931, surface_map="green_belt.png", max_reprojection_error_px=error))
    data.write_json(out / "scenes.json", scenes)
    print("Scene count:", len(scenes), "Max projection error:", max(s["max_reprojection_error_px"] for s in scenes))


def assemble(out):
    scenes = data.read_json(out / "scenes.json")
    frames = []
    for i, scene in enumerate(scenes):
        record = data.read_json(out / f"captures/{i:03}.json")
        path = out / f"rgb/{i:03}.png"
        if (record["inputs"]["sample_id"] != scene["sample_id"]
                or record["images"]["rgb"] != digest(path)
                or record["inputs"]["scene"] != digest(out / scene["scene"])
                or scene["camera"] != scenes[0]["camera"] or scene["time_s"] != i / FPS):
            raise ValueError(f"Unexpected capture for frame {i}")
        frames.append(data.read_rgb(path))
    video = out / "drop.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (SIZE, SIZE))
    if not writer.isOpened():
        raise ValueError("MP4 writer unavailable")
    try:
        for rgb in frames:
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(video))
    try:
        if not reader.isOpened() or abs(reader.get(cv2.CAP_PROP_FPS) - FPS) > 1e-6:
            raise ValueError("Invalid video frame rate")
        for i, rgb in enumerate(frames):
            ok, bgr = reader.read()
            if not ok or cv2.absdiff(rgb, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).mean() > 12:
                raise ValueError(f"Frame {i} failed MP4 readback")
        if reader.read()[0]:
            raise ValueError("Unexpected extra video frame")
    finally:
        reader.release()
    tile, band = 460, 38
    page = Image.new("RGB", (tile * 3, (tile + band) * 2), "#101820")
    draw = ImageDraw.Draw(page)
    for k, i in enumerate(np.linspace(0, len(frames) - 1, 6, dtype=int)):
        x, y = (k % 3) * tile, (k // 3) * (tile + band)
        page.paste(Image.fromarray(frames[i]).resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 14, y + tile + 6), f"{i / FPS:.1f} s", font=font(21, True), fill="white")
    page.save(out / "keyframes.jpg", quality=95, subsampling=0)
    print(f"Verified {len(frames)} frames at {FPS} fps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["export", "assemble"])
    parser.add_argument("--source", type=Path, default=Path("outputs/isaac_v4/physics/002.npz"))
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v4/drop_preview"))
    args = parser.parse_args()
    if args.step == "export":
        export(args.source, args.root)
    else:
        assemble(args.root)
