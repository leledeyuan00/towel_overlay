"""Audit Isaac Sim images against canonical material geometry before importing."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from docs.isaac_render import digest
from towel_features import cloth, cloth_render, data, simulation
from towel_features.report import font


def _silhouette(image, expected):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if gray.shape != expected.shape or np.ptp(gray) < 32 or not expected.any():
        raise ValueError("Empty or incorrectly sized calibration image")
    threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    observed = binary != 0
    iou = float((observed & expected).sum() / (observed | expected).sum())
    if iou < 0.99:
        raise ValueError(f"Calibration silhouette IoU {iou:.6f} below 0.99")
    return observed ^ expected, iou, threshold


def _check_scene(source, output, scene, index, source_id):
    if scene["index"] != index or scene["sample_id"] != source_id:
        raise ValueError("Incorrect source scene order")
    capture = data.read_json(output / f"captures/{index:03}.json")
    inputs = capture["inputs"]
    if (inputs["sample_id"] != source_id or capture["mode"] != "RealTimePathTracing"
            or inputs["silhouette"] != "instance_id_segmentation_fast"):
        raise ValueError(f"{index:03}: capture has wrong source or renderer")
    if digest(output / f"scenes/{index:03}.usdc") != inputs["scene"]:
        raise ValueError(f"{index:03}: scene checksum mismatch")
    for name in ("rgb", "silhouette"):
        if digest(output / name / f"{index:03}.png") != capture["images"][name]:
            raise ValueError(f"{index:03}: {name} checksum mismatch")
    for texture in ("atlas.png", "normal.png"):
        if digest(output / texture) != inputs["textures"][texture]:
            raise ValueError(f"{index:03}: texture checksum mismatch")
    _, masks, _, meta = data.load_sample(source, source_id)
    camera = scene["camera"]
    frame = meta["simulation"]
    if (meta["source"] != "simulation" or meta["label_source"] != "simulation"
            or meta["review_status"] not in ("pending", "reviewed")
            or frame["index"] != index or camera != frame["camera"]
            or scene["kind"] != frame["deformation"]["kind"]):
        raise ValueError(f"{index:03}: invalid V2 source or camera")
    with np.load(source / f"meshes/{source_id}.npz", allow_pickle=False) as mesh:
        screen = cloth_render.project(mesh["xyz"], camera)
        faces = mesh["faces"]
        surface = cloth_render.rasterize(screen, faces, camera["size"])
        material = surface.interpolate(faces, mesh["uv"])
    expected = np.zeros((camera["size"], camera["size"]), bool)
    expected.flat[surface.pixel] = True
    labels, _ = cloth_render.label_surface(
        surface, material, screen, faces, cloth.canonical()[3], camera["size"]
    )
    if any(not np.array_equal(masks[k], label) for k, label in labels.items()):
        raise ValueError(f"{index:03}: V2 labels differ from visible material")

    name = f"{index:03}.png"
    rgb = data.read_rgb(output / "rgb" / name)
    mask_image = data.read_rgb(output / "silhouette" / name)
    if (rgb.shape[:2] != expected.shape or np.array_equal(rgb, mask_image)
            or cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).std() < 2):
        raise ValueError(f"{name}: blank, wrong size or calibration rather than RGB")
    mismatch, iou, threshold = _silhouette(mask_image, expected)
    # Never train on disputed boundary pixels, even for otherwise aligned frames.
    masks["ignore"][mismatch] = 255
    row = dict(index=index, kind=scene["kind"], source_sample_id=source_id,
               isaacsim_version=inputs["version"], mode=capture["mode"], exposure=inputs["exposure"],
               sample_id=data.sample_id(rgb), silhouette_iou=iou, threshold=threshold,
               mismatch_px=int(mismatch.sum()), ignore_px=int(np.count_nonzero(masks["ignore"])))
    return rgb, masks, row


def _gallery(output, records):
    tile = 220
    cols = min(10 if len(records) > 25 else 5, len(records))
    height = (len(records) + cols - 1) // cols
    page = Image.new("RGB", (cols * tile, height * (tile + 24)), "#101820")
    draw = ImageDraw.Draw(page)
    face = font(14)
    lines = [
        "# Isaac Sim 渲染结果", "",
        "[全部缩略图](overview.jpg) · [轮廓审计](audit.json)", "",
        "标签来自 V2 同一网格的可见材料区域，均为待审核合成标签。表中 IoU 比较的是轮廓校准图与网格投影。", "",
        "|编号|形变|原图|标签|叠加|校准|IoU|集合|",
        "|---:|---|---|---|---|---|---:|---|",
    ]
    for r in records:
        i, sid = r["index"], r["sample_id"]
        x, y = i % cols * tile, i // cols * (tile + 24)
        path = f"rgb/{i:03}.png"
        with Image.open(output / path) as image:
            page.paste(image.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 8, y + tile + 3), f"{i:03}   {r['kind']}", fill="white", font=face)
        lines.append(f"|{i:03}|{r['kind']}|[RGB]({path})|[标签](dataset/labeled/{sid}.png)|"
                     f"[叠加](dataset/overlays/{sid}.png)|[轮廓](silhouette/{i:03}.png)|"
                     f"{r['silhouette_iou']:.5f}|{r['split']}|")
    page.save(output / "overview.jpg", quality=94, subsampling=0)
    (output / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def audit(source, output, count=100, check_only=False):
    scenes = data.read_json(output / "scenes.json")
    source_ids = data.read_json(source / "mesh_config.json")["sample_ids"]
    if not 0 < count <= min(len(scenes), len(source_ids)):
        raise ValueError("Invalid scene count")
    parts = data.load_split(source)
    group = {sid: part for part, ids in parts.items() for sid in ids}
    records, mapping, frames = [], {}, {}
    target = output / "dataset"
    existing = data.metadata_index(target)
    for i, scene in enumerate(scenes[:count]):
        src = source_ids[i]
        rgb, masks, row = _check_scene(source, output, scene, i, src)
        sid = row["sample_id"]
        if sid in mapping.values() or sid in source_ids or src in mapping:
            raise ValueError(f"{i:03}: duplicate RGB or source")
        row["split"] = group[src]
        records.append(row)
        mapping[src] = sid
        if check_only:
            continue
        if sid in existing:
            old_rgb, old_masks, _, meta = data.load_sample(target, sid)
            if (meta.get("simulation", {}).get("source_sample_id") != src
                    or meta["review_status"] != "pending" or meta["label_source"] != "simulation"
                    or not np.array_equal(old_rgb, rgb)
                    or any(not np.array_equal(old_masks[k], m) for k, m in masks.items())):
                raise ValueError(f"{sid}: refusing to replace edited sample")
            continue
        mesh = Path(os.path.relpath(source / f"meshes/{src}.npz", target)).as_posix()
        extra = dict(scene, source_sample_id=src, silhouette_iou=row["silhouette_iou"],
                     renderer="Isaac Sim", scene=f"../scenes/{i:03}.usdc")
        frames[sid] = simulation.SimulationFrame(
            rgb, **masks, mesh=mesh, uv_coordinate=mesh, instance_id="towel_0", extra=extra
        )
    scores = [r["silhouette_iou"] for r in records]
    splits = {k: [mapping[sid] for sid in ids if sid in mapping] for k, ids in parts.items()}
    summary = dict(count=count, min_iou=min(scores), mean_iou=float(np.mean(scores)),
                   split_counts={k: len(v) for k, v in splits.items()})
    if check_only:
        return summary
    if set(existing) - set(mapping.values()):
        raise ValueError("Output contains unrelated or previously rendered samples")
    split_path = target / "splits/split.json"
    if split_path.exists():
        old = data.load_split(target)
        if any(not set(ids).issubset(splits[k]) for k, ids in old.items()):
            raise ValueError("Output split conflicts with the V2 source")
    for frame in frames.values():
        simulation.import_frame(target, frame)
    data.write_json(split_path, splits)
    data.validate(target)
    data.write_json(output / "audit.json", dict(summary=summary, frames=records))
    _gallery(output, records)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/mesh_v2_rerun"))
    parser.add_argument("--output", type=Path, default=Path("outputs/isaac_v3"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(audit(args.source, args.output, args.count, args.check_only))
