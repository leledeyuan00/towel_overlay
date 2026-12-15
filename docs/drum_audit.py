"""Check and package final towel pile previews without generating training labels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from docs.drum import COUNTS
from docs.isaac_render import digest
from docs.stack_audit import BACKGROUNDS, _archive
from towel_features import data
from towel_features.report import font


def _frame(root, scene, index):
    size = scene["camera"]["size"]
    total = scene["count"]
    if (scene["index"] != index or not isinstance(scene["run_id"], str)
            or not scene["run_id"] or scene["phase"] != "pile"
            or scene["time_s"] != 6.0 or scene["view"] != index % 4
            or not isinstance(total, int) or total != COUNTS[index // 4]):
        raise ValueError(f"{index:03}: invalid final pile scene")
    capture = data.read_json(root / f"captures/{index:03}.json")
    inputs = capture["inputs"]
    if (capture["mode"] != "RealTimePathTracing" or inputs["sample_id"] != scene["sample_id"]
            or inputs["silhouette"] != "instance_id_segmentation_fast"
            or inputs["scene"] != digest(root / f"scenes/{index:03}.usdc")):
        raise ValueError(f"{index:03}: capture scene mismatch")
    textures = {"atlas.png", "normal.png"}
    if scene.get("surface_map"):
        textures.add(scene["surface_map"])
    if not textures.issubset(inputs["textures"]) or any(
            digest(root / name) != sha for name, sha in inputs["textures"].items()):
        raise ValueError(f"{index:03}: texture checksum mismatch")
    images = {key: root / key / f"{index:03}.png" for key in ("rgb", "instances", "silhouette")}
    if any(digest(path) != capture["images"][key] for key, path in images.items()):
        raise ValueError(f"{index:03}: capture checksum mismatch")
    rgb = data.read_rgb(images["rgb"])
    with Image.open(images["instances"]) as image:
        instances = np.asarray(image)
    with Image.open(images["silhouette"]) as image:
        silhouette = np.asarray(image)
    if (rgb.shape != (size, size, 3) or rgb.mean(axis=2).std() < 2
            or instances.shape != (size, size) or instances.dtype != np.uint8):
        raise ValueError(f"{index:03}: blank or malformed capture")
    # The top layers can completely hide other towels in the pile.
    mask = instances > 0
    if (not mask.any() or mask.all() or instances.max() > total
            or not np.array_equal(silhouette, mask.astype(np.uint8) * 255)):
        raise ValueError(f"{index:03}: invalid towel IDs or silhouette")
    ids, areas = np.unique(instances[mask], return_counts=True)
    return dict(index=index, run_id=scene["run_id"], phase=scene["phase"], view=scene["view"],
                time_s=scene["time_s"], background=scene["background"], count=total,
                size=size, sample_id=scene["sample_id"], rgb_id=data.sample_id(rgb),
                visible_instances=len(ids), visible_px=int(areas.sum()),
                instance_pixels=dict(zip(map(str, ids), map(int, areas))),
                mode=capture["mode"], isaacsim_version=inputs["version"],
                sha256=capture["images"])


def _gallery(root, groups, archive):
    margin, tile, gap, top = 24, 388, 10, 72
    width = 2 * margin + 4 * tile + 3 * gap
    page = Image.new("RGB", (width, top + len(groups) * (tile + 72) + margin), "#111b23")
    draw = ImageDraw.Draw(page)
    draw.text((margin, 19), "TOWEL PILES", fill="#80e4d1", font=font(28, True))
    lines = ["# 毛巾堆渲染预览", "",
             f"[毛巾堆总览](overview.jpg) · [全部原图]({archive}) · [采集审计](audit.json)", "",
             "每行展示相同条数的四次独立模拟结果。可见条数来自同帧实例图，底层毛巾可能完全被遮挡。"
             "这些是渲染预览，不是训练数据或物理准确性证明。", "",
             "|运行|编号|视角|背景|可见/总条数|原图|轮廓|实例编号|",
             "|---|---:|---:|---|---:|---|---|---|"]
    for row, frames in enumerate(groups):
        y = top + row * (tile + 72)
        draw.text((margin, y), f"{frames[0]['count']} TOWELS",
                  font=font(16, True), fill="#80e4d1")
        for col, frame in enumerate(frames):
            x = margin + col * (tile + gap)
            i = frame["index"]
            label = f"{frame['visible_instances']}/{frame['count']}"
            with Image.open(root / f"rgb/{i:03}.png") as image:
                page.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y + 27))
            draw.text((x, y + tile + 34), f"{i:03}", font=font(16, True), fill="white")
            draw.text((x + tile, y + tile + 34), label + " visible", anchor="ra",
                      font=font(16), fill="#bdd0e0")
            bg = BACKGROUNDS.get(frame["background"], frame["background"])
            lines.append(f"|{frame['run_id']}|{i:03}|{frame['view']}|{bg}|{label}|"
                         f"[RGB](rgb/{i:03}.png)|[轮廓](silhouette/{i:03}.png)|"
                         f"[编号](instances/{i:03}.png)|")
    page.save(root / "overview.jpg", quality=95, subsampling=0)
    (root / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def audit(root, count=20, check_only=False):
    root = Path(root)
    scenes = data.read_json(root / "scenes.json")
    if not 0 < count <= min(len(scenes), 4 * len(COUNTS)) or (not check_only and count % 4):
        raise ValueError("Invalid frame count")
    rows = [_frame(root, scene, i) for i, scene in enumerate(scenes[:count])]
    for key in ("run_id", "sample_id", "rgb_id"):
        if len({row[key] for row in rows}) != count:
            raise ValueError(f"Duplicate {key}")
    groups = [rows[i:i + 4] for i in range(0, count, 4)]
    summary = dict(count=count, runs=count, preview_only=True,
                   towel_counts=dict(Counter(str(r["count"]) for r in rows)),
                   phases=dict(Counter(r["phase"] for r in rows)),
                   backgrounds=dict(Counter(r["background"] for r in rows)),
                   min_visible_instances=min(r["visible_instances"] for r in rows),
                   max_visible_instances=max(r["visible_instances"] for r in rows),
                   partially_visible_frames=sum(r["visible_instances"] < r["count"] for r in rows))
    if check_only:
        return summary
    archive = _archive(root, "rgb", rows)
    data.write_json(root / "audit.json", dict(summary=summary, frames=rows))
    _gallery(root, groups, archive)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v6_piles"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(audit(args.root, args.count, args.check_only))
