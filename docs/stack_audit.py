"""Audit paired V4/V5 RGB captures and recover visible, material-space labels."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from docs.isaac_render import digest
from towel_features import cloth, cloth_render as render, data, simulation
from towel_features.report import font


BACKGROUNDS = {"black_belt": "黑色传送带", "green_belt": "绿色传送带", "white_table": "白色桌面"}
STACKS = {"crumple": "深褶", "roll": "卷绕", "double_roll": "双卷", "drop": "下落堆叠"}
TUMBLED = {"loose": "烘干后松散", "tucked": "斜翻包角", "bundle": "揉成一团"}
FAMILIES = {**STACKS, **TUMBLED}


def _labels(xyz, camera, observed):
    """Resolve all towels in one Z-buffer before separating their material IDs."""
    rest, faces, uv, topology = cloth.canonical()
    size = camera["size"]
    if (xyz.shape != (len(xyz), *rest.shape) or not np.isfinite(xyz).all()
            or observed.shape != (size, size) or observed.dtype != np.uint8
            or observed.max() > len(xyz) or not observed.any()):
        raise ValueError("Invalid mesh or instance map")
    screen = render.project(xyz.reshape(-1, 3), camera)
    triangles = np.concatenate([faces + i * len(rest) for i in range(len(xyz))])
    surface = render.rasterize(screen, triangles, size)
    owner = surface.face // len(faces)
    material = surface.interpolate(triangles, np.tile(uv, (len(xyz), 1)))
    expected = np.zeros_like(observed)
    expected.flat[surface.pixel] = owner + 1
    overlap = (expected != 0) & (expected == observed)
    mismatch = expected != observed
    total = np.count_nonzero((expected != 0) | (observed != 0))
    agreement = float(overlap.sum() / total)
    precision = float(overlap.sum() / np.count_nonzero(observed))
    if agreement < 0.99:
        raise ValueError(f"Unexpected instance alignment: {agreement:.5f}, precision {precision:.5f}")

    masks = {k: np.zeros_like(observed) for k in data.LAYERS}
    masks["ignore"][mismatch] = 255
    instances = []
    consistent = overlap.flat[surface.pixel]
    for i in range(len(xyz)):
        keep = consistent & (owner == i)
        visible = render.Surface(surface.pixel[keep], surface.face[keep], surface.weights[keep],
                                 surface.depth[keep], surface.overlap[keep])
        corners = [dict(c, vertex=i * len(rest) + c["vertex"]) for c in topology["corners"]]
        coords = material[keep]
        labels, stats = render.label_surface(visible, coords, screen, triangles,
                                             dict(topology, corners=corners), size)
        # A physically visible tip can be too small to sample on the pixel grid.
        y, x = np.divmod(visible.pixel, size)
        for corner in corners:
            tip = stats["corners"][corner["id"]]
            tip["ray_visible"] = tip["visible"]
            if not tip["visible"]:
                continue
            tx, ty = tip["xy_px"]
            patch = np.linalg.norm(
                (coords - corner["uv"]) * [topology["length"], topology["width"]], axis=1
            ) <= topology["corner_radius"]
            if not np.any(patch & ((x - tx) ** 2 + (y - ty) ** 2 <= 4)):
                labels["corner"].flat[visible.pixel[patch]] = 0
                masks["ignore"].flat[visible.pixel[patch]] = 255
                tip.update(visible=False, pixels=0)
        for key, image in labels.items():
            masks[key] |= image
        instances.append(dict(id=i + 1, **stats))
    tips = [t for s in instances for t in s["corners"].values()]
    ray_count = sum(t["ray_visible"] for t in tips)
    training_count = sum(t["visible"] for t in tips)
    zero = False
    if not ray_count and not masks["corner"].any():
        # A missed ray or an out-of-frame vertex is not evidence of occlusion.
        vertices = [i * len(rest) + c["vertex"] for i in range(len(xyz)) for c in topology["corners"]]
        points = screen[vertices]
        depth = render.ray_depths(screen, triangles, points[:, :2])
        zero = bool(((points[:, :2] >= 0) & (points[:, :2] < size)).all()
                    and np.isfinite(depth).all() and (depth < points[:, 2] - 1e-7).all())
    return masks, dict(
        instance_agreement=agreement, observed_precision=precision,
        ignore_px=int(np.count_nonzero(masks["ignore"])), visible_px=int(overlap.sum()),
        visible_instances=sum(s["foreground_px"] > 0 for s in instances),
        ray_visible_corners=ray_count, visible_corners=training_count,
        training_corners=training_count, zero_corner_frame=zero,
        unsupported_tips=ray_count - training_count, corner_pixels=int(np.count_nonzero(masks["corner"])),
        overlap_px=int(surface.overlap[consistent].sum()), instances=instances,
    )


def _frame(root, scene, i, parent):
    stack, view = divmod(i, 2)
    if (scene["index"] != i or scene["stack_id"] != stack or scene["view"] != view
            or scene["camera"]["model"] != "orthographic" or scene["background"] not in BACKGROUNDS
            or scene["family"] not in FAMILIES):
        raise ValueError(f"{i:03}: invalid scene order or camera")
    capture = data.read_json(root / f"captures/{i:03}.json")
    inputs = capture["inputs"]
    if (inputs["sample_id"] != scene["sample_id"] or capture["mode"] != "RealTimePathTracing"
            or inputs["scene"] != digest(root / f"scenes/{i:03}.usdc")):
        raise ValueError(f"{i:03}: capture scene mismatch")
    for name, checksum in inputs["textures"].items():
        if digest(root / name) != checksum:
            raise ValueError(f"{i:03}: changed texture")
    files = {name: root / name / f"{i:03}.png" for name in ("rgb", "silhouette", "instances")}
    if any(digest(path) != capture["images"][k] for k, path in files.items()):
        raise ValueError(f"{i:03}: capture checksum mismatch")
    rgb = data.read_rgb(files["rgb"])
    with Image.open(files["instances"]) as image:
        instances = np.asarray(image)
    with Image.open(files["silhouette"]) as image:
        silhouette = np.asarray(image.convert("L"))
    if (not np.array_equal(silhouette, (instances != 0).astype(np.uint8) * 255)
            or rgb.shape[:2] != instances.shape or cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).std() < 2):
        raise ValueError(f"{i:03}: invalid silhouette or RGB")
    mesh = f"physics/{stack:03}.npz"
    with np.load(root / mesh, allow_pickle=False) as archive:
        xyz = archive["xyz"]
    if len(xyz) != scene["count"] or (scene["family"] in TUMBLED and len(xyz) != 1):
        raise ValueError(f"{i:03}: incorrect towel count")
    masks, stats = _labels(xyz, scene["camera"], instances)
    sid = data.sample_id(rgb)
    row = dict(index=i, sample_id=sid, stack_id=stack, view=view, size=scene["camera"]["size"],
               family=scene["family"], background=scene["background"], count=len(xyz), **stats)
    extra = dict(scene, scene=f"../scenes/{i:03}.usdc", renderer=capture["mode"],
                 isaacsim_version=inputs["version"], exposure=inputs["exposure"],
                 instance_map=f"../instances/{i:03}.png", **stats)
    frame = simulation.SimulationFrame(
        rgb, **masks, parent_sample_id=parent, mesh="../" + mesh,
        instance_id=extra["instance_map"], extra=extra,
    )
    return row, frame


def _sheet(root, rows, title, name):
    # Use one column per background and favor a different deformation per row.
    used, selected = set(), []
    families = TUMBLED if rows[0]["family"] in TUMBLED else STACKS
    for family in families:
        for bg in BACKGROUNDS:
            options = [r for r in rows if r not in selected]
            if not options:
                continue

            def score(r):
                areas = [s["foreground_px"] for s in r["instances"] if s["foreground_px"] > 0]
                return (r["background"] == bg, r["family"] == family,
                        r["stack_id"] not in used, not r["unsupported_tips"],
                        sum(a > 0.05 * sum(areas) for a in areas), r["overlap_px"], r["visible_px"])

            choice = max(options, key=score)
            used.add(choice["stack_id"])
            selected.append(choice)
    tile, margin, gap = 432, 28, 12
    columns = min(3, len(selected))
    nrows = (len(selected) + columns - 1) // columns
    page = Image.new("RGB", (columns * (tile + gap) - gap + 2 * margin,
                             88 + nrows * (tile + 48)), "#101820")
    draw = ImageDraw.Draw(page)
    draw.text((margin, 20), title, font=font(24, True), fill="#71dfcc")
    size = rows[0]["size"]
    if columns > 1:
        draw.text((page.width - margin, 23), f"{len(rows)} FRAMES     /     {size} x {size}",
                  anchor="ra", font=font(19), fill="#d8e4ed")
    for j, r in enumerate(selected):
        x, y = margin + (j % columns) * (tile + gap), 70 + (j // columns) * (tile + 48)
        with Image.open(root / f"rgb/{r['index']:03}.png") as image:
            page.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        label = f"{r['family']}   /   {r['background']}".replace("_", " ").upper()
        draw.text((x, y + tile + 9), f"{r['index']:03}    {label}", font=font(16, True), fill="white")
        draw.text((x + tile, y + tile + 9), f"{r['ray_visible_corners']} tips", anchor="ra",
                  font=font(16), fill="#b6c6d3")
    page.save(root / name, quality=95, subsampling=0)


def _archive(root, prefix, rows):
    path = root / f"{prefix}_{len(rows)}.zip"
    images = [root / f"rgb/{r['index']:03}.png" for r in rows]
    if not path.exists():
        with ZipFile(path, "x") as archive:
            for image in images:
                archive.write(image, image.name)
    with ZipFile(path) as archive:
        if (archive.namelist() != [image.name for image in images]
                or any(archive.read(image.name) != image.read_bytes() for image in images)):
            raise ValueError(f"Archive does not match audited RGB files: {path}")
    return path.name


def _gallery(root, rows, pack):
    tumbled = rows[0]["family"] in TUMBLED
    title = "TUMBLED TOWELS" if tumbled else "TOWEL STACKS    /    RTX  4090"
    _sheet(root, rows, title, "overview.jpg")
    hidden = [r for r in rows if r["zero_corner_frame"]]
    if hidden:
        _sheet(root, hidden, "ALL CORNERS OCCLUDED", "no_corners.jpg")
    links = ["[代表帧](overview.jpg)", "[逐帧审计](audit.json)"]
    if pack:
        links.append(f"[全部 RGB 压缩包]({_archive(root, 'rgb', rows)})")
        if hidden:
            links.append(f"[无角 RGB 压缩包]({_archive(root, 'no_corners', hidden)})")
    index = " · ".join(f"[{r['index']:03}](rgb/{r['index']:03}.png)" for r in hidden)
    lines = [
        "# 单条烘干毛巾渲染索引" if tumbled else "# 毛巾堆叠渲染索引", "",
        " · ".join(links), "",
        f"[全部角点不可见的代表帧](no_corners.jpg)（共 {len(hidden)} 帧）：" + index
        if hidden else "没有严格无角帧。", "",
        "两视角按物理场景分组。标签为待审核合成标签；一致率是实例编号相同的前景占两种投影前景并集的比例。",
        "严格无角帧要求全部物理角尖的射线都被更近的布面挡住，且角点掩码为空。角尖可见但缺少像素支持的帧标为“复核”。",
        "", "|编号|组|视角|背景|形变|可见/总条数|射线可见角|训练角|备注|原图|标签|叠加|实例|一致率|划分|",
        "|---:|---:|---:|---|---|---:|---:|---:|---|---|---|---|---|---:|---|",
    ]
    for r in rows:
        i, sid = r["index"], r["sample_id"]
        note = "无角" if r["zero_corner_frame"] else ("复核" if r["unsupported_tips"] else "")
        lines.append(f"|{i:03}|{r['stack_id']:03}|{r['view']}|{BACKGROUNDS[r['background']]}|"
                     f"{FAMILIES[r['family']]}|{r['visible_instances']}/{r['count']}|"
                     f"{r['ray_visible_corners']}|{r['training_corners']}|{note}|"
                     f"[RGB](rgb/{i:03}.png)|[标签](dataset/labeled/{sid}.png)|"
                     f"[叠加](dataset/overlays/{sid}.png)|[编号](instances/{i:03}.png)|"
                     f"{r['instance_agreement']:.6f}|{r['split']}|")
    (root / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def audit(root, count=300, check_only=False, pack=False):
    if check_only and pack:
        raise ValueError("Packing requires a full dataset audit")
    root = Path(root)
    scenes = data.read_json(root / "scenes.json")
    if not 0 < count <= len(scenes) or (not check_only and (count < 6 or count % 2)):
        raise ValueError("Import requires at least three complete view pairs")
    target = root / "dataset"
    existing = data.metadata_index(target)
    rows, frames, ids = [], [], set()
    for i, scene in enumerate(scenes[:count]):
        if ((scene["family"] in TUMBLED) != (scenes[0]["family"] in TUMBLED)
                or (i % 2 and scene["family"] != scenes[i - 1]["family"])):
            raise ValueError("Mixed datasets or inconsistent paired families")
        parent = rows[-1]["sample_id"] if i % 2 else None
        row, frame = _frame(root, scene, i, parent)
        sid = row["sample_id"]
        if sid in ids:
            raise ValueError(f"{i:03}: duplicate RGB")
        rows.append(row)
        ids.add(sid)
        if check_only:
            continue
        if sid in existing:
            old_rgb, masks, _, meta = data.load_sample(target, sid)
            if (meta["review_status"] != "pending" or meta["label_source"] != "simulation"
                    or not np.array_equal(old_rgb, frame.rgb)
                    or meta["simulation"] != frame.extra or meta["parent_sample_id"] != parent
                    or any(not np.array_equal(masks[k], getattr(frame, k)) for k in masks)):
                raise ValueError(f"{sid}: refusing to replace edited sample")
        else:
            frames.append(frame)

    summary = dict(count=count, stacks=len({r["stack_id"] for r in rows}),
                   backgrounds=dict(Counter(r["background"] for r in rows)),
                   families=dict(Counter(r["family"] for r in rows)),
                   zero_corner_frames=sum(r["zero_corner_frame"] for r in rows),
                   zero_corner_by_family=dict(Counter(r["family"] for r in rows if r["zero_corner_frame"])),
                   ray_visible_corners=sum(r["ray_visible_corners"] for r in rows),
                   training_corners=sum(r["training_corners"] for r in rows),
                   unsupported_tips=sum(r["unsupported_tips"] for r in rows),
                   warning_frames=[r["index"] for r in rows if r["unsupported_tips"]],
                   multi_visible_frames=sum(r["visible_instances"] > 1 for r in rows),
                   visible_corners=sum(r["visible_corners"] for r in rows),
                   total_corners=4 * sum(r["count"] for r in rows),
                   ignore_px=sum(r["ignore_px"] for r in rows),
                   min_agreement=min(r["instance_agreement"] for r in rows),
                   mean_agreement=float(np.mean([r["instance_agreement"] for r in rows])))
    if check_only:
        return summary
    if set(existing) - ids or ((target / "splits/split.json").exists() and frames):
        raise ValueError("Output already contains an unrelated or split dataset")
    for frame in frames:
        simulation.import_frame(target, frame)
    if (target / "splits/split.json").exists():
        splits = data.load_split(target)
    else:
        splits = data.split(target, seed=42, source="simulation")
    parts = {sid: part for part, group in splits.items() for sid in group}
    if set(parts) != ids:
        raise ValueError("Incomplete split")
    for row in rows:
        row["split"] = parts[row["sample_id"]]
    summary["split_counts"] = {k: len(v) for k, v in splits.items()}
    data.validate(target)
    data.write_json(root / "audit.json", dict(summary=summary, frames=rows))
    _gallery(root, rows, pack)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v4"))
    parser.add_argument("--count", type=int, default=300)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--pack", action="store_true", help="Archive audited RGB and zero-corner PNGs")
    args = parser.parse_args()
    print(audit(args.root, args.count, args.check_only, args.pack))
