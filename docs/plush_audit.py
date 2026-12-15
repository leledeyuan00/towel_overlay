"""Audit the V9 shell, its calibrated instance map and visible material labels."""

import argparse
import filecmp
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from docs.isaac_render import digest
from towel_features import cloth, cloth_render as render, data, simulation
from towel_features.report import font


def labels(vertices, faces, uv, camera, observed):
    size = camera["size"]
    screen = render.project(vertices, camera)
    surface = render.rasterize(screen, faces, size)
    expected = np.zeros_like(observed, dtype=bool)
    expected.flat[surface.pixel] = True
    agreement = (expected & observed).sum() / max(1, (expected | observed).sum())
    if agreement < .99:
        raise ValueError(f"Instance alignment failed: {agreement}")
    valid = observed.flat[surface.pixel]
    pix = surface.pixel[valid]
    coords = surface.interpolate(faces, uv)[valid]
    dims = np.array([.56, .40])
    dist = (np.minimum(coords, 1 - coords) * dims).min(axis=1)
    masks = {k: np.zeros(expected.shape, np.uint8) for k in data.LAYERS}
    masks["ignore"][expected != observed] = 255
    masks["outer"].flat[pix[dist < .01]] = 255
    masks["inner"].flat[pix[(dist >= .01) & (dist < .02)]] = 255
    _, _, _, topo = cloth.canonical()
    ids = np.array([c["vertex"] for c in topo["corners"]])
    tips = screen[np.stack([ids, ids + len(vertices)//2], axis=1)]
    hits = render.ray_depths(screen, faces, tips[:, :, :2].reshape(-1, 2)).reshape(4, 2)
    corners = {}
    for record, pair, depths in zip(topo["corners"], tips, hits):
        inside = ((pair[:, :2] >= -.5) & (pair[:, :2] < size-.5)).all(axis=1)
        visible = inside & (abs(pair[:, 2] - depths) <= 1.e-7)
        state = "cropped" if not inside.all() else "occluded"
        if not np.isfinite(depths).all():
            state = "uncertain"
        if visible.any():
            near = (np.abs(coords - record["uv"]) * dims <= .02).all(axis=1)
            near[near] = np.linalg.norm((coords[near] - record["uv"]) * dims, axis=1) <= .02
            patch = pix[near]
            y, x = np.divmod(patch, size)
            if any(np.any((x - p[0])**2 + (y - p[1])**2 <= 4.) for p in pair[visible]):
                state = "visible"
                masks["corner"].flat[patch] = 255
            else:
                state = "uncertain"
                masks["ignore"].flat[patch] = 255
        corners[record["id"]] = state
    return masks, dict(corners=corners, agreement=float(agreement),
                       ignore_px=int(np.count_nonzero(masks["ignore"])),
                       foreground_px=int(expected.sum()), visible_tips=list(corners.values()).count("visible"),
                       hidden=all(v == "occluded" for v in corners.values()))


def process(task):
    root, scene, target = task
    i = scene["index"]
    stem = f"{i:03}"
    cap = data.read_json(root / f"captures/{stem}.json")
    meta = data.read_json(root / f"physics/{stem}.json")
    if (cap["mode"] != "RealTimePathTracing" or scene["camera"] != meta["camera"]
            or digest(root / scene["scene"]) != cap["inputs"]["scene"]
            or cap["inputs"]["sample_id"] != scene["sample_id"]
            or any(digest(root / name) != h for name, h in cap["inputs"]["textures"].items())):
        raise ValueError(f"Changed scene {stem}")
    for name in ("rgb", "instances", "silhouette"):
        if digest(root / name / f"{stem}.png") != cap["images"][name]:
            raise ValueError(f"Changed image {stem}")
    rgb = data.read_rgb(root / f"rgb/{stem}.png")
    sid = data.sample_id(rgb)
    observed = cv2.imread(str(root / f"instances/{stem}.png"), 0)
    if not np.array_equal(observed * 255, cv2.imread(str(root / f"silhouette/{stem}.png"), 0)):
        raise ValueError(f"Changed mask {stem}")
    with np.load(root / f"physics/{stem}.npz") as z:
        pose = sha256(z["mid"].tobytes()).hexdigest()
        masks, stats = labels(z["shell"], z["triangles"], z["uv"], meta["camera"], observed == 1)
    row = dict(index=i, sample_id=sid, pose=pose, family=meta["family"], close=meta["close"],
               background=meta["background"], thickness_m=meta["thickness_m"], **stats)
    if target is not None:
        extra = dict(scene, scene=f"../scenes/{stem}.usdc", **stats,
                     family=meta["family"], thickness_m=meta["thickness_m"])
        frame = simulation.SimulationFrame(rgb, **masks, extra=extra,
                                           instance_id=f"../instances/{stem}.png",
                                           mesh=f"../physics/{stem}.npz")
        simulation.import_frame(target, frame)
    return row


def gallery(root, rows, version="V9", output=None):
    chosen = []
    for family in ("local", "bundle", "tucked", "loose"):
        for bg in ("warm_table", "white_table", "green_belt", "black_belt"):
            group = [r for r in rows if r["family"] == family and r["background"] == bg]
            if group:
                chosen.append(max(group, key=lambda r: (r["close"] == (family in ("local", "bundle")),
                                                       r["hidden"], r["visible_tips"])))
    page = Image.new("RGB", (1620, 1870), "#15212a")
    draw = ImageDraw.Draw(page)
    draw.text((24, 18), f"TERRY   /   {version}     {len(rows)} POSES", font=font(26, True), fill="#9be9de")
    for j, r in enumerate(chosen):
        x, y = 20 + (j % 4) * 398, 72 + (j // 4) * 446
        path = root / f"rgb/{r['index']:03}.png"
        with Image.open(path) as image:
            page.paste(image.resize((385, 385), Image.Resampling.LANCZOS), (x, y))
        draw.text((x, y+395), f"{r['index']:03}   {r['family'].upper()}   /   {r['visible_tips']} TIPS",
                  font=font(18, True), fill="white")
    page.save((output or root) / "overview.jpg", quality=95)


def _package(root, output, version, stats, rows):
    data.write_json(output / "audit.json", dict(summary=stats, frames=rows))
    gallery(root, rows, version, output)
    lines = [f"# {version} 样本索引", "", "[样例](overview.jpg) | [审计](audit.json)", ""]
    archive_path = output / f"rgb_{len(rows)}.zip"
    with ZipFile(archive_path, "x") as archive:
        for r in rows:
            name = f"{r['index']:03}.png"
            archive.write(root / "rgb" / name, name)
            lines.append(f"- [{name}](rgb/{name}) [标签叠加](dataset/overlays/{r['sample_id']}.png)")
    (output / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    return ("audit.json", "overview.jpg", archive_path.name, "INDEX.md")


def _publish(root, target, version, stats, rows):
    # The dataset directory is the commit marker. A retry can reuse identical
    # reports left by a hard stop during the preceding no-overwrite links.
    final = root / "dataset"
    with tempfile.TemporaryDirectory(prefix=".reports-", dir=root) as folder:
        output = Path(folder)
        names = _package(root, output, version, stats, rows)
        with ZipFile(output / f"rgb_{len(rows)}.zip") as archive:
            if archive.testzip() is not None:
                raise ValueError("Failed RGB archive CRC check")
        for name in names:
            path = root / name
            if path.is_symlink() or (path.exists() and not filecmp.cmp(output / name, path, shallow=False)):
                raise ValueError(f"Refusing to overwrite existing report: {path}")
        for name in names:
            if not (root / name).exists():
                os.link(output / name, root / name)
        if final.exists() or final.is_symlink():
            raise ValueError("Use an empty dataset target to avoid replacing edits")
        target.rename(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v9"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--version", default="V9", help="Version label for the overview and index")
    parser.add_argument("--staged", action="store_true", help="Publish the dataset only after packaging")
    args = parser.parse_args()
    root = args.root
    scenes = data.read_json(root / "scenes.json")[:args.count]
    if args.count < 1 or [s["index"] for s in scenes] != list(range(args.count)):
        raise ValueError("Incomplete or out-of-order manifest")
    target = root / "dataset"
    if args.check_only:
        target = None
    elif target.exists() or target.is_symlink():
        raise ValueError("Use an empty dataset target to avoid replacing edits")
    elif args.staged:
        target = Path(tempfile.mkdtemp(prefix=".dataset-", dir=root))
        print("Staging dataset:", target, flush=True)
    cv2.setNumThreads(1)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(process, ((root, s, target) for s in scenes)):
            rows.append(r)
            if len(rows) % 100 == 0:
                print("Verified", len(rows), flush=True)
    if any(len({r[key] for r in rows}) != len(rows) for key in ("pose", "sample_id")):
        raise ValueError("Duplicate poses or RGB")
    stats = dict(count=len(rows), families=dict(Counter(r["family"] for r in rows)),
                 backgrounds=dict(Counter(r["background"] for r in rows)),
                 close=sum(r["close"] for r in rows), all_hidden=sum(r["hidden"] for r in rows),
                 corners=dict(Counter(c for r in rows for c in r["corners"].values())),
                 min_agreement=min(r["agreement"] for r in rows))
    print(stats, flush=True)
    if args.check_only:
        return
    parts = data.split(target, source="simulation")
    stats["splits"] = {k: len(v) for k, v in parts.items()}
    data.validate(target)
    if args.staged:
        _publish(root, target, args.version, stats, rows)
    else:
        _package(root, root, args.version, stats, rows)
    print("Validated and packaged", stats["splits"])


if __name__ == "__main__":
    main()
