"""Paired homography augmentation with nearest-neighbor masks and RGB-only effects."""

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .data import (
    annotation_digest,
    from_masks,
    load_sample,
    load_split,
    rasterize,
    read_json,
    save_sample,
    write_json,
)


def _photometric(rgb, rng, strength):
    h, w = rgb.shape[:2]
    values = rgb.astype(np.float32) / 255
    gamma = rng.uniform(0.72, 1.4)
    values = (values**gamma - 0.5) * rng.uniform(0.8, 1.2) + rng.uniform(0.39, 0.61)
    tint = rng.uniform(-0.09, 0.09)
    values *= [1 + tint, 1, 1 - tint]
    if rng.random() < 0.45:
        # Soft cast shadow.
        y, x = np.ogrid[:h, :w]
        ramp = (x / w + rng.uniform(-1, 1) * y / h - rng.random()) * rng.uniform(2, 10)
        values *= (1 - rng.uniform(0.1, 0.32) * np.clip(ramp, 0, 1))[:, :, None]
    values += rng.standard_normal(values.shape, dtype=np.float32) * rng.uniform(0, 0.03)
    img = np.uint8(np.clip(values * 255, 0, 255))
    blur = rng.random()
    if blur < 0.3:
        img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.3, 1.8))
    elif blur < 0.5:
        kernel = np.eye(5, dtype=np.float32) / 5
        img = cv2.filter2D(img, -1, kernel if rng.integers(2) else kernel[::-1])
    if rng.random() < 0.5:
        jpg = cv2.imencode(
            ".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 95))]
        )[1]
        img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)[:, :, ::-1]
    return cv2.addWeighted(rgb, 1 - strength, img, strength, 0)


def transform(
    rgb,
    masks,
    annotation,
    seed=42,
    rotation=35,
    flip=True,
    scale=0.15,
    crop=0.08,
    perspective=0.03,
    photo=1.0,
    size=None,
):
    if not (0 <= scale < 1 and 0 <= crop < 0.85 and 0 <= perspective <= 0.2 and 0 <= photo <= 2):
        raise ValueError("Invalid scale/crop/perspective/photo range")
    if size is not None and size < 16:
        raise ValueError("Need at least 16 pixels")
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    factor = size / max(h, w) if size else 1.0
    ow, oh = max(1, round(w * factor)), max(1, round(h * factor))
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    zoom = rng.uniform(1 - scale, 1 + scale)
    margin = rng.uniform(0, crop)
    zoom *= factor / (1 - margin)
    mat = cv2.getRotationMatrix2D((0.0, 0.0), rng.uniform(-rotation, rotation), zoom)
    if flip:
        mat[:, :2] *= rng.choice([-1, 1], 2)
    mat[:, 2] = [(ow - 1) / 2, (oh - 1) / 2] - mat[:, :2] @ (
        center + center * margin * rng.uniform(-1, 1, 2)
    )
    corners = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]])
    warped = corners + rng.uniform(-perspective, perspective, (4, 2)) * [ow, oh]
    matrix = cv2.getPerspectiveTransform(corners, warped.astype(np.float32)) @ np.vstack(
        [mat, [0, 0, 1]]
    )

    def warp(m):
        return cv2.warpPerspective(m, matrix, (ow, oh), flags=cv2.INTER_NEAREST)

    result = cv2.warpPerspective(rgb, matrix, (ow, oh), borderMode=cv2.BORDER_REPLICATE)
    out = {key: warp(m) for key, m in masks.items()}
    out["ignore"][warp(np.ones((h, w), np.uint8)) == 0] = 255
    if photo:
        result = _photometric(result, rng, photo)
    ann = {"shapes": copy.deepcopy(annotation["shapes"]), "homography": matrix.tolist(), "seed": seed}
    for shape in ann["shapes"]:
        points = np.array(shape["points"], np.float64)
        if len(points) == 0:
            continue
        transformed = cv2.perspectiveTransform(points[None], matrix)[0]
        shape["points"] = transformed.tolist()
        if shape["type"] == "edge" and np.linalg.det(matrix) < 0:
            shape["side"] = -shape.get("side", 1)
        for key in ("outer_width", "inner_width", "radius"):
            if key in shape:
                shape[key] = max(1, round(shape[key] * zoom))
    if "base" in annotation:
        base = rasterize((h, w), {"shapes": [], "base": annotation["base"]})
        ann["base"] = from_masks({k: warp(v) for k, v in base.items()})["base"]
    ann["warped"] = {"base": from_masks(out)["base"], "shapes": copy.deepcopy(ann["shapes"])}
    return result, out, ann


def augment(root, count=2, seed=42, **params):
    if count < 1:
        raise ValueError("count must be positive")
    manifest = Path(root) / "splits/split.json"
    parts = load_split(root)
    ids = []
    for sid in parts["train"].copy():
        rgb, masks, ann, meta = load_sample(root, sid)
        if meta["source"] == "augmented" or meta["review_status"] not in ("pending", "reviewed"):
            continue
        revision = annotation_digest(root, sid)
        for i in range(count):
            key = json.dumps([sid, seed + i, params], sort_keys=True).encode()
            digest = hashlib.sha256(key).hexdigest()
            child = "aug_" + digest[:16]
            old = Path(root) / "metadata" / (child + ".json")
            if old.exists() and read_json(old).get("parent_annotation") != revision:
                child = "aug_" + digest[:16] + "_" + revision[:10]
            if not (Path(root) / "metadata" / (child + ".json")).exists():
                img, out, new = transform(rgb, masks, ann, seed=int(digest[:8], 16), **params)
                child_meta = dict(
                    meta,
                    sample_id=child,
                    source="augmented",
                    parent_sample_id=sid,
                    image_size=list(img.shape[1::-1]),
                    augmentation=params,
                    parent_annotation=revision,
                )
                save_sample(root, img, out, new, child_meta)
            if child not in parts["train"] and read_json(Path(root) / "metadata" / (child + ".json"))[
                "review_status"
            ] in ("pending", "reviewed"):
                parts["train"].append(child)
            ids.append(child)
    write_json(manifest, parts)
    return ids


def run(args):
    if args.gui:
        from .gui import augmentation_gui

        return augmentation_gui(args.root)
    keys = ("count", "seed", "rotation", "flip", "scale", "crop", "perspective", "photo", "size")
    ids = augment(args.root, **{k: getattr(args, k) for k in keys})
    print(f"{len(ids)} train variants (including existing)")


def add_commands(sub):
    p = sub.add_parser("augment", help="Create paired training variants")
    p.add_argument("--root", type=Path, default=Path("datasets"))
    p.add_argument("--gui", action="store_true")
    p.add_argument("--no-flip", action="store_false", dest="flip")
    for key, default in {
        "count": 2,
        "seed": 42,
        "rotation": 35.0,
        "scale": 0.15,
        "crop": 0.08,
        "perspective": 0.03,
        "photo": 1.0,
    }.items():
        p.add_argument("--" + key, type=type(default), default=default)
    p.add_argument("--size", type=int, help="Output long side in pixels")
    p.set_defaults(func=run)
