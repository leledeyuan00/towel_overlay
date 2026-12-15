"""Editable sparse annotations, raster labels, and provenance-aware splits."""

import base64
import hashlib
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

COLORS = {
    "outer": (255, 255, 0),
    "inner": (0, 255, 0),
    "corner": (0, 128, 255),
    "ignore": (127, 127, 127),
}
LAYERS = tuple(COLORS)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    paths = sorted(x for x in p.iterdir() if x.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No images in {p}")
    return paths


def read_rgb(path):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def from_masks(masks):
    """Lossless starting layer for raster-only data, including model output."""
    return {
        "shapes": [],
        "base": {
            k: base64.b64encode(cv2.imencode(".png", m)[1]).decode("ascii")
            for k, m in masks.items()
            if np.any(m)
        },
    }


def _bands(m, shape, points):
    delta = np.diff(points, axis=0)
    norms = np.linalg.norm(delta, axis=1)
    points = points[np.r_[True, norms > 0]]
    if len(points) < 2:
        return
    delta = np.diff(points, axis=0)
    normal = delta[:, ::-1] * [-1, 1] * shape.get("side", 1)
    normal /= np.linalg.norm(delta, axis=1)[:, None]
    # Miter joins with bounded length at acute turns.
    join = (normal[:-1] + normal[1:]) / 2
    join /= np.maximum(0.5, (join * join).sum(axis=1, keepdims=True))
    normals = np.vstack((normal[0], join, normal[-1]))
    if np.array_equal(points[0], points[-1]):
        v = (normal[0] + normal[-1]) / 2
        normals[0] = normals[-1] = v / max(0.5, v @ v)
    left = points
    for key in ("outer", "inner"):
        right = left + normals * shape.get(key + "_width", 12)
        for i in range(len(points) - 1):
            quad = [left[i], left[i + 1], right[i + 1], right[i]]
            cv2.fillPoly(m[key], [np.rint(quad).astype(np.int32)], 255)
        left = right


def rasterize(hw, annotation):
    # Keep nearest-neighbor targets exact through GUI saves. Moving existing
    # vertices invalidates the cache and replays the transformed vectors.
    snapshot = annotation.get("warped")
    if snapshot and annotation["shapes"][: len(snapshot["shapes"])] == snapshot["shapes"]:
        annotation = {
            "base": snapshot["base"],
            "shapes": annotation["shapes"][len(snapshot["shapes"]) :],
        }
    masks = {key: np.zeros(hw, np.uint8) for key in LAYERS}
    for key, b64 in annotation.get("base", {}).items():
        raw = np.frombuffer(base64.b64decode(b64), np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != tuple(hw) or key not in masks:
            raise ValueError("Invalid base mask")
        masks[key] = image
    for shape in annotation["shapes"]:
        kind = shape["type"]
        points = np.asarray(shape["points"], np.float64)
        if not points.size:
            continue
        if kind == "edge":
            _bands(masks, shape, points)
            continue
        pts = np.rint(points).astype(np.int32)
        layer = "corner" if kind == "corner" else shape.get("layer", "all")
        radius = max(1, round(shape.get("radius", 12)))
        value = 0 if kind in ("eraser", "erase_polygon") else 255
        for key in LAYERS if layer == "all" else [layer]:
            if kind in ("polygon", "erase_polygon"):
                cv2.fillPoly(masks[key], [pts], value)
            elif kind == "corner" or len(pts) == 1:
                cv2.circle(masks[key], tuple(pts[0]), radius, value, -1)
            elif kind in ("brush", "eraser"):
                cv2.polylines(masks[key], [pts], False, value, 2 * radius)
            else:
                raise ValueError(f"Unsupported shape {kind}")
    return masks


def colorize(masks, colors=None):
    label = np.zeros((*masks["outer"].shape, 3), np.uint8)
    for key, color in COLORS.items():
        if key in masks:
            label[masks[key] > 0] = (colors or {}).get(key, color)
    return label


def blend(rgb, label, alpha=0.45):
    result = rgb.copy()
    active = label.any(axis=-1)
    result[active] = cv2.addWeighted(rgb, 1 - alpha, label, alpha, 0)[active]
    return result


def _path(root, sid, key):
    if not re.fullmatch(r"[\w-][\w.-]*", sid):
        raise ValueError("Invalid sample ID")
    if key in LAYERS:
        key = "masks/" + key
    suffix = ".json" if key in ("metadata", "annotations") else ".png"
    return Path(root) / key / (sid + suffix)


def list_ids(root):
    return sorted(p.stem for p in (Path(root) / "metadata").glob("*.json"))


def load_sample(root, sample_id):
    def path(key):
        return _path(root, sample_id, key)

    masks = {k: np.asarray(Image.open(path(k)).convert("L")).copy() for k in LAYERS}
    return (read_rgb(path("images")), masks, read_json(path("annotations")), read_json(path("metadata")))


def _check(rgb, masks, meta):
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8 or meta["image_size"] != [w, h]:
        raise ValueError("RGB size/type mismatch")
    for key in LAYERS:
        m = masks[key]
        if m.dtype != np.uint8 or m.shape != (h, w) or np.any((m != 0) & (m != 255)):
            raise ValueError(f"Invalid binary mask {key}")
    if meta["review_status"] not in ("pending", "reviewed", "unlabeled", "rejected"):
        raise ValueError("Invalid review status")
    for key in ("sample_id", "source", "label_source", "parent_sample_id", "generation_prompt"):
        if key not in meta:
            raise ValueError(f"Missing {key}")


def save_sample(root, rgb, masks, annotation, meta):
    _check(rgb, masks, meta)
    sid = meta["sample_id"]
    if (
        not annotation.get("shapes")
        and "base" not in annotation
        and any(m.any() for m in masks.values())
    ):
        annotation = from_masks(masks)
    label = colorize(masks)
    for key, data in {"images": rgb, **masks, "labeled": label, "overlays": blend(rgb, label)}.items():
        path = _path(root, sid, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "images" and path.exists():
            if not np.array_equal(read_rgb(path), rgb):
                raise ValueError(f"Refusing to replace RGB of {sid}")
            continue
        temp = path.with_suffix(".tmp")
        bgr = cv2.cvtColor(data, cv2.COLOR_RGB2BGR) if data.ndim == 3 else data
        temp.write_bytes(cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1].tobytes())
        temp.replace(path)
    write_json(_path(root, sid, "annotations"), annotation)
    write_json(_path(root, sid, "metadata"), meta)
    return sid


def sample_id(rgb):
    return "img_" + hashlib.sha256(rgb.tobytes()).hexdigest()[:16]


def _import(root, path, auto, parent=None, seeds=None):
    path = Path(path)
    rgb = read_rgb(path)
    sid = sample_id(rgb)
    meta_path = _path(root, sid, "metadata")
    if meta_path.exists() and (not auto or read_json(meta_path)["review_status"] != "unlabeled"):
        return sid
    sidecar = path.with_suffix(".json")
    info = read_json(sidecar) if sidecar.exists() else {}
    prompt = info.get("generation_prompt", info.get("prompt"))
    annotation = {"shapes": []}
    method = "none"
    if auto and seeds and sid in seeds:
        annotation, method = seeds[sid], "visual_trace_pseudo"
    elif auto:
        from .pseudo import propose

        annotation, method = propose(rgb)
    masks = rasterize(rgb.shape[:2], annotation)
    status = "pending" if auto and any(masks[k].any() for k in LAYERS[:3]) else "unlabeled"
    meta = {
        "sample_id": sid,
        "filename": path.name,
        "source": "synthetic" if prompt else "real",
        "parent_sample_id": parent or info.get("parent_sample_id"),
        "label_source": method,
        "review_status": status,
        "generation_prompt": prompt,
        "scene": info.get("scene"),
        "image_size": list(rgb.shape[1::-1]),
    }
    return save_sample(root, rgb, masks, annotation, meta)


def import_image(root, path):
    return _import(root, path, False)


def auto_label(root, path, parent_sample_id=None, seeds=None):
    return _import(root, path, True, parent_sample_id, seeds)


def prediction_masks(rgb, predictor, threshold=0.5):
    """Compute a proposal without changing the stored annotations."""
    from .geometry import suppress_frame

    (probs,) = predictor.predict_batch([rgb])
    clean = suppress_frame(probs, threshold)
    masks = {k: (p >= threshold).astype(np.uint8) * 255 for k, p in clean.items()}
    removed = np.maximum.reduce(list(probs.values())) != np.maximum.reduce(list(clean.values()))
    masks["ignore"] = np.uint8(removed) * 255
    return masks


def prelabel(root, sample_id, predictor, threshold=0.5):
    rgb, _, _, meta = load_sample(root, sample_id)
    if meta["review_status"] != "unlabeled":
        raise ValueError("Only unlabeled samples can be prelabelled automatically")
    masks = prediction_masks(rgb, predictor, threshold)
    meta.update(review_status="pending", label_source="model_pseudo")
    return save_sample(root, rgb, masks, from_masks(masks), meta)


def lineage(metadata, sid):
    seen = set()
    while True:
        if sid in seen or sid not in metadata:
            raise ValueError(f"Missing parent or cyclic lineage at {sid}")
        seen.add(sid)
        parent = metadata[sid]["parent_sample_id"]
        if not parent:
            return sid
        sid = parent


def metadata_index(root):
    return {sid: read_json(_path(root, sid, "metadata")) for sid in list_ids(root)}


def annotation_digest(root, sid):
    return hashlib.sha256(_path(root, sid, "annotations").read_bytes()).hexdigest()


def current_sample(root, index, sid):
    meta = index[sid]
    if meta["review_status"] not in ("pending", "reviewed"):
        return False
    if meta["source"] != "augmented":
        return True
    parent = meta["parent_sample_id"]
    return index[parent]["review_status"] in ("pending", "reviewed") and meta.get(
        "parent_annotation"
    ) == annotation_digest(root, parent)


def split(root, seed=42, reviewed_only=False, source=None):
    index = metadata_index(root)
    groups = {}
    for sid, m in index.items():
        if source and index[lineage(index, sid)]["source"] != source:
            continue
        if current_sample(root, index, sid) and (not reviewed_only or m["review_status"] == "reviewed"):
            groups.setdefault(lineage(index, sid), []).append(sid)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    if n < 3:
        raise ValueError("Need at least three independent labeled images")
    holdout = max(1, round(0.15 * n))
    partitions = (keys[2 * holdout :], keys[holdout : 2 * holdout], keys[:holdout])
    result = {
        part: [
            sid
            for key in subset
            for sid in groups[key]
            if part == "train" or index[sid]["source"] != "augmented"
        ]
        for part, subset in zip(("train", "val", "test"), partitions)
    }
    result["train"].sort(key=lambda sid: index[sid]["source"] == "augmented")
    if not all(result.values()):
        raise ValueError("No eligible holdout examples, review parent samples first")
    write_json(Path(root) / "splits/split.json", result)
    return result


def validate(root):
    index = metadata_index(root)
    if not index:
        raise ValueError("Empty dataset")
    for sid in index:
        rgb, masks, annotation, meta = load_sample(root, sid)
        _check(rgb, masks, meta)
        lineage(index, sid)
        if meta["sample_id"] != sid:
            raise ValueError(f"{sid}: metadata ID mismatch")
        label = colorize(masks)
        for key, expected in [("labeled", label), ("overlays", blend(rgb, label))]:
            if not np.array_equal(read_rgb(_path(root, sid, key)), expected):
                raise ValueError(f"{sid}: stale {key}")
        rebuilt = rasterize(rgb.shape[:2], annotation)
        if any(not np.array_equal(masks[k], rebuilt[k]) for k in LAYERS):
            raise ValueError(f"{sid}: annotation and masks differ")
    manifest = Path(root) / "splits/split.json"
    if manifest.exists():
        load_split(root)
    return len(index)


def load_split(root):
    index = metadata_index(root)
    manifest = Path(root) / "splits/split.json"
    parts = read_json(manifest)
    if parts:
        seen, assigned = set(), {}
        for part, ids in parts.items():
            for sid in ids:
                parent = lineage(index, sid)
                if sid in seen or assigned.setdefault(parent, part) != part:
                    raise ValueError(f"Duplicate or leaked group: {sid}")
                seen.add(sid)
                if not current_sample(root, index, sid):
                    raise ValueError(f"Rebuild split after label changes: {sid}")
    return parts
