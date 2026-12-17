"""Compare checkpoints on plush simulations; never score or relabel real photographs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from docs.isaac_render import digest
from towel_features import data, metrics
from towel_features.learning import CHANNELS, Predictor
from towel_features.report import font


CHECKPOINTS = {
    "default": Path("checkpoints/best.pt"),
    "v8": Path("runs/field_v8/43/resnet/best.pt"),
    "v9": Path("runs/prelabel_v9/resnet/best.pt"),
}
THRESHOLD = 0.5


class Totals:
    def __init__(self):
        self.images = self.marked = 0
        self.counts = {key: np.zeros(7, dtype=np.int64) for key in CHANNELS}
        self.errors = []
        self.missed = self.spurious = self.negatives = self.false_alarms = 0

    def update(self, prediction, masks, group=None):
        valid = masks["ignore"] == 0
        counts = {key: metrics.counts(prediction[key], masks[key] > 0, valid) for key in CHANNELS}
        matched, n, m = metrics.corner_errors(prediction["corner"], masks["corner"] > 0, valid)
        marked = any((prediction[k] & valid).any() for k in CHANNELS)
        for target in ([self, group] if group is not None else [self]):
            target.images += 1
            target.marked += int(marked)
            for key in CHANNELS:
                target.counts[key] += counts[key]
            target.errors.extend(matched)
            target.missed += m - len(matched)
            target.spurious += n - len(matched)
            if m == 0 and valid.any():
                target.negatives += 1
                target.false_alarms += int(n > 0)

    def scores(self):
        return dict(
            images=self.images, marked_images=self.marked,
            classes={key: metrics.scores(total) for key, total in self.counts.items()},
            corner_localization_error_px=float(np.mean(self.errors)) if self.errors else None,
            corner_matches=len(self.errors), corner_missed=self.missed, corner_spurious=self.spurious,
            no_corner_images=self.negatives, no_corner_false_positives=self.false_alarms,
            no_corner_fpr=self.false_alarms / self.negatives if self.negatives else None,
        )


def _predict(model, rgb, gui):
    if gui:
        masks = data.prediction_masks(rgb, model, THRESHOLD)
        return {k: v > 0 for k, v in masks.items()}
    probs, = model.predict_batch([rgb])
    if any(probs[k].shape != rgb.shape[:2] or not np.isfinite(probs[k]).all() for k in CHANNELS):
        raise ValueError("Invalid native-resolution output")
    return {k: probs[k] >= THRESHOLD for k in CHANNELS}


def _preview(rgb, predictions, masks=None):
    columns = [rgb]
    if masks is not None:
        columns.append(data.blend(rgb, data.colorize(masks), 0.72))
    for prediction in predictions.values():
        columns.append(data.blend(rgb, data.colorize(prediction), 0.72))
    return [ImageOps.contain(Image.fromarray(col), (448, 448), Image.Resampling.LANCZOS)
            for col in columns]


def _sheet(path, rows, real, gui, version, checkpoints):
    title = "REAL PHOTOS   /   VISUAL ONLY" if real else f"{version.upper()} HOLDOUT   /   SIMULATION"
    headings = ["RGB"] + ([] if real else ["Simulation label"])
    headings.extend("Default" if key == "default" else key.upper() for key in checkpoints)
    margin, gap, width = 24, 10, 448
    height = sum(images[0].height + 42 for _, images in rows)
    page = Image.new("RGB", (2*margin + (width+gap)*len(headings)-gap, 106 + height), "#101820")
    draw = ImageDraw.Draw(page)
    draw.text((margin, 15), title + ("   /   GUI" if gui else "   /   RAW"), font=font(22, True), fill="#71dfcc")
    for i, key in enumerate(CHANNELS if real and not gui else data.LAYERS):
        x = 590 + i * 145
        draw.rectangle((x, 21, x+16, 37), fill=data.COLORS[key])
        draw.text((x+25, 17), key.upper(), font=font(17), fill="#e4eef4")
    for col, text in enumerate(headings):
        draw.text((margin + col*(width+gap), 56), text, font=font(22, True), fill="white")
    y = 93
    for sid, images in rows:
        for col, image in enumerate(images):
            page.paste(image, (margin + col*(width+gap) + (width-image.width)//2, y))
        y += images[0].height
        draw.text((margin, y+6), sid, font=font(16), fill="#b8c4cf")
        y += 42
    page.save(path, quality=95, subsampling=0)


def compare(root, real, output, device=None, gui=False):
    ids = data.load_split(root)["test"]
    if len(ids) != 150 or len(set(ids)) != 150:
        raise ValueError("Expected 150 distinct V9 test samples")
    return _compare(root, real, output, ids, CHECKPOINTS, "v9", device, gui)


def pipeline_evaluate(root: Path, out: Path, version: str):
    """Compare GUI proposals on the exact audited split used for training."""
    from docs.pipeline_train import check_sources

    if version.strip().lower() in ("", "default", "v9"):
        raise ValueError("Expected a distinct candidate version")
    dataset = root / "dataset"
    split = data.load_split(dataset)
    if split != data.read_json(out / "split.json"):
        raise ValueError("Evaluation split differs from the training snapshot")
    if not split.get("test"):
        raise ValueError("Expected a nonempty test split")
    audit = data.read_json(root / "audit.json")
    check_sources(data.metadata_index(dataset), split, audit)
    checkpoints = {"default": CHECKPOINTS["default"], "v9": CHECKPOINTS["v9"],
                   version: out / "resnet/best.pt"}
    layered = audit.get("kind") == "layered"
    result = _compare(dataset, Path("datasets"), out / "eval", split["test"], checkpoints,
                      version, device=None, gui=True, progress=True, layered=layered)
    if layered:
        from docs.layered import SOURCE
        _compare(SOURCE / "dataset", Path("datasets"), out / "eval/original_v9",
                 audit["source_split"]["test"], checkpoints, "v9", device=None, gui=True, progress=True)
    return result


def _compare(root, real, output, ids, checkpoints, version, device, gui, progress=False, layered=False):
    preview_ids = [ids[i] for i in np.linspace(0, len(ids)-1, min(6, len(ids))).round().astype(int)]
    real_ids = sorted(sid for sid, m in data.metadata_index(real).items() if m["source"] == "real")[:6]
    if len(real_ids) != 6:
        raise ValueError("Expected six real preview photos")
    if progress:
        print(f"[{version}] GUI evaluation: {len(ids)} test images; loading {', '.join(checkpoints)}", flush=True)
    models = {name: Predictor(path, device) for name, path in checkpoints.items()}
    totals = {name: Totals() for name in models}
    groups, real_area = {}, {}
    if layered:
        preview_ids = []
    test_rows, real_rows = [], []
    known = pixels = 0
    for i, sid in enumerate(ids, 1):
        rgb, masks, _, meta = data.load_sample(root, sid)
        if (meta["source"] != ("synthetic" if layered else "simulation") or meta["label_source"] != "simulation"
                or meta["review_status"] not in ("pending", "reviewed")
                or meta["simulation"]["kind"] != ("layered" if layered else "plush")):
            raise ValueError(f"Unexpected {version.upper()} sample: {sid}")
        family = meta["simulation"].get("family", "plush")
        if family not in groups:
            groups[family] = {name: Totals() for name in models}
            if layered:
                preview_ids.append(sid)
        known += int(np.count_nonzero(masks["ignore"] == 0))
        pixels += masks["ignore"].size
        predictions = {name: _predict(model, rgb, gui) for name, model in models.items()}
        for name, prediction in predictions.items():
            totals[name].update(prediction, masks, groups[family][name])
        if sid in preview_ids:
            test_rows.append((sid, _preview(rgb, predictions, masks)))
        if progress and (i % 25 == 0 or i == len(ids)):
            print(f"[{version}] Scored {i}/{len(ids)}; real photos are visual only", flush=True)
    for sid in real_ids:
        rgb = data.read_rgb(real / "images" / f"{sid}.png")
        predictions = {name: _predict(model, rgb, gui) for name, model in models.items()}
        real_area[sid] = {name: float(np.logical_or.reduce([pred[k] for k in CHANNELS]).mean())
                          for name, pred in predictions.items()}
        real_rows.append((sid, _preview(rgb, predictions)))
    result = dict(
        root=str(root), source_version=version, split="test", count=len(ids), sample_ids=ids,
        test_preview_ids=preview_ids, real_preview_ids=real_ids, real_scored=False,
        real_marked_fraction=real_area, layered=layered,
        by_family={f: {key: total.scores() for key, total in items.items()} for f, items in groups.items()},
        resolution="native", threshold=THRESHOLD, gui_prelabel=gui, boundary_tolerance_px=3,
        known_pixels=known, total_pixels=pixels, corner_gate_fraction_diagonal=.05,
        corner_min_pixels=4, models={},
    )
    for name, model in models.items():
        path = checkpoints[name]
        result["models"][name] = dict(checkpoint=str(path), sha256=digest(path),
                                     device=str(model.device), size=model.size, **totals[name].scores())
    output.mkdir(parents=True, exist_ok=True)
    _sheet(output / "test.jpg", test_rows, False, gui, version, checkpoints)
    _sheet(output / "real.jpg", real_rows, True, gui, version, checkpoints)
    data.write_json(output / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v9/dataset"))
    parser.add_argument("--real", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("runs/prelabel_v9"))
    parser.add_argument("--device")
    parser.add_argument("--gui", action="store_true", help="Apply GUI prelabel frame suppression")
    args = parser.parse_args()
    report = compare(args.root, args.real, args.output, args.device, args.gui)
    for name, row in report["models"].items():
        print(name, {key: row["classes"][key]["f1"] for key in CHANNELS},
              "missed", row["corner_missed"], "extra", row["corner_spurious"],
              "no-corner alarms", row["no_corner_false_positives"], "/", row["no_corner_images"])
