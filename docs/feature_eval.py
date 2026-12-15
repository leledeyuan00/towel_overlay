"""Evaluate V5 only, using native-resolution masks and shared RGB previews."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from towel_features import data, metrics
from towel_features.learning import CHANNELS, prepare


REAL = Path("datasets")


def _save(folder, name, rgb, pred, truth=None):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(folder / "rgb.png")
    Image.fromarray(pred.astype(np.uint8) * 255).save(folder / f"{name}.png")
    if truth is not None:
        Image.fromarray(truth.astype(np.uint8) * 255).save(folder / "truth.png")


@torch.inference_mode()
def evaluate(model, items, out, name, size=448):
    """Measure one image at a time, including letterboxing and native restoration."""
    out = Path(out)
    ids = [row["sid"] for row in items]
    if not ids or len(ids) != len(set(ids)) or any(r["source_version"] != "v5" for r in items):
        raise ValueError("Expected distinct V5 test images")
    device = next(model.parameters(), torch.empty(0)).device
    model.eval()

    def predict(rgb):
        image, (y, x, h, w) = prepare(rgb, size)
        logits = model(image[None].to(device))
        if tuple(logits.shape) != (1, 3, size, size):
            raise ValueError(f"Expected three input-aligned logits, got {logits.shape}")
        probs = logits[0, :, y:y + h, x:x + w].float().sigmoid().cpu().numpy()
        if not np.isfinite(probs).all():
            raise ValueError("Non-finite probability")
        return np.stack([cv2.resize(p, rgb.shape[1::-1]) for p in probs], axis=-1) >= .5

    totals = {k: np.zeros(7, np.int64) for k in CHANNELS}
    errors, latency = [], []
    missed = extra = negatives = false_alarms = 0
    for row in items:
        sid = row["sid"]
        rgb, masks, _, meta = data.load_sample(row["root"], sid)
        if meta["review_status"] not in ("pending", "reviewed"):
            raise ValueError(f"Invalid review state for {sid}")
        if not latency:
            predict(rgb)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        pred = predict(rgb)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency.append((perf_counter() - start) * 1000)
        valid = masks["ignore"] == 0
        truth = np.stack([masks[k] > 0 for k in CHANNELS], axis=-1)
        for i, key in enumerate(CHANNELS):
            totals[key] += metrics.counts(pred[..., i], truth[..., i], valid)
        distances, n, m = metrics.corner_errors(pred[..., 2], truth[..., 2], valid)
        errors.extend(distances)
        missed += m - len(distances)
        extra += n - len(distances)
        if m == 0 and valid.any():
            negatives += 1
            false_alarms += int(n > 0)
        _save(out / "previews/test" / sid, name, rgb, pred, truth)

    real_ids = sorted(s for s, m in data.metadata_index(REAL).items() if m["source"] == "real")[:6]
    for sid in real_ids:
        rgb = data.read_rgb(REAL / "images" / f"{sid}.png")
        _save(out / "previews/real" / sid, name, rgb, predict(rgb))
    overall = dict(
        count=len(items), classes={k: metrics.scores(v) for k, v in totals.items()},
        latency_ms_median=float(np.median(latency)), corner_matches=len(errors),
        corner_missed=missed, corner_spurious=extra,
        corner_localization_error_px=float(np.mean(errors)) if errors else None,
        no_corner_images=negatives, no_corner_false_positives=false_alarms,
        no_corner_fpr=false_alarms / negatives if negatives else None,
    )
    result = dict(overall=overall, name=name, device=str(device), precision="float32", size=size,
                  threshold=.5, boundary_tolerance_px=3, source_version="v5", sample_ids=ids,
                  real_preview_ids=real_ids)
    data.write_json(out / name / "test.json", result)
    return result
