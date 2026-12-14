"""Micro-averaged pixel and contour scores on known pixels, at source resolution."""

from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import load_sample, load_split, write_json
from .learning import CHANNELS, Predictor


def boundary(mask, valid):
    # Ignore boundaries created solely by cropping into unlabeled regions.
    merged = (mask | ~valid).astype(np.uint8)
    interior = cv2.erode(merged, np.ones((3, 3), np.uint8))
    return (mask & valid & (interior == 0)).astype(np.uint8)


def counts(pred, truth, valid, tolerance=3):
    pred, truth = pred & valid, truth & valid
    a, b = boundary(pred, valid), boundary(truth, valid)
    r = 2 * tolerance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    return np.array(
        [
            np.count_nonzero(pred & truth),
            pred.sum(),
            truth.sum(),
            (a & cv2.dilate(b, kernel)).sum(),
            a.sum(),
            (b & cv2.dilate(a, kernel)).sum(),
            b.sum(),
        ],
        dtype=np.int64,
    )


def scores(total):
    tp, pred, truth, hit_a, a, hit_b, b = map(int, total)
    p, r = hit_a / max(1, a), hit_b / max(1, b)
    return {
        "precision": tp / max(1, pred),
        "recall": tp / max(1, truth),
        "f1": 2 * tp / max(1, pred + truth),
        "iou": tp / max(1, pred + truth - tp),
        "boundary_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "predicted_pixels": pred,
        "target_pixels": truth,
    }


def corner_errors(pred, truth, valid):
    """One-to-one matching gated at 5% of the image diagonal."""

    def centers(m):
        _, _, stats, xy = cv2.connectedComponentsWithStats(np.uint8(m & valid))
        return xy[1:][stats[1:, cv2.CC_STAT_AREA] >= 4]

    a, b = centers(pred), centers(truth)
    gate = np.hypot(*valid.shape) * 0.05
    dist = cdist(a, b)
    # Penalize invalid assignments enough to prioritize match count.
    indices = linear_sum_assignment(np.where(dist <= gate, dist, (min(dist.shape) + 1) * gate))
    matched = dist[indices]
    return matched[matched <= gate].tolist(), len(a), len(b)


def evaluate_checkpoint(args):
    if not 0 < args.threshold < 1:
        raise ValueError("Threshold must be in (0,1)")
    ids = load_split(args.root)[args.split]
    if not ids:
        raise ValueError("Empty evaluation split")
    predictor = Predictor(args.checkpoint, args.device)
    totals = {channel: np.zeros(7, np.int64) for channel in CHANNELS}
    latency, errors = [], []
    num_pred, num_truth, known, pixels = 0, 0, 0, 0
    for sid in ids:
        rgb, masks, _, meta = load_sample(args.root, sid)
        if meta["review_status"] not in ("pending", "reviewed"):
            raise ValueError(f"Rebuild split for {sid} after changing review status")
        if not latency:
            predictor.predict_batch([rgb])  # warm-up
        start = perf_counter()
        (probs,) = predictor.predict_batch([rgb])
        latency.append((perf_counter() - start) * 1000)
        valid = masks["ignore"] == 0
        known += int(valid.sum())
        pixels += valid.size
        for key in CHANNELS:
            pred, truth = probs[key] >= args.threshold, masks[key] > 0
            totals[key] += counts(pred, truth, valid)
            if key == "corner":
                match, n, m = corner_errors(pred, truth, valid)
                errors.extend(match)
                num_pred += n
                num_truth += m

    result = {
        "split": args.split,
        "sample_ids": ids,
        "threshold": args.threshold,
        "checkpoint": str(args.checkpoint),
        "device": str(predictor.device),
        "size": predictor.size,
        "parameters": sum(p.numel() for p in predictor.model.parameters()),
        "known_pixels": known,
        "total_pixels": pixels,
        "boundary_tolerance_px": 3,
        "latency_ms_mean": float(np.mean(latency)),
        "latency_ms_median": float(np.median(latency)),
        "classes": {key: scores(value) for key, value in totals.items()},
        "corner_localization_error_px": float(np.mean(errors)) if errors else None,
        "corner_matches": len(errors),
        "corner_missed": num_truth - len(errors),
        "corner_spurious": num_pred - len(errors),
        "corner_gate_fraction_diagonal": 0.05,
    }
    write_json(args.output, result)
    for name, stats in result["classes"].items():
        print(name, stats)
    print(f"{len(ids)} images. Metrics saved to {args.output}")
