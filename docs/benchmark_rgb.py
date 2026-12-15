"""Measure synchronized single-frame RGB inference, excluding file I/O and startup."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from towel_features import data
from towel_features.fast_inference import FastPredictor
from towel_features.learning import CHANNELS, Predictor, prepare


def _measure(fn, samples, warmup, repeats, setup=None):
    elapsed = []
    for i in range(warmup + repeats):
        sample = samples[i % len(samples)]
        if setup:
            setup(sample)
        torch.cuda.synchronize()
        start = perf_counter_ns()
        fn(sample)
        torch.cuda.synchronize()
        if i >= warmup:
            elapsed.append((perf_counter_ns() - start) / 1e6)
    return dict(p50_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)))


def _agreement(reference, fast, frames, threshold):
    error = np.zeros(3)
    peak = np.zeros(3)
    flips = np.zeros(3)
    union = np.zeros(3)
    pixels = 0
    for frame in frames:
        baseline = reference.predict_batch([frame])[0]
        improved = fast.predict(frame)
        a, b = (np.stack([result[k] for k in CHANNELS]) for result in (baseline, improved))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite probabilities")
        diff = np.abs(a - b)
        pixels += frame.shape[0] * frame.shape[1]
        error += diff.sum(axis=(1, 2), dtype=np.float64)
        peak = np.maximum(peak, diff.max(axis=(1, 2)))
        flips += ((a >= threshold) != (b >= threshold)).sum(axis=(1, 2))
        union += ((a >= threshold) | (b >= threshold)).sum(axis=(1, 2))
    return {k: dict(mae=error[i] / pixels, max_error=peak[i], mask_agreement=1-flips[i]/pixels,
                    mask_iou=1-flips[i]/union[i] if union[i] else None) for i, k in enumerate(CHANNELS)}


@torch.inference_mode()
def benchmark(checkpoint, frames, warmup=30, repeats=200, threshold=0.5):
    shape = frames[0].shape[:2]
    if any(frame.shape[:2] != shape for frame in frames):
        raise ValueError("Use a fixed camera resolution")
    reference = Predictor(checkpoint, "cuda")
    fast = FastPredictor(checkpoint, shape)
    tensors = [torch.from_numpy(rgb).cuda() for rgb in frames]
    batches = [torch.stack([prepare(rgb, reference.size)[0]]) for rgb in frames]
    gpu_batches = [batch.cuda() for batch in batches]
    outputs = [reference.model(batch) for batch in gpu_batches]
    y, x, h, w = prepare(frames[0], reference.size)[1]

    def restore(logits):
        maps = logits.sigmoid().cpu().numpy()[0]
        return {key: cv2.resize(p[y:y+h, x:x+w], shape[::-1]) for key, p in zip(CHANNELS, maps)}

    inputs = [fast.transform(t) for t in tensors]
    static = inputs[0].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = fast.model(static)

    def measure(fn, samples, setup=None):
        return _measure(fn, samples, warmup, repeats, setup)

    times = dict(
        fp32_end_to_end=measure(lambda rgb: reference.predict_batch([rgb]), frames),
        fp32_preprocess=measure(lambda rgb: torch.stack([prepare(rgb, reference.size)[0]]), frames),
        fp32_upload=measure(lambda batch: batch.cuda(), batches),
        fp32_forward=measure(reference.model, gpu_batches),
        fp32_download_restore=measure(restore, outputs),
        fast_end_to_end=measure(fast.predict, frames),
        fast_gpu_resident=measure(fast.predict_cuda, tensors),
        fast_forward=measure(lambda _: graph.replay(), inputs, static.copy_),
    )
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                checkpoint=str(checkpoint), image_hw=shape, model_size=reference.size, batch=1,
                warmup=warmup, repeats=repeats, threshold=threshold, timings=times,
                comparison=_agreement(reference, fast, frames, threshold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v5/dataset"))
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--real-hw", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"),
                        help="Use real photos matching this native resolution instead of test data")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if min(args.frames, args.warmup, args.repeats) < 1 or not 0 <= args.threshold <= 1:
        parser.error("Invalid benchmark parameters")
    if args.real_hw:
        ids = [sid for sid, meta in sorted(data.metadata_index(args.root).items())
               if meta["source"] == "real" and meta["image_size"] == args.real_hw[::-1]][:args.frames]
    else:
        ids = data.load_split(args.root)["test"][:args.frames]
    if not ids:
        parser.error("No matching images")
    frames = [data.read_rgb(args.root / "images" / f"{sid}.png") for sid in ids]
    result = benchmark(args.checkpoint, frames, args.warmup, args.repeats, args.threshold)
    result.update(root=str(args.root), sample_ids=ids)
    data.write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
