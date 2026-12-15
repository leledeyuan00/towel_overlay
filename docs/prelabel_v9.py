"""Train a separate prelabel candidate on the audited V9 split."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import torch

from docs.compare_v5 import train
from docs.field_train import generate, pack
from towel_features import data, learning


def check_sources(index, split, audit):
    poses = {r["sample_id"]: r["pose"] for r in audit["frames"]}
    groups = [split[key] for key in ("train", "val", "test")]
    ids = [sid for group in groups for sid in group]
    if (not all(groups) or len(poses) != len(audit["frames"])
            or len(set(ids)) != len(ids) or set(ids) != set(index) or set(ids) != set(poses)
            or len(set(poses.values())) != len(ids)):
        raise ValueError("Expected distinct V9 poses and complete split")
    for sid in ids:
        meta = index[sid]
        if (meta["source"] != "simulation" or meta["label_source"] != "simulation"
                or meta["review_status"] not in ("pending", "reviewed")
                or meta["simulation"]["kind"] != "plush" or meta["parent_sample_id"] is not None):
            raise ValueError(f"Unexpected V9 provenance: {sid}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v9"))
    parser.add_argument("--out", type=Path, default=Path("runs/prelabel_v9"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root, out = args.root / "dataset", args.out
    split, index = data.load_split(root), data.metadata_index(root)
    check_sources(index, split, data.read_json(args.root / "audit.json"))
    print("Sources:", Counter(r["review_status"] for r in index.values()),
          {k: len(v) for k, v in split.items()})
    if not learning.pretrained_path() or not torch.cuda.is_available():
        raise RuntimeError("Missing ResNet18 ImageNet weights or CUDA")
    out.mkdir(parents=True, exist_ok=False)
    data.write_json(out / "split.json", split)
    cache = out / "field"
    generate(root, cache, split["train"], repeats=1)
    cfg = dict(learning.read_config(Path("configs/train_unet.yaml")), seed=43, size=448,
               batch_size=14, pretrained=True, imagenet_loaded=True, field_cache=str(cache))
    tensors = {key: pack(root, cache, split[key], cfg, key == "train") for key in ("train", "val")}
    print("With training derivatives:", {k: len(v[0]) for k, v in tensors.items()})
    train(out, "resnet", cfg, tensors, torch.device("cuda"))


if __name__ == "__main__":
    main()
