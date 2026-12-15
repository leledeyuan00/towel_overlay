"""Train on V5 and train-only field-style derivatives; keep native held-outs."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from docs.compare_v5 import ROOT, checked_split, train
from docs.feature_eval import evaluate
from towel_features import data, learning
from towel_features.field import variant


def generate(root, out, ids, repeats):
    out.mkdir(parents=True, exist_ok=False)
    records = []
    sheet = Image.new("RGB", (4 * 354, 4 * 285), "#22262c")
    for i, sid in enumerate(ids):
        rgb, masks, _, meta = data.load_sample(root, sid)
        revision = data.annotation_digest(root, sid)
        ref = root / (meta.get("instance_id") or meta["simulation"]["instance_map"])
        foreground = cv2.imread(str(ref), cv2.IMREAD_GRAYSCALE)
        if foreground is None:
            raise FileNotFoundError(ref)
        for j in range(repeats):
            seed = int(hashlib.sha256(f"field:8:{sid}:{j}".encode()).hexdigest()[:8], 16)
            replace = j % 4 != 3
            img, target, valid = variant(rgb, masks, foreground, seed, replace=replace)
            filename = f"{sid}_{j:02}.npz"
            np.savez_compressed(out / filename, rgb=img, labels=target, valid=valid)
            records.append(dict(file=filename, parent_sample_id=sid, parent_annotation=revision,
                                source="augmented", label_source="simulation",
                                review_status=meta["review_status"], seed=seed, replace=replace))
            if repeats == 1 and i < 16:
                tile = ImageOps.contain(Image.fromarray(img), (348, 278))
                sheet.paste(tile, (354 * (i % 4), 285 * (i // 4)))
            elif repeats > 1 and j < 4 and i in (0, 20, 40, 60):
                tile = ImageOps.contain(Image.fromarray(img), (348, 278))
                sheet.paste(tile, (354 * j + (354 - tile.width) // 2,
                                   285 * (i // 20) + (285 - tile.height) // 2))
        if i % 20 == 0:
            print(f"{len(records)} variants", flush=True)
    data.write_json(out / "manifest.json", records)
    sheet.save(out / "examples.jpg", quality=95)


def pack(root, out, ids, cfg, augment):
    base = learning.TowelDataset(root, ids, cfg)
    records = data.read_json(out / "manifest.json") if augment else []
    revisions = {sid: data.annotation_digest(root, sid) for sid in ids}
    n = len(base) + len(records)
    s = cfg["size"]
    images = torch.zeros(n, 3, s, s)
    targets = torch.zeros_like(images)
    valid = torch.zeros(n, 1, s, s)
    weights = torch.empty(n)
    for i in range(len(base)):
        images[i], targets[i], valid[i], weights[i] = base[i]
    for i, row in enumerate(records, start=len(base)):
        sid = row["parent_sample_id"]
        if (sid not in revisions or revisions[sid] != row["parent_annotation"]
                or row["review_status"] not in ("pending", "reviewed")
                or row["label_source"] != "simulation"):
            raise ValueError(f"Invalid or stale derivative of {sid}")
        with np.load(out / row["file"], allow_pickle=False) as item:
            images[i], (y, x, h, w) = learning.prepare(item["rgb"], s)
            targets[i, :, y:y+h, x:x+w] = torch.from_numpy(item["labels"].transpose(2, 0, 1)) > 0
            valid[i, 0, y:y+h, x:x+w] = torch.from_numpy(item["valid"]) > 0
        weights[i] = cfg["source_weight"]["augmented"] * cfg["review_weight"][row["review_status"]]
    return tuple(t.cuda() for t in (images, targets, valid, weights))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("outputs/field_v8"))
    p.add_argument("--out", type=Path, default=Path("runs/field_v8"))
    p.add_argument("--generate", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[43])
    args = p.parse_args()
    cv2.setNumThreads(1)
    split = checked_split(ROOT)
    if args.generate:
        generate(ROOT, args.cache, split["train"], 12)
        return
    cfg = dict(learning.read_config(Path("configs/train_unet.yaml")), size=448, epochs=18,
               batch_size=14, pretrained=True, imagenet_loaded=True, field_cache=str(args.cache))
    if not learning.pretrained_path():
        raise FileNotFoundError("Need ImageNet weights")
    tensors = {k: pack(ROOT, args.cache, split[k], cfg, k == "train") for k in ("train", "val")}
    print({k: len(v[0]) for k, v in tensors.items()})
    test = [dict(root=str(ROOT), sid=s, source_version="v5") for s in split["test"]]
    for seed in args.seeds:
        out = args.out / str(seed)
        out.mkdir(parents=True, exist_ok=False)
        data.write_json(out / "split.json", split)
        train(out, "resnet", dict(cfg, seed=seed), tensors, torch.device("cuda"))
        model = learning.Predictor(out / "resnet/best.pt", "cuda")
        result = evaluate(model.model, test, out, "resnet", model.size)
        print(result["overall"], flush=True)


if __name__ == "__main__":
    main()
