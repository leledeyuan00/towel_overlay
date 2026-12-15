"""Paired V5-only comparison of the existing baseline and frozen DINOv2 fusion."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from towel_features import data, learning
from towel_features.dino import DinoContext


ROOT = Path("outputs/isaac_v5/dataset")
DINO = Path(".cache/dino/model.safetensors")


def checked_split(root):
    split = data.load_split(root)
    records = data.metadata_index(root)
    if set(records) != {sid for part in split.values() for sid in part}:
        raise ValueError("Unexpected samples outside the split")
    groups = {}
    for part in ("train", "val", "test"):
        for sid in split[part]:
            row = records[sid]
            if (row["source"] != "simulation" or row["label_source"] != "simulation"
                    or row["review_status"] not in ("pending", "reviewed")):
                raise ValueError(f"Unexpected label provenance for {sid}")
            sim = row["simulation"]
            if sim["family"] not in ("tucked", "loose", "bundle"):
                raise ValueError(f"Unexpected simulation family for {sid}")
            if groups.setdefault(sim["stack_id"], part) != part:
                raise ValueError(f"Physical pose split across partitions for {sid}")
    return split


class Batches:
    """Keep this small split on device, with an RNG independent of model creation."""

    def __init__(self, tensors, batch_size, seed=None):
        self.dataset = tensors[0]
        self.tensors = tensors
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed) if seed is not None else None

    def __iter__(self):
        ids = np.arange(len(self.dataset))
        if self.rng is not None:
            self.rng.shuffle(ids)
        for start in range(0, len(ids), self.batch_size):
            idx = torch.as_tensor(ids[start:start + self.batch_size], device=self.dataset.device)
            image, target, valid, weight = [v.index_select(0, idx) for v in self.tensors]
            if self.rng is not None:
                turns, flip = self.rng.integers(4), self.rng.integers(2)
                def transform(t):
                    t = torch.rot90(t, int(turns), (2, 3))
                    return t.flip(3) if flip else t
                image, target, valid = map(transform, (image, target, valid))
                image = image * self.rng.uniform(.85, 1.15) + self.rng.uniform(-.22, .22)
            yield image.contiguous(memory_format=torch.channels_last), target, valid, weight


def train(out, name, cfg, tensors, device):
    path = out / name
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    model = learning.ResNetUNet(learning.pretrained_path())
    groups = [{"params": model.encoder.parameters(),
               "lr": cfg["learning_rate"] * cfg["encoder_lr_scale"]},
              {"params": model.decoder.parameters()}, {"params": model.head.parameters()}]
    if name == "dino":
        model.context = DinoContext(DINO)
        groups.append({"params": model.context.projection.parameters()})
    model.to(device, memory_format=torch.channels_last)
    cfg = dict(cfg, architecture="resnet18_dinov2_small" if name == "dino" else "resnet18_unet")
    data.write_json(path / "config.json", cfg)
    optimizer = torch.optim.AdamW(groups, lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    criterion = learning.MaskedLoss(cfg).to(device)
    training = Batches(tensors["train"], cfg["batch_size"], cfg["seed"])
    validation = Batches(tensors["val"], cfg["batch_size"])
    best, epoch_best, history = float("inf"), 0, []
    start = perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        loss = learning.run_epoch(model, training, criterion, device, optimizer, scaler)
        val = learning.run_epoch(model, validation, criterion, device)
        history.append(dict(epoch=epoch, train_loss=loss, val_loss=val))
        if val < best:
            best, epoch_best = val, epoch
            learning.save_checkpoint(dict(model=model.state_dict(), config=cfg, epoch=epoch),
                                     path / "best.pt")
        data.write_json(path / "history.json", history)
        if epoch % 5 == 0 or epoch == 1:
            print(cfg["seed"], name, epoch, f"train={loss:.4f} val={val:.4f}", flush=True)
        if epoch - epoch_best >= cfg["patience"]:
            break
    elapsed = perf_counter() - start
    print(name, "best", epoch_best, best, "seconds", round(elapsed, 2), flush=True)
    data.write_json(path / "fit.json", dict(best_epoch=epoch_best, val_loss=best, seconds=elapsed))
    learning.plot_history(history, path / "loss.png", False)


def summarize(out, seeds):
    summary = {}
    for name in ("resnet", "dino"):
        runs = []
        for seed in seeds:
            path = out / str(seed) / name
            result = data.read_json(path / "test.json")["overall"]
            row = {key + "_f1": result["classes"][key]["f1"] for key in learning.CHANNELS}
            for key in ("corner_matches", "corner_missed", "corner_spurious",
                        "no_corner_images", "no_corner_false_positives", "latency_ms_median"):
                row[key] = result[key]
            runs.append(row)
        summary[name] = dict(by_seed=dict(zip(map(str, seeds), runs)),
                             mean={k: float(np.mean([v[k] for v in runs])) for k in runs[0]})
    data.write_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/compare_v7"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    split = checked_split(ROOT)
    print(torch.cuda.get_device_name(), {k: len(v) for k, v in split.items()})
    cfg = dict(learning.read_config(Path("configs/train_unet.yaml")), size=448,
               pretrained=True, imagenet_loaded=True)
    if not args.evaluate_only:
        for path, prefix in [(learning.pretrained_path(), "f37072fd"), (DINO, "04d27f3400d059fc")]:
            if not path or not hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix):
                raise ValueError(f"Missing or unexpected weights: {path}")
        tensors = {}
        for key in ("train", "val"):
            dataset = learning.TowelDataset(ROOT, split[key], cfg)
            batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
            tensors[key] = tuple(t.to(device) for t in batch)
    for seed in args.seeds:
        folder = args.out / str(seed)
        if args.evaluate_only:
            if data.read_json(folder / "split.json") != split:
                raise ValueError("Dataset split changed")
            continue
        folder.mkdir(parents=True, exist_ok=False)
        data.write_json(folder / "split.json", split)
        for name in ("resnet", "dino"):
            train(folder, name, dict(cfg, seed=seed), tensors, device)

    from docs.feature_eval import evaluate
    from docs.feature_gallery import gallery

    test = [dict(root=str(ROOT), sid=sid, source_version="v5") for sid in split["test"]]
    for seed in args.seeds:
        folder = args.out / str(seed)
        for name in ("resnet", "dino"):
            predictor = learning.Predictor(folder / name / "best.pt", "cuda")
            evaluate(predictor.model, test, folder, name, predictor.size)
            del predictor
        gallery(folder)
    summarize(args.out, args.seeds)


if __name__ == "__main__":
    main()
