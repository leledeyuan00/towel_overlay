"""Batch-streamed V9-compatible training with epoch-level recovery."""

import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from docs.prelabel_v9 import check_sources as check_plush
from towel_features import data, field, learning


def check_sources(index, split, audit):
    if audit.get("kind") == "layered":
        from docs.layered import check_dataset
        check_dataset(index, split, audit)
    else:
        check_plush(index, split, audit)


def _foreground(root, meta):
    return root / (meta.get("instance_id") or meta["simulation"]["instance_map"])


def _fingerprint(root, split, index):
    """Bind a run to actual RGB, masks, foregrounds and label provenance."""
    digest = hashlib.sha256()

    def add(path):
        digest.update(hashlib.sha256(path.read_bytes()).digest())

    add(root.parent / "audit.json")
    add(root / "splits/split.json")
    for part, ids in split.items():
        for sid in ids:
            add(root / f"metadata/{sid}.json")
            add(root / f"annotations/{sid}.json")
            add(root / f"images/{sid}.png")
            for key in data.LAYERS:
                add(root / f"masks/{key}/{sid}.png")
            if part == "train":
                add(_foreground(root, index[sid]))
    return digest.hexdigest()


class _Variants(Dataset):
    """Generate the first V9 derivative once per training source, on demand."""

    def __init__(self, root, ids, cfg, cache):
        self.root, self.ids, self.cfg, self.cache = root, ids, cfg, cache
        cache.mkdir(exist_ok=True)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        path = self.cache / f"{sid}.npz"
        size = self.cfg["size"]
        if path.exists():
            with np.load(path, allow_pickle=False) as item:
                rgb, target, valid = item["rgb"], item["target"], item["valid"]
                status = str(item["status"])
        else:
            rgb, masks, _, meta = data.load_sample(self.root, sid)
            ref = _foreground(self.root, meta)
            foreground = cv2.imread(str(ref), cv2.IMREAD_GRAYSCALE)
            if foreground is None:
                raise FileNotFoundError(ref)
            seed = int(hashlib.sha256(f"field:8:{sid}:0".encode()).hexdigest()[:8], 16)
            rgb, target, valid = field.variant(rgb, masks, foreground, seed, size=size, replace=True)
            status = meta["review_status"]
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, rgb=rgb, target=target, valid=valid, status=status)
            temp.replace(path)
        image, (y, x, h, w) = learning.prepare(rgb, size)
        labels = torch.zeros(3, size, size)
        known = torch.zeros(1, size, size)
        labels[:, y:y+h, x:x+w] = torch.from_numpy(target.transpose(2, 0, 1)) > 0
        known[0, y:y+h, x:x+w] = torch.from_numpy(valid) > 0
        weight = self.cfg["source_weight"]["augmented"] * self.cfg["review_weight"][status]
        return image, labels, known, float(weight)


class _Batches:
    """Keep the V9 random order and batch transforms independent of worker timing."""

    def __init__(self, root, ids, cfg, workers, device, cache=None):
        self.dataset = learning.TowelDataset(root, ids, cfg, cache=False)
        self.rng = None
        if cache is not None:
            # Composites already have a complete background, including empty
            # negatives. Replacing it would erase the intended distractors.
            if cfg.get("variant") != "layered":
                self.dataset = ConcatDataset([self.dataset, _Variants(root, ids, cfg, cache)])
            self.rng = np.random.default_rng(cfg["seed"])
        self.device = device
        self.order = np.arange(len(self.dataset))
        self.loader = DataLoader(
            self.dataset, batch_size=cfg["batch_size"], sampler=self.order, num_workers=workers,
            pin_memory=device.type == "cuda", persistent_workers=workers > 0,
            generator=torch.Generator().manual_seed(cfg["seed"]),
            **({"prefetch_factor": 1} if workers else {}),
        )

    def __iter__(self):
        if self.rng is not None:
            self.order[:] = self.rng.permutation(len(self.dataset))
        for batch in self.loader:
            image, target, valid, weight = (
                tensor.to(self.device, dtype=torch.float32, non_blocking=True) for tensor in batch
            )
            if self.rng is not None:
                turns, flip = int(self.rng.integers(4)), self.rng.integers(2)

                def transform(t):
                    t = torch.rot90(t, turns, (2, 3))
                    return t.flip(3) if flip else t

                image, target, valid = map(transform, (image, target, valid))
                image = image * self.rng.uniform(.85, 1.15) + self.rng.uniform(-.22, .22)
            yield image.contiguous(memory_format=torch.channels_last), target, valid, weight


def _check_config(saved, cfg):
    if dict(saved, epochs=cfg["epochs"], workers=cfg["workers"]) != cfg or saved["epochs"] > cfg["epochs"]:
        raise ValueError("Training data/configuration changed or epoch limit decreased")


def _open_run(out, cfg, resume):
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
        return None
    if not out.exists() or not any(out.iterdir()):
        out.mkdir(parents=True, exist_ok=True)
        return None
    _check_config(data.read_json(out / "config.json"), cfg)
    if not (out / "last.pt").exists():
        # The first epoch may have been interrupted before the atomic rename.
        if any(p.name not in {"config.json", "field", "last.tmp"} for p in out.iterdir()):
            raise ValueError("Missing last.pt in a nonempty run")
        return None
    state = learning.load_checkpoint(out / "last.pt")
    _check_config(state["config"], cfg)
    if state["epoch"] != len(state["history"]):
        raise ValueError("Inconsistent training history")
    best_epoch = 0
    if (out / "best.pt").exists():
        best = learning.load_checkpoint(out / "best.pt")
        _check_config(best["config"], cfg)
        best_epoch = best["epoch"]
    if best_epoch != state["best_epoch"]:
        # last.pt is the commit point; a crash may precede the best.pt update.
        if state["epoch"] != state["best_epoch"] or best_epoch > state["best_epoch"]:
            raise ValueError("Mismatched best checkpoint")
        learning.save_checkpoint({k: state[k] for k in ("model", "config", "epoch")}, out / "best.pt")
    return state


def train(root: Path, out: Path, *, epochs: int, batch_size: int, workers: int,
          seed: int, resume: bool) -> None:
    if min(epochs, batch_size) <= 0 or min(seed, workers) < 0:
        raise ValueError("Expected positive epochs/batch size and nonnegative workers/seed")
    if not resume and out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    dataset = root / "dataset"
    split, index = data.load_split(dataset), data.metadata_index(dataset)
    audit = data.read_json(root / "audit.json")
    check_sources(index, split, audit)
    layered = audit.get("kind") == "layered"
    device = learning.device_for(None)
    cfg = dict(learning.read_config(Path("configs/train_unet.yaml")), architecture="resnet18_unet",
               size=448, epochs=epochs, batch_size=batch_size, workers=workers, seed=seed,
               pretrained=True, imagenet_loaded=True, variant="field:8:0", device=device.type,
               dataset_sha256=_fingerprint(dataset, split, index))
    if layered:
        initial = Path("runs/prelabel_v9/resnet/best.pt")
        cfg.update(variant="layered", learning_rate=.00015, patience=4, initial=str(initial),
                   initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest())
    del index, audit
    state = _open_run(out, cfg, resume)
    weights = None if state else learning.pretrained_path()
    if state is None and weights is None:
        raise FileNotFoundError("Missing cached ResNet18 ImageNet weights")
    data.write_json(out / "config.json", cfg)
    torch.manual_seed(seed)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    model = learning.ResNetUNet(weights).to(device, memory_format=torch.channels_last)
    if layered and state is None:
        model.load_state_dict(learning.load_checkpoint(initial)["model"])
        print("Fine-tuning V9:", cfg["initial_sha256"], flush=True)
    lr = cfg["learning_rate"]
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": lr * cfg["encoder_lr_scale"]},
        {"params": model.decoder.parameters()}, {"params": model.head.parameters()},
    ], lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu and cfg["amp"])
    criterion = learning.MaskedLoss(cfg).to(device)
    training = _Batches(dataset, split["train"], cfg, workers, device, out / "field")
    validation = _Batches(dataset, split["val"], cfg, workers, device)
    history = []
    fit = dict(best_epoch=0, val_loss=float("inf"), seconds=0., peak_allocated_bytes=0,
               peak_reserved_bytes=0, train_samples=len(training.dataset), val_samples=len(validation.dataset))
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        training.rng.bit_generator.state = state["batch_rng"]
        torch.set_rng_state(state["cpu_rng"])
        if gpu:
            torch.cuda.set_rng_state(torch.tensor(state["cuda_rng"], dtype=torch.uint8))
        history, fit = state["history"], state["fit"]
        del state
    for epoch in range(len(history) + 1, epochs + 1):
        if cfg["patience"] and len(history) - fit["best_epoch"] >= cfg["patience"]:
            break
        start = perf_counter()
        loss = learning.run_epoch(model, training, criterion, device, optimizer, scaler)
        val = learning.run_epoch(model, validation, criterion, device)
        history.append(dict(epoch=epoch, train_loss=loss, val_loss=val))
        if val < fit["val_loss"]:
            fit.update(best_epoch=epoch, val_loss=val)
        fit["seconds"] += perf_counter() - start
        if gpu:
            fit["peak_allocated_bytes"] = max(fit["peak_allocated_bytes"], torch.cuda.max_memory_allocated())
            fit["peak_reserved_bytes"] = max(fit["peak_reserved_bytes"], torch.cuda.max_memory_reserved())
        working = dict(model=model.state_dict(), config=cfg, epoch=epoch)
        learning.save_checkpoint(dict(
            **working, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history,
            best_epoch=fit["best_epoch"], best=fit["val_loss"], fit=fit, cpu_rng=torch.get_rng_state(),
            batch_rng=training.rng.bit_generator.state, cuda_rng=torch.cuda.get_rng_state().tolist() if gpu else None,
        ), out / "last.pt")
        if epoch == fit["best_epoch"]:
            learning.save_checkpoint(working, out / "best.pt")
        data.write_json(out / "history.json", history)
        data.write_json(out / "fit.json", fit)
        print(f"epoch={epoch} train={loss:.6f} val={val:.6f} best={fit['best_epoch']}", flush=True)
    data.write_json(out / "history.json", history)
    data.write_json(out / "fit.json", fit)
    learning.plot_history(history, out / "loss.png", False)
