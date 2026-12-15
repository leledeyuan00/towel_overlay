"""RGB-only ResNet18 U-Net, masked training and resolution-preserving inference."""

import json
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from .data import load_sample, load_split, read_json, write_json

CHANNELS = ("outer", "inner", "corner")


def prepare(rgb, size):
    """Letterbox to size, returning the non-padding rectangle as y,x,h,w."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected HxWx3 uint8 RGB")
    height, width = rgb.shape[:2]
    scale = size / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    y, x = (size - h) // 2, (size - w) // 2
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), np.float32)
    canvas[y : y + h, x : x + w] = (resized.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [
        0.229,
        0.224,
        0.225,
    ]
    return torch.from_numpy(canvas.transpose(2, 0, 1)), (y, x, h, w)


class TowelDataset(Dataset):
    def __init__(self, root, ids, config, *, cache=True):
        self.root, self.ids, self.config = root, ids, config
        # Eight fp32 planes per sample including the base array of the mask view.
        capacity = 768 * 1024**2 // (config["size"] ** 2 * 8 * 4)
        self._read = lru_cache(maxsize=capacity)(self._load) if cache else self._load

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self._read(index)

    def _load(self, index):
        rgb, masks, _, meta = load_sample(self.root, self.ids[index])
        cfg = self.config
        size = cfg["size"]
        image, (y, x, h, w) = prepare(rgb, size)
        target = np.zeros((4, size, size), np.float32)
        target[3] = 1  # ignore padding
        for c, key in enumerate((*CHANNELS, "ignore")):
            target[c, y : y + h, x : x + w] = (
                cv2.resize(masks[key], (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            )
        if meta["review_status"] not in ("pending", "reviewed"):
            raise ValueError(f"Invalid review status for {self.ids[index]}, rebuild split")
        weight = (
            cfg["source_weight"].get(meta["source"], 1) * cfg["review_weight"][meta["review_status"]]
        )
        return image, torch.from_numpy(target[:3]), torch.from_numpy(1 - target[3:]), float(weight)


class DecoderBlock(nn.Sequential):
    def __init__(self, n_in, n_out):
        super().__init__(
            nn.Conv2d(n_in, n_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, n_out),
            nn.SiLU(),
            nn.Conv2d(n_out, n_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, n_out),
            nn.SiLU(),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return super().forward(torch.cat([x, skip], dim=1))


def pretrained_path():
    name = ResNet18_Weights.DEFAULT.url.split("/")[-1]
    for folder in (Path(".cache/torch/hub"), Path(torch.hub.get_dir())):
        path = folder / "checkpoints" / name
        if path.is_file():
            return path
    return None


class ResNetUNet(nn.Module):
    def __init__(self, weights=None, context=None):
        super().__init__()
        net = resnet18(weights=None)
        if weights:
            net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.encoder = nn.ModuleList(
            [
                nn.Sequential(net.conv1, net.bn1, net.relu),
                nn.Sequential(net.maxpool, net.layer1),
                net.layer2,
                net.layer3,
                net.layer4,
            ]
        )
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(512 + 256, 128),
                DecoderBlock(128 + 128, 64),
                DecoderBlock(64 + 64, 48),
                DecoderBlock(48 + 64, 32),
            ]
        )
        self.head = nn.Conv2d(32, len(CHANNELS), 1)
        self.context = context

    def forward(self, image):
        x, skips = image, []
        for i, stage in enumerate(self.encoder):
            x = stage(x)
            if i == 3 and self.context is not None:
                x = x + self.context(image, x.shape[-2:])
            skips.append(x)
        for block, skip in zip(self.decoder, skips[-2::-1]):
            x = block(x, skip)
        return F.interpolate(self.head(x), image.shape[-2:], mode="bilinear", align_corners=False)


class MaskedLoss(nn.Module):
    """Reduce over valid pixels per sample, then apply class and sample weights."""

    def __init__(self, config):
        super().__init__()
        self.register_buffer(
            "positive", torch.tensor(config["pos_weight"], dtype=torch.float32)[:, None, None]
        )
        cls = torch.tensor(config["class_weight"], dtype=torch.float32)
        self.register_buffer("classes", cls / cls.sum())

    def forward(self, logits, target, valid, weight):
        logits = logits.float()
        axes = (-2, -1)
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.positive, reduction="none"
        )
        bce = (bce * valid).sum(axes) / valid.sum(axes).clamp_min(1)
        prob = logits.sigmoid()
        inter = (prob * target * valid).sum(axes)
        dice = 1 - (2 * inter + 1) / (((prob + target) * valid).sum(axes) + 1)
        return (((bce + dice) * self.classes).sum(1) * weight.float()).mean()


def device_for(device):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    return dev


class Predictor:
    def __init__(self, checkpoint_path, device=None):
        self.device = device_for(device)
        checkpoint = load_checkpoint(checkpoint_path)
        self.size = checkpoint["config"]["size"]
        self.model = ResNetUNet()
        if checkpoint["config"].get("architecture") == "resnet18_dinov2_small":
            from .dino import DinoContext

            self.model.context = DinoContext()
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_batch(self, images):
        if not images:
            return []
        inputs, boxes = zip(*(prepare(rgb, self.size) for rgb in images))
        batch = torch.stack(inputs).to(self.device)
        pred = self.model(batch).sigmoid().cpu().numpy()
        output = []
        for rgb, (y, x, h, w), probs in zip(images, boxes, pred):
            output.append(
                {
                    key: cv2.resize(p[y : y + h, x : x + w], rgb.shape[1::-1])
                    for key, p in zip(CHANNELS, probs)
                }
            )
        return output


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    # Keep encoder running statistics stable on very small batches.
    model.encoder.eval()
    total = 0.0
    with torch.set_grad_enabled(training):
        for image, target, valid, weight in loader:
            image, target, valid, weight = (v.to(device) for v in (image, target, valid, weight))
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=training and scaler.is_enabled()):
                logits = model(image)
            loss = criterion(logits, target, valid, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(image)
    return total / len(loader.dataset)


def plot_history(history, path, overfit):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.2, 4.2), tight_layout=True)
    ax = fig.subplots()
    epochs = [row["epoch"] for row in history]
    for key, name in [
        ("train_loss", "train"),
        ("val_loss", "train (eval mode)" if overfit else "validation"),
    ]:
        ax.plot(epochs, [row[key] for row in history], label=name, marker=".")
    ax.set(
        xlabel="Epoch",
        ylabel="Weighted BCE + Dice",
        title="Overfit check" if overfit else "ResNet18 U-Net",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(path, dpi=140)


def read_config(path):
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return read_json(path)


def save_checkpoint(state, path):
    # PyTorch 1.13's restricted unpickler cannot decode Python float scalars.
    # Keep model/optimizer tensors in PyTorch and all hyperparameters in JSON.
    meta = state.copy()
    data = {"model": meta.pop("model")}
    if "optimizer" in meta:
        optimizer = meta.pop("optimizer")
        data["optimizer_state"] = optimizer["state"]
        data["cpu_rng"] = meta.pop("cpu_rng")
        meta["param_groups"] = optimizer["param_groups"]
    data["metadata_json"] = json.dumps(meta, allow_nan=False)
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def load_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "metadata_json" in data:
        data.update(json.loads(data.pop("metadata_json")))
        if "optimizer_state" in data:
            data["optimizer"] = {
                "state": data.pop("optimizer_state"),
                "param_groups": data.pop("param_groups"),
            }
    return data


def train(args):
    resume = load_checkpoint(args.resume) if args.resume else None
    cfg = resume["config"] if resume else read_config(args.config)
    for key in ("epochs", "size", "batch_size", "overfit"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    overfit = cfg.get("overfit", 0)
    if cfg["size"] < 32 or min(cfg["epochs"], cfg["batch_size"]) < 1 or overfit < 0:
        raise ValueError("Expected size >= 32, positive batch/epoch count and overfit >= 0")
    run, checkpoints = Path("runs"), Path("checkpoints")
    if overfit:
        run, checkpoints = run / "overfit", checkpoints / "overfit"
    for path in (run, checkpoints):
        path.mkdir(parents=True, exist_ok=True)
    split = load_split(args.root)
    train_ids = split["train"][: overfit or None]
    val_ids = train_ids if overfit else split["val"]
    if not train_ids or not val_ids:
        raise ValueError("Train and validation splits must be nonempty")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device_for(args.device)
    weights = pretrained_path() if cfg["pretrained"] else None
    if cfg["pretrained"] is True and weights is None and not resume:
        raise FileNotFoundError("Missing cached ResNet18 ImageNet weights")
    model = ResNetUNet(None if resume else weights).to(device)
    cfg.setdefault("imagenet_loaded", weights is not None)
    print(
        f"device={device} ImageNet={cfg['imagenet_loaded']} size={cfg['size']} "
        f"train={len(train_ids)} validation={len(val_ids)} overfit={overfit}",
        flush=True,
    )
    write_json(run / "config.json", cfg)
    write_json(run / "split.json", {"train": train_ids, "val": val_ids, "test": split.get("test", [])})
    train_loader = DataLoader(TowelDataset(args.root, train_ids, cfg), cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TowelDataset(args.root, val_ids, cfg), cfg["batch_size"])
    lr = cfg["learning_rate"]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr * cfg["encoder_lr_scale"]},
            {"params": model.decoder.parameters()},
            {"params": model.head.parameters()},
        ],
        lr=lr,
    )
    enabled = cfg["amp"] and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=enabled)
    criterion = MaskedLoss(cfg).to(device)
    history, best, best_epoch = [], float("inf"), 0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if resume["scaler"] and enabled:
            scaler.load_state_dict(resume["scaler"])
        history, best, best_epoch = resume["history"], resume["best"], resume["best_epoch"]
        torch.set_rng_state(resume["cpu_rng"])
        del resume
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        loss = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val = run_epoch(model, val_loader, criterion, device)
        print(f"epoch={epoch} train_loss={loss:.6f} val_loss={val:.6f}", flush=True)
        history.append({"epoch": epoch, "train_loss": loss, "val_loss": val})
        working = {"model": model.state_dict(), "config": cfg, "epoch": epoch}
        if val < best:
            best, best_epoch = val, epoch
            save_checkpoint(working, checkpoints / "best.pt")
        save_checkpoint(
            dict(
                **working,
                optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(),
                best=best,
                best_epoch=best_epoch,
                history=history,
                cpu_rng=torch.get_rng_state(),
            ),
            checkpoints / "last.pt",
        )
        write_json(run / "history.json", history)
        if not overfit and cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
            break
    plot_history(history, run / "loss.png", overfit)
    print(f"best epoch={best_epoch} loss={best:.6f} checkpoint={checkpoints / 'best.pt'}")


def evaluate(args):
    from .metrics import evaluate_checkpoint

    evaluate_checkpoint(args)


def add_commands(subparsers):
    parser = subparsers.add_parser("train", help="Train ResNet18 U-Net")
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--config", type=Path, default=Path("configs/train_unet.json"))
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--overfit", type=int, help="Train and validate on first N training samples")
    parser.add_argument("--resume", type=Path, help="Resume from last.pt, --epochs sets total epochs")
    parser.set_defaults(func=train)
    parser = subparsers.add_parser("evaluate", help="Evaluate at original image resolution")
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--device")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("runs/test.json"))
    parser.set_defaults(func=evaluate)
