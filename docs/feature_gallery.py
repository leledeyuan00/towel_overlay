"""Compare RGB feature predictions with optional simulated annotations."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from towel_features import data
from towel_features.report import font


GROUPS = {"test": "SIMULATED TEST SET", "real": "REAL PHOTOS", "piles": "TOWEL PILES"}


def _overlay(rgb, path):
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.shape != rgb.shape or not np.all((mask == 0) | (mask == 255)):
        raise ValueError(f"Expected three aligned binary masks (0/255): {path}")
    layers = {name: mask[:, :, i] for i, name in enumerate(data.LAYERS[:3])}
    return data.blend(rgb, data.colorize(layers), alpha=0.7)


def _sheet(root, group):
    folder = root / "previews" / group
    samples = sorted(p for p in folder.iterdir() if p.is_dir())
    if not samples:
        raise ValueError(f"No preview samples in {folder}")
    if len(samples) > 6:
        samples = [samples[round(i)] for i in np.linspace(0, len(samples) - 1, 6)]
    columns = {"rgb": "Original RGB"}
    if group == "test":
        columns["truth"] = "Simulated labels"
    columns["resnet"] = "ResNet18 U-Net"
    if any((sample / "dino.png").exists() for sample in samples):
        columns["dino"] = "+ DINOv2-S"

    margin, tile, gap, header, caption = 28, 576, 12, 108, 44
    width = margin * 2 + tile * len(columns) + gap * (len(columns) - 1)
    heights = []
    for sample in samples:
        with Image.open(sample / "rgb.png") as image:
            heights.append(min(648, round(tile * image.height / image.width)))
    page = Image.new("RGB", (width, header + sum(heights) + len(samples) * caption), "#111b23")
    draw = ImageDraw.Draw(page)
    draw.text((margin, 20), GROUPS[group], font=font(25, True), fill="#80e4d1")
    for i, layer in enumerate(data.LAYERS[:3]):
        x = width - margin - (3 - i) * 118
        draw.rectangle((x, 28, x + 15, 43), fill=data.COLORS[layer])
        draw.text((x + 23, 23), layer.capitalize(), font=font(19), fill="#d1e1ee")
    for col, title in enumerate(columns.values()):
        draw.text((margin + col * (tile + gap), 65), title, font=font(22, True), fill="white")

    y = header
    for sample, height in zip(samples, heights):
        rgb = data.read_rgb(sample / "rgb.png")
        for col, key in enumerate(columns):
            array = rgb if key == "rgb" else _overlay(rgb, sample / f"{key}.png")
            frame = ImageOps.contain(Image.fromarray(array), (tile, height), Image.Resampling.LANCZOS)
            x = margin + col * (tile + gap) + (tile - frame.width) // 2
            page.paste(frame, (x, y + (height - frame.height) // 2))
        draw.text((margin, y + height + 8), sample.name, font=font(17), fill="#bed0dd")
        y += height + caption
    page.save(root / f"{group}.jpg", quality=95, subsampling=0)
    return [sample.name for sample in samples]


def gallery(root):
    return {group: _sheet(Path(root), group) for group in GROUPS
            if group == "test" or (Path(root) / "previews" / group).is_dir()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/compare_v7/42"))
    print(gallery(parser.parse_args().root))
