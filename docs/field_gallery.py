"""Compare baseline and field-augmented models on matching RGB previews."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from docs.feature_gallery import GROUPS, _overlay
from towel_features import data
from towel_features.report import font


def _sheet(old, new, group):
    names = sorted(p.name for p in old.iterdir() if p.is_dir())
    if names != sorted(p.name for p in new.iterdir() if p.is_dir()) or len(names) < 6:
        raise ValueError(f"{group}: expected at least six matching sample directories")
    names = [names[round(i)] for i in np.linspace(0, len(names) - 1, 6)]
    columns = [("Original RGB", old, "rgb.png")]
    if group == "test":
        columns.append(("Simulated labels", old, "truth.png"))
    columns.extend([("V5 baseline", old, "resnet.png"),
                    ("V5 + field augmentation", new, "resnet.png")])
    tile, gap, margin, header, caption = 440, 12, 24, 96, 36
    width = 2 * margin + len(columns) * (tile + gap) - gap
    heights = []
    for sid in names:
        with Image.open(old / sid / "rgb.png") as image:
            heights.append(min(500, round(tile * image.height / image.width)))
    page = Image.new("RGB", (width, header + sum(heights) + caption * len(names)), "#111b23")
    draw = ImageDraw.Draw(page)
    draw.text((margin, 16), GROUPS[group], font=font(23, True), fill="#80e4d1")
    for i, layer in enumerate(data.LAYERS[:3]):
        x = width - margin - (3 - i) * 106
        draw.rectangle((x, 23, x + 14, 37), fill=data.COLORS[layer])
        draw.text((x + 22, 19), layer.capitalize(), font=font(17), fill="#d1e1ee")
    for col, (title, _, _) in enumerate(columns):
        draw.text((margin + col * (tile + gap), 56), title, font=font(20, True), fill="white")

    y = header
    for sid, height in zip(names, heights):
        rgb = data.read_rgb(old / sid / "rgb.png")
        if not np.array_equal(rgb, data.read_rgb(new / sid / "rgb.png")):
            raise ValueError(f"{group}/{sid}: different RGB inputs")
        if group == "test":
            with Image.open(old / sid / "truth.png") as a, Image.open(new / sid / "truth.png") as b:
                if not np.array_equal(a, b):
                    raise ValueError(f"{group}/{sid}: different simulated labels")
        for col, (_, root, filename) in enumerate(columns):
            pixels = _overlay(rgb, root / sid / filename) if col else rgb
            image = ImageOps.contain(Image.fromarray(pixels), (tile, height), Image.Resampling.LANCZOS)
            x = margin + col * (tile + gap) + (tile - image.width) // 2
            page.paste(image, (x, y + (height - image.height) // 2))
        draw.text((margin, y + height + 6), sid, font=font(16), fill="#bed0dd")
        y += height + caption
    return names, page


def gallery(old, new, out):
    sheets = {group: _sheet(Path(old) / group, Path(new) / group, group)
              for group in ("real", "test")}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for group, (_, page) in sheets.items():
        page.save(out / f"{group}.jpg", quality=95, subsampling=0)
    return {group: names for group, (names, _) in sheets.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("runs/compare_v7/43/previews"))
    parser.add_argument("--new", type=Path, default=Path("runs/field_v8/43/previews"))
    parser.add_argument("--out", type=Path, default=Path("runs/field_v8"))
    args = parser.parse_args()
    print(gallery(args.old, args.new, args.out))
