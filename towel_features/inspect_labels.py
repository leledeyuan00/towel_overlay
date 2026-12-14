"""Contact sheets for reviewing alignment without opening every sample."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from .data import metadata_index


def contact_sheet(root, dest, source="synthetic", columns=5, rows=4, size=256):
    samples = sorted(
        (meta["filename"], sid, meta["review_status"])
        for sid, meta in metadata_index(root).items()
        if meta["source"] == source
    )
    dest.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(samples), columns * rows):
        sheet = Image.new("RGB", (columns * size, rows * (size + 18)), (24, 30, 39))
        draw = ImageDraw.Draw(sheet)
        for i, (name, sid, status) in enumerate(samples[start : start + columns * rows]):
            im = Image.open(root / "overlays" / (sid + ".png"))
            im.thumbnail((size, size))
            x, y = i % columns * size, i // columns * (size + 18)
            sheet.paste(im, (x, y))
            short = name.encode("ascii", "replace").decode()
            draw.text(
                (x + 2, y + size + 2),
                short + "  " + status,
                fill="white" if status == "pending" else "orange",
            )
        sheet.save(dest / f"{source}_{start + 1:03d}.jpg", quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path("datasets"), type=Path)
    parser.add_argument("--dest", default=Path("runs/review"), type=Path)
    parser.add_argument("--source", default="synthetic")
    args = parser.parse_args()
    contact_sheet(args.root, args.dest, args.source)
