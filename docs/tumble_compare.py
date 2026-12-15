"""Build a review-only sheet without importing the reference as a sample."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from towel_features import data
from towel_features.report import font


def compare(root, reference, indices):
    frames = data.read_json(root / "audit.json")["frames"]
    items = [(reference, "REFERENCE   /   NON-CORNER")]
    for i in indices:
        row = frames[i]
        items.append((root / f"rgb/{i:03}.png",
                      f"{i:03}   /   {row['family'].upper()}   /   {row['ray_visible_corners']} TIPS"))
    page = Image.new("RGB", (1528, 1120), "#14191e")
    draw = ImageDraw.Draw(page)
    for j, (path, label) in enumerate(items):
        x, y = 20 + j % 3 * 500, 20 + j // 3 * 550
        with Image.open(path) as image:
            tile = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (488, 488),
                                    method=Image.Resampling.LANCZOS)
            page.paste(tile, (x + (488 - tile.width) // 2, y + (488 - tile.height) // 2))
        draw.text((x, y + 502), label, fill="#72ead5" if not j else "white", font=font(18, True))
    page.save(root / "reference.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v5"))
    parser.add_argument("--reference", type=Path, default=Path("pics/towel_tem/non-corner.jpg"))
    parser.add_argument("indices", nargs=5, type=int)
    args = parser.parse_args()
    compare(args.root, args.reference, args.indices)
