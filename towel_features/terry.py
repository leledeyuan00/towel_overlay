"""Extract a material-space albedo atlas from the local reference photographs."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .data import read_rgb


def _details(gray):
    # Remove lighting and normalize local contrast before re-lighting the cloth.
    fine = gray - cv2.GaussianBlur(gray, (0, 0), 6)
    energy = cv2.GaussianBlur(fine * fine, (0, 0), 12)
    return np.clip(fine / np.sqrt(energy + 2), -3, 3)


def _hem(field, rib, width):
    # Mirror the photographed ribbing along the hem and add a recessed stitch.
    n = field.shape[1]
    strip = cv2.resize(rib, (rib.shape[1], width))
    strip = cv2.copyMakeBorder(strip, 0, 0, 0, n - strip.shape[1], cv2.BORDER_REFLECT)
    across = np.arange(width + 5, dtype=np.float32)[:, None] + 0.5 - width
    stitch = 18 + 5 * np.cos(np.arange(n) * (2 * np.pi / 6.5))
    for edge in (field, field[::-1, ::-1]):
        edge[:width] = 4 + 7 * strip
        edge[:len(across)] -= stitch * np.exp(-0.5 * (across / 1.3) ** 2)


def build_texture(reference: Path):
    """Return RGB albedo (v down, u right) and JSON-safe crop provenance."""
    sources = []

    def photo(name, size, crops):
        path = Path(reference) / name
        image = read_rgb(path)
        if image.shape[:2] != size[::-1]:
            raise ValueError(f"{name}: expected {size} for calibrated texture crops")
        sources.append(dict(name=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            size=list(size), crops_xyxy=crops))
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return {key: _details(gray[y:y1, x:x1]) for key, (x, y, x1, y1) in crops.items()}

    flat = photo("Weixin Image_20261214154541_39_140.jpg", (1414, 960),
                 {"body": [137, 85, 1227, 865]})
    close = photo("20261213-221050.jpg", (1440, 1080),
                  {"loops": [480, 250, 965, 605], "rib": [843, 148, 989, 169]})

    # Blend sharper loop detail into the unduplicated weave from the flat shot.
    w, h = 1120, 800
    field = 6 * cv2.resize(flat["body"], (w, h))
    rng = np.random.default_rng(39)
    loops = close["loops"]
    window = cv2.createHanningWindow((256, 256), cv2.CV_32F)
    detail = np.zeros((h + 128 + 256, w + 128 + 256), np.float32)
    for y in range(0, h + 128, 128):
        for x in range(0, w + 128, 128):
            i, j = rng.integers(0, np.array(loops.shape) - 255)
            detail[y:y + 256, x:x + 256] += loops[i:i + 256, j:j + 256] * window
    field += 9 * detail[128:128 + h, 128:128 + w]
    _hem(field, close["rib"], 10)
    _hem(field.T, close["rib"], 20)
    atlas = np.clip(field[..., None] + [226, 223, 218], 0, 255).astype(np.uint8)

    corners = [[107, 26], [1300, 48], [1326, 930], [37, 916]]
    lengths = np.linalg.norm(np.diff(corners + corners[:1], axis=0), axis=1)
    return atlas, {
        "sources": sources,
        "flat_corners_xy": corners,
        "projected_aspect_ratio": float(lengths[::2].sum() / lengths[1::2].sum()),
        "assumed_size_m": [0.56, 0.40],
        "assumed_hem_m": {"long": 0.005, "short": 0.010},
        "method": "local contrast, blended loop patches, rib strips, synthetic stitch",
        "patch_seed": 39,
        "atlas_size": [w, h],
        "atlas_rgb_sha256": hashlib.sha256(atlas.tobytes()).hexdigest(),
    }
