"""Paired V5 crops and procedural field-style RGB synthesis."""

import cv2
import numpy as np


def _surface(h, w, rng):
    # Paint worn laminate and sparse, clustered abrasion rather than iid speckles.
    level = rng.uniform(162, 219)
    field = np.full((h, w), level, np.float32)
    for _ in range(rng.integers(2, 8)):
        x, y = rng.uniform([0, 0], [w, h])
        for _ in range(rng.integers(16, 95)):
            a, b = np.round(rng.normal([x, y], [12, 15])).astype(int)
            cv2.line(field, (a, b), (a + int(rng.integers(1, 9)), b + int(rng.integers(-2, 4))),
                     float(level - rng.uniform(15, 115)), int(rng.integers(1, 4)))
    for _ in range(rng.integers(3, 15)):
        x, y = rng.integers([0, 0], [w, h])
        cv2.line(field, (x, y), (x + int(rng.integers(-95, 95)), y + int(rng.integers(-45, 45))),
                 float(level + rng.uniform(-36, 12)), 1)
    if rng.random() < .32:
        y = int(rng.choice([rng.uniform(.03, .22), rng.uniform(.78, .97)]) * h)
        cv2.line(field, (0, y), (w, y + int(rng.integers(-50, 51))),
                 float(rng.uniform(45, 148)), int(rng.integers(2, 14)))
    return field


def _camera(values, rng):
    h, w = values.shape[:2]
    y, x = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
    light = 1 + x * rng.uniform(-.12, .12) + y * rng.uniform(-.18, .18)
    light -= rng.uniform(0., .08) * (x**2 + y**2)
    light *= 1 - rng.uniform(.0, .22) * np.clip(
        (x + y * rng.uniform(-2, 2) + rng.uniform(-1, 1)) * rng.uniform(1., 6.), 0, 1)
    values *= light.astype(np.float32)[:, :, None]
    values += rng.uniform(-8, 9)
    values = cv2.GaussianBlur(values, (5, 5), rng.uniform(.35, 1.38))
    values += rng.normal(0, rng.uniform(.6, 5.), values.shape).astype(np.float32)
    rgb = np.clip(values, 0, 255).astype(np.uint8)
    if rng.random() < .7:
        encoded = cv2.imencode(".jpg", rgb[..., ::-1],
                               [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(54, 96))])[1]
        rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.ascontiguousarray(rgb)


def variant(rgb, masks, foreground, seed, size=448, replace=True):
    """Return an RGB photo, three independent masks and a shared valid plane."""
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    if rgb.shape != (h, w, 3) or foreground.shape != (h, w) or not foreground.any():
        raise ValueError("Wrong RGB or foreground dimensions")
    height = round(size * rng.choice([.68, .72, .75, .75, .8, .9, 1.]))
    scale = rng.uniform(.84, 1.48) * size / max(h, w)
    angle = rng.uniform(-180., 180.) if replace else int(rng.integers(4)) * 90
    mat = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, scale)
    mat[:, 2] += [(size-w)/2, (height-h)/2] + rng.uniform(-.115, .115, 2) * size

    def warp(a, method=cv2.INTER_NEAREST, border=0):
        return cv2.warpAffine(a, mat, (size, height), flags=method, borderValue=border)

    layers = np.stack([warp(masks[k]) for k in ("outer", "inner", "corner")], axis=-1)
    valid = 255 - warp(masks["ignore"], border=0 if replace else 255)
    if replace:
        # Premultiply before resampling to avoid halos from the old belt.
        alpha = (foreground > 0).astype(np.float32)
        a = warp(alpha, cv2.INTER_LINEAR)
        fabric = warp(rgb.astype(np.float32) * alpha[..., None], cv2.INTER_LINEAR)
        gray = cv2.cvtColor(fabric, cv2.COLOR_RGB2GRAY)
        gray = (gray - 189 * a) * rng.uniform(.85, 1.48) + a * rng.uniform(173, 213)
        surface = _surface(height, size, rng)
        for blur, offset, strength in ((4., 3., .35), (19., 14., .19)):
            shift = np.float32([[1, 0, rng.uniform(-offset, offset)], [0, 1, offset]])
            shadow = cv2.warpAffine(a, shift, (size, height))
            surface *= 1 - cv2.GaussianBlur(shadow, (0, 0), blur) * rng.uniform(.4, 1.) * strength
        warmth = rng.uniform(-3, 13)
        image = (gray + (1 - a) * surface)[..., None] + np.float32([warmth, 0, -warmth])
        image += a[..., None] * rng.uniform(-3, 3, 3).astype(np.float32)
    else:
        image = cv2.warpAffine(rgb, mat, (size, height), borderMode=cv2.BORDER_REPLICATE)
        image = image.astype(np.float32)
    return _camera(image, rng), layers, valid
