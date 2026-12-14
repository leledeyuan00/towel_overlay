"""Visible hem proposals. Every result is a pending, editable pseudo-label."""

import cv2
import numpy as np


def propose(rgb):
    h, w = rgb.shape[:2]
    size = min(h, w)
    band = max(2, round(0.016 * size))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smoothed = cv2.GaussianBlur(gray, (9, 9), 0)
    threshold, mask = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    shapes = []
    if threshold < 70 or np.mean(mask > 0) > 0.94:
        return {"shapes": []}, "low_contrast"
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        if cv2.contourArea(c) < 0.035 * w * h:
            continue
        pts = cv2.approxPolyDP(c, size * 0.005, True)[:, 0].astype(float)
        if len(pts) < 3:
            continue
        if cv2.contourArea(c, oriented=True) < 0:
            pts = pts[::-1]
        # Reject crop boundaries, short noisy fragments and low-contrast transitions.
        valid = []
        for a, b in zip(pts, np.roll(pts, -1, axis=0)):
            length = np.linalg.norm(b - a)
            normal = (b - a)[::-1] * [-1, 1] / max(length, 1)
            samples = a + (b - a) * np.array([[0.2], [0.5], [0.8]])

            def brightness(locations):
                x, y = locations.round().astype(int).T
                return smoothed[y.clip(0, h - 1), x.clip(0, w - 1)].astype(float)

            contrast = brightness(samples + normal * band) - brightness(samples - normal * band)
            interior = np.all((samples > 2) & (samples < [w - 3, h - 3]))
            keep = interior and length > 0.042 * size and np.median(contrast) > 38
            valid.append(keep)
            if keep:
                shapes.append(
                    {
                        "type": "edge",
                        "side": 1,
                        "outer_width": band,
                        "inner_width": band,
                        "points": [a.tolist(), b.tolist()],
                    }
                )
            else:
                shapes.append(
                    {
                        "type": "brush",
                        "layer": "ignore",
                        "radius": 2 * band,
                        "points": [a.tolist(), b.tolist()],
                    }
                )
        for i, p in enumerate(pts):
            u, v = pts[i - 1] - p, pts[(i + 1) % len(pts)] - p
            if (
                valid[i - 1]
                and valid[i]
                and np.cross(v, u) > 0
                and abs(u @ v) < 0.55 * np.linalg.norm(u) * np.linalg.norm(v)
            ):
                shapes.append({"type": "corner", "radius": 2 * band, "points": [p.tolist()]})
    return {"shapes": shapes}, "contour_pseudo"
