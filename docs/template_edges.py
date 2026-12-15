"""Evaluate flat-template hem matching without feeding UV to the predictor."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from towel_features import cloth, cloth_render, data, geometry
from towel_features.hem_match import classify_edges, flat_template
from towel_features.learning import Predictor
from towel_features.report import font


PHOTOS = Path("pics/towel_tem")
REFERENCE = PHOTOS / "Weixin Image_20261214154541_39_140.jpg"
COLORS = {"long": (0, 146, 111), "short": (237, 79, 36), "unknown": (87, 93, 113)}


def uv_reference(root, meta, masks):
    """Only for scoring V5. Code 0 means no visible outer material at this pixel."""
    camera = meta["simulation"]["camera"]
    with np.load(root / meta["mesh"]) as mesh:
        xyz, = mesh["xyz"]
    _, faces, uv, topo = cloth.canonical()
    surface = cloth_render.rasterize(cloth_render.project(xyz, camera), faces, camera["size"])
    xy = surface.interpolate(faces, uv)
    d = np.minimum(xy, 1 - xy) * [topo["length"], topo["width"]]
    answer = np.zeros_like(masks["outer"])
    answer.flat[surface.pixel] = np.where(d[:, 1] <= d[:, 0], 1, 2)
    answer[(masks["outer"] == 0) | (masks["ignore"] > 0)] = 0
    return answer


def evaluate(edges, answer):
    """Score each fragment once; unmatched assigned fragments count as wrong."""
    c = Counter(total=len(edges))
    lines = {key: np.zeros_like(answer, np.uint8) for key in ("long", "short")}
    for edge in edges:
        pts = np.array(edge["polyline"])
        s = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
        x, y = [np.rint(np.interp(np.linspace(0, s[-1], 25), s, a)).astype(int) for a in pts.T]
        truth = answer[y.clip(0, answer.shape[0] - 1), x.clip(0, answer.shape[1] - 1)]
        label = "unmatched"
        for code, key in enumerate(("long", "short"), 1):
            if (truth == code).sum() >= 18:
                label = key
        choice = edge["edge_type"]
        c[label + "_" + choice] += 1
        if choice != "unknown":
            c["assigned"] += 1
            c["correct"] += int(choice == label)
            cv2.polylines(lines[choice], [np.rint(pts).astype(np.int32)], False, 1)
    # A separate fixed-radius measure includes missing and unclassified edges.
    # Overlaps with both answers do not count as correct.
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    nearby = cv2.dilate(lines["long"], disk) + 2 * cv2.dilate(lines["short"], disk)
    c["visible_px"] = np.count_nonzero(answer)
    c["correct_px_6"] = np.count_nonzero((answer > 0) & (answer == nearby))
    return c


def summarize(c):
    return dict(c, coverage=c["assigned"] / max(1, c["total"]),
                unknown=c["total"] - c["assigned"],
                correct_coverage_6px=c["correct_px_6"] / c["visible_px"] if c["visible_px"] else None,
                accuracy=c["correct"] / c["assigned"] if c["assigned"] else None)


def overlay(rgb, edges):
    shown = rgb.copy()
    for edge in sorted(edges, key=lambda e: e["edge_type"] != "unknown"):
        line = np.rint(edge["polyline"]).astype(np.int32)
        cv2.polylines(shown, [line], False, COLORS[edge["edge_type"]], 5, cv2.LINE_AA)
    return shown


def sheet(rows, labels, target):
    page = Image.new("RGB", (360 * len(labels), 68 + 300 * len(rows)), "#151e2a")
    draw = ImageDraw.Draw(page)
    for i, label in enumerate(labels):
        draw.text((10 + 360 * i, 38), label, fill="white", font=font(17))
    for i, (key, color) in enumerate(COLORS.items()):
        x = i * 152 + 12
        draw.rectangle((x, 12, x + 32, 24), fill=color)
        draw.text((x + 40, 7), key.upper(), fill="white", font=font(16, True))
    for i, (name, images) in enumerate(rows):
        y = 68 + 300 * i
        for j, image in enumerate(images):
            thumb = ImageOps.contain(Image.fromarray(image), (354, 270))
            page.paste(thumb, (360 * j + (360 - thumb.width) // 2, y))
        draw.text((12, y + 271), name, fill="white", font=font(14))
    page.save(target, quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--corners", type=float, nargs=8)
    parser.add_argument("--checkpoint", type=Path, default="runs/field_v8/43/resnet/best.pt")
    parser.add_argument("--root", type=Path, default="outputs/isaac_v5/dataset")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, default="outputs/template_edges")
    args = parser.parse_args()
    if args.reference != REFERENCE and not args.corners:
        parser.error("Specify --corners x0 y0 ... x3 y3 for a new template")
    targets = data.files(args.input) if args.input else sorted(PHOTOS.glob("Weixin Image*.jpg"))
    targets = [p for p in targets if p.resolve() != args.reference.resolve()]
    if args.input and not targets:
        parser.error("Provide at least one target distinct from the template")
    out = args.out
    if out.resolve().is_relative_to(Path("pics").resolve()) or any(
            p.resolve().parent == out.resolve() for p in [*targets, args.reference]):
        parser.error("Choose an output directory separate from the original photos")
    corners = np.array(args.corners or [107, 26, 1300, 48, 1326, 930, 37, 916]).reshape(4, 2)
    reference = data.read_rgb(args.reference)
    template = flat_template(reference, corners, args.reference.stem)
    template.full_front = args.reference.name
    model = Predictor(args.checkpoint, "cpu")
    out.mkdir(exist_ok=True, parents=True)
    data.write_json(out / "template.json", asdict(template))
    perimeter = [dict(polyline=[pt, corners[(i + 1) % 4]],
                      edge_type="short" if i % 2 else "long") for i, pt in enumerate(corners)]
    preview = Image.fromarray(overlay(reference, perimeter))
    draw = ImageDraw.Draw(preview)
    for i, pt in enumerate(corners):
        draw.text(tuple(pt), str(i), anchor="mm", fill="white", stroke_width=2,
                  stroke_fill="black", font=font(26, True))
    preview.save(out / "flat.jpg", quality=95)
    print("Hem ratios", template.topology["hem_ratios"])

    def predict(rgb):
        probs, = model.predict_batch([rgb])
        return classify_edges(rgb, geometry.suppress_frame(probs), template)

    rows, photos = [], {}
    for i, path in enumerate(targets):
        rgb = data.read_rgb(path)
        edges = predict(rgb)
        data.write_json(out / "photos" / f"{path.name}.json", edges)
        result = overlay(rgb, edges)
        Image.fromarray(result).save(out / "photos" / f"{path.name}.png")
        photos[path.name] = dict(Counter(e["edge_type"] for e in edges))
        if i < 12:
            rows.append((path.name, [rgb, result]))
    if rows:
        sheet(rows, ["RGB", "Stage 1 + flat template"], out / "real.jpg")
    counts = Counter()
    for by_type in photos.values():
        counts.update(by_type)
    total = sum(counts.values())
    assigned = counts["long"] + counts["short"]
    real = dict(counts, total=total, assigned=assigned, coverage=assigned / total if total else None)
    print("Photos", real)
    data.write_json(out / "real.json", dict(summary=real, frames=photos,
                    checkpoint=str(args.checkpoint), reference=str(args.reference)))
    if args.input:
        return

    sums = {"known_bands": Counter(), "predicted": Counter()}
    rows, stats = [], {}
    for sid in data.load_split(args.root)[args.split]:
        rgb, masks, _, meta = data.load_sample(args.root, sid)
        predicted = predict(rgb)
        # Oracle localization is evaluated separately; neither pipeline sees material IDs.
        known = classify_edges(rgb, {k: masks[k].astype(np.float32) / 255
                                      for k in ("outer", "inner", "corner")}, template)
        answer = uv_reference(args.root, meta, masks)
        target = rgb.copy()
        for code, key in enumerate(("long", "short"), 1):
            target[answer == code] = COLORS[key]
        stats[sid] = {}
        for key, edges in (("known_bands", known), ("predicted", predicted)):
            counts = evaluate(edges, answer)
            sums[key].update(counts)
            stats[sid][key] = summarize(counts)
            data.write_json(out / key / f"{sid}.json", edges)
        if len(rows) < 5:
            rows.append((sid, [target, overlay(rgb, known), overlay(rgb, predicted)]))
    sheet(rows, ["Visible UV (scoring only)", "Known bands + template", "Predicted bands + template"],
          out / f"{args.split}.jpg")
    summary = {k: summarize(v) for k, v in sums.items()}
    print(summary)
    data.write_json(out / f"{args.split}.json", dict(summary=summary, frames=stats, real=photos,
                    checkpoint=str(args.checkpoint), reference=str(args.reference)))


if __name__ == "__main__":
    main()
