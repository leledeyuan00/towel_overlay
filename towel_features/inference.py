"""Python API, RGB overlay and file / USB inference."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .data import blend, colorize, files, read_json, read_rgb, sample_id, write_json
from .geometry import geometry, suppress_frame


class TowelFeatureExtractor:
    def __init__(
        self,
        checkpoint_path="checkpoints/best.pt",
        device=None,
        threshold=0.5,
        max_distance=None,
        offset_px=12,
        border_fraction=0.06,
    ):
        from .learning import Predictor

        self.predictor = Predictor(checkpoint_path, device=device)
        if not 0 < threshold < 1 or offset_px < 0:
            raise ValueError("Invalid threshold or offset")
        self.options = {"threshold": threshold, "max_distance": max_distance, "offset_px": offset_px}
        self.border_fraction = border_fraction

    def predict_batch(self, images):
        images = list(images)
        results = []
        for image, probs in zip(images, self.predictor.predict_batch(images)):
            clean = suppress_frame(probs, self.options["threshold"], self.border_fraction)
            masks = {k: np.uint8(v >= self.options["threshold"]) * 255 for k, v in clean.items()}
            result = dict(
                rgb=image.copy(), probabilities=probs, masks=masks, **geometry(clean, **self.options)
            )
            result["overlay"] = self.render_overlay(image, result)
            results.append(result)
        return results

    def predict(self, rgb_image):
        return self.predict_batch([rgb_image])[0]

    @staticmethod
    def render_overlay(
        rgb_image,
        result,
        alpha=0.4,
        show_outer_edge=True,
        show_inner_edge=True,
        show_corner=True,
        show_direction=True,
        show_polyline=True,
        show_grasps=True,
        colors=None,
        line_width=2,
        target_size=None,
        min_confidence=0.0,
    ):
        """target_size is (width,height). Widths are output pixels."""
        if not 0 <= alpha <= 1 or line_width < 1:
            raise ValueError("Invalid opacity or line width")
        colors = {
            "direction": (180, 30, 255),
            "grasps": (255, 0, 0),
            "polyline": (255, 214, 0),
            **(colors or {}),
        }
        h, w = rgb_image.shape[:2]
        size = target_size or (w, h)
        ratio = np.array(size) / [w, h]
        base = cv2.resize(rgb_image, size, interpolation=cv2.INTER_AREA)
        masks = {}
        visible = {"outer": show_outer_edge, "inner": show_inner_edge, "corner": show_corner}
        for key, m in result["masks"].items():
            mask = (
                np.where(result["probabilities"][key] >= min_confidence, m, 0)
                if visible[key]
                else np.zeros_like(m)
            )
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            if target_size and line_width > 1:
                mask = cv2.dilate(mask, np.ones((line_width, line_width), np.uint8))
            masks[key] = mask
        out = blend(base, colorize(masks, colors), alpha)

        def point(p):
            return tuple(np.rint(ratio * p).astype(int))

        for edge in result["edges"]:
            if edge["confidence"] < min_confidence:
                continue
            if show_polyline and show_outer_edge:
                pts = np.rint(ratio * edge["polyline"]).astype(np.int32)
                cv2.polylines(out, [pts], False, colors["polyline"], line_width, cv2.LINE_AA)
            n = edge["inward_direction"]
            if show_direction and n is not None and edge["direction_confidence"] >= min_confidence:
                p = point(edge["point"])
                d = np.asarray(n) * ratio
                end = np.rint(p + d / np.linalg.norm(d) * max(line_width * 5, min(size) * 0.036)).astype(
                    int
                )
                cv2.arrowedLine(
                    out, p, tuple(end), colors["direction"], line_width, cv2.LINE_AA, tipLength=0.3
                )
        if show_grasps:
            for grasp in result["grasps"]:
                if grasp["confidence"] >= min_confidence:
                    cv2.circle(
                        out, point(grasp["point"]), line_width * 3, colors["grasps"], -1, cv2.LINE_AA
                    )
        return out


def save_prediction(folder, result, label=None):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rgb, masks, probs = result["rgb"], result["masks"], result["probabilities"]
    prediction = colorize(masks)
    if label is None:
        label = np.zeros_like(rgb)
        cv2.putText(label, "No label", (10, rgb.shape[0] // 2), 0, 1, (200, 200, 200), 2)
    if label.shape != rgb.shape:
        raise ValueError("Label dimensions do not match RGB")
    comparison = np.hstack((rgb, label, prediction, result["overlay"]))
    for key, img in dict(
        **masks,
        original=rgb,
        prediction=prediction,
        overlay=result["overlay"],
        confidence=np.uint8(np.maximum.reduce(list(probs.values())) * 255),
        comparison=comparison,
    ).items():
        Image.fromarray(img).save(folder / (key + ".png"), compress_level=2)
    np.savez_compressed(folder / "probabilities.npz", **probs)
    write_json(folder / "geometry.json", {k: result[k] for k in ("edges", "corners", "grasps")})


def stream(model, source, output, show, limit):
    capture = cv2.VideoCapture(source)
    writer = None
    count = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {source}")
        while not limit or count < limit:
            ok, bgr = capture.read()
            if not ok:
                break
            result = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            frame = cv2.cvtColor(result["overlay"], cv2.COLOR_RGB2BGR)
            if output and writer is None:
                output.parent.mkdir(exist_ok=True, parents=True)
                writer = cv2.VideoWriter(
                    str(output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    capture.get(cv2.CAP_PROP_FPS) or 25,
                    frame.shape[1::-1],
                )
                if not writer.isOpened():
                    raise OSError(f"Cannot save {output}")
            if writer is not None:
                writer.write(frame)
            count += 1
            if show:
                cv2.imshow("Towel RGB - Q to quit", frame)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
        if not count:
            raise OSError("No video frames decoded")
        print(f"Processed {count} frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def _run(args):
    model = TowelFeatureExtractor(
        args.checkpoint,
        args.compute,
        args.threshold,
        args.max_distance,
        args.offset,
        args.border_fraction,
    )
    if args.camera:
        return stream(model, args.device, args.output, not args.headless, args.limit)
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    path = args.input
    if (
        path
        and path.is_file()
        and path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"}
    ):
        video = args.output / (path.stem + "_overlay.mp4")
        if video.resolve() == path.resolve():
            raise ValueError("Output path must differ from input")
        return stream(model, str(path), video, False, args.limit)
    if args.split:
        ids = read_json(args.root / "splits/split.json")[args.split]
        paths = [args.root / "images" / (sid + ".png") for sid in ids]
    else:
        paths = files(path)
    for i in range(0, len(paths), args.batch_size):
        batch = paths[i : i + args.batch_size]
        images = [read_rgb(p) for p in batch]
        for p, res in zip(batch, model.predict_batch(images)):
            label = args.root / "labeled" / (sample_id(res["rgb"]) + ".png")
            if not label.exists() and p.parent.resolve() == (args.root / "images").resolve():
                label = args.root / "labeled" / (p.stem + ".png")
            out = args.output / p.name
            save_prediction(out, res, read_rgb(label) if label.exists() else None)
            print(out, len(res["edges"]), "edges,", len(res["grasps"]), "candidates")


def add_commands(sub):
    for key in ("predict", "camera"):
        p = sub.add_parser(key)
        p.add_argument("--checkpoint", default="checkpoints/best.pt")
        p.add_argument("--compute", choices=("cpu", "cuda"))
        p.add_argument("--threshold", type=float, default=0.5)
        p.add_argument("--max-distance", type=float)
        p.add_argument("--offset", type=float, default=12)
        p.add_argument(
            "--border-fraction",
            type=float,
            default=0.06,
            help="Rim for crop-connected suppression, 0 disables",
        )
        p.add_argument("--limit", type=int, default=0, help="Maximum video frames (0 = all)")
        if key == "predict":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--input", type=Path)
            source.add_argument("--split", choices=("train", "val", "test"))
            p.add_argument("--output", type=Path, default=Path("outputs"))
            p.add_argument("--batch-size", type=int, default=2)
            p.add_argument("--root", type=Path, default=Path("datasets"))
        else:
            p.add_argument("--output", type=Path)
            p.add_argument("--device", type=int, default=0)
            p.add_argument("--headless", action="store_true")
        p.set_defaults(func=_run, camera=key == "camera")
