"""Project command line."""

import argparse
import os
import platform
import sys
from pathlib import Path

from . import augmentation, data, inference, mesh_dataset


def doctor(args):
    import torch
    import torchvision

    print(platform.platform(), sys.version, sys.executable)
    print(
        "NumPy",
        data.np.__version__,
        "OpenCV",
        data.cv2.__version__,
        "torch",
        torch.__version__,
        "torchvision",
        torchvision.__version__,
    )
    print("CUDA runtime", torch.version.cuda, "available", torch.cuda.is_available())
    if torch.cuda.is_available():
        info = torch.cuda.get_device_properties(0)
        print(info.name, round(info.total_memory / 1024**3, 2), "GiB")
    print("OPENAI_API_KEY configured:", bool(os.getenv("OPENAI_API_KEY")))
    print("References:", len(list(Path("pics/towel_tem").glob("*"))))
    print("Samples:", len(data.list_ids(args.root)))


def label(args):
    predictor = None
    seeds = data.read_json(args.annotations) if args.annotations else {}
    if args.checkpoint:
        from .learning import Predictor

        predictor = Predictor(args.checkpoint)
    for path in data.files(args.input):
        if predictor:
            sid = data.import_image(args.root, path)
            meta = data.read_json(args.root / "metadata" / (sid + ".json"))
            if meta["review_status"] == "unlabeled":
                data.prelabel(args.root, sid, predictor)
        else:
            sid = data.auto_label(args.root, path, seeds=seeds)
        print(path.name, sid, data.read_json(args.root / "metadata" / (sid + ".json"))["review_status"])


def main():
    parser = argparse.ArgumentParser(prog="python -m towel_features")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [
        ("doctor", doctor),
        ("auto-label", label),
        ("validate-dataset", lambda a: print(data.validate(a.root), "samples validated")),
        (
            "split",
            lambda a: print(
                {k: len(v) for k, v in data.split(a.root, a.seed, a.reviewed_only, a.source).items()}
            ),
        ),
    ]:
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path("datasets"))
        p.set_defaults(func=func)
        if name == "auto-label":
            p.add_argument("--input", type=Path, required=True)
            method = p.add_mutually_exclusive_group()
            method.add_argument("--checkpoint", type=Path)
            method.add_argument(
                "--annotations",
                type=Path,
                help="Use supplied traces by RGB hash before contour fallback",
            )
        elif name == "split":
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--source", choices=("synthetic", "real", "simulation"))
            p.add_argument("--reviewed-only", action="store_true")
    augmentation.add_commands(sub)
    inference.add_commands(sub)
    mesh_dataset.add_commands(sub)
    # Defer heavy frameworks to the selected command.
    if sys.argv[1:2] and sys.argv[1] in {"train", "evaluate"}:
        from . import learning

        learning.add_commands(sub)
    else:
        sub.add_parser("train", help="Train RGB segmentation model")
        sub.add_parser("evaluate", help="Test on held out images")
    if sys.argv[1:2] == ["annotate"]:
        from . import gui

        gui.add_commands(sub)
    else:
        sub.add_parser("annotate", help="Local annotation editor")
    if sys.argv[1:2] == ["annotate-web"]:
        from . import web

        web.add_commands(sub)
    else:
        sub.add_parser("annotate-web", help="Browser annotation editor")
    if sys.argv[1:2] and sys.argv[1] in {"generate", "ai-augment"}:
        from . import generation

        generation.add_commands(sub)
    else:
        sub.add_parser("generate", help="Plan or generate synthetic RGB")
        sub.add_parser("ai-augment", help="AI edit followed by new labels")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
