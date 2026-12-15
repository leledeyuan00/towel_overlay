"""CUDA subprocess for the staged pipeline. Use pipeline.sh as the entry point."""

import sys
from pathlib import Path

import torch

from towel_features import data


def main(step, version):
    root = Path("outputs") / f"isaac_{version}"
    out = Path("runs") / version
    state = data.read_json(out / "pipeline.json")
    if state["step"] != step or state["status"] != "running" or not torch.cuda.is_available():
        raise RuntimeError("Expected an active pipeline stage and CUDA")
    if data.load_split(root / "dataset") != data.read_json(out / "split.json"):
        raise ValueError("Split changed since generation")
    if step == "train":
        from docs.pipeline_train import train

        target = out / "resnet"
        train(root, target, resume=target.exists(), **state["training"])
    elif step == "evaluate":
        from docs.pipeline_train import _fingerprint
        from docs.prelabel_compare import pipeline_evaluate

        cfg = data.read_json(out / "resnet/config.json")
        dataset = root / "dataset"
        if _fingerprint(dataset, data.load_split(dataset), data.metadata_index(dataset)) != cfg["dataset_sha256"]:
            raise ValueError("Dataset changed since training; do not reuse these labels for evaluation")
        result = pipeline_evaluate(root, out, version)
        for name, row in result["models"].items():
            print(name, {k: round(v["f1"], 4) for k, v in row["classes"].items()})
    else:
        raise ValueError(step)


if __name__ == "__main__":
    main(*sys.argv[1:])
