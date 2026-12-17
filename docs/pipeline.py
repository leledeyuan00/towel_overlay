"""Run one stage at a time on the local Linux workstation."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

from towel_features import data


PY = ".venv/bin/python"
USD = ".cache/usd/bin/python"
RTX = ".cache/isaac62/bin/python"
CUDA = ".cache/isaac51/bin/python"
WARP = ".cache/isaac51/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64"
STEPS = ("physics", "export", "render", "audit", "train", "evaluate")
LAYERED_STEPS = ("audit", "train", "evaluate")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "generate", "train", "evaluate", "status", "resume"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        if name != "doctor":
            cmd.add_argument("--version", required=True, help="New run name, e.g. v10_smoke")
        if name in ("generate", "doctor"):
            cmd.add_argument("--count", type=int, default=10000 if name == "doctor" else None,
                             required=name == "generate", help="Number of independent poses")
        if name == "generate":
            cmd.add_argument("--seed", type=int, default=10231)
            cmd.add_argument("--scene", choices=("plush", "layered"), default="plush")
        if name == "resume":
            cmd.add_argument("--workers", type=int, help="Only when resuming training, e.g. 0")
        if name == "train":
            cmd.add_argument("--epochs", type=int, default=50, help="Maximum epochs, early stop enabled")
            cmd.add_argument("--batch-size", type=int, default=14)
            cmd.add_argument("--workers", type=int, default=4)
            cmd.add_argument("--seed", type=int, default=43)
    args = parser.parse_args(argv)
    if hasattr(args, "version") and not re.fullmatch(r"v[1-9][0-9]{1,4}(?:_[a-z0-9_-]{1,40})?", args.version):
        parser.error("Use a version such as v10 or v10_smoke; V9 and older names are reserved")
    if hasattr(args, "count") and args.count < 10:
        parser.error("Use at least 10 poses for three nonempty partitions")
    if getattr(args, "seed", 0) < 0 or (getattr(args, "workers", None) or 0) < 0 or (args.command == "train" and (
            min(args.epochs, args.batch_size) < 1 or args.workers < 0)):
        parser.error("Invalid seed, epochs, batch size or workers")
    return args


def environment(python, warp=False):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if warp:
        env.update(PYTHONPATH=WARP)
    if python == CUDA:
        env.update(PYTHONPATH=".cache/dino/deps", OMP_NUM_THREADS="4")
    if python == USD:
        env.update(PXR_WORK_THREAD_LIMIT="4")
    return env


def doctor(count):
    for name in (PY, USD, RTX, CUDA, WARP, "outputs/mesh_v2_rerun/atlas.png",
                 "outputs/mesh_v2_rerun/mesh_config.json", "docs/towel_rtx.kit",
                 "checkpoints/best.pt", "runs/prelabel_v9/resnet/best.pt"):
        if not Path(name).exists():
            raise FileNotFoundError(f"Missing local prerequisite: {name}")
    free = shutil.disk_usage(".").free / 2**30
    reserve = 2 + count * .003
    print(f"Storage: {free:.1f} GiB free; estimated minimum {reserve:.1f} GiB")
    if free < reserve:
        raise OSError("Insufficient free disk space")
    probes = [
        (PY, "import importlib.util as u; assert u.find_spec('warp'); from towel_features import plush"),
        (USD, "from docs.plush_export import Usd; print('USD', Usd.GetVersion())"),
        (RTX, "from importlib.metadata import version; print('Isaac Sim', version('isaacsim'))"),
        (CUDA, "from docs import pipeline_train, prelabel_compare; import torch; "
         "from towel_features import learning; assert learning.pretrained_path(), 'Missing ImageNet weights'; "
         "print(torch.cuda.get_device_name(0), 'torch', torch.__version__, "
         "'free GiB', round(torch.cuda.mem_get_info()[0]/2**30, 2))"),
    ]
    for python, code in probes:
        subprocess.run([python, "-c", code], env=environment(python, python == PY), check=True)
    if sum(m["source"] == "real" for m in data.metadata_index(Path("datasets")).values()) < 6:
        raise ValueError("Need six development photos in datasets for evaluation")
    print("OK doctor")


def command(step, root, state):
    common = ["--root", str(root), "--count", str(state["count"])]
    if step == "audit" and state.get("scene") == "layered":
        return [PY, "-u", "-m", "docs.layered", *common, "--seed", str(state["seed"])]
    if step == "physics":
        return [PY, "-u", "-m", "docs.plush_sim", *common, "--seed", str(state["seed"])]
    if step == "export":
        return [USD, "-u", "-m", "docs.plush_export", *common]
    if step == "render":
        return [RTX, "-u", "-m", "docs.isaac_render", *common]
    if step == "audit":
        return [PY, "-u", "-m", "docs.plush_audit", *common, "--version", state["version"], "--staged"]
    return [CUDA, "-u", "-m", "docs.pipeline_compute", step, state["version"]]


def launch(step, root, out, state, lock):
    args = command(step, root, state)
    env = environment(args[0], step == "physics")
    log = out / f"{step}.log"
    print(f"START {step}: {log}")
    with log.open("a", encoding="utf8") as stream:
        print(" ".join(args), file=stream, flush=True)
        with subprocess.Popen(args, env=env, pass_fds=(lock.fileno(),), text=True, errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                if step != "render" or line.startswith(("Captured", "Validated")):
                    print(line, end="")
        if child.returncode:
            raise RuntimeError(f"{step} exited {child.returncode}; see {log}")


def verify(step, root, out, state):
    n = state["count"]
    if step == "physics" and len(list((root / "physics").glob("*.npz"))) != n:
        raise ValueError("Incomplete physics output")
    if step == "export" and len(data.read_json(root / "scenes.json")) != n:
        raise ValueError("Incomplete scene manifest")
    if step == "render" and len(list((root / "captures").glob("*.json"))) != n:
        raise ValueError("Incomplete captures")
    if step == "audit":
        summary = data.read_json(root / "audit.json")["summary"]
        split = data.load_split(root / "dataset")
        if (summary["count"] != n or summary["splits"] != {k: len(v) for k, v in split.items()}
                or sum(map(len, split.values())) != n or not all(split.values())):
            raise ValueError("Audit/split mismatch")
        data.write_json(out / "split.json", split)
        print("SPLIT", summary["splits"])
    if step == "train":
        for name in ("best.pt", "last.pt", "loss.png", "fit.json"):
            if not (out / "resnet" / name).is_file():
                raise FileNotFoundError(name)
        state["best_sha256"] = hashlib.sha256((out / "resnet/best.pt").read_bytes()).hexdigest()
        print("FIT", data.read_json(out / "resnet/fit.json"))
    if step == "evaluate":
        result = data.read_json(out / "eval/comparison.json")
        if result["count"] != len(data.read_json(out / "split.json")["test"]) or result["real_scored"]:
            raise ValueError("Incorrect evaluation split or real scoring")
        print("REPORT", out / "eval/comparison.json")


def show(state, root, out):
    version = state["version"]
    print(f"{version}: {state['status']} {state['step']}, target={state['count']}, done={state['done']}")
    if state["status"] != "complete":
        print("Log:", out / (state["step"] + ".log"))
        folders = ([("records", "*.json")] if state.get("scene") == "layered"
                   else [("physics", "*.npz"), ("captures", "*.json")])
        for folder, pattern in folders:
            print(folder, len(list((root / folder).glob(pattern))))
        if state["step"] == "train" and (out / "resnet/history.json").exists():
            print("Complete epochs:", len(data.read_json(out / "resnet/history.json")))
        print("If stopped: ./pipeline.sh resume --version", version)
    elif state["step"] == "audit":
        print("Next: ./pipeline.sh train --version", version)
    elif state["step"] == "train":
        print("Next: ./pipeline.sh evaluate --version", version)
    else:
        print("Complete:", out / "eval")


def run(args, lock=None):
    if args.command == "doctor":
        return doctor(args.count)
    root = Path("outputs") / f"isaac_{args.version}"
    out = Path("runs") / args.version
    manifest = out / "pipeline.json"
    if args.command == "generate":
        if root.exists() or out.exists():
            raise FileExistsError("Version already exists; use status/resume or choose a fresh version")
        if args.scene == "plush":
            require_eula()
        doctor(args.count)
        out.mkdir(parents=True)
        root.mkdir(parents=True)
        state = dict(version=args.version, count=args.count, seed=args.seed, scene=args.scene, done=[], seconds={})
        steps = LAYERED_STEPS[:1] if args.scene == "layered" else STEPS[:4]
    else:
        state = data.read_json(manifest)
        route = LAYERED_STEPS if state.get("scene") == "layered" else STEPS
        if state["version"] != args.version or state["done"] != list(route[:len(state["done"])]):
            raise ValueError("Inconsistent pipeline state")
        if args.command == "status":
            return show(state, root, out)
        if args.command == "resume":
            if state["status"] == "complete":
                return show(state, root, out)
            i = len(state["done"])
            steps = route[i:max(route.index("train"), i+1)]
            if "render" in steps:
                require_eula()
            if args.workers is not None:
                if steps[0] != "train":
                    raise ValueError("--workers applies only to interrupted training")
                state["training"]["workers"] = args.workers
        else:
            if state["status"] != "complete" or state["done"] != list(route[:route.index(args.command)]):
                raise ValueError("Unexpected stage; check status before continuing")
            steps = [args.command]
            if args.command == "train":
                if (out / "resnet").exists():
                    raise FileExistsError("Unexpected model directory; refusing to replace")
                state["training"] = dict(epochs=args.epochs, batch_size=args.batch_size,
                                         workers=args.workers, seed=args.seed)
            elif (out / "eval").exists():
                raise FileExistsError("Unexpected evaluation directory; refusing to replace")
    for step in steps:
        state.update(step=step, status="running")
        data.write_json(manifest, state)
        start = monotonic()
        try:
            if step == "evaluate" and state.get("best_sha256") != hashlib.sha256(
                    (out / "resnet/best.pt").read_bytes()).hexdigest():
                raise ValueError("Best checkpoint changed since training")
            # Audit publishes the dataset last, so a crash after its rename needs no re-import.
            if not (step == "audit" and (root / "dataset").exists() and args.command == "resume"):
                launch(step, root, out, state, lock)
            verify(step, root, out, state)
        except (Exception, KeyboardInterrupt):
            state["status"] = "interrupted"
            data.write_json(manifest, state)
            print("Stopped. After checking the log: ./pipeline.sh resume --version", args.version)
            raise
        state["seconds"][step] = round(monotonic() - start, 2)
        state["done"].append(step)
        state["status"] = "complete" if step == steps[-1] else "running"
        data.write_json(manifest, state)
        print(f"OK {step}: {state['seconds'][step]}s")
    show(state, root, out)


def require_eula():
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise ValueError("Set OMNI_KIT_ACCEPT_EULA=YES only after accepting the NVIDIA EULA")


def main():
    import fcntl

    args = parse_args()
    try:
        if args.command in ("doctor", "status"):
            return run(args)
        Path("runs").mkdir(exist_ok=True)
        with Path("runs/.pipeline.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit("Another pipeline job is active; use status")
            run(args, lock)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
