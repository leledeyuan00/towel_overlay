"""Offline scene planning and explicitly authorized OpenAI image edits."""

import base64
import hashlib
import io
import json
import os
import random
import sqlite3
import sys
import time
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from . import data

SCENES = {
    "flat": (10, "one mostly flat towel with slight ripples"),
    "crumpled": (25, "one loosely crumpled towel with irregular wrinkles"),
    "folded": (25, "one towel with deep uneven folds and self-occlusion"),
    "stack": (20, "two or three overlapping towels, randomly tossed together"),
    "pile": (20, "four to seven similar towels in a tangled pile with heavy occlusion"),
}


def _scenes(count, seed):
    """The first five cover all scenarios. Extending a plan preserves its prefix."""
    rng = random.Random(seed)
    for offset in range(0, count, 100):
        rest = [s for s, (n, _) in SCENES.items() for _ in range(n - 1)]
        rng.shuffle(rest)
        yield from (list(SCENES) + rest)[: count - offset]


def _prompt(scene, rng, instruction):
    surface = rng.choice(["a grey steel workbench", "an industrial conveyor belt", "a plastic feed bin"])
    light = rng.choice(["diffuse overhead", "diagonal window", "uneven cool factory", "warm side"])
    view = rng.choices(["overhead", "oblique high-angle", "close wrist-camera"], weights=[6, 3, 1])[0]
    preference = (
        f"Prioritize this scene adjustment: {instruction.strip()}. " if instruction.strip() else ""
    )
    return (
        "Create a new realistic single-frame RGB photograph using the reference towels' "
        "white looped terry texture, proportions, thickness, seams and hems. "
        f"Show {SCENES[scene][1]} on {surface}, {view} view, {light} lighting, "
        f"main towel rotated {rng.randrange(360)} degrees. Natural gravity and contact shadows. "
        f"{preference}No labels, diagrams, text, arrows, humans, or colored markings."
    )


def _references(reference):
    paths = data.files(reference)
    if not 1 <= len(paths) <= 16:
        raise ValueError("Choose 1 to 16 reference images")
    refs, images, ids = [], [], set()
    for path in paths:
        rgb = data.read_rgb(path)
        ids.add(data.sample_id(rgb))
        # Strip file metadata and avoid uploading file names or paths.
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        if len(encoded) > 20_971_520:
            raise ValueError(f"Reference too large for an image URL: {path.name}")
        images.append({"image_url": encoded})
        refs.append({"name": path.name, "sha256": hashlib.sha256(buffer.getvalue()).hexdigest()})
    return refs, images, ids


def _edit(images, record):
    payload = {k: record[k] for k in ("prompt", "model", "quality", "size")}
    payload.update(images=images, n=1, output_format="png")
    request = Request(
        "https://api.openai.com/v1/images/edits",
        json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    with urlopen(request, timeout=240) as response:
        result = json.load(response)
    return base64.b64decode(result["data"][0]["b64_json"], validate=True), result.get("usage")


def _reserve(output, record, max_calls, budget, cost):
    """Charge even failed or interrupted attempts against the folder's limits."""
    with closing(sqlite3.connect(output / "calls.sqlite3")) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS calls (ts DEFAULT CURRENT_TIMESTAMP, "
            "job TEXT, estimated_cost TEXT)"
        )
        db.execute("BEGIN IMMEDIATE")
        costs = [Decimal(row[0]) for row in db.execute("SELECT estimated_cost FROM calls")]
        if len(costs) >= max_calls or sum(costs) + cost > budget:
            raise RuntimeError("Output directory's cumulative call or estimated budget cap reached")
        db.execute("INSERT INTO calls (job, estimated_cost) VALUES (?, ?)", (record["job"], str(cost)))


def _fetch(output, record, images, seen, retries, max_calls, budget, cost):
    for attempt in range(retries + 1):
        _reserve(output, record, max_calls, budget, cost)
        try:
            raw, usage = _edit(images, record)
            with Image.open(io.BytesIO(raw)) as im:
                if im.format != "PNG" or im.size != (1024, 1024):
                    raise ValueError("Unexpected image format or resolution")
            sid = data.sample_id(data.read_rgb(io.BytesIO(raw)))
            if sid in seen:
                raise ValueError(f"Duplicate RGB {sid}")
            record.update(sample_id=sid, usage=usage)
            return raw
        except HTTPError as exc:
            if (exc.code not in (408, 429) and exc.code < 500) or attempt == retries:
                raise RuntimeError(f"Image API error HTTP {exc.code}") from None
        except (OSError, ValueError, KeyError, IndexError) as exc:
            if attempt == retries:
                raise RuntimeError(
                    f"Invalid or unavailable image response ({type(exc).__name__})"
                ) from None
        time.sleep(min(2**attempt, 20))


def generate(
    reference,
    count=5,
    *,
    root="datasets",
    output="pics/generated",
    seed=42,
    instruction="",
    model="gpt-image-2",
    quality="medium",
    dry_run=True,
    authorized=False,
    max_calls=1,
    budget=0.0,
    cost_per_call=0.0,
    retries=2,
    parent_sample_id=None,
):
    """Return a plan by default. Live mode saves RGB files and fresh pseudo-labels."""
    if count <= 0 or retries < 0:
        raise ValueError("Expected count > 0 and retries >= 0")
    output = Path(output)
    budget, cost = Decimal(str(budget)), Decimal(str(cost_per_call))
    if not dry_run:
        if not authorized:
            raise PermissionError("Confirm paid generation and uploading the selected images first")
        if not (cost.is_finite() and budget.is_finite() and 0 < cost <= budget and max_calls > 0):
            raise ValueError("Set positive finite cost_per_call, budget and max_calls")
        if parent_sample_id is not None:
            manifest = Path(root) / "splits/split.json"
            if not manifest.exists() or parent_sample_id not in data.read_json(manifest)["train"]:
                raise ValueError("Split the dataset and select a training image for AI augmentation")
            meta = data.read_json(Path(root) / "metadata" / (parent_sample_id + ".json"))
            if meta["review_status"] not in ("pending", "reviewed"):
                raise ValueError("Selected parent is no longer eligible for training")
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is required for live generation")

    refs, images, seen = _references(reference)
    records = []
    if not dry_run:
        output.mkdir(exist_ok=True, parents=True)
        for path in output.iterdir():
            if path.suffix.lower() in data.EXTENSIONS and path.is_file():
                seen.add(data.sample_id(data.read_rgb(path)))
        seen.update(data.list_ids(root))

    for i, scene in enumerate(_scenes(count, seed)):
        prompt = _prompt(scene, random.Random(f"{seed}/{i}"), instruction)
        record = {
            "index": i,
            "seed": seed,
            "scene": scene,
            "prompt": prompt,
            "references": refs,
            "model": model,
            "quality": quality,
            "size": "1024x1024",
            "parent_sample_id": parent_sample_id,
        }
        key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:20]
        path = output / f"generated_{key}.png"
        sidecar = path.with_suffix(".json")
        record.update(job=key, path=str(path), status="planned")
        records.append(record)
        if dry_run:
            continue
        if path.exists() or sidecar.exists():
            if not (path.is_file() and sidecar.is_file()):
                raise ValueError(f"Incomplete output pair for {key}, inspect before resuming")
            old = data.read_json(sidecar)
            if old.get("job") != key or old.get("sample_id") != data.sample_id(data.read_rgb(path)):
                raise ValueError(f"Inconsistent output pair for {key}, inspect before resuming")
            record.update(status="resumed", sample_id=old["sample_id"])
        else:
            raw = _fetch(output, record, images, seen, retries, max_calls, budget, cost)
            with path.open("xb") as image:
                image.write(raw)
            seen.add(record["sample_id"])
            record.update(status="generated")
            data.write_json(sidecar, record)
        # A resumed run can also recover from interruption during labeling.
        data.auto_label(root, path, parent_sample_id=parent_sample_id)
    return records


def ai_augment(root, sample_id, count=1, *, output="pics/augmented_ai", **kwargs):
    if sample_id not in data.list_ids(root):
        raise ValueError("Unknown parent_sample_id")
    return generate(
        Path(root) / "images" / (sample_id + ".png"),
        count,
        root=root,
        output=output,
        parent_sample_id=sample_id,
        **kwargs,
    )


def _run(args):
    kwargs = {
        key: getattr(args, key)
        for key in (
            "count",
            "output",
            "seed",
            "instruction",
            "model",
            "quality",
            "max_calls",
            "budget",
            "cost_per_call",
            "retries",
        )
    }
    kwargs.update(dry_run=not args.live, authorized=args.authorize_upload_and_cost)
    if args.reference is not None:
        records = generate(args.reference, root=args.root, **kwargs)
    else:
        records = ai_augment(args.root, args.sample_id, **kwargs)
    print(json.dumps(records, ensure_ascii=not sys.stdout.isatty(), indent=2))


def add_commands(subparsers):
    for name in ("generate", "ai-augment"):
        parser = subparsers.add_parser(name, help="Plan scenes or run authorized image edits")
        if name == "generate":
            parser.add_argument("--reference", default="pics/towel_tem")
        else:
            parser.add_argument("--sample-id", required=True)
            parser.set_defaults(reference=None)
        parser.add_argument("--root", default="datasets")
        parser.add_argument(
            "--output", default="pics/generated" if name == "generate" else "pics/augmented_ai"
        )
        parser.add_argument("--count", type=int, default=5 if name == "generate" else 1)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--instruction", default="")
        parser.add_argument("--model", default="gpt-image-2")
        parser.add_argument("--quality", choices=["low", "medium", "high"], default="medium")
        parser.add_argument("--retries", type=int, default=2)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="Offline plan (default)")
        mode.add_argument("--live", action="store_true")
        parser.add_argument("--authorize-upload-and-cost", action="store_true")
        parser.add_argument("--max-calls", type=int, default=1)
        parser.add_argument(
            "--budget", default="0", help="Cumulative estimated budget for output folder"
        )
        parser.add_argument("--cost-per-call", default="0", help="Estimated upper bound per attempt")
        parser.set_defaults(func=_run)
