"""Export the original NEDF3 RGB JPEGs, grouped by recording and camera."""

import argparse
import csv
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageOps


CAMERAS = ("global", "inhand_left", "inhand_right")
FIELDS = ("scene", "camera", "frame", "stamp_ns", "log_time_ns", "publish_time_ns",
          "sequence", "chunk", "topic", "width", "height", "path")


def read_scene(scene, *, root, out):
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    source = root / scene
    info = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    topics = {f"nmx/hal/camera/{key.lower()}/rgbd": name
              for key, name in info["camera_info"].items()}
    if sorted(topics.values()) != sorted(CAMERAS):
        raise ValueError(f"{scene}: unexpected camera mapping: {topics}")
    times = json.loads((source / "timestamps.json").read_text(encoding="utf-8"))
    data = source / "data"
    chunks = json.loads((data / "mcap_index.json").read_text(encoding="utf-8"))
    names = [entry["filename"] for entry in chunks]
    if sorted(names) != sorted(p.name for p in data.glob("*.mcap")):
        raise ValueError(f"{scene}: MCAP files do not match index")

    counts = Counter()
    rows = []
    for camera in CAMERAS:
        (out / scene / camera).mkdir(parents=True)
    for name in names:
        with (data / name).open("rb") as stream:
            reader = make_reader(stream, validate_crcs=True, decoder_factories=[DecoderFactory()])
            for _, channel, msg, packet in reader.iter_decoded_messages(topics=list(topics)):
                topic = channel.topic
                camera = topics[topic]
                index = counts[camera]
                if index >= len(times[topic]) or msg.log_time != times[topic][index]:
                    raise ValueError(f"{scene}/{name}: timestamp mismatch at {camera}/{index}")
                rgb = packet.rgb
                stamp = rgb.header.stamp
                rel = Path(scene) / camera / f"{index:06d}_{stamp}.jpg"
                if rgb.encoded_format.lower() not in ("jpg", "jpeg") or rgb.channels != 3:
                    raise ValueError(f"{rel}: expected RGB JPEG, got {rgb.encoded_format}")
                path = out / rel
                path.write_bytes(rgb.data)
                with Image.open(path) as image:
                    image.load()
                    if (image.format != "JPEG" or image.mode != "RGB"
                            or image.size != (rgb.cols, rgb.rows)):
                        raise ValueError(f"{rel}: inconsistent JPEG metadata")
                rows.append((scene, camera, index, stamp, msg.log_time, msg.publish_time,
                             msg.sequence, name, topic, rgb.cols, rgb.rows, rel.as_posix()))
                counts[camera] += 1
    for topic, camera in topics.items():
        if not counts[camera] or counts[camera] != len(times[topic]):
            raise ValueError(f"{scene}: incomplete frames for {camera}")
    return rows


def sample_scene(out, rows):
    # Wrist cameras are asynchronous. Match by capture time, not ordinal.
    by_camera = {c: [r for r in rows if r[1] == c] for c in CAMERAS}
    main = by_camera["global"]
    anchor = main[len(main) // 2][3]
    paths = []
    for camera, frames in by_camera.items():
        row = min(frames, key=lambda r: abs(r[3] - anchor))
        path = Path(row[-1])
        target = out / "samples" / camera / "_".join(path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / path, target)
        paths.append(target)
    return paths


def overview(out, samples):
    selected = samples[::max(1, len(samples) // 5)][:5]
    sheet = Image.new("RGB", (1080, 300 * len(selected)), "#182024")
    draw = ImageDraw.Draw(sheet)
    for i, (scene, paths) in enumerate(selected):
        for j, path in enumerate(paths):
            x, y = 360 * j, 300 * i
            draw.text((x + 8, y + 8), f"{scene}   {CAMERAS[j]}", fill="white")
            with Image.open(path) as image:
                sheet.paste(ImageOps.pad(image, (360, 270)), (x, y + 30))
    sheet.save(out / "overview.jpg", quality=92)


def export(root, out, workers=4):
    root, out = root.expanduser().resolve(), out.expanduser().resolve()
    if out == root or root in out.parents:
        raise ValueError("Choose a destination outside the source dataset")
    if out.exists():
        raise FileExistsError(out)
    scenes = (root / "selection.txt").read_text(encoding="utf-8").splitlines()
    available = {p.parent.relative_to(root).as_posix() for p in root.glob("*/*/metadata.json")}
    if not scenes or not set(scenes) <= available or len(set(scenes)) != len(scenes):
        raise ValueError("Invalid or duplicate scene in selection.txt")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=out.name + ".") as temp:
        stage = Path(temp)
        samples = []
        total = Counter()
        with (stage / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            task = partial(read_scene, root=root, out=stage)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for scene, rows in zip(scenes, pool.map(task, scenes)):
                    writer.writerows(rows)
                    samples.append((scene, sample_scene(stage, rows)))
                    total.update(r[1] for r in rows)
                    print(f"{len(samples)}/{len(scenes)} {scene}: {len(rows)} frames", flush=True)
        overview(stage, samples)
        stage.rename(out)
    print(f"{out}: {sum(total.values())} frames, {dict(total)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    export(args.input, args.out, args.workers)
