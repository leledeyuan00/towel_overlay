"""Generate isolated, replayable RGB datasets and audit their visible material labels."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import cloth, cloth_render as render, data, pseudo, simulation, terry
from .report import font


def _check_labels(masks, stats, kind):
    visible = [c for c in stats["corners"].values() if c["visible"]]
    if not visible or any(c["pixels"] < 4 for c in visible):
        return False
    if cv2.connectedComponents(masks["corner"])[0] - 1 != len(visible):
        return False
    if kind == "partial_fold" and not stats["overlap_px"]:
        return False
    return all(masks[key].any() for key in ("outer", "inner"))


def _render_labels(xyz, faces, uv, topology, camera):
    screen = render.project(xyz, camera)
    size = camera["size"]
    surface = render.rasterize(screen, faces, size)
    material = surface.interpolate(faces, uv)
    masks, stats = render.label_surface(surface, material, screen, faces, topology, size)
    return screen, surface, material, masks, stats


def _scene(root, atlas, config, index):
    rest, faces, uv, topology = cloth.canonical()
    rng = np.random.default_rng([config["seed"], index])
    kind = cloth.KINDS[index % len(cloth.KINDS)]
    xyz, deformation = cloth.deform(rest, uv, kind, rng)
    quality = cloth.check_mesh(xyz, faces, rest)
    for attempt in range(32):
        camera = render.make_camera(xyz, config["size"], rng)
        _, surface, material, masks, stats = _render_labels(xyz, faces, uv, topology, camera)
        if _check_labels(masks, stats, kind):
            break
    else:
        raise ValueError(f"Cannot resolve projected corners in scene {index}")
    light_seed = int(rng.integers(2**32))
    rgb = render.shade(surface, material, xyz, faces, camera, atlas, light_seed)
    mesh = f"meshes/{data.sample_id(rgb)}.npz"
    extra = {
        "index": index, "deformation": deformation, "camera": camera,
        "camera_retries": attempt, "light_seed": light_seed, "quality": quality,
        "visibility": stats, "topology": "topology.json", "material": "atlas.png",
    }
    frame = simulation.SimulationFrame(
        rgb, **masks, mesh=mesh, instance_id="towel_0", uv_coordinate=mesh, extra=extra
    )
    with (root / mesh).open("xb") as out:
        np.savez_compressed(out, xyz=xyz, faces=faces, uv=uv)
    return simulation.import_frame(root, frame)


def _audit_rays(screen, faces, surface, material, uv, topology, masks):
    # Probe the top layer independently, oversampling multilayer pixels.
    indices = []
    for group in (surface.overlap, ~surface.overlap):
        selected = np.flatnonzero(group)
        if len(selected):
            indices.extend(selected[np.linspace(0, len(selected) - 1, min(32, len(selected)), dtype=int)])
    pixels = surface.pixel[indices]
    size = masks["outer"].shape[1]
    points = np.column_stack((pixels % size, pixels // size))
    depth, owner, weights = render.ray_hits(screen, faces, points)
    error = np.abs(surface.depth[indices] - depth).max()
    if not np.isfinite(error) or error > 1e-7:
        raise ValueError("Visibility disagreement between rays and Z-buffer")
    ray_uv = (weights[:, :, None] * uv[faces[owner]]).sum(axis=1)
    uv_error = np.abs(ray_uv - material[indices]).max()
    if not np.isfinite(uv_error) or uv_error > 1e-8:
        raise ValueError("Ray and Z-buffer material coordinates differ")
    dims = [topology["length"], topology["width"]]
    distance = (np.minimum(ray_uv, 1 - ray_uv) * dims).min(axis=1)
    outer = topology["outer_width"]
    inner = outer + topology["inner_width"]
    expected = (distance < outer, (distance >= outer) & (distance < inner))
    for key, band in zip(("outer", "inner"), expected):
        if not np.array_equal(masks[key].flat[pixels] > 0, band):
            raise ValueError(f"Ray and {key} mask disagree")
    return len(indices), float(error), float(uv_error)


def _replay(root, sid, index, config, atlas):
    rgb, masks, _, meta = data.load_sample(root, sid)
    mesh = f"meshes/{sid}.npz"
    if (data.sample_id(rgb) != sid or meta["source"] != "simulation"
            or meta["label_source"] != "simulation" or meta["parent_sample_id"] is not None
            or meta["mesh"] != mesh or meta["uv_coordinate"] != mesh):
        raise ValueError(f"{sid}: inconsistent source or mesh")
    scene = meta["simulation"]
    rest, faces, uv, topology = cloth.canonical()
    with np.load(root / mesh, allow_pickle=False) as archive:
        xyz = archive["xyz"]
        if not np.array_equal(uv, archive["uv"]) or not np.array_equal(faces, archive["faces"]):
            raise ValueError(f"{sid}: changed UV or connectivity")
    quality = cloth.check_mesh(xyz, faces, rest)
    rng = np.random.default_rng([config["seed"], index])
    kind = cloth.KINDS[index % len(cloth.KINDS)]
    expected, deformation = cloth.deform(rest, uv, kind, rng)
    if not 0 <= scene["camera_retries"] < 32:
        raise ValueError(f"{sid}: invalid camera retries")
    for _ in range(scene["camera_retries"] + 1):
        camera = render.make_camera(xyz, config["size"], rng)
    if (scene["index"] != index or not np.array_equal(xyz, expected)
            or scene["deformation"] != deformation or scene["camera"] != camera
            or scene["quality"] != quality or scene["topology"] != "topology.json"
            or scene["material"] != "atlas.png" or scene["light_seed"] != int(rng.integers(2**32))):
        raise ValueError(f"{sid}: scene parameters differ from seed")
    screen, surface, material, labels, stats = _render_labels(xyz, faces, uv, topology, camera)
    rays, error, uv_error = _audit_rays(screen, faces, surface, material, uv, topology, masks)
    if (scene["visibility"] != stats or not _check_labels(labels, stats, kind)
            or masks["ignore"].any() or any(not np.array_equal(mask, masks[k])
                                            for k, mask in labels.items())):
        raise ValueError(f"{sid}: mask or corner visibility mismatch")
    expected_rgb = render.shade(surface, material, xyz, faces, camera, atlas, scene["light_seed"])
    if not np.array_equal(rgb, expected_rgb):
        raise ValueError(f"{sid}: appearance differs from mesh render")
    record = {
        "sample_id": sid, "kind": kind, "rays": rays, "max_depth_error_m": error,
        "max_uv_error": uv_error, "camera_retries": scene["camera_retries"], **quality, **stats,
    }
    return rgb, masks, record


def _comparison(rgb, masks, totals):
    annotation, method = pseudo.propose(rgb)
    baseline = data.rasterize(rgb.shape[:2], annotation)
    # Unlabelled pixels are abstentions, not certified negatives. Report coverage
    # separately; evaluate proposal retrieval over the full synthetic scene.
    for k in totals:
        pred = (baseline[k] > 0) & (baseline["ignore"] == 0)
        truth = masks[k] > 0
        totals[k] += [(pred & truth).sum(), pred.sum(), truth.sum()]
    label = data.colorize(masks)
    row = np.hstack([rgb, label, data.blend(rgb, label), data.colorize(baseline)])
    return row, method, int(np.count_nonzero(baseline["ignore"]))


def _sheet(rows, path):
    tile = 300
    page = Image.new("RGB", (tile * 4, 42 + (tile + 30) * len(rows)), "#101820")
    draw = ImageDraw.Draw(page)
    for i, title in enumerate(("RGB", "Visible material", "Overlay", "Contour baseline")):
        draw.text((12 + i * tile, 9), title, font=font(18, True), fill="#71dfcc")
    for i, (index, record, row) in enumerate(rows):
        y = 42 + i * (tile + 30)
        page.paste(Image.fromarray(row).resize((tile * 4, tile), Image.Resampling.LANCZOS), (0, y))
        visible = sum(c["visible"] for c in record["corners"].values())
        line = (f"{index:03}   {record['kind']}   /   {visible} visible corners   /   "
                f"{record['overlap_px']} multi-layer pixels   /   {record['sample_id']}")
        draw.text((12, y + tile + 5), line, font=font(15), fill="white")
    page.save(path, quality=94, subsampling=0)


def validate_mesh(root, *, report=False):
    root = Path(root)
    config = data.read_json(root / "mesh_config.json")
    if data.read_json(root / "topology.json") != cloth.canonical()[3]:
        raise ValueError("Invalid canonical semantics")
    atlas = data.read_rgb(root / "atlas.png")
    if hashlib.sha256(atlas.tobytes()).hexdigest() != config["texture"]["atlas_rgb_sha256"]:
        raise ValueError("Atlas checksum mismatch")
    ids = config["sample_ids"]
    if sorted(ids) != data.list_ids(root) or len(ids) != data.validate(root):
        raise ValueError("Inconsistent sample manifest")
    records, rows = [], []
    totals = {k: np.zeros(3, np.int64) for k in ("outer", "inner", "corner")}
    for index, sid in enumerate(ids):
        rgb, masks, record = _replay(root, sid, index, config, atlas)
        row, method, ignored = _comparison(rgb, masks, totals)
        record.update(contour_method=method, contour_ignored_px=ignored)
        records.append(record)
        if report:
            rows.append((index, record, row))
            if len(rows) == 5 or index == len(ids) - 1:
                _sheet(rows, root / "audit" / f"page_{index // 5 + 1:02}.jpg")
                rows = []
    summary = {
        "samples": len(ids), "rays": sum(r["rays"] for r in records),
        "max_depth_error_m": max(r["max_depth_error_m"] for r in records),
        "max_uv_error": max(r["max_uv_error"] for r in records),
        "min_stretch": min(r["min_stretch"] for r in records),
        "max_stretch": max(r["max_stretch"] for r in records),
        "visible_corners": sum(c["visible"] for r in records for c in r["corners"].values()),
        "multi_layer_images": sum(r["overlap_px"] > 0 for r in records),
        "contour_ignore_fraction": sum(r["contour_ignored_px"] for r in records)
                                   / (len(ids) * config["size"] ** 2),
        "contour_proposal_f1": {k: 2 * tp / max(1, p + t) for k, (tp, p, t) in totals.items()},
    }
    if report:
        data.write_json(root / "audit" / f"check_{len(ids)}.json",
                        {"summary": summary, "samples": records})
    return summary


def generate_mesh(root, reference, count=20, size=640, seed=42):
    root = Path(root)
    if not 192 <= size <= 1280 or count < 1 or seed < 0:
        raise ValueError("Expected 192..1280 pixels, positive count and nonnegative seed")
    pilot = root / "audit/check_20.json"
    if count > 20 and not pilot.is_file():
        raise ValueError("Generate and inspect a 20-image pilot before expansion")
    atlas, texture = terry.build_texture(reference)
    config = {"seed": seed, "size": size, "texture": texture}
    manifest = root / "mesh_config.json"
    if manifest.exists():
        previous = data.read_json(manifest)
        ids = previous.pop("sample_ids")
        if count > 20:
            checked = [s["sample_id"] for s in data.read_json(pilot)["samples"]]
            if len(checked) != 20 or checked != ids[:20]:
                raise ValueError("The pilot report must match the first 20 samples")
        if config != previous or count <= len(ids) or (root / "splits/split.json").exists():
            raise ValueError("Use an unchanged unsplit pilot and a larger count, or a fresh root")
        validate_mesh(root)
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Use an empty output directory")
        ids = []
        (root / "meshes").mkdir(parents=True)
        (root / "audit").mkdir()
        Image.fromarray(atlas).save(root / "atlas.png")
        data.write_json(root / "topology.json", cloth.canonical()[3])
    for i in range(len(ids), count):
        ids.append(_scene(root, atlas, config, i))
        data.write_json(manifest, {**config, "sample_ids": ids})
    return validate_mesh(root, report=True)


def add_commands(sub):
    parser = sub.add_parser("generate-mesh", help="Render and audit material-space labels locally")
    parser.add_argument("--root", type=Path, default=Path("outputs/mesh_v2"))
    parser.add_argument("--reference", type=Path, default=Path("pics/towel_tem"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(func=lambda a: print(generate_mesh(a.root, a.reference, a.count, a.size, a.seed)))
    parser = sub.add_parser("validate-mesh", help="Replay mesh frames and verify RGB and labels")
    parser.add_argument("--root", type=Path, default=Path("outputs/mesh_v2"))
    parser.set_defaults(func=lambda a: print(validate_mesh(a.root)))
