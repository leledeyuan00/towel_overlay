"""Offline RGB scene composition from partitioned V9 renders, without a physics engine."""

import argparse
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from towel_features import cloth, cloth_render, data, field


SOURCE = Path("outputs/isaac_v9")
SIZE = 448
QUOTAS = dict(single=10, folded=15, stack=25, pile=15, close=15, negative=15, motion=5)
PARTS = ("train", "val", "test")
_assets = {}
_pools = {}


def plan(count, seed):
    sizes = [round(.7 * count), round(.15 * count)]
    sizes.append(count - sum(sizes))
    rng = np.random.default_rng(seed)
    jobs = []
    for part, size in zip(PARTS, sizes):
        families = []
        cumulative = 0
        for name, percent in QUOTAS.items():
            cumulative += percent
            families.extend([name] * (round(size * cumulative / 100) - len(families)))
        rng.shuffle(families)
        for family in families:
            jobs.append((len(jobs), part, family, int(rng.integers(2**62))))
    return jobs


def _asset(row):
    sid = row["sample_id"]
    stem = f"{row['index']:03}"
    rgb, masks, ann, meta = data.load_sample(SOURCE / "dataset", sid)
    if (meta["source"] != "simulation" or meta["label_source"] != "simulation"
            or meta["review_status"] not in ("pending", "reviewed") or meta["parent_sample_id"]
            or meta["simulation"]["kind"] != "plush" or data.sample_id(rgb) != sid):
        raise ValueError(f"Unexpected input provenance: {sid}")
    rebuilt = data.rasterize(rgb.shape[:2], ann)
    if any(not np.array_equal(masks[k], rebuilt[k]) for k in masks):
        raise ValueError(f"Stale input masks: {sid}")
    fg = cv2.imread(str(SOURCE / f"instances/{stem}.png"), 0)
    if fg is None or fg.max() != 1:
        raise ValueError(f"Invalid foreground: {sid}")
    full = not (fg[[0, -1]].any() or fg[:, [0, -1]].any())
    # Bits 0..3 encode presence, outer, inner and ignore. The upper nibble
    # identifies a specific visible corner so occluding just its tip removes it.
    flags = fg | ((masks["outer"] > 0) * 2).astype("u1") | ((masks["inner"] > 0) * 4).astype("u1")
    flags |= ((masks["ignore"] > 0) * 8).astype("u1")
    tips = []
    if masks["corner"].any():
        with np.load(SOURCE / f"physics/{stem}.npz") as z:
            shell = z["shell"]
        screen = cloth_render.project(shell, meta["simulation"]["camera"])
        y, x = np.nonzero(masks["corner"])
        pixels = np.column_stack([x, y])
        for c in cloth.canonical()[3]["corners"]:
            if row["corners"][c["id"]] == "visible":
                idx = c["vertex"]
                pair = screen[[idx, idx + len(shell)//2], :2]
                distance = ((pixels[:, None] - pair)**2).sum(-1).min(1)
                if distance.min() <= 4:
                    tips.append(pixels[distance.argmin()])
        if not tips:
            raise ValueError(f"Unregistered corner: {sid}")
        flags[y, x] |= (((pixels[:, None] - tips)**2).sum(-1).argmin(1) + 1).astype("u1") << 4
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) * fg
    distance = cv2.distanceTransform(np.pad((flags == 1).astype("u1"), 1), cv2.DIST_L2, 5)
    _, radius, _, (x, y) = cv2.minMaxLoc(distance)
    return sid, (gray, flags, tips, full, (x-1, y-1, radius))


def sources():
    split = data.load_split(SOURCE / "dataset")
    if split != data.read_json("runs/prelabel_v9/split.json"):
        raise ValueError("V9 partition drift")
    rows = data.read_json(SOURCE / "audit.json")["frames"]
    poses = {r["sample_id"]: r["pose"] for r in rows}
    if (len(set(poses.values())) != len(rows) or set(poses) != set(sum(split.values(), []))):
        raise ValueError("Invalid V9 pose manifest")
    with ThreadPoolExecutor(10) as pool:
        _assets.update(pool.map(_asset, rows))
    for part, ids in split.items():
        full = [s for s in ids if _assets[s][3]]
        _pools[part] = dict(full=full, folded=[r["sample_id"] for r in rows
                             if r["sample_id"] in full and r["family"] != "loose"],
                             negative=[s for s in ids if _assets[s][4][2] > 90])
    return split, poses


def background(rng, negative):
    n = SIZE
    name = rng.choice(["white", "worn", "black", "green"], p=[.35, .35, .15, .15])
    base = field._surface(n, n, rng)
    if name == "white":
        base += 223 - base.mean()
    if name in ("black", "green"):
        base = base * .4 + (35 if name == "green" else -36)
        for y in range(0, n, 3):
            base[y] *= .95
    if negative or rng.random() < .23:
        # Industrial seams and rails are not towel hems.
        for _ in range(int(rng.integers(1, 4))):
            start = int(rng.integers(n))
            end = start + int(rng.integers(-120, 120))
            width = int(rng.integers(4, 29))
            for dy, gray, w in ((4, 54, width+3), (0, 154, width), (-width//3, 216, 2)):
                cv2.line(base, (0, start+dy), (n-1, end+dy), gray, w)
        base = np.rot90(base, int(rng.integers(4)))
    tint = [0.34, 1., .64] if name == "green" else [1., .987, .962]
    return base[..., None] * np.float32(tint), str(name)


def retain_tips(flags, owner, tips):
    keep = np.zeros((len(tips)+1, 16), np.uint8)
    for i, points in enumerate(tips, 1):
        for j, (x, y) in enumerate(points, 1):
            if 0 <= y < len(flags) and 0 <= x < flags.shape[1] and owner[y, x] == i:
                keep[i, j] = 255
    return keep[owner, flags >> 4]


def _draw(part, family, rng):
    n = SIZE
    pool = _pools[part]
    count = {"stack": int(rng.integers(2, 6)), "pile": int(rng.integers(6, 16))}.get(family, 1)
    negative = family == "negative"
    if negative and rng.random() < .32:
        count = 0
    ids = rng.choice(pool[family if family in ("negative", "folded") else "full"],
                     count, replace=False).tolist()
    values, bg = background(rng, not count)
    owner = np.zeros((n, n), np.uint8)
    flags = np.zeros_like(owner)
    tips, finishes = [], []
    overlap = 0
    cols = int(np.ceil(np.sqrt(count)))
    slots = rng.permutation(max(1, count))
    for i, sid in enumerate(ids, 1):
        gray, mask, corners, _, interior = _assets[sid]
        center = np.array(gray.shape[::-1]) / 2
        pos = np.full(2, n/2)
        scale = rng.uniform(.78, 1.17) * n / len(gray)
        if negative:
            x, y, radius = interior
            center = np.array([x, y], float)
            scale = n / (radius * rng.uniform(.88, 1.22))
            bg = "interior"
        elif count > 1:
            slot = slots[i-1]
            pos = (np.array([slot % cols, slot // cols]) + rng.uniform(.29, .71, 2)) * n / cols
            scale *= rng.uniform(1.65, 2.25) / cols
        elif family == "close":
            scale *= rng.uniform(1.6, 2.6)
            pos += rng.uniform(-.31, .31, 2)*n
        matrix = cv2.getRotationMatrix2D(tuple(center), rng.uniform(-180., 180.), scale)
        matrix[:, 2] += pos - center
        mapped = cv2.warpAffine(mask, matrix, (n, n), flags=cv2.INTER_NEAREST)
        fg = (mapped & 1).astype(bool)
        overlap += np.count_nonzero(fg & (owner != 0))
        flags[fg] = mapped[fg]
        flags[(mapped & 8) != 0] |= 8
        owner[fg] = i
        # Snap the projected tip to a sampled pixel of its own patch before
        # checking later occluders. A nearby patch cannot override an occlusion.
        points = []
        for j, point in enumerate(corners, 1):
            x, y = np.rint(matrix @ [*point, 1]).astype(int)
            if 0 <= x < n and 0 <= y < n:
                x0, y0 = max(x-1, 0), max(y-1, 0)
                a, b = np.nonzero((mapped[y0:y+2, x0:x+2] >> 4) == j)
                if len(a):
                    k = ((a + y0-y)**2 + (b + x0-x)**2).argmin()
                    x, y = b[k]+x0, a[k]+y0
                else:
                    x = -1
            points.append((x, y))
        tips.append(points)
        alpha = cv2.warpAffine((mask & 1).astype("f"), matrix, (n, n))
        shifted = cv2.warpAffine(alpha, np.float32([[1, 0, 3], [0, 1, 6]]), (n, n))
        values *= (1 - .38 * cv2.GaussianBlur(shifted, (23, 23), 5))[..., None]
        tex = cv2.warpAffine(gray, matrix, (n, n)).astype("f")
        finish = str(rng.choice(["soft", "loop", "coarse"]))
        finishes.append(finish)
        contrast = {"soft": .78, "loop": 1.04, "coarse": 1.27}[finish]
        tex = (tex - alpha * 190) * contrast + alpha * rng.uniform(177, 222)
        if finish != "soft":
            grain = rng.normal(0, 4 if finish == "loop" else 9, (n//2, n//2)).astype("f")
            tex += cv2.resize(grain, (n, n), interpolation=cv2.INTER_CUBIC) * alpha
        values *= (1-alpha)[..., None]
        values += tex[..., None] * rng.uniform(.97, 1.03, 3).astype("f")
    visible = int(np.count_nonzero(np.bincount(owner.ravel(), minlength=count+1)[1:] >= 150))
    if count > 1 and (visible < (6 if family == "pile" else 2) or overlap < n*n*.04):
        return None
    if count and not owner.any():
        return None
    if negative and np.any(flags & 254):
        return None
    masks = {key: ((flags & bit) != 0).astype("u1") * 255
             for key, bit in (("outer", 2), ("inner", 4), ("ignore", 8))}
    masks["corner"] = retain_tips(flags, owner, tips)
    if family == "motion":
        k = int(rng.choice([5, 7, 9, 11]))
        values = cv2.blur(values, (k, 1) if rng.random() < .5 else (1, k))
        values *= rng.uniform(.62, 1.29)
    rgb = field._camera(values, rng)
    return rgb, masks, owner, dict(kind="layered", family=family, sources=ids, visible=visible,
                                   materials=finishes, background=bg, overlap_px=int(overlap))


def make_job(task):
    root, job = task
    idx, part, family, seed = job
    receipt = root / f"records/{idx:05}.json"
    dataset = root / ".building"
    if receipt.exists():
        row = data.read_json(receipt)
        if (row["seed"], row["part"], row["family"]) != (seed, part, family):
            raise ValueError("Changed job plan")
        return row
    rng = np.random.default_rng(seed)
    for _ in range(50):
        sample = _draw(part, family, rng)
        if sample is not None:
            break
    else:
        raise ValueError(f"Could not construct {job}")
    rgb, masks, owner, scene = sample
    sid = data.sample_id(rgb)
    path = root / f"instances/{idx:05}.png"
    if not cv2.imwrite(str(path), owner):
        raise OSError(path)
    scene.update(seed=seed, index=idx, part=part)
    meta = dict(sample_id=sid, source="synthetic", label_source="simulation", review_status="pending",
                parent_sample_id=None, generation_prompt=None, image_size=[SIZE, SIZE],
                instance_id=f"../instances/{path.name}", simulation=scene)
    data.save_sample(dataset, rgb, masks, data.from_masks(masks), meta)
    row = dict(scene, sample_id=sid, corner=bool(masks["corner"].any()))
    data.write_json(receipt, row)
    return row


def check_lineage(rows, split, source_split):
    used = {}
    for key in PARTS:
        for sid in source_split[key]:
            if sid in used:
                raise ValueError("Overlapping original sources")
            used[sid] = key
        if split[key] != [r["sample_id"] for r in rows if r["part"] == key]:
            raise ValueError("Layered split mismatch")
    for row in rows:
        if any(used.get(s) != row["part"] for s in row["sources"]):
            raise ValueError("Original source leaked between splits")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate RGB")


def check_dataset(index, split, audit):
    rows = audit["frames"]
    if audit["source_split"] != data.read_json("runs/prelabel_v9/split.json"):
        raise ValueError("Wrong V9 source split")
    poses = {r["sample_id"]: r["pose"] for r in data.read_json(SOURCE / "audit.json")["frames"]}
    if audit["source_poses"] != poses or len(set(poses.values())) != len(poses):
        raise ValueError("Source poses changed")
    check_lineage(rows, split, audit["source_split"])
    if len(index) != len(rows) or not all(split.values()):
        raise ValueError("Incomplete composite index")
    for r in rows:
        sid = r["sample_id"]
        meta = index[sid]
        if (meta["source"] != "synthetic" or meta["label_source"] != "simulation"
                or meta["review_status"] not in ("pending", "reviewed")
                or meta["parent_sample_id"] is not None or r["kind"] != "layered"
                or any(r.get(k) != v for k, v in meta["simulation"].items())
                or meta["simulation"]["sources"] != r["sources"]):
            raise ValueError(f"Changed scene provenance: {sid}")


def verify_row(task):
    root, row = task
    sid = row["sample_id"]
    rgb, masks, ann, meta = data.load_sample(root / ".building", sid)
    data._check(rgb, masks, meta)
    owner = cv2.imread(str(root / f"instances/{row['index']:05}.png"), 0)
    rebuilt = data.rasterize(rgb.shape[:2], ann)
    if (data.sample_id(rgb) != sid or meta["sample_id"] != sid or owner is None
            or owner.max() > len(row["sources"]) or not masks["ignore"].min() == 0
            or any(not np.array_equal(masks[k], rebuilt[k]) for k in masks)
            or any(np.any(masks[k][owner == 0]) for k in ("outer", "inner", "corner"))
            or (row["family"] == "negative" and any(a.any() for a in masks.values()))):
        raise ValueError(f"Invalid composite {sid}")


def gallery(root, rows):
    canvas = Image.new("RGB", (4*310, 7*344), "#142327")
    draw = ImageDraw.Draw(canvas)
    for j, family in enumerate(QUOTAS):
        candidates = [r for r in rows if r["family"] == family]
        for i, r in enumerate(candidates[:2]):
            for k, folder in enumerate(("images", "overlays")):
                xy = (i*620+k*310, j*344)
                with Image.open(root / ".building" / folder / (r["sample_id"]+".png")) as image:
                    canvas.paste(image.resize((308, 308), Image.Resampling.LANCZOS), xy)
            draw.text((i*620+4, j*344+311), f"{family}   /   {r['visible']} visible   /   {r['background']}",
                      font_size=17, fill="white")
    canvas.save(root / "overview.jpg", quality=94)


def generate(root, count, seed):
    cv2.setNumThreads(1)
    if (root / "dataset").exists():
        raise FileExistsError("Refusing to overwrite published data")
    source_split, poses = sources()
    print("V9 sources ready:", {k: {f: len(v) for f, v in pool.items()} for k, pool in _pools.items()})
    (root / "instances").mkdir(exist_ok=True, parents=True)
    jobs = plan(count, seed)
    # Share read-only original arrays across Linux workers via copy-on-write.
    rows = []
    with mp.get_context("fork").Pool(16) as pool:
        for row in pool.imap(make_job, ((root, j) for j in jobs), chunksize=4):
            rows.append(row)
            if len(rows) % 250 == 0:
                print("Composed", len(rows), flush=True)
        for i, _ in enumerate(pool.imap(verify_row, ((root, r) for r in rows), chunksize=8), 1):
            if i % 1000 == 0:
                print("Verified", i, flush=True)
    split = {k: [r["sample_id"] for r in rows if r["part"] == k] for k in PARTS}
    check_lineage(rows, split, source_split)
    target = root / ".building"
    data.write_json(target / "splits/split.json", split)
    if data.load_split(target) != split or len(data.list_ids(target)) != count:
        raise ValueError("Incomplete dataset")
    summary = dict(count=count, families=dict(Counter(r["family"] for r in rows)),
                   splits={k: len(v) for k, v in split.items()}, no_corner=sum(not r["corner"] for r in rows),
                   original_poses=len(set(s for r in rows for s in r["sources"])))
    gallery(root, rows)
    data.write_json(root / "audit.json", dict(kind="layered", summary=summary, frames=rows,
                                             source_split=source_split, source_poses=poses))
    lines = ["# V10 RGB 合成场景", "", "[总览](overview.jpg) | [审计](audit.json)", ""]
    for r in rows:
        sid = r["sample_id"]
        lines.append(f"- {r['part']} {r['family']} [{sid}](dataset/images/{sid}.png) [标注](dataset/overlays/{sid}.png)")
    (root / "INDEX.md").write_text("\n".join(lines), encoding="utf8")
    target.rename(root / "dataset")
    print("Published:", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    generate(args.root, args.count, args.seed)
