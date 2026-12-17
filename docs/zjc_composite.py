"""Train-only ZJC camera composites using archived V9 foregrounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from docs import layered
from towel_features import data


RGB = Path("outputs/zjc_rgb")
VIEWS = ("global", "left_open", "right_open", "left_pinch", "right_pinch")
# Exact plates: the belt and gripper mattes below are specific to these frames.
PLATES = {
    "ZJC_FULL_1103/scene_0001": (
        "000000_1793672118922614585", "000000_1793672118964547291",
        "000000_1793672118915766795", "000323_1793672146416746752", "000327_1793672146367742121"),
    "ZJC_FULL_1117/scene_0003": (
        "000000_1794885184389002564", "000000_1794885184413808221",
        "000000_1794885184418528705", "000463_1794885247178910763", "000465_1794885247183513199"),
}


def plate(scene, view):
    camera = "global" if view == "global" else "inhand_" + view.split("_")[0]
    path = Path(scene) / camera / (PLATES[scene][VIEWS.index(view)] + ".jpg")
    raw = data.read_rgb(RGB / path)
    h, w = raw.shape[:2]
    if (w, h) != ((640, 480) if camera == "global" else (848, 530)):
        raise ValueError(f"Camera calibration mismatch: {path}")
    bg = raw.copy()
    known = np.zeros((h, w), np.uint8)
    hand = np.zeros_like(known)
    if camera == "global":
        x, y = (215, 109) if scene.startswith("ZJC_FULL_1103") else (362, 44)
        area = bg[max(0, y-49):y+49, x-46:x+46]
        area[:] = cv2.GaussianBlur(area, (65, 65), 21)
        belt = [(248, 251), (427, 233), (535, 285), (273, 370)]
        cv2.fillPoly(known, [np.int32(belt)], 1)
    elif view.endswith("pinch"):
        # Replace all real cloth with a clean patch of the same dark belt.
        patch = raw[:310, :310] if view.startswith("left") else raw[:310, 520:]
        bg = cv2.resize(patch, (w, h))
        known.fill(1)
        dy = 9 if scene.startswith("ZJC_FULL_1103") and view.startswith("left") else 0
        jaws = [(278, 530), (307, 481), (360, 446), (368, 369), (381, 345),
                (405, 331), (434, 328), (449, 352), (458, 328), (491, 329),
                (523, 342), (543, 370), (560, 425), (631, 470), (688, 530)]
        cv2.fillPoly(hand, [np.int32(jaws) + np.int32([0, dy])], 1)
    else:
        belt = ([(282, 148), (535, 148), (737, 360), (790, 529), (105, 529)]
                if view.startswith("left") else [(0, 0), (470, 0), (460, 529), (0, 529)])
        cv2.fillPoly(known, [np.int32(belt)], 1)
        # Preserve the native open finger silhouettes, including the black mounts.
        dy = 10 if view == "left_open" and scene.startswith("ZJC_FULL_1103") else 0
        left = [(100, 530), (128, 490), (193, 470), (243, 425), (246, 403),
                (275, 361), (310, 338), (335, 331), (367, 331), (371, 349),
                (344, 483), (333, 486), (335, 530)]
        right = [(586, 530), (586, 482), (573, 482), (526, 366), (526, 334),
                 (546, 330), (589, 335), (638, 361), (679, 411), (675, 422),
                 (703, 455), (750, 476), (804, 481), (847, 530)]
        cv2.fillPoly(hand, [np.int32(p) + np.int32([0, dy]) for p in (left, right)], 1)
    bg[hand > 0] = raw[hand > 0]
    return path.as_posix(), bg, known, hand


def placement(mask, view, rng):
    x, y, w, h = cv2.boundingRect(mask & 1)
    center = np.array([x + w / 2, y + h / 2])
    origin = center
    angle = rng.uniform(-180, 180)
    if view == "global":
        pos = rng.uniform([326, 278], [392, 301])
        size, squash = rng.uniform(142, 213), .60
    elif view.endswith("open"):
        if view.startswith("left"):
            pos = rng.uniform([350, 235], [505, 340])
            size, squash = rng.uniform(260, 495), .74
        else:
            pos = rng.uniform([425, 112], [678, 273])
            size, squash = rng.uniform(455, 790), .96
    else:
        ys, xs = np.nonzero(mask & 1)
        direction = rng.uniform(0, 2*np.pi)
        i = (xs * np.cos(direction) + ys * np.sin(direction)).argmax()
        origin = np.array([xs[i], ys[i]], float)
        dx, dy = center - origin
        target = -32 if view.startswith("left") else -148
        angle = np.degrees(np.arctan2(dy, dx)) - target + rng.uniform(-18, 18)
        pos = rng.uniform([440, 344], [466, 403])
        size, squash = rng.uniform(840, 1330), 1.
    mat = cv2.getRotationMatrix2D(tuple(origin), angle, size/max(w, h))
    mat[1, :2] *= squash
    mat[:, 2] = pos - mat[:, :2] @ origin
    return mat


def project(mask, tips, mat, known, hand):
    h, w = known.shape
    flags = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST)
    flags[hand != 0] = 0
    owner = flags & 1
    points = [tuple(np.rint(mat @ [*p, 1]).astype(int)) for p in tips]
    corner = layered.retain_tips(flags, owner, [points])
    ignore = ((flags & 8) != 0) | ((known == 0) & (owner == 0))
    # Ignore uncertain matte boundaries on both sides of the occlusion.
    ignore |= cv2.morphologyEx(hand, cv2.MORPH_GRADIENT, np.ones((11, 11), 'u1')) > 0
    masks = {k: np.uint8((flags & b) != 0) * 255 for k, b in (("outer", 2), ("inner", 4))}
    masks.update(corner=corner, ignore=np.uint8(ignore) * 255)
    for key in ("outer", "inner", "corner"):
        masks[key][(owner == 0) | ignore] = 0
    return owner, masks


def compose(asset, background, view, rng):
    gray, mask, tips, _, _ = asset
    _, bg, known, hand = background
    h, w = known.shape
    for _ in range(50):
        mat = placement(mask, view, rng)
        owner, masks = project(mask, tips, mat, known, hand)
        if view.endswith("pinch") and not owner[294:337, 403:498].any():
            continue
        if view == "global" and owner[:240].any():
            continue
        if owner.mean() > .02:
            break
    else:
        raise ValueError(f"No valid placement for {view}")
    alpha = cv2.warpAffine((mask & 1).astype("f"), mat, (w, h))
    cloth = cv2.warpAffine(gray.astype("f"), mat, (w, h))
    light = rng.uniform(175, 212) if view.endswith("pinch") else rng.uniform(190, 224)
    contrast = rng.uniform(.70, 1.10)
    grain = rng.normal(0, 4, (h, w)).astype("f")
    cloth = (cloth - 190 * alpha) * contrast + (light + grain) * alpha
    offset = 3 if view == "global" else 7
    shadow = cv2.warpAffine(alpha, np.float32([[1, 0, offset], [0, 1, offset]]), (w, h))
    shadow = cv2.GaussianBlur(shadow, (21, 21), offset)
    values = bg * ((1 - .63 * shadow) * (1 - alpha))[..., None]
    values += cloth[..., None] * rng.uniform(.965, 1.025, 3).astype("f")
    values[hand > 0] = bg[hand > 0]
    values = cv2.GaussianBlur(values, (3, 3), rng.uniform(.45, .82))
    rgb = np.clip(values * rng.uniform(.91, 1.06) + grain[..., None] * .7, 0, 255).astype("u1")
    return rgb, masks, owner, mat


def gallery(root, rows):
    sheet = Image.new("RGB", (1200, 5*332), "#151e23")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows[:len(VIEWS)]):
        path = RGB / row["plate"]
        if i < 3:
            path = data.files(path.parent)[110]
        ref = data.read_rgb(path)
        if i == 0:
            ref[:155] = cv2.GaussianBlur(ref[:155], (81, 81), 22)
        name = row["sample_id"] + ".png"
        for j, (label, image) in enumerate((
                ("ZJC", ref), ("Composite", data.read_rgb(root / "images" / name)),
                ("Labels + ignore", data.read_rgb(root / "overlays" / name)))):
            x, y = j*400, i*332
            draw.text((x+8, y+7), f"{label}  /  {row['view']}", fill="white")
            sheet.paste(ImageOps.pad(Image.fromarray(image), (398, 300)), (x, y+30))
    sheet.save(root.parent / "overview.jpg", quality=94)


def generate(out, count, seed):
    if out.exists():
        raise FileExistsError(out)
    if count < len(VIEWS):
        raise ValueError("Need at least one sample per view")
    cv2.setNumThreads(1)
    split = data.load_split(layered.SOURCE / "dataset")
    if split != data.read_json("runs/prelabel_v9/split.json"):
        raise ValueError("V9 split changed")
    records = data.read_json(layered.SOURCE / "audit.json")["frames"]
    train = set(split["train"])
    with ThreadPoolExecutor(8) as pool:
        sources = dict(pool.map(layered._asset, [r for r in records if r["sample_id"] in train]))
    full = [sid for sid, asset in sources.items() if asset[3]]
    plates = {(s, v): plate(s, v) for s in PLATES for v in VIEWS}
    rng = np.random.default_rng(seed)
    ids = []
    while len(ids) < count:
        if not full:
            raise ValueError("No uncropped source available")
        ids.extend(rng.permutation(full).tolist())
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=out.name + ".") as temp:
        root = Path(temp) / "dataset"
        (root.parent / "instances").mkdir()

        def save(i):
            view = VIEWS[i % len(VIEWS)]
            scene = list(PLATES)[(i // len(VIEWS)) % len(PLATES)]
            bg = plates[scene, view]
            rgb, masks, owner, mat = compose(sources[ids[i]], bg, view,
                                            np.random.default_rng([seed, i]))
            if any(np.any(masks[k][owner == 0]) for k in ("outer", "inner", "corner")):
                raise ValueError("Label outside synthetic foreground")
            sid = data.sample_id(rgb)
            info = dict(kind="zjc_composite", view=view, part="train", scene=scene,
                        plate=bg[0], sources=[ids[i]], affine=mat.tolist(), index=i, seed=seed)
            meta = dict(sample_id=sid, source="synthetic", label_source="simulation",
                        review_status="pending", parent_sample_id=None, generation_prompt=None,
                        image_size=list(rgb.shape[1::-1]), simulation=info,
                        instance_id=f"../instances/{sid}.png")
            data.save_sample(root, rgb, masks, data.from_masks(masks), meta)
            if not cv2.imwrite(str(root / meta["instance_id"]), owner):
                raise OSError(sid)
            return dict(info, sample_id=sid, corner=bool(masks["corner"].any()),
                        ignore_fraction=float(masks["ignore"].mean()/255))

        with ThreadPoolExecutor(6) as pool:
            rows = list(pool.map(save, range(count)))
        parts = dict(train=[r["sample_id"] for r in rows], val=[], test=[])
        layered.check_lineage(rows, parts, split)
        data.write_json(root / "splits/split.json", parts)
        if data.validate(root) != count:
            raise ValueError("Incomplete composite batch")
        summary = dict(count=count, train_only_scenes=list(PLATES), poses=len(set(ids[:count])),
                       no_corner=sum(not row["corner"] for row in rows))
        data.write_json(root.parent / "audit.json", dict(summary=summary, frames=rows))
        gallery(root, rows)
        root.parent.rename(out)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1217)
    args = parser.parse_args()
    generate(args.out, args.count, args.seed)
