"""Headless RTX capture of static V3 scenes. Run in the Isaac Sim environment."""

import argparse
import asyncio
import hashlib
import json
import sys
import traceback
from importlib.metadata import version
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    temp.replace(path)


async def render(root, records, exposure):
    import carb
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import UsdGeom, UsdLux

    settings = carb.settings.get_settings()
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/post/aa/op", 0)
    settings.set("/rtx/post/tonemap/autoExposure/enabled", False)
    rep.orchestrator.set_capture_on_play(False)
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    layer = stage.GetRootLayer()
    size = records[0]["camera"]["size"]
    channels = ("rgb", "silhouette", "instances") if "stack_id" in records[0] else ("rgb", "silhouette")
    for folder in (*channels, "captures"):
        (root / folder).mkdir(exist_ok=True)
    atlas = {name: digest(root / name) for name in ("atlas.png", "normal.png")}
    product = None
    for index, scene in enumerate(records):
        if scene["index"] != index or scene["camera"]["size"] != size:
            raise ValueError("Unexpected scene order or size")
        usd = root / f"scenes/{index:03}.usdc"
        images = {name: root / name / f"{index:03}.png" for name in channels}
        record = root / "captures" / f"{index:03}.json"
        inputs = {
            "version": version("isaacsim"), "sample_id": scene["sample_id"],
            "exposure": exposure, "textures": atlas.copy(),
            "scene": digest(usd), "silhouette": "instance_id_segmentation_fast",
        }
        if scene.get("surface_map"):
            surface = scene["surface_map"]
            inputs["textures"][surface] = digest(root / surface)
        if record.exists():
            saved = json.loads(record.read_text(encoding="utf8"))
            # Initial captures included an unused offline sampling target.
            saved["inputs"].pop("target_samples", None)
            if saved["mode"] != "RealTimePathTracing" or saved["inputs"] != inputs or any(
                saved["images"][k] != digest(path) for k, path in images.items()
            ):
                raise ValueError(f"Capture {index} differs from its manifest; use a fresh output")
            continue
        layer.subLayerPaths = [str(usd)]
        for lamp in ("Fill", "Key"):
            UsdLux.LightAPI(stage.GetPrimAtPath("/World/" + lamp)).CreateExposureAttr().Set(exposure)
        for _ in range(5):
            await omni.kit.app.get_app().next_update_async()
        paths = ([f"/World/Towel_{i}" for i in range(scene["count"])]
                 if "stack_id" in scene else ["/World/Towel"])
        if not all(stage.GetPrimAtPath(p) for p in paths + ["/World/Camera"]):
            raise RuntimeError(f"USD stage failed: {usd}")
        if product is None:
            product = rep.create.render_product("/World/Camera", (size, size))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            instances = rep.AnnotatorRegistry.get_annotator(inputs["silhouette"])
            rgb.attach([product])
            instances.attach([product])
            for _ in range(20):
                await omni.kit.app.get_app().next_update_async()
        settings.set("/rtx/rendermode", "RealTimePathTracing")
        for _ in range(3):
            await rep.orchestrator.step_async(rt_subframes=3, delta_time=0.0, pause_timeline=True)
        pixels = np.asarray(rgb.get_data())
        mode = settings.get("/rtx/rendermode")
        if mode != "RealTimePathTracing":
            raise RuntimeError(f"Unexpected renderer {mode}, pixels={pixels.shape}")
        if (pixels.shape[:2] != (size, size) or pixels.dtype != np.uint8
                or np.ptp(pixels[:, :, :3]) < 10):
            raise ValueError(f"Empty or invalid capture: {usd}")
        info = instances.get_data()
        labels = np.asarray(info["data"]).reshape(size, size)
        instance_map = np.zeros((size, size), np.uint8)
        for key, path in info["info"]["idToLabels"].items():
            if path in paths:
                instance_map[labels == int(key)] = paths.index(path) + 1
        mask = instance_map > 0
        if not mask.any() or (mask.all() and scene["kind"] != "plush"):
            raise ValueError(f"Invalid instance capture: {info['info']}")
        arrays = {"rgb": pixels[:, :, :3], "silhouette": mask.astype(np.uint8) * 255,
                  "instances": instance_map}
        for name in channels:
            temp = images[name].with_suffix(".tmp")
            Image.fromarray(arrays[name].copy()).save(temp, format="PNG")
            temp.replace(images[name])
        write_json(record, {"inputs": inputs, "mode": mode,
                            "images": {k: digest(p) for k, p in images.items()}})
        print(f"Captured {index:03d} {scene['kind']} {scene['sample_id']}", flush=True)
    if product is not None:
        rgb.detach([product])
        instances.detach([product])
        product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/isaac_v3"))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--exposure", type=float, default=9.0)
    args = parser.parse_args()
    root = args.root.resolve()
    records = json.loads((root / "scenes.json").read_text(encoding="utf8"))
    if not 1 <= args.count <= len(records):
        parser.error("Invalid scene count")
    sys.argv = sys.argv[:1]
    import isaacsim
    from kit_app import KitApp

    # Load a static rendering experience without stepping physics or the timeline.
    sim = Path(isaacsim.__file__).parent
    app = KitApp()
    app.startup([
        str(Path(__file__).with_name("towel_rtx.kit").resolve()), "--no-window",
        "--ext-folder", str(sim / "extscache"), "--ext-folder", str(sim / "exts"),
        "--ext-folder", str(sim / "apps"),
    ])
    try:
        for _ in range(8):
            app.update()
        task = asyncio.ensure_future(render(root, records[:args.count], args.exposure))
        while not task.done() and app.is_running():
            app.update()
        task.result()
        print(f"Validated {args.count} capture pairs", flush=True)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
