"""Offline compatibility probe for the Maillage 0.7.0 rectangular bath towel."""

from importlib.metadata import version
from pathlib import Path

import maillage
import numpy as np
from PIL import Image

from towel_features import cloth, cloth_render as render, data


def convert(piece):
    """Insert the two half-step seam rows and split Maillage quads consistently."""
    rest, triangles, uv, topology = cloth.canonical()
    if piece.mesh.points.shape != (2337, 3) or not np.all(piece.mesh.face_counts == 4):
        raise ValueError("Expected a 57 x 41 rectangular quad grid")
    xyz = piece.mesh.points + [piece.length / 2, piece.width / 2, 0]
    grid = np.column_stack((xyz, piece.uv)).reshape(41, 57, 5)
    grid = np.insert(grid, [1, 40], (grid[[0, 39]] + grid[[1, 40]]) / 2, axis=0)
    positions, coords = np.split(grid.reshape(-1, 5), [3], axis=1)
    quads = piece.mesh.face_indices.reshape(40, 56, 4)
    # Duplicate only the two rows of faces cut by those seam insertions.
    quads = np.concatenate([quads[:1], quads, quads[-1:]])
    quads = quads - quads[:, :1, :1] + np.arange(42)[:, None, None] * 57
    faces = quads[:, :, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    np.testing.assert_array_equal(faces, triangles)
    np.testing.assert_allclose(positions, rest, rtol=0, atol=1e-12)
    np.testing.assert_allclose(coords, uv, rtol=0, atol=1e-12)
    return positions, faces, coords, topology


def visible(xyz, faces, uv, topology, camera):
    screen = render.project(xyz, camera)
    surface = render.rasterize(screen, faces, camera["size"])
    material = surface.interpolate(faces, uv)
    masks, stats = render.label_surface(surface, material, screen, faces, topology, camera["size"])
    return surface, material, masks, stats


def main():
    out = Path("outputs/maillage_v2")
    out.mkdir(parents=True, exist_ok=True)
    options = dict(preset="bath_towel", count=1, seed=42, topology="grid",
                   formats="56x40", vertices=2337)
    piece = maillage.generate_scene(
        **options, variations=maillage.Variations(
            size=False, cut=False, corners=False, fabric=False, color=False)
    ).pieces[0]
    rest, faces, uv, topology = convert(piece)
    original, native_faces, native_uv, _ = cloth.canonical()
    # Maillage v=0 lies at the bottom; our texture sampler indexes rows from zero.
    atlas = np.rint(piece.image[::-1] * 255).astype(np.uint8)
    Image.fromarray(atlas).save(out / "atlas.png")
    report = {
        "maillage": version("maillage"), "options": options, "pattern": piece.pattern,
        "asset_quads": len(piece.mesh.face_counts), "hem_vertices": int(piece.hem.sum()),
        "atlas_shape": list(atlas.shape), "max_uv_error": float(abs(uv - native_uv).max()),
        "max_rest_error_m": float(abs(rest - original).max()), "frames": {},
    }
    rows = []
    for kind in ("flat", "partial_fold"):
        rng = np.random.default_rng(42)
        if kind == "flat":
            xyz, native, params = rest, original, {}
        else:
            xyz, params = cloth.deform(rest, uv, kind, rng)
            native, _ = cloth.deform(original, native_uv, kind, np.random.default_rng(42))
        quality = cloth.check_mesh(xyz, faces, rest)
        camera = render.make_camera(xyz, 512, rng)
        surface, material, masks, stats = visible(xyz, faces, uv, topology, camera)
        _, _, expected, _ = visible(native, native_faces, native_uv, topology, camera)
        errors = {k: int(np.count_nonzero(v != expected[k])) for k, v in masks.items()}
        if any(errors.values()) or bool(stats["overlap_px"]) != (kind == "partial_fold"):
            raise ValueError(f"{kind}: label or occlusion mismatch: {errors}")
        rgb = render.shade(surface, material, xyz, faces, camera, atlas, 42)
        masks["ignore"] = np.zeros_like(masks["outer"])
        label = data.colorize(masks)
        overlay = data.blend(rgb, label)
        for key, image in {"rgb": rgb, "label": label, "overlay": overlay, **masks}.items():
            Image.fromarray(image).save(out / f"{kind}_{key}.png")
        np.savez_compressed(out / f"{kind}.npz", xyz=xyz, uv=uv, faces=faces)
        rows.append(np.hstack([rgb, label, overlay]))
        report["frames"][kind] = dict(camera=camera, deformation=params, quality=quality,
                                     visibility=stats, native_label_errors_px=errors)
        print(kind, stats["overlap_px"], errors)
    data.write_json(out / "result.json", report)
    data.write_json(out / "topology.json", topology)
    Image.fromarray(np.vstack(rows)).save(out / "comparison.png")


if __name__ == "__main__":
    main()
