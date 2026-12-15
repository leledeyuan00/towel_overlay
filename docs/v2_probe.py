"""Reproduce the optional, offline topology probes in v2_references.md."""

import argparse
import hashlib
import json
from pathlib import Path

import maillage
import numpy as np
import wasmtime


WASM_SHA256 = "46b7a6851bd8e3aec6633940816029bb3f15bd5986246428c42a84882ade3de7"
GRID = "cloth = sheet([[(x,y,0) for x in range(5)] for y in range(3)],t=0.01)"
TWIST = ' | deform("twist",axis=x,angle=45)'


def sculta_probe(path):
    binary = path.read_bytes()
    if hashlib.sha256(binary).hexdigest() != WASM_SHA256:
        raise ValueError("Expected the Sculta WASM pinned in v2_references.md")
    store = wasmtime.Store()
    store.set_limits(memory_size=100_000_000)
    module = wasmtime.Module(store.engine, binary)
    api = wasmtime.Instance(store, module, []).exports(store)

    def result(length):
        start = api["sculta_result_ptr"](store)
        raw = api["memory"].read(store, start, start + length)
        if api["sculta_result_is_err"](store):
            raise ValueError(raw.decode())
        return raw

    def measure(source):
        session = api["sculta_session_new"](store)
        data = source.encode()
        ptr = api["sculta_alloc"](store, len(data))
        try:
            api["memory"].write(store, data, ptr)
            # Pipe dialect (0), strict evaluation (1).
            raw = result(api["sculta_session_eval"](store, session, ptr, len(data), 0, 1))
            part = json.loads(raw)["parts"]["cloth"]
            glb = result(api["sculta_session_export_scene"](store, session))
            # GLB header (12 bytes), then the prefixed JSON chunk.
            size = int.from_bytes(glb[12:16], "little")
            doc = json.loads(glb[20:20 + size])
            prim = doc["meshes"][0]["primitives"][0]
            return {
                "verts": part["verts"],
                "triangles": part["tris"],
                "watertight": part["watertight"],
                "texcoord": "TEXCOORD_0" in prim["attributes"],
            }
        finally:
            api["sculta_dealloc"](store, ptr, len(data))
            api["sculta_session_free"](store, session)

    rows = {
        "sheet": measure(GRID),
        "twist": measure(GRID + TWIST),
        "bend": measure(GRID + ' | deform("bend",axis=x,angle=65,subdivs=8)'),
        "unwrap": measure(GRID + " | unwrap()"),
        "unwrap_twist": measure(GRID + " | unwrap()" + TWIST),
        "limited": measure(GRID + ' | unwrap() | deform("twist",axis=x,angle=45,subdivs=1)'),
        "twist_unwrap": measure(GRID + TWIST + " | unwrap()"),
    }
    try:
        measure(GRID.replace("t=0.01", "t=0"))
    except ValueError as exc:
        if "sheet thickness" not in str(exc):
            raise
        rows["zero_thickness"] = str(exc)
    else:
        raise AssertionError("Zero-thickness sheet unexpectedly accepted")
    return rows


def maillage_probe(target):
    scene = maillage.generate_scene(
        "bath_towel", count=1, seed=42, topology="grid", vertices=target,
        variations=maillage.Variations(size=False, cut=False, corners=False, fabric=False, color=False),
    )
    piece = scene.pieces[0]
    boundary = piece.mesh.boundary
    assert piece.uv.shape == (len(piece.mesh.points), 2)
    assert np.allclose([piece.uv.min(0), piece.uv.max(0)], [[0, 0], [1, 1]])
    assert np.all(piece.hem[boundary] == 1)
    assert 0 <= piece.image.min() < piece.image.max() <= 1
    return {
        "verts": len(piece.uv),
        "quads": piece.metrics["faces"],
        "edge_mean_mm": round(piece.metrics["edge_mean_mm"], 3),
        "boundary": len(boundary),
        "hem": int(piece.hem.sum()),
        "texture_shape": piece.image.shape,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps({
        "sculta": sculta_probe(args.wasm),
        "maillage": {n: maillage_probe(n) for n in (2500, 10000)},
    }, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf8")
    print(report)
