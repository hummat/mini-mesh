#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy<2",
#     "open3d>=0.19",
#     "opencv-python-headless>=4.9",
#     "pillow>=10",
#     "pycolmap>=3.10",
#     "scikit-image>=0.22",
#     "scipy>=1.11",
#     "torch>=2.4,<2.16",  # 2.16 cannot load the legacy-format LPIPS weights torchmetrics ships
#     "torchmetrics[image]>=1.4",
#     "torchvision>=0.19",
# ]
#
# [tool.uv]
# sources = { torch = { index = "pytorch-cpu" }, torchvision = { index = "pytorch-cpu" } }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Lay out scored benchmark runs for the browser viewer (docs/benchmark.md, "Viewing results").

Writes OUT/manifest.json and OUT/files.json, which says where the files the manifest names are.
The manifest holds, per scene, the ground truth and every run given, each with the 4x4 matrix
that places its mesh in the scene frame (the alignment `benchmark.py score` fitted, moved from
Blender's z-up into glTF's y-up), its scores, the texture maps it carries and, for a scene with a
ground-truth mesh, each vertex's distance to it. Meshes are not copied into OUT; only the distances
and a ground truth that exists as gt_mesh.npz alone are written there.

The script header matches scripts/benchmark.py's, so both share one environment.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from urllib.parse import unquote

import numpy as np

sys.path += [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "viewer" / "backend"),
]
from benchmark import apply, surface_distance  # noqa: E402
from mini_mesh_viewer.gltf import bundle, document, maps  # noqa: E402

GLTF_TO_ZUP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
ZUP_TO_GLTF = np.linalg.inv(GLTF_TO_ZUP)
FIRST = ("GT", "mini-mesh")  # panes whose name starts with these come first, in this order


def gt_glb(npz: Path, out: Path) -> Path:
    """GLB in OUT of a real scene's ground truth, which the benchmark keeps only as an npz in the
    (z-up) scene frame.

    CAD and hand-modelled ground truths can have inconsistent face winding, so the GLB is
    double-sided with flat per-face normals: no back-face holes, no normals averaged across faces
    that point opposite ways."""
    if out.exists() and out.stat().st_mtime > npz.stat().st_mtime:
        return out
    d = np.load(npz)
    tris = (d["vertices"] @ ZUP_TO_GLTF[:3, :3].T)[d["faces"]].astype(np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(n, axis=1)
    tris, n = tris[norm > 0], n[norm > 0] / norm[norm > 0, None]
    pos, nrm = tris.reshape(-1, 3), np.repeat(n, 3, 0).astype(np.float32)
    blob = pos.tobytes() + nrm.tobytes()
    material = {"baseColorFactor": [0.7, 0.7, 0.7, 1], "metallicFactor": 0, "roughnessFactor": 0.65}
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "material": 0}]}],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": material}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes},
            {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": nrm.nbytes},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pos),
                "type": "VEC3",
                "min": pos.min(0).tolist(),
                "max": pos.max(0).tolist(),
            },
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
        ],
    }
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(
            struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
        )  # glTF, v2, length
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)  # JSON chunk
        f.write(struct.pack("<II", len(blob), 0x004E4942) + blob)  # BIN chunk (float32, 4-aligned)
    return out


def buffer(doc: dict, mesh: Path, index: int) -> bytes:
    """The contents of a buffer of the glTF file MESH, whose JSON is DOC."""
    uri = doc["buffers"][index].get("uri")
    if uri is None:  # the GLB's own, after the JSON chunk and the header of its chunk
        data = mesh.read_bytes()
        return data[28 + struct.unpack_from("<I", data, 12)[0] :]
    if uri.startswith("data:"):
        return base64.b64decode(uri.partition(",")[2])
    return (mesh.parent / unquote(uri)).read_bytes()


def local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.reshape(node["matrix"], (4, 4)).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    turn = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m = np.eye(4)
    m[:3, :3] = np.array(turn) * node.get("scale", (1, 1, 1))
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def positions(mesh: Path) -> np.ndarray:
    """Every vertex of the glTF file MESH, placed by its node: nodes by index, their primitives, the
    vertices of each POSITION accessor as stored. The viewer finds a vertex's value by this order.
    ValueError for a file that stores positions other than as plain floats."""
    doc = document(mesh)
    nodes = doc.get("nodes", [])
    scene = doc["scenes"][doc.get("scene", 0)]
    world, queue = {}, [(i, np.eye(4)) for i in scene.get("nodes", [])]
    while queue:
        i, parent = queue.pop()
        world[i] = parent @ local_matrix(nodes[i])
        queue += [(child, world[i]) for child in nodes[i].get("children", [])]
    buffers: dict[int, bytes] = {}
    out = []
    for i in sorted(i for i in world if "mesh" in nodes[i]):
        for primitive in doc["meshes"][nodes[i]["mesh"]]["primitives"]:
            accessor = doc["accessors"][primitive["attributes"]["POSITION"]]
            view = doc["bufferViews"][accessor["bufferView"]] if "bufferView" in accessor else {}
            packed = "KHR_draco_mesh_compression" in primitive.get("extensions", {})
            if accessor["componentType"] != 5126 or "sparse" in accessor or packed or not view:
                raise ValueError(f"{mesh.name} does not store its positions as plain floats")
            if view.get("extensions"):
                raise ValueError(f"{mesh.name} is compressed")
            if view["buffer"] not in buffers:
                buffers[view["buffer"]] = buffer(doc, mesh, view["buffer"])
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            shape, strides = (accessor["count"], 3), (view.get("byteStride", 12), 4)
            out.append(
                apply(world[i], np.ndarray(shape, "<f4", buffers[view["buffer"]], start, strides))
            )
    return np.concatenate(out)


def write_error(pane: dict, mesh: Path, gt: Path, out: Path) -> Path | None:
    """The distance of every vertex of PANE's MESH, placed in the scene, to the ground truth GT, as
    a file below OUT that PANE then names; None, after printing why, if there is none."""
    try:
        import open3d  # noqa: F401
    except ImportError:
        print(f"no errors for {mesh}: open3d is not installed here", file=sys.stderr)
        return None
    try:
        points = apply(GLTF_TO_ZUP @ np.reshape(pane["matrix"], (4, 4)), positions(mesh))
    except ValueError as problem:
        print(f"no errors for {mesh}: {problem}", file=sys.stderr)
        return None
    truth = np.load(gt)
    error = surface_distance(truth["vertices"], truth["faces"], points)
    data = error.astype("<f4").tobytes()
    path = out / "errors" / f"{hashlib.sha256(data).hexdigest()[:16]}.f32"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    name = str(Path(pane["mesh"]).with_name("error.f32"))
    pane["error"] = {"name": name, "dtype": "f32", "shape": [len(error)]}
    return path


def label(method: dict) -> str:
    """Pane name from a run's method meta: its name and view count."""
    return f"{method['name']} {method['views']}v" if method.get("views") else method["name"]


def disambiguate(names: list[str], dirs: list[Path]) -> list[str]:
    """NAMES, where several runs share one, suffixed with the part of their DIRS that differs."""
    out = list(names)
    for name in set(names):
        idx = [i for i, n in enumerate(names) if n == name]
        if len(idx) < 2:
            continue
        parts = [dirs[i].parts for i in idx]
        pre = len(os.path.commonprefix(parts))
        suf = min(len(os.path.commonprefix([p[::-1] for p in parts])), min(map(len, parts)) - pre)
        for i, p in zip(idx, parts, strict=True):
            out[i] = f"{name} {'/'.join(p[pre : len(p) - suf])}".rstrip()
    return out


def pane(name: str, file: str, mesh: Path, to_scene: np.ndarray, metrics: dict | None) -> dict:
    m = ZUP_TO_GLTF @ to_scene @ GLTF_TO_ZUP
    geo, img = (metrics or {}).get("geometry", {}), (metrics or {}).get("images", {})
    scores = {
        "F@0.25": geo.get("fscore_0.25mm"),
        "F@0.25 vis": geo.get("fscore_0.25mm_visible"),
        "F@0.1 vis": geo.get("fscore_0.1mm_visible"),
        "CD mm": geo.get("chamfer_mm"),
        "off>30°": geo.get("normal_off_30deg"),
        "IoU": img.get("iou"),
        "PSNR": img.get("psnr"),
        "LPIPS": img.get("lpips"),
    }
    return {
        "name": name,
        "mesh": file,  # its name in files.json
        "gt": metrics is None,
        "matrix": m.ravel().tolist(),  # row-major
        "mb": round(mesh.stat().st_size / 2**20, 1),
        "maps": maps(mesh),
        "scores": {k: v for k, v in scores.items() if v is not None},
    }


def run_panes(paths: list[Path], files: dict[str, Path]) -> dict[str, list[dict]]:
    """Panes of the runs whose metrics.json are PATHS, by scene. Adds their meshes, and
    the files .gltf meshes refer to, to FILES as runs/<scene>/<i>/<name>."""
    runs: dict[str, list[tuple[Path, dict, Path]]] = {}
    for path in dict.fromkeys(p.resolve() for p in paths):
        metrics = json.loads(path.read_text())
        mesh = Path(metrics["mesh"]).resolve()
        if mesh.suffix.lower() not in (".glb", ".gltf"):
            print(
                f"skipping {path}: the viewer loads .glb and .gltf, not {mesh.name}",
                file=sys.stderr,
            )
        elif not mesh.exists():
            print(f"skipping {path}: mesh {mesh} not found", file=sys.stderr)
        elif problem := bundle(mesh)[1]:
            print(f"skipping {path}: {problem}", file=sys.stderr)
        else:
            runs.setdefault(metrics["scene"], []).append((path, metrics, mesh))
    by_scene = {}
    for scene, rows in runs.items():
        names = disambiguate(
            [label(m["method"]) for _, m, _ in rows], [p.parent for p, _, _ in rows]
        )
        by_scene[scene] = []
        for i, (name, (_, metrics, mesh)) in enumerate(zip(names, rows, strict=True)):
            folder = f"runs/{scene}/{i}"
            for file in bundle(mesh)[0]:
                files[f"{folder}/{os.path.relpath(file, mesh.parent)}"] = file
            matrix = np.array(metrics["alignment"]["matrix"])
            by_scene[scene].append(pane(name, f"{folder}/{mesh.name}", mesh, matrix, metrics))
    return by_scene


def order(p: dict) -> tuple:
    first = next((i for i, k in enumerate(FIRST) if p["name"].startswith(k)), len(FIRST))
    return first, p["name"].lower()


def build(paths: list[Path], scenes: Path, out: Path) -> dict:
    """Write OUT/manifest.json and OUT/files.json for the runs whose metrics.json are PATHS, whose
    scenes are SCENES/<scene>; return the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}  # by the name the manifest uses
    by_scene = run_panes(paths, files)
    assets = []
    for scene, panes in sorted(by_scene.items()):
        ref = scenes / scene / "reference"
        described = json.loads((ref / "scene.json").read_text())
        frames = described["frames"]
        c2w = np.array([f["c2w"] for f in frames])
        up = -c2w[:, :3, 1].mean(0)
        if (ref / "gt_mesh.npz").exists():
            v = np.load(ref / "gt_mesh.npz")["vertices"]
            for p in panes:
                if error := write_error(p, files[p["mesh"]], ref / "gt_mesh.npz", out):
                    files[p["error"]["name"]] = error
            if (ref / "gt_mesh.glb").exists():
                glb = ref / "gt_mesh.glb"
            else:
                glb = gt_glb(ref / "gt_mesh.npz", out / "gt" / f"{scene}.glb")
            files[f"gt/{scene}.glb"] = glb
            panes.append(pane("GT", f"gt/{scene}.glb", glb, np.eye(4), None))
        else:  # real scene without a ground-truth mesh: the object's SfM points
            import open3d as o3d

            v = np.asarray(o3d.io.read_point_cloud(str(ref / "points.ply")).points)
        lo, hi = np.percentile(v, 1, 0), np.percentile(v, 99, 0)
        # Turn the scene so the cameras' mean up is glTF +y, the axis the viewer orbits about.
        u = ZUP_TO_GLTF[:3, :3] @ up / np.linalg.norm(up)
        axis, cos = np.cross(u, [0, 1, 0]), u[1]
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        L = np.eye(4)
        # Rodrigues; fails only for cameras whose mean up points down
        L[:3, :3] = np.eye(3) + K + K @ K / (1 + cos)
        R = L[:3, :3] @ ZUP_TO_GLTF[:3, :3]
        for p in panes:
            p["matrix"] = (L @ np.reshape(p["matrix"], (4, 4))).ravel().tolist()
        panes.sort(key=order)
        views = json.loads((scenes / scene / "input" / "views.json").read_text())
        images = {
            f"scenes/{scene}/{n}.png": scenes / scene / "input" / "images" / f"{n}.png"
            for n in views["4"]
        }
        images = {name: path for name, path in images.items() if path.exists()}
        files |= images
        assets.append(
            {
                "scene": scene,
                "center": (R @ ((lo + hi) / 2)).tolist(),
                "radius": float(np.linalg.norm(hi - lo) / 2),
                "eye": (R @ c2w[[f["name"] for f in frames].index(views["4"][0]), :3, 3]).tolist(),
                "views": list(images),
                "units": described.get("units"),
                "panes": panes,
            }
        )
    manifest = {"assets": assets}
    real = {name: os.path.relpath(path.resolve(), out.resolve()) for name, path in files.items()}
    (out / "files.json").write_text(json.dumps(real, indent=1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "metrics", type=Path, nargs="+", help="metrics.json files written by benchmark.py score"
    )
    parser.add_argument(
        "--scenes", type=Path, required=True, help="directory holding the <scene> directories"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="directory to write into, below a --root of the viewer",
    )
    args = parser.parse_args(argv)
    assets = build(args.metrics, args.scenes, args.out)["assets"]
    print(f"{len(assets)} scenes, {sum(len(a['panes']) for a in assets)} panes in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
