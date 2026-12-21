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
"""Side-by-side 3D viewer of scored benchmark runs (docs/benchmark.md, "Viewing results").

Writes OUT/index.html, OUT/manifest.json and OUT/files.json (where the files the manifest names
are). The manifest holds, per scene, the ground truth and every run given, each
with the 4x4 matrix that places its mesh in the scene frame (the alignment `benchmark.py score`
fitted, moved from Blender's z-up into glTF's y-up), its scores and the texture maps it carries.
Meshes are linked into OUT, not copied; serve it with `python -m http.server -d OUT`.

The script header matches scripts/benchmark.py's, so both share one environment.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "viewer" / "backend"))
from mini_mesh_viewer.gltf import maps, references  # noqa: E402

PAGE = Path(__file__).with_name("benchmark_viewer.html")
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


def pane(name: str, url: str, mesh: Path, to_scene: np.ndarray, metrics: dict | None) -> dict:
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
        "url": url,
        "mesh": unquote(url),  # its name in files.json
        "gt": metrics is None,
        "matrix": m.ravel().tolist(),  # row-major
        "mb": round(mesh.stat().st_size / 2**20, 1),
        "maps": maps(mesh),
        "scores": {k: v for k, v in scores.items() if v is not None},
    }


def link(target: Path, at: Path) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    at.symlink_to(target, target_is_directory=target.is_dir())


def run_panes(paths: list[Path], out: Path) -> dict[str, list[dict]]:
    """Panes of the runs whose metrics.json are PATHS, by scene; each run's mesh directory is
    linked as OUT/runs/<scene>/<i>, so .gltf files keep their textures."""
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
        else:
            runs.setdefault(metrics["scene"], []).append((path, metrics, mesh))
    by_scene = {}
    for scene, rows in runs.items():
        names = disambiguate(
            [label(m["method"]) for _, m, _ in rows], [p.parent for p, _, _ in rows]
        )
        by_scene[scene] = []
        for i, (name, (_, metrics, mesh)) in enumerate(zip(names, rows, strict=True)):
            link(mesh.parent, out / "runs" / scene / str(i))
            url = f"runs/{quote(scene)}/{i}/{quote(mesh.name)}"
            matrix = np.array(metrics["alignment"]["matrix"])
            by_scene[scene].append(pane(name, url, mesh, matrix, metrics))
    return by_scene


def order(p: dict) -> tuple:
    first = next((i for i, k in enumerate(FIRST) if p["name"].startswith(k)), len(FIRST))
    return first, p["name"].lower()


def files(manifest: dict, out: Path) -> dict[str, str]:
    """Every file MANIFEST names, with the textures its meshes refer to, by its path below OUT:
    where it really is, relative to OUT."""
    names = []
    for asset in manifest["assets"]:
        names += asset["views"]
        for p in asset["panes"]:
            base = p["mesh"].rpartition("/")[0]
            names += [p["mesh"], *(f"{base}/{name}" for name in references(out / p["mesh"]))]
    real = {name: (out / name).resolve() for name in names if (out / name).exists()}
    return {name: os.path.relpath(path, out.resolve()) for name, path in real.items()}


def build(paths: list[Path], scenes: Path, out: Path) -> dict:
    """Write OUT/index.html and OUT/manifest.json for the runs whose metrics.json are PATHS, whose
    scenes are SCENES/<scene>; return the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    stale = [d for d in (out / "runs", out / "scenes") if d.exists()]
    if stale and not (out / "manifest.json").exists():
        names = " and ".join(f"{d.name}/" for d in stale)
        raise SystemExit(f"{out} holds {names} that no viewer build wrote; pick another --out")
    for d in stale:  # the links of an earlier build; rmtree removes links without following them
        shutil.rmtree(d)
    by_scene = run_panes(paths, out)
    assets = []
    for scene, panes in sorted(by_scene.items()):
        link((scenes / scene).resolve(), out / "scenes" / scene)
        ref = scenes / scene / "reference"
        frames = json.loads((ref / "scene.json").read_text())["frames"]
        c2w = np.array([f["c2w"] for f in frames])
        up = -c2w[:, :3, 1].mean(0)
        if (ref / "gt_mesh.npz").exists():
            v = np.load(ref / "gt_mesh.npz")["vertices"]
            if (ref / "gt_mesh.glb").exists():
                glb, url = ref / "gt_mesh.glb", f"scenes/{quote(scene)}/reference/gt_mesh.glb"
            else:
                glb, url = (
                    gt_glb(ref / "gt_mesh.npz", out / "gt" / f"{scene}.glb"),
                    f"gt/{quote(scene)}.glb",
                )
            panes.append(pane("GT", url, glb, np.eye(4), None))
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
        assets.append(
            {
                "scene": scene,
                "center": (R @ ((lo + hi) / 2)).tolist(),
                "radius": float(np.linalg.norm(hi - lo) / 2),
                "eye": (R @ c2w[[f["name"] for f in frames].index(views["4"][0]), :3, 3]).tolist(),
                "views": [f"scenes/{scene}/input/images/{n}.png" for n in views["4"]],
                "panes": panes,
            }
        )
    manifest = {"assets": assets}
    (out / "files.json").write_text(json.dumps(files(manifest, out), indent=1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.copyfile(PAGE, out / "index.html")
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
        "--out", type=Path, required=True, help="directory to write the viewer into"
    )
    args = parser.parse_args(argv)
    assets = build(args.metrics, args.scenes, args.out)["assets"]
    print(f"{len(assets)} scenes, {sum(len(a['panes']) for a in assets)} panes in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
