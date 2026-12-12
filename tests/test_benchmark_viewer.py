"""Benchmark viewer (scripts/benchmark_viewer.py): a scored run must show where the ground truth is.

A wrong axis swap or matrix order would show every prediction beside or across the ground truth
without failing anything, so this checks placement end to end through the written files.
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


def _load_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_viewer.py"
    spec = importlib.util.spec_from_file_location("benchmark_viewer", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


viewer = _load_module()


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def _positions(glb: Path) -> np.ndarray:
    data = glb.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + n])
    acc = doc["accessors"][0]
    start = 20 + n + 8 + doc["bufferViews"][acc["bufferView"]]["byteOffset"]
    return np.frombuffer(data, np.float32, acc["count"] * 3, start).reshape(-1, 3)


def test_run_is_placed_onto_ground_truth(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    verts = rng.uniform(-10, 10, (40, 3)) + [0, 0, 15]
    faces = np.array([[i, i + 1, i + 2] for i in range(0, 39, 3)])
    ref = tmp_path / "scenes" / "fig" / "reference"
    ref.mkdir(parents=True)
    np.savez(ref / "gt_mesh.npz", vertices=verts, faces=faces)
    # Cameras orbit an up direction tilted 25 degrees off z; the viewer orbits about +y, so it
    # must turn that up onto +y.
    c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
    tilt_x = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    level = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # looks along +y, image down along -z
    frames = []
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 6, endpoint=False)):
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        c2w = np.eye(4)
        c2w[:3, :3] = tilt_x @ turn @ level
        c2w[:3, 3] = c2w[:3, :3] @ [0, 0, -80] + [0, 0, 15]
        frames.append({"name": f"{i:04d}", "c2w": c2w.tolist()})
    (ref / "scene.json").write_text(json.dumps({"frames": frames}))
    (tmp_path / "scenes" / "fig" / "input").mkdir()
    (tmp_path / "scenes" / "fig" / "input" / "views.json").write_text(
        json.dumps({"4": ["0000", "0001", "0002", "0003"]})
    )

    # The run's mesh is the ground truth in a frame of its own; its alignment maps it back.
    to_scene = np.eye(4)
    to_scene[:3, :3] = 2.5 * _rotation(2)
    to_scene[:3, 3] = [3, -4, 7]
    run = tmp_path / "runs" / "fig"
    run.mkdir(parents=True)
    own = (verts - to_scene[:3, 3]) @ np.linalg.inv(to_scene[:3, :3]).T
    np.savez(run / "own.npz", vertices=own, faces=faces)
    mesh = viewer.gt_glb(run / "own.npz", run / "mesh.glb")
    metrics = {
        "scene": "fig",
        "mesh": str(mesh),
        "method": {"name": "m", "views": 4},
        "alignment": {"matrix": to_scene.tolist()},
        "images": {"iou": 0.9},
    }
    (run / "score").mkdir()
    (run / "score" / "metrics.json").write_text(json.dumps(metrics))

    out = tmp_path / "view"
    viewer.build([run / "score" / "metrics.json"], tmp_path / "scenes", out)
    asset = json.loads((out / "manifest.json").read_text())["assets"][0]
    panes = {p["name"]: p for p in asset["panes"]}
    assert set(panes) == {"GT", "m 4v"}
    placed = {}
    for name, p in panes.items():
        m = np.reshape(p["matrix"], (4, 4))
        placed[name] = _positions(out / p["url"]) @ m[:3, :3].T + m[:3, 3]
    np.testing.assert_allclose(placed["m 4v"], placed["GT"], atol=1e-3)
    # the cameras' up, in the GT file's y-up axes, ends up on the viewer's +y
    up = viewer.ZUP_TO_GLTF[:3, :3] @ tilt_x @ [0, 0, 1]
    gt = np.reshape(panes["GT"]["matrix"], (4, 4))
    np.testing.assert_allclose(gt[:3, :3] @ up, [0, 1, 0], atol=1e-9)

    # A rebuild replaces the links without touching what they point to; an --out that holds
    # real runs/ (here the benchmark root) is refused.
    viewer.build([run / "score" / "metrics.json"], tmp_path / "scenes", out)
    with pytest.raises(SystemExit):
        viewer.build([run / "score" / "metrics.json"], tmp_path / "scenes", tmp_path)
    assert mesh.exists() and (ref / "gt_mesh.npz").exists()
