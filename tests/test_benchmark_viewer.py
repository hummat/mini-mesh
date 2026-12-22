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
    files = json.loads((out / "files.json").read_text())
    panes = {p["name"]: p for p in asset["panes"]}
    assert set(panes) == {"GT", "m 4v"}
    placed = {}
    for name, p in panes.items():
        m = np.reshape(p["matrix"], (4, 4))
        placed[name] = _positions(out / files[p["mesh"]]) @ m[:3, :3].T + m[:3, 3]
    np.testing.assert_allclose(placed["m 4v"], placed["GT"], atol=1e-3)
    # the cameras' up, in the GT file's y-up axes, ends up on the viewer's +y
    up = viewer.ZUP_TO_GLTF[:3, :3] @ tilt_x @ [0, 0, 1]
    gt = np.reshape(panes["GT"]["matrix"], (4, 4))
    np.testing.assert_allclose(gt[:3, :3] @ up, [0, 1, 0], atol=1e-9)


def test_a_run_whose_mesh_refers_elsewhere_is_left_out(tmp_path: Path, capsys) -> None:
    metrics = []
    for i, uri in enumerate(("https://example.org/a.png", "../secret.png", "a.png")):
        run = tmp_path / str(i)
        run.mkdir()
        (run / "a.png").touch()
        (tmp_path / "secret.png").touch()
        doc = {"asset": {"version": "2.0"}, "images": [{"uri": uri}]}
        (run / "mesh.gltf").write_text(json.dumps(doc))
        meta = {"scene": "fig", "mesh": str(run / "mesh.gltf"), "method": {"name": str(i)}}
        (run / "metrics.json").write_text(
            json.dumps({**meta, "alignment": {"matrix": np.eye(4).tolist()}})
        )
        metrics.append(run / "metrics.json")
    files: dict[str, Path] = {}
    panes = viewer.run_panes(metrics, files)
    assert [p["name"] for p in panes["fig"]] == ["2"]
    assert sorted(files) == ["runs/fig/0/a.png", "runs/fig/0/mesh.gltf"]
    assert "example.org" in capsys.readouterr().err


def test_vertices_are_read_in_node_order_and_placed_by_every_parent(tmp_path: Path) -> None:
    points = np.arange(18, dtype="<f4").reshape(6, 3)
    interleaved = np.zeros((6, 6), "<f4")  # each position followed by a normal
    interleaved[:, :3] = points
    (tmp_path / "a mesh.bin").write_bytes(b"\0" * 4 + interleaved.tobytes())
    half = np.sqrt(0.5)
    doc = {
        "scenes": [{"nodes": [2]}],
        "nodes": [
            {"mesh": 1, "translation": [0, 0, 5]},
            {"mesh": 0},
            {"children": [1, 0], "scale": [2, 2, 2], "rotation": [0, 0, half, half]},
            {"mesh": 0},  # in no scene, so nothing shows it
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}}]},
            {"primitives": [{"attributes": {"POSITION": 1}}, {"attributes": {"POSITION": 0}}]},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 4, "type": "VEC3"},
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 4, "byteLength": 144, "byteStride": 24}],
        "buffers": [{"uri": "a%20mesh.bin", "byteLength": 148}],
    }
    (tmp_path / "mesh.gltf").write_text(json.dumps(doc))

    def turned(p: np.ndarray) -> np.ndarray:  # a quarter turn about z, then twice the size
        return 2 * np.stack([-p[:, 1], p[:, 0], p[:, 2]], 1)

    lifted = [*(points[2:] + [0, 0, 5]), *(points[:2] + [0, 0, 5])]
    expected = np.concatenate([turned(np.array(lifted)), turned(points[:2])])
    np.testing.assert_allclose(viewer.positions(tmp_path / "mesh.gltf"), expected, atol=1e-5)

    doc["accessors"][0]["componentType"] = 5123  # quantised
    (tmp_path / "mesh.gltf").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="plain floats"):
        viewer.positions(tmp_path / "mesh.gltf")


def test_the_fixture_holds_the_distance_of_each_vertex_to_the_ground_truth() -> None:
    pytest.importorskip("open3d")
    folder = Path(__file__).resolve().parents[1] / "viewer" / "fixture" / "data" / "comparison"
    panes = json.loads((folder / "manifest.json").read_text())["assets"][0]["panes"]

    def placed(pane: dict) -> np.ndarray:
        m = np.reshape(pane["matrix"], (4, 4))
        return _positions(folder / pane["mesh"]) @ m[:3, :3].T + m[:3, 3]

    truth, *runs = panes
    corners = placed(truth)  # the ground truth is written as separate triangles
    triangles = np.arange(len(corners)).reshape(-1, 3)
    assert len(runs) == 2
    for run in runs:
        stored = np.fromfile(folder / run["error"]["name"], "<f4")
        expected = viewer.surface_distance(corners, triangles, placed(run))
        np.testing.assert_allclose(stored, expected, atol=2e-5)
