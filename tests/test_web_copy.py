"""The compressed copy of a mesh keeps its triangles and its detail."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from mini_mesh_viewer.web_copy import find_tool, write_web_copy

REPO = Path(__file__).resolve().parents[1]
TOOL = find_tool(REPO)


def write_glb(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    points, corners = vertices.astype("<f4").tobytes(), faces.astype("<u4").tobytes()
    bounds = {"min": vertices.min(0).tolist(), "max": vertices.max(0).tolist()}
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3"}
            | bounds,
            {"bufferView": 1, "componentType": 5125, "count": faces.size, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(points)},
            {"buffer": 0, "byteOffset": len(points), "byteLength": len(corners)},
        ],
        "buffers": [{"byteLength": len(points) + len(corners)}],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    size = 12 + 8 + len(text) + 8 + len(points) + len(corners)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, size)
        + struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(points) + len(corners), b"BIN\0")
        + points
        + corners
    )


def document(glb: Path) -> dict:
    data = glb.read_bytes()
    return json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])


@pytest.mark.slow
@pytest.mark.skipif(TOOL is None, reason="needs Node and glTF Transform (npm ci in viewer/web)")
def test_a_flat_dense_mesh_keeps_every_triangle(tmp_path: Path) -> None:
    """Flat, so that any simplifier would take it down to a handful of triangles."""
    assert TOOL
    y, x = np.mgrid[0:41, 0:41] / 40
    a = (np.arange(40)[:, None] * 41 + np.arange(40)).ravel()
    faces = np.concatenate([np.stack([a, a + 1, a + 42], 1), np.stack([a, a + 42, a + 41], 1)])
    write_glb(tmp_path / "mesh.glb", np.stack([x, y, 0 * x], 2).reshape(-1, 3), faces)
    write_web_copy(TOOL, tmp_path / "mesh.glb", tmp_path / "mesh.web.glb", texture_size=2048)

    made = document(tmp_path / "mesh.web.glb")
    primitives = [p for m in made["meshes"] for p in m["primitives"]]
    assert sum(made["accessors"][p["indices"]]["count"] for p in primitives) == faces.size
    assert "EXT_meshopt_compression" in made["extensionsRequired"]


def test_the_image_and_the_viewer_lock_the_same_tool() -> None:
    locks = REPO / "viewer/web/package-lock.json", REPO / "docker/gltf-transform/package-lock.json"
    name = "node_modules/@gltf-transform/cli"
    a, b = (json.loads(lock.read_text())["packages"][name]["version"] for lock in locks)
    assert a == b
