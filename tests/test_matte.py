"""Tests for scripts/matte.py, the matt paint of `export --matte`."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "matte", Path(__file__).resolve().parents[1] / "scripts" / "matte.py"
)
assert SPEC and SPEC.loader
matte = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(matte)

TRAINED = {
    "baseColorTexture": {"index": 0},
    "metallicRoughnessTexture": {"index": 1},
    "roughnessFactor": 1.0,
}


def _write(path: Path, binary: bytes) -> None:
    document = {"asset": {"version": "2.0"}, "materials": [{"pbrMetallicRoughness": TRAINED}]}
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    chunk = struct.pack("<I4s", len(binary), b"BIN\0") + binary
    header = struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(chunk))
    path.write_bytes(header + struct.pack("<I4s", len(text), b"JSON") + text + chunk)


def _material(path: Path) -> dict:
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    assert struct.unpack_from("<I", data, 8)[0] == len(data)
    return json.loads(data[20 : 20 + length])["materials"][0]


def test_matt_paint_keeps_the_geometry_and_can_be_taken_back(tmp_path: Path) -> None:
    mesh = tmp_path / "mesh.glb"
    _write(mesh, b"geometry")

    matte.main([str(mesh)])

    assert _material(mesh)["pbrMetallicRoughness"] == {
        "baseColorTexture": {"index": 0},
        "metallicFactor": 0.0,
        "roughnessFactor": 0.72,
    }
    assert mesh.read_bytes().endswith(b"geometry")
    # asked again, the file stays as it is, so what was made from it stays current
    os.utime(mesh, (1, 1))
    matte.main([str(mesh)])
    assert mesh.stat().st_mtime == 1

    matte.main([str(mesh), "--off"])

    assert _material(mesh) == {"pbrMetallicRoughness": TRAINED}
