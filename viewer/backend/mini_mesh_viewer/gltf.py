"""What the viewer needs to know about a mesh file without loading its geometry. Standard library
only: scripts/benchmark_viewer.py uses it in its own environment."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from urllib.parse import unquote


def document(path: Path) -> dict:
    """The JSON of a .glb or .gltf file; ValueError when it holds none."""
    with path.open("rb") as f:
        if path.suffix.lower() != ".glb":
            return json.load(f)
        header = f.read(20)
        if len(header) < 20 or header[:4] != b"glTF":
            raise ValueError(f"{path.name} is not a GLB file")
        return json.loads(f.read(struct.unpack_from("<I", header, 12)[0]))


def maps(path: Path) -> list[str]:
    """Texture maps the materials of a .glb or .gltf file carry."""
    found = set()
    for material in document(path).get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        found |= {"base"} if "baseColorTexture" in pbr else set()
        found |= {"metal-rough"} if "metallicRoughnessTexture" in pbr else set()
        found |= {"normal"} if "normalTexture" in material else set()
    return sorted(found)


def references(path: Path) -> list[str]:
    """Files a mesh or material file names, as written in it: a glTF's buffers and images, an
    OBJ's material libraries, an MTL's textures."""
    suffix = path.suffix.lower()
    if suffix in (".glb", ".gltf"):
        doc = document(path)
        uris = [item.get("uri") for key in ("buffers", "images") for item in doc.get(key, [])]
        return [unquote(uri) for uri in uris if uri and not uri.startswith("data:")]
    names = []
    if suffix in (".obj", ".mtl"):
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                key, _, value = line.strip().partition(" ")
                if suffix == ".obj":
                    if key == "mtllib":
                        names.append(value.strip())
                    elif key == "v":  # libraries are named before the geometry
                        break
                elif key.startswith("map_") or key in ("bump", "norm", "disp"):
                    names.append(value.split()[-1])  # options come before the file name
    return names
