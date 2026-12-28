"""What the viewer needs to know about a mesh file without loading its geometry. Standard library
only: scripts/benchmark_viewer.py uses it in its own environment."""

from __future__ import annotations

import json
import posixpath
import re
import struct
from collections.abc import Collection
from pathlib import Path
from typing import IO, Any
from urllib.parse import unquote


def document(path: Path) -> dict:
    """The JSON of a .glb or .gltf file; ValueError when it holds none."""
    with path.open("rb") as f:
        return parse(f, path.name)


def parse(f: IO[bytes], name: str) -> dict:
    """The JSON of the .glb or .gltf file NAME, read from F."""
    if not name.lower().endswith(".glb"):
        doc = json.load(f)
    else:
        header = f.read(20)
        if len(header) < 20 or header[:4] != b"glTF":
            raise ValueError(f"{name} is not a GLB file")
        doc = json.loads(f.read(struct.unpack_from("<I", header, 12)[0]))
    if not isinstance(doc, dict):
        raise ValueError(f"{name} holds no glTF document")
    return doc


def uses_draco(f: IO[bytes], name: str) -> bool:
    """Whether the .glb or .gltf file NAME, read from F, holds Draco-compressed geometry."""
    used = parse(f, name).get("extensionsUsed", [])
    return isinstance(used, list) and "KHR_draco_mesh_compression" in used


def _objects(doc: dict, key: str) -> list[dict[str, Any]]:
    """The list of objects DOC has under KEY, empty when there is none."""
    items = doc.get(key, [])
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"the glTF's {key} are not a list of objects")
    return items


def real_size_scale(path: Path) -> float:
    """What scripts/round_base.py multiplied the model in a .glb or .gltf file by to give it its
    real size; 1 for a model as it was trained."""
    asset = document(path).get("asset", {})
    extras = asset.get("extras", {}) if isinstance(asset, dict) else None
    scale = extras.get("mini_mesh_scale", 1.0) if isinstance(extras, dict) else None
    if not isinstance(scale, int | float) or not 0 < scale < float("inf"):
        raise ValueError(f"{path.name} records no usable mini_mesh_scale")
    return float(scale)


def maps(path: Path) -> list[str]:
    """Texture maps the materials of a .glb or .gltf file carry."""
    found = set()
    for material in _objects(document(path), "materials"):
        pbr = material.get("pbrMetallicRoughness", {})
        if not isinstance(pbr, dict):
            raise ValueError("a glTF material is malformed")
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
        uris = [item.get("uri") for key in ("buffers", "images") for item in _objects(doc, key)]
        if not all(uri is None or isinstance(uri, str) for uri in uris):
            raise ValueError("a glTF URI is not a text")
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
                elif value and (key.startswith("map_") or key in ("bump", "norm", "disp")):
                    names.append(value.split()[-1])  # options come before the file name
    return names


def _leaves(name: str) -> bool:
    """Whether a browser would fetch the reference NAME from elsewhere: it is a URL, absolute, or
    leads above the file's directory."""
    name = name.replace("\\", "/")
    url = re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", name) is not None
    return url or posixpath.normpath(name).startswith(("/", ".."))


def bundle(main: Path) -> tuple[list[Path], str | None]:
    """MAIN with every file it references, directly or through an MTL, and what is wrong with
    them: a reference that is missing or leads out of MAIN's directory."""
    base = main.parent
    files, queue, problem = [main], [main], None
    while queue:
        for name in references(queue.pop()):
            path = base / name
            if _leaves(name) or not path.resolve().is_relative_to(base.resolve()):
                problem = f"{main.name} refers to {name}, outside its directory"
            elif not path.is_file():
                problem = f"{main.name} refers to {name}, which does not exist"
            elif path not in files:
                files.append(path)
                queue.append(path)
    return files, problem


def check_listed(name: str, path: Path, names: Collection[str]) -> None:
    """ValueError unless every file that the mesh at PATH, called NAME, refers to is in NAMES."""
    for ref in references(path):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), ref))
        if _leaves(ref) or target not in names:
            raise ValueError(f"{name} refers to {ref}, which is not listed with it")
