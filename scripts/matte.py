#!/usr/bin/env python3
"""Give a textured GLB plain matt paint, in place: metalness 0 and roughness 0.72.

Training takes much of a painted surface for metal, so a figure shines like copper under a lamp. The
maps stay in the file, and `--off` brings the trained values back. Only the JSON part of the GLB
changes, so geometry and textures stay byte for byte.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from collections.abc import Callable
from pathlib import Path

ROUGHNESS = 0.72
# What a material had before, in its `extras`, which glTF tools keep.
TRAINED = "mini_mesh_trained_pbr"


def edit_glb(glb: Path, change: Callable[[dict], None]) -> None:
    """Let CHANGE edit the GLB's JSON document; the binary part stays as it is. A document that
    CHANGE leaves alone leaves the file alone, its time of change included."""
    data = glb.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{glb} is not a GLB")
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    before = json.dumps(document)
    change(document)
    if json.dumps(document) == before:
        return
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + length :]
    part = glb.with_name(glb.name + ".part")
    with part.open("wb") as file:
        file.write(struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(rest)))
        file.write(struct.pack("<I4s", len(text), b"JSON") + text + rest)
    part.replace(glb)


def matte(document: dict) -> None:
    for material in document.get("materials", []):
        extras = material.get("extras", {})
        if TRAINED in extras:
            continue
        trained = material.get("pbrMetallicRoughness", {})
        material["extras"] = extras | {TRAINED: trained}
        paint = {k: v for k, v in trained.items() if k != "metallicRoughnessTexture"}
        material["pbrMetallicRoughness"] = paint | {
            "metallicFactor": 0.0,
            "roughnessFactor": ROUGHNESS,
        }


def opaque(document: dict) -> None:
    """Draw every material solid: Tripo marks its paint as see-through, and a viewer that blends it
    shows the far side of the figure through the near one."""
    for material in document.get("materials", []):
        if material.get("alphaMode") == "BLEND":
            del material["alphaMode"]


def trained(document: dict) -> None:
    for material in document.get("materials", []):
        extras = material.get("extras", {})
        if TRAINED in extras:
            material["pbrMetallicRoughness"] = extras.pop(TRAINED)
            if not extras:
                del material["extras"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mesh", type=Path, nargs="+", help="Textured .glb")
    parser.add_argument("--off", action="store_true", help="Bring the trained values back")
    args = parser.parse_args(argv)
    paint = "as trained" if args.off else f"matt (metalness 0, roughness {ROUGHNESS})"
    for mesh in args.mesh:
        before = mesh.stat()
        edit_glb(mesh, trained if args.off else matte)
        if mesh.stat().st_mtime_ns != before.st_mtime_ns:
            # New paint is not a new mesh: what was made from it stays current, but its picture
            # sheet shows the old paint.
            os.utime(mesh, ns=(before.st_atime_ns, before.st_mtime_ns))
            mesh.with_suffix(".sheet.jpg").unlink(missing_ok=True)
        print(f"[INFO]: paint of {mesh} is {paint}")


if __name__ == "__main__":
    main()
