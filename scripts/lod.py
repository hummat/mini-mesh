#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "pillow>=10",
#     "pymeshlab>=2023.12",
#     "scipy>=1.11",
# ]
# ///
"""Coarser copies of a finished mesh, for levels of detail (`export --lod`).

Each level is simplified from the finished mesh itself, so the levels lie exactly on each other and
share its textures and their layout; nothing is baked again. Only parts with a texture are reduced:
flat parts, such as the exact round base of round_base.py, are light already and stay as they are.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_base import Part, parts_of, read_glb, write_glb  # noqa: E402


def simplified(part: Part, faces: int) -> Part:
    """PART with about FACES triangles, its texture coordinates kept."""
    import pymeshlab

    position = part.attributes["POSITION"]
    stored = part.attributes["TEXCOORD_0"]
    uv = stored.astype(np.float64)
    if "TEXCOORD_0" in part.normalized:
        uv /= np.iinfo(stored.dtype).max
    # A texture seam stores a position twice; the simplification needs it once, with UVs per corner.
    welded, inverse = np.unique(position, axis=0, return_inverse=True)
    meshes = pymeshlab.MeshSet()
    # MeshLab keeps texture coordinates through the simplification only of a mesh that names a
    # texture, which an OBJ with a material does (the picture itself is never looked at).
    with tempfile.TemporaryDirectory() as folder:
        obj = Path(folder) / "part.obj"
        (obj.parent / "part.mtl").write_text("newmtl m\nmap_Kd part.png\n")
        Image.new("RGB", (4, 4)).save(obj.parent / "part.png")
        with obj.open("w") as out:
            out.write("mtllib part.mtl\nusemtl m\n")
            np.savetxt(out, welded, "v %.9g %.9g %.9g")
            np.savetxt(out, uv[part.faces].reshape(-1, 2), "vt %.9g %.9g")
            corner = np.arange(3 * len(part.faces)).reshape(-1, 3) + 1
            faced = np.stack([inverse[part.faces] + 1, corner], -1).reshape(len(part.faces), 6)
            np.savetxt(out, faced, "f %d/%d %d/%d %d/%d")
        meshes.load_new_mesh(str(obj))
        meshes.meshing_decimation_quadric_edge_collapse_with_texture(
            targetfacenum=faces,
            qualitythr=0.5,
            extratcoordw=1.0,
            preserveboundary=True,
            preservenormal=True,
        )
    result = meshes.current_mesh()
    vertices = result.vertex_matrix().astype(np.float32)
    triangles = result.face_matrix().astype(np.int64)
    corners = result.wedge_tex_coord_matrix().astype(np.float32)

    # One vertex for every position and texture coordinate that occur together.
    keys = np.column_stack([triangles.reshape(-1), corners.view(np.uint32)])
    unique, index = np.unique(keys, axis=0, return_inverse=True)
    of = unique[:, 0].astype(np.int64)
    attributes = {
        "POSITION": vertices[of],
        "TEXCOORD_0": unique[:, 1:].astype(np.uint32).view(np.float32),
    }
    if "NORMAL" in part.attributes:  # smooth across seams, as the full mesh is
        a, b, c = (vertices[triangles[:, i]] for i in range(3))
        normals = np.zeros_like(vertices)
        cross = np.cross(b - a, c - a)
        for corner in range(3):
            np.add.at(normals, triangles[:, corner], cross)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        attributes["NORMAL"] = normals[of]
    return replace(
        part,
        attributes=attributes,
        faces=index.reshape(-1, 3),
        normalized=set(),
    )


def textured(doc: dict, part: Part) -> bool:
    material = {} if part.material is None else doc["materials"][part.material]
    return "baseColorTexture" in material.get("pbrMetallicRoughness", {})


def levels(mesh: Path, counts: list[int]) -> list[Path]:
    """<mesh>.lod<count>.glb for every one of the COUNTS below the mesh's own triangles."""
    doc, blob = read_glb(mesh)
    parts = parts_of(doc, blob)
    reducible = [i for i, p in enumerate(parts) if textured(doc, p)]
    have = sum(len(p.faces) for p in parts)
    detailed = sum(len(parts[i].faces) for i in reducible)
    written = []
    for count in sorted(set(counts), reverse=True):
        output = mesh.with_name(f"{mesh.stem}.lod{count}.glb")
        wanted = count - (have - detailed)
        if count >= have or wanted < 4 * len(reducible) or not reducible:
            print(f"[INFO]: No level of {count} triangles: {mesh.name} has {have}")
            continue
        reduced = list(parts)
        for i in reducible:
            reduced[i] = simplified(parts[i], round(wanted * len(parts[i].faces) / detailed))
        # the parts' positions are stored ones, so their nodes keep their matrices
        write_glb(output, doc, blob, reduced, doc.get("materials", []))
        total = sum(len(p.faces) for p in reduced)
        print(f"[INFO]: level of {total} triangles -> {output}")
        written.append(output)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Coarser copies of a textured mesh.")
    parser.add_argument("mesh", type=Path, help="The finished GLB")
    parser.add_argument("counts", type=int, nargs="+", help="Triangles of each level")
    args = parser.parse_args(argv)
    levels(args.mesh, args.counts)


if __name__ == "__main__":
    main()
