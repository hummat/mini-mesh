#!/usr/bin/env python3
"""Even out the normals of a GLB across shallow edges, in place: smooth_normals.py MODEL.glb

Ordered with few faces, a generator's round parts are made of flat patches, each many triangles
wide, and the normals follow the patches: a bell looks cut like a gem. Here each normal takes on
its neighbours' in ROUNDS rounds, the less the more they differ, so patches a few degrees apart
flow into each other and real edges stay. The vertices stay where they are.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

SHALLOW = np.radians(15)  # at this angle a neighbour counts about a third
ROUNDS = 10  # reach across a patch; 40 began to flatten small parts of a fire engine
TYPES = {5123: "<u2", 5125: "<u4", 5126: "<f4"}


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)


def smoothed(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A normal for each of POINTS; those at the same place, as along texture seams, share one."""
    places, place = np.unique(points, axis=0, return_inverse=True)
    place = place.ravel()  # NumPy 2.0 returns it as a column
    faces, count = place[faces], len(places)

    def gather(at: np.ndarray, values: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(at, values[:, k], count) for k in range(3)], 1)

    a, b, c = (places[faces[:, k]].astype(float) for k in range(3))
    normals = unit(gather(faces.ravel(), np.repeat(np.cross(b - a, c - a), 3, 0)))
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    ends = np.concatenate([edges[:, 0], edges[:, 1]])
    others = np.concatenate([edges[:, 1], edges[:, 0]])
    for _ in range(ROUNDS):
        there = normals[others]
        angle = np.arccos(np.clip((normals[ends] * there).sum(1), -1, 1))
        normals = unit(normals + gather(ends, np.exp(-((angle / SHALLOW) ** 2))[:, None] * there))
    return normals[place]


def smooth_normals(glb: Path) -> None:
    """Replace the normals in GLB; a mesh without plain ones, such as a compressed copy, stays."""
    data = bytearray(glb.read_bytes())
    length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + length])

    def values(index: int) -> np.ndarray | None:
        accessor = document["accessors"][index]
        view = document["bufferViews"][accessor.get("bufferView", 0)]
        width = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
        if accessor["componentType"] not in TYPES or view.get("byteStride") or "extensions" in view:
            return None
        start = 28 + length + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        kind = TYPES[accessor["componentType"]]
        return np.frombuffer(data, kind, accessor["count"] * width, start).reshape(-1, width)

    for mesh in document.get("meshes", []):
        for part in mesh["primitives"]:
            names = part["attributes"]
            if "NORMAL" not in names or "indices" not in part:
                continue
            points, normals = values(names["POSITION"]), values(names["NORMAL"])
            corners = values(part["indices"])
            if points is None or normals is None or corners is None:
                continue
            normals[:] = smoothed(points, corners.reshape(-1, 3).astype(np.int64))
    glb.write_bytes(data)


if __name__ == "__main__":
    smooth_normals(Path(sys.argv[1]))
