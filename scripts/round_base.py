#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "pillow>=10",
#     "scipy>=1.11",
# ]
# ///
"""Replace the plain rim and underside of a miniature's round base by exact ones (GLB in, GLB out).

1. Fit. The base is a truncated cone at one end of the model. A RANSAC circle on the points whose
   normals are level finds it through holes and spikes; a robust least-squares fit then settles the
   axis (tilt), centre, radius and taper. The wall heights say where it starts and ends. Without a
   well-fitting round base the script leaves the file alone and exits with status 3.
2. Replace. Faces of the old wall, underside and skirt go. What stands above the base stays as it
   is, and so do the ground inside the rim, however low it dips, and everything that overhangs the
   rim. Edges of the kept part are pulled just inside the new base, so no gap shows, and closed
   under its top. The new base is a closed lathe profile; inside the rim its top is a dish.
3. Colour. The new base has one colour and roughness: the median of the old rim wall.

The kept part keeps its textures, materials (byte for byte), UVs, normals and tangents.
`--diameter` scales the model so that the base has that lower diameter in millimetres (glTF units
are metres). With `--frame` (the run's mesh_frame.json) the photos' silhouettes check the size and
correct it where they disagree with the mesh.

The GLB reader and writer handle what the export and common model generators write. They are our
own because the libraries in the image do not keep the textures: trimesh encodes them again (JPEG
loses quality) and drops tangents, open3d writes none, pymeshlab writes no GLB.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_frame  # noqa: E402

REFUSED = 3

WALL_LEVEL = 0.6  # |normal . axis| below this is a wall
RANSAC_TOL = 0.05  # of the radius
SECTORS = 72  # ways round the axis
MAX_RESIDUAL = 0.012  # median distance of the wall from the cone, over the radius
MIN_TAPER, MAX_TAPER = -0.8, 0.1  # radius change per height
MIN_RECESS = 0.04  # the new top lies at least this share of the height under the rim
ROUNDING = 0.07  # radius of the new base's edges, share of its height
# Share of the height: inside its rim the new top is a dish with this floor, under any modelled
# ground however far it dips; the closures of the cuts lie just below it, unseen.
FLOOR, CLOSURE = 0.1, 0.08
WALL_TOL = 0.03  # of the radius: how far outside the cone still counts as old wall
# Tilt against the photos, rise over run: straightened from one degree, not believed over six.
MIN_TILT, MAX_TILT = 0.0175, 0.105
AXES = {s + n: (-1 if s else 1) * np.eye(3)[i] for i, n in enumerate("xyz") for s in ("", "-")}


class Refused(Exception):
    """No round base fits the model well."""


def unit_rows(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)


# ---- GLB ----

COMPONENTS = {5120: np.int8, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


@dataclass
class Part:
    """One triangle primitive of the scene."""

    name: str
    attributes: dict[str, np.ndarray]  # as stored, by glTF name; POSITION in the node's frame
    faces: np.ndarray  # (n, 3) int64
    material: int | None
    normalized: set[str]  # attributes whose integers stand for fractions
    matrix: np.ndarray  # (4, 4) node to world
    position: np.ndarray  # POSITION in world coordinates

    def to_local(self, world: np.ndarray) -> np.ndarray:
        inverse = np.linalg.inv(self.matrix)
        return (world @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32)


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise SystemExit(f"[ERROR]: {path} is not a GLB file")
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + length])
    compressed = [e for e in doc.get("extensionsUsed", []) if e.endswith("_compression")]
    if compressed:  # our own web copy is
        raise SystemExit(
            f"[ERROR]: {path} is compressed ({', '.join(compressed)}), which this tool cannot "
            "read; use an uncompressed GLB"
        )
    return doc, data[28 + length :]


def accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype(COMPONENTS[a["componentType"]])
    width, count = WIDTHS[a["type"]], a["count"]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    size = width * dtype.itemsize
    stride = view.get("byteStride") or size
    raw = np.frombuffer(blob, np.uint8, stride * (count - 1) + size, start)
    if stride != size:  # generators interleave their attributes
        raw = np.lib.stride_tricks.sliding_window_view(raw, size)[::stride]
    return np.frombuffer(raw.tobytes(), dtype).reshape(count, width)


def parts_of(doc: dict, blob: bytes) -> list[Part]:
    """Every primitive of the scene with its place in the world."""
    parts: list[Part] = []
    stack = [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while stack:
        index, parent = stack.pop(0)
        node = doc["nodes"][index]
        if "matrix" in node:
            local = np.array(node["matrix"], float).reshape(4, 4).T
        else:
            x, y, z, w = node.get("rotation", (0, 0, 0, 1))
            rotation = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            local = np.eye(4)
            local[:3, :3] = rotation * np.array(node.get("scale", (1, 1, 1)), float)
            local[:3, 3] = node.get("translation", (0, 0, 0))
        matrix = parent @ local
        stack += [(child, matrix) for child in node.get("children", [])]
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        for primitive in mesh["primitives"]:
            stored = primitive["attributes"]
            attributes = {name: accessor(doc, blob, i) for name, i in stored.items()}
            normalized = {n for n, i in stored.items() if doc["accessors"][i].get("normalized")}
            faces = accessor(doc, blob, primitive["indices"]).astype(np.int64).reshape(-1, 3)
            position = attributes["POSITION"] @ matrix[:3, :3].T + matrix[:3, 3]
            name = node.get("name") or mesh.get("name") or f"mesh_{index}"
            material = primitive.get("material")
            parts.append(Part(name, attributes, faces, material, normalized, matrix, position))
    return parts


def write_glb(
    path: Path, source: dict, source_blob: bytes, parts: list[Part], materials: list[dict]
) -> None:
    """Write PARTS, one node each, with the textures and images of SOURCE (byte for byte)."""
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def view(data: bytes) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        return len(views) - 1

    def add(array: np.ndarray, **extra: object) -> int:
        accessors.append(
            {
                "bufferView": view(np.ascontiguousarray(array).tobytes()),
                "componentType": next(c for c, t in COMPONENTS.items() if t == array.dtype.type),
                "count": len(array),
                "type": next(k for k, w in WIDTHS.items() if w == array.shape[1]),
                **extra,
            }
        )
        return len(accessors) - 1

    keys = ("asset", "extensionsUsed", "extensionsRequired", "textures", "samplers", "extensions")
    doc = {k: source[k] for k in keys if k in source}
    images = []
    for image in source.get("images", []):
        old = source["bufferViews"][image["bufferView"]]
        start = old.get("byteOffset", 0)
        images.append({**image, "bufferView": view(source_blob[start : start + old["byteLength"]])})
    if images:
        doc["images"] = images
    meshes, nodes = [], []
    for part in parts:
        attributes = {}
        for name, array in part.attributes.items():
            extra: dict = {"normalized": True} if name in part.normalized else {}
            if name == "POSITION":
                extra = {"min": array.min(0).tolist(), "max": array.max(0).tolist()}
            attributes[name] = add(array, **extra)
        indices = add(part.faces.reshape(-1, 1).astype(np.uint32))
        primitive = {"attributes": attributes, "indices": indices}
        if part.material is not None:
            primitive["material"] = part.material
        meshes.append({"name": part.name, "primitives": [primitive]})
        node = {"name": part.name, "mesh": len(meshes) - 1}
        if not np.array_equal(part.matrix, np.eye(4)):
            node["matrix"] = part.matrix.T.ravel().tolist()
        nodes.append(node)
    blob.extend(b"\0" * (-len(blob) % 4))
    doc.update(
        scene=0,
        scenes=[{"nodes": list(range(len(nodes)))}],
        nodes=nodes,
        meshes=meshes,
        materials=materials,
        accessors=accessors,
        bufferViews=views,
        buffers=[{"byteLength": len(blob)}],
    )
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


# ---- surface samples ----


@dataclass
class Samples:
    points: np.ndarray
    normals: np.ndarray
    colour: np.ndarray  # sRGB 0..1
    roughness: np.ndarray


def to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def sample(doc: dict, blob: bytes, parts: list[Part], count: int = 200_000) -> Samples:
    """COUNT area-weighted points with face normals, base colour and roughness."""
    rng = np.random.default_rng(0)
    crosses = []
    for part in parts:
        t = part.position[part.faces]
        crosses.append(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    areas = [np.linalg.norm(c, axis=1) for c in crosses]
    total = sum(a.sum() for a in areas)
    points, normals, colours, roughnesses = [], [], [], []
    textures: dict[int, np.ndarray] = {}
    for part, cross, area in zip(parts, crosses, areas, strict=True):
        n = int(round(count * area.sum() / total))
        if not n:
            continue
        face = np.searchsorted(np.cumsum(area), rng.random(n) * area.sum()).clip(0, len(area) - 1)
        a, b = rng.random((2, n))
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        weights = np.stack([1 - a - b, a, b], 1)[..., None]
        corners = part.faces[face]
        points.append((part.position[corners] * weights).sum(1))
        normals.append(cross[face] / np.maximum(area[face, None], 1e-20))

        material = {} if part.material is None else doc["materials"][part.material]
        pbr = material.get("pbrMetallicRoughness", {})
        factor = np.array(pbr.get("baseColorFactor", (1, 1, 1, 1)), float)[:3]
        colour = np.broadcast_to(factor, (n, 3)).astype(np.float64)
        roughness = np.full(n, float(pbr.get("roughnessFactor", 1.0)))
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            info = pbr.get(key)
            if not info:
                continue
            index = doc["textures"][info["index"]]["source"]
            if index not in textures:
                view = doc["bufferViews"][doc["images"][index]["bufferView"]]
                start = view.get("byteOffset", 0)
                with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as picture:
                    textures[index] = np.asarray(picture.convert("RGB"), np.float32) / 255
            name = f"TEXCOORD_{info.get('texCoord', 0)}"
            uv = part.attributes[name].astype(np.float64)
            if name in part.normalized:  # integers that stand for fractions
                uv /= np.iinfo(part.attributes[name].dtype).max
            uv = (uv[corners] * weights).sum(1)
            h, w = textures[index].shape[:2]
            x = np.minimum((np.mod(uv[:, 0], 1) * w).astype(np.int64), w - 1)
            y = np.minimum((np.mod(uv[:, 1], 1) * h).astype(np.int64), h - 1)
            pixels = textures[index][y, x]
            if key == "baseColorTexture":
                colour = colour * to_linear(pixels)
            else:
                roughness = roughness * pixels[:, 1]
        srgb = 1.055 * np.clip(colour, 0, None) ** (1 / 2.4) - 0.055
        colours.append(np.where(colour <= 0.0031308, colour * 12.92, srgb))
        roughnesses.append(roughness)
    return Samples(*(np.concatenate(x) for x in (points, normals, colours, roughnesses)))


# ---- the fit ----


@dataclass
class Base:
    axis: np.ndarray  # unit, from the underside to the top
    centre: np.ndarray  # on the axis, in the underside
    height: float
    lower: float  # radius at the underside
    upper: float  # radius at the top
    coverage: float
    residual: float  # median wall distance over the radius
    recess: float = MIN_RECESS  # how far the new top lies under the rim, share of the height

    @property
    def top(self) -> float:
        """Height of the new base's top face."""
        return (1 - self.recess) * self.height

    def local(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Height above the underside and offset from the axis (n, 3) of POINTS."""
        d = points - self.centre
        h = d @ self.axis
        return h, d - np.outer(h, self.axis)

    def radius(self, h: np.ndarray) -> np.ndarray:
        return self.lower + (self.upper - self.lower) * np.clip(h / self.height, 0, 1)

    def inner(self, h: np.ndarray) -> np.ndarray:
        """Radius inside which a vertex is clear of the new wall and its rounded edges."""
        return self.radius(h) - 1.5 * ROUNDING * self.height


def plane_basis(axis: np.ndarray) -> np.ndarray:
    """Two unit vectors (2, 3) across AXIS, right-handed with it."""
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(axis, u)])


def sectors(across: np.ndarray) -> np.ndarray:
    """Which of the SECTORS ways round each 2D offset from the axis (..., 2) points."""
    turn = np.arctan2(across[..., 1], across[..., 0]) / (2 * np.pi) + 0.5
    return (turn * SECTORS).astype(int) % SECTORS


def candidates(samples: Samples) -> list[np.ndarray]:
    """Up directions to try: the coordinate axes and the directions most of the surface faces."""
    out = [sign * np.eye(3)[i] for i in (2, 1, 0) for sign in (1.0, -1.0)]
    normals = samples.normals[::10]
    k = np.arange(300) + 0.5
    z = 1 - 2 * k / len(k)
    angle = k * np.pi * (1 + 5**0.5)
    bins = np.stack([np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z], 1)
    close = normals @ bins.T > np.cos(np.radians(10))
    for i in np.argsort(-close.sum(0)):
        mean = normals[close[:, i]].mean(0)
        mean /= max(np.linalg.norm(mean), 1e-20)
        for direction in (-mean, mean):  # a flat underside faces down
            if all(direction @ other < np.cos(np.radians(12)) for other in out):
                out.append(direction)
        if len(out) >= 14:
            break
    return out


def ransac_circle(
    xy: np.ndarray, normal: np.ndarray, low: float, high: float, rng: np.random.Generator
) -> tuple[np.ndarray, float, float] | None:
    """Centre, radius and score of the circle through the points XY with level normals NORMAL that
    goes round the most: each try is where the normals of two points meet."""
    if len(xy) < 50:
        return None
    pick = rng.choice(len(xy), min(len(xy), 4000), replace=False)
    p, n = xy[pick], normal[pick]
    i, j = rng.integers(len(p), size=(2, 4000))
    det = n[i, 0] * n[j, 1] - n[i, 1] * n[j, 0]
    ok = np.abs(det) > 0.2
    i, j, det = i[ok], j[ok], det[ok]
    delta = p[j] - p[i]
    t = (delta[:, 0] * n[j, 1] - delta[:, 1] * n[j, 0]) / det
    centre = p[i] + t[:, None] * n[i]
    first = np.linalg.norm(p[i] - centre, axis=1)
    r = (first + np.linalg.norm(p[j] - centre, axis=1)) / 2
    ok = (r > low) & (r < high) & (np.abs(first - r) < RANSAC_TOL * r)
    centre, r = centre[ok], r[ok]
    best, found = 0.0, None
    for start in range(0, len(r), 200):
        c, radius = centre[start : start + 200], r[start : start + 200]
        d = p[None] - c[:, None]
        length = np.linalg.norm(d, axis=2)
        inlier = np.abs(length - radius[:, None]) < RANSAC_TOL * radius[:, None]
        inlier &= np.abs((d * n[None]).sum(2)) > 0.9 * length  # the normal points along the radius
        sector = sectors(d)
        row, col = np.nonzero(inlier)
        counts = np.bincount(row * SECTORS + sector[row, col], minlength=len(c) * SECTORS)
        score = (counts.reshape(len(c), SECTORS) >= 3).sum(1) * radius
        k = int(np.argmax(score))
        if score[k] > best:
            best, found = float(score[k]), (c[k], float(radius[k]), float(score[k]))
    return found


def fit_cone(
    samples: Samples, axis: np.ndarray, centre: np.ndarray, radius: float, slab: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Axis, a point on it, radius at that point and radius change per height, refined on the wall
    and on the flat underside near the circle."""
    basis = plane_basis(axis)
    p = samples.points - centre
    h = p @ axis
    across = p @ basis.T
    dist = np.linalg.norm(across, axis=1)
    radial = np.einsum("ij,ij->i", samples.normals @ basis.T, across) / np.maximum(dist, 1e-20)
    inside = (h > slab[0]) & (h < slab[1])
    wall = inside & (np.abs(dist - radius) < 0.1 * radius) & (np.abs(radial) > 0.7)
    wall &= np.abs(samples.normals @ axis) < WALL_LEVEL
    flat = inside & (dist < radius) & (samples.normals @ axis < -0.95)
    bottom = 0.0
    if flat.sum() > 100:
        # the lowest level that a good part of the flat surface lies in
        levels, edges = np.histogram(h[flat], bins=80)
        first = int(np.flatnonzero(levels > 0.3 * levels.max())[0])
        bottom = (edges[first] + edges[first + 1]) / 2
        flat &= np.abs(h - bottom) < 0.08 * radius
    else:
        flat = np.zeros(len(h), bool)
    rng = np.random.default_rng(1)
    w = rng.permutation(np.flatnonzero(wall))[:6000]
    u = rng.permutation(np.flatnonzero(flat))[:3000]
    weight_u = np.sqrt(len(w) / max(len(u), 1)) * 0.7

    def frame(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = axis + x[0] * basis[0] + x[1] * basis[1]
        return a / np.linalg.norm(a), centre + x[2] * basis[0] + x[3] * basis[1]

    def residuals(x: np.ndarray) -> np.ndarray:
        a, c = frame(x)
        d = samples.points[w] - c
        height = d @ a
        away = np.linalg.norm(d - np.outer(height, a), axis=1)
        under = (samples.points[u] - c) @ a - x[6]
        return np.concatenate([away - x[4] - x[5] * height, weight_u * under])

    # tilt (2), centre (2), radius, taper, underside level
    x0 = np.array([0, 0, 0, 0, radius, -0.2, bottom])
    lower = [-0.35, -0.35, -radius, -radius, radius * 0.7, MIN_TAPER, -np.inf]
    upper = [0.35, 0.35, radius, radius, radius * 1.3, MAX_TAPER, np.inf]
    x = least_squares(residuals, x0, bounds=(lower, upper), loss="cauchy", f_scale=0.01 * radius).x
    a, c = frame(x)
    return a, c, float(x[4]), float(x[5])


def wall_band(
    samples: Samples, axis: np.ndarray, centre: np.ndarray, r0: float, slope: float
) -> tuple[float, float, float, float] | None:
    """Lowest and highest level of the wall on the cone, its coverage and median distance."""
    d = samples.points - centre
    h = d @ axis
    across = d - np.outer(h, axis)
    dist = np.linalg.norm(across, axis=1)
    off = np.abs(dist - r0 - slope * h)
    radial = np.einsum("ij,ij->i", samples.normals, across) / np.maximum(dist, 1e-20)
    near = (off < 0.03 * r0) & (np.abs(radial) > 0.8) & (np.abs(h) < 1.2 * r0)
    near &= np.abs(samples.normals @ axis) < WALL_LEVEL
    if near.sum() < 200:
        return None
    sector = sectors(across[near] @ plane_basis(axis).T)
    step = 0.02 * r0
    level = np.floor(h[near] / step).astype(int)
    first = level.min()
    seen = np.zeros((level.max() - first + 1, SECTORS), bool)
    seen[level - first, sector] = True
    share = seen.mean(1)
    good = share > 0.5 * share.max()
    # the run of good levels with the most wall in it; a gap of one level does not end it
    good[1:-1] |= good[:-2] & good[2:]
    edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int))).reshape(-1, 2)
    start, stop = max(edges, key=lambda e: share[e[0] : e[1]].sum())
    low, high = (first + start) * step, (first + stop) * step
    band = (h[near] >= low) & (h[near] < high)
    coverage = float(seen[start:stop].any(0).mean())
    return low, high, coverage, float(np.median(off[near][band]) / r0)


def find_base(samples: Samples, up: np.ndarray | None = None) -> Base:
    """The round base that goes furthest round, or Refused."""
    points = samples.points
    diagonal = float(np.linalg.norm(points.max(0) - points.min(0)))
    rng = np.random.default_rng(0)
    found = []
    for axis in [up] if up is not None else candidates(samples):
        h = points @ axis
        low, high = np.percentile(h, [0.2, 99.8])
        ceiling = low + 0.2 * (high - low)  # the base lies in this lowest part of the model
        level = np.abs(samples.normals @ axis) < WALL_LEVEL
        slab = np.flatnonzero((h < ceiling) & level)
        basis = plane_basis(axis)
        xy = points[slab] @ basis.T
        normal = unit_rows(samples.normals[slab] @ basis.T)
        circle = ransac_circle(xy, normal, 0.1 * diagonal, 0.75 * diagonal, rng)
        if circle:
            centre2, radius, score = circle
            found.append((score, axis, centre2 @ basis + low * axis, radius, ceiling - low))
    found.sort(key=lambda c: -c[0])
    best: tuple[float, Base] | None = None
    reasons = []
    for _, axis, centre, radius, slab_height in found[:4]:
        span = (-0.1 * radius, slab_height)
        axis, centre, r0, slope = fit_cone(samples, axis, centre, radius, span)
        band = wall_band(samples, axis, centre, r0, slope)
        if band is None:
            continue
        low, high, coverage, residual = band
        height = high - low
        centre = centre + low * axis
        lower, upper = r0 + slope * low, r0 + slope * high
        base = Base(axis, centre, height, lower, upper, coverage, residual)
        h, across = base.local(points)
        higher = np.linalg.norm(across[h > 1.2 * height], axis=1)
        reason = None
        if coverage < 0.6:
            reason = f"its wall only goes {coverage:.0%} of the way round"
        elif residual > MAX_RESIDUAL:
            reason = f"its wall is uneven (off by {residual:.1%} of the radius)"
        elif not 0.08 <= height / base.lower <= 0.8:
            reason = f"its height is {height / base.lower:.2f} radii"
        elif np.mean(h < -0.25 * base.lower) > 0.02:
            reason = "much of the model lies below it"
        elif not len(higher) or np.mean(higher < 1.3 * base.lower) < 0.6:
            reason = "the model does not stand on it"  # most of a figure is over its base
        if reason:
            reasons.append(reason)
            continue
        value = coverage * base.lower * (1 - residual / MAX_RESIDUAL / 2)
        if best is None or value > best[0]:
            best = value, base
    if best is None:
        why = f"the best circle does not fit: {reasons[0]}" if reasons else None
        raise Refused(why or "nothing round at either end")
    return best[1]


# ---- silhouettes ----


def mask_path(camera: dict, frame_path: Path) -> Path | None:
    """The camera's mask; a path written on another computer or in a container is looked up
    under the folders above the frame file."""
    if not camera.get("mask"):
        return None
    path = Path(camera["mask"])
    if path.is_file():
        return path
    for folder in frame_path.resolve().parents:
        for keep in (2, 1):
            moved = folder.joinpath(*path.parts[-keep:])
            if moved.is_file():
                return moved
    return None


def edge_offsets(
    base: Base, camera: dict, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """For points of the base's lower edge on its outline in CAMERA: how many pixels outward the
    mask's edge lies, and how that moves per unit of lower radius, of underside height, of a
    sideways shift (2), of a tilt (2, as the rise at the edge) and of the rise of the edge towards
    the camera."""
    angle = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    basis = plane_basis(base.axis)
    ring = np.outer(np.cos(angle), basis[0]) + np.outer(np.sin(angle), basis[1])
    bottom = base.centre + base.lower * ring
    top = base.centre + base.height * base.axis + base.upper * ring
    uv, depth = mesh_frame.project(np.vstack([bottom, top]), camera)
    if (depth <= 0).any():
        return None
    hull = ConvexHull(uv).vertices
    visible = hull[hull < len(ring)]
    if len(visible) < 3:
        return None
    pixel = uv[: len(ring)]
    tangent = np.roll(pixel, -1, 0) - np.roll(pixel, 1, 0)
    normal = unit_rows(np.stack([tangent[:, 1], -tangent[:, 0]], 1))
    normal *= np.sign((normal * (pixel - uv.mean(0))).sum(1))[:, None]
    reach = max(6.0, 0.15 * np.ptp(pixel[:, 0]) / 2)
    steps = np.arange(-reach, reach, 0.5)
    at = pixel[visible, None] + steps[None, :, None] * normal[visible, None]
    xy = np.floor(at).astype(int)
    h, w = mask.shape
    inside_image = ((xy >= 0) & (xy < (w, h))).all(2).all(1)
    values = mask[xy[..., 1].clip(0, h - 1), xy[..., 0].clip(0, w - 1)]
    first_out = np.argmin(values, 1)
    ok = inside_image & values[:, 0] & ~values[:, -1] & (first_out > 0)
    if not ok.any():
        return None
    index = visible[ok]
    offset = steps[first_out[ok]] - 0.25
    delta = 0.01 * base.lower
    along = ring[index] @ basis.T
    towards = basis @ (mesh_frame.camera_centre(camera) - base.centre)
    towards /= max(float(np.linalg.norm(towards)), 1e-20)
    directions = [
        ring[index],
        base.axis,
        basis[0],
        basis[1],
        along[:, :1] * base.axis,
        along[:, 1:] * base.axis,
        (along @ towards)[:, None] * base.axis,
    ]
    moved = [mesh_frame.project(bottom[index] + delta * d, camera)[0] for d in directions]
    moves = np.stack([((m - pixel[index]) * normal[index]).sum(1) / delta for m in moved], 1)
    return offset, moves


def silhouette_error(base: Base, frame_path: Path) -> tuple[float, float, np.ndarray] | None:
    """By how much the photos' masks move the lower radius and the underside height of BASE, and
    the tilt they see (2, as the rise at the edge over the radius). A shift is fitted too, and how
    deep the edge bows towards the camera: left out, a base seen almost level looks like a wrong
    size when its worn edge or the camera's height bows it a little more."""
    offsets, moves = [], []
    for camera in mesh_frame.load(frame_path)["frames"]:
        path = mask_path(camera, frame_path)
        if path is None:
            continue
        found = edge_offsets(base, camera, mesh_frame.read_mask(path))
        if found:
            offsets.append(found[0])
            moves.append(found[1])
    if sum(map(len, offsets)) < 100:  # too few edge points to say anything
        return None
    offset, move = np.concatenate(offsets), np.concatenate(moves)
    x = least_squares(
        lambda x: move @ x - offset, np.zeros(move.shape[1]), loss="cauchy", f_scale=1.0
    ).x
    return float(x[0]), float(x[1]), x[4:6]


def refine(base: Base, frame_path: Path) -> Base:
    """BASE, with the size and the tilt the silhouettes show where the mesh disagrees with them."""
    found = base
    for _ in range(4):  # the mask edge is searched near the outline: a large error takes steps
        error = silhouette_error(found, frame_path)
        if error is None:
            print("[WARN]: no usable masks; the size comes from the mesh alone")
            return base
        dr, dz, rise = error
        if np.linalg.norm(rise) > MIN_TILT * found.lower:
            axis = found.axis - rise @ plane_basis(found.axis) / found.lower
            found = replace(found, axis=axis / np.linalg.norm(axis))
            continue  # the size is read on the straight base
        # the photos override the mesh from 1.5% of the radius or 8% of the height
        if abs(dr) < 0.015 * base.lower and abs(dz) < 0.08 * base.height:
            if found is base:
                print(
                    f"[INFO]: the photos agree with the mesh (radius {dr / base.lower:+.1%}, "
                    f"underside {dz / base.height:+.0%} of the height)"
                )
            break
        height, lower = found.height - dz, found.lower + dr
        taper = float(np.clip((found.upper - lower) / height, MIN_TAPER, MAX_TAPER))
        found = replace(
            found,
            centre=found.centre + dz * base.axis,
            height=height,
            lower=lower,
            upper=lower + taper * height,
        )
    if found is base:
        return base
    dr, dz = found.lower - base.lower, base.height - found.height
    tilt = float(np.linalg.norm(np.cross(found.axis, base.axis)))
    note = (
        f"radius {dr / base.lower:+.1%}, underside {dz / base.height:+.0%} of the height, "
        f"straightened by {np.degrees(np.arcsin(tilt)):.1f} degrees"
    )
    off = abs(dr) > 0.15 * base.lower or not -0.3 * base.height < dz < 0.6 * base.height
    if off or tilt > MAX_TILT:
        print(f"[WARN]: the photos are too far off the mesh to be trusted ({note}); ignored")
        return base
    print(f"[INFO]: size and tilt taken from the photos: {note}")
    return found


# ---- the replacement ----


def top_recess(samples: Samples, base: Base) -> float:
    """How far under the rim the old surface near the edge reaches, as a share of the height:
    the new top goes just under it, so that the modelled top stays visible."""
    h, across = base.local(samples.points)
    d = np.linalg.norm(across, axis=1)
    near = (samples.normals @ base.axis > 0.8) & (d > 0.75 * base.lower) & (d < 0.95 * base.upper)
    near &= (h > 0.6 * base.height) & (h < 1.3 * base.height)
    if near.sum() < 50:
        return MIN_RECESS
    lowest = float(np.percentile(h[near], 3)) / base.height
    return float(np.clip(1 - lowest + 0.02, MIN_RECESS, 0.2))


def weld(parts: list[Part]) -> list[np.ndarray]:
    """Per part, a vertex id shared by all vertices at the same place (UV seams split them)."""
    positions = np.vstack([p.position for p in parts])
    ids = np.unique(positions, axis=0, return_inverse=True)[1].ravel()
    return np.split(ids, np.cumsum([len(p.position) for p in parts])[:-1])


def components(faces: np.ndarray, count: int) -> np.ndarray:
    """Connected-component label per face of FACES, which index COUNT welded vertices."""
    edges = np.concatenate([faces[:, :2], faces[:, 1:]])
    graph = coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])), (count, count))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def boundary_edges(faces: np.ndarray, count: int) -> np.ndarray:
    """Which directed edges (3 per face, row by row) of FACES no face runs the other way."""
    edges = np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)
    forward = edges[:, 0] * count + edges[:, 1]
    backward = edges[:, 1] * count + edges[:, 0]
    return ~np.isin(forward, backward)


def closed(parts: list[Part]) -> bool:
    """Whether every edge of PARTS, joined by position, has a face on both sides."""
    ids = weld(parts)
    faces = np.vstack([i[p.faces] for i, p in zip(ids, parts, strict=True)])
    faces = faces[(faces != np.roll(faces, 1, 1)).all(1)]
    return not boundary_edges(faces, int(max(i.max() for i in ids)) + 1).any()


def keep_top(parts: list[Part], base: Base, material: int) -> tuple[list[Part], float]:
    """PARTS without the old base: what stands above it, the ground however low it dips and what
    overhangs the rim, with the cut edges pulled into the new base and closed there, in parts of
    their own with MATERIAL. Also the share of the area above the old top that stays."""
    ids = weld(parts)
    count = int(max(i.max() for i in ids)) + 1
    starts = np.r_[0, np.cumsum([len(p.faces) for p in parts])]
    faces = np.vstack([i[p.faces] for i, p in zip(ids, parts, strict=True)])
    position = np.zeros((count, 3))
    for i, part in zip(ids, parts, strict=True):
        position[i] = part.position
    h, across = base.local(position)
    d = np.linalg.norm(across, axis=1)
    height, ceiling = base.height, base.top
    inner = base.inner(h)
    wall = base.radius(h) + WALL_TOL * base.lower
    one, two = (position[faces[:, k]] - position[faces[:, 0]] for k in (1, 2))
    cross = np.cross(one, two)
    area = np.linalg.norm(cross, axis=1)

    fh = h[faces]
    outside = d[faces].mean(1) > wall[faces].mean(1)
    # what sticks out beyond the rim below the top stays only if it hangs from something above it
    overhang = np.zeros(count, bool)
    if outside.any():
        label = components(faces[outside], count)
        reach = np.zeros(count, bool)
        np.logical_or.at(reach, label, fh[outside].max(1) > 1.15 * height)
        overhang[faces[outside][reach[label]].ravel()] = True
        overhang &= (d > wall) | (h > height)
    # inside the rim, the faces that reach the top 35% stay, and lower ones that face up: ground
    ground = (cross @ base.axis > 0.3 * area) & (fh.min(1) > FLOOR * height)
    keep = np.where(outside, fh.mean(1) >= height, (fh.max(1) > 0.65 * height) | ground)
    keep |= overhang[faces].any(1)

    # parts that the new base swallows whole are dead weight
    if keep.any():
        label = components(faces[keep], count)
        visible = np.zeros(count, bool)
        shows = (h > ceiling) | (d > base.radius(h)) | ((h > FLOOR * height) & (d < inner))
        np.logical_or.at(visible, label, shows[faces[keep]].any(1))
        keep[np.flatnonzero(keep)[~visible[label]]] = False

    top = fh.mean(1) > height
    share = float(area[top & keep].sum() / max(area[top].sum(), 1e-20))

    # edges that lost their neighbour, and openings the old base had of its own
    kept = np.flatnonzero(keep)
    edges = np.stack([faces[kept], np.roll(faces[kept], -1, 1)], 2).reshape(-1, 2)
    old = boundary_edges(faces, count).reshape(-1, 3)[kept].ravel()
    in_base = (h < height) & (d <= wall) & ~overhang
    cut = boundary_edges(faces[kept], count) & (~old | in_base[edges].all(1))
    edges = edges[cut]
    on_cut = np.zeros(count, bool)
    on_cut[edges.ravel()] = True

    # pull the cut edges and the last of the old wall into the new base
    pull = (on_cut | ((h < height) & (d > inner) & (d <= wall))) & ~overhang
    under_rim = on_cut & ~overhang & (d >= base.inner(np.array(ceiling)))
    new_h = np.where(under_rim, np.clip(h, CLOSURE * height, ceiling - 0.08 * height), h)
    new_d = np.where(pull, np.minimum(d, inner), d)
    new_across = across * (new_d / np.maximum(d, 1e-20))[:, None]
    changed = (new_h != h) | (new_d != d)
    moved = base.centre + np.outer(new_h, base.axis) + new_across
    position = np.where(changed[:, None], moved, position)

    def lowered(points: np.ndarray) -> np.ndarray:
        return points - np.outer(base.local(points)[0] - CLOSURE * height, base.axis)

    # Close the cuts with a fan round the middle of each loop. A fan from the edges themselves could
    # rise through ground that dips, so a loop drops straight down under the dish first; one that
    # hangs outside the rim keeps its fan.
    loop = np.zeros(0, int)
    centres = np.zeros((0, 3))
    drops = np.zeros(0, bool)
    if len(edges):
        graph = coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])), (count, count))
        vertex_loop = connected_components(graph, directed=False)[1]
        _, loop = np.unique(vertex_loop[edges[:, 0]], return_inverse=True)
        centres = np.zeros((loop.max() + 1, 3))
        np.add.at(centres, loop, position[edges[:, 0]])
        centres /= np.bincount(loop)[:, None]
        hangs = np.bincount(loop, overhang[edges[:, 0]]) > 0
        centres = np.where(hangs[:, None], centres, lowered(centres))
        drops = ~hangs[loop]

    owner = np.repeat(kept, 3)[cut]  # face of each cut edge
    corner = np.tile(np.arange(3), len(kept))[cut]
    out = []
    for k, part in enumerate(parts):
        new_faces = part.faces[keep[starts[k] : starts[k + 1]]]
        if not len(new_faces):
            continue
        attributes = dict(part.attributes)
        attributes["POSITION"] = attributes["POSITION"].copy()
        moving = changed[ids[k]]
        world = position[ids[k]]
        attributes["POSITION"][moving] = part.to_local(world[moving])
        mine = (owner >= starts[k]) & (owner < starts[k + 1])
        vertices, packed = np.unique(new_faces, return_inverse=True)
        out.append(
            replace(
                part,
                attributes={name: array[vertices] for name, array in attributes.items()},
                faces=packed.reshape(-1, 3),
                position=world[vertices],
            )
        )
        if mine.any():
            f = part.faces[owner[mine] - starts[k]]
            a = world[f[np.arange(len(f)), corner[mine]]]
            b = world[f[np.arange(len(f)), (corner[mine] + 1) % 3]]
            drop = drops[mine]
            low_a, low_b = a.copy(), b.copy()
            low_a[drop], low_b[drop] = lowered(a[drop]), lowered(b[drop])
            triangles = np.concatenate(
                [
                    np.stack([b, a, low_a], 1)[drop],  # the skirt
                    np.stack([b, low_a, low_b], 1)[drop],
                    np.stack([low_b, low_a, centres[loop[mine]]], 1),  # the fan
                ]
            )
            points, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
            # no normals: viewers shade such a part flat
            out.append(
                Part(
                    f"{part.name}_closure",
                    {"POSITION": part.to_local(points)},
                    index.reshape(-1, 3),
                    material,
                    set(),
                    part.matrix,
                    points,
                )
            )
    return out, share


# ---- the new base ----


def fillet(corner: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    """Points of the arc of RADIUS that rounds CORNER between the edges towards A and towards B."""
    u = (a - corner) / np.linalg.norm(a - corner)
    v = (b - corner) / np.linalg.norm(b - corner)
    half = np.arccos(np.clip(u @ v, -1, 1)) / 2
    centre = corner + (u + v) / np.linalg.norm(u + v) * radius / np.sin(half)
    start = corner + u * radius / np.tan(half) - centre
    end = corner + v * radius / np.tan(half) - centre
    a0 = np.arctan2(start[1], start[0])
    turn = (np.arctan2(end[1], end[0]) - a0 + np.pi) % (2 * np.pi) - np.pi
    angle = a0 + turn * np.linspace(0, 1, 5)
    return centre + radius * np.stack([np.cos(angle), np.sin(angle)], 1)


def lathe(base: Base, material: int) -> Part:
    """The new base: its profile turned round the axis, closed, smooth where it is rounded. Its
    top is a flat ring round the dish."""
    segments = 96
    top = base.top
    # the profile as (radius, height), from the middle of the underside to that of the top
    low = np.array([base.lower, 0.0])
    high = np.array([float(base.radius(np.array(top))), top])
    bottom_arc = fillet(low, np.array([0.0, 0.0]), high, ROUNDING * base.height)
    top_arc = fillet(high, low, np.array([0.0, top]), ROUNDING * base.height)
    rings = np.linspace(0, 1, 5)  # the flat discs, evenly spaced
    wall = np.linspace(0, 1, 4)[1:-1, None]
    lip = np.array([float(base.inner(np.array(top))), top])
    pit = np.array([lip[0], FLOOR * base.height])
    line = np.concatenate(
        [
            rings[:-1, None] * bottom_arc[0],
            bottom_arc,
            bottom_arc[-1] + wall * (top_arc[0] - bottom_arc[-1]),
            top_arc,
            [lip, lip, pit, pit],  # twice: the dish's edges stay sharp
            pit + rings[1:, None] * (np.array([0.0, pit[1]]) - pit),
        ]
    )
    step = np.diff(line, axis=0)
    normal = unit_rows(np.stack([step[:, 1], -step[:, 0]], 1))  # outward in (radius, height)
    normal = unit_rows(np.concatenate([normal[:1], normal[:-1] + normal[1:], normal[-1:]]))
    angle = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    basis = plane_basis(base.axis)
    ring = np.outer(np.cos(angle), basis[0]) + np.outer(np.sin(angle), basis[1])
    inner, inner_normal = line[1:-1], normal[1:-1]
    rows = len(inner)
    positions = base.centre + inner[:, 1, None, None] * base.axis + inner[:, 0, None, None] * ring
    normals = inner_normal[:, 1, None, None] * base.axis + inner_normal[:, 0, None, None] * ring
    poles = base.centre + line[[0, -1], 1, None] * base.axis
    positions = np.concatenate([positions.reshape(-1, 3), poles]).astype(np.float32)
    normals = np.concatenate([normals.reshape(-1, 3), [-base.axis, base.axis]])

    j = np.arange(segments)
    nxt = (j + 1) % segments
    row = np.arange(rows - 1)[:, None] * segments
    a, b, c, d = row + j, row + nxt, row + segments + nxt, row + segments + j
    sides = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]).reshape(-1, 3)
    under = np.stack([np.full(segments, rows * segments), nxt, j], 1)
    last = (rows - 1) * segments
    over = np.stack([np.full(segments, rows * segments + 1), last + j, last + nxt], 1)
    faces = np.concatenate([under, sides, over])
    attributes = {"POSITION": positions, "NORMAL": unit_rows(normals).astype(np.float32)}
    return Part("base", attributes, faces, material, set(), np.eye(4), positions.astype(float))


def rim_material(samples: Samples, base: Base, colour: np.ndarray | None) -> dict:
    """One plain material: the median colour (sRGB, unless COLOUR is given) and roughness of the
    old rim wall."""
    h, across = base.local(samples.points)
    d = np.linalg.norm(across, axis=1)
    radial = np.einsum("ij,ij->i", samples.normals, across) / np.maximum(d, 1e-20)
    wall = (np.abs(d - base.radius(h)) < WALL_TOL * base.lower) & (np.abs(radial) > 0.7)
    # the middle of the wall: the edges carry spill from the table and the modelled top
    wall &= (h > 0.2 * base.height) & (h < 0.75 * base.height)
    if wall.sum() < 50:
        raise Refused("the wall is too thin to read its colour")
    srgb = colour
    if srgb is None:
        found = samples.colour[wall]
        # baked light washes out the side that faced the lamp: when one half of the ways round
        # is much lighter than the other, the median of the dimmer half
        sector = sectors(across[wall] @ plane_basis(base.axis).T)
        light = found @ np.array([0.2126, 0.7152, 0.0722])
        levels = np.full(SECTORS, np.nan)
        for i in np.unique(sector):
            levels[i] = np.median(light[sector == i])
        dim = levels[sector] <= np.nanmedian(levels)
        uneven = not dim.all() and np.median(light[~dim]) > 1.2 * np.median(light[dim])
        srgb = np.asarray(np.median(found[dim] if uneven else found, 0))
    roughness = float(np.clip(np.median(samples.roughness[wall]), 0, 1))
    hexed = "".join(f"{int(v * 255 + 0.5):02x}" for v in srgb)
    print(f"[INFO]: rim colour #{hexed}, roughness {roughness:.2f}")
    return {
        "name": "base_rim",
        "pbrMetallicRoughness": {
            "baseColorFactor": [*np.round(to_linear(srgb), 5).tolist(), 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": round(roughness, 4),
        },
    }


@dataclass
class Result:
    base: Base  # in the input's units
    scale: float  # what the output is scaled by
    top_kept: float  # share of the area above the old base that stayed
    closed: bool
    input_closed: bool
    triangles: tuple[int, int, int]  # input, kept, new base


def round_base(
    mesh: Path,
    output: Path,
    frame: Path | None = None,
    up: np.ndarray | None = None,
    colour: np.ndarray | None = None,
    diameter: float | None = None,
) -> Result:
    """Write MESH with an exact round base to OUTPUT; raises Refused and writes nothing."""
    doc, blob = read_glb(mesh)
    parts = parts_of(doc, blob)
    samples = sample(doc, blob, parts)
    base = find_base(samples, up)
    # read where the mesh has its wall, before the photos move the size off it
    material = rim_material(samples, base, colour)
    if frame:
        base = refine(base, frame)
    base.recess = top_recess(samples, base)
    materials = [*doc.get("materials", []), material]
    top, share = keep_top(parts, base, len(materials) - 1)
    new = lathe(base, len(materials) - 1)
    triangles = (sum(len(p.faces) for p in parts), sum(len(p.faces) for p in top), len(new.faces))
    top.append(new)
    result = Result(base, 1.0, share, closed(top), closed(parts), triangles)
    if diameter:
        result.scale = diameter / 1000 / (2 * base.lower)
        for part in top:
            part.matrix = np.diag([result.scale] * 3 + [1.0]) @ part.matrix
        # for what has to lay the cameras of the run over the scaled mesh (sheet.py)
        extras = {**doc["asset"].get("extras", {}), "mini_mesh_scale": result.scale}
        doc["asset"] = {**doc["asset"], "extras": extras}
    write_glb(output, doc, blob, top, materials)
    return result


def hex_colour(text: str) -> np.ndarray:
    if len(text) == 7 and text[0] == "#":
        try:
            return np.array(list(bytes.fromhex(text[1:]))) / 255
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"{text!r} is not a colour like #8a7458")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Give a miniature's round base an exact rim and underside (GLB in, GLB out)."
    )
    parser.add_argument("mesh", type=Path, help="the textured model (.glb)")
    parser.add_argument("-o", "--output", type=Path, help="default: <mesh>.round.glb")
    parser.add_argument("--up", choices=AXES, help="up direction of the model (default: found)")
    parser.add_argument("--color", type=hex_colour, help="rim colour #rrggbb (default: measured)")
    parser.add_argument("--diameter", type=float, help="scale so the base is this wide, in mm")
    parser.add_argument(
        "--frame", type=Path, help="the run's mesh_frame.json, to check the size on the photos"
    )
    args = parser.parse_args(argv)
    if args.diameter is not None and not args.diameter > 0:
        parser.error("--diameter must be above 0")
    output = args.output or args.mesh.with_suffix(".round.glb")
    up = AXES[args.up] if args.up else None
    try:
        done = round_base(args.mesh, output, args.frame, up, args.color, args.diameter)
    except Refused as error:
        print(
            f"[WARN]: no round base replaced, {args.mesh} is left as it is: {error}",
            file=sys.stderr,
        )
        return REFUSED
    base = done.base
    size, unit = (1000 * done.scale, " mm") if args.diameter else (1, "")
    axis = ", ".join(f"{v:.3f}" for v in base.axis)
    lower, upper, height = (f"{v * size:.4g}{unit}" for v in (base.lower, base.upper, base.height))
    print(
        f"[INFO]: base: lower radius {lower}, upper {upper}, height {height}, up ({axis}), "
        f"wall seen {base.coverage:.0%} of the way round"
    )
    state = "closed" if done.closed else "not closed"
    if not done.closed and not done.input_closed:
        state += " (the input had openings)"
    print(f"[INFO]: kept {done.top_kept:.1%} of the surface above the base; {state}")
    print(f"[INFO]: round base -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
