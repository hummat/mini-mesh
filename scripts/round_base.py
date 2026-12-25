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
   is, and so does everything that overhangs the rim. Edges of the kept part are pulled just inside
   the new base, so no gap shows, and closed there. The new base is a closed lathe profile.
3. Colour. The new base has one colour and roughness: the median of the old rim wall.

Textures, UVs and materials of the kept part are copied byte for byte. `--diameter` scales the
model so that the base has that lower diameter in millimetres (glTF units are metres). With
`--frame` (the run's mesh_frame.json) the photos' silhouettes check the size and correct it where
they disagree with the mesh.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from dataclasses import dataclass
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

SAMPLES = 200_000
SLAB = 0.2  # the base lies within this share of the model's extent along the axis
WALL_LEVEL = 0.6  # |normal . axis| below this is a wall
RANSAC_POINTS, RANSAC_TRIES = 4000, 4000
RANSAC_TOL, RANSAC_ALIGN = 0.05, 0.9  # of the radius; cosine between normal and radial
SECTORS = 72
MIN_COVERAGE = 0.6  # share of the sectors round the axis that show the wall
MAX_RESIDUAL = 0.012  # median distance of the wall from the cone, over the radius
MIN_HEIGHT, MAX_HEIGHT = 0.08, 0.8  # height over radius
MIN_RADIUS = 0.1  # of the model's diagonal
MIN_TAPER, MAX_TAPER = -0.8, 0.1  # radius change per height
# a figure stands on its base: this share of what is higher lies within ABOVE_REACH radii
MIN_ABOVE, ABOVE_REACH = 0.6, 1.3

# silhouettes override the mesh when they disagree by this share of the radius or of the height
SILHOUETTE_RADIUS, SILHOUETTE_HEIGHT = 0.015, 0.08
SILHOUETTE_PASSES = 3  # the mask edge is searched near the outline, so a large error takes steps
MIN_EDGE_POINTS = 100

# shares of the base height unless noted
CUT = 0.35  # faces below the top minus this go; what stays of them is hidden in the new base
# the new top lies this far under the rim, at least and at most; between them it goes just under
# the old surface near the rim, so that the modelled top stays visible
MIN_RECESS, MAX_RECESS = 0.04, 0.2
OVERHANG = 0.15  # a part outside the rim stays when it reaches this far above the base
ROUNDING = 0.07  # radius of the new base's edges
WALL_TOL = 0.03  # of the radius: how far outside the cone still counts as old wall
UNEVEN_LIGHT = 1.2  # one half of the rim this much lighter than the other is baked light

SEGMENTS = 96
ARC_STEPS = 4
FLAT_RINGS = 4


class Refused(Exception):
    """No round base fits the model well."""


# ---- GLB ----

COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32,
              5126: np.float32}  # fmt: skip
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
UNSUPPORTED = (
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
)


@dataclass
class Part:
    """One triangle primitive in world coordinates."""

    name: str
    attributes: dict[str, np.ndarray]  # by glTF attribute name; POSITION is float64
    faces: np.ndarray  # (n, 3) int64
    material: int | None
    normalized: dict[str, bool]


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise SystemExit(f"[ERROR]: {path} is not a GLB file")
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + length])
    rest = 20 + length
    blob = data[rest + 8 : rest + 8 + struct.unpack_from("<I", data, rest)[0]]
    used = set(doc.get("extensionsUsed", [])) & set(UNSUPPORTED)
    if used:
        raise SystemExit(
            f"[ERROR]: {path} is compressed ({', '.join(sorted(used))}); use the original"
        )
    if doc.get("skins") or doc.get("animations"):
        raise SystemExit(f"[ERROR]: {path} is animated; only still models are supported")
    if len(doc.get("buffers", [])) != 1 or "uri" in doc["buffers"][0]:
        raise SystemExit(f"[ERROR]: {path} keeps data outside the file")
    return doc, blob


def accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    a = doc["accessors"][index]
    if "sparse" in a or "bufferView" not in a:
        raise SystemExit("[ERROR]: sparse accessors are not supported")
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype(COMPONENTS[a["componentType"]])
    width, count = WIDTHS[a["type"]], a["count"]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride") or width * dtype.itemsize
    if not count:
        return np.zeros((0, width), dtype)
    raw = np.frombuffer(blob, np.uint8, stride * (count - 1) + width * dtype.itemsize, start)
    if stride != width * dtype.itemsize:
        raw = np.lib.stride_tricks.sliding_window_view(raw, width * dtype.itemsize)[::stride]
    return np.frombuffer(raw.tobytes(), dtype).reshape(count, width)


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = rotation * np.array(node.get("scale", (1, 1, 1)), float)
    m[:3, 3] = node.get("translation", (0, 0, 0))
    return m


def unit_rows(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)


def decoded(array: np.ndarray, normalized: bool) -> np.ndarray:
    """ARRAY as float64, integers that stand for fractions divided out."""
    out = array.astype(np.float64)
    if normalized and array.dtype.kind in "iu":
        out = np.maximum(out / np.iinfo(array.dtype).max, -1.0)
    return out


def parts_of(doc: dict, blob: bytes) -> list[Part]:
    """Every triangle primitive of the scene, moved into world coordinates."""
    parts: list[Part] = []
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)]
    stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
    while stack:
        index, parent = stack.pop(0)
        node = doc["nodes"][index]
        m = parent @ node_matrix(node)
        stack += [(child, m) for child in node.get("children", [])]
        if "mesh" not in node:
            continue
        linear = m[:3, :3]
        mirrored = np.linalg.det(linear) < 0
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4 or primitive.get("targets"):
                raise SystemExit("[ERROR]: only plain triangle meshes are supported")
            attributes, normalized = {}, {}
            for name, i in primitive["attributes"].items():
                attributes[name] = accessor(doc, blob, i)
                normalized[name] = doc["accessors"][i].get("normalized", False)
            position = decoded(attributes["POSITION"], normalized["POSITION"])
            attributes["POSITION"] = position @ linear.T + m[:3, 3]
            normalized["POSITION"] = False
            if "NORMAL" in attributes:
                normals = decoded(attributes["NORMAL"], normalized["NORMAL"])
                attributes["NORMAL"] = unit_rows(normals @ np.linalg.inv(linear)).astype(np.float32)
                normalized["NORMAL"] = False
            if "TANGENT" in attributes:
                t = decoded(attributes["TANGENT"], normalized["TANGENT"]).astype(np.float32)
                normalized["TANGENT"] = False
                t[:, :3] = unit_rows(t[:, :3] @ linear.T)
                if mirrored:
                    t[:, 3] = -t[:, 3]
                attributes["TANGENT"] = t
            if "indices" in primitive:
                faces = accessor(doc, blob, primitive["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                faces = np.arange(len(position)).reshape(-1, 3)
            if mirrored:
                faces = faces[:, ::-1]
            name = node.get("name") or doc["meshes"][node["mesh"]].get("name") or f"mesh_{index}"
            parts.append(Part(name, attributes, faces, primitive.get("material"), normalized))
    if not parts:
        raise SystemExit("[ERROR]: the file holds no mesh")
    return parts


def write_glb(
    path: Path, source: dict, source_blob: bytes, parts: list[Part], materials: list[dict]
) -> None:
    """Write PARTS with the materials, textures and images of SOURCE (images byte for byte)."""
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def view(data: bytes, target: int | None = None) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        entry = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            entry["target"] = target
        views.append(entry)
        blob.extend(data)
        return len(views) - 1

    def add(array: np.ndarray, target: int, normalized: bool = False, bounds: bool = False) -> int:
        code = next(c for c, t in COMPONENTS.items() if t == array.dtype.type)
        width = array.shape[1]
        if target == 34962 and (width * array.dtype.itemsize) % 4:  # vertex data is 4-byte aligned
            pad = 4 // array.dtype.itemsize - width % (4 // array.dtype.itemsize)
            stride = (width + pad) * array.dtype.itemsize
            data = np.pad(array, ((0, 0), (0, pad))).tobytes()
        else:
            stride, data = 0, np.ascontiguousarray(array).tobytes()
        entry = {
            "bufferView": view(data, target),
            "componentType": code,
            "count": len(array),
            "type": next(k for k, w in WIDTHS.items() if w == width),
        }
        if stride:
            views[entry["bufferView"]]["byteStride"] = stride
        if normalized:
            entry["normalized"] = True
        if bounds:
            entry["min"], entry["max"] = array.min(0).tolist(), array.max(0).tolist()
        accessors.append(entry)
        return len(accessors) - 1

    doc = {
        k: source[k]
        for k in (
            "asset",
            "extensionsUsed",
            "extensionsRequired",
            "textures",
            "samplers",
            "extensions",
        )
        if k in source
    }
    images = []
    for image in source.get("images", []):
        entry = dict(image)
        if "bufferView" in entry:
            old = source["bufferViews"][entry["bufferView"]]
            start = old.get("byteOffset", 0)
            entry["bufferView"] = view(source_blob[start : start + old["byteLength"]])
        images.append(entry)
    if images:
        doc["images"] = images
    meshes, nodes = [], []
    for part in parts:
        attributes = {}
        for name, array in part.attributes.items():
            if name == "POSITION":
                array = array.astype(np.float32)
            attributes[name] = add(
                array, 34962, part.normalized.get(name, False), name == "POSITION"
            )
        indices = add(part.faces.reshape(-1, 1).astype(np.uint32), 34963)
        primitive = {"attributes": attributes, "indices": indices}
        if part.material is not None:
            primitive["material"] = part.material
        meshes.append({"name": part.name, "primitives": [primitive]})
        nodes.append({"name": part.name, "mesh": len(meshes) - 1})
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


def texture(doc: dict, blob: bytes, info: dict) -> np.ndarray:
    """The pixels (h, w, 3) in 0..1 of the texture INFO points at."""
    t = doc["textures"][info["index"]]
    source = t.get("source")
    for name in ("EXT_texture_webp", "EXT_texture_avif"):
        source = t.get("extensions", {}).get(name, {}).get("source", source)
    image = doc["images"][source]
    view = doc["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as picture:
        return np.asarray(picture.convert("RGB"), np.float32) / 255


def to_srgb(linear: np.ndarray) -> np.ndarray:
    return np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * np.clip(linear, 0, None) ** (1 / 2.4) - 0.055
    )


def to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def lookup(pixels: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = pixels.shape[:2]
    x = np.minimum((np.mod(uv[:, 0], 1) * w).astype(np.int64), w - 1)
    y = np.minimum((np.mod(uv[:, 1], 1) * h).astype(np.int64), h - 1)
    return pixels[y, x]


def texture_coordinates(part: Part, info: dict) -> np.ndarray:
    """PART's UVs as the texture INFO reads them (KHR_texture_transform applied)."""
    transform = info.get("extensions", {}).get("KHR_texture_transform", {})
    name = f"TEXCOORD_{transform.get('texCoord', info.get('texCoord', 0))}"
    uv = decoded(part.attributes[name], part.normalized[name]) * transform.get("scale", (1, 1))
    angle = transform.get("rotation", 0)
    c, s = np.cos(angle), np.sin(angle)
    return uv @ np.array([[c, -s], [s, c]]) + transform.get("offset", (0, 0))


def face_cross(part: Part) -> np.ndarray:
    t = part.attributes["POSITION"][part.faces]
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])


def sample(
    doc: dict, blob: bytes, parts: list[Part], count: int = SAMPLES, seed: int = 0
) -> Samples:
    """COUNT area-weighted points with face normals, base colour and roughness."""
    rng = np.random.default_rng(seed)
    crosses = [face_cross(p) for p in parts]
    areas = [np.linalg.norm(c, axis=1) for c in crosses]
    total = sum(a.sum() for a in areas)
    points, normals, colours, roughnesses = [], [], [], []
    cache: dict[int, np.ndarray] = {}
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
        points.append((part.attributes["POSITION"][corners] * weights).sum(1))
        normals.append(cross[face] / np.maximum(area[face, None], 1e-20))

        material = {} if part.material is None else doc["materials"][part.material]
        pbr = material.get("pbrMetallicRoughness", {})
        factor = np.array(pbr.get("baseColorFactor", (1, 1, 1, 1)), float)[:3]
        colour = np.broadcast_to(factor, (n, 3)).astype(np.float64)
        roughness = np.full(n, float(pbr.get("roughnessFactor", 1.0)))
        if "COLOR_0" in part.attributes:
            vertex = decoded(part.attributes["COLOR_0"], part.normalized["COLOR_0"])[:, :3]
            colour = colour * (vertex[corners] * weights).sum(1)
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            info = pbr.get(key)
            if not info:
                continue
            if info["index"] not in cache:
                cache[info["index"]] = texture(doc, blob, info)
            uv = texture_coordinates(part, info)
            pixels = lookup(cache[info["index"]], (uv[corners] * weights).sum(1))
            if key == "baseColorTexture":
                colour = colour * to_linear(pixels)
            else:
                roughness = roughness * pixels[:, 1]
        colours.append(to_srgb(colour))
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


def plane_basis(axis: np.ndarray) -> np.ndarray:
    """Two unit vectors (2, 3) across AXIS, right-handed with it."""
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(helper, axis)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(axis, u)])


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
    pick = rng.choice(len(xy), min(len(xy), RANSAC_POINTS), replace=False)
    p, n = xy[pick], normal[pick]
    i, j = rng.integers(len(p), size=(2, RANSAC_TRIES))
    det = n[i, 0] * n[j, 1] - n[i, 1] * n[j, 0]
    ok = np.abs(det) > 0.2
    i, j, det = i[ok], j[ok], det[ok]
    delta = p[j] - p[i]
    t = (delta[:, 0] * n[j, 1] - delta[:, 1] * n[j, 0]) / det
    centre = p[i] + t[:, None] * n[i]
    r = (np.linalg.norm(p[i] - centre, axis=1) + np.linalg.norm(p[j] - centre, axis=1)) / 2
    ok = (
        (r > low)
        & (r < high)
        & (np.abs(np.linalg.norm(p[i] - centre, axis=1) - r) < RANSAC_TOL * r)
    )
    centre, r = centre[ok], r[ok]
    best, found = 0.0, None
    for start in range(0, len(r), 200):
        c, radius = centre[start : start + 200], r[start : start + 200]
        d = p[None] - c[:, None]
        length = np.linalg.norm(d, axis=2)
        inlier = np.abs(length - radius[:, None]) < RANSAC_TOL * radius[:, None]
        inlier &= np.abs((d * n[None]).sum(2)) > RANSAC_ALIGN * length
        sector = ((np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) + 0.5) * SECTORS).astype(
            int
        ) % SECTORS
        row, col = np.nonzero(inlier)
        counts = np.bincount(row * SECTORS + sector[row, col], minlength=len(c) * SECTORS)
        covered = (counts.reshape(len(c), SECTORS) >= 3).sum(1)
        score = covered * radius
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
    near = (
        (off < 0.03 * r0) & (np.abs(radial) > 0.8) & (np.abs(samples.normals @ axis) < WALL_LEVEL)
    )
    near &= np.abs(h) < 1.2 * r0
    if near.sum() < 200:
        return None
    basis = plane_basis(axis)
    flat = across[near] @ basis.T
    sector = ((np.arctan2(flat[:, 1], flat[:, 0]) / (2 * np.pi) + 0.5) * SECTORS).astype(
        int
    ) % SECTORS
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
        ceiling = low + SLAB * (high - low)
        level = np.abs(samples.normals @ axis) < WALL_LEVEL
        slab = np.flatnonzero((h < ceiling) & level)
        basis = plane_basis(axis)
        xy = points[slab] @ basis.T
        normal = unit_rows(samples.normals[slab] @ basis.T)
        circle = ransac_circle(xy, normal, MIN_RADIUS * diagonal, 0.75 * diagonal, rng)
        if circle:
            centre2, radius, score = circle
            centre = centre2 @ basis + low * axis
            found.append((score, axis, centre, radius, ceiling - low))
    found.sort(key=lambda c: -c[0])
    best: tuple[float, Base] | None = None
    reasons = []
    for _, axis, centre, radius, slab_height in found[:4]:
        axis, centre, r0, slope = fit_cone(
            samples, axis, centre, radius, (-0.1 * radius, slab_height)
        )
        band = wall_band(samples, axis, centre, r0, slope)
        if band is None:
            continue
        low, high, coverage, residual = band
        height = high - low
        base = Base(
            axis,
            centre + low * axis,
            height,
            r0 + slope * low,
            r0 + slope * high,
            coverage,
            residual,
        )
        h, across = base.local(points)
        under = float(np.mean(h < -0.25 * base.lower))
        higher = np.linalg.norm(across[h > 1.2 * height], axis=1)
        above = float(np.mean(higher < ABOVE_REACH * base.lower)) if len(higher) else 0.0
        reason = None
        if coverage < MIN_COVERAGE:
            reason = f"its wall only goes {coverage:.0%} of the way round"
        elif residual > MAX_RESIDUAL:
            reason = f"its wall is uneven (off by {residual:.1%} of the radius)"
        elif not MIN_HEIGHT <= height / base.lower <= MAX_HEIGHT:
            reason = f"its height is {height / base.lower:.2f} radii"
        elif under > 0.02:
            reason = "much of the model lies below it"
        elif above < MIN_ABOVE:
            reason = "the model does not stand on it"
        if reason:
            reasons.append(reason)
            continue
        value = coverage * base.lower * (1 - residual / MAX_RESIDUAL / 2)
        if best is None or value > best[0]:
            best = value, base
    if best is None:
        why = (
            f"the best circle does not fit: {reasons[0]}"
            if reasons
            else "nothing round at either end"
        )
        raise Refused(why)
    return best[1]


# ---- silhouettes ----


def mask_path(camera: dict, frame_path: Path) -> Path | None:
    """The camera's mask; a path written on another computer or in a container is looked up
    under the folders above the frame file."""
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
    mask's edge lies, and how that moves per unit of lower radius and of underside height."""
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
    wider = mesh_frame.project(bottom[index] + delta * ring[index], camera)[0]
    higher = mesh_frame.project(bottom[index] + delta * base.axis, camera)[0]
    moves = np.stack(
        [((moved - pixel[index]) * normal[index]).sum(1) / delta for moved in (wider, higher)], 1
    )
    return offset, moves


def silhouette_error(base: Base, frame_path: Path) -> tuple[float, float] | None:
    """By how much the photos' masks move the lower radius and the underside height of BASE."""
    offsets, moves = [], []
    for camera in mesh_frame.load(frame_path)["frames"]:
        path = mask_path(camera, frame_path) if camera.get("mask") else None
        if path is None:
            continue
        found = edge_offsets(base, camera, mesh_frame.read_mask(path))
        if found:
            offsets.append(found[0])
            moves.append(found[1])
    if sum(map(len, offsets)) < MIN_EDGE_POINTS:
        return None
    offset, move = np.concatenate(offsets), np.concatenate(moves)
    x = least_squares(lambda x: move @ x - offset, np.zeros(2), loss="cauchy", f_scale=1.0).x
    return float(x[0]), float(x[1])


def top_recess(samples: Samples, base: Base) -> float:
    """How far under the rim the old surface near the edge reaches, within its limits."""
    h, across = base.local(samples.points)
    d = np.linalg.norm(across, axis=1)
    near = (samples.normals @ base.axis > 0.8) & (d > 0.75 * base.lower) & (d < 0.95 * base.upper)
    near &= (h > 0.6 * base.height) & (h < 1.3 * base.height)
    if near.sum() < 50:
        return MIN_RECESS
    lowest = float(np.percentile(h[near], 3)) / base.height
    return float(np.clip(1 - lowest + 0.02, MIN_RECESS, MAX_RECESS))


def resized(base: Base, dr: float, dz: float) -> Base:
    """BASE with its underside DZ higher and DR wider; the top stays."""
    height = base.height - dz
    lower = base.lower + dr
    upper = lower + float(np.clip((base.upper - lower) / height, MIN_TAPER, MAX_TAPER)) * height
    centre = base.centre + dz * base.axis
    return Base(base.axis, centre, height, lower, upper, base.coverage, base.residual)


def refine(base: Base, frame_path: Path) -> Base:
    """BASE, with the size the silhouettes show where the mesh disagrees with them."""
    found = base
    for step in range(SILHOUETTE_PASSES):
        error = silhouette_error(found, frame_path)
        if error is None:
            print("[WARN]: no usable masks; the size comes from the mesh alone")
            return base
        dr, dz = error
        note = f"radius {dr / base.lower:+.1%}, underside {dz / base.height:+.0%} of the height"
        if abs(dr) < SILHOUETTE_RADIUS * base.lower and abs(dz) < SILHOUETTE_HEIGHT * base.height:
            if not step:
                print(f"[INFO]: the photos agree with the mesh ({note})")
                return base
            break
        found = resized(found, dr, dz)
    dr, dz = found.lower - base.lower, base.height - found.height
    note = f"radius {dr / base.lower:+.1%}, underside {dz / base.height:+.0%} of the height"
    if abs(dr) > 0.15 * base.lower or not -0.3 * base.height < dz < 0.6 * base.height:
        print(f"[WARN]: the photos are too far off the mesh to be trusted ({note}); ignored")
        return base
    print(f"[INFO]: size taken from the photos: {note}")
    return found


# ---- the replacement ----


def weld(parts: list[Part]) -> list[np.ndarray]:
    """Per part, a vertex id shared by all vertices at the same place (UV seams split them)."""
    positions = np.vstack([p.attributes["POSITION"] for p in parts])
    ids = np.unique(positions, axis=0, return_inverse=True)[1].ravel()
    return np.split(ids, np.cumsum([len(p.attributes["POSITION"]) for p in parts])[:-1])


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


def keep_top(parts: list[Part], base: Base) -> tuple[list[Part], float]:
    """PARTS without the old base: what stands above it and what overhangs the rim, with the cut
    edges pulled into the new base and closed there. Also the share of the area above the old top
    that stays."""
    ids = weld(parts)
    count = int(max(i.max() for i in ids)) + 1
    starts = np.r_[0, np.cumsum([len(p.faces) for p in parts])]
    faces = np.vstack([i[p.faces] for i, p in zip(ids, parts, strict=True)])
    position = np.zeros((count, 3))
    for i, part in zip(ids, parts, strict=True):
        position[i] = part.attributes["POSITION"]
    h, across = base.local(position)
    d = np.linalg.norm(across, axis=1)
    height, ceiling = base.height, base.top
    rounding = ROUNDING * height
    inner = base.radius(h) - 1.5 * rounding  # inside this a vertex is hidden in the new base
    wall = base.radius(h) + WALL_TOL * base.lower

    fh = h[faces]
    outside = d[faces].mean(1) > wall[faces].mean(1)
    # what sticks out beyond the rim below the top stays only if it hangs from something above it
    overhang = np.zeros(count, bool)
    if outside.any():
        label = components(faces[outside], count)
        reach = np.zeros(count, bool)
        np.logical_or.at(reach, label, fh[outside].max(1) > (1 + OVERHANG) * height)
        overhang[faces[outside][reach[label]].ravel()] = True
        overhang &= (d > wall) | (h > height)
    keep = np.where(outside, fh.mean(1) >= height, fh.max(1) > (1 - CUT) * height)
    keep |= overhang[faces].any(1)

    # parts that the new base swallows whole are dead weight
    if keep.any():
        label = components(faces[keep], count)
        visible = np.zeros(count, bool)
        shows = (h > ceiling) | (d > base.radius(h))
        np.logical_or.at(visible, label, shows[faces[keep]].any(1))
        keep[np.flatnonzero(keep)[~visible[label]]] = False

    one, two = (position[faces[:, k]] - position[faces[:, 0]] for k in (1, 2))
    area = np.linalg.norm(np.cross(one, two), axis=1)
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
    new_h = np.where(on_cut & ~overhang, np.clip(h, 0.3 * height, ceiling - 0.08 * height), h)
    new_d = np.where(pull, np.minimum(d, inner), d)
    new_across = across * (new_d / np.maximum(d, 1e-20))[:, None]
    changed = (new_h != h) | (new_d != d)
    moved = base.centre + np.outer(new_h, base.axis) + new_across
    position = np.where(changed[:, None], moved, position)

    # close the cuts with a fan round the middle of each loop
    loop = np.zeros(0, int)
    centres = np.zeros((0, 3))
    if len(edges):
        graph = coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])), (count, count))
        vertex_loop = connected_components(graph, directed=False)[1]
        names, loop = np.unique(vertex_loop[edges[:, 0]], return_inverse=True)
        centres = np.zeros((len(names), 3))
        np.add.at(centres, loop, position[edges[:, 0]])
        centres /= np.bincount(loop)[:, None]

    owner = np.repeat(kept, 3)[cut]  # face of each cut edge
    corner = np.tile(np.arange(3), len(kept))[cut]
    out = []
    for k, part in enumerate(parts):
        new_faces = part.faces[keep[starts[k] : starts[k + 1]]]
        if not len(new_faces):
            continue
        attributes = dict(part.attributes)
        attributes["POSITION"] = position[ids[k]]
        mine = (owner >= starts[k]) & (owner < starts[k + 1])
        if mine.any():
            f = part.faces[owner[mine] - starts[k]]
            a = f[np.arange(len(f)), corner[mine]]
            b = f[np.arange(len(f)), (corner[mine] + 1) % 3]
            names, first, which = np.unique(loop[mine], return_index=True, return_inverse=True)
            n = len(attributes["POSITION"])
            for name, array in attributes.items():
                extra = array[a[first]].copy()
                if name == "POSITION":
                    extra = centres[names]
                elif name == "NORMAL":
                    extra[:] = -base.axis
                attributes[name] = np.concatenate([array, extra])
            new_faces = np.concatenate([new_faces, np.stack([b, a, n + which.ravel()], 1)])
        vertices, packed = np.unique(new_faces, return_inverse=True)
        attributes = {name: array[vertices] for name, array in attributes.items()}
        out.append(
            Part(part.name, attributes, packed.reshape(-1, 3), part.material, part.normalized)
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
    angle = a0 + turn * np.linspace(0, 1, ARC_STEPS + 1)
    return centre + radius * np.stack([np.cos(angle), np.sin(angle)], 1)


def profile(base: Base) -> np.ndarray:
    """(radius, height) along the new base from the middle of its underside to that of its top."""
    top = base.top
    low = np.array([base.lower, 0.0])
    high = np.array([float(base.radius(np.array(top))), top])
    rounding = ROUNDING * base.height
    bottom_arc = fillet(low, np.array([0.0, 0.0]), high, rounding)
    top_arc = fillet(high, low, np.array([0.0, top]), rounding)
    rings = np.linspace(0, 1, FLAT_RINGS + 1)
    wall = np.linspace(0, 1, 4)[1:-1, None]
    return np.concatenate(
        [
            rings[:-1, None] * bottom_arc[0],
            bottom_arc,
            bottom_arc[-1] + wall * (top_arc[0] - bottom_arc[-1]),
            top_arc,
            top_arc[-1] + rings[1:, None] * (np.array([0.0, top]) - top_arc[-1]),
        ]
    )


def lathe(base: Base, material: int) -> Part:
    """The new base: the profile turned round the axis, closed, smooth where it is rounded."""
    line = profile(base)
    step = np.diff(line, axis=0)
    normal = unit_rows(np.stack([step[:, 1], -step[:, 0]], 1))  # outward in (radius, height)
    normal = unit_rows(np.concatenate([normal[:1], normal[:-1] + normal[1:], normal[-1:]]))
    angle = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    basis = plane_basis(base.axis)
    ring = np.outer(np.cos(angle), basis[0]) + np.outer(np.sin(angle), basis[1])
    inner, inner_normal = line[1:-1], normal[1:-1]
    rows = len(inner)
    positions = base.centre + inner[:, 1, None, None] * base.axis + inner[:, 0, None, None] * ring
    normals = inner_normal[:, 1, None, None] * base.axis + inner_normal[:, 0, None, None] * ring
    poles = base.centre + line[[0, -1], 1, None] * base.axis
    positions = np.concatenate([positions.reshape(-1, 3), poles])
    normals = np.concatenate([normals.reshape(-1, 3), [-base.axis, base.axis]])

    j = np.arange(SEGMENTS)
    nxt = (j + 1) % SEGMENTS
    row = np.arange(rows - 1)[:, None] * SEGMENTS
    a, b, c, d = row + j, row + nxt, row + SEGMENTS + nxt, row + SEGMENTS + j
    sides = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]).reshape(-1, 3)
    low, high = rows * SEGMENTS, rows * SEGMENTS + 1
    under = np.stack([np.full(SEGMENTS, low), nxt, j], 1)
    last = (rows - 1) * SEGMENTS
    over = np.stack([np.full(SEGMENTS, high), last + j, last + nxt], 1)
    attributes = {"POSITION": positions, "NORMAL": unit_rows(normals).astype(np.float32)}
    return Part("base", attributes, np.concatenate([under, sides, over]), material, {})


def lit_evenly_median(colour: np.ndarray, across: np.ndarray) -> np.ndarray:
    """Median COLOUR, but of the dimmer half of the ways round (ACROSS: offsets from the axis) when
    the other half is much lighter: baked light washes out the side that faced the lamp."""
    angle = np.arctan2(across[:, 1], across[:, 0]) / (2 * np.pi) + 0.5
    sector = (angle * SECTORS).astype(int) % SECTORS
    light = colour @ np.array([0.2126, 0.7152, 0.0722])
    levels = np.full(SECTORS, np.nan)
    for i in np.unique(sector):
        levels[i] = np.median(light[sector == i])
    dim = levels[sector] <= np.nanmedian(levels)
    uneven = not dim.all() and np.median(light[~dim]) > UNEVEN_LIGHT * np.median(light[dim])
    return np.median(colour[dim] if uneven else colour, 0)


def rim_material(samples: Samples, base: Base, colour: str | None) -> dict:
    """One plain material: the median colour and roughness of the old rim wall."""
    h, across = base.local(samples.points)
    d = np.linalg.norm(across, axis=1)
    radial = np.einsum("ij,ij->i", samples.normals, across) / np.maximum(d, 1e-20)
    wall = (np.abs(d - base.radius(h)) < WALL_TOL * base.lower) & (np.abs(radial) > 0.7)
    # the middle of the wall: the edges carry spill from the table and the modelled top
    wall &= (h > 0.2 * base.height) & (h < 0.75 * base.height)
    if wall.sum() < 50:
        raise Refused("the wall is too thin to read its colour")
    if colour:
        srgb = np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    else:
        srgb = lit_evenly_median(samples.colour[wall], across[wall] @ plane_basis(base.axis).T)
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
    colour: str | None = None,
    diameter: float | None = None,
) -> Result:
    """Write MESH with an exact round base to OUTPUT; raises Refused and writes nothing."""
    doc, blob = read_glb(mesh)
    parts = parts_of(doc, blob)
    samples = sample(doc, blob, parts)
    base = find_base(samples, up)
    if frame:
        base = refine(base, frame)
    base.recess = top_recess(samples, base)
    material = rim_material(samples, base, colour)
    top, share = keep_top(parts, base)
    materials = [*doc.get("materials", []), material]
    new = lathe(base, len(materials) - 1)
    triangles = (sum(len(p.faces) for p in parts), sum(len(p.faces) for p in top), len(new.faces))
    top.append(new)
    result = Result(base, 1.0, share, closed(top), closed(parts), triangles)
    if diameter:
        result.scale = diameter / 1000 / (2 * base.lower)
        for part in top:
            part.attributes["POSITION"] = part.attributes["POSITION"] * result.scale
    write_glb(output, doc, blob, top, materials)
    return result


def direction(text: str) -> np.ndarray:
    named = {
        s + n: (-1 if s == "-" else 1) * np.eye(3)[i]
        for i, n in enumerate("xyz")
        for s in ("", "+", "-")
    }
    v = named.get(text.lower())
    if v is None:
        try:
            v = np.array([float(x) for x in text.split(",")]).reshape(3)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"{text!r} is not x, -y, ... or three numbers"
            ) from None
    return v / np.linalg.norm(v)


def hex_colour(text: str) -> str:
    if len(text) != 7 or text[0] != "#" or any(c not in "0123456789abcdefABCDEF" for c in text[1:]):
        raise argparse.ArgumentTypeError(f"{text!r} is not a colour like #8a7458")
    return text


def positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Give a miniature's round base an exact rim and underside (GLB in, GLB out)."
    )
    parser.add_argument("mesh", type=Path, help="the textured model (.glb)")
    parser.add_argument("-o", "--output", type=Path, help="default: <mesh>.round.glb")
    parser.add_argument("--up", type=direction, help="up direction, e.g. z or y (default: found)")
    parser.add_argument("--color", type=hex_colour, help="rim colour #rrggbb (default: measured)")
    parser.add_argument(
        "--diameter", type=positive, help="scale the model so the base is this wide, in mm"
    )
    parser.add_argument(
        "--frame", type=Path, help="the run's mesh_frame.json, to check the size on the photos"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output or args.mesh.with_suffix(".round.glb")
    try:
        done = round_base(args.mesh, output, args.frame, args.up, args.color, args.diameter)
    except Refused as error:
        print(
            f"[WARN]: no round base replaced, {args.mesh} is left as it is: {error}",
            file=sys.stderr,
        )
        return REFUSED
    base = done.base
    size, unit = (1000 * done.scale, " mm") if args.diameter else (1, "")
    up = ", ".join(f"{v:.3f}" for v in base.axis)
    lower, upper, height = (f"{v * size:.4g}{unit}" for v in (base.lower, base.upper, base.height))
    print(
        f"[INFO]: base: lower radius {lower}, upper {upper}, height {height}, up ({up}), "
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
