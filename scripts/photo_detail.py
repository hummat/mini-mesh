#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "open3d>=0.19",
#     "opencv-python-headless>=4.9",
#     "pillow>=10",
#     "scipy>=1.11",
# ]
# ///
"""Sharper base colour: the broad colour of the trained texture, the fine detail of the photos
(`export --photo-detail`).

Training averages the photos, so eyes, links of mail and painted lines come out soft. Here each
photo is compared with the mesh rendered from its camera: what the photo shows finer than a few
pixels is multiplied onto the trained colour, texel by texel, mostly from the photo that looks most
squarely at it, and no stronger than other photos show it too. Only the base colour changes. A
photo that does not fit its camera is shifted by at most a couple of pixels, so the photos must be
sharp and the cameras good; a glint in one photo can stay in the paint.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_frame  # noqa: E402
import object_bound  # noqa: E402
from round_base import parts_of, read_glb  # noqa: E402

LONGEST = 1600  # photos are worked on at this longest side of the figure's window at most
REFERENCE = 700  # the window size, px, at which the lengths in pixels below hold
SPLIT = 3.0  # px: finer than this comes from the photos, coarser from the trained texture
EDGE_CLEAR = (1.0, 3.0)  # px from an outline or a depth step: a photo counts from nothing to fully
FLOW_MAX = 2.0  # px a photo may be moved onto the render
EPS = 0.005  # in linear light; keeps the ratios of near black texels finite
FINE_LIMIT = 1.2  # of the log ratio
SUPERSAMPLE = 3
MOST_RAYS = 8_000_000  # per render; fewer samples per pixel for large windows
CHUNK = 200_000  # texels at a time
LUMA = np.float32([0.2126, 0.7152, 0.0722])


def linear(x: np.ndarray) -> np.ndarray:
    x = np.float32(x) / 255 if x.dtype == np.uint8 else x
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb8(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    curve = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return (curve * 255 + 0.5).astype(np.uint8)


def sample(image: np.ndarray, x: np.ndarray, y: np.ndarray, how: int = cv2.INTER_LINEAR):
    """IMAGE (h, w, c) at the pixel-index coordinates x, y (flat arrays), shape (n, c)."""
    n, width = len(x), 4096
    pad = -n % width
    mx = np.pad(np.float32(x), (0, pad)).reshape(-1, width)
    my = np.pad(np.float32(y), (0, pad)).reshape(-1, width)
    image = image if image.ndim == 3 else image[..., None]
    if not n:  # a photo may see none of a chunk of texels, and remap takes no empty map
        return np.empty((0, image.shape[2]), image.dtype)
    parts = [  # remap takes at most four channels
        cv2.remap(image[..., c : c + 4], mx, my, how, borderMode=cv2.BORDER_REPLICATE).reshape(
            mx.size, -1
        )
        for c in range(0, image.shape[2], 4)
    ]
    return np.hstack(parts)[:n]


def blur_inside(x: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of X that sees only the pixels of MASK."""
    m = np.float32(mask)
    total = cv2.GaussianBlur(x * (m[..., None] if x.ndim == 3 else m), (0, 0), sigma)
    weight = np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-6)
    return total / (weight[..., None] if x.ndim == 3 else weight)


def flow_input(image: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    grey = cv2.cvtColor(srgb8(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
    grey -= blur_inside(grey, mask, 8 * scale)
    grey /= np.sqrt(blur_inside(grey * grey, mask, 8 * scale)) + 8
    return np.where(mask, np.clip(128 + 55 * grey, 0, 255), 128).astype(np.uint8)


def align(render, photo, alpha, mask, scale):
    """PHOTO and ALPHA moved by a smooth flow of a few pixels onto RENDER."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    flow = dis.calc(flow_input(render, mask, scale), flow_input(photo, mask, scale), None)
    flow = blur_inside(flow, mask, 4 * scale)
    length = np.linalg.norm(flow, axis=-1, keepdims=True)
    flow *= np.minimum(1, FLOW_MAX * scale / np.maximum(length, 1e-6))
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]].astype(np.float32)
    to = (xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_CUBIC)
    moved = np.clip(cv2.remap(photo, *to, borderMode=cv2.BORDER_REPLICATE), 0, 1)
    return moved, cv2.remap(alpha, *to)


class Surface:
    """The triangles of a GLB in the camera frame, with their texture coordinates."""

    def __init__(self, path: Path):
        self.doc, self.blob = read_glb(path)
        parts = parts_of(self.doc, self.blob)
        images = {
            i: self.image_of(p)
            for i, p in enumerate(parts)
            if "baseColorTexture" in self.material(p).get("pbrMetallicRoughness", {})
        }
        if not images:
            raise SystemExit(f"[ERROR]: {path} has no base colour texture")
        # the largest part's: clean_mesh.py gives the cap under a cut figure a texture of its own
        self.image = images[max(images, key=lambda i: len(parts[i].faces))]
        textured = {i for i, image in images.items() if image == self.image}
        v = [p.position for p in parts]
        offsets = np.cumsum([0, *(len(p) for p in v)])
        self.vertices = np.concatenate(v).astype(np.float64)
        self.faces = np.concatenate([p.faces + o for p, o in zip(parts, offsets, strict=False)])
        self.uv = np.concatenate(
            [
                texture_coordinates(p) if i in textured else np.zeros((len(p.position), 2))
                for i, p in enumerate(parts)
            ]
        ).astype(np.float32)
        counts = [len(p.faces) for p in parts]
        self.textured = np.repeat([i in textured for i in range(len(parts))], counts)
        self.size = float(np.linalg.norm(np.ptp(self.vertices, axis=0)))
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(np.float32(self.vertices)), o3d.core.Tensor(np.uint32(self.faces))
        )
        view = self.doc["bufferViews"][self.doc["images"][self.image]["bufferView"]]
        start = view.get("byteOffset", 0)
        encoded = np.frombuffer(self.blob[start : start + view["byteLength"]], np.uint8)
        self.base = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def material(self, part) -> dict:
        return {} if part.material is None else self.doc["materials"][part.material]

    def image_of(self, part) -> int:
        texture = self.material(part)["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        return self.doc["textures"][texture]["source"]

    def cast(self, rays: np.ndarray):
        hit = self.scene.cast_rays(o3d.core.Tensor(np.float32(rays)))
        return hit["t_hit"].numpy(), hit["primitive_ids"].numpy(), hit["primitive_uvs"].numpy()


def texture_coordinates(part) -> np.ndarray:
    stored = part.attributes["TEXCOORD_0"]
    uv = stored.astype(np.float64)
    if "TEXCOORD_0" in part.normalized:
        uv /= np.iinfo(stored.dtype).max
    return uv


@dataclass
class View:
    """One photo, ready to be asked for its colour at a surface point."""

    camera: dict
    x0: int  # the window of the photo that shows the mesh, photo px
    y0: int
    scale: float  # working pixels per photo pixel
    data: np.ndarray  # (h, w, 6): log broad colour of the render, log fine part of the photo
    ramp: np.ndarray  # (h, w): how much the photo counts there

    def pixels(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv, _ = mesh_frame.project(points, self.camera)
        return (
            (uv[:, 0] - self.x0) * self.scale - 0.5,
            (uv[:, 1] - self.y0) * self.scale - 0.5,
        )


def render(surface: Surface, camera: dict, texture, x0: int, y0: int, w: int, h: int, scale):
    """Unlit linear render of TEXTURE in the (W, H) window at (X0, Y0), its coverage and depth."""
    ss = max(1, min(SUPERSAMPLE, int(np.sqrt(MOST_RAYS / (w * h)))))
    px = x0 + (np.arange(w * ss) + 0.5) / (scale * ss)
    py = y0 + (np.arange(h * ss) + 0.5) / (scale * ss)
    x, y = np.meshgrid((px - camera["cx"]) / camera["fx"], (py - camera["cy"]) / camera["fy"])
    k1, k2, k3, _, p1, p2 = camera["distortion"]
    x, y = object_bound.undistort(x, y, (k1, k2, k3, p1, p2))
    c2w = np.asarray(camera["c2w"], dtype=float)
    directions = np.stack([x, -y, -np.ones_like(x)], -1) @ c2w[:3, :3].T
    rays = np.concatenate([np.broadcast_to(c2w[:3, 3], directions.shape), directions], -1)
    t, face, bary = surface.cast(rays)
    hit = np.isfinite(t)
    uv = surface.uv[surface.faces[face[hit]]]
    b = bary[hit]
    uv = uv[:, 0] * (1 - b[:, :1] - b[:, 1:]) + uv[:, 1] * b[:, :1] + uv[:, 2] * b[:, 1:]

    def down(a):
        return a.reshape(h, ss, w, ss, -1).sum((1, 3))

    cover = down(np.float32(hit)[..., None])[..., 0]
    colour = np.zeros((*hit.shape, 3), np.float32)
    size = np.float32([texture.shape[1], texture.shape[0]])
    colour[hit] = sample(texture, *(uv * size - 0.5).T)
    depth = down(np.where(hit, t, 0)[..., None])[..., 0] / np.maximum(cover, 1)
    return down(colour) / np.maximum(cover, 1)[..., None], cover / ss**2, depth


def view_of(surface: Surface, camera: dict, texture: np.ndarray) -> View | None:
    """The view of CAMERA, or None when its photo shows nothing of the mesh."""
    picture = cv2.imread(camera["image"], cv2.IMREAD_COLOR)
    if picture is None:
        raise SystemExit(f"[ERROR]: cannot read {camera['image']}")
    height, width = picture.shape[:2]
    uv, depth = mesh_frame.project(surface.vertices, camera)
    uv = uv[depth > 0]
    if not len(uv):
        return None
    x0, y0 = np.clip(np.floor(uv.min(0)) - 8, 0, (width, height)).astype(int)
    x1, y1 = np.clip(np.ceil(uv.max(0)) + 8, 0, (width, height)).astype(int)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    scale = min(1.0, LONGEST / max(x1 - x0, y1 - y0))
    w, h = round((x1 - x0) * scale), round((y1 - y0) * scale)
    lengths = max(1.0, max(w, h) / REFERENCE)

    def window(a):
        a = a[y0:y1, x0:x1]
        return a if scale == 1 else cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)

    photo = linear(cv2.cvtColor(window(picture), cv2.COLOR_BGR2RGB))
    if camera.get("mask"):
        mask = mesh_frame.read_mask(camera["mask"])
        if mask.shape != (height, width):
            raise SystemExit(f"[ERROR]: {camera['mask']} is not as large as its photo")
        alpha = window(np.float32(mask))
    else:
        alpha = np.ones((h, w), np.float32)
    rendered, cover, depth = render(surface, camera, texture, x0, y0, w, h, scale)
    seen = (cover > 0.5) & (alpha > 0.5)
    if not seen.any():
        return None
    photo, alpha = align(rendered, photo, alpha, seen, lengths)
    seen = (cover > 0.5) & (alpha > 0.5)
    step = ndimage.maximum_filter(np.where(cover > 0.5, depth, -1e9), 3) - ndimage.minimum_filter(
        np.where(cover > 0.5, depth, 1e9), 3
    )
    inner = cv2.erode(np.uint8(seen), np.ones((3, 3), np.uint8)) > 0
    away = cv2.distanceTransform(np.uint8(seen & (step <= 0.01 * surface.size)), cv2.DIST_L2, 5)
    near, far = (lengths * e for e in EDGE_CLEAR)
    ramp = np.clip((away - near) / (far - near), 0, 1).astype(np.float32)
    broad = np.log(blur_inside(rendered, inner, SPLIT * lengths) + EPS)
    fine = np.log(photo + EPS) - np.log(blur_inside(photo, inner, SPLIT * lengths) + EPS)
    data = np.dstack([broad, np.clip(fine, -FINE_LIMIT, FINE_LIMIT)]).astype(np.float32)
    return View(camera, int(x0), int(y0), scale, data, ramp)


def texels(surface: Surface, height: int, width: int):
    """Flat indices of the textured faces' texels, their surface points and smooth unit normals."""
    v, f = surface.vertices, surface.faces
    face_normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    _, weld = np.unique(v.round(6), axis=0, return_inverse=True)
    normals = np.zeros((weld.max() + 1, 3))
    for k in range(3):
        np.add.at(normals, weld[f[:, k]], face_normal)
    normals = normals[weld]
    face = np.full((height, width), -1, np.int32)
    bary = np.zeros((height, width, 2), np.float32)
    corners = surface.uv[f].astype(np.float64) * (width, height) - 0.5
    for i in np.flatnonzero(surface.textured):
        a, b, c = corners[i]
        lo = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), (width, height))
        hi = np.minimum(hi, (width - 1, height - 1))
        e1, e2 = b - a, c - a
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-12:
            continue
        x = np.arange(lo[0], hi[0] + 1) - a[0]
        y = (np.arange(lo[1], hi[1] + 1) - a[1])[:, None]
        s = (x * e2[1] - y * e2[0]) / det
        t = (y * e1[0] - x * e1[1]) / det
        inside = (s >= -1e-4) & (t >= -1e-4) & (s + t <= 1 + 1e-4)
        yy, xx = np.nonzero(inside)
        face[yy + lo[1], xx + lo[0]] = i
        bary[yy + lo[1], xx + lo[0]] = np.stack([s[inside], t[inside]], 1)
    index = np.flatnonzero(face.ravel() >= 0)
    tri = f[face.ravel()[index]]
    b = bary.reshape(-1, 2)[index]
    weights = np.stack([1 - b.sum(1), b[:, 0], b[:, 1]], 1)[..., None]
    points = np.float32((v[tri] * weights).sum(1))
    normal = (normals[tri] * weights).sum(1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return index, points, np.float32(normal)


def quantile(sorted_values: np.ndarray, count: np.ndarray, q: float) -> np.ndarray:
    """The Q quantile of the first COUNT values along axis 0."""
    position = q * np.maximum(count - 1, 0)
    a, b = np.floor(position).astype(int), np.ceil(position).astype(int)
    low = np.take_along_axis(sorted_values, a[None, :, None], 0)[0]
    high = np.take_along_axis(sorted_values, b[None, :, None], 0)[0]
    with np.errstate(invalid="ignore"):
        between = low + (high - low) * np.float32(position - a)[:, None]
    return np.where(count[:, None] > 0, between, 0)


def fuse(surface: Surface, views: list[View], points, normals) -> tuple[np.ndarray, np.ndarray]:
    """Log colour (n, 3) of the surface POINTS from VIEWS and how far (0 to 1) to trust it."""
    values = np.zeros((len(views), len(points), 6), np.float32)
    squareness = np.zeros((len(views), len(points)), np.float32)
    for k, view in enumerate(views):
        centre = np.float32(view.camera["c2w"])[:3, 3]
        to = centre - points
        distance = np.linalg.norm(to, axis=1)
        cos = (to * normals).sum(1) / distance
        x, y = view.pixels(points)
        h, w = view.ramp.shape
        j = np.flatnonzero((cos > 0.15) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1))
        ramp = sample(view.ramp, x[j], y[j])[:, 0]
        j, ramp = j[ramp > 0], ramp[ramp > 0]
        rays = np.empty((len(j), 6), np.float32)
        rays[:, :3] = centre
        rays[:, 3:] = -to[j]
        seen = surface.cast(rays)[0] >= 1 - 0.003 * surface.size / distance[j]
        j, ramp = j[seen], ramp[seen]
        values[k, j] = sample(view.data, x[j], y[j], cv2.INTER_CUBIC)
        values[k, j, 3:] = np.clip(values[k, j, 3:], -FINE_LIMIT, FINE_LIMIT)
        fade = np.clip((cos[j] - 0.15) / 0.2, 0, 1)
        squareness[k, j] = ramp * fade * np.maximum(cos[j], 0) ** 2
    # the three views that look most squarely at a texel share it, the fourth's weight taken off
    weight = squareness**3
    if len(views) > 3:
        weight = np.maximum(weight - np.partition(weight, len(views) - 4, axis=0)[-4], 0)
    total = weight.sum(0)
    mixed = np.einsum("kn,knc->nc", weight, values) / np.maximum(total, 1e-12)[:, None]
    # no finer detail than other views show too: between their 10th and 75th percentile
    usable = squareness > 0.05
    count = usable.sum(0)
    ordered = np.where(usable[..., None], values[..., 3:], np.inf)
    ordered.sort(axis=0)
    fine = mixed[:, 3:]
    limited = np.clip(fine, quantile(ordered, count, 0.1), quantile(ordered, count, 0.75))
    colour = mixed[:, :3] + np.where((count >= 3)[:, None], limited, fine)
    trust = np.where(total > 0, np.clip(squareness.max(0) / 0.2, 0, 1), 0)
    return colour, trust.astype(np.float32)


def detailed_texture(surface: Surface, views: list[View]) -> np.ndarray:
    height, width = surface.base.shape[:2]
    index, points, normals = texels(surface, height, width)
    old = np.log(linear(surface.base).reshape(-1, 3)[index] + EPS)
    new = old.copy()
    trust = np.zeros(len(index), np.float32)
    for start in range(0, len(index), CHUNK):
        part = slice(start, start + CHUNK)
        colour, trust[part] = fuse(surface, views, points[part], normals[part])
        new[part] = np.where(trust[part, None] > 0, colour, old[part])

    def full(a):
        out = np.zeros((height * width, *a.shape[1:]), np.float32)
        out[index] = a
        return out.reshape(height, width, *a.shape[1:])

    covered = full(np.ones(len(index), np.float32))
    spread = full(trust)
    spread = np.minimum(spread, blur_inside(spread, covered > 0, 3 * width / 2048))
    a = spread.ravel()[index][:, None]
    out = full(srgb8(np.exp(old + a * (new - old)) - EPS).astype(np.float32))
    _, nearest = ndimage.distance_transform_edt(covered == 0, return_indices=True)
    print(f"[INFO]: {np.mean(a == 0):.0%} of the surface is in no photo and keeps its colour")
    return out[nearest[0], nearest[1]].astype(np.uint8)


def write(surface: Surface, texture: np.ndarray, output: Path) -> None:
    """The GLB of SURFACE with the image of its base colour replaced, everything else as it is."""
    doc, blob = surface.doc, surface.blob
    image = doc["images"][surface.image]
    jpeg = image.get("mimeType") == "image/jpeg"
    bgr = cv2.cvtColor(texture, cv2.COLOR_RGB2BGR)
    options = [cv2.IMWRITE_JPEG_QUALITY, 95] if jpeg else []
    encoded = cv2.imencode(".jpg" if jpeg else ".png", bgr, options)[1].tobytes()
    chunk = bytearray()
    for i, view in enumerate(doc["bufferViews"]):
        start = view.get("byteOffset", 0)
        data = encoded if i == image["bufferView"] else blob[start : start + view["byteLength"]]
        chunk += b"\0" * (-len(chunk) % 4)
        view["byteOffset"], view["byteLength"] = len(chunk), len(data)
        chunk += data
    chunk += b"\0" * (-len(chunk) % 4)
    doc["buffers"][0]["byteLength"] = len(chunk)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    output.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(chunk))
        + struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(chunk), b"BIN\0")
        + chunk
    )


def photo_detail(mesh: Path, frame: Path, output: Path) -> None:
    surface = Surface(mesh)
    base = linear(surface.base)
    cameras = mesh_frame.load(frame)["frames"]
    views = [v for c in cameras if (v := view_of(surface, c, base)) is not None]
    if not views:
        raise SystemExit("[ERROR]: no photo shows the mesh")
    print(f"[INFO]: detail from {len(views)} of {len(cameras)} photos")
    write(surface, detailed_texture(surface, views), output)
    print(f"[INFO]: base colour with the photos' detail -> {output}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Add the photos' fine detail to a textured mesh.")
    parser.add_argument("mesh", type=Path, help="Textured GLB in the frame of the cameras")
    parser.add_argument("--frame", type=Path, required=True, help="Its mesh_frame.json")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    photo_detail(args.mesh, args.frame, args.output)


if __name__ == "__main__":
    main()
