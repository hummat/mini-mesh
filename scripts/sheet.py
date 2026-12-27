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
"""One picture of a finished mesh: two photos beside the model seen from the same cameras, and below
the model turned by 90, 180 and 270 degrees and seen 60 degrees from above.

The mesh is a GLB in the frame of `mesh_frame.json` (the export's final mesh); a mesh that
`round_base.py` scaled says by how much. Rendering is a CPU raycast with the base colour and a lamp
at the camera, so it needs no GPU and no display.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_frame  # noqa: E402
from round_base import parts_of, read_glb  # noqa: E402

CELL = (480, 600)  # width and height of one picture
OVERSAMPLE = 2
MARGIN = 1.08  # room around the model in a picture


class Model:
    """The mesh of a GLB in the camera frame, ready to be rendered."""

    def __init__(self, path: Path) -> None:
        import open3d as o3d

        doc, blob = read_glb(path)
        parts = parts_of(doc, blob)
        scale = float(doc["asset"].get("extras", {}).get("mini_mesh_scale", 1.0))
        vertices, faces, uvs, textures, which, factors = [], [], [], [], [], []
        offset = 0
        for part in parts:
            vertices.append(part.position / scale)
            faces.append(part.faces + offset)
            offset += len(part.position)
            material = {} if part.material is None else doc["materials"][part.material]
            pbr = material.get("pbrMetallicRoughness", {})
            factor = np.array(pbr.get("baseColorFactor", (1, 1, 1, 1)), float)[:3]
            uv = np.zeros((len(part.faces), 3, 2))
            texture = -1
            info = pbr.get("baseColorTexture")
            if info:
                name = f"TEXCOORD_{info.get('texCoord', 0)}"
                stored = part.attributes[name].astype(np.float64)
                if name in part.normalized:
                    stored /= np.iinfo(part.attributes[name].dtype).max
                uv = stored[part.faces]
                image = doc["images"][doc["textures"][info["index"]]["source"]]
                view = doc["bufferViews"][image["bufferView"]]
                start = view.get("byteOffset", 0)
                with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as picture:
                    textures.append(np.asarray(picture.convert("RGB"), np.float32) / 255)
                texture = len(textures) - 1
            uvs.append(uv)
            which.append(np.full(len(part.faces), texture))
            factors.append(np.tile(factor ** (1 / 2.2), (len(part.faces), 1)))
        self.vertices = np.concatenate(vertices)
        self.faces = np.concatenate(faces)
        self.uvs = np.concatenate(uvs)
        self.which = np.concatenate(which)
        self.factors = np.concatenate(factors)
        self.textures = textures
        triangles = self.vertices[self.faces]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-20)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(
            o3d.core.Tensor(self.vertices.astype(np.float32)),
            o3d.core.Tensor(self.faces.astype(np.uint32)),
        )

    def render(self, origin: np.ndarray, directions: np.ndarray) -> Image.Image:
        """The model along the world DIRECTIONS (h, w, 3) from ORIGIN, on white."""
        import open3d as o3d

        rays = np.empty((*directions.shape[:2], 6), np.float32)
        rays[..., :3] = origin
        rays[..., 3:] = directions
        hit = self.scene.cast_rays(o3d.core.Tensor(rays))
        face = hit["primitive_ids"].numpy().astype(np.int64)
        seen = np.isfinite(hit["t_hit"].numpy())
        face, uv = face[seen], hit["primitive_uvs"].numpy()[seen]
        weights = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
        colour = self.factors[face].copy()
        for index, texture in enumerate(self.textures):
            here = self.which[face] == index
            at = (self.uvs[face[here]] * weights[here, :, None]).sum(1)
            h, w = texture.shape[:2]
            x = np.minimum((np.mod(at[:, 0], 1) * w).astype(np.int64), w - 1)
            y = np.minimum((np.mod(at[:, 1], 1) * h).astype(np.int64), h - 1)
            colour[here] *= texture[y, x]
        ray = directions[seen]
        facing = np.abs((self.normals[face] * ray).sum(1)) / np.linalg.norm(ray, axis=1)
        picture = np.ones((*directions.shape[:2], 3), np.float32)
        picture[seen] = colour * (0.45 + 0.6 * facing[:, None])
        return Image.fromarray((picture.clip(0, 1) * 255).astype(np.uint8))


def pixel_grid(box: tuple[float, float, float, float]) -> np.ndarray:
    """Pixel coordinates (h, w, 2) of an oversampled cell that shows BOX (x0, y0, x1, y1)."""
    w, h = CELL[0] * OVERSAMPLE, CELL[1] * OVERSAMPLE
    x = box[0] + (np.arange(w) + 0.5) / w * (box[2] - box[0])
    y = box[1] + (np.arange(h) + 0.5) / h * (box[3] - box[1])
    return np.stack(np.meshgrid(x, y), -1)


def framed(uv: np.ndarray) -> tuple[float, float, float, float]:
    """The box of a cell's proportions around the points UV, with a margin."""
    low, high = uv.min(0), uv.max(0)
    centre, size = (low + high) / 2, (high - low) * MARGIN
    height = max(size[1], size[0] * CELL[1] / CELL[0])
    width = height * CELL[0] / CELL[1]
    return (
        centre[0] - width / 2,
        centre[1] - height / 2,
        centre[0] + width / 2,
        centre[1] + height / 2,
    )


def from_camera(model: Model, camera: dict) -> tuple[Image.Image, Image.Image | None]:
    """The photo of CAMERA (None when it is gone) and the model from there, cropped to the model."""
    uv, depth = mesh_frame.project(model.vertices, camera)
    box = framed(uv[depth > 0])
    pixels = pixel_grid(box)
    k = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]])
    k1, k2, k3, _, p1, p2 = camera["distortion"]
    if any((k1, k2, k3, p1, p2)):
        import cv2

        flat = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, np.array([k1, k2, p1, p2, k3]))
        plane = flat.reshape(pixels.shape)
    else:
        plane = (pixels - (camera["cx"], camera["cy"])) / (camera["fx"], camera["fy"])
    c2w = np.asarray(camera["c2w"], float)
    local = np.stack([plane[..., 0], -plane[..., 1], -np.ones(plane.shape[:2])], -1)
    rendered = model.render(c2w[:3, 3], local @ c2w[:3, :3].T)

    path = Path(camera["image"])
    if not path.is_file():
        return rendered, None
    with Image.open(path) as image:
        image = image.convert("RGBA") if image.mode in ("RGBA", "LA", "P") else image.convert("RGB")
        scale = image.width / camera["w"]  # the intrinsics may be of a larger or smaller copy
        photo = image.transform(
            (CELL[0] * OVERSAMPLE, CELL[1] * OVERSAMPLE),
            Image.Transform.EXTENT,
            tuple(v * scale for v in box),
            Image.Resampling.BILINEAR,
            fillcolor="white" if image.mode == "RGB" else (255, 255, 255, 255),
        )
    if photo.mode == "RGBA":
        photo = Image.alpha_composite(Image.new("RGBA", photo.size, "white"), photo)
    return rendered, photo.convert("RGB")


def turned(model: Model, up: np.ndarray, towards: np.ndarray, elevation: float) -> Image.Image:
    """The model from ELEVATION degrees above, on the side that TOWARDS (level, unit) points to."""
    centre = (model.vertices.min(0) + model.vertices.max(0)) / 2
    radius = np.linalg.norm(model.vertices - centre, axis=1).max()
    e = np.radians(elevation)
    back = np.cos(e) * towards + np.sin(e) * up
    origin = centre + back * radius * 6
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    above = np.cross(back, right)
    local = model.vertices - origin
    depth = -local @ back
    uv = np.stack([local @ right / depth, -(local @ above) / depth], 1)
    pixels = pixel_grid(framed(uv))
    directions = pixels[..., 0, None] * right - pixels[..., 1, None] * above - back
    return model.render(origin, directions)


def levelled(vector: np.ndarray, up: np.ndarray) -> np.ndarray:
    flat = vector - up * (vector @ up)
    return flat / np.linalg.norm(flat)


def chosen(frames: list[dict], up: np.ndarray) -> list[dict]:
    """Two cameras near the model's height, on opposite sides."""
    centres = np.array([mesh_frame.camera_centre(f) for f in frames])
    centres -= centres.mean(0)
    height = np.abs(centres @ up) / np.maximum(np.linalg.norm(centres, axis=1), 1e-12)
    low = [i for i in range(len(frames)) if height[i] <= height.min() + 0.2]  # the lowest ring
    first = low[0]
    sides = np.array([levelled(centres[i], up) for i in low])
    second = low[int(np.argmin(sides @ levelled(centres[first], up)))]
    return [frames[first], frames[second]]


def sheet(mesh: Path, frame: Path) -> Image.Image:
    frames = mesh_frame.load(frame)["frames"]
    up = np.mean([np.asarray(f["c2w"], float)[:3, 1] for f in frames], axis=0)
    up /= np.linalg.norm(up)
    model = Model(mesh)
    first, second = chosen(frames, up)
    cells: list[tuple[int, int, str, Image.Image]] = []
    for column, camera in enumerate((first, second)):
        rendered, photo = from_camera(model, camera)
        if photo is not None:
            cells.append((2 * column, 0, "photo", photo))
        cells.append((2 * column + 1, 0, "model", rendered))
    towards = levelled(mesh_frame.camera_centre(first) - model.vertices.mean(0), up)
    side = np.cross(up, towards)
    for column, (direction, label) in enumerate(
        ((side, "turned 90"), (-towards, "turned 180"), (-side, "turned 270"))
    ):
        cells.append((column, 1, label, turned(model, up, direction, 10)))
    cells.append((3, 1, "from above, 60", turned(model, up, towards, 60)))

    page = Image.new("RGB", (4 * CELL[0], 2 * CELL[1]), "white")
    draw = ImageDraw.Draw(page)
    for column, row, label, picture in cells:
        corner = (column * CELL[0], row * CELL[1])
        page.paste(picture.resize(CELL, Image.Resampling.LANCZOS), corner)
        draw.text((corner[0] + 8, corner[1] + 8), label, fill=(110, 110, 110), font_size=18)
    return page


def fitted(path: Path) -> Image.Image:
    """The object of a masked picture on white, filling a cell."""
    with Image.open(path) as image:
        image = image.convert("RGBA")
        box = image.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
        image = image.crop(box) if box else image
        cell = Image.new("RGBA", CELL, "white")
        scale = min(CELL[0] / image.width, CELL[1] / image.height) / MARGIN
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
        cell.alpha_composite(image, ((CELL[0] - size[0]) // 2, (CELL[1] - size[1]) // 2))
    return cell.convert("RGB")


def sides_sheet(mesh: Path, pictures: dict[str, Path]) -> Image.Image:
    """For a model without cameras, which looks along +z with +y up: each picture of a side above
    the model from that side."""
    azimuths = {"front": 0, "left": 90, "back": 180, "right": 270}  # towards the figure's left
    model = Model(mesh)
    up = np.array([0.0, 1.0, 0.0])
    page = Image.new("RGB", (len(azimuths) * CELL[0], 2 * CELL[1]), "white")
    draw = ImageDraw.Draw(page)
    for column, (side, azimuth) in enumerate(azimuths.items()):
        a = np.radians(azimuth)
        rendered = turned(model, up, np.array([np.sin(a), 0.0, np.cos(a)]), 0)
        cells = [rendered.resize(CELL, Image.Resampling.LANCZOS)]
        if side in pictures:
            cells.insert(0, fitted(pictures[side]))
        for row, picture in enumerate(cells):
            page.paste(picture, (column * CELL[0], (2 - len(cells) + row) * CELL[1]))
        label = f"{side}: picture and model" if side in pictures else f"{side}: model"
        draw.text((column * CELL[0] + 8, 8), label, fill=(110, 110, 110), font_size=18)
    return page


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One picture of a finished mesh.")
    parser.add_argument("mesh", type=Path, help="The finished GLB")
    compared = parser.add_mutually_exclusive_group(required=True)
    compared.add_argument("--frame", type=Path, help="The run's mesh_frame.json")
    compared.add_argument(
        "--pictures",
        nargs="+",
        metavar="SIDE=PICTURE",
        help="For a model without cameras that looks along +z: masked pictures of its "
        "front, left, back and right",
    )
    parser.add_argument("-o", "--output", type=Path, help="default: <mesh>.sheet.jpg")
    args = parser.parse_args(argv)
    output = args.output or args.mesh.with_suffix(".sheet.jpg")
    if args.frame:
        page = sheet(args.mesh, args.frame)
    else:
        pictures = {side: Path(path) for side, _, path in (p.partition("=") for p in args.pictures)}
        page = sides_sheet(args.mesh, pictures)
    page.save(output, quality=92)
    print(f"[INFO]: Picture sheet -> {output}")


if __name__ == "__main__":
    main()
