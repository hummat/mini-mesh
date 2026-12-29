#!/usr/bin/env python3
"""Check a processed dataset before training: the data of the browser viewer's Prep view.

The view shows the camera poses, the SfM points and, for masked data, the masks' visual hull
(scripts/object_bound.py), the object's box and the sphere the sdfstudio fork scales the object
into. Every input image appears as a thumbnail, cropped to the object on masked data, with its
mask and the hull's projected outline, worst first. An image can carry these flags:

- `empty`: its mask holds no pixel;
- `hull`: its mask disagrees with the hull's silhouette. More than HULL_EXTRA of the mask lies
  outside it: the mask holds a part that most other masks drop, so the hull lost it (a thin
  staff that SAM 3 drops in most frames shows up here, in the frames that keep it). Or the IoU
  of the two is below HULL_IOU: the mask drops a large part the other masks keep, or the pose
  is off. A visual hull is never tight (it fills what no camera sees around), so the IoU of a
  clean frame stays well below 1;
- `border`: its mask touches the image border, so the object may be cut off;
- `unposed`: SfM could not place it, so training leaves it out.

Writes prep.json, its arrays and thumbnails into OUT. `mini-mesh-viewer export DATA -o prep.html
--inputs-only` makes one HTML file of them that opens anywhere. `--picture` draws the check as one
image, for whoever has no browser at hand. Needs numpy and Pillow.

    python3 scripts/prep_viewer.py DATA/transforms.json --out-dir OUT
    python3 scripts/prep_viewer.py DATA/transforms.json --picture DATA/prep.jpg
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import textwrap
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
from mesh_frame import project
from object_bound import MIN_VIEWS, View, camera, carve_object, make_view, object_bound
from PIL import Image, ImageDraw

sys.path.append(str(Path(__file__).resolve().parents[1] / "viewer" / "backend"))
from mini_mesh_viewer.paths import allowed  # noqa: E402

THUMB = 256  # long side of the thumbnails, in pixels
SUPERSAMPLE = 3  # hull silhouettes are rasterised at this many times the thumbnail size
CROP_MARGIN = 0.12  # room around the object in a thumbnail, as a share of its long side
JPEG_QUALITY = 82
HULL_IOU = 0.6  # IoU of mask and hull silhouette below which a frame is flagged
HULL_EXTRA = 0.01  # share of the mask outside the hull's silhouette above which it is flagged
BORDER_SHARE = 0.002  # share of the image border's pixels inside the mask that flags a frame
MAX_POINTS = 40_000  # SfM points shown
MAX_VOXELS = 30_000  # hull surface voxels shown
OBJECT_RADIUS = 0.8  # radius in the fork's unit sphere that the object's bound is scaled to
FLAGS = ("empty", "hull", "border", "unposed")  # worst first
COLUMNS, SHOWN = 8, 48  # photos in the picture: a row's, and at most
MAP = 512  # side of the picture's two camera maps, in pixels
FRAME = re.compile(r"frame_(\d+)$")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}

T = TypeVar("T")
R = TypeVar("R")
Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels, end exclusive


@dataclass
class Input:
    """One input image: its file (None when missing), its pose's frame (None when unposed) and
    the user's original image, which its thumbnail shows when there is one."""

    name: str
    path: Path | None
    frame: dict | None
    original: Path | None


@dataclass
class Scan:
    """What the first read of an input image yields."""

    width: int
    height: int
    masked: bool  # the image carries a mask in alpha
    box: Box | None  # the mask's pixels; None when the mask is empty or missing
    mask: np.ndarray | None  # the mask inside BOX
    mask_share: float | None  # share of the image inside the mask
    border_share: float | None  # share of the image border's pixels inside the mask
    view: View | None  # carving view of a posed frame with a mask


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check a processed dataset for the browser viewer's Prep view."
    )
    parser.add_argument("transforms", type=Path, help="the dataset's transforms.json")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="directory for prep.json and the arrays and thumbnails it names",
    )
    parser.add_argument(
        "--picture",
        type=Path,
        help="one JPEG: the cameras from above and from the side, and the photos with their masks, "
        "flagged ones first",
    )
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        help="read nothing outside this directory (repeatable; default: read whatever "
        "transforms.json names); the viewer passes its own",
    )
    args = parser.parse_args(argv)
    if not (args.out_dir or args.picture):
        parser.error("give --out-dir, --picture or both")
    return args


def number(name: str) -> int | None:
    match = FRAME.match(name)
    return int(match.group(1)) if match else None


def inputs(meta: dict, root: Path) -> list[Input]:
    """The input images in input order: every image next to the frames' images, and every gap in
    the frame numbers (`frame_{i:05d}` is the i-th input image)."""
    posed = {Path(f["file_path"]).stem: f for f in meta["frames"]}
    folder = (root / meta["frames"][0]["file_path"]).parent if meta["frames"] else root / "images"
    files = {
        p.stem: p
        for p in (folder.iterdir() if folder.is_dir() else ())
        if p.suffix.lower() in IMAGE_SUFFIXES
    }
    numbers = [n for n in map(number, [*posed, *files]) if n is not None]
    last = max(numbers, default=0)
    gaps = {f"frame_{i:05d}" for i in range(1, last + 1)}
    names = sorted(posed.keys() | files.keys() | gaps, key=lambda s: (number(s) or 0, s))
    originals = sorted(
        p for p in (root / "images_orig").glob("*") if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(originals) < last:
        originals = []  # not the inputs these frames were numbered from
    result = []
    for name in names:
        n = number(name)
        frame = posed.get(name)
        path = root / frame["file_path"] if frame else files.get(name)
        original = originals[n - 1] if originals and n else None
        result.append(Input(name, path if path and path.exists() else None, frame, original))
    return result


def scan(meta: dict, item: Input, masked: bool) -> Scan | None:
    """Read ITEM's mask; None when its image is missing."""
    if item.path is None:
        return None
    with Image.open(item.path) as image:
        width, height = image.size
        if not (masked and (image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info)):
            return Scan(width, height, False, None, None, None, None, None)
        full = np.asarray(image.convert("RGBA").getchannel("A")) > 127  # mesh_frame.read_mask
    border = np.concatenate([full[0], full[-1], full[1:-1, 0], full[1:-1, -1]])
    box, mask, view = None, None, None
    if full.any():
        rows, cols = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
        box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
        mask = full[box[1] : box[3], box[0] : box[2]].copy()
        if item.frame is not None:
            view = make_view(meta, item.frame, full)
    return Scan(width, height, True, box, mask, float(full.mean()), float(border.mean()), view)


def union(a: Box | None, b: Box | None) -> Box | None:
    if a is None or b is None:
        return a or b
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def crop(box: Box | None, width: int, height: int) -> Box:
    """BOX with a margin, at least THUMB pixels long and in the image's aspect ratio, inside the
    image; the whole image when BOX is None."""
    if box is None:
        return 0, 0, width, height
    x0, y0, x1, y1 = box
    pad = CROP_MARGIN * max(x1 - x0, y1 - y0)
    w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
    w, h = max(w, h * width / height), max(h, w * height / width)
    grow = max(1.0, THUMB / max(w, h))
    w, h = min(w * grow, width), min(h * grow, height)
    left = min(max((x0 + x1 - w) / 2, 0), width - w)
    top = min(max((y0 + y1 - h) / 2, 0), height - h)
    return round(left), round(top), round(left + w), round(top + h)


def surface(voxels: np.ndarray, step: float) -> np.ndarray:
    """The VOXELS (centres STEP apart on a grid) with an empty face neighbour."""
    index = np.rint((voxels - voxels.min(0)) / step).astype(int) + 1
    solid = np.zeros(index.max(0) + 2, bool)
    solid[tuple(index.T)] = True
    inner = np.ones(len(voxels), bool)
    for axis in range(3):
        for shift in (-1, 1):
            neighbour = index.copy()
            neighbour[:, axis] += shift
            inner &= solid[tuple(neighbour.T)]
    return voxels[~inner]


def dilate(image: np.ndarray, radius: float) -> np.ndarray:
    """IMAGE grown by a disc of RADIUS pixels."""
    r = int(radius)
    out = image.copy()
    h, w = image.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx or dy) and dx * dx + dy * dy <= radius * radius:
                out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] |= image[
                    max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
                ]
    return out


def silhouette(cam: dict, shell: np.ndarray, step: float, size: tuple[int, int]) -> np.ndarray:
    """The hull's silhouette (SIZE: h, w) in CAM, each SHELL voxel (STEP wide) covering the
    disc of its width. Rasterised at SUPERSAMPLE times SIZE: the voxels' spheres close the gaps
    between their centres, then shrink back to the voxels' width."""
    k = SUPERSAMPLE
    h, w = size[0] * k, size[1] * k
    fine = {**cam, **{key: cam[key] * k for key in ("fx", "fy", "cx", "cy")}}
    uv, depth = project(shell, fine)
    with np.errstate(invalid="ignore"):
        ok = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    out = np.zeros((h, w), bool)
    if ok.any():
        out[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = True
        voxel = float(np.median(max(fine["fx"], fine["fy"]) * step / depth[ok]))
        sphere = voxel * np.sqrt(3) / 2
        out = ~dilate(~dilate(out, sphere), sphere - voxel / 2)
    return out.reshape(size[0], k, size[1], k).mean(axis=(1, 3)) > 0.5


def outline(region: np.ndarray) -> np.ndarray:
    """The pixels of REGION next to a pixel outside it."""
    padded = np.pad(region, 1)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return region & ~inner


def thumbnail(rgb: np.ndarray, mask: np.ndarray | None, hull: np.ndarray | None) -> bytes:
    """JPEG of RGB: the background (outside MASK) dark grey, the mask's pixels outside
    the HULL's silhouette tinted magenta, the silhouette's outline yellow."""
    out = rgb.astype(np.float32)
    if mask is not None:
        grey = out[~mask].mean(1, keepdims=True)
        out[~mask] = grey * 0.3 + np.array([12, 16, 28], np.float32)
    if mask is not None and hull is not None:
        out[mask & ~hull] = out[mask & ~hull] * 0.4 + np.array([255, 40, 200], np.float32) * 0.6
    if hull is not None:
        out[outline(hull)] = (255, 214, 0)
    buffer = io.BytesIO()
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(buffer, "JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def disagreement(record: dict) -> float:
    """How far a frame's mask is from the hull, in units of the thresholds: above 1 flags it."""
    if record["iou"] is None:
        return 0.0
    return max((1 - record["iou"]) / (1 - HULL_IOU), (record["extra"] or 0) / HULL_EXTRA)


def render(
    meta: dict, item: Input, seen: Scan | None, shell: np.ndarray | None, step: float
) -> dict:
    """ITEM's record: its flags, mask and hull numbers and its thumbnail."""
    record = {
        "name": item.name,
        "source": item.original.name if item.original else None,
        "flags": [] if item.frame else ["unposed"],
        "mask": None,  # share of the image inside the mask
        "border": None,  # share of the image border's pixels inside the mask
        "iou": None,  # of the mask and the hull's silhouette
        "extra": None,  # share of the mask outside the hull's silhouette
        "lost": None,  # share of the hull's silhouette outside the mask
        "thumb": None,
        "crop": None,  # the thumbnail's part of the image, in units of its size
        "camera": pose(meta, item) if item.frame else None,
    }
    if seen is None:
        return record
    width, height = seen.width, seen.height
    full = None
    if seen.masked and shell is not None and item.frame is not None:
        full = camera(meta, item.frame, width, height)
        uv, depth = project(shell, full)
        uv = uv[depth > 0]
        hull_box = None
        if len(uv):
            lo, hi = np.floor(uv.min(0)), np.ceil(uv.max(0))
            hull_box = (
                int(np.clip(lo[0], 0, width)),
                int(np.clip(lo[1], 0, height)),
                int(np.clip(hi[0], 0, width)),
                int(np.clip(hi[1], 0, height)),
            )
            if hull_box[0] >= hull_box[2] or hull_box[1] >= hull_box[3]:
                hull_box = None
        x0, y0, x1, y1 = crop(union(seen.box, hull_box), width, height)
    else:
        x0, y0, x1, y1 = crop(seen.box, width, height)
    scale = min(1.0, THUMB / max(x1 - x0, y1 - y0))
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    # The processed frame's own colours: processing may have cropped it out of the photo, and mask
    # and camera are in its pixels.
    assert item.path is not None
    with Image.open(item.path) as image:
        rgb = np.asarray(
            image.convert("RGB").resize(size, Image.Resampling.BOX, box=(x0, y0, x1, y1))
        )
    record["crop"] = [x0 / width, y0 / height, x1 / width, y1 / height]
    mask = hull = None
    if seen.masked:
        record["mask"], record["border"] = seen.mask_share, seen.border_share
        region = np.zeros((y1 - y0, x1 - x0), np.uint8)
        if seen.box is not None and seen.mask is not None:
            bx0, by0, bx1, by1 = seen.box
            region[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = 255 * seen.mask
        mask = np.asarray(Image.fromarray(region).resize(size, Image.Resampling.BOX)) > 127
        if not seen.mask_share:
            record["flags"].append("empty")
        if (seen.border_share or 0) > BORDER_SHARE:
            record["flags"].append("border")
    if full is not None and shell is not None:
        fx, fy = size[0] / (x1 - x0), size[1] / (y1 - y0)
        cam = {
            **full,
            "fx": full["fx"] * fx,
            "fy": full["fy"] * fy,
            "cx": (full["cx"] - x0) * fx,
            "cy": (full["cy"] - y0) * fy,
        }
        hull = silhouette(cam, shell, step, (size[1], size[0]))
        assert mask is not None
        record["iou"] = ratio(int((hull & mask).sum()), int((hull | mask).sum()))
        record["extra"] = ratio(int((mask & ~hull).sum()), int(mask.sum()))
        record["lost"] = ratio(int((hull & ~mask).sum()), int(hull.sum()))
        if seen.mask_share and disagreement(record) > 1:
            record["flags"].append("hull")
    record["flags"].sort(key=FLAGS.index)
    record["thumb"] = thumbnail(rgb, mask, hull)
    return record


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions (n, 3) and RGB colours (n, 3, uint8) of a point cloud PLY with x y z and,
    optionally, red green blue vertex properties (ASCII or binary little endian)."""
    with path.open("rb") as f:
        header = []
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            header.append(line.split())
        body = f.read()
    form = next(h[1] for h in header if h[0] == "format")
    start = next(i for i, h in enumerate(header) if h[:2] == ["element", "vertex"])
    count = int(header[start][2])
    props = []
    for h in header[start + 1 :]:
        if h[0] != "property":
            break
        props.append((h[-1], h[1]))
    names = [n for n, _ in props]
    if form == "ascii":
        rows = np.array(body.split()[: count * len(props)], dtype=float).reshape(count, len(props))
        columns = {n: rows[:, i] for i, n in enumerate(names)}
    elif form == "binary_little_endian":
        kinds = {"float": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4"}
        kinds |= {"float32": "f4", "float64": "f8", "int32": "i4", "uint": "u4", "uint32": "u4"}
        columns = np.frombuffer(body, np.dtype([(n, "<" + kinds[t]) for n, t in props]), count)
    else:
        raise ValueError(f"{path}: unsupported PLY format {form}")
    xyz = np.stack([np.asarray(columns[k], float) for k in "xyz"], -1)
    if all(k in names for k in ("red", "green", "blue")):
        rgb = np.stack([np.asarray(columns[k]) for k in ("red", "green", "blue")], -1)
        return xyz, rgb.astype(np.uint8)
    return xyz, np.full((count, 3), 180, np.uint8)


def subsample(count: int, limit: int) -> np.ndarray:
    """Indices of at most LIMIT of COUNT items, the same on every run."""
    if count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(0).choice(count, limit, replace=False))


def pose(meta: dict, item: Input) -> dict:
    """The camera of the posed ITEM as the viewer's protocol describes it (OpenCV axes)."""
    assert item.frame is not None
    width, height = (float(item.frame.get(key, meta.get(key))) for key in ("w", "h"))
    cam = camera(meta, item.frame, width, height)
    k1, k2, k3, k4, p1, p2 = cam["distortion"]
    c2w = np.vstack([cam["c2w"] * [1, -1, -1, 1], [0, 0, 0, 1]])
    lens = {"model": "OPENCV", "params": [k1, k2, p1, p2, k3, k4]}
    return {
        "name": item.name,
        "width": width,
        "height": height,
        **{key: cam[key] for key in ("fx", "fy", "cx", "cy")},
        "distortion": lens if any(lens["params"]) else None,
        "crop": None,
        "convention": "opencv",
        "c2w": c2w.ravel().tolist(),
    }


def up(meta: dict) -> list[float]:
    """The cameras' mean up direction."""
    if not meta["frames"]:
        return [0.0, 0.0, 1.0]
    ups = np.array([np.asarray(f["transform_matrix"])[:3, 1] for f in meta["frames"]]).mean(0)
    return (ups / (np.linalg.norm(ups) or 1.0)).tolist()


def parallel(work: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """WORK over ITEMS in threads; image decoding and numpy release the GIL."""
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, items))


def warnings(summary: dict, records: list[dict], has_points: bool) -> list[str]:
    count = {f: sum(f in r["flags"] for r in records) for f in FLAGS}
    out = []
    if count["unposed"]:
        out.append(
            f"Photos without a camera: {count['unposed']} of {summary['inputs']}. "
            "Training leaves them out."
        )
    if count["empty"]:
        out.append(f"Empty masks: {count['empty']}.")
    holds = sum((r["extra"] or 0) > HULL_EXTRA for r in records if "hull" in r["flags"])
    if holds:
        out.append(
            f"Masks with parts that most others leave out (magenta in the photo): {holds}. "
            "The mesh will likely miss those parts."
        )
    if count["hull"] - holds:
        out.append(
            f"Masks much smaller than the hull: {count['hull'] - holds}. "
            "They miss a part, or their camera is wrong."
        )
    if count["border"]:
        out.append(f"Masks that touch the border: {count['border']}. The object may be cut off.")
    if summary["masked"] is not None and summary["voxels"] is None:
        out.append(
            f"{summary['masked']} masks gave no hull. Training takes the size of the object from "
            "the cameras instead."
        )
    if not has_points:
        out.append("No points: transforms.json names no readable ply_file_path.")
    return out


def camera_warnings(root: Path, roots: list[Path] | None) -> list[str]:
    """What camera_check.py found, when it did not simply pass."""
    path = root / "camera_check.json"
    if not path.is_file():
        return []
    note = json.loads(allowed(path, roots).read_text(encoding="utf-8"))
    if not note["dropped"] and not note.get("placed") and "[WARN]" not in note["message"]:
        return []
    return [note["message"].split("]: ", 1)[1]]


def build(path: Path, roots: list[Path] | None = None) -> dict:
    """The view's data for the dataset whose transforms.json is PATH. With ROOTS, a file outside
    them, by its path or through a link, is an error."""
    roots = [root.resolve() for root in roots] if roots else None
    meta = json.loads(allowed(path, roots).read_text(encoding="utf-8"))
    root = path.parent
    masked = bool(meta.get("fg_mask_from_alpha", False))
    items = inputs(meta, root)
    for source in (file for item in items for file in (item.path, item.original) if file):
        allowed(source, roots, os.path.relpath(source, root))
    scans = parallel(lambda item: scan(meta, item, masked), items)
    views = [s.view for s in scans if s is not None and s.view is not None]
    carved = carve_object(views) if len(views) >= MIN_VIEWS else None
    shell, step = (surface(*carved), carved[1]) if carved else (None, 0.0)
    records = parallel(
        lambda pair: render(meta, pair[0], pair[1], shell, step), zip(items, scans, strict=True)
    )

    def badness(r: dict) -> tuple:
        worst = min((FLAGS.index(f) for f in r["flags"]), default=len(FLAGS))
        return worst, -disagreement(r), r["name"]

    order = sorted(range(len(items)), key=lambda i: badness(records[i]))
    records = [records[i] for i in order]
    items = [items[i] for i in order]

    centres = np.array([np.asarray(f["transform_matrix"])[:3, 3] for f in meta["frames"]])
    bound = object_bound(*carved) if carved else None
    if bound:
        centre = np.array(bound["center"])
    else:
        centre = np.median(centres, 0) if len(centres) else np.zeros(3)
    distance = float(np.median(np.linalg.norm(centres - centre, axis=1))) if len(centres) else 1.0
    points = colours = None
    ply = meta.get("ply_file_path")
    if ply and (root / ply).is_file():
        xyz, rgb = read_ply(allowed(root / ply, roots, ply))
        keep = subsample(len(xyz), MAX_POINTS)
        points, colours = xyz[keep], rgb[keep]

    summary = {
        "inputs": len(items),
        "posed": len(meta["frames"]),
        "masked": len(views) if masked else None,
        "voxels": len(carved[0]) if carved else None,
        "radius": bound["radius"] if bound else None,
    }
    return {
        "summary": summary,
        "warnings": warnings(summary, records, points is not None) + camera_warnings(root, roots),
        "frames": records,
        "up": up(meta),
        "centre": centre.tolist(),
        "distance": distance,
        "frustum_depth": 0.08 * distance,
        "points": points,
        "colours": colours,
        "voxels": None if shell is None else shell[subsample(len(shell), MAX_VOXELS)],
        "step": step,
        "bound": bound,
        "sphere": bound["radius"] / OBJECT_RADIUS if bound else None,
        "thresholds": {"iou": HULL_IOU, "extra": HULL_EXTRA, "border": BORDER_SHARE},
    }


def write_dir(data: dict, out: Path) -> None:
    """The viewer's form of DATA in the directory OUT: prep.json (`PrepScene` in the viewer's
    protocol.py), the arrays it names and one thumbnail per image."""
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    scene = dict(data)
    for key, name in (
        ("points", "points.f32"),
        ("colours", "colours.u8"),
        ("voxels", "voxels.f32"),
    ):
        if (array := data[key]) is not None:
            dtype = name.rpartition(".")[2]
            (out / name).write_bytes(array.astype("<f4" if dtype == "f32" else "u1").tobytes())
            scene[key] = {"name": name, "dtype": dtype, "shape": list(array.shape)}
    scene["frames"] = []
    for record in data["frames"]:
        thumb = f"thumbs/{record['name']}.jpg" if record["thumb"] else None
        if thumb:
            (out / thumb).write_bytes(record["thumb"])
        scene["frames"].append({**record, "thumb": thumb})
    # Last, since its presence marks the directory as complete.
    (out / "prep.json").write_text(json.dumps(scene), encoding="utf-8")


def camera_map(data: dict, across: np.ndarray, down: np.ndarray, label: str) -> Image.Image:
    """The cameras seen along ACROSS x DOWN, joined in input order from blue to red, over the SfM
    points in grey and the object's bound in white."""
    page = Image.new("RGB", (MAP, MAP), (18, 21, 30))
    draw = ImageDraw.Draw(page)
    centre = np.array(data["centre"])
    posed = sorted((r for r in data["frames"] if r["camera"]), key=lambda r: r["name"])
    poses = np.array([r["camera"]["c2w"] for r in posed]).reshape(-1, 4, 4)

    def flat(points: np.ndarray) -> np.ndarray:
        local = points - centre
        return np.stack([local @ across, local @ down], -1)

    eyes = flat(poses[:, :3, 3])
    extent = max(np.abs(eyes).max(initial=0), 1e-9)
    scale = MAP * 0.44 / extent
    if data["points"] is not None:
        at = np.rint(flat(data["points"]) * scale + MAP / 2)
        for x, y in at[((at >= 0) & (at < MAP)).all(1)].astype(int):
            page.putpixel((int(x), int(y)), (95, 100, 115))
    if data["bound"]:
        r = data["bound"]["radius"] * scale
        draw.ellipse([MAP / 2 - r, MAP / 2 - r, MAP / 2 + r, MAP / 2 + r], outline="white")
    looks = poses[:, :3, 2] @ np.stack([across, down], -1) * extent * 0.08
    xy = eyes * scale + MAP / 2
    draw.line([tuple(p) for p in xy], fill=(70, 78, 100))
    for i, (record, eye, look) in enumerate(zip(posed, xy, looks * scale, strict=True)):
        t = i / max(len(posed) - 1, 1)
        colour = (round(60 + 195 * t), 120, round(255 - 195 * t))
        draw.line([tuple(eye), tuple(eye + look)], fill=colour, width=2)
        r = 6 if record["flags"] else 4
        draw.ellipse([*(eye - r), *(eye + r)], fill="yellow" if record["flags"] else colour)
    draw.text((8, 6), label, fill="white", font_size=18)
    return page


def shown(records: list[dict]) -> list[dict]:
    """The photos for the picture: the flagged ones first, then others evenly spread."""
    flagged = [r for r in records if r["flags"]]
    fine = sorted((r for r in records if not r["flags"]), key=lambda r: r["name"])
    if len(records) > SHOWN:
        flagged = flagged[: SHOWN // 2 if fine else SHOWN]
        room = min(SHOWN - len(flagged), len(fine))
        fine = [fine[i * len(fine) // room] for i in range(room)]
    return flagged + fine


def picture(data: dict) -> Image.Image:
    """DATA as one image: what was found, the cameras, and the photos with their masks."""
    records = shown(data["frames"])
    thumbs = [Image.open(io.BytesIO(r["thumb"])) if r["thumb"] else None for r in records]
    rows = -(-len(records) // COLUMNS)
    label = 22
    row = label + max((t.height for t in thumbs if t), default=0)
    page = Image.new("RGB", (COLUMNS * THUMB, MAP + rows * row), (30, 34, 46))
    draw = ImageDraw.Draw(page)

    above = np.array(data["up"])
    across = np.cross(above, np.eye(3)[np.argmin(np.abs(above))])
    across /= np.linalg.norm(across)
    page.paste(camera_map(data, across, np.cross(across, above), "cameras from above"), (0, 0))
    page.paste(camera_map(data, across, -above, "from the side"), (MAP + 4, 0))

    summary = data["summary"]
    lines = [f"{summary['posed']} of {summary['inputs']} photos have a camera."]
    if summary["masked"] is None:
        lines.append("No masks.")
    lines += data["warnings"] or ["Nothing stands out."]
    lines += [
        "",
        "Cameras: joined in the order of the photos, first blue, last red; flagged ones yellow. "
        "Walked round once, they form one ring without jumps.",
    ]
    if summary["masked"] is not None:
        lines.append(
            "Photos: what the mask leaves out is grey. Yellow line: the shape all masks agree on. "
            "Magenta: in this mask, but cut away by the others."
        )
    if len(records) < len(data["frames"]):
        lines.append(f"{len(records)} of {len(data['frames'])} photos shown.")
    text = "\n".join(part for line in lines for part in (textwrap.wrap(line, 100) or [""]))
    draw.multiline_text((2 * MAP + 24, 16), text, fill="white", font_size=19, spacing=7)

    for i, (record, thumb) in enumerate(zip(records, thumbs, strict=True)):
        x, y = i % COLUMNS * THUMB, MAP + i // COLUMNS * row
        name = " ".join([record["name"], *record["flags"]])[:30]
        colour = "yellow" if record["flags"] else "white"
        draw.text((x + 4, y + 2), name, fill=colour, font_size=15)
        if thumb:
            page.paste(thumb, (x + (THUMB - thumb.width) // 2, y + label))
    return page


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data = build(args.transforms, args.root)
    if args.picture:
        picture(data).save(args.picture, quality=90)
        posed, total = data["summary"]["posed"], data["summary"]["inputs"]
        if posed < total:
            print(
                f"[WARN]: {total - posed} of {total} photos have no camera and are not used. If "
                "they show a side that no other photo shows, it will be wrong on the model."
            )
        print(f"[INFO]: Check the masks and cameras before training -> {args.picture}")
    if args.out_dir:
        write_dir(data, args.out_dir)
        flagged = sum(bool(r["flags"]) for r in data["frames"])
        print(
            f"[INFO]: data preview -> {args.out_dir} ({flagged} of {len(data['frames'])} input "
            f"images flagged, {len(data['warnings'])} warnings)"
        )


if __name__ == "__main__":
    main()
