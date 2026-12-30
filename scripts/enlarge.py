#!/usr/bin/env python3
"""process --enlarge: put photos of twice the size, made by the video upscaler PSRT, in place of
the processed ones, and double the intrinsics in transforms.json to match.

    python3 enlarge.py TRANSFORMS --mode on|auto

PSRT runs over the photos ordered like a film, as Sequence Matters does (arXiv 2412.11525): one
elevation ring at a time in azimuth order, in windows of WINDOW photos with CONTEXT more of the ring
at both ends. The masks are enlarged bicubically and cut at half. Left-out photos
(transforms.all.json) are only resized.

With --mode auto the photos are enlarged only if the object is small in them: the median long side
of the masks' boxes is under SMALL pixels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from PIL import Image

import events
import licences

# The photos that gained showed figures of 250 to 700 pixels (issue 66, among them 309 x 788 ones);
# larger ones are not measured, and doubled they would cost four times the memory.
SMALL = 800
WINDOW, CONTEXT = 10, 3
RING_GAP = 5.0  # degrees of elevation between two rings
INTRINSICS = ("w", "h", "fl_x", "fl_y", "cx", "cy")
HALF = [0] * 128 + [255] * 128  # cuts a mask at half

# (film, the frames of it to return) -> those frames at twice the size; see psrt.load.
Upscale = Callable[[np.ndarray, slice], np.ndarray]


def load_psrt() -> Upscale:
    import psrt

    return psrt.load()


def rings(frames: list[dict]) -> list[list[int]]:
    """The indices of FRAMES by elevation ring, each in azimuth order about the point the cameras
    look at."""
    # transforms.json has OpenGL axes; y and z turned give x right, y down, z forward.
    c2w = np.array([f["transform_matrix"] for f in frames], dtype=float) * [1, -1, -1, 1]
    centre, axis = c2w[:, :3, 3], c2w[:, :3, 2]
    # The point closest to all optical axes.
    across = np.eye(3) - axis[:, :, None] * axis[:, None, :]
    toward = (across @ centre[:, :, None]).sum(0)[:, 0]
    target = np.linalg.lstsq(across.sum(0), toward, rcond=None)[0]
    up = -c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    east = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    east /= np.linalg.norm(east)
    d = centre - target
    elevation = np.degrees(np.arcsin(np.clip(d @ up / np.linalg.norm(d, axis=1), -1, 1)))
    azimuth = np.arctan2(d @ np.cross(up, east), d @ east)
    order = np.argsort(elevation)
    out = []
    for ring in np.split(order, np.nonzero(np.diff(elevation[order]) > RING_GAP)[0] + 1):
        ring = ring[np.argsort(azimuth[ring])]
        # Start after the widest gap, so that a film never jumps in its middle.
        a = azimuth[ring]
        widest = int(np.diff(np.append(a, a[0] + 2 * np.pi)).argmax())
        out.append([int(i) for i in np.roll(ring, -(widest + 1))])
    return out


def films(ring: list[int]) -> Iterator[tuple[list[int], list[int]]]:
    """The windows of RING: the photos each one enlarges, and its film with the context around."""
    for first in range(0, len(ring), WINDOW):
        core = ring[first : first + WINDOW]
        around = range(first - CONTEXT, first + len(core) + CONTEXT)
        yield core, [ring[i % len(ring)] for i in around]


def object_size(photos: list[Path]) -> float:
    """The median long side of the box around the mask, in pixels."""
    sides = []
    for photo in photos:
        with Image.open(photo) as image:
            box = image.getchannel("A").point(HALF).getbbox()
        if box:
            sides.append(max(box[2] - box[0], box[3] - box[1]))
    return float(np.median(sides)) if sides else 0.0


def doubled(meta: dict) -> dict:
    for camera in (meta, *meta["frames"]):
        for key in INTRINSICS:
            if key in camera:
                camera[key] *= 2
    meta["enlarged"] = 2
    return meta


def save(big: Image.Image, photo: Path, target: Path) -> None:
    """BIG with the mask of PHOTO, enlarged, as TARGET."""
    with Image.open(photo) as image:
        if "A" in image.getbands():
            mask = image.getchannel("A").resize(big.size, Image.Resampling.BICUBIC)
            big.putalpha(mask.point(HALF))
    big.save(target, quality=95)  # for JPEG photos, which only unmasked data has


def rgb(photo: Path) -> np.ndarray:
    with Image.open(photo) as image:
        return np.asarray(image.convert("RGB"))


def put_in_place(root: Path, name: str, big: Path) -> None:
    """Replace images/NAME by BIG. The scaled copies that exist move down a step, so that images_2/
    holds the photo as it was, exactly half of the new one."""
    photo = root / "images" / name
    copies = [photo, *(root / f"images_{factor}" / name for factor in (2, 4, 8))]
    # Looked up before the first move, which empties a place. The smallest goes first.
    moves = [
        (a, b) for a, b in zip(copies, copies[1:], strict=False) if a.is_file() and b.is_file()
    ]
    for source, target in reversed(moves):
        os.replace(source, target)
    os.replace(big, photo)


def enlarge(transforms: Path, mode: str, load: Callable[[], Upscale] = load_psrt) -> bool:
    """Enlarge the photos of TRANSFORMS as MODE (on, auto) says; whether they were. LOAD gives the
    upscaler."""
    root = transforms.parent
    meta = json.loads(transforms.read_text(encoding="utf-8"))
    if "enlarged" in meta:
        print("[INFO]: The photos are enlarged already")
        return False
    frames = meta["frames"]
    photos = [root / f["file_path"] for f in frames]
    if mode == "auto":
        if not meta.get("fg_mask_from_alpha"):
            print("[INFO]: --enlarge auto needs masks to measure the object; not enlarging")
            return False
        size = object_size(photos)
        if size >= SMALL:
            print(f"[INFO]: Not enlarging: the object is {size:.0f} pixels in the photos")
            return False
        print(f"[INFO]: Enlarging: the object is {size:.0f} pixels in the photos, under {SMALL}")
    licences.warn("psrt")
    upscale = load()

    everything = root / "transforms.all.json"
    all_meta = json.loads(everything.read_text(encoding="utf-8")) if everything.is_file() else None
    sizes = []
    for photo in photos:
        with Image.open(photo) as image:
            sizes.append(image.size)
    # Written beside their place first: the films read their neighbours as they were.
    with tempfile.TemporaryDirectory(dir=root, prefix=".enlarge.") as work:
        out = Path(work)
        done = 0
        for ring in rings(frames):
            for size in dict.fromkeys(sizes[i] for i in ring):  # a film's frames share their size
                for core, film in films([i for i in ring if sizes[i] == size]):
                    stack = np.stack([rgb(photos[i]) for i in film])
                    big = upscale(stack, slice(CONTEXT, CONTEXT + len(core)))
                    for i, array in zip(core, big, strict=True):
                        save(Image.fromarray(array), photos[i], out / photos[i].name)
                    done += len(core)
                    print(f"[INFO]: Enlarged {done}/{len(photos)} photos", flush=True)
                    events.progress("process", "enlarge", done, len(photos), "frames")
        trained = {f["file_path"] for f in frames}
        for frame in all_meta["frames"] if all_meta else []:
            photo = root / frame["file_path"]
            if frame["file_path"] not in trained and photo.is_file():
                with Image.open(photo) as image:
                    twice = (2 * image.width, 2 * image.height)
                    plain = image.convert("RGB").resize(twice, Image.Resampling.BICUBIC)
                save(plain, photo, out / photo.name)
        for big_photo in out.iterdir():
            put_in_place(root, big_photo.name, big_photo)
    if all_meta:
        everything.write_text(json.dumps(doubled(all_meta), indent=4), encoding="utf-8")
    transforms.write_text(json.dumps(doubled(meta), indent=4), encoding="utf-8")
    print("[INFO]: The photos are twice as large; train with 30,000 steps (train --steps 30000)")
    return True


def main(argv: list[str], load: Callable[[], Upscale] = load_psrt) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("transforms", type=Path)
    parser.add_argument("--mode", choices=["on", "auto"], required=True)
    args = parser.parse_args(argv)
    enlarge(args.transforms, args.mode, load)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
