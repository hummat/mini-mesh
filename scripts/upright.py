#!/usr/bin/env python3
"""Turn photos the way their EXIF orientation says, so every later step sees the same pixels.

COLMAP reads the pixels as stored, while rembg and image viewers turn them first. The photo as it
was goes to images_exif/ beside the folder. With --keep-pixels only the tag goes: cameras that
were solved on the stored pixels stay right.

    upright.py DIR [--keep-pixels]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

ORIENTATION = 0x0112
SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def upright(folder: Path, keep_pixels: bool) -> int:
    """Rewrite the turned photos in FOLDER and return how many there were."""
    count = 0
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if path.suffix.lower() not in SUFFIXES:
            continue
        try:
            with Image.open(path) as photo:
                if photo.getexif().get(ORIENTATION, 1) == 1:
                    continue
                photo.load()
                originals = folder.parent / "images_exif"
                originals.mkdir(exist_ok=True)
                shutil.copy2(path, originals / path.name)
                if keep_pixels:
                    result = photo
                    exif = photo.getexif()
                    del exif[ORIENTATION]
                else:
                    result = ImageOps.exif_transpose(photo)
                    exif = result.getexif()
                extra = {"icc_profile": photo.info.get("icc_profile"), "exif": exif.tobytes()}
                if photo.format == "JPEG":
                    extra |= {"quality": 95, "subsampling": 0}
                # A new file: the photo may be a hard link to the user's own.
                part = path.with_name(f".{path.name}.part")
                result.save(part, photo.format, **extra)
                part.replace(path)
                count += 1
        except OSError as error:
            print(f"[WARN]: {path.name} is not readable as a picture: {error}", file=sys.stderr)
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--keep-pixels", action="store_true")
    args = parser.parse_args(argv)
    if count := upright(args.folder, args.keep_pixels):
        done = "Dropped the EXIF orientation of" if args.keep_pixels else "Turned upright"
        print(f"[INFO]: {done} {count} photos; the originals are in images_exif/")


if __name__ == "__main__":
    main()
