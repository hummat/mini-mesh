"""The pictures browsers render of results: one image strip of square views per result, named after
the version of the result file it shows, so that a rewritten result has none."""

from __future__ import annotations

import hashlib
import io
import os
import re
import secrets
import threading
import warnings
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from .journal import open_plain

MAX_BYTES = 8 << 20
HEIGHTS = range(64, 1025)  # pixels of a square view
MAX_FRAMES = 36
TYPES = {"image/png": ("PNG", "png"), "image/webp": ("WEBP", "webp")}
NAME = re.compile(r"picture-(?P<key>[0-9a-f]{16})-(?P<frames>\d{1,2})\.(?:png|webp)")
_writing = threading.Lock()


class Picture(NamedTuple):
    path: Path
    frames: int
    mtime_ns: int


class Invalid(ValueError):
    """An upload that is not a strip of square views."""


def version(result: Path) -> str:
    """Changes when the result file is rewritten; a copy that keeps its time keeps it."""
    status = result.stat()
    return hashlib.sha256(
        f"{result.name}-{status.st_size}-{status.st_mtime_ns}".encode()
    ).hexdigest()[:16]


def find(folder: Path, key: str) -> Picture | None:
    """The picture of version KEY stored in FOLDER; a link in its place counts as none."""
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                match = NAME.fullmatch(entry.name)
                if match and match["key"] == key and entry.is_file(follow_symlinks=False):
                    mtime = entry.stat(follow_symlinks=False).st_mtime_ns
                    return Picture(Path(entry.path), int(match["frames"]), mtime)
    except (FileNotFoundError, PermissionError):
        return None
    return None


def read(picture: Picture) -> bytes:
    with open_plain(picture.path) as file:
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise OSError(f"{picture.path.name} is larger than a picture may be")
    return data


def check(data: bytes, content_type: str) -> int:
    """The number of views in DATA, an image of CONTENT_TYPE; Invalid when it is anything else."""
    kind = TYPES[content_type][0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=[kind]) as image:
                width, height = image.size  # from the header: nothing is decoded yet
                frames = width // height if height in HEIGHTS else 0
                if not 1 <= frames <= MAX_FRAMES or frames * height != width:
                    raise Invalid(
                        f"a picture is 1 to {MAX_FRAMES} square views side by side, "
                        f"{HEIGHTS.start} to {HEIGHTS.stop - 1} pixels high, not {width} x {height}"
                    )
                image.load()
    except (
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise Invalid(f"the body is no {kind} image") from error
    return frames


def store(folder: Path, key: str, data: bytes, content_type: str, frames: int) -> None:
    """Write DATA as the picture of version KEY into FOLDER, replacing any earlier one. The name
    appears only once the file is complete, and a link at that name is replaced, not followed."""
    target = folder / f"picture-{key}-{frames}.{TYPES[content_type][1]}"
    temporary = folder / f".picture-{secrets.token_hex(8)}.tmp"
    try:
        with temporary.open("xb") as file:
            file.write(data)
        with _writing:  # two uploads must not remove each other's picture
            os.replace(temporary, target)
            for other in folder.glob("picture-*"):
                if other != target and NAME.fullmatch(other.name):
                    other.unlink(missing_ok=True)
    finally:
        temporary.unlink(missing_ok=True)
