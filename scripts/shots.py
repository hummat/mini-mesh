#!/usr/bin/env python3
"""Which shot of a video each frame belongs to, read from the frames' names.

`video --shots` names frames `s01_0001.jpg` (shot, frame) and scripts/scene.sh names them
`0001_clip_0001.jpg` (video, its name, frame) or `0001_clip_s01_0001.jpg`. The view jumps between
two shots and the zoom may change, so SfM can give each shot its own camera (`sfm --cameras`) and
SAM 3 tracks the object within one shot at a time. Any other name belongs to no shot.

    python3 scripts/shots.py IMAGES LISTS --cameras auto|per-shot

writes one file per camera into the new directory LISTS, with the names of its images one per line.
It writes nothing if all images share one camera.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable
from pathlib import Path

FRAME = re.compile(r"((?:\d{4}_.+_)?s\d{2,}|\d{4}_.+)_\d{4,}")
CUT = re.compile(r"(?:.*_)?s\d{2,}")  # a shot that `video --shots` cut out of a video


def by_shot(names: Iterable[str]) -> dict[str, list[str]]:
    """The file NAMES of each shot, in order; those that belong to no shot are under ""."""
    shots: dict[str, list[str]] = {}
    for name in sorted(names):
        match = FRAME.fullmatch(Path(name).stem)
        shots.setdefault(match[1] if match else "", []).append(name)
    return shots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("images", type=Path)
    parser.add_argument("lists", type=Path)
    parser.add_argument("--cameras", choices=["auto", "per-shot"], required=True)
    args = parser.parse_args(argv)
    shots = by_shot(path.name for path in args.images.iterdir() if path.is_file())
    if args.cameras == "per-shot" and set(shots) <= {""}:
        print(
            "[ERROR]: --cameras per-shot needs frames named by shot, e.g. s01_0001.jpg, as "
            "video --shots and scripts/scene.sh write them",
            file=sys.stderr,
        )
        return 1
    if len(shots) < 2 or (args.cameras == "auto" and not all(map(CUT.fullmatch, shots))):
        return 0
    args.lists.mkdir()
    for number, names in enumerate(shots.values(), 1):
        (args.lists / f"{number:04d}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
