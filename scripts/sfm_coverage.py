#!/usr/bin/env python3
"""Say which photos SfM left out, when it placed fewer than nine in ten.

A model can hold half of a capture and look fine from there on: a walk through bushes breaks the
chain of matches, and everything filmed before it is missing.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mini_mesh_viewer.colmap_model import find_model, read_model

MIN_SHARE = 0.9
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
STRETCHES = 5  # the longest ones are named


def stretches(names: Sequence[str], placed: set[str]) -> list[list[str]]:
    """Runs of photos without a pose that follow each other in file order."""
    runs: list[list[str]] = []
    previous = False
    for name in names:
        missing = name not in placed
        if missing:
            if not previous:
                runs.append([])
            runs[-1].append(name)
        previous = missing
    return runs


def report(names: Sequence[str], placed: set[str]) -> list[str]:
    """Warning lines for a model that misses more than a tenth of the photos, else none."""
    names = sorted(names)
    count = sum(name in placed for name in names)
    if not names or count >= MIN_SHARE * len(names):
        return []
    runs = stretches(names, placed)
    longest = sorted(runs, key=len, reverse=True)[:STRETCHES]
    parts = [
        run[0] if len(run) == 1 else f"{run[0]} to {run[-1]} ({len(run)})"
        for run in runs
        if run in longest
    ]
    rest = len(runs) - len(longest)
    if rest:
        parts.append(f"{rest} shorter stretches")
    return [
        f"SfM placed {count} of {len(names)} photos ({count / len(names):.0%}). Without a pose: "
        + ", ".join(parts),
        "Parts of the scene may be missing. Try learned features with retrieval pairs: "
        "sfm --method hloc --hloc_feature aliked-n16 --hloc_matcher aliked+lightglue "
        "--matcher sequential (docs/troubleshooting.md)",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Warn when SfM left out many photos.")
    parser.add_argument("images", type=Path)
    parser.add_argument("sparse", type=Path)
    args = parser.parse_args()
    found = find_model(args.sparse)
    if found is None:
        sys.exit(f"[ERROR]: No COLMAP model in {args.sparse}")
    placed = {image.name for image in read_model(found).images}
    names = [p.name for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    for line in report(names, placed):
        print(f"[WARN]: {line}")


if __name__ == "__main__":
    main()
