#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=1.26",
#     "open3d>=0.19",
#     "pillow>=10",
#     "scipy>=1.11",
# ]
# ///
"""Pictures of a scan of the same sculpt from given sides, for `create.py --pose`.

An image model asked for the side of a miniature often draws it half turned. Given a picture of the
same sculpt from exactly that side, it only has to repaint it. The scan is a textured GLB that faces
glTF's front (+Z, or -Y when its z axis is up); `--turn` corrects another one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sheet  # noqa: E402

ELEVATION = 20.0  # degrees from above, as a photo of a miniature is taken


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pictures of a scan from given sides.")
    parser.add_argument("scan", type=Path, help="Textured GLB of the same sculpt")
    parser.add_argument("--out", type=Path, required=True, help="Folder for <side>.png")
    parser.add_argument("--up", choices=("y", "z"), default="y", help="The scan's up axis")
    parser.add_argument("--turn", type=float, default=0.0, help="Degrees to turn its front by")
    parser.add_argument("sides", nargs="+", metavar="SIDE=DEGREES")
    args = parser.parse_args(argv)
    model = sheet.Model(args.scan)
    up = np.array([0.0, 1, 0] if args.up == "y" else [0.0, 0, 1])
    front = np.array([0.0, 0, 1] if args.up == "y" else [0.0, -1, 0])
    left = np.array([1.0, 0, 0])  # the object's own left, seen from the front on the right
    args.out.mkdir(parents=True, exist_ok=True)
    for text in args.sides:
        side, _, degrees = text.partition("=")
        angle = np.radians(float(degrees) + args.turn)
        towards = np.cos(angle) * front + np.sin(angle) * left
        sheet.turned(model, up, towards, ELEVATION).save(args.out / f"{side}.png")
        print(f"[INFO]: pose picture -> {args.out / side}.png")


if __name__ == "__main__":
    main()
