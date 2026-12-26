#!/usr/bin/env python3
"""Whether a masked capture's photos are one low ring: all from one height, all the way round.

Such captures of miniatures often lose the base when the surface starts from a sphere, so train.sh
starts them from the masks' visual hull. Prints a description of the ring, or nothing:

    python3 scripts/one_ring.py DATA/transforms.json

Height is the elevation of each camera seen from the centre of `object_bound` (object_bound.py),
about the axis fitted to the cameras' directions from that centre, whichever way the data's up is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Degrees. Measured on 2026-12-26: one-ring captures of miniatures and scenery spread 0.0 to 0.4,
# the steadiest hand-held orbit that went all the way round 1.3, captures from several heights 22
# and more. The widest gap between neighbouring cameras was 15 in a complete ring, 74 in one that
# had lost photos, and 160 and more in the short arcs that are as level.
MAX_ELEVATION_STD = 0.7
MAX_GAP = 90.0
# A hull start fills what no outline shows. The sphere starts that lost bases were rings at 4.1
# degrees or lower; scenery with hollows came out well from rings at 20 to 22.
MAX_ELEVATION = 10.0


def ring(meta: dict) -> tuple[float, float, float] | None:
    """Mean elevation (positive: cameras above), its standard deviation and the widest gap in
    azimuth, in degrees; None without an object bound."""
    if "object_bound" not in meta:
        return None
    poses = np.array([frame["transform_matrix"] for frame in meta["frames"]], dtype=float)
    directions = poses[:, :3, 3] - np.array(meta["object_bound"]["center"])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # Cameras of one elevation have their directions on a circle: the axis is its plane's normal.
    axis = np.linalg.svd(directions - directions.mean(0))[2][-1]
    if axis @ poses[:, :3, 1].sum(0) < 0:  # towards the cameras' up
        axis = -axis
    elevation = np.degrees(np.arcsin(np.clip(directions @ axis, -1, 1)))
    side, other = np.linalg.svd(axis[None])[2][1:]
    azimuth = np.sort(np.degrees(np.arctan2(directions @ other, directions @ side)))
    gap = np.diff(azimuth, append=azimuth[0] + 360).max()
    return float(elevation.mean()), float(elevation.std()), float(gap)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Describe the one ring of a capture's photos.")
    parser.add_argument("transforms", type=Path, help="transforms.json with object_bound")
    path = parser.parse_args(argv).transforms
    found = ring(json.loads(path.read_text(encoding="utf-8")))
    if found is None:
        return
    elevation, spread, gap = found
    if abs(elevation) <= MAX_ELEVATION and spread <= MAX_ELEVATION_STD and gap <= MAX_GAP:
        print(f"elevation {elevation:.1f} degrees, spread {spread:.1f}, widest gap {gap:.0f}")


if __name__ == "__main__":
    main()
