#!/usr/bin/env python3
"""Resample frames into the pinhole cameras of an undistorted COLMAP model, bicubically.

COLMAP's image_undistorter picks each pinhole camera (the largest view without blank borders) and
writes the PINHOLE model; its own resampling (a bilinear lookup, then a rescale to the new size)
softens the frames more than needed (docs/usage.md has the measurement). This script redraws every
frame of that model from the original, distorted frame with bicubic interpolation. RGBA frames,
such as masked images, keep their alpha channel.

    python3 scripts/undistort.py DISTORTED_MODEL UNDISTORTED_MODEL SRC_DIR DST_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pycolmap

JPEG_QUALITY = 95  # no sharper than 100 by the sharp_frames.py measure, at half the size


def pixel_map(distorted: pycolmap.Camera, pinhole: pycolmap.Camera) -> tuple[np.ndarray, ...]:
    """Where each pinhole pixel's ray lands in the distorted frame, in cv2.remap's coordinates.

    COLMAP puts pixel centres at +0.5, OpenCV at integers; the map converts on both ends."""
    u, v = np.meshgrid(
        np.arange(pinhole.width, dtype=np.float64) + 0.5,
        np.arange(pinhole.height, dtype=np.float64) + 0.5,
    )
    rays = pinhole.cam_from_img(np.stack([u.ravel(), v.ravel()], axis=1))
    xy = distorted.img_from_cam(rays) - 0.5
    shape = (pinhole.height, pinhole.width)
    return (
        xy[:, 0].reshape(shape).astype(np.float32),
        xy[:, 1].reshape(shape).astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Resample frames into undistorted COLMAP cameras")
    parser.add_argument("distorted_model", type=Path)
    parser.add_argument("undistorted_model", type=Path)
    parser.add_argument("src_dir", type=Path, help="frames of the distorted model")
    parser.add_argument("dst_dir", type=Path, help="written: one frame per undistorted image")
    args = parser.parse_args()

    distorted = pycolmap.Reconstruction(str(args.distorted_model))
    undistorted = pycolmap.Reconstruction(str(args.undistorted_model))
    args.dst_dir.mkdir(parents=True, exist_ok=True)
    maps: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
    written = 0
    for image in undistorted.images.values():
        source = args.src_dir / image.name
        if not source.is_file():
            continue  # masks/ may lack frames the masking dropped
        original = distorted.find_image_with_name(image.name)
        key = (original.camera_id, image.camera_id)
        if key not in maps:
            maps[key] = pixel_map(
                distorted.cameras[original.camera_id], undistorted.cameras[image.camera_id]
            )
        frame = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if frame is None:
            raise SystemExit(f"[ERROR]: cannot read {source}")
        out = cv2.remap(frame, *maps[key], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        target = args.dst_dir / image.name
        target.parent.mkdir(parents=True, exist_ok=True)
        jpeg = target.suffix.lower() in {".jpg", ".jpeg"}
        params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if jpeg else []
        if not cv2.imwrite(str(target), out, params):
            raise SystemExit(f"[ERROR]: cannot write {target}")
        written += 1
    print(f"[INFO]: Resampled {written} frames of {args.src_dir} bicubically into {args.dst_dir}")


if __name__ == "__main__":
    main()
