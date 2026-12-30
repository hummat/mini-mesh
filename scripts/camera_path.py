#!/usr/bin/env python3
"""Write a run's photo cameras as a Nerfstudio camera path, in the frame of its export.

The Nerfstudio Blender add-on imports the file as an animated camera, one frame per photo in
file name order, that lines up with the run's `splat.ply` or `mesh.ply` (docs/blender.md).
`sdf-render --traj filename` and `ns-render camera-path` read the same format.

SDF runs need the `mesh_frame.json` that the export's mesh cleanup writes. Nerfstudio runs
(splats and NeRF) need the `dataparser_transforms.json` that training writes, and the data
directory's `transforms.json`.

The format holds one vertical field of view per camera and no principal point or lens
distortion, so against the photos themselves the view is off by those.
"""

from __future__ import annotations

import argparse
import json
from math import atan, degrees
from pathlib import Path

import numpy as np


def sdf_cameras(mesh_frame: Path) -> list[dict]:
    """The training cameras `mesh_frame.py` wrote: name, camera-to-world (3x4), size and fy."""
    frames = json.loads(mesh_frame.read_text(encoding="utf-8"))["frames"]
    return [{"name": f["image"], **{k: f[k] for k in ("c2w", "w", "h", "fy")}} for f in frames]


def nerfstudio_cameras(dataparser_transforms: Path, transforms: Path) -> list[dict]:
    """All cameras of TRANSFORMS, moved to the frame Nerfstudio trained in."""
    parser = json.loads(dataparser_transforms.read_text(encoding="utf-8"))
    meta = json.loads(transforms.read_text(encoding="utf-8"))
    # The saved transform starts at the SfM world; the poses in transforms.json already have
    # applied_transform on them.
    applied = np.eye(4)
    applied[:3] = meta.get("applied_transform", applied[:3])
    to_run = np.asarray(parser["transform"], dtype=float) @ np.linalg.inv(applied)
    cameras = []
    for frame in meta["frames"]:
        c2w = to_run @ np.asarray(frame["transform_matrix"], dtype=float)
        c2w[:, 3] *= parser["scale"]
        keys = {"w": "w", "h": "h", "fx": "fl_x", "fy": "fl_y", "cx": "cx", "cy": "cy"}
        lens = {name: frame.get(key, meta.get(key)) for name, key in keys.items()}
        cameras.append({"name": frame["file_path"], "c2w": c2w.tolist(), **lens})
    return cameras


def resample(cameras: list[dict], count: int) -> list[dict]:
    """COUNT cameras evenly along CAMERAS in order, so a video moves smoothly between photos."""
    out = []
    for t in np.linspace(0, len(cameras) - 1, count):
        i = min(int(t), len(cameras) - 2) if len(cameras) > 1 else 0
        a, b = cameras[i], cameras[min(i + 1, len(cameras) - 1)]
        w = t - i
        c2w = (1 - w) * np.asarray(a["c2w"], dtype=float) + w * np.asarray(b["c2w"], dtype=float)
        u, _, vt = np.linalg.svd(c2w[:3, :3])  # the nearest rotation to the blend of two
        c2w[:3, :3] = u @ vt
        fy = (1 - w) * a["fy"] + w * b["fy"]
        out.append({**a, "c2w": c2w[:3].tolist(), "fy": fy})
    return out


def camera_path(
    cameras: list[dict], fps: float, frames: int | None = None, max_size: int | None = None
) -> dict:
    """CAMERAS as a Nerfstudio camera path, one frame each or FRAMES along them. Its one render
    size is the first camera's, shrunk to MAX_SIZE on the longer side."""
    cameras = sorted(cameras, key=lambda camera: camera["name"])
    width, height = int(cameras[0]["w"]), int(cameras[0]["h"])
    if frames:
        cameras = resample(cameras, frames)
    shrink = min(1.0, max_size / max(width, height)) if max_size else 1.0
    return {
        "camera_type": "perspective",
        # video encoders want even sides
        "render_width": int(width * shrink) // 2 * 2,
        "render_height": int(height * shrink) // 2 * 2,
        "fps": fps,
        "seconds": len(cameras) / fps,
        "camera_path": [
            {
                "camera_to_world": [x for row in camera["c2w"] for x in row] + [0.0, 0.0, 0.0, 1.0],
                "fov": degrees(2 * atan(camera["h"] / (2 * camera["fy"]))),
                "aspect": camera["w"] / camera["h"],
            }
            for camera in cameras
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Write a run's photo cameras as a Nerfstudio camera path (docs/blender.md)."
    )
    parser.add_argument("exp_path", type=Path, help="Run directory (contains config.yml)")
    parser.add_argument(
        "-o", "--output", type=Path, help="Output file (default: <exp_path>/camera_path.json)"
    )
    parser.add_argument(
        "--data", type=Path, help="Data directory of a splat or NeRF run (default: found above it)"
    )
    parser.add_argument("--fps", type=float, default=24.0, help="Frames per second (default: 24)")
    parser.add_argument(
        "--frames", type=int, help="This many frames along the photos, not one per photo"
    )
    parser.add_argument("--max-size", type=int, help="Longest side of the render in pixels")
    args = parser.parse_args(argv)

    exp_path = args.exp_path.resolve()
    mesh_frame = exp_path / "mesh_frame.json"
    dataparser_transforms = exp_path / "dataparser_transforms.json"
    if mesh_frame.is_file():
        cameras = sdf_cameras(mesh_frame)
    elif dataparser_transforms.is_file():
        folders = [args.data] if args.data else exp_path.parents
        transforms = next(
            (d / "transforms.json" for d in folders if (d / "transforms.json").is_file()), None
        )
        if transforms is None:
            parser.error("no transforms.json found; pass the data directory with --data")
        cameras = nerfstudio_cameras(dataparser_transforms, transforms)
    else:
        parser.error(
            f"{exp_path} has neither mesh_frame.json (SDF runs: export without --no-clean) "
            "nor dataparser_transforms.json (splat and NeRF runs)"
        )
    output = args.output or exp_path / "camera_path.json"
    path = camera_path(cameras, args.fps, args.frames, args.max_size)
    output.write_text(json.dumps(path, indent=2), encoding="utf-8")
    print(f"[INFO]: {len(cameras)} cameras -> {output}")


if __name__ == "__main__":
    main()
