#!/usr/bin/env python3
"""Write the training cameras of an SDF run in the frame of its exported mesh.

`sdf-extract-mesh` and `sdf-texture-mesh` write the mesh in the field frame: the
dataparser oriented and centred the SfM world, then scaled it. The export's
post-processing (`clean_mesh.py`, `idarb_delight.py`) needs the cameras, the
training images and the SfM points in that same frame, so this script asks the
run's own dataparser for them and writes `mesh_frame.json`:

- `transform` (3x4) and `scale_factor`: an SfM point p (the `sparse/` world)
  lands at `scale_factor * (transform[:, :3] @ p + transform[:, 3])`;
- `masked`: whether every frame has an object mask;
- `frames`: the training split's images with their camera-to-world matrices
  (3x4, field frame, OpenGL axes: x right, y up, looking down -z), pinhole
  intrinsics at the image's resolution, OpenCV distortion
  (k1, k2, k3, k4, p1, p2) and `mask`: the image itself when its alpha is the
  mask (`fg_mask_from_alpha`, as `process --mask` writes), the frame's
  `mask_path`, or null.

Needs sdfstudio; the readers below need only numpy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write the training cameras of an SDF run in the frame of its exported mesh."
    )
    parser.add_argument("--load-config", type=Path, required=True, help="The run's config.yml")
    parser.add_argument("--data", type=Path, required=True, help="Data directory (transforms.json)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="mesh_frame.json to write")
    return parser.parse_args(argv)


def write_mesh_frame(config_path: Path, data: Path, output: Path) -> None:
    import yaml

    config = yaml.load(config_path.read_text(encoding="utf-8"), Loader=yaml.Loader)
    dataparser = config.pipeline.datamanager.dataparser
    dataparser.data = data
    outputs = dataparser.setup().get_dataparser_outputs(split="train")
    cameras = outputs.cameras
    count = len(outputs.image_filenames)

    def per_camera(values) -> list[float]:
        return np.broadcast_to(values.reshape(-1).numpy(), (count,)).astype(float).tolist()

    fx, fy, cx, cy = (per_camera(getattr(cameras, k)) for k in ("fx", "fy", "cx", "cy"))
    width, height = per_camera(cameras.width), per_camera(cameras.height)
    if cameras.distortion_params is None:
        distortion = np.zeros((count, 6))
    else:
        distortion = np.broadcast_to(cameras.distortion_params.reshape(-1, 6).numpy(), (count, 6))
    c2w = cameras.camera_to_worlds.numpy()
    meta = json.loads((data / "transforms.json").read_text(encoding="utf-8"))
    if meta.get("fg_mask_from_alpha", False):
        masks = [str(Path(p).resolve()) for p in outputs.image_filenames]
    elif outputs.mask_filenames:
        masks = [str(Path(p).resolve()) for p in outputs.mask_filenames]
    else:
        masks = [None] * count
    frames = [
        {
            "image": str(Path(outputs.image_filenames[i]).resolve()),
            "mask": masks[i],
            "c2w": c2w[i].tolist(),
            "fx": fx[i],
            "fy": fy[i],
            "cx": cx[i],
            "cy": cy[i],
            "w": int(width[i]),
            "h": int(height[i]),
            "distortion": distortion[i].astype(float).tolist(),
        }
        for i in range(count)
    ]
    output.write_text(
        json.dumps(
            {
                "transform": np.asarray(outputs.metadata["transform"]).tolist(),
                "scale_factor": float(outputs.metadata["scale_factor"]),
                "masked": all(m is not None for m in masks),
                "frames": frames,
            }
        ),
        encoding="utf-8",
    )
    print(f"[INFO]: {count} training cameras in the mesh frame -> {output}")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sfm_to_mesh(points: np.ndarray, frame: dict) -> np.ndarray:
    """SfM-world POINTS (n, 3) in the mesh frame."""
    t = np.asarray(frame["transform"], dtype=float)
    return frame["scale_factor"] * (points @ t[:, :3].T + t[:, 3])


def camera_centre(camera: dict) -> np.ndarray:
    return np.asarray(camera["c2w"], dtype=float)[:3, 3]


def read_mask(path: str | Path) -> np.ndarray:
    """Boolean object mask from a mask image: its alpha channel when it has one, else its grey."""
    from PIL import Image

    with Image.open(path) as image:
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            grey = image.convert("RGBA").getchannel("A")
        else:
            grey = image.convert("L")
        return np.asarray(grey) > 127


def project(points: np.ndarray, camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (n, 2) and depths (n,) of mesh-frame POINTS in CAMERA. Pixel (0, 0) is the
    top-left corner of the first pixel, so floor() gives the pixel index; depth > 0 is in front."""
    c2w = np.asarray(camera["c2w"], dtype=float)
    cam = (points - c2w[:3, 3]) @ c2w[:3, :3]
    depth = -cam[:, 2]  # OpenGL camera: looking down -z, y up
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = cam[:, 0] / depth, -cam[:, 1] / depth
    k1, k2, k3, _, p1, p2 = camera["distortion"]
    if k1 or k2 or k3 or p1 or p2:
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x, y = (
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        )
    uv = np.stack([camera["fx"] * x + camera["cx"], camera["fy"] * y + camera["cy"]], -1)
    return uv, depth


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    write_mesh_frame(args.load_config, args.data, args.output)


if __name__ == "__main__":
    main()
