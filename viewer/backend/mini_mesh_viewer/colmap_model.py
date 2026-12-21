"""Reader for COLMAP sparse models (binary or text). Needs only numpy: scripts/clean_mesh.py, which
runs in the pipeline's environment, uses it too."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# COLMAP's camera model ids, names and parameter counts (src/colmap/sensor/models.h)
MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
ONE_FOCAL = {
    "SIMPLE_PINHOLE",
    "SIMPLE_RADIAL",
    "RADIAL",
    "SIMPLE_RADIAL_FISHEYE",
    "RADIAL_FISHEYE",
}


@dataclass
class ModelCamera:
    model: str
    width: int
    height: int
    params: list[float]

    def intrinsics(self) -> tuple[float, float, float, float, list[float]]:
        """fx, fy, cx, cy and the distortion parameters that follow them."""
        if self.model in ONE_FOCAL:
            f, cx, cy, *rest = self.params
            return f, f, cx, cy, rest
        fx, fy, cx, cy, *rest = self.params
        return fx, fy, cx, cy, rest


@dataclass
class ModelImage:
    name: str
    camera_id: int
    c2w: np.ndarray  # (4, 4), OpenCV axes


@dataclass
class SparseModel:
    cameras: dict[int, ModelCamera]
    images: list[ModelImage]  # by name
    points: np.ndarray  # (n, 3)
    colours: np.ndarray  # (n, 3) uint8


def find_model(sparse: Path) -> Path | None:
    """The directory under SPARSE that holds a model: itself, or COLMAP's first submodel."""
    for folder in (sparse, sparse / "0"):
        if any((folder / f"images{suffix}").is_file() for suffix in (".bin", ".txt")):
            return folder
    return None


def model_files(folder: Path) -> list[Path]:
    """The three files of the model in FOLDER, binary ones first."""
    suffix = ".bin" if (folder / "images.bin").is_file() else ".txt"
    return [folder / f"{name}{suffix}" for name in ("cameras", "images", "points3D")]


def read_model(folder: Path) -> SparseModel:
    """The model in FOLDER; ValueError when a file is cut off or malformed."""
    cameras, images, _ = model_files(folder)
    try:
        if cameras.suffix == ".bin":
            read_cameras, read_images = _cameras_bin(cameras), _images_bin(images)
        else:
            read_cameras, read_images = _cameras_txt(cameras), _images_txt(images)
        points, colours = read_points(folder)
    except (struct.error, IndexError, KeyError) as error:
        raise ValueError(f"{folder}: not a complete COLMAP model ({error})") from error
    return SparseModel(read_cameras, sorted(read_images, key=lambda i: i.name), points, colours)


def read_points(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions (n, 3) and colours (n, 3, uint8) of the model's points."""
    path = folder / "points3D.bin"
    if not path.exists():
        rows = [line.split()[1:7] for line in _lines(folder / "points3D.txt") if line]
        table = np.asarray(rows, dtype=float).reshape(-1, 6)
        return table[:, :3], table[:, 3:].astype(np.uint8)
    buf = path.read_bytes()
    count, offset = struct.unpack_from("<Q", buf)[0], 8
    # id u64, xyz 3 f64, rgb 3 u8, error f64, track length u64, then (u32, u32) per track entry
    if len(buf) < 8 + 51 * count:
        raise ValueError(f"{path}: cut off")
    xyz, rgb = np.empty((count, 3)), np.empty((count, 3), np.uint8)
    record = struct.Struct("<3d3B8xQ")
    for i in range(count):
        *point, r, g, b, track = record.unpack_from(buf, offset + 8)
        xyz[i], rgb[i] = point, (r, g, b)
        offset += 51 + 8 * track
    if offset > len(buf):
        raise ValueError(f"{path}: cut off")
    return xyz, rgb


def _pose(q: tuple[float, ...], t: tuple[float, ...]) -> np.ndarray:
    """Camera-to-world (4, 4) from COLMAP's world-to-camera quaternion (w, x, y, z), translation."""
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    c2w = np.eye(4)
    c2w[:3, :3] = rotation.T
    c2w[:3, 3] = -rotation.T @ np.asarray(t)
    return c2w


def _cameras_bin(path: Path) -> dict[int, ModelCamera]:
    buf = path.read_bytes()
    count, offset = struct.unpack_from("<Q", buf)[0], 8
    cameras = {}
    for _ in range(count):
        camera_id, model_id, width, height = struct.unpack_from("<iiQQ", buf, offset)
        name, size = MODELS[model_id]
        params = struct.unpack_from(f"<{size}d", buf, offset + 24)
        cameras[camera_id] = ModelCamera(name, width, height, list(params))
        offset += 24 + 8 * size
    return cameras


def _images_bin(path: Path) -> list[ModelImage]:
    buf = path.read_bytes()
    count, offset = struct.unpack_from("<Q", buf)[0], 8
    images = []
    for _ in range(count):
        values = struct.unpack_from("<i7di", buf, offset)
        end = buf.index(b"\0", offset + 64)
        name = buf[offset + 64 : end].decode()
        images.append(ModelImage(name, values[8], _pose(values[1:5], values[5:8])))
        observations = struct.unpack_from("<Q", buf, end + 1)[0]
        offset = end + 9 + 24 * observations
        if offset > len(buf):
            raise ValueError(f"{path}: cut off")
    return images


def _lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [line for line in text.splitlines() if not line.startswith("#")]


def _cameras_txt(path: Path) -> dict[int, ModelCamera]:
    cameras = {}
    for line in filter(None, _lines(path)):
        camera_id, model, width, height, *params = line.split()
        cameras[int(camera_id)] = ModelCamera(
            model, int(width), int(height), [float(p) for p in params]
        )
    return cameras


def _images_txt(path: Path) -> list[ModelImage]:
    images = []
    for line in _lines(path)[::2]:  # every second line lists the image's observations
        if not line:
            continue
        fields = line.split(maxsplit=9)
        values = [float(v) for v in fields[1:8]]
        images.append(
            ModelImage(fields[9], int(fields[8]), _pose(tuple(values[:4]), tuple(values[4:])))
        )
    return images
