"""Coordinate frames and cameras: turns what the pipeline's files say into `FrameEdge` and `Camera`.

An edge is only ever read from the file of the tool that defined it. Both forks' dataparsers report
their transform with `applied_transform` and `applied_scale` already composed, so it starts at the
SfM model, not at transforms.json, unless that file names no applied transform.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .colmap_model import SparseModel
from .paths import allowed
from .protocol import Camera, Distortion, FrameEdge

OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])
DISTORTION_KEYS = ("k1", "k2", "p1", "p2", "k3", "k4")


def flat(matrix: np.ndarray) -> list[float]:
    """A 4x4 or 3x4 matrix as the protocol's 16 row-major numbers."""
    full = np.eye(4)
    full[: matrix.shape[0]] = matrix
    return full.ravel().tolist()


def edge(source: str, target: str, matrix: np.ndarray, provisional: bool = False) -> FrameEdge:
    scale = float(np.cbrt(abs(np.linalg.det(matrix[:3, :3]))))
    return FrameEdge.model_validate(
        {
            "from": source,
            "to": target,
            "matrix": flat(matrix),
            "scale": scale,
            "provisional": provisional,
        }
    )


def turn_up(up: np.ndarray) -> np.ndarray:
    """The rotation (3, 3) that takes the direction UP to +Y by the shortest way."""
    length = np.linalg.norm(up)
    if length == 0:
        return np.eye(3)
    x, y, z = up / length
    if y < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    # Rodrigues' formula; `cross` is the matrix of v -> (up x +Y) x v
    cross = np.array([[0, -x, 0], [x, 0, z], [0, -z, 0]])
    return np.eye(3) + cross + cross @ cross / (1 + y)


def display_edge(frame: str, up: np.ndarray, provisional: bool = False) -> FrameEdge:
    matrix = np.eye(4)
    matrix[:3, :3] = turn_up(up)
    return edge(frame, "display", matrix, provisional)


def transforms_edges(meta: dict[str, Any]) -> list[FrameEdge]:
    """What a transforms.json defines: `sfm/final` to `data`, when it says how it moved the model,
    and `data` to `display`."""
    edges = []
    if "applied_transform" in meta:
        applied = np.asarray(meta["applied_transform"], dtype=float)[:3]
        edges.append(edge("sfm/final", "data", applied * float(meta.get("applied_scale", 1.0))))
    if meta.get("frames"):
        ups = [np.asarray(f["transform_matrix"], dtype=float)[:3, 1] for f in meta["frames"]]
        edges.append(display_edge("data", np.mean(ups, 0)))
    return edges


def train_edge(
    run: Path, frame: str, data: dict[str, Any] | None, roots: Iterable[Path] | None = None
) -> FrameEdge | None:
    """The edge to the training frame FRAME of the experiment directory RUN, from its
    mesh_frame.json (SDF) or dataparser_transforms.json (nerfstudio); DATA is the transforms.json
    it trained on. The files must lie in one of the ROOTS. None when the experiment recorded no
    transform."""
    for name, key in (("mesh_frame.json", "scale_factor"), ("dataparser_transforms.json", "scale")):
        path = run / name
        if not path.is_file():
            continue
        meta = json.loads(allowed(path, roots).read_text(encoding="utf-8"))
        return dataparser_edge(meta["transform"], float(meta[key]), frame, data)
    return None


def dataparser_edge(
    transform: list[list[float]], scale: float, frame: str, data: dict[str, Any] | None
) -> FrameEdge:
    """The edge to FRAME from what a dataparser reported about the transforms.json DATA."""
    source = "sfm/final" if data is None or "applied_transform" in data else "data"
    return edge(source, frame, scale * np.asarray(transform, dtype=float))


def model_cameras(model: SparseModel) -> list[Camera]:
    cameras = []
    for image in model.images:
        lens = model.cameras[image.camera_id]
        fx, fy, cx, cy, rest = lens.intrinsics()
        cameras.append(
            Camera(
                name=image.name,
                width=lens.width,
                height=lens.height,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                distortion=Distortion(model=lens.model, params=rest) if any(rest) else None,
                c2w=flat(image.c2w),
            )
        )
    return cameras


def transforms_camera(meta: dict[str, Any], frame: dict[str, Any]) -> Camera:
    """The camera of FRAME of a transforms.json, whose own values win over the file's."""

    def get(key: str, default: float = 0.0) -> float:
        return float(frame.get(key, meta.get(key, default)))

    lens = [get(key) for key in DISTORTION_KEYS]
    model = str(frame.get("camera_model", meta.get("camera_model", "OPENCV")))
    pose = np.asarray(frame["transform_matrix"], dtype=float)
    return Camera(
        name=Path(frame["file_path"]).stem,
        width=get("w"),
        height=get("h"),
        fx=get("fl_x"),
        fy=get("fl_y"),
        cx=get("cx"),
        cy=get("cy"),
        distortion=Distortion(model=model, params=lens) if any(lens) else None,
        c2w=flat(pose[:3] @ OPENGL_TO_OPENCV),
    )


def camera_up(cameras: list[Camera]) -> np.ndarray:
    """The cameras' mean up direction (OpenCV images have y down)."""
    if not cameras:
        return np.array([0.0, 1.0, 0.0])
    return -np.mean([np.reshape(c.c2w, (4, 4))[:3, 1] for c in cameras], 0)
