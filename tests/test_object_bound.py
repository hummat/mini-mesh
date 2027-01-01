"""Scenario test for the object bound carved from the masks (scripts/object_bound.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(module)
    return module


object_bound = _load("object_bound")

W, H, F = 480, 360, 420.0  # the script pools these masks 2x2
DISTORTION = {"k1": -0.08, "k2": 0.02, "p1": 0.002, "p2": -0.001}
BOX_CENTRE = np.array([0.4, -0.3, 0.2])
BOX_HALF = np.array([0.3, 0.2, 0.25])
ROD_RADIUS, ROD_LENGTH = 0.006, 0.5  # about 1.7 px wide, sticks out along +x from the box


def _surface(spacing: float = 0.004) -> np.ndarray:
    """Dense samples on the box's faces and the rod's mantle."""
    rng = np.random.default_rng(0)
    faces = []
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        count = int(4 * BOX_HALF[u] * BOX_HALF[v] / spacing**2)
        for sign in (-1, 1):
            p = np.empty((count, 3))
            p[:, axis] = sign * BOX_HALF[axis]
            p[:, u] = rng.uniform(-BOX_HALF[u], BOX_HALF[u], count)
            p[:, v] = rng.uniform(-BOX_HALF[v], BOX_HALF[v], count)
            faces.append(p)
    count = int(2 * np.pi * ROD_RADIUS * ROD_LENGTH / (spacing / 4) ** 2)
    angle = rng.uniform(0, 2 * np.pi, count)
    rod = np.stack(
        [
            BOX_HALF[0] + rng.uniform(0, ROD_LENGTH, count),
            ROD_RADIUS * np.cos(angle),
            ROD_RADIUS * np.sin(angle),
        ],
        -1,
    )
    return np.concatenate(faces + [rod]) + BOX_CENTRE


def _look_at(eye: np.ndarray) -> np.ndarray:
    """Camera-to-world (4, 4), OpenGL axes, looking at the origin with +z up."""
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, np.cross(right, forward), -forward], -1)
    c2w[:3, 3] = eye
    return c2w


def _render(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Mask (H, W) of the pixels the points project into, OpenCV distortion applied."""
    cam = (points - c2w[:3, 3]) @ c2w[:3, :3]
    depth = -cam[:, 2]
    x, y = cam[:, 0] / depth, -cam[:, 1] / depth
    k1, k2, p1, p2 = (DISTORTION[k] for k in ("k1", "k2", "p1", "p2"))
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    x, y = (
        x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
    )
    u, v = (F * x + W / 2).astype(int), (F * y + H / 2).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    mask = np.zeros((H, W), bool)
    mask[v[ok], u[ok]] = True
    return mask


@pytest.mark.slow
def test_bound_holds_an_off_centre_object_with_a_thin_rod(tmp_path: Path) -> None:
    points = _surface()
    (tmp_path / "images").mkdir()
    frames = []
    for i, (azimuth, elevation) in enumerate(
        (a, e) for e in (-0.5, 0.1, 0.7) for a in np.linspace(0, 2 * np.pi, 16, False)
    ):
        eye = 3.0 * np.array(
            [
                np.cos(azimuth) * np.cos(elevation),
                np.sin(azimuth) * np.cos(elevation),
                np.sin(elevation),
            ]
        )
        c2w = _look_at(eye)
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., 3] = 255 * _render(points, c2w)
        Image.fromarray(rgba).save(tmp_path / f"images/{i:03d}.png", compress_level=1)
        frames.append({"file_path": f"images/{i:03d}.png", "transform_matrix": c2w.tolist()})
    path = tmp_path / "transforms.json"
    meta = {
        "w": W,
        "h": H,
        "fl_x": F,
        "fl_y": F,
        "cx": W / 2,
        "cy": H / 2,
        **DISTORTION,
        "frames": frames,
    }
    path.write_text(json.dumps(meta))

    object_bound.main([str(path)])

    written = json.loads(path.read_text())
    assert written["frames"] == frames and written["fl_x"] == F
    bound = written["object_bound"]
    centre, half, radius = (
        np.array(bound["center"]),
        np.array(bound["half_extents"]),
        bound["radius"],
    )
    assert (np.abs(points - centre) <= half).all()  # every object point, the rod's tip included
    assert np.linalg.norm(points - centre, axis=1).max() <= radius
    lo, hi = points.min(0), points.max(0)
    voxel = (hi - lo).max() / 127
    # The hull may overshoot where fewer than a tenth of the views would carve it away.
    assert np.abs(centre - (lo + hi) / 2).max() <= 4 * voxel
    assert radius <= 1.1 * np.linalg.norm(points - (lo + hi) / 2, axis=1).max()


@pytest.mark.slow
def test_cameras_close_to_a_long_object_do_not_cut_it() -> None:
    """A walk around a long box, nearer to its sides than the box is long."""
    half = np.array([1.5, 0.3, 0.3])
    rng = np.random.default_rng(0)
    points = rng.uniform(-half, half, (400_000, 3))
    meta = {"w": W, "h": H, "fl_x": 200.0, "fl_y": 200.0, "cx": W / 2, "cy": H / 2}
    views = []
    for angle in np.linspace(0, 2 * np.pi, 32, False):
        c2w = _look_at(np.array([2.6 * np.cos(angle), 1.1 * np.sin(angle), 0.5]))
        cam = (points - c2w[:3, 3]) @ c2w[:3, :3]
        ahead = cam[cam[:, 2] < -0.01]
        u = (200 * ahead[:, 0] / -ahead[:, 2] + W / 2).astype(int)
        v = (200 * ahead[:, 1] / ahead[:, 2] + H / 2).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        mask = np.zeros((H, W), bool)
        mask[v[ok], u[ok]] = True
        frame = {"file_path": f"{angle:.2f}", "transform_matrix": c2w.tolist()}
        views.append(object_bound.make_view(meta, frame, mask))

    carved = object_bound.carve_object(views)

    assert carved is not None
    bound = object_bound.object_bound(*carved)
    centre, extents = np.array(bound["center"]), np.array(bound["half_extents"])
    assert (np.abs(points - centre) <= extents).all(), "the box holds the whole object"
    assert bound["radius"] <= 2 * np.linalg.norm(half)  # a hull is loose where few views carve it
