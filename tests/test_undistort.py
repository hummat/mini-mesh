"""Unit test for resampling distorted frames into pinhole cameras (scripts/undistort.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pycolmap = pytest.importorskip("pycolmap")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("undistort", SCRIPTS / "undistort.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


undistort = _load()


def _blob(shape: tuple[int, int], centre: np.ndarray) -> np.ndarray:
    """A Gaussian spot at CENTRE in OpenCV pixel coordinates (integer pixel centres)."""
    y, x = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / (2 * 3.0**2))


def test_a_point_lands_where_the_pinhole_camera_projects_it() -> None:
    distorted = pycolmap.Camera(
        model="OPENCV", width=320, height=240, params=[300, 300, 161, 119, -0.25, 0.08, 0.001, 0]
    )
    pinhole = pycolmap.Camera(model="PINHOLE", width=300, height=220, params=[300, 300, 150, 110])
    ray = np.array([[0.32, -0.21]])  # off-centre, where the distortion moves it by pixels
    seen = distorted.img_from_cam(ray)[0] - 0.5
    frame = _blob((distorted.height, distorted.width), seen).astype(np.float32)

    out = cv2.remap(frame, *undistort.pixel_map(distorted, pinhole), cv2.INTER_CUBIC)

    assert out.shape == (pinhole.height, pinhole.width)
    y, x = np.mgrid[: out.shape[0], : out.shape[1]]
    centroid = np.array([(x * out).sum(), (y * out).sum()]) / out.sum()
    expected = pinhole.img_from_cam(ray)[0] - 0.5
    assert np.linalg.norm(seen - expected) > 3, "the test point must move under the distortion"
    np.testing.assert_allclose(centroid, expected, atol=0.05)
