"""The floater stage of clean_splat.py: which views it judges from and what goes."""

from __future__ import annotations

import json
import sys
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))  # clean_splat imports camera_path from its own directory
spec = spec_from_file_location("clean_splat", SCRIPTS / "clean_splat.py")
assert spec is not None and spec.loader is not None
clean_splat = module_from_spec(spec)
spec.loader.exec_module(clean_splat)

FIELDS = [
    *clean_splat.CENTRE_FIELDS,
    "opacity",
    *clean_splat.SCALE_FIELDS,
    *clean_splat.ROTATION_FIELDS,
]


def _gaussians(centres: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Opaque, axis-aligned Gaussians."""
    data = np.zeros(len(centres), dtype=np.dtype([(name, "<f4") for name in FIELDS]))
    for axis, name in enumerate(clean_splat.CENTRE_FIELDS):
        data[name] = centres[:, axis]
    for axis, name in enumerate(clean_splat.SCALE_FIELDS):
        data[name] = np.log(scales[:, axis])
    data["opacity"], data["rot_0"] = 4.0, 1.0
    return data


def _cameras(positions: list[float]) -> list[dict]:
    """A row of 640x480 photo cameras along x, all looking down +z (y points down)."""
    intrinsics = np.array([[686.0, 0, 320], [0, 686.0, 240], [0, 0, 1]])
    cameras = []
    for x in positions:
        c2w = np.eye(4)
        c2w[0, 3] = x
        cameras.append({"c2w": c2w, "K": intrinsics, "w": 640, "h": 480})
    return cameras


def test_off_path_views_step_by_the_camera_spread() -> None:
    """The same capture at another scale has to be judged from the same places."""
    small = clean_splat.off_path_views(_cameras([-2.0, -1.0, 0.0, 1.0, 2.0]))
    large = clean_splat.off_path_views(_cameras([-20.0, -10.0, 0.0, 10.0, 20.0]))
    offsets = [view["c2w"][:3, 3] for view in small]
    assert np.allclose([view["c2w"][:3, 3] for view in large], np.multiply(offsets, 10))
    # Spread 1, so half a unit right, left, up (-y) and back (-z) of the first camera.
    assert np.allclose(offsets[:4], [[-1.5, 0, 0], [-2.5, 0, 0], [-2, -0.5, 0], [-2, 0, -0.5]])


def test_only_hidden_and_large_off_the_path_counts_as_a_floater(monkeypatch) -> None:
    """Both signs are needed: a photo's Gaussian and a faint speck both stay."""
    photo = np.array([0.0, 0.5, 0.0])
    beside = np.array([0.5, 0.5, 0.0])
    shares = iter([photo, beside])
    monkeypatch.setattr(clean_splat, "painted_share", lambda *args: next(shares))
    keep = clean_splat.floater_keep(np.empty(3), FIELDS, _cameras([-1.0, 1.0]), True)
    assert keep.tolist() == [False, True, True]


def test_fisheye_capture_keeps_its_floaters(tmp_path: Path, capsys) -> None:
    (tmp_path / "transforms.json").write_text(
        json.dumps({"camera_model": "OPENCV_FISHEYE", "frames": []}), encoding="utf-8"
    )
    source, target = tmp_path / "in.ply", tmp_path / "out.ply"
    clean_splat.write_ply(source, _gaussians(np.zeros((2, 3)), np.ones((2, 3))), FIELDS)
    assert clean_splat.main([str(source), "-o", str(target), "--floaters", str(tmp_path)]) == 0
    assert len(clean_splat.read_ply(target)[0]) == 2
    assert "perspective lens" in capsys.readouterr().out


@pytest.mark.skipif(find_spec("gsplat") is None, reason="renders with gsplat on a GPU")
def test_floater_and_needle_go_surface_and_twig_stay() -> None:
    # A wall of flat discs and a thin twig in front of it, both in the photos.
    x, y = np.meshgrid(np.arange(-3, 3.01, 0.25), np.arange(-1.5, 1.51, 0.25))
    wall = np.stack([x.ravel(), y.ravel(), np.full(x.size, 5.0)], axis=1)
    twig = np.stack([np.linspace(-1, 1, 9), np.zeros(9), np.full(9, 3.0)], axis=1)
    # A blob and a needle close to the cameras, above everything the photos frame.
    floater, needle = [-0.5, -0.75, 1.0], [0.8, -0.75, 1.0]
    centres = np.concatenate([wall, twig, [floater, needle]])
    scales = np.concatenate(
        [
            np.tile([0.12, 0.12, 0.001], (len(wall), 1)),
            np.tile([0.15, 0.004, 0.004], (len(twig), 1)),
            [[0.05, 0.05, 0.05], [0.3, 0.01, 0.01]],
        ]
    )
    keep = clean_splat.floater_keep(
        _gaussians(centres, scales), FIELDS, _cameras([-2.0, -1.0, 0.0, 1.0, 2.0]), True
    )
    assert keep[:-2].all()
    assert not keep[-2:].any()
