"""Tests for the turntable fallback of SfM (scripts/sfm_fallback.py)."""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sfm_fallback", SCRIPTS / "sfm_fallback.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


fallback = _load()

SIZE = (800, 800)
ELEVATIONS = (5.0, 35.0)


def _names(rings: int, steps: int) -> list[str]:
    return [f"{ring + 1:02}-{step + 1:02}.jpg" for ring in range(rings) for step in range(steps)]


def _turntable(sign: int, points: int = 250) -> tuple:
    """Two rings of 12 frames seen through a 7.6 degree lens: layout, frames, observations and
    the true camera-to-world rotations."""
    layout = fallback.ring_layout(_names(2, 12))
    frames = np.array([layout.frames[name] for name in _names(2, 12)])
    rng = np.random.default_rng(1)
    params = np.r_[np.log(6000.0), 0.0, np.radians(ELEVATIONS), np.zeros(6)]
    cloud = rng.uniform(-0.05, 0.05, (points, 3))
    # Each point is seen from a run of five neighbouring steps in both rings.
    first = rng.integers(0, 12, points)
    seen = (frames[None, :, 1] - first[:, None]) % 12 < 5
    point, frame = np.nonzero(seen)
    rig = fallback.Rig(layout, frames, sign, np.array([400.0, 400.0]))
    keypoint = np.arange(len(point))
    blank = fallback.Observations(frame, point, np.zeros((len(point), 2)), keypoint)
    uv = rig.residuals(params, cloud, blank) + rng.normal(0, 0.3, (len(point), 2))
    obs = fallback.Observations(frame, point, uv, keypoint)
    rotations, _ = fallback.ring_cameras(params, layout, frames, sign)
    return layout, frames, obs, rotations


def _poses(rotations: np.ndarray) -> dict[str, np.ndarray]:
    return dict(zip(_names(2, 12), rotations, strict=True))


@pytest.mark.parametrize("sign", [1, -1])
def test_ring_fit_recovers_the_turntable_in_either_direction(sign: int) -> None:
    layout, frames, obs, rotations = _turntable(sign)

    fit = fallback.fit_ring(obs, layout, frames, SIZE, distortion=False)

    assert fit.sign == sign
    np.testing.assert_allclose(np.degrees(fit.params[2:4]), ELEVATIONS, atol=2)
    fitted, _ = fallback.ring_cameras(fit.params, layout, frames, fit.sign)
    np.testing.assert_allclose(fitted, rotations, atol=0.03)
    share = fit.supported.mean()
    assert fallback.refusals(share, fit.error, 1.0, fit.inlier_share, fit.margin) == []


def test_ring_fit_refuses_photos_named_out_of_order() -> None:
    layout, frames, obs, _ = _turntable(1)
    order = np.random.default_rng(2).permutation(len(frames))
    scrambled = fallback.Observations(order[obs.frame], obs.point, obs.uv, obs.keypoint)

    fit = fallback.fit_ring(scrambled, layout, frames, SIZE, distortion=False)

    assert fit is None or fallback.refusals(
        fit.supported.mean(), fit.error, 1.0, fit.inlier_share, fit.margin
    )


def test_turntable_check_accepts_true_poses_and_finds_wrong_turns() -> None:
    layout, frames, _, rotations = _turntable(-1)
    assert fallback.turntable_faults(_poses(rotations), layout) == []

    half_turn = np.diag([-1.0, -1.0, 1.0])
    folded = rotations.copy()
    folded[frames[:, 1] >= 6] = half_turn @ folded[frames[:, 1] >= 6]
    assert fallback.turntable_faults(_poses(folded), layout)

    # The second half of the lower ring turned back the way it came.
    reversed_turn = rotations.copy()
    lower = np.flatnonzero(frames[:, 0] == 0)
    reversed_turn[lower[6:]] = rotations[lower[6:][::-1]]
    assert fallback.turntable_faults(_poses(reversed_turn), layout)

    upper_out_of_phase = rotations.copy()
    upper_out_of_phase[frames[:, 0] == 1] = half_turn @ rotations[frames[:, 0] == 1]
    assert fallback.turntable_faults(_poses(upper_out_of_phase), layout)


def test_turntable_check_refuses_cameras_under_the_object() -> None:
    layout, frames, _, _ = _turntable(1)
    params = np.r_[np.log(6000.0), 0.0, np.radians([-20.0, -40.0]), np.zeros(6)]
    rotations, _ = fallback.ring_cameras(params, layout, frames, 1)

    assert fallback.turntable_faults(_poses(rotations), layout) == [
        "a camera looks up at the object from 40 degrees below"
    ]


def test_layout_from_file_names() -> None:
    rings = fallback.ring_layout(_names(4, 12))
    assert (rings.rings, rings.steps, rings.frames["04-12.jpg"]) == (4, 12, (3, 11))
    ring = fallback.ring_layout([f"image{i}.jpg" for i in range(1, 13)])
    assert (ring.rings, ring.steps, ring.frames["image10.jpg"]) == (1, 12, (0, 9))


@pytest.mark.parametrize(
    "names",
    [
        [f"{i:02}.jpg" for i in range(1, 7)],  # too few steps for a turn
        [f"{i:02}.jpg" for i in (1, 2, 3, 4, 10, 11, 12, 13, 20)],  # numbers far apart
        [f"20240728_{125900 + 7 * i}.jpg" for i in range(12)],  # phone time stamps
        [f"{side}{i}.jpg" for side in ("left", "right") for i in range(8)],
        ["cat.jpg", "dog.jpg"] * 4,
    ],
)
def test_no_layout_from_other_names(names: list[str]) -> None:
    assert fallback.ring_layout(names) is None


def test_refuses_photos_without_a_turntable_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    names = [f"holiday-{word}.jpg" for word in ("a", "b", "c", "d", "e", "f", "g", "h")]
    database = tmp_path / "database.db"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    db.executemany("INSERT INTO images VALUES (?, ?)", list(enumerate(names, 1)))
    db.commit()
    db.close()
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    (sparse / "cameras.txt").write_text("1 SIMPLE_PINHOLE 800 800 900 400 400\n")
    (sparse / "images.txt").write_text(
        "".join(f"{i} 1 0 0 0 0 0 0 1 {name}\n\n" for i, name in enumerate(names[:2], 1))
    )
    (sparse / "points3D.txt").write_text("")

    assert fallback.run(database, tmp_path, sparse) == 1
    assert not sparse.exists()
    message = capsys.readouterr().err
    assert "registered 2 of 8 photos" in message and "name them HH-AA" in message
