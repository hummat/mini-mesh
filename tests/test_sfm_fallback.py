"""Tests for the turntable fallback of SfM (scripts/sfm_fallback.py)."""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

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


def _turntable(
    sign: int,
    points: int = 250,
    elevations: tuple[float, ...] = ELEVATIONS,
    focal: float = 6000.0,
    noise: float = 0.3,
) -> tuple:
    """Rings of 12 frames, one per elevation, seen through a lens of FOCAL px (7.6 degrees at
    6000) filled by the object: layout, frames, observations and the true camera-to-world
    rotations."""
    names = _names(len(elevations), 12)
    layout = fallback.ring_layout(names)
    frames = np.array([layout.frames[name] for name in names])
    rng = np.random.default_rng(1)
    params = np.r_[np.log(focal), 0.0, np.radians(elevations), np.zeros(3 * len(elevations))]
    cloud = rng.uniform(-300 / focal, 300 / focal, (points, 3))
    # Each point is seen from a run of five neighbouring steps in both rings.
    first = rng.integers(0, 12, points)
    seen = (frames[None, :, 1] - first[:, None]) % 12 < 5
    point, frame = np.nonzero(seen)
    rig = fallback.Rig(layout, frames, sign, np.array([400.0, 400.0]))
    keypoint = np.arange(len(point))
    blank = fallback.Observations(frame, point, np.zeros((len(point), 2)), keypoint)
    uv = rig.residuals(params, cloud, blank) + rng.normal(0, noise, (len(point), 2))
    obs = fallback.Observations(frame, point, uv, keypoint)
    rotations, _ = fallback.ring_cameras(params, layout, frames, sign)
    return layout, frames, obs, rotations


def _poses(rotations: np.ndarray) -> dict[str, np.ndarray]:
    return dict(zip(_names(2, 12), rotations, strict=True))


@pytest.mark.slow
@pytest.mark.parametrize("sign", [1, -1])
def test_ring_fit_recovers_the_turntable_in_either_direction(sign: int) -> None:
    layout, frames, obs, rotations = _turntable(sign)

    fit = fallback.fit_ring(obs, layout, frames, SIZE, distortion=False)

    assert fit.sign == sign
    np.testing.assert_allclose(np.degrees(fit.params[2:4]), ELEVATIONS, atol=2)
    fitted, _ = fallback.ring_cameras(fit.params, layout, frames, fit.sign)
    np.testing.assert_allclose(fitted, rotations, atol=0.03)
    share = fit.supported.mean()
    assert fallback.refusals(share, fit.error, 1.0, fit.inlier_share) == []
    assert fit.margin >= fallback.MIN_DIRECTION_MARGIN


def test_ring_fit_refuses_photos_named_out_of_order() -> None:
    layout, frames, obs, _ = _turntable(1)
    order = np.random.default_rng(2).permutation(len(frames))
    scrambled = fallback.Observations(order[obs.frame], obs.point, obs.uv, obs.keypoint)

    fit = fallback.fit_ring(scrambled, layout, frames, SIZE, distortion=False)

    assert fit is None or fallback.refusals(fit.supported.mean(), fit.error, 1.0, fit.inlier_share)


@pytest.mark.slow
def test_ring_fit_finds_a_top_ring_past_straight_above() -> None:
    """A top ring a little beyond the vertical, with few matches down to the ring below, has a
    second minimum at straight above, where the fit from the starts below ends."""
    names = _names(2, 12)
    layout = fallback.ring_layout(names)
    frames = np.array([layout.frames[name] for name in names])
    rng = np.random.default_rng(3)
    elevations = (62.0, 92.0)
    # Both rings aim a little below the turntable's centre.
    params = np.r_[np.log(8000.0), 0.0, np.radians(elevations), -0.02, -0.02, np.zeros(4)]
    cloud, point, frame = [], [], []
    # Tracks of each ring alone, and a few across both, each over three neighbouring steps.
    for rings, count in (([0], 60), ([0, 1], 10), ([1], 60)):
        for _ in range(count):
            first = rng.integers(0, 12)
            near = (frames[:, 1] - first) % 12 < 3
            seen = np.flatnonzero(np.isin(frames[:, 0], rings) & near)
            point += [len(cloud)] * len(seen)
            frame += seen.tolist()
            cloud.append(rng.uniform(-300 / 8000, 300 / 8000, 3) * [1, 1, 0.3])
    point, frame = np.array(point), np.array(frame)
    rig = fallback.Rig(layout, frames, 1, np.array([400.0, 400.0]))
    keypoint = np.arange(len(point))
    blank = fallback.Observations(frame, point, np.zeros((len(point), 2)), keypoint)
    uv = rig.residuals(params, np.array(cloud), blank) + rng.normal(0, 0.7, (len(point), 2))

    obs = fallback.Observations(frame, point, uv, keypoint)
    fit = fallback.fit_ring(obs, layout, frames, SIZE, distortion=False)

    np.testing.assert_allclose(np.degrees(fit.params[2:4]), elevations, atol=1)


@pytest.mark.slow
@pytest.mark.parametrize("sign", [1, -1])
def test_ring_fit_takes_the_direction_seen_from_above_on_a_level_ring(sign: int) -> None:
    """A long lens cannot tell one level ring from its mirror image, turning the other way with
    the camera as far below. Matches made with the camera 3 degrees below must come out above."""
    layout, frames, obs, _ = _turntable(sign, elevations=(-3.0,), focal=60000.0, noise=2.0)

    fit = fallback.fit_ring(obs, layout, frames, SIZE, distortion=False)

    assert fit.margin < fallback.MIN_DIRECTION_MARGIN
    assert fit.sign == -sign
    assert np.degrees(fit.params[2]) == pytest.approx(3.0, abs=1.5)
    rotations, _ = fallback.ring_cameras(fit.params, layout, frames, fit.sign)
    poses = dict(zip(_names(1, 12), rotations, strict=True))
    assert fallback.turntable_faults(poses, layout) == []


@pytest.mark.parametrize("elevation", [3.0, -3.0, 0.2])
def test_turntable_check_refuses_a_level_ring_not_seen_from_above(elevation: float) -> None:
    layout = fallback.ring_layout(_names(1, 12))
    frames = np.array([layout.frames[name] for name in _names(1, 12)])
    params = np.r_[np.log(6000.0), 0.0, np.radians(elevation), np.zeros(3)]
    rotations, _ = fallback.ring_cameras(params, layout, frames, 1)
    poses = dict(zip(_names(1, 12), rotations, strict=True))

    assert bool(fallback.turntable_faults(poses, layout)) is (elevation < 1)
    # The matches may decide the direction of turn, a camera a little below the object included.
    assert fallback.turntable_faults(poses, layout, direction_decided=True) == []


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


@pytest.mark.parametrize(("strays", "refused"), [([(3, 12)], False), ([(3, 25)], True)])
def test_turntable_check_lets_one_weak_photo_pass(
    strays: list[tuple[int, float]], refused: bool
) -> None:
    """Twelve steps allow 10 degrees; one camera a little further is left to the camera check."""
    layout, _, _, rotations = _turntable(-1)
    turned = rotations.copy()
    for frame, degrees in strays:
        a = np.radians(degrees)
        about_up = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        turned[frame] = about_up @ turned[frame]

    assert bool(fallback.turntable_faults(_poses(turned), layout)) is refused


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


def _photos(folder: Path, backgrounds: list[int | None]) -> list[Path]:
    """A dark square on an even backdrop of each grey level, or on noise for None."""
    rng = np.random.default_rng(0)
    folder.mkdir()
    files = []
    for i, level in enumerate(backgrounds, 1):
        pixels = rng.integers(0, 255, (96, 96, 3)) if level is None else np.full((96, 96, 3), level)
        pixels[30:96, 30:60] = 40  # the object reaches the lower edge
        files.append(folder / f"{i:02}.png")
        Image.fromarray(pixels.astype(np.uint8)).save(files[-1])
    return files


@pytest.mark.parametrize(
    ("backgrounds", "plain"),
    [
        ([250] * 12, True),
        ([None] * 12, False),  # a cluttered room
        ([60, 90, 120, 150] * 3, False),  # even walls, another one in view each time
    ],
)
def test_backdrop(tmp_path: Path, backgrounds: list[int | None], plain: bool) -> None:
    assert fallback.plain_backdrop(_photos(tmp_path / "photos", backgrounds)) is plain


@pytest.mark.parametrize("wrong", [None, "folded", "stretched", "two focal lengths"])
def test_a_registered_studio_set_goes_to_the_fallback_only_when_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str | None
) -> None:
    images = tmp_path / "images"
    _photos(images, [250] * 24)
    layout = fallback.ring_layout([f"{i:02}.png" for i in range(1, 25)])
    frames = np.array([layout.frames[f"{i:02}.png"] for i in range(1, 25)])
    # COLMAP's broken models keep consistent turns: the turntable comes out tilted and the object
    # pulled far out along its axis, which the tilt turns into depth.
    elevation = 45.0 if wrong == "stretched" else 5.0
    params = np.r_[np.log(6000.0), 0.0, np.radians(elevation), np.zeros(3)]
    rotations, centres = fallback.ring_cameras(params, layout, frames, 1)
    if wrong == "folded":  # the second half turned back the way it came
        rotations[12:], centres[12:] = rotations[11::-1], centres[11::-1]
    cloud = np.random.default_rng(1).uniform(-0.05, 0.05, (500, 3))
    if wrong == "stretched":
        cloud[:, 2] *= 20
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    down = 3300 if wrong == "two focal lengths" else 6000
    (sparse / "cameras.txt").write_text(f"1 PINHOLE 800 800 6000 {down} 400 400\n")
    poses = []
    for i, (rotation, centre) in enumerate(zip(rotations, centres, strict=True), 1):
        q = fallback.quaternion(rotation.T)
        values = " ".join(str(v) for v in (*q, *(-rotation.T @ centre)))
        poses.append(f"{i} {values} 1 {i:02}.png\n\n")
    (sparse / "images.txt").write_text("".join(poses))
    (sparse / "points3D.txt").write_text(
        "".join(f"{i} {x} {y} {z} 0 0 0 0\n" for i, (x, y, z) in enumerate(cloud, 1))
    )
    handed_over = []
    monkeypatch.setattr(fallback, "run", lambda *args: handed_over.append(args[3]) or 0)

    assert fallback.verify(tmp_path / "database.db", images, sparse) == 0
    assert bool(handed_over) is (wrong is not None)


def test_long_focal_mapping_gives_the_camera_one_focal_length_and_no_distortion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A level ring cannot tell height from a vertical focal length: with COLMAP's default OPENCV
    camera one figure came out 1.8 times too tall."""
    database = tmp_path / "database.db"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE cameras (model INTEGER, params BLOB, prior_focal_length INTEGER)")
    db.execute("INSERT INTO cameras VALUES (4, x'', 0)")  # 4 = OPENCV
    db.commit()
    db.close()
    mapped = []

    def colmap(log: Path, command: str, *args: object) -> int:
        db = sqlite3.connect(args[args.index("--database_path") + 1])
        mapped.append(db.execute("SELECT model, params FROM cameras").fetchone())
        db.close()
        return 0  # no model

    monkeypatch.setattr(fallback, "colmap", colmap)
    camera = fallback.Camera(1, "OPENCV", 800, 800, [960.0, 960.0, 400.0, 400.0, 0, 0, 0, 0])
    layout = fallback.ring_layout(_names(1, 12))

    fallback.long_focal_mapping(tmp_path, database, tmp_path, camera, layout, 12)

    assert mapped
    for model, params in mapped:
        assert model == 0  # SIMPLE_PINHOLE: f, cx, cy
        assert np.frombuffer(params)[1:].tolist() == [400.0, 400.0]


@pytest.mark.parametrize("wrong", [None, "a camera is 90 degrees off its turntable step"])
def test_without_better_poses_only_a_model_of_enough_photos_stays(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], wrong: str | None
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

    assert fallback.run(database, tmp_path, sparse, wrong) == (0 if wrong else 1)
    assert sparse.exists() is bool(wrong)
    message = capsys.readouterr().err
    if wrong:
        assert "Keeping COLMAP's poses" in message and wrong in message
    else:
        assert "registered 2 of 8 photos" in message and "name them HH-AA" in message
