"""Tests for scripts/camera_check.py: photos whose outlines do not fit are left out."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("scipy")
import camera_check  # noqa: E402

pytestmark = pytest.mark.slow

SIZE, FOCAL, DISTANCE = 200, 420.0, 4.0
# an off-centre ball and box, so a wrong camera shows
BALL = (np.array([0.0, 0.0, -0.2]), 0.45)
BOX = (np.array([0.25, -0.15, 0.0]), np.array([0.55, 0.15, 0.7]))
ROD = 0.02  # radius of a thin round part standing 0.9 up from the middle


def _look(azimuth: float, elevation: float) -> np.ndarray:
    a, e = np.radians(azimuth), np.radians(elevation)
    back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0, 1], back)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(back, right), back], 1)
    pose[:3, 3] = DISTANCE * back
    return pose


def _render(pose: np.ndarray, part: tuple | float | None = BOX, shift: float = 0.0) -> np.ndarray:
    """The object's mask seen from POSE, by a camera whose principal point is SHIFT pixels aside."""
    v, u = np.mgrid[:SIZE, :SIZE] + 0.5
    ray = np.stack([(u - SIZE / 2 - shift) / FOCAL, -(v - SIZE / 2) / FOCAL, -np.ones_like(u)], -1)
    ray = ray @ pose[:3, :3].T
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    origin = pose[:3, 3]
    offset = origin - BALL[0]
    along = ray @ offset
    ball = along**2 - (offset @ offset - BALL[1] ** 2) >= 0
    if part is None:
        return ball
    if isinstance(part, float):  # round, so it shows its outline from every side
        x, d = origin[:2], ray[..., :2]
        square, half_b = (d**2).sum(-1), d @ x
        root = np.sqrt(np.maximum(half_b**2 - square * (x @ x - part**2), 0))
        for t in ((-half_b - root) / square, (-half_b + root) / square):
            z = origin[2] + t * ray[..., 2]
            ball = ball | ((root > 0) & (z >= 0) & (z <= 0.9))
        return ball
    with np.errstate(divide="ignore"):
        a, b = (part[0] - origin) / ray, (part[1] - origin) / ray
    return ball | (np.minimum(a, b).max(-1) <= np.maximum(a, b).min(-1))


def _dataset(
    tmp_path: Path,
    wrong: list[int],
    elevations: tuple[float, ...] = (10.0, 45.0, 70.0),
    part: tuple | float = BOX,
) -> tuple[Path, dict]:
    """Rings of 12 photos of the ball and PART; the cameras of the frames in WRONG claim another
    place."""
    (tmp_path / "images").mkdir()
    frames = []
    places = [(i * 30.0, elevation) for elevation in elevations for i in range(12)]
    for index, (azimuth, elevation) in enumerate(places):
        mask = _render(_look(azimuth, elevation), part)
        image = np.zeros((SIZE, SIZE, 4), np.uint8)
        image[..., 3] = mask * 255
        name = f"images/frame_{index:05d}.png"
        Image.fromarray(image).save(tmp_path / name)
        if index in wrong:
            azimuth, elevation = azimuth + 70, elevation + 25
        frames.append({"file_path": name, "transform_matrix": _look(azimuth, elevation).tolist()})
    meta = {"w": SIZE, "h": SIZE, "fl_x": FOCAL, "fl_y": FOCAL, "cx": SIZE / 2, "cy": SIZE / 2}
    meta["frames"] = frames
    meta["object_bound"] = camera_check.bound_of(meta, tmp_path)
    path = tmp_path / "transforms.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path, meta


def _frames(path: Path) -> list[str]:
    return [f["file_path"] for f in json.loads(path.read_text(encoding="utf-8"))["frames"]]


def test_good_cameras_are_all_kept(tmp_path: Path) -> None:
    path, meta = _dataset(tmp_path, [])

    camera_check.main([str(path)])

    assert len(_frames(path)) == 36
    assert not (tmp_path / "transforms.all.json").exists()
    assert camera_check.check(meta, tmp_path, repair=True).dropped == []


def test_photos_the_object_runs_out_of_do_not_count_against_the_others(tmp_path: Path) -> None:
    path, meta = _dataset(tmp_path, [])
    for i, frame in enumerate(meta["frames"]):  # half the object, left or right, is off the picture
        shift = 100.0 if i % 2 else -100.0
        image = np.zeros((SIZE, SIZE, 4), np.uint8)
        image[..., 3] = _render(np.array(frame["transform_matrix"]), shift=shift) * 255
        Image.fromarray(image).save(tmp_path / frame["file_path"])
        frame["cx"] = SIZE / 2 + shift
    meta["object_bound"] = camera_check.bound_of(meta, tmp_path)

    verdict = camera_check.check(meta, tmp_path, repair=True)

    assert camera_check.off_views(verdict.before) == 0 and not verdict.dropped


def test_wrong_cameras_are_left_out_and_still_on_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wrong = [13, 16, 19, 22]
    path, _ = _dataset(tmp_path, wrong)

    camera_check.main([str(path)])

    assert _frames(path) == [f"images/frame_{i:05d}.png" for i in range(36) if i not in wrong]
    assert len(_frames(tmp_path / "transforms.all.json")) == 36
    assert "left out 4 of 36 photos" in capsys.readouterr().out


def test_only_a_new_camera_that_fits_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, meta = _dataset(tmp_path, [13, 16])
    right = _look(13 % 12 * 30.0, 45.0)
    wrong = _look(16 % 12 * 30.0 + 50, 20.0)
    monkeypatch.setattr(camera_check.camera_place, "propose", lambda *_: {13: right, 16: wrong})

    camera_check.main([str(path)])

    assert len(_frames(path)) == 35
    assert "images/frame_00016.png" not in _frames(path)
    new = json.loads(path.read_text(encoding="utf-8"))["frames"][13]["transform_matrix"]
    np.testing.assert_allclose(new, right)
    old = json.loads((tmp_path / "transforms.all.json").read_text(encoding="utf-8"))["frames"]
    assert old[13] == meta["frames"][13]


def test_masks_that_lost_a_part_are_named_with_a_picture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, meta = _dataset(tmp_path, [])
    lost = list(range(0, 36, 2))
    for i in lost:  # keep the ball only where the box does not stick out of it
        file = tmp_path / meta["frames"][i]["file_path"]
        pose = np.array(meta["frames"][i]["transform_matrix"])
        image = np.array(Image.open(file))
        image[..., 3] = _render(pose, None) * 255
        Image.fromarray(image).save(file)

    camera_check.main([str(path)])

    hint = next(line for line in capsys.readouterr().out.splitlines() if "Masks:" in line)
    named = {int(part[6:11]) for part in hint.split() if part.startswith("frame_")}
    assert named and named <= set(lost)
    assert (tmp_path / "camera_check.jpg").is_file()


@pytest.mark.parametrize(("every", "repaired"), [(4, True), (2, False)])
def test_a_thin_part_that_few_masks_lost_is_given_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, every: int, repaired: bool
) -> None:
    # outlines sampled as finely as a photo's, so the part's points hang together
    monkeypatch.setitem(globals(), "SIZE", 400)
    monkeypatch.setitem(globals(), "FOCAL", 840.0)
    path, meta = _dataset(tmp_path, [], (10.0, 45.0), ROD)
    files = [tmp_path / frame["file_path"] for frame in meta["frames"]]
    poses = [np.array(frame["transform_matrix"]) for frame in meta["frames"]]
    cut = range(0, len(files), every)
    for i in cut:
        image = np.array(Image.open(files[i]))
        image[..., 3] = _render(poses[i], None) * 255
        Image.fromarray(image).save(files[i])
    before = [file.read_bytes() for file in files]

    camera_check.main([str(path), "--mask-repair", "auto"])

    for i, file in enumerate(files):
        if repaired and i in cut:
            rod = _render(poses[i], ROD) & ~_render(poses[i], None)
            assert (np.array(Image.open(file))[..., 3][rod] > 127).mean() > 0.8
        else:
            assert file.read_bytes() == before[i]


def test_a_new_camera_is_taken_before_masks_are_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # outlines sampled as finely as a photo's, so the part's points hang together
    monkeypatch.setitem(globals(), "SIZE", 400)
    monkeypatch.setitem(globals(), "FOCAL", 840.0)
    path, meta = _dataset(tmp_path, [], (10.0, 45.0), ROD)
    files = [tmp_path / frame["file_path"] for frame in meta["frames"]]
    poses = [np.array(frame["transform_matrix"]) for frame in meta["frames"]]
    for i in range(0, len(files), 4):  # masks that lost the thin part
        image = np.array(Image.open(files[i]))
        image[..., 3] = _render(poses[i], None) * 255
        Image.fromarray(image).save(files[i])
    wrong = poses[4].copy()
    wrong[:3, 3] += 0.4 * wrong[:3, 0]  # one of them also has a wrong camera
    meta["frames"][4]["transform_matrix"] = wrong.tolist()
    path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(camera_check.camera_place, "propose", lambda *_: {4: poses[4]})

    camera_check.main([str(path), "--mask-repair", "auto"])

    frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
    assert len(frames) == 24
    np.testing.assert_allclose(frames[4]["transform_matrix"], poses[4])
    rod = _render(poses[4], ROD) & ~_render(poses[4], None)
    assert (np.array(Image.open(files[4]))[..., 3][rod] > 127).mean() > 0.8


def _lose_box(tmp_path: Path, meta: dict, frames: range) -> None:
    """Masks that miss the part of the box which sticks out of the ball."""
    for i in frames:
        file = tmp_path / meta["frames"][i]["file_path"]
        image = np.array(Image.open(file))
        image[..., 3] = _render(np.array(meta["frames"][i]["transform_matrix"]), None) * 255
        Image.fromarray(image).save(file)


def test_a_part_that_some_masks_miss_is_no_wrong_camera(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, meta = _dataset(tmp_path, [])
    lost = range(0, 36, 6)
    _lose_box(tmp_path, meta, lost)
    meta["object_bound"] = camera_check.bound_of(meta, tmp_path)
    path.write_text(json.dumps(meta), encoding="utf-8")

    camera_check.main([str(path), "--mask-repair", "auto"])

    assert len(_frames(path)) == 36
    assert not (tmp_path / "images_unrepaired").exists()  # a broad part is not patched
    out = capsys.readouterr().out
    assert "[WARN]: Cameras" not in out
    hint = next(line for line in out.splitlines() if "miss a part" in line)
    named = {int(part[6:11]) for part in hint.split() if part.startswith("frame_")}
    assert named and named <= set(lost)


def test_a_wrong_camera_is_not_excused_by_masks_that_miss_a_part(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, meta = _dataset(tmp_path, [13, 16, 19, 22])
    _lose_box(tmp_path, meta, range(0, 36, 6))
    meta["object_bound"] = camera_check.bound_of(meta, tmp_path)
    path.write_text(json.dumps(meta), encoding="utf-8")

    camera_check.main([str(path)])

    out = capsys.readouterr().out
    assert "[WARN]: Cameras" in out and "miss a part that other photos" not in out


def test_too_many_wrong_cameras_only_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = _dataset(tmp_path, list(range(0, 36, 2)))

    camera_check.main([str(path)])

    assert len(_frames(path)) == 36
    assert "[WARN]: Cameras" in capsys.readouterr().out
