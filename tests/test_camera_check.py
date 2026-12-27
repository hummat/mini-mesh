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

SIZE, FOCAL, DISTANCE = 200, 420.0, 4.0
# an off-centre ball and box, so a wrong camera shows
BALL = (np.array([0.0, 0.0, -0.2]), 0.45)
BOX = (np.array([0.25, -0.15, 0.0]), np.array([0.55, 0.15, 0.7]))


def _look(azimuth: float, elevation: float) -> np.ndarray:
    a, e = np.radians(azimuth), np.radians(elevation)
    back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0, 1], back)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(back, right), back], 1)
    pose[:3, 3] = DISTANCE * back
    return pose


def _render(pose: np.ndarray, box: bool = True) -> np.ndarray:
    v, u = np.mgrid[:SIZE, :SIZE] + 0.5
    ray = np.stack([(u - SIZE / 2) / FOCAL, -(v - SIZE / 2) / FOCAL, -np.ones_like(u)], -1)
    ray = ray @ pose[:3, :3].T
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    origin = pose[:3, 3]
    offset = origin - BALL[0]
    along = ray @ offset
    ball = along**2 - (offset @ offset - BALL[1] ** 2) >= 0
    with np.errstate(divide="ignore"):
        a, b = (BOX[0] - origin) / ray, (BOX[1] - origin) / ray
    cube = np.minimum(a, b).max(-1) <= np.maximum(a, b).min(-1)
    return ball | cube if box else ball


def _dataset(tmp_path: Path, wrong: list[int]) -> tuple[Path, dict]:
    """Three rings of 12 photos; the cameras of the frames in WRONG claim another place."""
    (tmp_path / "images").mkdir()
    frames = []
    places = [(i * 30.0, elevation) for elevation in (10.0, 45.0, 70.0) for i in range(12)]
    for index, (azimuth, elevation) in enumerate(places):
        mask = _render(_look(azimuth, elevation))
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


def test_wrong_cameras_are_left_out_and_still_on_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wrong = [13, 16, 19, 22]
    path, _ = _dataset(tmp_path, wrong)

    camera_check.main([str(path)])

    assert _frames(path) == [f"images/frame_{i:05d}.png" for i in range(36) if i not in wrong]
    assert len(_frames(tmp_path / "transforms.all.json")) == 36
    assert "left out 4 of 36 photos" in capsys.readouterr().out


def test_masks_that_lost_a_part_are_named_with_a_picture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, meta = _dataset(tmp_path, [])
    lost = list(range(0, 36, 2))
    for i in lost:  # keep the ball only where the box does not stick out of it
        file = tmp_path / meta["frames"][i]["file_path"]
        pose = np.array(meta["frames"][i]["transform_matrix"])
        image = np.array(Image.open(file))
        image[..., 3] = _render(pose, box=False) * 255
        Image.fromarray(image).save(file)

    camera_check.main([str(path)])

    hint = next(line for line in capsys.readouterr().out.splitlines() if "Masks:" in line)
    named = {int(part[6:11]) for part in hint.split() if part.startswith("frame_")}
    assert named and named <= set(lost)
    assert (tmp_path / "camera_check.jpg").is_file()


def test_too_many_wrong_cameras_only_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = _dataset(tmp_path, list(range(0, 36, 2)))

    camera_check.main([str(path)])

    assert len(_frames(path)) == 36
    assert "[WARN]: Cameras" in capsys.readouterr().out
