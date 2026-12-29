"""Which images `sfm` gives a camera of their own, from the frames' names (scripts/shots.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "shots.py"
CUT = ["s01_0001.jpg", "s01_0002.jpg", "s02_0001.jpg"]
SCENE = ["0001_a_b_0001.jpg", "0001_a_b_0002.jpg", "0002_c_0001.jpg"]
CUT_SCENE = ["0001_a_s01_0001.jpg", "0001_a_s02_0001.jpg", "0002_b_s01_0001.jpg"]


def _cameras(tmp_path: Path, names: list[str], cameras: str) -> tuple[int, list[list[str]]]:
    images, lists = tmp_path / "images", tmp_path / "lists"
    images.mkdir()
    for name in names:
        (images / name).touch()
    command = [sys.executable, str(SCRIPT), str(images), str(lists), "--cameras", cameras]
    status = subprocess.run(command, capture_output=True, check=False).returncode
    found = sorted(lists.iterdir()) if lists.is_dir() else []
    return status, [path.read_text(encoding="utf-8").split() for path in found]


@pytest.mark.parametrize(
    ("names", "cameras", "expected"),
    [
        (CUT, "auto", [CUT[:2], CUT[2:]]),
        (CUT_SCENE, "auto", [[name] for name in CUT_SCENE]),
        (SCENE, "auto", []),  # videos of one scene share a camera unless asked
        (SCENE, "per-shot", [SCENE[:2], SCENE[2:]]),
        (["0001.jpg", "0002.jpg"], "auto", []),
        (["01-02.jpg", "IMG_20260101_1200.jpg", "IMG_20260102_1200.jpg"], "auto", []),
        (CUT[:2], "per-shot", []),  # one shot is one camera
    ],
)
def test_images_per_camera(
    tmp_path: Path, names: list[str], cameras: str, expected: list[list[str]]
) -> None:
    assert _cameras(tmp_path, names, cameras) == (0, expected)


def test_per_shot_cameras_need_names_that_tell_the_shot(tmp_path: Path) -> None:
    assert _cameras(tmp_path, ["0001.jpg", "0002.jpg"], "per-shot") == (1, [])
