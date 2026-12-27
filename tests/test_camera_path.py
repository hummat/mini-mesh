"""Unit tests for scripts/camera_path.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "camera_path.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("camera_path", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


camera_path = _load()


def test_splat_cameras_land_in_the_trained_frame(tmp_path: Path) -> None:
    """transforms.json holds poses after applied_transform; the run's transform starts before it."""
    run = tmp_path / "train" / "scene" / "splatfacto" / "run"
    run.mkdir(parents=True)
    applied = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
    orient = np.array([[0, -1, 0, 0.5], [1, 0, 0, 0], [0, 0, 1, -0.25], [0, 0, 0, 1]], dtype=float)
    poses = [np.eye(4), np.eye(4)]
    poses[0][:3, 3] = (1, 2, 3)
    poses[1][:3, 3] = (4, 5, 6)
    names = ("images/b.png", "images/a.png")
    (tmp_path / "transforms.json").write_text(
        json.dumps(
            {
                "w": 400,
                "h": 200,
                "fl_y": 100.0,
                "applied_transform": applied[:3].tolist(),
                "frames": [
                    {"file_path": n, "transform_matrix": p.tolist()}
                    for n, p in zip(names, poses, strict=True)
                ],
            }
        ),
        encoding="utf-8",
    )
    (run / "dataparser_transforms.json").write_text(
        json.dumps({"transform": (orient @ applied)[:3].tolist(), "scale": 0.1}), encoding="utf-8"
    )

    camera_path.main([str(run), "--fps", "4"])

    path = json.loads((run / "camera_path.json").read_text(encoding="utf-8"))
    assert (path["render_width"], path["render_height"], path["seconds"]) == (400, 200, 0.5)
    first, second = (np.reshape(c["camera_to_world"], (4, 4)) for c in path["camera_path"])
    np.testing.assert_allclose(first[:3, 3], (-0.45, 0.4, 0.575), atol=1e-9)  # a.png
    np.testing.assert_allclose(second[:3, 3], (-0.15, 0.1, 0.275), atol=1e-9)
    np.testing.assert_allclose(first[:3, :3], orient[:3, :3], atol=1e-9)
    assert path["camera_path"][0]["fov"] == pytest.approx(90)


def test_sdf_cameras_come_from_the_mesh_frame(tmp_path: Path) -> None:
    c2w = [[1, 0, 0, 0.1], [0, 1, 0, 0.2], [0, 0, 1, 0.3]]
    frame = {"image": "/data/images/a.png", "c2w": c2w, "w": 30, "h": 40, "fy": 20.0}
    (tmp_path / "mesh_frame.json").write_text(json.dumps({"frames": [frame]}), encoding="utf-8")
    output = tmp_path / "path.json"
    camera_path.main([str(tmp_path), "-o", str(output)])
    camera = json.loads(output.read_text(encoding="utf-8"))["camera_path"][0]
    assert camera["camera_to_world"] == [*c2w[0], *c2w[1], *c2w[2], 0, 0, 0, 1]
    assert camera["fov"] == pytest.approx(90)


def test_a_video_path_moves_smoothly_between_the_photos_and_is_shrunk() -> None:
    """Halfway between two cameras turned 90 degrees apart is a rotation turned 45."""
    turned = [[0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 1, 0]]
    cameras = [
        {"name": "a", "c2w": np.eye(4)[:3].tolist(), "w": 3000, "h": 1500, "fy": 1000.0},
        {"name": "b", "c2w": turned, "w": 3000, "h": 1500, "fy": 1000.0},
    ]
    path = camera_path.camera_path(cameras, 24.0, frames=3, max_size=1000)
    assert (path["render_width"], path["render_height"]) == (1000, 500)
    middle = np.reshape(path["camera_path"][1]["camera_to_world"], (4, 4))
    half = np.sqrt(0.5)
    np.testing.assert_allclose(middle[:2, :2], [[half, -half], [half, half]], atol=1e-9)
    assert middle[0, 3] == pytest.approx(1.0)


def test_a_run_without_cameras_says_what_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        camera_path.main([str(tmp_path)])
    assert "mesh_frame.json" in capsys.readouterr().err
    (tmp_path / "dataparser_transforms.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        camera_path.main([str(tmp_path), "--data", str(tmp_path)])
    assert "--data" in capsys.readouterr().err
