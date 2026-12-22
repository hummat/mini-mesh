"""Tests for dropping false image pairs from a COLMAP database (scripts/pair_prior.py)."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pair_prior", SCRIPTS / "pair_prior.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pair_prior = _load()


def _orbit_camera(azimuth: float, elevation: float, distance: float = 5.0) -> np.ndarray:
    """World-to-camera matrix (OpenCV axes, z up in the world) looking at the origin."""
    a, e = np.radians([azimuth, elevation])
    centre = distance * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    z = -centre / distance
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    rotation = np.stack([x, np.cross(z, x), z])
    return np.column_stack([rotation, -rotation @ centre])


def _database(
    path: Path,
    names: list[str],
    pairs: dict[tuple[int, int], np.ndarray],
    keypoints: list[np.ndarray] | None = None,
) -> None:
    """The tables and columns of COLMAP's schema that pair_prior.py reads; image ids start at 1."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
    db.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    db.execute(
        "CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)"
    )
    db.executemany("INSERT INTO images VALUES (?, ?)", enumerate(names, 1))
    for i, points in enumerate(keypoints or [], 1):
        data = points.astype(np.float32).tobytes()
        db.execute("INSERT INTO keypoints VALUES (?, ?, 2, ?)", (i, len(points), data))
    for (i, j), matches in pairs.items():
        data = matches.astype(np.uint32).tobytes()
        row = (i * 2147483647 + j, len(matches), data)
        db.execute("INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)", row)
    db.commit()
    db.close()


def _pairs(path: Path) -> set[tuple[int, int]]:
    db = sqlite3.connect(path)
    rows = db.execute("SELECT pair_id FROM two_view_geometries").fetchall()
    db.close()
    return {(p // 2147483647, p % 2147483647) for (p,) in rows}


def test_gate_drops_a_quarter_turn_seen_from_high_above(tmp_path: Path) -> None:
    cameras = [_orbit_camera(azimuth, 60) for azimuth in (0, 20, 90)]
    view_angle = np.degrees(np.arccos(cameras[0][2, :3] @ cameras[2][2, :3]))
    assert view_angle < 45, "the viewing directions alone would keep the quarter turn"
    names = ["a.png", "b.png", "c.png"]
    match = np.zeros((1, 2))
    _database(tmp_path / "database.db", names, {(1, 2): match, (1, 3): match, (2, 3): match})
    np.savez(tmp_path / "r.npz", names=names, rotations=np.stack([c[:, :3] for c in cameras]))

    pair_prior.gate(tmp_path / "database.db", tmp_path / "r.npz", 45.0)

    assert _pairs(tmp_path / "database.db") == {(1, 2)}


def test_gate_rejects_an_image_without_a_pose(tmp_path: Path) -> None:
    _database(tmp_path / "database.db", ["a.png", "b.tif"], {(1, 2): np.zeros((1, 2))})
    np.savez(tmp_path / "r.npz", names=["a.png"], rotations=np.eye(3)[None])

    with pytest.raises(SystemExit, match=r"b\.tif"):
        pair_prior.gate(tmp_path / "database.db", tmp_path / "r.npz", 45.0)


def test_consistent_drops_matches_between_repeats_of_the_pattern(tmp_path: Path) -> None:
    pycolmap = pytest.importorskip("pycolmap")
    rng = np.random.default_rng(0)
    points = rng.uniform(-1, 1, (300, 3))
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    repeated = np.concatenate([points, points @ quarter_turn.T])  # the pattern, then its repeat
    cameras = [_orbit_camera(azimuth, 30) for azimuth in (0, 20, 90)]
    model = pycolmap.Reconstruction()
    camera = pycolmap.Camera(
        model="PINHOLE", width=1000, height=1000, params=[1000, 1000, 500, 500], camera_id=1
    )
    model.add_camera(camera)
    keypoints = []
    for i, matrix in enumerate(cameras, 1):
        pose = pycolmap.Rigid3d(matrix)
        model.add_image(
            pycolmap.Image(name=f"{i}.png", camera_id=1, image_id=i, cam_from_world=pose)
        )
        model.register_image(i)
        local = repeated @ matrix[:, :3].T + matrix[:, 3]
        keypoints.append(1000 * local[:, :2] / local[:, 2:] + 500)
    (tmp_path / "sparse").mkdir()
    model.write(str(tmp_path / "sparse"))
    same = np.arange(300)
    true, false = np.column_stack([same, same]), np.column_stack([same, same + 300])
    names = ["1.png", "2.png", "3.png"]
    pairs = {(1, 2): true, (2, 3): true, (1, 3): false}
    _database(tmp_path / "database.db", names, pairs, keypoints)

    pair_prior.consistent(tmp_path / "database.db", tmp_path / "sparse", 5.0)

    assert _pairs(tmp_path / "database.db") == {(1, 2), (2, 3)}
