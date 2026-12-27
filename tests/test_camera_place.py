"""Tests for scripts/camera_place.py: wrong turntable cameras are found again from their matches."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("scipy")
import camera_place  # noqa: E402
import sfm_fallback  # noqa: E402
from pair_prior import MAX_IMAGE_ID  # noqa: E402

FOCAL, STEPS = 6000.0, 12
ELEVATIONS = (5.0, 35.0, 65.0)


def _capture(root: Path) -> tuple[dict, np.ndarray]:
    """Database and sparse camera of three rings of 12 photos of a point cloud, and the META with
    their true poses."""
    names = [f"{ring + 1:02d}-{step + 1:02d}.jpg" for ring in range(3) for step in range(STEPS)]
    layout = sfm_fallback.ring_layout(names)
    assert layout is not None
    frames = np.array([layout.frames[name] for name in names])
    params = np.r_[np.log(FOCAL), 0.0, np.radians(ELEVATIONS), np.zeros(9)]
    rotations, centres = sfm_fallback.ring_cameras(params, layout, frames, 1)
    rng = np.random.default_rng(1)
    cloud = rng.uniform(-0.05, 0.05, (300, 3))
    # each point is seen from a run of five neighbouring steps, in every ring
    seen = (frames[None, :, 1] - rng.integers(0, STEPS, len(cloud))[:, None]) % STEPS < 5
    poses = np.tile(np.eye(4), (len(names), 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = rotations, centres

    db = sqlite3.connect(root / "database.db")
    db.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    db.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    db.execute(
        "CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)"
    )
    tracks = []
    for i, name in enumerate(names):
        points = np.flatnonzero(seen[:, i])
        xy, _ = camera_place.reproject(poses[i], cloud[points])
        uv = (FOCAL * xy + 400 + rng.normal(0, 0.3, xy.shape)).astype(np.float32)
        db.execute("INSERT INTO images VALUES (?, ?)", (i + 1, name))
        db.execute("INSERT INTO keypoints VALUES (?, ?, 2, ?)", (i + 1, len(uv), uv.tobytes()))
        tracks.append(points)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            _, first, second = np.intersect1d(tracks[a], tracks[b], return_indices=True)
            matches = np.stack([first, second], 1).astype(np.uint32)
            pair = (a + 1) * MAX_IMAGE_ID + b + 1
            db.execute(
                "INSERT INTO two_view_geometries VALUES (?, ?, 2, ?)",
                (pair, len(matches), matches.tobytes()),
            )
    db.commit()
    db.close()
    sparse = root / "sparse"
    sparse.mkdir()
    (sparse / "cameras.txt").write_text(f"1 PINHOLE 800 800 {FOCAL} {FOCAL} 400 400\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 01-01.jpg\n\n")
    (sparse / "points3D.txt").write_text("")
    matrices = poses @ camera_place.FLIP
    meta = {
        "frames": [
            {"colmap_im_id": i + 1, "transform_matrix": matrix.tolist()}
            for i, matrix in enumerate(matrices)
        ]
    }
    return meta, matrices


def test_a_lost_sector_and_a_lost_ring_are_placed_where_they_were(tmp_path: Path) -> None:
    meta, truth = _capture(tmp_path)
    lost = [i for i in range(36) if i % STEPS < 3 or i >= 2 * STEPS]
    for i in lost:
        meta["frames"][i]["transform_matrix"] = np.eye(4).tolist()

    placed = camera_place.propose(meta, tmp_path, lost)

    assert sorted(placed) == lost
    for i, matrix in placed.items():
        turn = matrix[:3, :3] @ truth[i, :3, :3].T
        assert np.degrees(np.arccos(min(1.0, (np.trace(turn) - 1) / 2))) < 0.5
        assert np.linalg.norm(matrix[:3, 3] - truth[i, :3, 3]) < 0.01  # at distance 1
