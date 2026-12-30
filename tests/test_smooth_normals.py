"""smooth_normals.py: shallow patches flow together, real edges stay."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from smooth_normals import smoothed  # noqa: E402


def _arc(angles: np.ndarray, across: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A strip of flat patches at ANGLES (degrees, steepness of each), ACROSS triangles pairs wide:
    points, faces and the patch of each column of points."""
    slopes = np.repeat(np.radians(angles), across)
    x = np.concatenate([[0], np.cumsum(np.cos(slopes))])
    z = np.concatenate([[0], np.cumsum(np.sin(slopes))])
    rows = 9
    points = np.stack(
        [np.tile(x, rows), np.repeat(np.arange(rows), len(x)), np.tile(z, rows)], 1
    ).astype(np.float32)
    cell = np.arange(len(x) - 1) + len(x) * np.arange(rows - 1)[:, None]
    a = cell.ravel()
    b, c, d = a + 1, a + len(x), a + len(x) + 1
    return points, np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)]), slopes


def _steepness(points: np.ndarray, faces: np.ndarray, columns: int) -> np.ndarray:
    middle = smoothed(points, faces)[4 * columns : 5 * columns]
    return np.degrees(np.arctan2(-middle[:, 0], middle[:, 2]))


def test_patches_of_a_round_part_flow_together_and_an_edge_stays() -> None:
    points, faces, slopes = _arc(np.arange(0, 60, 8))
    steps = np.abs(np.diff(_steepness(points, faces, len(slopes) + 1)))
    assert steps.max() < 2, "8 degrees between two patches still show as an edge"

    points, faces, slopes = _arc(np.array([0, 70]))
    turned = _steepness(points, faces, len(slopes) + 1)
    assert abs(turned[9]) < 3 and abs(turned[15] - 70) < 3, "a real edge was rounded off"
