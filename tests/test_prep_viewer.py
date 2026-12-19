"""Scenario test for the data preview's frame flags (scripts/prep_viewer.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from tests.test_object_bound import (
    BOX_CENTRE,
    DISTORTION,
    F,
    H,
    W,
    _load,
    _look_at,
    _render,
    _surface,
)

prep_viewer = _load("prep_viewer")

# Input image numbers; the 4th camera looks along -y, so it sees the box's +x half drop away.
DROPS_PART, UNPOSED, EMPTY = 4, 7, 12


def test_flags_the_bad_frames_first(tmp_path: Path) -> None:
    points = _surface()
    (tmp_path / "images").mkdir()
    frames = []
    views = [(a, e) for e in (-0.4, 0.5) for a in np.linspace(0, 2 * np.pi, 12, False)]
    for i, (azimuth, elevation) in enumerate(views, start=1):
        eye = 3.0 * np.array(
            [
                np.cos(azimuth) * np.cos(elevation),
                np.sin(azimuth) * np.cos(elevation),
                np.sin(elevation),
            ]
        )
        c2w = _look_at(eye)
        seen = points[points[:, 0] < BOX_CENTRE[0]] if i == DROPS_PART else points
        rgba = np.full((H, W, 4), 90, np.uint8)
        rgba[..., 3] = 0 if i == EMPTY else 255 * _render(seen, c2w)
        name = f"images/frame_{i:05d}.png"
        Image.fromarray(rgba).save(tmp_path / name, compress_level=1)
        if i != UNPOSED:
            frames.append({"file_path": name, "transform_matrix": c2w.tolist()})
    sample = points[:: len(points) // 500]
    ply = ["ply", "format ascii 1.0", f"element vertex {len(sample)}"]
    ply += [f"property float {k}" for k in "xyz"] + ["end_header"]
    ply += [" ".join(f"{v:.5f}" for v in p) for p in sample]
    (tmp_path / "sparse_pc.ply").write_text("\n".join(ply) + "\n")
    path = tmp_path / "transforms.json"
    meta = {
        "w": W,
        "h": H,
        "fl_x": F,
        "fl_y": F,
        "cx": W / 2,
        "cy": H / 2,
        **DISTORTION,
        "frames": frames,
        "ply_file_path": "sparse_pc.ply",
        "fg_mask_from_alpha": True,
    }
    path.write_text(json.dumps(meta))

    data = prep_viewer.build(path)
    prep_viewer.write(data, tmp_path / "prep.html")

    flags = {r["name"]: r["flags"] for r in data["frames"]}
    assert len(flags) == len(views)
    assert flags[f"frame_{UNPOSED:05d}"] == ["unposed"]
    assert flags[f"frame_{DROPS_PART:05d}"] == ["hull"]
    assert flags[f"frame_{EMPTY:05d}"] == ["empty"]
    assert [r["flags"] for r in data["frames"][3:]] == [[]] * (len(views) - 3)
    assert len(data["points"]) == 3 * len(sample)
