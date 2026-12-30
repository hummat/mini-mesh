"""Scenario test for the data preview's frame flags (scripts/prep_viewer.py)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from mini_mesh_viewer.protocol import PrepScene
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


def test_thumbnails_of_cropped_frames_show_the_frames_own_pixels(tmp_path: Path) -> None:
    """A frame cut out off centre of its photo, the object red on blue: the photo is green there."""
    (tmp_path / "images").mkdir()
    (tmp_path / "images_orig").mkdir()
    frame = Image.new("RGBA", (40, 40), (0, 0, 255, 0))
    frame.paste((255, 0, 0, 255), (10, 10, 30, 30))
    frame.save(tmp_path / "images" / "frame_00001.png")
    Image.new("RGB", (200, 120), (0, 255, 0)).save(tmp_path / "images_orig" / "a.png")
    meta = {
        "w": 40,
        "h": 40,
        "fl_x": 40,
        "fl_y": 40,
        "cx": 20,
        "cy": 20,
        "fg_mask_from_alpha": True,
        "frames": [{"file_path": "images/frame_00001.png", "transform_matrix": np.eye(4).tolist()}],
    }
    (tmp_path / "transforms.json").write_text(json.dumps(meta))

    thumb = prep_viewer.build(tmp_path / "transforms.json")["frames"][0]["thumb"]

    pixels = np.asarray(Image.open(io.BytesIO(thumb)).convert("RGB"))
    middle = pixels[pixels.shape[0] // 2, pixels.shape[1] // 2].astype(int)
    assert middle[0] > 200 and middle[1] < 60


# Input image numbers; the 4th camera looks along -y, so it sees the box's +x half drop away.
DROPS_PART, UNPOSED, EMPTY = 4, 7, 12


@pytest.mark.slow
def test_flags_the_bad_frames_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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
    flags = {r["name"]: r["flags"] for r in data["frames"]}
    assert len(flags) == len(views)
    assert flags[f"frame_{UNPOSED:05d}"] == ["unposed"]
    assert flags[f"frame_{DROPS_PART:05d}"] == ["hull"]
    assert flags[f"frame_{EMPTY:05d}"] == ["empty"]
    assert [r["flags"] for r in data["frames"][3:]] == [[]] * (len(views) - 3)

    # The picture shows every photo that has a file, without the viewer's folder.
    prep_viewer.main([str(path), "--picture", str(tmp_path / "prep.jpg")])
    assert f"1 of {len(views)} photos have no camera" in capsys.readouterr().out
    with Image.open(tmp_path / "prep.jpg") as page:
        rows = page.height - prep_viewer.MAP
        assert page.width == prep_viewer.COLUMNS * prep_viewer.THUMB
        assert rows > 0 and rows % -(-len(views) // prep_viewer.COLUMNS) == 0
    assert not (tmp_path / "prep").exists()

    # The viewer's files carry the same frames, points and thumbnails.
    prep_viewer.write_dir(data, tmp_path / "prep")
    scene = PrepScene.model_validate_json((tmp_path / "prep" / "prep.json").read_bytes())
    assert [f.name for f in scene.frames] == [r["name"] for r in data["frames"]]
    assert scene.warnings == data["warnings"] and scene.points is not None
    points_file = tmp_path / "prep" / scene.points.name
    shown = np.fromfile(points_file, "<f4").reshape(scene.points.shape)
    np.testing.assert_allclose(shown, sample, atol=1e-4)
    for frame in scene.frames:
        assert frame.thumb is not None
        with Image.open(tmp_path / "prep" / frame.thumb) as thumb:
            assert max(thumb.size) <= prep_viewer.THUMB
