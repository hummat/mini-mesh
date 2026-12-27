"""Tests of scripts/photo_detail.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

for module in ("cv2", "open3d", "scipy", "trimesh", "PIL"):
    pytest.importorskip(module)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import photo_detail  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402


@pytest.mark.parametrize("channels", [1, 6])
def test_a_photo_that_sees_no_texel_of_a_chunk_gives_no_samples(channels: int) -> None:
    image = np.zeros((8, 8, channels), np.float32)
    nothing = np.zeros(0, np.float32)

    assert photo_detail.sample(image, nothing, nothing).shape == (0, channels)


def painted(mesh: trimesh.Trimesh, colour: tuple[int, int, int]) -> trimesh.Trimesh:
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (4, 4), colour)
    )
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)), material=material
    )
    return mesh


def test_the_cap_under_a_cut_figure_keeps_its_own_texture_out_of_it(tmp_path: Path) -> None:
    scene = trimesh.Scene(
        {
            "cap": painted(trimesh.creation.box(), (0, 0, 255)),
            "mesh": painted(trimesh.creation.icosphere(subdivisions=2), (255, 0, 0)),
        }
    )
    path = tmp_path / "cut.glb"
    scene.export(path)

    surface = photo_detail.Surface(path)

    assert tuple(surface.base[0, 0]) == (255, 0, 0)
    assert surface.textured.sum() == 320
