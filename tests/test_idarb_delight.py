"""Unit tests for the IDArb crops, passes and colour conversions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("idarb_delight", SCRIPTS / "idarb_delight.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


idarb = _load()


def test_passes_span_the_orbit_with_at_most_four_views() -> None:
    groups = idarb.passes(10)
    assert groups == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    assert idarb.passes(4) == [[0, 1, 2, 3]]
    assert sorted(i for g in idarb.passes(17) for i in g) == list(range(17))
    assert max(len(g) for g in idarb.passes(17)) <= 4


def test_crop_box_is_a_square_around_the_mask_with_margin() -> None:
    mask = np.zeros((100, 200), bool)
    mask[20:40, 50:90] = True  # 40 wide, 20 high
    x0, y0, side = idarb.crop_box(mask)
    assert side == 48  # 40 * 1.2
    assert x0 == 46 and y0 == 6  # centred on the mask's box


def test_crop_puts_the_object_on_white() -> None:
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    rgb = np.zeros((40, 40, 3), np.uint8)
    out = idarb.crop(rgb, mask, idarb.crop_box(mask))
    assert out.shape == (3, idarb.SIZE, idarb.SIZE)
    assert out[:, 0, 0].tolist() == [1, 1, 1]
    assert out[:, idarb.SIZE // 2, idarb.SIZE // 2].tolist() == [0, 0, 0]


def test_paste_returns_maps_to_their_box_and_clips_at_the_frame() -> None:
    frame = idarb.paste(np.ones((8, 8), np.float32), (-5, 10, 20), 40, 30)
    assert frame.shape == (40, 30)
    assert frame[10:30, 0:15].min() == 1
    assert frame.sum() == 20 * 15


def test_srgb_round_trip() -> None:
    x = np.linspace(0, 1, 11)
    np.testing.assert_allclose(idarb.linear_to_srgb(idarb.srgb_to_linear(x)), x, atol=1e-9)
