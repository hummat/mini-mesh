"""Scenario tests for the mask repair on a clipped white backdrop (scripts/white_backdrop.py)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from tests.test_object_bound import _load

white_backdrop = _load("white_backdrop")

# rows and columns of a figure, the base it stands on and a blob that is not part of it
FIGURE = (slice(200, 560), slice(340, 460))
BASE = (slice(560, 620), slice(280, 520))
APART = (slice(100, 160), slice(80, 160))


def _photo(backdrop: int) -> Image.Image:
    rgb = np.full((800, 800, 3), backdrop, np.uint8)
    for piece in (FIGURE, BASE, APART):
        rgb[piece] = (110, 90, 60)
    return Image.fromarray(rgb)


def _mask_without_base() -> Image.Image:
    mask = np.zeros((800, 800), np.uint8)
    mask[FIGURE] = 255
    return Image.fromarray(mask)


def test_white_backdrop_gives_the_dropped_base_back() -> None:
    """The base the model left out joins the mask; the backdrop and a blob apart do not."""
    pieces = white_backdrop.dropped_pieces(_photo(254), _mask_without_base())

    assert pieces is not None
    assert pieces[BASE].mean() > 0.99
    assert not pieces[APART].any()
    assert not pieces[640:].any() and not pieces[:, :270].any()


def test_grey_desk_photo_keeps_its_mask() -> None:
    """A backdrop that is not clipped white says nothing certain about the object."""
    assert white_backdrop.dropped_pieces(_photo(205), _mask_without_base()) is None
