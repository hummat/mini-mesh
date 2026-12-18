"""Unit test for how SAM 3 masking adds the parts an object holds."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sam3_masks", SCRIPTS / "sam3_masks.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sam3 = _load()


def test_only_parts_touching_the_object_are_kept() -> None:
    shape = (200, 400)  # reach is 1% of the long side: 4 px
    obj = np.zeros(shape, bool)
    obj[100:180, 150:200] = True
    held = np.zeros(shape, bool)  # a staff from the hand upwards
    held[20:100, 195:198] = True
    spread = np.zeros(shape, bool)  # where the staff's track spread onto a window blind
    spread[5:40, 20:80] = True
    gap = np.zeros(shape, bool)  # a sword blade 3 px clear of the figure (thin, antialiased edges)
    gap[120:124, 203:260] = True
    away = np.zeros(shape, bool)  # a weapon lying elsewhere in the scene
    away[150:154, 300:380] = True

    mask, kept = sam3.with_held_parts(obj, [held | spread, gap, away])

    assert kept == 2
    assert np.array_equal(mask, obj | held | gap), "the touching and near parts join the object"
    assert not (mask & away).any(), "a part that never comes near the object stays out"
    assert not (mask & spread).any(), "a part's piece away from the object stays out"
