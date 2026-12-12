"""LDraw flattener of scripts/ldraw_gt.py.

A wrong transform order or label path would still write a plausible mesh, and only a poor
registration much later would show it, so this checks one placed part against hand-computed
coordinates.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np


def _load_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "ldraw_gt.py"
    spec = importlib.util.spec_from_file_location("ldraw_gt", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ldraw_gt = _load_module()

# The main model has one triangle of its own and places the submodel Arm.ldr 10 LDU along x. The
# arm places a unit square part, turned 90 degrees about y, 5 LDU up (LDraw's y points down), and
# also through its own submodel hand.ldr, shifted by 2 LDU along z.
MPD = """\
0 FILE main.ldr
3 16 0 0 0 1 0 0 0 1 0
1 16 10 0 0 1 0 0 0 1 0 0 0 1 Arm.ldr
0 FILE arm.ldr
1 16 0 -5 0 0 0 1 0 1 0 -1 0 0 square.dat
1 16 0 0 2 1 0 0 0 1 0 0 0 1 hand.ldr
0 FILE hand.ldr
1 16 0 0 0 1 0 0 0 1 0 0 0 1 square.dat
0 FILE square.dat
4 16 0 0 0 1 0 0 1 1 0 0 1 0
"""


def _faces_by_label(tmp_path: Path) -> dict[str, set[frozenset]]:
    model = tmp_path / "model.mpd"
    model.write_text(MPD)
    verts, faces, labels, names, missing = ldraw_gt.ldraw_mesh(model, {})
    assert not missing
    out: dict[str, set[frozenset]] = {}
    for f, k in zip(faces, labels, strict=True):
        tri = frozenset(tuple(np.round(verts[i], 4).tolist()) for i in f)
        out.setdefault(names[k], set()).add(tri)
    return out


def test_submodels_are_placed_in_mm_and_labelled_by_path(tmp_path: Path) -> None:
    got = _faces_by_label(tmp_path)

    assert set(got) == {"", "/arm.ldr", "/arm.ldr/hand.ldr"}
    assert got[""] == {frozenset({(0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (0.0, 0.4, 0.0)})}
    # Square corners (x, y, 0) -> arm (0, y - 5, -x) -> main (10, y - 5, -x), times 0.4 mm.
    arm = [(4.0, -2.0, 0.0), (4.0, -2.0, -0.4), (4.0, -1.6, -0.4), (4.0, -1.6, 0.0)]
    assert got["/arm.ldr"] == {frozenset(arm[:3]), frozenset([arm[0], *arm[2:]])}
    # Square corners (x, y, 0) -> hand (x, y, 2) via the arm -> main (10 + x, y, 2), in mm.
    hand = [(4.0, 0.0, 0.8), (4.4, 0.0, 0.8), (4.4, 0.4, 0.8), (4.0, 0.4, 0.8)]
    assert got["/arm.ldr/hand.ldr"] == {frozenset(hand[:3]), frozenset([hand[0], *hand[2:]])}
