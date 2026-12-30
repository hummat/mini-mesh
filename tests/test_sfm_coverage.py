from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sfm_coverage  # noqa: E402

NAMES = [f"{i:04}.jpg" for i in range(100)]


def test_report_names_the_missing_stretch_of_a_half_placed_capture() -> None:
    warning, advice = sfm_coverage.report(NAMES, set(NAMES[60:]))
    assert "40 of 100 photos (40%)" in warning
    assert "0000.jpg to 0059.jpg (60)" in warning
    assert "--method hloc" in advice


def test_report_is_silent_from_nine_in_ten() -> None:
    assert sfm_coverage.report(NAMES, set(NAMES[10:])) == []
    assert sfm_coverage.report(NAMES, set(NAMES[11:])) != []


def test_report_keeps_the_longest_stretches_in_file_order() -> None:
    placed = set(NAMES) - set(NAMES[1:3]) - set(NAMES[10:30]) - {NAMES[i] for i in range(40, 60, 2)}
    warning = sfm_coverage.report(NAMES, placed)[0]
    assert warning.index("0001.jpg to 0002.jpg") < warning.index("0010.jpg to 0029.jpg")
    assert "7 shorter stretches" in warning
