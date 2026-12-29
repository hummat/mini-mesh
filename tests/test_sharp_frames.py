"""Unit tests for picking the sharpest video frame of each window (scripts/sharp_frames.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sharp_frames", SCRIPTS / "sharp_frames.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sharp_frames = _load()


def _texture(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Blocks of random grey, 4 px each: edges at every scale a frame has."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, (shape[0] // 4, shape[1] // 4))
    return np.kron(blocks, np.ones((4, 4))).astype(np.float32)


def _motion_blur(image: np.ndarray, length: int) -> np.ndarray:
    """Horizontal box blur over LENGTH pixels, as a camera pan leaves it."""
    kernel = np.ones(length) / length
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, image)


def test_each_window_keeps_its_sharp_frame() -> None:
    sharp = _texture((120, 160), seed=0)
    blurred = _motion_blur(sharp, 5)
    # two windows of three frames, each with one sharp frame at a different position
    frames = [blurred, sharp, blurred, blurred, blurred, sharp]

    scores = [sharp_frames.sharpness(f.astype(np.uint8)) for f in frames]

    assert sharp_frames.pick_sharpest(scores, 2) == [1, 5]


def test_smear_tells_a_shaken_frame_from_a_plain_one() -> None:
    crisp = _texture((200, 200), seed=2)
    plain = np.full((200, 200), 80.0)
    plain[:, 100:] = 160.0  # one edge and nothing else: little to score, but sharp
    shaken = _motion_blur(crisp, 9)

    crisp_8, plain_8, shaken_8 = (f.astype(np.uint8) for f in (crisp, plain, shaken))

    assert sharp_frames.smear(crisp_8) < sharp_frames.SMEAR
    assert sharp_frames.smear(plain_8) < sharp_frames.SMEAR
    assert sharp_frames.smear(shaken_8) > sharp_frames.SMEAR


def test_a_dip_is_short_of_both_sides_not_of_a_downward_trend() -> None:
    assert sharp_frames.dips([10, 10, 3, 10, 10]) == {2: 0.3}
    assert sharp_frames.dips([100, 90, 80, 30, 25, 20, 18, 16]) == {}


def test_blurred_picks_drop_down_to_the_floor_and_never_two_in_a_row() -> None:
    keep = sharp_frames.KEEP
    blurred = {4: 0.1, 5: 0.2, 9: 0.3, 20: 0.4}

    assert sharp_frames.choose_dropped(blurred, keep + 10) == {4, 9, 20}
    assert sharp_frames.choose_dropped(blurred, keep + 2) == {4, 9}
    assert sharp_frames.choose_dropped(blurred, keep) == set()


def test_a_blurred_window_is_left_out_and_reported(monkeypatch, capsys) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))  # for its sibling events.py
    rng = np.random.default_rng(5)
    crisp = [rng.integers(0, 256, (60, 80)) for _ in range(40)]
    frames = [np.kron(f, np.ones((4, 4))).astype(np.uint8) for f in crisp]
    frames[7] = _motion_blur(frames[7].astype(np.float32), 25).astype(np.uint8)
    monkeypatch.setattr(sharp_frames, "decode", lambda *_: iter(frames))

    sharp_frames.main(["video.mp4", "--windows", "40"])

    out, err = capsys.readouterr()
    assert [int(i) for i in out.split()] == [i for i in range(40) if i != 7]
    assert "Dropped 1 of the 40" in err


def test_shots_split_at_cuts_only_and_transitions_give_no_frames() -> None:
    change = np.full(300, 4.0)  # a slow orbit at 25 fps
    change[100] = 40.0  # a hard cut
    change[200:206:2] = 50.0  # a glitch: three cuts within a fifth of a second
    pan = np.r_[np.full(50, 4.0), np.linspace(4, 45, 10), np.full(50, 45.0)]

    assert sharp_frames.shot_ranges(change, 25) == [(0, 100), (100, 200), (204, 300)]
    assert sharp_frames.shot_ranges(pan, 25) == [(0, 110)], "a fast pan is no cut"


def test_a_small_sharp_object_outscores_background_noise() -> None:
    """The object covers a tenth of the scored centre; the rest is defocused background whose
    sensor noise changes between frames, as in dim light. The frame with the sharp object wins
    over one with a slightly shaken object and noisier background (which a mean over all pixels
    would prefer)."""
    shape = (200, 200)
    rng = np.random.default_rng(3)
    obj = _texture(shape, seed=1)
    centre = np.zeros(shape, bool)
    centre[80:120, 80:120] = True
    background = np.full(shape, 128.0)

    def frame(obj_blur: int, noise: float) -> np.ndarray:
        image = np.where(centre, _motion_blur(obj, obj_blur), background)
        return np.clip(image + rng.normal(0, noise, shape), 0, 255).astype(np.uint8)

    scores = [sharp_frames.sharpness(f) for f in (frame(3, 12.0), frame(1, 2.0))]

    assert sharp_frames.pick_sharpest(scores, 1) == [1]
