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
