"""Tests for scripts/soft_surface.py: advice for a soft surface, unless the run has a prior."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import soft_surface  # noqa: E402


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])


def _bytes(number: int, data: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _record(step: int, tag: str, value: float) -> bytes:
    """One scalar as TensorBoard writes it; the reader checks no checksums."""
    scalar = _bytes(1, tag.encode()) + _varint(2 << 3 | 5) + struct.pack("<f", value)
    event = _varint(2 << 3) + _varint(step) + _bytes(5, _bytes(1, scalar))
    return struct.pack("<Q", len(event)) + bytes(4) + event + bytes(4)


@pytest.mark.parametrize(
    ("s_val", "prior", "advised"),
    [(148.0, 0.0, True), (40.0, 0.0, True), (148.0, 0.05, False), (337.0, 0.0, False)],
)
def test_advice_only_for_a_soft_surface_without_a_prior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, s_val: float, prior: float, advised: bool
) -> None:
    models = tmp_path / "fork" / "sdfstudio" / "models"
    models.mkdir(parents=True)
    (models.parent / "__init__.py").touch()
    (models / "neus.py").write_text("SHARPNESS_STEP = 2000\nFOG = 100.0\nWEAK = 200.0\n")
    monkeypatch.syspath_prepend(tmp_path / "fork")
    (tmp_path / "config.yml").write_text(
        f"    anneal_end: 5000\n    mono_normal_loss_mult: {prior}\n      use_grid_feature: true\n"
    )
    transforms = tmp_path / "transforms.json"
    transforms.write_text('{"fg_mask_from_alpha": true}')
    records = [_record(step, "Train Metrics Dict/s_val", s_val) for step in (1990, 2000, 2010)]
    large = struct.pack("<Q", 1000) + bytes(1008)  # an image, skipped
    (tmp_path / "events.out.tfevents.1.host").write_bytes(large + b"".join(records))

    message = soft_surface.advice(tmp_path, transforms)

    assert (message is not None) is advised
    if message:
        assert "--normal-prior marigold --overwrite" in message
