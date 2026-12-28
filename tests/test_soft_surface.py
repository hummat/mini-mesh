"""Tests for scripts/soft_surface.py: advice for a surface that stayed soft or came apart."""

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


def write_events(run: Path, s_vals: dict[int, float]) -> None:
    records = [_record(step, "Train Metrics Dict/s_val", value) for step, value in s_vals.items()]
    large = struct.pack("<Q", 1000) + bytes(1008)  # an image, skipped
    (run / "events.out.tfevents.1.host").write_bytes(large + b"".join(records))


@pytest.mark.parametrize(
    ("s_val", "last", "prior", "says"),
    [
        (148.0, 195.0, 0.0, "stayed soft at step 2000"),
        (40.0, 304.0, 0.0, "was still a soft fog at step 2000"),
        (148.0, 195.0, 0.05, ""),
        (94.0, 123.0, 0.05, ""),
        (337.0, 561.0, 0.0, ""),
        (2710.0, 715.0, 0.05, ""),
        (1268.0, 11.0, 0.0, "came apart during training (s_val 11 at the last step"),
        (1268.0, 11.0, 0.05, "came apart during training (s_val 11 at the last step"),
        (5.0, 6.7, 0.0, "never formed in training (s_val 7 at the last step"),
        (5.0, 6.7, 0.05, "never formed in training (s_val 7 at the last step"),
    ],
)
def test_advice_for_a_surface_that_is_soft_or_gone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    s_val: float,
    last: float,
    prior: float,
    says: str,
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
    # Every surface starts soft, so a run that ended before step 2000 says nothing.
    write_events(tmp_path, {1990: 20.0})
    assert soft_surface.advice(tmp_path, transforms) is None
    write_events(tmp_path, {1990: 20.0, 2000: s_val, 2010: s_val, 9990: last})

    lines = soft_surface.advice(tmp_path, transforms) or ("", "")

    assert says in lines[0] and bool(lines[0]) is bool(says) is bool(lines[1])
    if says:
        assert ("--normal-prior marigold --overwrite" in lines[0]) is (prior == 0)
        assert ("marigold" in lines[1]) is (prior == 0)
