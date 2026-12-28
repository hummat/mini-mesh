#!/usr/bin/env python3
"""After a training, say that its surface stayed soft: soft_surface.py RUN TRANSFORMS

The trainer warns about this at step 2000, in the middle of a long log and with advice for its own
scripts. This repeats its rule (neus-grid, limits from sdfstudio's neus.py) from what the run left
behind: the sharpness `s_val` in the TensorBoard events. Silent for unmasked data, with a normal
prior, and when the run has no events (another --vis).
"""

from __future__ import annotations

import importlib.util
import re
import struct
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events  # noqa: E402

TAG = b"Train Metrics Dict/s_val"
# The app's own words for the finished result: no flags, no numbers, the app's labels.
APP = (
    "The surface stayed soft in training, so parts of the model may be torn or dented. "
    "Run again with changes, with Normal prior set to marigold."
)


def limits() -> dict[str, float]:
    """The trainer's own SHARPNESS_STEP, FOG (below it the surface never forms) and WEAK (below it
    the surface stays soft). Read from its source, since importing it takes seconds."""
    spec = importlib.util.find_spec("sdfstudio")
    if spec is None or spec.origin is None:
        return {}
    source = Path(spec.origin).with_name("models") / "neus.py"
    text = source.read_text(encoding="utf-8") if source.is_file() else ""
    found = re.findall(r"^(SHARPNESS_STEP|FOG|WEAK) = ([\d.]+)$", text, re.MULTILINE)
    return {name: float(value) for name, value in found}


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 127) << shift
        at, shift = at + 1, shift + 7
        if byte < 128:
            return value, at


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """The (number, value) pairs of a protobuf message."""
    at = 0
    while at < len(data):
        key, at = _varint(data, at)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _varint(data, at)
        else:
            if wire == 2:
                size, at = _varint(data, at)
            else:
                size = 8 if wire == 1 else 4
            value, at = data[at : at + size], at + size
        yield number, value


def sharpness(events: Path, at_step: float) -> float | None:
    """`s_val` at AT_STEP, from a TensorBoard events file: records of a length, its checksum, an
    Event message and another checksum. Scalars are small, so images are skipped unread."""
    with events.open("rb") as file:
        while len(header := file.read(12)) == 12:
            size = struct.unpack("<Q", header[:8])[0]
            if size > 200:
                file.seek(size + 4, 1)
                continue
            record = file.read(size + 4)[:size]
            if len(record) < size:
                break
            event = dict(_fields(record))
            step = event.get(2, 0)
            if isinstance(step, int) and step > at_step:
                break
            summary = event.get(5)
            if step != at_step or not isinstance(summary, bytes):
                continue
            for _, value in _fields(summary):
                entry = dict(_fields(value)) if isinstance(value, bytes) else {}
                if entry.get(1) == TAG and isinstance(number := entry.get(2), bytes):
                    return struct.unpack("<f", number)[0]
    return None


def _setting(config: str, name: str) -> str:
    found = re.search(rf"^\s*{name}: (\S+)", config, re.MULTILINE)
    return found[1] if found else ""


def advice(run: Path, transforms: Path) -> str | None:
    config = (run / "config.yml").read_text(encoding="utf-8")
    masked = re.search(r'"fg_mask_from_alpha": *true', transforms.read_text(encoding="utf-8"))
    if (
        not masked
        or float(_setting(config, "mono_normal_loss_mult") or 0) > 0
        or _setting(config, "use_grid_feature") != "true"
        or not 0 < int(_setting(config, "anneal_end") or 0) <= 5000
    ):
        return None
    limit = limits()
    if len(limit) < 3:  # a fork without the warning
        return None
    step, weak = limit["SHARPNESS_STEP"], limit["WEAK"]
    # A resumed run has several files; the newest that reached the step counts.
    files = sorted(run.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    value = next((v for f in files if (v := sharpness(f, step)) is not None), None)
    if value is None or value >= weak:
        return None
    if value < limit["FOG"]:
        outlook = "was still a soft fog", "the mesh is probably unusable"
    else:
        outlook = "stayed soft", "parts of the mesh may be torn or dented"
    return (
        f"[WARN]: The surface {outlook[0]} at step {step:.0f} of training (s_val {value:.0f}, "
        f"usually above {weak:.0f}), so {outlook[1]}. Normals read from the photos help most: add "
        "train --normal-prior marigold --overwrite to the command (in the app: Normal prior; moge3 "
        "is the non-commercial alternative). --overwrite replaces this run."
    )


if __name__ == "__main__":
    if message := advice(Path(sys.argv[1]), Path(sys.argv[2])):
        print(message)
        events.emit("notice", text=APP)
