#!/usr/bin/env python3
"""After a training, say that its surface stayed soft or came apart: soft_surface.py RUN TRANSFORMS

Prints one line for the log and one in the app's words, or nothing. The trainer warns about a soft
surface at step 2000, in the middle of a long log and with advice for its own scripts, and not about
one that comes apart later. This applies its limits (neus-grid, in sdfstudio's neus.py) to what the
run left behind: the sharpness `s_val` in the TensorBoard events. Silent for unmasked data and when
the run has no events (another --vis); a normal prior silences only the advice to add one.
"""

from __future__ import annotations

import importlib.util
import re
import struct
import sys
from collections.abc import Iterator
from pathlib import Path

TAG = b"Train Metrics Dict/s_val"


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


def sharpness(events: Path, at_step: float) -> tuple[float | None, float | None]:
    """`s_val` at AT_STEP and the last one from then on, from a TensorBoard events file: records of
    a length, its checksum, an Event message and another checksum. Scalars are small, so images are
    skipped unread."""
    there = last = None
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
            summary = event.get(5)
            if not isinstance(step, int) or step < at_step or not isinstance(summary, bytes):
                continue
            for _, value in _fields(summary):
                entry = dict(_fields(value)) if isinstance(value, bytes) else {}
                if entry.get(1) == TAG and isinstance(number := entry.get(2), bytes):
                    last = struct.unpack("<f", number)[0]
                    there = last if step == at_step else there
    return there, last


def _setting(config: str, name: str) -> str:
    found = re.search(rf"^\s*{name}: (\S+)", config, re.MULTILINE)
    return found[1] if found else ""


def advice(run: Path, transforms: Path) -> tuple[str, str] | None:
    config = (run / "config.yml").read_text(encoding="utf-8")
    masked = re.search(r'"fg_mask_from_alpha": *true', transforms.read_text(encoding="utf-8"))
    if (
        not masked
        or _setting(config, "use_grid_feature") != "true"
        or not 0 < int(_setting(config, "anneal_end") or 0) <= 5000
    ):
        return None
    limit = limits()
    if len(limit) < 3:  # a fork without the warning
        return None
    step, weak = limit["SHARPNESS_STEP"], limit["WEAK"]
    prior = float(_setting(config, "mono_normal_loss_mult") or 0) > 0
    # A resumed run has several files; the newest that has a value counts.
    files = sorted(run.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    found = [sharpness(file, step) for file in files]
    value = next((there for there, _ in found if there is not None), None)
    last = next((last for _, last in found if last is not None), None)
    # In 296 of our runs the last value was at most 24 where no surface was left and at least 116
    # everywhere else, so the trainer's limit for fog tells them apart at the end too.
    if last is not None and last < limit["FOG"]:
        formed = value is None or value >= limit["FOG"]
        what = "came apart during training" if formed else "never formed in training"
        # Both have to start afresh: this training cannot be continued to a usable surface.
        remedy = (
            "More photos from all sides help; train --overwrite then replaces this run."
            if prior
            else "More photos from all sides help, or normals read from the photos: add train "
            "--normal-prior marigold --overwrite to the command. --overwrite replaces this run."
        )
        app = "" if prior else ", or with Normal prior set to marigold"
        return (
            f"[WARN]: The surface {what} (s_val {last:.0f} at the last step, usually above "
            f"{weak:.0f}), so the model is probably unusable. {remedy}",
            f"The surface {what}, so the model is probably unusable. Run again with more photos "
            f"from all sides{app}.",
        )
    if prior or value is None or value >= weak:
        return None
    if value < limit["FOG"]:
        outlook = "was still a soft fog", "the mesh is probably unusable"
    else:
        outlook = "stayed soft", "parts of the mesh may be torn or dented"
    return (
        f"[WARN]: The surface {outlook[0]} at step {step:.0f} of training (s_val {value:.0f}, "
        f"usually above {weak:.0f}), so {outlook[1]}. Normals read from the photos help most: add "
        "train --normal-prior marigold --overwrite to the command (in the app: Normal prior; moge3 "
        "is the non-commercial alternative). --overwrite replaces this run.",
        # The app's own words: no flags, no numbers, the app's labels.
        "The surface stayed soft in training, so parts of the model may be torn or dented. "
        "Run again with changes, with Normal prior set to marigold.",
    )


if __name__ == "__main__":
    print(*(advice(Path(sys.argv[1]), Path(sys.argv[2])) or ()), sep="\n")
