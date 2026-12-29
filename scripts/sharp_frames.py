#!/usr/bin/env python3
"""Pick the sharpest frame of each time window of a video, for `video` (scripts/ffmpeg.sh).

    python3 scripts/sharp_frames.py VIDEO --windows N [--time_slice START,END] [--shots]
        [--scores FILE]

ffmpeg decodes every frame of the video, or of the slice between START and END seconds, as a grey
image at most 1600 px on its long side. The frames split into N windows of consecutive frames,
equal in length, and the sharpest frame of each window (`sharpness`) is printed as its index in
decoding order, one per line, which ffmpeg's select filter takes as `n`. A hand-held video blurs
some frames by motion; neighbours within a window show nearly the same view, so taking the
sharpest one loses no coverage.

A window can be blurred from end to end. A pick is left out if its score falls below DIP of its
neighbours' and blurring it once more changes little (`smear`; a plain side of an object also
scores low, but its edges are still sharp), as long as KEEP picks remain and never two in a row.

`--shots` splits an edited video at its cuts (`shot_ranges`) and shares the N windows out among the
shots by length, so that no window spans a cut. Each printed index is then followed by the number
of its shot, from 1.

`--scores` writes every frame's score, the windows, the picks kept and the picks dropped as JSON,
and offers the file to the viewer.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from typing import BinaryIO

import numpy as np

# Middle share of the frame's width and height that is scored: a capture keeps the object near
# the centre, and the edges often show defocused background or the table.
CENTRE = 0.6
# Share of the scored pixels, those with the strongest gradients, whose mean is the score.
STRONGEST = 0.1
MAX_SIDE = 1600

# The rule for dropping a pick. Set on 4800 picks of 50 phone clips and on the same picks with a
# 9 px (strong) shake added: it catches 84% of those and drops 13 of the 4800 as they are.
REACH = 3  # picks on each side that a pick is compared with
DIP = 0.5
SMEAR = 0.6
KEEP = 32  # about as many sharp photos all round an object as a model needs

# The rule for a cut. A frame's change is its mean grey difference from the frame before it. On an
# edited 20 minute video and its zoomed reveal shots, cuts jumped by 17 or more to over 3 times the
# change around them; two hand-held phone videos stayed under 10, or under 3 times.
JUMP = 12.0  # grey levels by which the change must rise (or fall) from one frame to the next
TIMES = 2.5  # the median change around it that a cut must exceed
AROUND = 0.5  # seconds on each side that "around it" means
MIN_SHOT = 0.5  # seconds; a shorter piece is part of a transition and gives no frames


def _centre(gray: np.ndarray) -> np.ndarray:
    """The part of the frame that is scored, as floats."""
    h, w = gray.shape
    dy, dx = round(h * (1 - CENTRE) / 2), round(w * (1 - CENTRE) / 2)
    return gray[dy : h - dy, dx : w - dx].astype(np.float32)


def _strongest_mean(energy: np.ndarray) -> float:
    """Mean of the largest STRONGEST share of ENERGY."""
    energy = energy.ravel()
    k = max(1, round(energy.size * STRONGEST))
    return float(np.partition(energy, energy.size - k)[-k:].mean())


def sharpness(gray: np.ndarray) -> float:
    """Mean squared intensity gradient over the strongest tenth of the frame centre's pixels.

    Blur weakens the strongest edges most. Averaging only those makes the score follow the
    object's edges and not how much flat or defocused background shares the frame, which changes
    as the camera moves; the mean over all pixels would prefer frames with more background texture.
    """
    centre = _centre(gray)
    gx = np.diff(centre, axis=1)[:-1]
    gy = np.diff(centre, axis=0)[:, :-1]
    return _strongest_mean(gx * gx + gy * gy)


def smear(gray: np.ndarray) -> float:
    """How little a further 5 px blur changes the frame: near 0 for crisp edges, towards 1 for a
    frame already blurred that far.

    In each of four directions, the energy of the strongest gradients along it after a 5 px box
    blur along it, as a share of the energy before; the largest of the four, since camera shake
    smears one direction and leaves edges along it sharp.
    """
    g = _centre(gray)
    shares = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):

        def moved(image: np.ndarray, step: int, margin: int, dy: int = dy, dx: int = dx):
            """IMAGE without MARGIN px on each side, shifted STEP px along the direction."""
            rows, cols = image.shape
            y, x = margin + step * dy, margin + step * dx
            return image[y : y + rows - 2 * margin, x : x + cols - 2 * margin]

        box = sum(moved(g, t, 2) for t in range(-2, 3)) / 5
        before = _strongest_mean((moved(g, 1, 3) - moved(g, 0, 3)) ** 2)
        after = _strongest_mean((moved(box, 1, 1) - moved(box, 0, 1)) ** 2)
        shares.append(after / max(before, 1e-12))
    return max(shares)


def pick_sharpest(scores: Sequence[float], windows: int) -> list[int]:
    """Index of the highest score in each of WINDOWS runs of consecutive scores of equal length
    (at most one run per score)."""
    edges = np.linspace(0, len(scores), min(windows, len(scores)) + 1).round().astype(int)
    return [int(a + np.argmax(scores[a:b])) for a, b in pairwise(edges)]


def dips(scores: Sequence[float]) -> dict[int, float]:
    """The picks that fall short of their neighbours, as position in SCORES (the picks' scores) to
    the share they reach.

    A pick is compared with the best of the REACH picks before and the best of the REACH after, and
    with the lower of the two, so a score that sinks steadily as the camera moves to a plain side is
    no dip.
    """
    found = {}
    for i, score in enumerate(scores):
        sides = (scores[max(0, i - REACH) : i], scores[i + 1 : i + 1 + REACH])
        reference = min((max(side) for side in sides if len(side)), default=0.0)
        if score < DIP * reference:
            found[i] = score / reference
    return found


def choose_dropped(blurred: dict[int, float], picks: int) -> set[int]:
    """Which of the BLURRED picks (position to score share) to drop out of PICKS: the worst
    first, while more than KEEP remain, and no two next to each other."""
    dropped: set[int] = set()
    for i in sorted(blurred, key=blurred.__getitem__):
        if picks - len(dropped) <= KEEP:
            break
        if not dropped & {i - 1, i + 1}:
            dropped.add(i)
    return dropped


def shot_ranges(changes: Sequence[float], fps: float) -> list[tuple[int, int]]:
    """The [start, end) frames of each shot, given every frame's change from the one before it.

    Fast motion changes many frames in a row by much, a cut only one, so a cut has to stand out
    from the frames around it. Pieces shorter than MIN_SHOT are left out.
    """
    change = np.asarray(changes, dtype=float)
    jump = np.minimum(change, np.abs(np.diff(change, prepend=0.0)))
    reach = max(1, round(AROUND * fps))
    bounds = [0]
    for i in np.flatnonzero(jump > JUMP):
        near = np.concatenate([change[max(0, i - reach) : i], change[i + 1 : i + 1 + reach]])
        if change[i] > TIMES * np.median(near):
            bounds.append(int(i))
    bounds.append(len(change))
    shots = [(a, b) for a, b in pairwise(bounds) if b - a >= MIN_SHOT * fps]
    return shots or [(0, len(change))]


def frame_rate(video: str) -> float | None:
    """The average frame rate of VIDEO, if ffprobe can tell."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    command += ["-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", video]
    out = subprocess.run(command, capture_output=True, text=True, check=False).stdout
    frames, _, seconds = out.strip().rstrip(",").partition("/")
    return float(frames) / float(seconds) if seconds.strip("0") and frames else None


def fps_mode_option() -> str:
    """ffmpeg's frame-rate mode option: -fps_mode replaced -vsync in 5.1, and later releases dropped
    -vsync."""
    usage = subprocess.run(
        ["ffmpeg", "-hide_banner", "-h", "long"], capture_output=True, text=True, check=False
    ).stdout
    return "-fps_mode" if "-fps_mode" in usage else "-vsync"


def read_pgm(stream: BinaryIO) -> Iterator[np.ndarray]:
    """The 8-bit binary PGM images of ffmpeg's image2pipe output, until the stream ends."""
    while magic := stream.readline():
        if magic.strip() != b"P5":
            raise ValueError(f"not a binary PGM stream: {magic[:20]!r}")
        w, h = (int(v) for v in stream.readline().split())
        if int(stream.readline()) != 255:
            raise ValueError("only 8-bit PGM frames are supported")
        data = stream.read(w * h)
        if len(data) != w * h:
            raise ValueError("PGM stream ended inside a frame")
        yield np.frombuffer(data, dtype=np.uint8).reshape(h, w)


def decode(video: str, time_slice: tuple[float, float] | None) -> Iterator[np.ndarray]:
    """Every frame of VIDEO, or those between the slice's seconds, grey and at most MAX_SIDE."""
    filters = []
    if time_slice is not None:
        filters.append(f"select='between(t,{time_slice[0]},{time_slice[1]})'")
    # long side down to MAX_SIDE, the other by the aspect ratio (-2); smaller videos stay as is
    width = f"if(gte(iw,ih),min(iw,{MAX_SIDE}),-2)"
    height = f"if(gte(iw,ih),-2,min(ih,{MAX_SIDE}))"
    # one second apart: frames of a variable-rate video can share a timestamp, which the muxer
    # warns about, as it does about ticks of the input's time base once rounded to the output's
    filters += [f"scale='{width}':'{height}'", "format=gray", "setpts=N/TB"]
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vf", ",".join(filters)]
    # passthrough: one output image per decoded frame, so indices match the select filter's n
    cmd += [fps_mode_option(), "passthrough", "-f", "image2pipe", "-c:v", "pgm", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        yield from read_pgm(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(f"[ERROR]: ffmpeg failed to decode {video} (exit {proc.returncode})")


def frame_scores(
    video: str, time_slice: tuple[float, float] | None, changes: list[float] | None = None
) -> list[float]:
    """Sharpness of every frame `decode` gives; CHANGES, if given, receives each frame's mean grey
    difference from the frame before it."""
    scores = []
    before = None
    for frame in decode(video, time_slice):
        scores.append(sharpness(frame))
        if changes is not None:
            now = frame[::4, ::4].astype(np.int16)
            changes.append(0.0 if before is None else float(np.abs(now - before).mean()))
            before = now
    return scores


def frame_smears(
    video: str, time_slice: tuple[float, float] | None, indices: set[int]
) -> dict[int, float]:
    """`smear` of the frames at INDICES, which takes another pass through the video."""
    return {i: smear(f) for i, f in enumerate(decode(video, time_slice)) if i in indices}


def main(argv: list[str] | None = None) -> None:
    import events

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video")
    parser.add_argument("--windows", type=int, required=True, help="frames to pick")
    parser.add_argument("--time_slice", help="START,END in seconds")
    parser.add_argument("--shots", action="store_true", help="split the video at its cuts")
    parser.add_argument("--scores", type=Path, help="write the scores, windows and picks here")
    args = parser.parse_args(argv)
    time_slice = None
    if args.time_slice:
        start, end = (float(v) for v in args.time_slice.split(","))
        time_slice = (start, end)
    changes: list[float] | None = [] if args.shots else None
    scores = frame_scores(args.video, time_slice, changes)
    if not scores:
        raise SystemExit(f"[ERROR]: no frames decoded from {args.video}")
    shots = [(0, len(scores))]
    if changes is not None:
        shots = shot_ranges(changes, frame_rate(args.video) or 30.0)
    picked: list[int] = []
    windows: list[list[int]] = []
    shot_of: dict[int, int] = {}
    short: dict[int, float] = {}
    for number, (start, end) in enumerate(shots, 1):
        share = max(1, round(args.windows * (end - start) / len(scores)))
        picks = [start + i for i in pick_sharpest(scores[start:end], share)]
        # A pick is compared only with picks of its own shot.
        short |= {len(picked) + i: s for i, s in dips([scores[i] for i in picks]).items()}
        edges = np.linspace(start, end, len(picks) + 1).round().astype(int)
        windows += [[int(a), int(b)] for a, b in pairwise(edges)]
        shot_of |= dict.fromkeys(picks, number)
        picked += picks
    if len(picked) <= KEEP:
        short = {}
    if short:
        smears = frame_smears(args.video, time_slice, {picked[i] for i in short})
        short = {i: share for i, share in short.items() if smears[picked[i]] > SMEAR}
    out = choose_dropped(short, len(picked))
    kept = [frame for i, frame in enumerate(picked) if i not in out]
    if args.scores is not None:
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        found = {"fps": frame_rate(args.video), "scores": scores, "windows": windows}
        found |= {"picks": kept, "dropped": [picked[i] for i in sorted(out)]}
        args.scores.write_text(json.dumps(found), encoding="utf-8")
        events.offer("sharpness", [args.scores])
    # The window's middle frame stands for the frame a fixed time step would have taken.
    middle = np.array([scores[(a + b - 1) // 2] for a, b in windows])
    best = np.array([scores[i] for i in picked])
    ratio = middle / np.maximum(best, 1e-12)
    print(
        f"[INFO]: Scored {len(scores)} frames, picked the sharpest of each of {len(picked)} "
        f"windows; the windows' middle frames have a median {np.median(ratio):.0%} of the picked "
        f"frames' "
        f"sharpness, {np.mean(ratio < 0.5):.0%} of them under half",
        file=sys.stderr,
    )
    print(
        f"[INFO]: Dropped {len(out)} of the {len(picked)} picked frames as blurred"
        f" (at least {KEEP} stay, never two in a row)",
        file=sys.stderr,
    )
    if args.shots:
        fps = frame_rate(args.video) or 30.0
        begin = time_slice[0] if time_slice else 0.0
        listed = ", ".join(f"{begin + a / fps:.1f}-{begin + b / fps:.1f} s" for a, b in shots)
        print(f"[INFO]: Found {len(shots)} shots: {listed}", file=sys.stderr)
    print("\n".join(f"{i} {shot_of[i]}" if args.shots else str(i) for i in kept))


if __name__ == "__main__":
    main()
