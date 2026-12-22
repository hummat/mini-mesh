#!/usr/bin/env python3
"""Pick the sharpest frame of each time window of a video, for `video` (scripts/ffmpeg.sh).

    python3 scripts/sharp_frames.py VIDEO --windows N [--time_slice START,END] [--scores FILE]

ffmpeg decodes every frame of the video, or of the slice between START and END seconds, as a grey
image at most 1600 px on its long side. The frames split into N windows of consecutive frames,
equal in length, and the sharpest frame of each window (`sharpness`) is printed as its index in
decoding order, one per line, which ffmpeg's select filter takes as `n`. A hand-held video blurs
some frames by motion; neighbours within a window show nearly the same view, so taking the
sharpest one loses no coverage. `--scores` writes every frame's score, the windows and the picks
as JSON, and offers the file to the viewer.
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


def sharpness(gray: np.ndarray) -> float:
    """Mean squared intensity gradient over the strongest tenth of the frame centre's pixels.

    Blur weakens the strongest edges most. Averaging only those makes the score follow the
    object's edges and not how much flat or defocused background shares the frame, which changes
    as the camera moves; the mean over all pixels would prefer frames with more background texture.
    """
    h, w = gray.shape
    dy, dx = round(h * (1 - CENTRE) / 2), round(w * (1 - CENTRE) / 2)
    centre = gray[dy : h - dy, dx : w - dx].astype(np.float32)
    gx = np.diff(centre, axis=1)[:-1]
    gy = np.diff(centre, axis=0)[:, :-1]
    energy = (gx * gx + gy * gy).ravel()
    k = max(1, round(energy.size * STRONGEST))
    return float(np.partition(energy, energy.size - k)[-k:].mean())


def pick_sharpest(scores: Sequence[float], windows: int) -> list[int]:
    """Index of the highest score in each of WINDOWS runs of consecutive scores of equal length
    (at most one run per score)."""
    edges = np.linspace(0, len(scores), min(windows, len(scores)) + 1).round().astype(int)
    return [int(a + np.argmax(scores[a:b])) for a, b in pairwise(edges)]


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


def frame_scores(video: str, time_slice: tuple[float, float] | None) -> list[float]:
    """Sharpness of every decoded frame of VIDEO, or of those between the slice's seconds."""
    filters = []
    if time_slice is not None:
        filters.append(f"select='between(t,{time_slice[0]},{time_slice[1]})'")
    # long side down to MAX_SIDE, the other by the aspect ratio (-2); smaller videos stay as is
    width = f"if(gte(iw,ih),min(iw,{MAX_SIDE}),-2)"
    height = f"if(gte(iw,ih),-2,min(ih,{MAX_SIDE}))"
    # setpts=N: frames of a variable-rate video can share a timestamp, which the muxer warns about
    filters += [f"scale='{width}':'{height}'", "format=gray", "setpts=N"]
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vf", ",".join(filters)]
    # passthrough: one output image per decoded frame, so indices match the select filter's n
    cmd += [fps_mode_option(), "passthrough", "-f", "image2pipe", "-c:v", "pgm", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        scores = [sharpness(frame) for frame in read_pgm(proc.stdout)]
    if proc.returncode != 0:
        raise SystemExit(f"[ERROR]: ffmpeg failed to decode {video} (exit {proc.returncode})")
    return scores


def main(argv: list[str] | None = None) -> None:
    import events

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video")
    parser.add_argument("--windows", type=int, required=True, help="frames to pick")
    parser.add_argument("--time_slice", help="START,END in seconds")
    parser.add_argument("--scores", type=Path, help="write the scores, windows and picks here")
    args = parser.parse_args(argv)
    time_slice = None
    if args.time_slice:
        start, end = (float(v) for v in args.time_slice.split(","))
        time_slice = (start, end)
    scores = frame_scores(args.video, time_slice)
    if not scores:
        raise SystemExit(f"[ERROR]: no frames decoded from {args.video}")
    picked = pick_sharpest(scores, args.windows)
    # The window's middle frame stands for the frame a fixed time step would have taken.
    edges = np.linspace(0, len(scores), len(picked) + 1).round().astype(int)
    if args.scores is not None:
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        windows = [[int(a), int(b)] for a, b in pairwise(edges)]
        found = {"fps": frame_rate(args.video), "scores": scores, "windows": windows}
        args.scores.write_text(json.dumps(found | {"picks": picked}), encoding="utf-8")
        events.offer("sharpness", [args.scores])
    middle = np.array([scores[(a + b - 1) // 2] for a, b in pairwise(edges)])
    best = np.array([scores[i] for i in picked])
    ratio = middle / np.maximum(best, 1e-12)
    print(
        f"[INFO]: Scored {len(scores)} frames, picked the sharpest of each of {len(picked)} "
        f"windows; the windows' middle frames have a median {np.median(ratio):.0%} of the picked "
        f"frames' "
        f"sharpness, {np.mean(ratio < 0.5):.0%} of them under half",
        file=sys.stderr,
    )
    print("\n".join(str(i) for i in picked))


if __name__ == "__main__":
    main()
