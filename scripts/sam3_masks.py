#!/usr/bin/env python3
"""Mask the background of a capture's frames with SAM 3 and a text prompt.

SAM 3 detects every instance of the prompt in the first frames and tracks them
through the rest of the folder as a video. Each output is an RGBA PNG with the
same stem as its frame: RGB is the full-resolution frame, alpha is the union of
all instances the prompt found. This is the layout `rembg p` writes, so
`sdf-process-data` reads either without changes.

The model runs at 1008 px, so it gets frames downscaled to at most that long
side. Holding a long 4K capture at full resolution would cost tens of GB of host
RAM for no gain; the masks are resized back to the frame size on write.

Weights (`facebook/sam3`) are gated on Hugging Face: accept the license on the
model page and log in (`hf auth login`) or set `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MODEL_SIZE = 1008


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("images", type=Path, help="Directory of frames")
    parser.add_argument("output", type=Path, help="Directory for RGBA cutouts")
    parser.add_argument(
        "--prompt",
        default="figurine with base",
        help="Text naming the object to keep (default: 'figurine with base')",
    )
    parser.add_argument("--model", default="facebook/sam3", help="Hugging Face model id")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device (default: cuda if available)",
    )
    return parser.parse_args(argv)


def model_frame(path: Path) -> np.ndarray:
    """Load a frame as RGB, downscaled so its long side is at most MODEL_SIZE."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    scale = MODEL_SIZE / max(rgb.size)
    if scale < 1:
        size = (round(rgb.width * scale), round(rgb.height * scale))
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(rgb)


def write_cutout(frame_path: Path, mask: np.ndarray, out_path: Path) -> float:
    """Save the full-resolution frame with `mask` upsampled as alpha; return coverage."""
    with Image.open(frame_path) as image:
        rgb = image.convert("RGB")
    alpha = Image.fromarray(mask.astype(np.uint8) * 255)
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.BILINEAR)
        alpha = alpha.point(lambda value: 255 if value >= 128 else 0)
    rgb.putalpha(alpha)
    rgb.save(out_path)
    return float(np.count_nonzero(np.asarray(alpha))) / (alpha.width * alpha.height)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        print(f"[ERROR]: No images found in {args.images}", file=sys.stderr)
        return 1

    frames = [model_frame(path) for path in paths]
    height, width = frames[0].shape[:2]
    print(
        f"SAM 3 ({args.model}) masking {len(paths)} frames at {width}x{height} "
        f"on {args.device}, prompt {args.prompt!r}",
        flush=True,
    )

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = Sam3VideoModel.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    processor = Sam3VideoProcessor.from_pretrained(args.model)
    session = processor.init_video_session(
        video=frames,
        inference_device=args.device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=dtype,
    )
    del frames
    processor.add_text_prompt(inference_session=session, text=args.prompt)

    # Frame index -> (union mask, instance scores). A track starts only on a confident detection, so
    # frames before the first one stay empty in the forward pass; a reverse pass from that frame
    # tracks the object back to them.
    found: dict[int, tuple[np.ndarray, list[float]]] = {}

    def collect(output) -> None:
        result = processor.postprocess_outputs(session, output)
        masks = result["masks"]
        mask = masks.any(0).cpu().numpy() if len(masks) else np.zeros((height, width), dtype=bool)
        found[output.frame_idx] = (mask, [float(score) for score in result["scores"]])

    with torch.inference_mode():
        for output in model.propagate_in_video_iterator(inference_session=session):
            collect(output)
        first = next((i for i in sorted(found) if found[i][0].any()), 0)
        if first > 0:
            print(f"tracking back from {paths[first].name} to the frames before it", flush=True)
            for output in model.propagate_in_video_iterator(
                inference_session=session, start_frame_idx=first, reverse=True
            ):
                if output.frame_idx < first:
                    collect(output)

    args.output.mkdir(parents=True, exist_ok=True)
    empty: list[str] = []
    for index, path in enumerate(paths):
        mask, scores = found[index]
        coverage = write_cutout(path, mask, args.output / f"{path.stem}.png")
        if coverage == 0:
            empty.append(path.name)
        listed = ", ".join(f"{score:.2f}" for score in scores)
        print(f"{path.name}: {len(scores)} instance(s) [{listed}], {coverage:.1%} masked")

    if len(empty) == len(paths):
        print(
            f"[ERROR]: SAM 3 found no {args.prompt!r} in any frame. "
            "Try another --mask-prompt that names the object.",
            file=sys.stderr,
        )
        return 1
    if empty:
        print(
            f"[WARNING]: {len(empty)} of {len(paths)} frames have an empty mask: "
            + ", ".join(empty),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
