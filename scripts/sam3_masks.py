#!/usr/bin/env python3
"""Mask the background of a capture's frames with SAM 3 and text prompts.

The first prompt names the object, any further ones parts it holds (a
miniature's staff or sword, which the object's own mask often leaves out).
SAM 3 detects every instance of each prompt in the first frames and tracks them
through the rest of the folder as a video. If the frames are named by shot
(shots.py), each shot is a video of its own, since a track does not survive a cut.
Each output is an RGBA PNG with the same stem as its frame: RGB is the
full-resolution frame, alpha is the union of the object's instances and of the
pieces of parts that touch them in that frame,
so the same kind of thing lying elsewhere in the scene stays out, and so does
whatever a part's track spreads onto away from the object. This is the layout
`rembg p` writes, so `sdf-process-data` reads either without changes.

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
from PIL import Image
from scipy import ndimage

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MODEL_SIZE = 1008
# Finished masks are offered to the viewer in batches of this many.
MASK_BATCH = 10
# A piece of a held part counts if it comes within this fraction of the frame's long side of the
# object's mask.
REACH = 0.01


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("images", type=Path, help="Directory of frames")
    parser.add_argument("output", type=Path, help="Directory for the masked photos (RGBA)")
    parser.add_argument(
        "--prompt",
        nargs="+",
        default=["figurine with base", "weapon"],
        help="The object to keep, then parts it holds (default: 'figurine with base' weapon)",
    )
    parser.add_argument("--model", default="facebook/sam3", help="Hugging Face model id")
    parser.add_argument("--device", help="Inference device (default: cuda if available)")
    return parser.parse_args(argv)


def with_held_parts(obj: np.ndarray, parts: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """OBJ plus the connected pieces of PARTS that come within REACH of it; returns the mask and
    how many parts gave a piece. Only pieces count, because a part's track can spread onto
    unrelated things: a staff tracked as 'weapon' took in a window blind across the room."""
    reach = max(1, round(REACH * max(obj.shape)))
    square = np.ones((3, 3), bool)
    near = ndimage.binary_dilation(obj, square, iterations=reach)  # square of side 2 * reach + 1
    mask, held = obj.copy(), 0
    for part in parts:
        pieces, _ = ndimage.label(part, square)
        touching = np.unique(pieces[part & near])
        if touching.size:
            mask |= np.isin(pieces, touching)
            held += 1
    return mask, held


def model_frame(path: Path) -> np.ndarray:
    """Load a frame as RGB, downscaled so its long side is at most MODEL_SIZE."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    scale = MODEL_SIZE / max(rgb.size)
    if scale < 1:
        size = (round(rgb.width * scale), round(rgb.height * scale))
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(rgb)


def write_masked(frame_path: Path, mask: np.ndarray, out_path: Path) -> float:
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


def check_access(model: str) -> int:
    """Whether the gated weights can be had, asked before the stages that come first."""
    from huggingface_hub import auth_check, try_to_load_from_cache

    if all(
        isinstance(try_to_load_from_cache(model, name), str)
        for name in ("config.json", "model.safetensors")
    ):
        return 0
    try:
        auth_check(model)
    except Exception as error:  # no login, no accepted licence, or no network
        print(
            f"[ERROR]: --mask sam3 needs the gated weights {model} ({type(error).__name__}). "
            f"Accept the licence at https://huggingface.co/{model} and log in (hf auth login, or "
            "set HF_TOKEN), or mask without a login: process --mask rembg",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    if (sys.argv[1:] if argv is None else argv) == ["--check-access"]:
        return check_access("facebook/sam3")

    import events
    import shots
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    obj_prompt = args.prompt[0]
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        print(f"[ERROR]: No images found in {args.images}", file=sys.stderr)
        return 1

    groups = list(shots.by_shot(path.name for path in paths).values())
    paths = [args.images / name for names in groups for name in names]
    print(
        f"SAM 3 ({args.model}) masking {len(paths)} frames in {len(groups)} shot(s) "
        f"on {device}, object {obj_prompt!r}, held parts {args.prompt[1:]}",
        flush=True,
    )

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Sam3VideoModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    processor = Sam3VideoProcessor.from_pretrained(args.model)

    # Index in paths -> (object mask, part masks, object instance scores).
    found: dict[int, tuple[np.ndarray, list[np.ndarray], list[float]]] = {}

    def track(start: int, shot: list[Path]) -> None:
        """Fill `found` for the frames of SHOT, the first of which is paths[START]. A track starts
        only on a confident detection, so frames before the first one stay empty in the forward
        pass; a reverse pass from that frame tracks the object back to them."""
        frames = [model_frame(path) for path in shot]
        height, width = frames[0].shape[:2]
        session = processor.init_video_session(
            video=frames,
            inference_device=device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=dtype,
        )
        del frames
        processor.add_text_prompt(inference_session=session, text=list(args.prompt))

        def collect(output) -> None:
            result = processor.postprocess_outputs(session, output)
            obj_ids = set(result["prompt_to_obj_ids"].get(obj_prompt, []))
            obj = np.zeros((height, width), dtype=bool)
            parts: list[np.ndarray] = []
            scores: list[float] = []
            for obj_id, mask, score in zip(
                result["object_ids"].tolist(),
                result["masks"].cpu().numpy(),
                result["scores"].tolist(),
                strict=True,
            ):
                if obj_id in obj_ids:
                    obj |= mask
                    scores.append(float(score))
                else:
                    parts.append(mask)
            found[start + output.frame_idx] = (obj, parts, scores)

        for output in model.propagate_in_video_iterator(inference_session=session):
            collect(output)
            events.progress("process", "sam3.track", len(found), len(paths), "frames")
        first = next((i for i in range(len(shot)) if found[start + i][0].any()), 0)
        if first > 0:
            print(f"tracking back from {shot[first].name} to the frames before it", flush=True)
            for output in model.propagate_in_video_iterator(
                inference_session=session, start_frame_idx=first, reverse=True
            ):
                if output.frame_idx < first:
                    collect(output)
                    tracked = first - output.frame_idx
                    events.progress("process", "sam3.track_back", tracked, first, "frames")

    with torch.inference_mode():
        start = 0
        for names in groups:
            track(start, paths[start : start + len(names)])
            start += len(names)

    args.output.mkdir(parents=True, exist_ok=True)
    empty: list[str] = []
    written: list[Path] = []
    for index, path in enumerate(paths):
        obj, parts, scores = found[index]
        mask, held = with_held_parts(obj, parts)
        written.append(args.output / f"{path.stem}.png")
        coverage = write_masked(path, mask, written[-1])
        events.progress("process", "sam3.write", index + 1, len(paths), "frames")
        if len(written) == MASK_BATCH or index + 1 == len(paths):
            events.offer("masks", written, key=f"masks/{index // MASK_BATCH + 1}")
            written = []
        if coverage == 0:
            empty.append(path.name)
        listed = ", ".join(f"{score:.2f}" for score in scores)
        print(
            f"{path.name}: {len(scores)} instance(s) [{listed}], {held} held part(s), "
            f"{coverage:.1%} masked"
        )

    if len(empty) == len(paths):
        print(
            f"[ERROR]: SAM 3 found no {obj_prompt!r} in any frame. "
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
