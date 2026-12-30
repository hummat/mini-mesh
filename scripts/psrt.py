"""The video upscaler PSRT (https://github.com/XPixelGroup/RethinkVSRAlignment) for enlarge.py.

The model's two files and its weights are the authors' and state no licence, so they are not part of
mini-mesh: fetch_models.py downloads them on first use. What they import from BasicSR (Apache-2.0,
https://github.com/XPixelGroup/BasicSR) and timm is written out here, with the same results, so that
neither package is needed. BasicSR's part is in psrt_basicsr.py.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import fetch_models
import psrt_basicsr

TILE, OVERLAP = 448, 32  # input pixels
# Attention windows per pass. The model puts a whole tile's windows through at once, which takes
# 13.8 GB for a 448 pixel tile; in batches it gives the same result within rounding.
WINDOWS = 256

Upscale = Callable[[np.ndarray, slice], np.ndarray]


def spans(size: int) -> list[tuple[int, int]]:
    """Start and length of the tiles along one side (SIZE a multiple of 8)."""
    if size <= TILE:
        return [(0, size)]
    count = -(-(size - OVERLAP) // (TILE - OVERLAP))
    return [(round(i * (size - TILE) / (count - 1) / 8) * 8, TILE) for i in range(count)]


def _stand_ins() -> None:
    """Put the modules that the model's files import in place."""

    class Registry:
        def register(self) -> Callable[[type], type]:
            return lambda cls: cls

    modules = {
        "basicsr.archs.arch_util": {"flow_warp": psrt_basicsr.flow_warp},
        "basicsr.archs.basicvsr_arch": {"ConvResidualBlocks": None},  # imported, never used
        "basicsr.archs.spynet_arch": {"SpyNet": psrt_basicsr.SpyNet},
        "basicsr.utils.registry": {"ARCH_REGISTRY": Registry()},
        "timm.models.layers": {"trunc_normal_": torch.nn.init.trunc_normal_},
    }
    for name, contents in modules.items():
        parts = name.split(".")
        for end in range(1, len(parts)):
            sys.modules.setdefault(".".join(parts[:end]), ModuleType(".".join(parts[:end])))
        sys.modules[name] = ModuleType(name)
        sys.modules[name].__dict__.update(contents)


def _in_batches(attention: torch.nn.Module) -> None:
    forward = attention.forward

    def batched(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # The mask has one entry per window, so it is cut with them.
        return torch.cat(
            [
                forward(x[i : i + WINDOWS], None if mask is None else mask[i : i + WINDOWS])
                for i in range(0, len(x), WINDOWS)
            ]
        )

    attention.forward = batched


def load() -> Upscale:
    """A function that doubles the size of the KEEP frames of a film (t, h, w, 3; uint8)."""
    if not torch.cuda.is_available():
        sys.exit("[ERROR]: process --enlarge needs an NVIDIA GPU")
    folder = fetch_models.psrt()
    _stand_ins()
    sys.path.insert(0, str(folder))
    from psrt_arch.psrt_recurrent_arch import BasicRecurrentSwin  # type: ignore[import-not-found]

    # Sequence Matters' settings; cpu_cache_length 0 keeps the features in RAM.
    model = BasicRecurrentSwin(
        mid_channels=64,
        embed_dim=120,
        depths=[6, 6, 6],
        num_heads=[6, 6, 6],
        window_size=[3, 8, 8],
        num_frames=3,
        cpu_cache_length=0,
        is_low_res_input=True,
        spynet_path=None,  # the weights hold SpyNet's too
    )
    state = torch.load(folder / "PSRT_Vimeo.pth", map_location="cpu", weights_only=True)["params"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The masks and index tables are rebuilt by the model; every weight has to match.
    wrong = [k for k in (*missing, *unexpected) if not k.endswith(fetch_models.PSRT_REBUILT)]
    if wrong:
        sys.exit(f"[ERROR]: PSRT's weights do not fit its model: {', '.join(wrong[:3])}")
    for module in model.modules():
        if type(module).__name__ == "WindowAttention":
            _in_batches(module)
    model.cuda().eval()

    def upscale(film: np.ndarray, keep: slice) -> np.ndarray:
        h, w = film.shape[1:3]
        x = torch.from_numpy(film).permute(0, 3, 1, 2).float().div(255)
        x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="reflect")[None]
        frames = len(range(len(film))[keep])
        total = np.zeros((frames, 2 * h, 2 * w, 3), np.float32)
        weight = np.zeros((2 * h, 2 * w, 1), np.float32)
        for top, th in spans(x.shape[3]):
            for left, tw in spans(x.shape[4]):
                with torch.inference_mode(), warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)  # the authors' older torch calls
                    y = model(x[..., top : top + th, left : left + tw].cuda())[0, keep].cpu()
                vh, vw = min(th, h - top), min(tw, w - left)  # without the padding
                # Distance to the tile's edge, so that overlapping tiles cross-fade.
                down, across = (
                    np.minimum(np.arange(1, 2 * n + 1), np.arange(2 * n, 0, -1)).clip(
                        max=2 * OVERLAP
                    )
                    for n in (th, tw)
                )
                ramp = (down[: 2 * vh, None] * across[None, : 2 * vw]).astype(np.float32)[..., None]
                at = (slice(2 * top, 2 * (top + vh)), slice(2 * left, 2 * (left + vw)))
                weight[at] += ramp
                for i, frame in enumerate(y):
                    four = frame[:, : 4 * vh, : 4 * vw].clamp(0, 1).mul(255).round().byte()
                    two = Image.fromarray(four.permute(1, 2, 0).numpy()).resize(
                        (2 * vw, 2 * vh), Image.Resampling.BICUBIC
                    )
                    total[(i, *at)] += np.asarray(two) * ramp
        total /= weight
        return total.round().astype(np.uint8)

    return upscale
