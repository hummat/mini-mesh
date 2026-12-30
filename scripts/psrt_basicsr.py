"""flow_warp and SpyNet of BasicSR (https://github.com/XPixelGroup/BasicSR), which PSRT builds on.

Copyright 2018-2022 BasicSR Authors, Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
Changed: reduced to inference, the pairs of frames go through SpyNet a few at a time.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

PAIRS = 4  # pairs of frames per pass, to bound GPU memory


def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    interp_mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """Warp X (n, c, h, w) by the pixel offsets FLOW (n, h, w, 2)."""
    h, w = x.shape[2:]
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, h).type_as(x), torch.arange(0, w).type_as(x), indexing="ij"
    )
    grid = torch.stack((grid_x, grid_y), 2).float() + flow
    scaled = torch.stack(
        (
            2.0 * grid[..., 0] / max(w - 1, 1) - 1.0,
            2.0 * grid[..., 1] / max(h - 1, 1) - 1.0,
        ),
        dim=3,
    )
    return F.grid_sample(
        x, scaled, mode=interp_mode, padding_mode=padding_mode, align_corners=align_corners
    )


class BasicModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        widths = [8, 32, 64, 32, 16, 2]
        layers: list[nn.Module] = []
        for inward, outward in zip(widths, widths[1:], strict=False):
            layers += [nn.Conv2d(inward, outward, 7, 1, 3), nn.ReLU()]
        self.basic_module = nn.Sequential(*layers[:-1])


class SpyNet(nn.Module):
    """Optical flow between two batches of frames."""

    def __init__(self, load_path: str | None = None) -> None:
        super().__init__()
        self.basic_module = nn.ModuleList([BasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def process(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        refs = [(ref - self.mean) / self.std]
        supps = [(supp - self.mean) / self.std]
        for _ in range(5):
            refs.insert(0, F.avg_pool2d(refs[0], 2, 2, count_include_pad=False))
            supps.insert(0, F.avg_pool2d(supps[0], 2, 2, count_include_pad=False))
        flow = refs[0].new_zeros([refs[0].size(0), 2, refs[0].size(2) // 2, refs[0].size(3) // 2])
        for level, module in enumerate(self.basic_module):
            up = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            if up.size(2) != refs[level].size(2):
                up = F.pad(up, [0, 0, 0, 1], mode="replicate")
            if up.size(3) != refs[level].size(3):
                up = F.pad(up, [0, 1, 0, 0], mode="replicate")
            warped = flow_warp(supps[level], up.permute(0, 2, 3, 1), padding_mode="border")
            flow = module.basic_module(torch.cat([refs[level], warped, up], 1)) + up
        return flow

    def forward(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        h, w = ref.shape[2:]
        floor = (math.ceil(h / 32) * 32, math.ceil(w / 32) * 32)
        flows = []
        for a, b in zip(ref.split(PAIRS), supp.split(PAIRS), strict=True):
            a = F.interpolate(a, size=floor, mode="bilinear", align_corners=False)
            b = F.interpolate(b, size=floor, mode="bilinear", align_corners=False)
            flows.append(
                F.interpolate(self.process(a, b), size=(h, w), mode="bilinear", align_corners=False)
            )
        flow = torch.cat(flows)
        flow[:, 0] *= w / floor[1]
        flow[:, 1] *= h / floor[0]
        return flow
