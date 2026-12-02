"""Shared building blocks for discrete fixed-scale SR models."""

from __future__ import annotations

import math
from typing import Union

import torch.nn as nn


DISCRETE_SR_NAMES = frozenset({"edsr", "rdn", "rcan", "swinir", "vdsr", "mdsr"})


def is_discrete_sr(model_or_name: Union[str, nn.Module]) -> bool:
    if isinstance(model_or_name, str):
        return model_or_name.lower() in DISCRETE_SR_NAMES
    return bool(getattr(model_or_name, "is_discrete_sr", False))


class Upsampler(nn.Sequential):
    """PixelShuffle upsampler for integer scales that are 2^n or 3."""

    def __init__(self, scale: int, n_feats: int) -> None:
        scale = int(scale)
        mods: list[nn.Module] = []
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if (scale & (scale - 1)) == 0:  # power of 2
            for _ in range(int(math.log2(scale))):
                mods.append(nn.Conv2d(n_feats, 4 * n_feats, 3, padding=1))
                mods.append(nn.PixelShuffle(2))
        elif scale == 3:
            mods.append(nn.Conv2d(n_feats, 9 * n_feats, 3, padding=1))
            mods.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f"Unsupported upsample scale={scale} (use 2^n or 3)")
        super().__init__(*mods)
