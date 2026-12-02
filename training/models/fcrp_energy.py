"""Local energy network for the frozen structural diagnostic."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

IN_CHANNELS = 2
PATCH_SIDE = 32
STAGE_CHANNELS: Tuple[int, ...] = (32, 64, 128, 128)
KERNEL = 3
DEFAULT_NUM_GROUPS = 8
ENERGY_SEEDS: Tuple[int, ...] = (0, 1, 2)


def _require_group_divisor(num_groups: int, channels: Sequence[int]) -> int:
    g = int(num_groups)
    if g < 1:
        raise ValueError(f"num_groups must be >= 1, got {num_groups}")
    for c in channels:
        c = int(c)
        if c % g != 0:
            raise ValueError(
                f"GroupNorm num_groups={g} does not divide stage channels {c} "
                f"(stages={tuple(int(x) for x in channels)})"
            )
    return g


class _ConvGnSilu(nn.Module):
    """One 3D conv + GroupNorm + SiLU. No BatchNorm, no bias (GN affine)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, num_groups: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            int(in_ch),
            int(out_ch),
            kernel_size=KERNEL,
            stride=int(stride),
            padding=KERNEL // 2,
            bias=False,
        )
        self.norm = nn.GroupNorm(int(num_groups), int(out_ch))
        self.act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class FCRPEnergy(nn.Module):
    """Scalar compatibility energy ``E_ψ(C, R)``. Lower is more HR-like.

    ``forward`` concatenates ``C`` and ``R`` along channel. Callers may also
    pass a pre-concatenated 2-channel tensor as ``c`` with ``r=None``.
    """

    def __init__(self, num_groups: int = DEFAULT_NUM_GROUPS) -> None:
        super().__init__()
        groups = _require_group_divisor(num_groups, STAGE_CHANNELS)
        self.num_groups = groups
        stages = []
        in_ch = IN_CHANNELS
        for i, out_ch in enumerate(STAGE_CHANNELS):
            stride = 1 if i == 0 else 2
            stages.append(_ConvGnSilu(in_ch, out_ch, stride=stride, num_groups=groups))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)
        self.head = nn.Linear(STAGE_CHANNELS[-1], 1)

    def forward(
        self,
        c: torch.Tensor,
        r: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = _concat_condition_residual(c, r)
        for stage in self.stages:
            x = stage(x)
        pooled = x.mean(dim=(2, 3, 4))
        energy = self.head(pooled).squeeze(-1)
        return energy


def _concat_condition_residual(
    c: torch.Tensor,
    r: Optional[torch.Tensor],
) -> torch.Tensor:
    if r is None:
        x = c
        if x.ndim == 4:
            x = x.unsqueeze(0)
    else:
        if c.ndim == 4:
            c = c.unsqueeze(0)
        if r.ndim == 4:
            r = r.unsqueeze(0)
        if c.shape != r.shape:
            raise ValueError(
                f"C and R must share shape, got {tuple(c.shape)} vs {tuple(r.shape)}"
            )
        x = torch.cat([c, r], dim=1)
    if x.ndim != 5:
        raise ValueError(f"energy expects (B,2,D,H,W) or C/R pair, got {tuple(x.shape)}")
    if x.shape[1] != IN_CHANNELS:
        raise ValueError(f"energy expects {IN_CHANNELS} channels, got {x.shape[1]}")
    return x


def freeze_energy_parameters(energy: nn.Module) -> nn.Module:
    """Freeze energy weights. Do **not** wrap the forward in ``no_grad``.

    Gradients must still flow through the energy *inputs* (C, R / H).
    """
    energy.eval()
    for p in energy.parameters():
        p.requires_grad_(False)
    return energy


def build_fcrp_energy(
    seed: Optional[int] = None,
    *,
    num_groups: int = DEFAULT_NUM_GROUPS,
) -> FCRPEnergy:
    """Construct ``FCRPEnergy``. ``seed`` makes init reproducible on CPU."""
    if seed is not None:
        torch.manual_seed(int(seed))
    return FCRPEnergy(num_groups=num_groups)


__all__ = [
    "DEFAULT_NUM_GROUPS",
    "ENERGY_SEEDS",
    "FCRPEnergy",
    "IN_CHANNELS",
    "KERNEL",
    "PATCH_SIDE",
    "STAGE_CHANNELS",
    "build_fcrp_energy",
    "freeze_energy_parameters",
]
