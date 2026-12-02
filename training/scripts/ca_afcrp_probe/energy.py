"""Spatial and spectral branches of the frozen structural diagnostic."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from models.fcrp_energy import (
    DEFAULT_NUM_GROUPS,
    FCRPEnergy,
    IN_CHANNELS,
    KERNEL,
    PATCH_SIDE,
    STAGE_CHANNELS,
    _concat_condition_residual,
)
from scripts.ca_afcrp_probe.spectral import (
    SpectralNormalization,
    separable_hann_3d,
    spectral_pair_s_q,
)

FREQ_STAGE_CHANNELS: Tuple[int, ...] = (16, 32, 64, 64)
FREQ_EMBED_DIM = 64
SPATIAL_EMBED_DIM = STAGE_CHANNELS[-1]  # 128
FUSION_IN_DIM = SPATIAL_EMBED_DIM + FREQ_EMBED_DIM + FREQ_EMBED_DIM  # 256
FUSION_HIDDEN = 128


def _require_group_divisor(num_groups: int, channels: Sequence[int]) -> int:
    g = int(num_groups)
    if g < 1:
        raise ValueError(f"num_groups must be >= 1, got {num_groups}")
    for c in channels:
        c = int(c)
        if c % g != 0:
            raise ValueError(
                f"GroupNorm num_groups={g} does not divide channels {c}"
            )
    return g


class _ConvGnSilu(nn.Module):
    """3D conv + GroupNorm + SiLU (matches FCRP spatial / freq encoder style)."""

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


class SpatialTrunk(nn.Module):
    """Wrap FCRPEnergy spatial stages; expose GAP embedding and optional scalar head."""

    def __init__(self, energy: Optional[FCRPEnergy] = None) -> None:
        super().__init__()
        if energy is None:
            energy = FCRPEnergy()
        # Wrap existing stages / head — do not change kernel/stride/channels.
        self.stages = energy.stages
        self.scalar_head = energy.head  # Linear(128 → 1) for variant S

    def embed(self, c: torch.Tensor, r: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return GAP 128-d embedding ``z_spa``."""
        x = _concat_condition_residual(c, r)
        for stage in self.stages:
            x = stage(x)
        return x.mean(dim=(2, 3, 4))

    def forward_scalar(
        self, c: torch.Tensor, r: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Variant S energy: original Linear(128→1) on ``z_spa``."""
        z = self.embed(c, r)
        return self.scalar_head(z).squeeze(-1)


class SharedMultiScaleEncoder(nn.Module):
    """Size-agnostic 3D encoder: channels 16,32,64,64; shared for q=32 and q=64.

    First stage stride 1; latter three stages' first (only) conv stride 2.
    GAP yields 64-d embedding (no extra linear).
    """

    def __init__(self, num_groups: int = DEFAULT_NUM_GROUPS) -> None:
        super().__init__()
        groups = _require_group_divisor(num_groups, FREQ_STAGE_CHANNELS)
        # 16-ch: GroupNorm(8) is OK (16 % 8 == 0).
        stages = []
        in_ch = IN_CHANNELS
        for i, out_ch in enumerate(FREQ_STAGE_CHANNELS):
            stride = 1 if i == 0 else 2
            stages.append(_ConvGnSilu(in_ch, out_ch, stride=stride, num_groups=groups))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != IN_CHANNELS:
            raise ValueError(
                f"encoder expects (B,2,D,H,W), got {tuple(x.shape)}"
            )
        for stage in self.stages:
            x = stage(x)
        return x.mean(dim=(2, 3, 4))  # (B, 64)


class FusionHead(nn.Module):
    """``g([z_spa, z32, z64])``: Linear(256→128) → SiLU → Linear(128→1)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FUSION_IN_DIM, FUSION_HIDDEN),
            nn.SiLU(inplace=False),
            nn.Linear(FUSION_HIDDEN, 1),
        )

    def forward(
        self,
        z_spa: torch.Tensor,
        z32: torch.Tensor,
        z64: torch.Tensor,
    ) -> torch.Tensor:
        if z_spa.shape[-1] != SPATIAL_EMBED_DIM:
            raise ValueError(f"z_spa dim {z_spa.shape[-1]} != {SPATIAL_EMBED_DIM}")
        if z32.shape[-1] != FREQ_EMBED_DIM or z64.shape[-1] != FREQ_EMBED_DIM:
            raise ValueError(
                f"z32/z64 must be {FREQ_EMBED_DIM}-d, got "
                f"{z32.shape[-1]}, {z64.shape[-1]}"
            )
        # Broadcast z64 if crop-level (B=1) vs patch batch.
        if z64.shape[0] == 1 and z_spa.shape[0] > 1:
            z64 = z64.expand(z_spa.shape[0], -1)
        elif z64.shape[0] != z_spa.shape[0]:
            if z64.shape[0] == z_spa.shape[0]:
                pass
            else:
                # Allow explicit per-patch already-broadcast z64.
                raise ValueError(
                    f"z64 batch {z64.shape[0]} incompatible with z_spa {z_spa.shape[0]}"
                )
        if z32.shape[0] != z_spa.shape[0]:
            raise ValueError(
                f"z32 batch {z32.shape[0]} != z_spa batch {z_spa.shape[0]}"
            )
        fused = torch.cat([z_spa, z32, z64], dim=-1)
        return self.net(fused).squeeze(-1)


class VariantSF(nn.Module):
    """Spatial + Φ_q + shared f_freq + fusion."""

    def __init__(
        self,
        spatial: Optional[SpatialTrunk] = None,
        *,
        num_groups: int = DEFAULT_NUM_GROUPS,
    ) -> None:
        super().__init__()
        self.spatial = spatial if spatial is not None else SpatialTrunk()
        self.f_freq = SharedMultiScaleEncoder(num_groups=num_groups)
        self.fusion = FusionHead()
        # Fixed Hann windows (buffers, not learnable).
        self.register_buffer(
            "hann32",
            separable_hann_3d(32),
            persistent=True,
        )
        self.register_buffer(
            "hann64",
            separable_hann_3d(64),
            persistent=True,
        )
        # Identity / uninitialized spectral norms (freeze later from train).
        self.spectral_norm32 = SpectralNormalization(channels=2, spatial=32)
        self.spectral_norm64 = SpectralNormalization(channels=2, spatial=64)

    def encode_z32(self, c_patch: torch.Tensor, r_patch: torch.Tensor) -> torch.Tensor:
        s32 = spectral_pair_s_q(c_patch, r_patch, q=32, window=self.hann32)
        s32 = self.spectral_norm32(s32)
        return self.f_freq(s32)

    def encode_z64_crop(self, c_crop: torch.Tensor, r_crop: torch.Tensor) -> torch.Tensor:
        """Crop-level 64³ embedding (broadcast to all local patches of that crop)."""
        s64 = spectral_pair_s_q(c_crop, r_crop, q=64, window=self.hann64)
        s64 = self.spectral_norm64(s64)
        return self.f_freq(s64)

    def embed_spatial(
        self, c: torch.Tensor, r: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.spatial.embed(c, r)

    def forward(
        self,
        c_patch: torch.Tensor,
        r_patch: torch.Tensor,
        *,
        z64: Optional[torch.Tensor] = None,
        c_crop: Optional[torch.Tensor] = None,
        r_crop: Optional[torch.Tensor] = None,
        zero_freq: bool = False,
    ) -> torch.Tensor:
        """Patch energy. Provide crop-level ``z64`` or ``(c_crop, r_crop)``."""
        z_spa = self.spatial.embed(c_patch, r_patch)
        if zero_freq:
            z32 = torch.zeros(
                z_spa.shape[0], FREQ_EMBED_DIM, device=z_spa.device, dtype=z_spa.dtype
            )
            z64_b = torch.zeros(
                z_spa.shape[0], FREQ_EMBED_DIM, device=z_spa.device, dtype=z_spa.dtype
            )
            return self.fusion(z_spa, z32, z64_b)

        z32 = self.encode_z32(c_patch, r_patch)
        if z64 is None:
            if c_crop is None or r_crop is None:
                raise ValueError("VariantSF.forward needs z64 or (c_crop, r_crop)")
            z64 = self.encode_z64_crop(c_crop, r_crop)
        return self.fusion(z_spa, z32, z64)
