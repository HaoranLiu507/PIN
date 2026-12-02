"""Compact 3D RDN encoder without upsampling head (LIIF-style feature backbone).

Conv3d twin of ``models.encoders.rdn.RDN``. Adapted conceptually from Zhang et al.
RDN / yinboc LIIF encoder usage; reimplemented compactly — not a vendor copy.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, growth, 3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.act(self.conv(x))], dim=1)


class RDB(nn.Module):
    def __init__(self, n_feats: int, growth: int, n_layers: int) -> None:
        super().__init__()
        channels = n_feats
        layers = []
        for _ in range(n_layers):
            layers.append(DenseLayer(channels, growth))
            channels += growth
        self.layers = nn.Sequential(*layers)
        self.lff = nn.Conv3d(channels, n_feats, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lff(self.layers(x)) + x


class RDN(nn.Module):
    """Residual Dense Network 3D feature encoder (no upsample).

    Parameters mirror common LIIF RDN settings with a lean default.
    Input/output tensors are ``(B, C, D, H, W)``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_feats: int = 64,
        growth: int = 64,
        n_blocks: int = 8,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.sfe1 = nn.Conv3d(in_channels, n_feats, 3, padding=1)
        self.sfe2 = nn.Conv3d(n_feats, n_feats, 3, padding=1)
        self.rdbs = nn.ModuleList(
            [RDB(n_feats, growth, n_layers) for _ in range(n_blocks)]
        )
        self.gff = nn.Sequential(
            nn.Conv3d(n_feats * n_blocks, n_feats, 1),
            nn.Conv3d(n_feats, n_feats, 3, padding=1),
        )
        self.out_dim = n_feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.sfe1(x)
        x = self.sfe2(f0)
        feats = []
        for rdb in self.rdbs:
            x = rdb(x)
            feats.append(x)
        x = self.gff(torch.cat(feats, dim=1)) + f0
        return x
