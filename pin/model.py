"""Baseline continuous volumetric INR-SR: 3D encoder + 3D LIIF decoder.

Public API: forward(lr, coords, cell=None) -> pred (B,Q,C)
  lr: (B,C,D,H,W)
  coords: (B,Q,3) zyx in [-1,1]
  cell: (B,Q,3) optional when cell_decode
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .liif import LIIF
from .rdn import RDN


def build_encoder3d(
    name: str,
    in_channels: int,
    n_feats: int = 64,
    **kwargs,
) -> nn.Module:
    name = name.lower()
    if name == "rdn":
        return RDN(
            in_channels=in_channels,
            n_feats=n_feats,
            growth=int(kwargs.get("growth", n_feats)),
            n_blocks=int(kwargs.get("n_blocks", 8)),
            n_layers=int(kwargs.get("n_layers", 4)),
        )
    raise ValueError("PIN uses the RDN encoder")


class BaselineINR3D(nn.Module):
    """3D encoder (RDN/EDSR) + 3D LIIF decoder."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Optional[int] = None,
        encoder: str = "rdn",
        n_feats: int = 64,
        hidden_list: tuple = (256, 256, 256),
        local_ensemble: bool = True,
        feat_unfold: bool = True,
        cell_decode: bool = True,
        query_chunk: int = 0,
        **enc_kwargs,
    ) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.encoder = build_encoder3d(encoder, in_channels, n_feats=n_feats, **enc_kwargs)
        self.decoder = LIIF(
            in_dim=self.encoder.out_dim,
            out_dim=out_channels,
            hidden_list=tuple(hidden_list),
            local_ensemble=local_ensemble,
            feat_unfold=feat_unfold,
            cell_decode=cell_decode,
        )
        self.cell_decode = cell_decode
        self.query_chunk = int(query_chunk)
        self.out_channels = out_channels

    def gen_feat(self, lr: torch.Tensor) -> torch.Tensor:
        return self.encoder(lr)

    def query(
        self,
        feat: torch.Tensor,
        coords: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        chunk = self.query_chunk
        if chunk and chunk > 0 and coords.shape[1] > chunk:
            outs = []
            for s in range(0, coords.shape[1], chunk):
                e = min(s + chunk, coords.shape[1])
                c = cell[:, s:e] if cell is not None else None
                outs.append(self.decoder(feat, coords[:, s:e], c))
            return torch.cat(outs, dim=1)
        return self.decoder(feat, coords, cell)

    def forward(
        self,
        lr: torch.Tensor,
        coords: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        lr: (B,C,D,H,W)
        coords: (B,Q,3) normalized voxel centers in [-1,1], (z,y,x)
        cell: (B,Q,3) optional
        returns pred: (B,Q,C)
        """
        feat = self.gen_feat(lr)
        return self.query(feat, coords, cell)
