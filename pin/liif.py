"""3D LIIF decoder: 3x3x3 unfold, eight-corner local ensemble, optional cell decode.

Coordinate convention: query coords are (B,Q,3) in [-1,1] with (z,y,x) order.
``F.grid_sample`` (5D) receives flipped (x,y,z). Cell channels scale by feature
D/H/W respectively. The local ensemble is adapted from yinboc/liif by
Chen, Liu, and Wang (CVPR 2021), under the BSD-3-Clause license.
Copyright (c) 2020, Yinbo Chen. The PIN authors extended the decoder to 3D.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mlp import MLP


def _unfold3d(feat: torch.Tensor, kernel: int = 3, padding: int = 1) -> torch.Tensor:
    """Gather 3x3x3 neighborhoods into channel dim: (B,C,D,H,W) -> (B,C*27,D,H,W).

    ``F.unfold`` is 2D-only; this pads then concatenates shifted crops.
    Kept for tests; eval/train query uses ``_gather_unfold3d_at`` so the
    full C×27 volume is never materialized (10 GiB at 100³×96).
    """
    b, c, d, h, w = feat.shape
    feat_pad = F.pad(feat, (padding, padding, padding, padding, padding, padding))
    vols = []
    for dz in range(kernel):
        for dy in range(kernel):
            for dx in range(kernel):
                vols.append(feat_pad[:, :, dz : dz + d, dy : dy + h, dx : dx + w])
    return torch.cat(vols, dim=1)


def _nearest_index(coord: torch.Tensor, size: int) -> torch.Tensor:
    """``grid_sample`` nearest index with ``align_corners=False``."""
    unnorm = ((coord + 1) * size - 1) * 0.5
    return torch.floor(unnorm + 0.5).long().clamp(0, size - 1)


def _pad_feat_dhwc(feat: torch.Tensor) -> torch.Tensor:
    """(B,C,D,H,W) → padded (B,D+2,H+2,W+2,C) for 3×3×3 gathers."""
    return F.pad(feat, (1, 1, 1, 1, 1, 1)).permute(0, 2, 3, 4, 1).contiguous()


def _gather_unfold3d_at(
    feat_p: torch.Tensor,
    iz: torch.Tensor,
    iy: torch.Tensor,
    ix: torch.Tensor,
    channels: int,
) -> torch.Tensor:
    """3×3×3 neighborhood at voxels ``(iz,iy,ix)`` from padded DHWC features.

    ``feat_p`` (B,D+2,H+2,W+2,C); indices are in the *unpadded* grid.
    Returns (B,Q,C*27) matching ``grid_sample(nearest)`` on ``_unfold3d(feat)``.
    """
    b, q = iz.shape
    b_idx = torch.arange(b, device=feat_p.device).view(b, 1).expand(b, q)
    out = feat_p.new_empty(b, q, channels * 27)
    off = 0
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                out[:, :, off : off + channels] = feat_p[
                    b_idx, iz + dz, iy + dy, ix + dx
                ]
                off += channels
    return out


def _voxel_centers(
    iz: torch.Tensor,
    iy: torch.Tensor,
    ix: torch.Tensor,
    d: int,
    h: int,
    w: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalized zyx centers of voxels ``(iz,iy,ix)`` (same as ``make_coord``)."""
    z = (iz.to(dtype=dtype) + 0.5) / d * 2 - 1
    y = (iy.to(dtype=dtype) + 0.5) / h * 2 - 1
    x = (ix.to(dtype=dtype) + 0.5) / w * 2 - 1
    return torch.stack((z, y, x), dim=-1)


class LIIF(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int = 3,
        hidden_list: tuple = (256, 256, 256),
        local_ensemble: bool = True,
        feat_unfold: bool = True,
        cell_decode: bool = True,
    ) -> None:
        super().__init__()
        self.local_ensemble = local_ensemble
        self.feat_unfold = feat_unfold
        self.cell_decode = cell_decode

        imnet_in = in_dim
        if feat_unfold:
            imnet_in *= 27
        imnet_in += 3  # relative coord (z,y,x)
        if cell_decode:
            imnet_in += 3
        self.imnet = MLP(imnet_in, out_dim, hidden_list=hidden_list)

    def forward(
        self,
        feat: torch.Tensor,
        coord: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        feat: (B,C,D,H,W)
        coord: (B,Q,3) zyx in [-1,1]
        cell: (B,Q,3) optional
        returns: (B,Q,out_dim)
        """
        b, c, d, h, w = feat.shape
        qn = coord.shape[1]
        b_idx = torch.arange(b, device=feat.device).view(b, 1).expand(b, qn)
        feat_p = _pad_feat_dhwc(feat) if self.feat_unfold else None
        feat_dhwc = None if self.feat_unfold else feat.permute(0, 2, 3, 4, 1)

        if self.local_ensemble:
            vz_lst, vy_lst, vx_lst, eps_shift = [-1, 1], [-1, 1], [-1, 1], 1e-6
        else:
            vz_lst, vy_lst, vx_lst, eps_shift = [0], [0], [0], 0.0

        # Feature-grid half-spacing in normalized coords (z,y,x) ↔ (D,H,W)
        rz = 2 / d / 2
        ry = 2 / h / 2
        rx = 2 / w / 2

        preds = []
        areas = []
        for vz in vz_lst:
            for vy in vy_lst:
                for vx in vx_lst:
                    coord_ = coord.clone()
                    coord_[:, :, 0] += vz * rz + eps_shift
                    coord_[:, :, 1] += vy * ry + eps_shift
                    coord_[:, :, 2] += vx * rx + eps_shift
                    coord_.clamp_(-1 + 1e-6, 1 - 1e-6)

                    iz = _nearest_index(coord_[..., 0], d)
                    iy = _nearest_index(coord_[..., 1], h)
                    ix = _nearest_index(coord_[..., 2], w)
                    del coord_
                    q_coord = _voxel_centers(iz, iy, ix, d, h, w, dtype=feat.dtype)

                    if self.feat_unfold:
                        q_feat = _gather_unfold3d_at(feat_p, iz, iy, ix, c)
                    else:
                        q_feat = feat_dhwc[b_idx, iz, iy, ix]
                    del iz, iy, ix

                    rel_coord = coord - q_coord
                    del q_coord
                    rel_coord[:, :, 0] *= d
                    rel_coord[:, :, 1] *= h
                    rel_coord[:, :, 2] *= w
                    inp = torch.cat([q_feat, rel_coord], dim=-1)
                    del q_feat

                    if self.cell_decode:
                        if cell is None:
                            raise ValueError("cell_decode=True requires cell tensor")
                        rel_cell = cell.clone()
                        rel_cell[:, :, 0] *= d
                        rel_cell[:, :, 1] *= h
                        rel_cell[:, :, 2] *= w
                        inp = torch.cat([inp, rel_cell], dim=-1)
                        del rel_cell

                    bs, q = coord.shape[:2]
                    pred = self.imnet(inp.view(bs * q, -1)).view(bs, q, -1)
                    del inp
                    preds.append(pred)
                    area = torch.abs(
                        rel_coord[:, :, 0] * rel_coord[:, :, 1] * rel_coord[:, :, 2]
                    )
                    del rel_coord
                    areas.append(area + 1e-9)

        tot_area = torch.stack(areas).sum(dim=0)
        if self.local_ensemble:
            # Swap areas so nearer corner gets larger weight (LIIF convention).
            # Loop order vz×vy×vx with [-1,1]^3 → indices 0..7; opposite = 7-i.
            areas[0], areas[7] = areas[7], areas[0]
            areas[1], areas[6] = areas[6], areas[1]
            areas[2], areas[5] = areas[5], areas[2]
            areas[3], areas[4] = areas[4], areas[3]

        ret = 0
        for pred, area in zip(preds, areas):
            ret = ret + pred * (area / tot_area).unsqueeze(-1)
        return ret
