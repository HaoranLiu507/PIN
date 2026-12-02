# Coordinate construction adapted from yinboc/liif (BSD-3-Clause).
# Copyright (c) 2020, Yinbo Chen. The PIN authors extended it to 3D volume queries.

from __future__ import annotations
from typing import Optional, Tuple
import torch

def volume_block_coords(
    d: int,
    h: int,
    w: int,
    z0: int,
    dz: int,
    y0: int,
    dy: int,
    x0: int,
    dx: int,
    batch_size: int = 1,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense coords/cells for voxels ``[z0:z0+dz, y0:y0+dy, x0:x0+dx]``.

    Normalization matches ``full_volume_coords`` over the full ``(d,h,w)``
    extent (typically a padded LR-tile's HR FOV), so blocks can be queried
    independently and written back into that local grid.
    Returns coords (B, dz*dy*dx, 3), cell (B, dz*dy*dx, 3) in zyx order.
    """
    if min(dz, dy, dx) < 1:
        raise ValueError(f"block sizes must be >= 1, got dz={dz} dy={dy} dx={dx}")
    if z0 < 0 or z0 + dz > d:
        raise ValueError(f"z-block [{z0}:{z0 + dz}) out of range for D={d}")
    if y0 < 0 or y0 + dy > h:
        raise ValueError(f"y-block [{y0}:{y0 + dy}) out of range for H={h}")
    if x0 < 0 or x0 + dx > w:
        raise ValueError(f"x-block [{x0}:{x0 + dx}) out of range for W={w}")
    z_seq = make_coord((d,), flatten=True, device=device, dtype=dtype)[:, 0]
    y_seq = make_coord((h,), flatten=True, device=device, dtype=dtype)[:, 0]
    x_seq = make_coord((w,), flatten=True, device=device, dtype=dtype)[:, 0]
    zz = z_seq[z0 : z0 + dz]
    yy = y_seq[y0 : y0 + dy]
    xx = x_seq[x0 : x0 + dx]
    # meshgrid ij → (dz, dy, dx, 3)
    grid = torch.stack(
        torch.meshgrid(zz, yy, xx, indexing="ij"),
        dim=-1,
    ).reshape(dz * dy * dx, 3)
    coords = grid.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    cell = make_cell3d(
        d,
        h,
        w,
        batch_size=batch_size,
        n_queries=dz * dy * dx,
        device=device,
        dtype=dtype,
    )
    return coords, cell


def make_cell3d(
    d: int,
    h: int,
    w: int,
    batch_size: int = 1,
    n_queries: Optional[int] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-query cell size in normalized coords: ``2/D``, ``2/H``, ``2/W`` (z,y,x).

    Shape ``(B, Q, 3)``. If ``n_queries`` is None, Q = D * H * W.
    """
    q = n_queries if n_queries is not None else d * h * w
    cell = torch.ones(batch_size, q, 3, device=device, dtype=dtype)
    cell[..., 0] *= 2.0 / float(d)
    cell[..., 1] *= 2.0 / float(h)
    cell[..., 2] *= 2.0 / float(w)
    return cell


def make_coord(
    shape: Sequence[int],
    ranges: Optional[Sequence[Tuple[float, float]]] = None,
    flatten: bool = True,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build coordinates at grid centers for spatial shape ``(H, W, ...)``.

    Returns
    -------
    Tensor of shape ``(N, D)`` if flatten else ``(*shape, D)`` where D=len(shape).
    Channel order follows axis order: for 2D, ``[..., 0]=y``, ``[..., 1]=x``.
    """
    coord_seqs = []
    for i, n in enumerate(shape):
        if ranges is None:
            v0, v1 = -1.0, 1.0
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n, device=device, dtype=dtype)
        coord_seqs.append(seq)
    # indexing='ij' keeps axis order aligned with shape (H, W)
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing="ij"), dim=-1)
    if flatten:
        ret = ret.reshape(-1, ret.shape[-1])
    return ret
