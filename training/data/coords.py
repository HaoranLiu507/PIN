# Coordinate construction adapted from yinboc/liif (BSD-3-Clause).
# Copyright (c) 2020, Yinbo Chen. The PIN authors extended it to 3D volume queries.

"""Coordinate and cell utilities for continuous INR-SR querying.

Coords are normalized pixel-/voxel-center positions in [-1, 1].
- 2D: last-dim order (y, x) = (row, col), matching LIIF-style local ensemble.
  Callers must ``.flip(-1)`` before ``F.grid_sample`` (expects x, y).
- 3D: last-dim order (z, y, x), consistent with ``make_coord`` axis order.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch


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


def make_cell(
    h: int,
    w: int,
    batch: int = 1,
    n_queries: Optional[int] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-query cell size in normalized coords: ``2/H`` (y) and ``2/W`` (x).

    Shape ``(B, Q, 2)``. If ``n_queries`` is None, Q = H * W.
    """
    q = n_queries if n_queries is not None else h * w
    cell = torch.ones(batch, q, 2, device=device, dtype=dtype)
    cell[..., 0] *= 2.0 / float(h)
    cell[..., 1] *= 2.0 / float(w)
    return cell


def to_grid_sample(coord_yx: torch.Tensor) -> torch.Tensor:
    """Convert (..., 2) yx coords to grid_sample xy order."""
    return coord_yx.flip(-1)


def random_sample_coords(
    hr: torch.Tensor,
    n_samples: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample random HR pixel centers and RGB/gray values.

    Parameters
    ----------
    hr : (B, C, H, W) in [0, 1]
    n_samples : number of query points Q

    Returns
    -------
    coords : (B, Q, 2) yx in [-1, 1]
    rgb : (B, Q, C)
    cell : (B, Q, 2)
    """
    b, c, h, w = hr.shape
    device = hr.device
    # Uniform continuous sample in pixel space then map to normalized centers
    if generator is not None:
        ys = torch.rand(b, n_samples, device=device, generator=generator) * h
        xs = torch.rand(b, n_samples, device=device, generator=generator) * w
    else:
        ys = torch.rand(b, n_samples, device=device) * h
        xs = torch.rand(b, n_samples, device=device) * w

    # Continuous coords at fractional pixel positions -> [-1, 1]
    coord_y = (ys / h) * 2.0 - 1.0
    coord_x = (xs / w) * 2.0 - 1.0
    coords = torch.stack([coord_y, coord_x], dim=-1)

    # Nearest integer pixel for GT (clamp)
    yi = ys.long().clamp(0, h - 1)
    xi = xs.long().clamp(0, w - 1)
    # Gather: hr is B,C,H,W
    batch_ix = torch.arange(b, device=device).view(b, 1).expand(b, n_samples)
    rgb = hr[batch_ix, :, yi, xi]  # (B, Q, C) — careful indexing

    # Fix gather: hr[b, :, yi, xi] with advanced indexing
    # Using the above: hr[batch_ix, :, yi, xi] doesn't work as intended for C.
    rgb = hr.permute(0, 2, 3, 1)  # B,H,W,C
    rgb = rgb[batch_ix, yi, xi, :]  # B,Q,C

    cell = make_cell(h, w, batch=b, n_queries=n_samples, device=device, dtype=hr.dtype)
    return coords, rgb, cell


def full_image_coords(
    h: int,
    w: int,
    batch: int = 1,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense pixel-center coords and cells for a full HxW grid.

    Returns coords (B, H*W, 2), cell (B, H*W, 2).
    """
    coord = make_coord((h, w), flatten=True, device=device, dtype=dtype)
    coords = coord.unsqueeze(0).expand(batch, -1, -1).contiguous()
    cell = make_cell(h, w, batch=batch, n_queries=h * w, device=device, dtype=dtype)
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


def random_sample_coords3d(
    hr: torch.Tensor,
    n_samples: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample random HR voxel centers and channel values.

    Parameters
    ----------
    hr : (B, C, D, H, W) in [0, 1]
    n_samples : number of query points Q

    Returns
    -------
    coords : (B, Q, 3) zyx in [-1, 1]
    rgb : (B, Q, C)
    cell : (B, Q, 3)
    """
    b, c, d, h, w = hr.shape
    device = hr.device
    if generator is not None:
        zs = torch.rand(b, n_samples, device=device, generator=generator) * d
        ys = torch.rand(b, n_samples, device=device, generator=generator) * h
        xs = torch.rand(b, n_samples, device=device, generator=generator) * w
    else:
        zs = torch.rand(b, n_samples, device=device) * d
        ys = torch.rand(b, n_samples, device=device) * h
        xs = torch.rand(b, n_samples, device=device) * w

    coord_z = (zs / d) * 2.0 - 1.0
    coord_y = (ys / h) * 2.0 - 1.0
    coord_x = (xs / w) * 2.0 - 1.0
    coords = torch.stack([coord_z, coord_y, coord_x], dim=-1)

    zi = zs.long().clamp(0, d - 1)
    yi = ys.long().clamp(0, h - 1)
    xi = xs.long().clamp(0, w - 1)
    batch_ix = torch.arange(b, device=device).view(b, 1).expand(b, n_samples)
    rgb = hr.permute(0, 2, 3, 4, 1)  # B,D,H,W,C
    rgb = rgb[batch_ix, zi, yi, xi, :]  # B,Q,C

    cell = make_cell3d(
        d, h, w, batch_size=b, n_queries=n_samples, device=device, dtype=hr.dtype
    )
    return coords, rgb, cell


def full_volume_coords(
    d: int,
    h: int,
    w: int,
    batch_size: int = 1,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense voxel-center coords and cells for a full DxHxW grid.

    Returns coords (B, D*H*W, 3), cell (B, D*H*W, 3) in zyx order.

    Warning: allocates the full grid. Prefer ``volume_slab_coords`` for large
    volumes (eval streaming) to avoid OOM.
    """
    coord = make_coord((d, h, w), flatten=True, device=device, dtype=dtype)
    coords = coord.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    cell = make_cell3d(
        d, h, w, batch_size=batch_size, n_queries=d * h * w, device=device, dtype=dtype
    )
    return coords, cell


def volume_slab_coords(
    d: int,
    h: int,
    w: int,
    z0: int,
    dz: int,
    batch_size: int = 1,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense coords/cells for voxels ``[z0:z0+dz, :, :]`` in a DxHxW volume.

    Normalization matches ``full_volume_coords`` (full-volume extent), so slabs
    may be queried independently and written back along z.
    Returns coords (B, dz*H*W, 3), cell (B, dz*H*W, 3) in zyx order.
    """
    return volume_block_coords(
        d,
        h,
        w,
        z0,
        dz,
        0,
        h,
        0,
        w,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )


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


def choose_volume_slab_depth(
    hr_d: int,
    hr_h: int,
    hr_w: int,
    chunk_size: int,
    *,
    max_slab_points: Optional[int] = None,
) -> int:
    """Pick z-slab depth so slab voxels ≈ a few query chunks (never full D*H*W)."""
    plane = max(1, int(hr_h) * int(hr_w))
    if max_slab_points is None:
        max_slab_points = max(int(chunk_size) * 4, plane)
    max_slab_points = max(int(max_slab_points), plane)
    return max(1, min(int(hr_d), max_slab_points // plane))


def chunk_indices(n: int, chunk_size: int) -> Sequence[Tuple[int, int]]:
    """Yield (start, end) index pairs for chunked querying."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
