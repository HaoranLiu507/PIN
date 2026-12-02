from __future__ import annotations
from typing import Optional
import torch
from .coords import volume_block_coords

def preds_to_volume(
    pred: torch.Tensor,
    d: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """Reshape (B,Q,C) dense query to (B,C,D,H,W). Requires Q==D*H*W in z-y-x order."""
    b, q, c = pred.shape
    if q != d * h * w:
        raise ValueError(f"Cannot reshape Q={q} to DxHxW={d}x{h}x{w}")
    return pred.view(b, d, h, w, c).permute(0, 4, 1, 2, 3).contiguous()


def _hann_weights_3d(
    d: int,
    h: int,
    w: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Separable 3D Hann over an HR core write region, shape (d, h, w)."""
    wd = _hann_window_1d(d, device=device, dtype=dtype).view(int(d), 1, 1)
    wh = _hann_window_1d(h, device=device, dtype=dtype).view(1, int(h), 1)
    ww = _hann_window_1d(w, device=device, dtype=dtype).view(1, 1, int(w))
    return wd * wh * ww


def _tile_blend_weight_floor(dtype: torch.dtype) -> float:
    """acc/weight divide floor: ``finfo.tiny`` (fp32 ~1.175e-38).

    Production ``tile_lr=96``, ``fixed_scale=4`` → HR core 384. Separable 3D
    Hann corner is ~(hann_window(386)[1])^3 ≈ 3e-13, below 1e-12. Volume
    corners are single-tile, so a 1e-12 floor would return ~0.295 v instead
    of v. ``tiny`` is well below that corner and still avoids 0/0.
    """
    return float(torch.finfo(dtype).tiny)


@torch.no_grad()
def query_full_volume_tiled(
    model: torch.nn.Module,
    lr: torch.Tensor,
    hr_d: int,
    hr_h: int,
    hr_w: int,
    chunk_size: int = 4096,
    tile_lr: int = 96,
    tile_overlap: int = 8,
    tile_halo: int = 2,
    tile_blend: str = "hann",
    slab_depth: Optional[int] = None,
    out_device: Optional[torch.device] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Full HR volume via LR patch tiles (peak VRAM ≈ one tile's feat + query).

    ``gen_feat`` runs only on each LR tile (+ ``tile_halo`` context), never on
    the full REG. When ``tile_overlap`` > 0, overlapping HR writes are fused
    with a per-tile separable 3D Hann window (``tile_blend="hann"``, default)
    or an unweighted average (``tile_blend="mean"``). ``tile_overlap == 0``
    overwrites with ``copy_`` and ignores ``tile_blend``. ``lr`` may stay on
    CPU; only the current tile is moved to ``device``.

    Returns (B,C,D,H,W) in [0,1] on ``out_device`` (default CPU for large grids).
    """
    if lr.dim() != 5:
        raise ValueError(f"lr must be (B,C,D,H,W), got shape {tuple(lr.shape)}")
    b, _, lr_d, lr_h, lr_w = (int(x) for x in lr.shape)
    if hr_d % lr_d or hr_h % lr_h or hr_w % lr_w:
        raise ValueError(
            f"HR {(hr_d, hr_h, hr_w)} must be integer scale of LR {(lr_d, lr_h, lr_w)}"
        )
    scale_z, scale_y, scale_x = hr_d // lr_d, hr_h // lr_h, hr_w // lr_w
    if not (scale_z == scale_y == scale_x):
        raise ValueError(
            f"anisotropic scale not supported: {(scale_z, scale_y, scale_x)}"
        )
    scale = int(scale_z)

    tile_lr = max(1, int(tile_lr))
    tile_overlap = max(0, int(tile_overlap))
    tile_halo = max(0, int(tile_halo))
    blend = str(tile_blend).strip().lower()
    if blend not in ("hann", "mean"):
        raise ValueError(
            f"tile_blend must be 'hann' or 'mean', got {tile_blend!r}"
        )
    if tile_overlap >= tile_lr:
        raise ValueError(f"tile_overlap ({tile_overlap}) must be < tile_lr ({tile_lr})")
    stride = tile_lr - tile_overlap

    compute = device if device is not None else lr.device
    n_vox = int(hr_d) * int(hr_h) * int(hr_w)
    if out_device is None:
        out_device = compute if n_vox <= 2_000_000 else torch.device("cpu")

    c_out = int(getattr(model, "out_channels", lr.shape[1]))
    # Accumulate on out_device; float32 is enough for overlap averaging.
    use_blend = tile_overlap > 0
    if use_blend:
        acc = torch.zeros(
            b, c_out, hr_d, hr_h, hr_w, device=out_device, dtype=torch.float32
        )
        weight = torch.zeros(
            1, 1, hr_d, hr_h, hr_w, device=out_device, dtype=torch.float32
        )
    else:
        out = torch.empty(
            b, c_out, hr_d, hr_h, hr_w, device=out_device, dtype=torch.float32
        )

    use_feat = hasattr(model, "query_chunk") and hasattr(model, "gen_feat")
    prev_chunk = None
    if use_feat:
        prev_chunk = model.query_chunk
        if not prev_chunk:
            model.query_chunk = int(chunk_size)

    def _starts(length: int) -> List[int]:
        if length <= tile_lr:
            return [0]
        xs = list(range(0, length - tile_lr + 1, stride))
        last = length - tile_lr
        if xs[-1] != last:
            xs.append(last)
        return xs

    # Keep each query slab ≤ one chunk so local_ensemble buffers stay bounded.
    def _tile_slab_depth(d_core: int, h_core: int, w_core: int) -> int:
        if slab_depth is not None:
            return max(1, min(int(slab_depth), int(d_core)))
        plane = max(1, int(h_core) * int(w_core))
        return max(1, min(int(d_core), max(1, int(chunk_size) // plane)))

    try:
        for z0 in _starts(lr_d):
            td = min(tile_lr, lr_d - z0)
            for y0 in _starts(lr_h):
                th = min(tile_lr, lr_h - y0)
                for x0 in _starts(lr_w):
                    tw = min(tile_lr, lr_w - x0)
                    # Halo-padded LR crop (clipped at volume edges).
                    pz0 = max(0, z0 - tile_halo)
                    py0 = max(0, y0 - tile_halo)
                    px0 = max(0, x0 - tile_halo)
                    pz1 = min(lr_d, z0 + td + tile_halo)
                    py1 = min(lr_h, y0 + th + tile_halo)
                    px1 = min(lr_w, x0 + tw + tile_halo)

                    lr_tile = lr[:, :, pz0:pz1, py0:py1, px0:px1].to(
                        compute, non_blocking=False
                    )
                    pad_hd = (pz1 - pz0) * scale
                    pad_hh = (py1 - py0) * scale
                    pad_hw = (px1 - px0) * scale
                    # Core HR write region (global) and offset inside padded FOV.
                    hz0, hz1 = z0 * scale, (z0 + td) * scale
                    hy0, hy1 = y0 * scale, (y0 + th) * scale
                    hx0, hx1 = x0 * scale, (x0 + tw) * scale
                    lz0 = hz0 - pz0 * scale
                    ly0 = hy0 - py0 * scale
                    lx0 = hx0 - px0 * scale
                    d_core = hz1 - hz0
                    h_core = hy1 - hy0
                    w_core = hx1 - hx0
                    win3d = None
                    if use_blend and blend == "hann":
                        win3d = _hann_weights_3d(
                            d_core,
                            h_core,
                            w_core,
                            device=out_device,
                            dtype=torch.float32,
                        )

                    sd = _tile_slab_depth(d_core, h_core, w_core)
                    # Subdivide YX so each query block has ≤ chunk_size voxels.
                    plane_budget = max(1, int(chunk_size) // max(1, sd))
                    if h_core * w_core <= plane_budget:
                        y_step, x_step = h_core, w_core
                    else:
                        # Prefer near-square patches.
                        side = max(1, int(plane_budget**0.5))
                        y_step = min(h_core, side)
                        x_step = min(w_core, max(1, plane_budget // y_step))

                    feat = None
                    if use_feat:
                        feat = model.gen_feat(lr_tile)
                        # Release encoder workspace so the query chunk can be large.
                        if compute.type == "cuda":
                            torch.cuda.empty_cache()

                    try:
                        for zs in range(0, d_core, sd):
                            dz = min(sd, d_core - zs)
                            for ys in range(0, h_core, y_step):
                                dy = min(y_step, h_core - ys)
                                for xs in range(0, w_core, x_step):
                                    dx = min(x_step, w_core - xs)
                                    coords, cell = volume_block_coords(
                                        pad_hd,
                                        pad_hh,
                                        pad_hw,
                                        lz0 + zs,
                                        dz,
                                        ly0 + ys,
                                        dy,
                                        lx0 + xs,
                                        dx,
                                        batch_size=b,
                                        device=compute,
                                        dtype=lr_tile.dtype,
                                    )
                                    if use_feat:
                                        pred = model.query(feat, coords, cell)
                                    else:
                                        outs = []
                                        for s in range(
                                            0, coords.shape[1], int(chunk_size)
                                        ):
                                            e = min(
                                                s + int(chunk_size), coords.shape[1]
                                            )
                                            outs.append(
                                                model(
                                                    lr_tile,
                                                    coords[:, s:e],
                                                    cell[:, s:e],
                                                )
                                            )
                                        pred = torch.cat(outs, dim=1)
                                    slab = (
                                        preds_to_volume(pred, dz, dy, dx)
                                        .float()
                                        .clamp(0.0, 1.0)
                                        .to(out_device, dtype=torch.float32)
                                    )
                                    del coords, cell, pred
                                    gz0, gz1 = hz0 + zs, hz0 + zs + dz
                                    gy0, gy1 = hy0 + ys, hy0 + ys + dy
                                    gx0, gx1 = hx0 + xs, hx0 + xs + dx
                                    if use_blend:
                                        if blend == "hann":
                                            w_slab = win3d[
                                                zs : zs + dz,
                                                ys : ys + dy,
                                                xs : xs + dx,
                                            ]
                                            acc[
                                                :, :, gz0:gz1, gy0:gy1, gx0:gx1
                                            ] += slab * w_slab
                                            weight[
                                                :, :, gz0:gz1, gy0:gy1, gx0:gx1
                                            ] += w_slab
                                        else:
                                            acc[
                                                :, :, gz0:gz1, gy0:gy1, gx0:gx1
                                            ] += slab
                                            weight[
                                                :, :, gz0:gz1, gy0:gy1, gx0:gx1
                                            ] += 1.0
                                    else:
                                        out[
                                            :, :, gz0:gz1, gy0:gy1, gx0:gx1
                                        ].copy_(slab)
                                    del slab
                    finally:
                        if feat is not None:
                            del feat
                        del lr_tile
                        if compute.type == "cuda":
                            torch.cuda.empty_cache()
    finally:
        if use_feat and prev_chunk is not None:
            model.query_chunk = prev_chunk
        if compute.type == "cuda":
            torch.cuda.empty_cache()

    if use_blend:
        out = (
            acc / weight.clamp_min(_tile_blend_weight_floor(weight.dtype))
        ).clamp(0.0, 1.0)
        del acc, weight
        return out
    return out.clamp(0.0, 1.0)


def _hann_window_1d(
    n: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Length-``n`` Hann with strictly positive samples (no zero endpoints)."""
    n = int(n)
    if n < 1:
        raise ValueError(f"Hann length must be >= 1, got {n}")
    # Drop periodic=False zeros at both ends so a single-tile border voxel
    # still has w > 0 (otherwise acc/weight is 0/0).
    w = torch.hann_window(n + 2, periodic=False, device=device, dtype=dtype)[
        1:-1
    ]
    return w.clamp_min(1e-8)
