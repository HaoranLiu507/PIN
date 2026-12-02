"""Scale-aware FFT anti-grid loss on dense SR flats.

Penalizes spectral energy near periods ``{scale, scale/2}`` (and period-2
checker when ``scale >= 2``) on low local-variance regions. Scale comes from
the caller (batch / model) — never hardcoded.
"""

from __future__ import annotations

from typing import List, Sequence, Union

import torch
import torch.nn.functional as F

Tensor = torch.Tensor
ScaleLike = Union[float, int, Tensor]


def _as_scale(scale: ScaleLike) -> float:
    if torch.is_tensor(scale):
        return float(scale.detach().reshape(-1)[0].item())
    return float(scale)


def _target_periods(scale: float) -> List[float]:
    """Periods (pixels) for anti-grid bins: s, s/2 (if >=2), and period-2 checker."""
    s = float(scale)
    if s < 1.0:
        raise ValueError(f"scale must be >= 1, got {s}")
    periods: List[float] = [s]
    half = s / 2.0
    if half >= 2.0 - 1e-8:
        periods.append(half)
    if s >= 2.0 - 1e-8 and all(abs(p - 2.0) > 1e-6 for p in periods):
        periods.append(2.0)
    # Unique, stable order
    out: List[float] = []
    for p in periods:
        if all(abs(p - q) > 1e-6 for q in out):
            out.append(p)
    return out


def _box_mean(x: Tensor, win: int) -> Tensor:
    """Same-size box mean via depthwise conv (reflect pad)."""
    if win < 2:
        raise ValueError(f"win must be >= 2, got {win}")
    b, c, h, w = x.shape
    pad = win // 2
    # Reflect pad then crop to original size when even kernels grow by 1.
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    weight = x.new_ones(c, 1, win, win) / float(win * win)
    y = F.conv2d(x_pad, weight, groups=c)
    if y.shape[-2:] != (h, w):
        y = y[..., :h, :w]
    return y


def _soft_flat_mask(sr: Tensor, *, flat_frac: float, win: int) -> Tensor:
    """Soft low-variance mask in ``(B,1,H,W)``; quantile threshold is stop-grad."""
    if not (0.0 < float(flat_frac) < 1.0):
        raise ValueError(f"flat_frac must be in (0,1), got {flat_frac}")
    # Gray for variance: mean over channels
    gray = sr.mean(dim=1, keepdim=True)
    mean = _box_mean(gray, win)
    mean2 = _box_mean(gray * gray, win)
    var = (mean2 - mean * mean).clamp_min(0.0)

    b = var.shape[0]
    flat = var.flatten(1)  # (B, H*W)
    # torch.quantile needs float32/64
    thr = torch.quantile(flat.float(), float(flat_frac), dim=1).to(dtype=var.dtype)
    thr = thr.view(b, 1, 1, 1).detach()
    # Softstep around the quantile; scale tau with typical variance magnitude.
    tau = (thr.abs().mean() * 0.1 + 1e-6).detach()
    soft = torch.sigmoid((thr - var) / tau)
    # Down-weight empty / saturated padding (stop-grad gate).
    gate = ((gray > 0.02) & (gray < 0.98)).to(dtype=sr.dtype).detach()
    return soft * gate


def _freq_bin_masks(
    h: int,
    w: int,
    periods: Sequence[float],
    *,
    device: torch.device,
    dtype: torch.dtype,
    half_width: float = 0.75,
) -> Tensor:
    """Boolean-ish float mask ``(H,W)`` over axial + radial bins near target freqs."""
    fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=dtype).view(h, 1)
    fx = torch.fft.fftfreq(w, d=1.0, device=device, dtype=dtype).view(1, w)
    fr = torch.sqrt(fy * fy + fx * fx)
    # Bin spacing (approx) for soft neighborhood width.
    dfy = 1.0 / float(h)
    dfx = 1.0 / float(w)
    df = max(dfy, dfx)
    width = float(half_width) * df

    mask = torch.zeros(h, w, device=device, dtype=dtype)
    for p in periods:
        f = 1.0 / float(p)
        if f <= 0 or f > 0.5 + 1e-6:
            continue
        # Axial: (fy≈±f, fx≈0) and (fx≈±f, fy≈0)
        axial_y = (fy.abs() - f).abs() <= width
        axial_x = (fx.abs() - f).abs() <= width
        near_dc_x = fx.abs() <= width
        near_dc_y = fy.abs() <= width
        mask = mask + (axial_y & near_dc_x).to(dtype)
        mask = mask + (axial_x & near_dc_y).to(dtype)
        # Radial ring at |f|
        ring = (fr - f).abs() <= width
        # Exclude very-low-freq DC neighborhood already covered loosely
        mask = mask + ring.to(dtype)

    # Exclude DC bin itself.
    mask[0, 0] = 0.0
    return mask.clamp(0.0, 1.0)


def antigrid_fft_flat(
    sr: Tensor,
    scale: ScaleLike,
    *,
    flat_frac: float = 0.2,
    win: int = 16,
) -> Tensor:
    """Scalar anti-grid loss: FFT energy at ``f=k/s`` on soft flat mask.

    Parameters
    ----------
    sr :
        Dense SR ``(B,C,H,W)``, values typically in ``[0,1]``.
    scale :
        Upsampling scale from batch/model (not hardcoded).
    flat_frac :
        Quantile of local variance treated as flat (soft).
    win :
        Local-variance window size.

    Returns
    -------
    Tensor
        Scalar (0-dim) loss, differentiable w.r.t. ``sr``.
    """
    if sr.ndim != 4:
        raise ValueError(f"sr must be (B,C,H,W), got {tuple(sr.shape)}")
    s = _as_scale(scale)
    periods = _target_periods(s)
    win_i = int(win)
    if win_i < 2:
        raise ValueError(f"antigrid win must be >= 2, got {win_i}")

    # Soft flat weights; threshold detached so primary grads flow via FFT path.
    soft = _soft_flat_mask(sr, flat_frac=float(flat_frac), win=win_i)
    soft_w = soft.detach()

    # Mean-center per sample on weighted flats (high-pass-ish).
    gray = sr.mean(dim=1, keepdim=True)
    wsum = soft_w.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    mu = (gray * soft_w).sum(dim=(-2, -1), keepdim=True) / wsum
    centered = (gray - mu) * soft_w

    # FFT in fp32 for stability under AMP.
    x = centered.float()
    spec = torch.fft.fft2(x, norm="ortho")
    mag = torch.abs(spec)
    mag = torch.log1p(mag)

    b, _, h, w = x.shape
    freq_m = _freq_bin_masks(
        h, w, periods, device=x.device, dtype=x.dtype
    )
    # Broadcast over batch
    freq_m = freq_m.view(1, 1, h, w)
    denom = freq_m.sum().clamp_min(1.0)
    # Average target-bin energy over batch
    energy = (mag * freq_m).sum(dim=(-2, -1)) / denom  # (B,1)
    # Normalize lightly by flat mass so empty masks don't explode.
    flat_mass = soft_w.mean(dim=(-2, -1)).clamp_min(1e-3)  # (B,1)
    loss = (energy / flat_mass).mean()
    return loss.to(dtype=sr.dtype)
