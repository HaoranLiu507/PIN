"""Stage-A extra degradation losses: Laplacian, band-limited FFT, negatives."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from measurement_negatives import (
    DEFAULT_NEG_GRID_AMP,
    DEFAULT_NEG_NOISE_STD,
    make_negative_hr,
)


def laplacian_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 between discrete Laplacians of dense 2D or 3D maps.

    4D ``(B,C,H,W)``: 3×3 five-point ``[[0,1,0],[1,-4,1],[0,1,0]]`` via conv2d.
    5D ``(B,C,D,H,W)``: 7-point (face neighbors, center −6) via conv3d, pad 1.
    """
    if pred.ndim == 4:
        # [[0, 1, 0], [1, -4, 1], [0, 1, 0]] per channel via depthwise conv.
        kernel = pred.new_tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]
        ).view(1, 1, 3, 3)
        c = pred.shape[1]
        weight = kernel.expand(c, 1, 3, 3)
        p_lap = F.conv2d(pred, weight, padding=1, groups=c)
        t_lap = F.conv2d(target, weight, padding=1, groups=c)
        return F.l1_loss(p_lap, t_lap)
    if pred.ndim == 5:
        kernel = pred.new_zeros(1, 1, 3, 3, 3)
        kernel[0, 0, 1, 1, 1] = -6.0
        kernel[0, 0, 0, 1, 1] = 1.0
        kernel[0, 0, 2, 1, 1] = 1.0
        kernel[0, 0, 1, 0, 1] = 1.0
        kernel[0, 0, 1, 2, 1] = 1.0
        kernel[0, 0, 1, 1, 0] = 1.0
        kernel[0, 0, 1, 1, 2] = 1.0
        c = pred.shape[1]
        weight = kernel.expand(c, 1, 3, 3, 3)
        p_lap = F.conv3d(pred, weight, padding=1, groups=c)
        t_lap = F.conv3d(target, weight, padding=1, groups=c)
        return F.l1_loss(p_lap, t_lap)
    raise ValueError(
        f"laplacian_l1 expects (B,C,H,W) or (B,C,D,H,W), got {tuple(pred.shape)}"
    )


def _radial_freq_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cycles/sample radial frequency; Nyquist ≈ 0.5 along each axis."""
    fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=dtype).view(h, 1)
    fx = torch.fft.fftfreq(w, d=1.0, device=device, dtype=dtype).view(1, w)
    return torch.sqrt(fy * fy + fx * fx)


def _radial_freq_grid_3d(
    depth: int, h: int, w: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """3D cycles/sample radial frequency over DHW; Nyquist ≈ 0.5 per axis."""
    fz = torch.fft.fftfreq(depth, d=1.0, device=device, dtype=dtype).view(depth, 1, 1)
    fy = torch.fft.fftfreq(h, d=1.0, device=device, dtype=dtype).view(1, h, 1)
    fx = torch.fft.fftfreq(w, d=1.0, device=device, dtype=dtype).view(1, 1, w)
    return torch.sqrt(fz * fz + fy * fy + fx * fx)


def fft_band_mag_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    fmin: float = 0.15,
    fmax: float = 0.50,
    use_log1p: bool = True,
) -> torch.Tensor:
    """L1 on FFT magnitude in a radial frequency band (computed in fp32).

    4D uses ``fft2`` + 2D radial ``sqrt(fy²+fx²)``. 5D uses ``fftn`` over DHW
    + 3D radial ``sqrt(fz²+fy²+fx²)``. Same ``fmin`` / ``fmax`` / ``log1p``.
    """
    if pred.ndim not in (4, 5):
        raise ValueError(
            f"fft_band_mag_l1 expects (B,C,H,W) or (B,C,D,H,W), got {tuple(pred.shape)}"
        )
    pred_f = pred.float()
    target_f = target.float()
    if pred.ndim == 4:
        fp = torch.fft.fft2(pred_f, norm="ortho")
        ft = torch.fft.fft2(target_f, norm="ortho")
        h, w = pred_f.shape[-2], pred_f.shape[-1]
        fr = _radial_freq_grid(h, w, device=pred_f.device, dtype=pred_f.dtype)
    else:
        fp = torch.fft.fftn(pred_f, dim=(-3, -2, -1), norm="ortho")
        ft = torch.fft.fftn(target_f, dim=(-3, -2, -1), norm="ortho")
        depth, h, w = pred_f.shape[-3], pred_f.shape[-2], pred_f.shape[-1]
        fr = _radial_freq_grid_3d(
            depth, h, w, device=pred_f.device, dtype=pred_f.dtype
        )
    mag_p = torch.abs(fp)
    mag_t = torch.abs(ft)
    if use_log1p:
        mag_p = torch.log1p(mag_p)
        mag_t = torch.log1p(mag_t)
    mask = (fr >= float(fmin)) & (fr <= float(fmax))
    if not bool(mask.any()):
        return pred_f.new_zeros(())
    # Broadcast mask over B,C
    diff = (mag_p - mag_t).abs()
    masked = diff[..., mask]
    return masked.mean()


def make_hr_negatives(
    hr: torch.Tensor,
    *,
    recipe: str = "both",
    noise_std: Union[float, Sequence[float]] = DEFAULT_NEG_NOISE_STD,
    grid_amp: Union[float, Sequence[float]] = DEFAULT_NEG_GRID_AMP,
    period_range: Optional[Tuple[float, float]] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Build stop-grad hard negatives via ``measurement_negatives``.

    ``recipe``: ``noise`` | ``grid`` | ``both`` (noise then grid). Split-margin
    Stage A uses separate ``noise`` and ``grid`` fakes; ``both`` remains available
    for legacy / diagnostics. ``period_range`` is 5D-overridable; ``None`` keeps
    rank defaults (4D 4–12, 5D 8–16).

    Gradients must not flow into ``hr``; callers should only backprop through D(H-).
    Values are clamped to ``[0, 1]``.
    """
    return make_negative_hr(
        hr.detach(),
        recipe=recipe,
        noise_std=noise_std,
        grid_amp=grid_amp,
        period_range=period_range,
        generator=generator,
    )


def make_hr_negative_pair(
    hr: torch.Tensor,
    *,
    noise_std: Union[float, Sequence[float]] = DEFAULT_NEG_NOISE_STD,
    grid_amp: Union[float, Sequence[float]] = DEFAULT_NEG_GRID_AMP,
    period_range: Optional[Tuple[float, float]] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(H_noise, H_grid)`` stop-grad fakes for split-margin Stage A.

    ``period_range`` is forwarded to the grid fake only. 4D callers that omit
    it keep ``(4.0, 12.0)``; 5D default is ``(8.0, 16.0)``.
    """
    hr_d = hr.detach()
    # Separate generators are not required; sequential draws stay independent.
    hr_noise = make_negative_hr(
        hr_d, recipe="noise", noise_std=noise_std, grid_amp=grid_amp, generator=generator
    )
    hr_grid = make_negative_hr(
        hr_d,
        recipe="grid",
        noise_std=noise_std,
        grid_amp=grid_amp,
        period_range=period_range,
        generator=generator,
    )
    return hr_noise, hr_grid


def margin_relu(
    e_pos: torch.Tensor,
    e_neg: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """L_margin = ReLU(m - (e- - e+))."""
    return F.relu(float(margin) - (e_neg - e_pos))
