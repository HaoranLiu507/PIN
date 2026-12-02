"""Fake-HR negative recipes for Stage A margin / diagnostics.

Phase 1 training and Stage A eval share these helpers so noise/grid recipes
stay aligned. Inputs are stop-grad style perturbations of real HR; gradients
(when used in training) should flow through D only.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch

# Defaults match Phase 1 plan / measurement YAML knobs.
DEFAULT_NEG_NOISE_STD: Tuple[float, float] = (0.02, 0.08)
DEFAULT_NEG_GRID_AMP: Tuple[float, float] = (0.03, 0.10)
DEFAULT_NEG_GRID_PERIOD_2D: Tuple[float, float] = (4.0, 12.0)
DEFAULT_NEG_GRID_PERIOD_3D: Tuple[float, float] = (8.0, 16.0)


def _as_range(v: Union[float, Sequence[float]], name: str) -> Tuple[float, float]:
    if isinstance(v, (int, float)):
        lo = hi = float(v)
    else:
        if len(v) != 2:
            raise ValueError(f"{name} must be a float or [lo, hi], got {v!r}")
        lo, hi = float(v[0]), float(v[1])
    if lo < 0 or hi < 0 or hi < lo:
        raise ValueError(f"{name} must satisfy 0 <= lo <= hi, got ({lo}, {hi})")
    return lo, hi


def _sample_uniform(
    lo: float,
    hi: float,
    *,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
    out_ndim: int = 4,
) -> torch.Tensor:
    """Per-sample scalar ~ U(lo, hi).

    Shape is ``(B,1,1,1)`` for 4D HR and ``(B,1,1,1,1)`` for 5D HR so the
    scalar broadcasts over channels and spatial axes (not over batch).
    """
    if out_ndim not in (4, 5):
        raise ValueError(f"out_ndim must be 4 or 5, got {out_ndim}")
    shape = (batch,) + (1,) * (out_ndim - 1)
    if lo == hi:
        return torch.full(shape, lo, device=device, dtype=dtype)
    u = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    return lo + (hi - lo) * u


def add_gaussian_sand(
    hr: torch.Tensor,
    std_range: Union[float, Sequence[float]] = DEFAULT_NEG_NOISE_STD,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """HR + Gaussian sand; ``σ ~ U(std_range)`` per sample, then clamp to [0, 1]."""
    if hr.ndim not in (4, 5):
        raise ValueError(
            f"hr must be (B,C,H,W) or (B,C,D,H,W), got {tuple(hr.shape)}"
        )
    lo, hi = _as_range(std_range, "std_range")
    b = hr.shape[0]
    sigma = _sample_uniform(
        lo,
        hi,
        batch=b,
        device=hr.device,
        dtype=hr.dtype,
        generator=generator,
        out_ndim=hr.ndim,
    )
    noise = torch.randn(
        hr.shape, device=hr.device, dtype=hr.dtype, generator=generator
    )
    return (hr + sigma * noise).clamp(0.0, 1.0)


def add_grid_texture(
    hr: torch.Tensor,
    amp_range: Union[float, Sequence[float]] = DEFAULT_NEG_GRID_AMP,
    *,
    period_range: Optional[Tuple[float, float]] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """HR + low-contrast axis-aligned sin grid; amp ~ U(amp_range), clamp [0, 1].

    4D: ``(sin y + sin x) / 2``. 5D: ``(sin z + sin y + sin x) / 3``.
    Default period: 4D ``(4.0, 12.0)`` (includes period 4); 5D ``(8.0, 16.0)``.
    """
    if hr.ndim not in (4, 5):
        raise ValueError(
            f"hr must be (B,C,H,W) or (B,C,D,H,W), got {tuple(hr.shape)}"
        )
    lo, hi = _as_range(amp_range, "amp_range")
    b = hr.shape[0]
    amp = _sample_uniform(
        lo,
        hi,
        batch=b,
        device=hr.device,
        dtype=hr.dtype,
        generator=generator,
        out_ndim=hr.ndim,
    )
    if period_range is None:
        period_range = (
            DEFAULT_NEG_GRID_PERIOD_3D if hr.ndim == 5 else DEFAULT_NEG_GRID_PERIOD_2D
        )
    p_lo, p_hi = float(period_range[0]), float(period_range[1])
    period = _sample_uniform(
        p_lo,
        p_hi,
        batch=b,
        device=hr.device,
        dtype=hr.dtype,
        generator=generator,
        out_ndim=hr.ndim,
    )
    two_pi = 2.0 * torch.pi
    if hr.ndim == 4:
        _, _, h, w = hr.shape
        yy = torch.arange(h, device=hr.device, dtype=hr.dtype).view(1, 1, h, 1)
        xx = torch.arange(w, device=hr.device, dtype=hr.dtype).view(1, 1, 1, w)
        gy = torch.sin(two_pi * yy / period)
        gx = torch.sin(two_pi * xx / period)
        grid = 0.5 * (gx + gy)
    else:
        _, _, d, h, w = hr.shape
        zz = torch.arange(d, device=hr.device, dtype=hr.dtype).view(1, 1, d, 1, 1)
        yy = torch.arange(h, device=hr.device, dtype=hr.dtype).view(1, 1, 1, h, 1)
        xx = torch.arange(w, device=hr.device, dtype=hr.dtype).view(1, 1, 1, 1, w)
        gz = torch.sin(two_pi * zz / period)
        gy = torch.sin(two_pi * yy / period)
        gx = torch.sin(two_pi * xx / period)
        grid = (gz + gy + gx) / 3.0
    return (hr + amp * grid).clamp(0.0, 1.0)


def make_negative_hr(
    hr: torch.Tensor,
    recipe: str = "noise",
    *,
    noise_std: Union[float, Sequence[float]] = DEFAULT_NEG_NOISE_STD,
    grid_amp: Union[float, Sequence[float]] = DEFAULT_NEG_GRID_AMP,
    period_range: Optional[Tuple[float, float]] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Build one negative HR batch.

    ``recipe``: ``noise`` (Gaussian sand), ``grid`` (periodic texture), or
    ``both`` (noise then grid on the same sample). ``period_range`` is used
    only for grid; ``None`` keeps rank defaults (4D 4–12, 5D 8–16).
    """
    r = str(recipe).strip().lower()
    if r in ("noise", "sand", "gaussian"):
        return add_gaussian_sand(hr, noise_std, generator=generator)
    if r in ("grid", "texture", "periodic"):
        return add_grid_texture(
            hr, grid_amp, period_range=period_range, generator=generator
        )
    if r == "both":
        x = add_gaussian_sand(hr, noise_std, generator=generator)
        return add_grid_texture(
            x, grid_amp, period_range=period_range, generator=generator
        )
    raise ValueError(f"Unknown negative recipe {recipe!r}; use noise|grid|both")
