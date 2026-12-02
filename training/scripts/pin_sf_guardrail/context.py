"""Observed-context residual for SF guardrail (must match SF training).

``c_r = U(L_r)``, ``r_r = H_hat - c_r`` with ``c_r`` detached.
Never ``U(D(H_hat))``, never a teacher SR.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch

import torch.nn.functional as F

ALIGN_CORNERS = False
UPSAMPLE_MODE = "trilinear"

def upsample_trilinear(
    x: torch.Tensor,
    size: Union[int, Sequence[int]],
) -> torch.Tensor:
    """``U``: trilinear upsample to ``size``, ``align_corners=False``.

    No clamp. SWD residuals must use this unclamped upsample.
    """
    if isinstance(size, int):
        spatial = (int(size), int(size), int(size))
    else:
        spatial = tuple(int(s) for s in size)
        if len(spatial) != 3:
            raise ValueError(f"U size must be int or length-3, got {size}")
    if x.ndim == 4:
        y = F.interpolate(
            x.unsqueeze(0),
            size=spatial,
            mode=UPSAMPLE_MODE,
            align_corners=ALIGN_CORNERS,
        )
        return y.squeeze(0)
    if x.ndim == 5:
        return F.interpolate(
            x,
            size=spatial,
            mode=UPSAMPLE_MODE,
            align_corners=ALIGN_CORNERS,
        )
    raise ValueError(f"U expects (C,D,H,W) or (B,C,D,H,W), got {tuple(x.shape)}")

def real_condition_residual(
    h_hat: torch.Tensor,
    l_r: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Real-branch pair: ``C_r = U(L_r)``, ``R_r = H_hat - C_r``.

    Uses the observed measurement ``L_r``, not a second ``D(H_hat)``.
    Measurement-referenced residual, not an exact null-space projection.

    For fixed ``L_r`` this implies ``R_r(H+δ) - R_r(H) = δ``.
    """
    c_r = upsample_trilinear(l_r, h_hat.shape[-3:])
    r_r = h_hat - c_r
    return c_r, r_r

U_MODE = UPSAMPLE_MODE
U_ALIGN_CORNERS = ALIGN_CORNERS


def assert_ncdhw(
    x: torch.Tensor,
    *,
    name: str = "tensor",
    channels: Optional[int] = None,
    spatial: Optional[Sequence[int]] = None,
    finite: bool = True,
    value_range: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    """Assert ``(B,C,D,H,W)`` ZYX axis order, dtype float, optional range."""
    if x.ndim != 5:
        raise ValueError(f"{name} must be (B,C,D,H,W), got shape={tuple(x.shape)}")
    if not x.is_floating_point():
        raise TypeError(f"{name} must be floating dtype, got {x.dtype}")
    if channels is not None and int(x.shape[1]) != int(channels):
        raise ValueError(
            f"{name} channels={int(x.shape[1])} expected {int(channels)}"
        )
    if spatial is not None:
        sp = tuple(int(s) for s in spatial)
        if tuple(int(s) for s in x.shape[-3:]) != sp:
            raise ValueError(
                f"{name} spatial={tuple(x.shape[-3:])} expected {sp}"
            )
    if finite and not torch.isfinite(x).all():
        raise ValueError(f"{name} has non-finite values")
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
        xmin = float(x.detach().min().item())
        xmax = float(x.detach().max().item())
        if xmin < lo - 1e-5 or xmax > hi + 1e-5:
            raise ValueError(
                f"{name} range [{xmin}, {xmax}] outside [{lo}, {hi}]"
            )
    return x


def observed_context_residual(
    h_hat: torch.Tensor,
    l_r: torch.Tensor,
    *,
    detach_context: bool = True,
    assert_shapes: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(c_r, r_r)`` with ``c_r = U(L_r)``, ``r_r = H_hat - c_r``.

    Context has no gradient when ``detach_context`` (required for PIN training).
    """
    if assert_shapes:
        assert_ncdhw(h_hat, name="H_hat", channels=1)
        assert_ncdhw(l_r, name="L_r", channels=1)
    c_r, r_r = real_condition_residual(h_hat, l_r)
    if detach_context:
        c_r = c_r.detach()
        r_r = h_hat - c_r
    if assert_shapes:
        assert_ncdhw(c_r, name="c_r", channels=1, spatial=h_hat.shape[-3:])
        assert_ncdhw(r_r, name="r_r", channels=1, spatial=h_hat.shape[-3:])
        if not torch.isfinite(c_r).all() or not torch.isfinite(r_r).all():
            raise ValueError("non-finite context/residual")
    return c_r, r_r


def upsample_u(
    x: torch.Tensor,
    size: Sequence[int],
) -> torch.Tensor:
    """Shared ``U``: trilinear, ``align_corners=False``, no clamp."""
    return upsample_trilinear(x, size)


__all__ = [
    "U_ALIGN_CORNERS",
    "U_MODE",
    "assert_ncdhw",
    "observed_context_residual",
    "upsample_u",
]
