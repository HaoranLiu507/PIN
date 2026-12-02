"""Pixel losses: L1 + optional image-gradient term."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _grad_xy(x: torch.Tensor) -> tuple:
    """Finite-difference gradients for dense ``(B,C,H,W)`` maps.

    For query predictions we optionally receive dense maps; for sparse Q we
    skip spatial grad and return zeros matching L1-only behavior when maps
    are unavailable. 5D volumes use ``_grad_dhw`` (do not slice 5D here).
    """
    if x.ndim != 4:
        raise ValueError(f"_grad_xy expects (B,C,H,W), got {tuple(x.shape)}")
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx, dy


def _grad_dhw(x: torch.Tensor) -> tuple:
    """Finite-difference gradients for dense ``(B,C,D,H,W)``: ``dx, dy, dz``."""
    if x.ndim != 5:
        raise ValueError(f"_grad_dhw expects (B,C,D,H,W), got {tuple(x.shape)}")
    dx = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]
    dy = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
    dz = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
    return dx, dy, dz


class L1OnlyLoss(nn.Module):
    """Pure L1. Ignores optional dense-map kwargs (GradLoss is not used by PIN).

    PIN Stage-B / 3D SR training historically set ``loss.lambda_grad: 0.05`` but
    never passed dense maps on volumetric branches, so the spatial-gradient term
    was always a no-op. Prefer this class so GradLoss cannot be accidentally
    activated by wiring dense maps later.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lambda_grad = 0.0

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_img: Optional[torch.Tensor] = None,
        target_img: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del pred_img, target_img
        return F.l1_loss(pred, target)


class L1GradLoss(nn.Module):
    """L1 on query RGB/gray + optional gradient L1 when dense maps given.

    Kept for API compatibility (2D / Stage-A callers). PIN Stage-B 3D training
    must use ``L1OnlyLoss`` instead — do not "fix" historical no-op GradLoss
    by passing dense volumetric maps into this class.
    """

    def __init__(self, lambda_grad: float = 0.0) -> None:
        super().__init__()
        self.lambda_grad = float(lambda_grad)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_img: Optional[torch.Tensor] = None,
        target_img: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss = F.l1_loss(pred, target)
        if (
            self.lambda_grad > 0
            and pred_img is not None
            and target_img is not None
        ):
            if pred_img.ndim == 4:
                pdx, pdy = _grad_xy(pred_img)
                tdx, tdy = _grad_xy(target_img)
                # Align shapes (drop last row/col mismatch)
                h = min(pdy.shape[2], tdy.shape[2])
                w = min(pdx.shape[3], tdx.shape[3])
                loss = loss + self.lambda_grad * (
                    F.l1_loss(pdx[:, :, :h, :w], tdx[:, :, :h, :w])
                    + F.l1_loss(pdy[:, :, :h, :w], tdy[:, :, :h, :w])
                )
            elif pred_img.ndim == 5:
                pdx, pdy, pdz = _grad_dhw(pred_img)
                tdx, tdy, tdz = _grad_dhw(target_img)
                d = min(pdz.shape[2], tdz.shape[2])
                h = min(pdy.shape[3], tdy.shape[3])
                w = min(pdx.shape[4], tdx.shape[4])
                loss = loss + self.lambda_grad * (
                    F.l1_loss(pdx[:, :, :d, :h, :w], tdx[:, :, :d, :h, :w])
                    + F.l1_loss(pdy[:, :, :d, :h, :w], tdy[:, :, :d, :h, :w])
                    + F.l1_loss(pdz[:, :, :d, :h, :w], tdz[:, :, :d, :h, :w])
                )
            else:
                raise ValueError(
                    "L1GradLoss dense maps must be (B,C,H,W) or (B,C,D,H,W), "
                    f"got pred_img={tuple(pred_img.shape)}"
                )
        return loss
