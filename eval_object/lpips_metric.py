"""Full-reference LPIPS distance for eval (soft dependency on ``lpips``).

Wraps :class:`losses.lpips_loss.LPIPSLoss`. Grayscale (1ch) is repeated to
3ch inside the loss. Expects float images in ``[0, 1]``. Lower is better.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch

from .lpips_loss import LPIPSLoss, lpips_available


def lpips_metric_available() -> bool:
    return lpips_available()


def _to_nchw01(
    x: Union[np.ndarray, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Convert HxW / HxWxC / CxHxW / BxCxHxW array or tensor to (1,C,H,W) in [0,1]."""
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(x)).float()
    else:
        t = x.detach().float()
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 3:
        # HxWxC vs CxHxW
        if t.shape[-1] in (1, 3) and t.shape[0] not in (1, 3):
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            t = t.unsqueeze(0)
    elif t.ndim == 4:
        pass
    else:
        raise ValueError(f"LPIPS expects 2D-4D image, got shape {tuple(t.shape)}")
    return t.to(device).clamp(0.0, 1.0)


@torch.no_grad()
def lpips_distance(
    pred: Union[np.ndarray, torch.Tensor],
    target: Union[np.ndarray, torch.Tensor],
    *,
    model: Optional[LPIPSLoss] = None,
    net: str = "alex",
    device: Optional[Union[str, torch.device]] = None,
) -> float:
    """LPIPS(pred, target); lower is better. Soft-deps on the ``lpips`` package."""
    if model is None and not lpips_available():
        raise ImportError(
            "LPIPS metric requires the optional 'lpips' package (pip install lpips)."
        )
    if device is None:
        if isinstance(pred, torch.Tensor):
            device = pred.device
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if model is None:
        model = LPIPSLoss(net=net).to(device)
        model.eval()
    else:
        model = model.to(device)
        model.eval()

    p = _to_nchw01(pred, device)
    t = _to_nchw01(target, device)
    if p.shape != t.shape:
        raise ValueError(f"LPIPS shape mismatch: pred {tuple(p.shape)} vs target {tuple(t.shape)}")
    return float(model(p, t).item())
