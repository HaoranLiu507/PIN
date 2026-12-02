"""Optional LPIPS perceptual loss (soft dependency on the ``lpips`` package)."""

from __future__ import annotations

import torch
import torch.nn as nn


def lpips_available() -> bool:
    try:
        import lpips  # noqa: F401

        return True
    except ImportError:
        return False


def require_lpips(context: str = "measurement LPIPS") -> None:
    """Raise ImportError with an install hint if ``lpips`` is missing."""
    if lpips_available():
        return
    raise ImportError(
        f"{context} requires the optional 'lpips' package "
        "(pip install lpips). Install it or set lambda_lpips_synth / "
        "lambda_lpips_real to 0."
    )


class LPIPSLoss(nn.Module):
    """LPIPS on (B,C,H,W); grayscale is replicated to 3 channels.

    Expects roughly ``[0, 1]`` images and maps them to ``[-1, 1]`` for the
    pretrained network. Parameters are frozen.
    """

    def __init__(self, net: str = "alex") -> None:
        super().__init__()
        require_lpips("LPIPSLoss")
        import lpips

        self.model = lpips.LPIPS(net=net)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _as_rgb(x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"LPIPS expects (B,C,H,W), got shape {tuple(x.shape)}")
        c = int(x.shape[1])
        if c == 1:
            return x.repeat(1, 3, 1, 1)
        if c == 3:
            return x
        raise ValueError(f"LPIPS expects 1 or 3 channels, got C={c}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_n = self._as_rgb(pred) * 2.0 - 1.0
        target_n = self._as_rgb(target) * 2.0 - 1.0
        out = self.model(pred_n, target_n)
        return out.mean()
