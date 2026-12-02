"""3D learnable discrete degradation D: HR/SR volumes → LR measurement volumes.

Discrete D3D: fixed integer scale ``(B,C,sD,sH,sW) → (B,C,D,H,W)``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential


PHYSICAL_CNN_DEGRADATION_3D_NAMES = frozenset({"physical_cnn3d", "physical3d"})
DISCRETE_DEGRADATION_3D_NAMES = (
    frozenset({"discrete_cnn3d", "discrete3d"}) | PHYSICAL_CNN_DEGRADATION_3D_NAMES
)


def _gaussian_kernel_3d(k: int, sigma: Optional[float] = None) -> torch.Tensor:
    """Unit-sum isotropic Gaussian on a ``k x k x k`` grid (``k`` odd)."""
    k = int(k)
    if sigma is None:
        # OpenCV getGaussianKernel-style default sigma for odd k.
        sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    ax = torch.arange(k, dtype=torch.float32) - (k // 2)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    ker = torch.exp(-(zz * zz + yy * yy + xx * xx) / (2.0 * float(sigma) * float(sigma)))
    return ker / ker.sum().clamp_min(1e-12)


class ResBlock3D(nn.Module):
    """3D residual block mirroring ``models.encoders.edsr.ResBlock``."""

    def __init__(self, n_feats: int, res_scale: float = 0.1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv3d(n_feats, n_feats, 3, padding=1),
        )
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class PixelUnshuffle3d(nn.Module):
    """3D space-to-depth (PixelUnshuffle analogue).

    Maps ``(B, C, sD, sH, sW) → (B, C·r³, D, H, W)`` with ``s* = r · *``.
    Channel packing order follows the 2D ``nn.PixelUnshuffle`` convention
    extended along depth: rearrange ``(B,C,D,r,H,r,W,r)`` →
    ``(B, C, r, r, r, D, H, W)`` then flatten the three ``r`` axes into channels.
    """

    def __init__(self, downscale_factor: int) -> None:
        super().__init__()
        r = int(downscale_factor)
        if r < 1:
            raise ValueError(f"downscale_factor must be a positive integer, got {downscale_factor}")
        self.downscale_factor = r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"PixelUnshuffle3d expects (B,C,D,H,W), got shape {tuple(x.shape)}")
        b, c, d, h, w = x.shape
        r = self.downscale_factor
        if d % r != 0 or h % r != 0 or w % r != 0:
            raise ValueError(
                f"spatial size {(d, h, w)} must be divisible by downscale_factor={r}"
            )
        # (B, C, D/r, r, H/r, r, W/r, r) → (B, C, r, r, r, D/r, H/r, W/r)
        x = x.view(b, c, d // r, r, h // r, r, w // r, r)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        return x.view(b, c * (r * r * r), d // r, h // r, w // r)


class DiscreteDegradationCNN3D(nn.Module):
    """Learnable fixed-scale 3D downmap for volumetric discrete SR MC-PA.

    Maps ``(B, C_in, sD, sH, sW) → (B, C_out, D, H, W)`` for positive integer
    ``scale``. Spatial sizes must be divisible by ``scale`` on all three axes;
    outputs are exact ``*/scale``. Uses ``PixelUnshuffle3d`` (PyTorch has no
    built-in 3D PixelUnshuffle).

    Defaults (``n_feats=64``, ``n_blocks=16``) match the 2D discrete degradation
    / EDSR-like capacity; ``build_degradation`` inherits discrete knobs the same
    way as 2D.

    ``checkpoint_segments`` splits the residual body on **any** forward that
    needs input grads (``torch.is_grad_enabled()``): Stage A ``train()`` and
    frozen Stage B (``eval()`` + grads through D into SR). Not train-mode only.
    Validation under ``no_grad()`` skips checkpoint. Gate is not ``self.training``.
    """

    is_degradation = True
    is_discrete_degradation = True

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Optional[int] = None,
        scale: int = 4,
        n_feats: int = 64,
        n_blocks: int = 16,
        res_scale: float = 0.1,
        checkpoint_segments: int = 4,
    ) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else int(out_channels)
        scale = int(scale)
        if scale < 1:
            raise ValueError(f"scale must be a positive integer, got {scale}")
        if in_channels < 1 or out_channels < 1:
            raise ValueError(
                f"in_channels/out_channels must be >= 1, got {in_channels}/{out_channels}"
            )
        if n_feats < 1:
            raise ValueError(f"n_feats must be >= 1, got {n_feats}")
        if n_blocks < 0:
            raise ValueError(f"n_blocks must be >= 0, got {n_blocks}")

        self.in_channels = int(in_channels)
        self.out_channels = out_channels
        self.scale = scale
        self.n_feats = int(n_feats)
        n_body = int(n_blocks) + 1  # ResBlocks + trailing conv
        seg = int(checkpoint_segments)
        if seg < 1:
            seg = 1
        if seg > n_body:
            seg = n_body
        self.checkpoint_segments = seg

        self.head = nn.Conv3d(self.in_channels, self.n_feats, 3, padding=1)
        body = [ResBlock3D(self.n_feats, res_scale=float(res_scale)) for _ in range(int(n_blocks))]
        body.append(nn.Conv3d(self.n_feats, self.n_feats, 3, padding=1))
        self.body = nn.Sequential(*body)
        # 3D space-to-depth: channels expand by scale^3 (any positive int scale).
        self.down = nn.Sequential(
            PixelUnshuffle3d(self.scale),
            nn.Conv3d(self.n_feats * (self.scale ** 3), self.n_feats, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.tail = nn.Conv3d(self.n_feats, self.out_channels, 3, padding=1)
        self.skip = nn.Sequential(
            nn.AvgPool3d(kernel_size=self.scale, stride=self.scale),
            nn.Conv3d(self.in_channels, self.out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"DiscreteDegradationCNN3D expects (B,C,D,H,W), got shape {tuple(x.shape)}"
            )
        b, c, d, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(
                f"expected in_channels={self.in_channels}, got C={c} (shape {tuple(x.shape)})"
            )
        if d % self.scale != 0 or h % self.scale != 0 or w % self.scale != 0:
            raise ValueError(
                f"spatial size {(d, h, w)} must be divisible by scale={self.scale}"
            )
        feat = self.head(x)
        if torch.is_grad_enabled() and self.checkpoint_segments > 1 and len(self.body) > 1:
            # use_reentrant=False: required for torch.autograd.grad on V3.1
            # cotangent stats-island leaves (reentrant ckpt is incompatible).
            body_out = checkpoint_sequential(
                self.body, self.checkpoint_segments, feat, use_reentrant=False
            )
        else:
            body_out = self.body(feat)
        feat = feat + body_out
        out = self.tail(self.down(feat))
        return out + self.skip(x)


class PhysicalCNNDegradation3D(nn.Module):
    """Compact physical-style 3D discrete degradation head.

    Pipeline: softmax-normalized depthwise 3D blur → fixed AvgPool3d by
    ``scale`` → tiny LR residual (~tens of channels, one shallow block) →
    optional weak pooled skip. Defaults ignore EDSR-scale capacity; target a
    small param budget vs ``DiscreteDegradationCNN3D``.

    Maps ``(B, C_in, sD, sH, sW) → (B, C_out, D, H, W)`` with all spatial sizes
    divisible by ``scale``.
    """

    is_degradation = True
    is_discrete_degradation = True

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Optional[int] = None,
        scale: int = 4,
        blur_k: int = 9,
        residual_channels: int = 64,
        skip_gain: float = 0.05,
        use_skip: bool = True,
        blur_sigma: Optional[float] = None,
    ) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else int(out_channels)
        scale = int(scale)
        blur_k = int(blur_k)
        residual_channels = int(residual_channels)
        if scale < 1:
            raise ValueError(f"scale must be a positive integer, got {scale}")
        if in_channels < 1 or out_channels < 1:
            raise ValueError(
                f"in_channels/out_channels must be >= 1, got {in_channels}/{out_channels}"
            )
        if blur_k < 1 or blur_k % 2 == 0:
            raise ValueError(f"blur_k must be an odd int >= 1, got {blur_k}")
        if residual_channels < 1:
            raise ValueError(f"residual_channels must be >= 1, got {residual_channels}")

        self.in_channels = int(in_channels)
        self.out_channels = out_channels
        self.scale = scale
        self.blur_k = blur_k
        self.residual_channels = residual_channels
        self.skip_gain = float(skip_gain)
        self.use_skip = bool(use_skip)

        # Depthwise blur logits; softmax over spatial dims → unit-sum kernel.
        ker = _gaussian_kernel_3d(blur_k, sigma=blur_sigma)
        logits = torch.log(ker.clamp_min(1e-8)).view(1, 1, blur_k, blur_k, blur_k)
        logits = logits.expand(self.in_channels, 1, blur_k, blur_k, blur_k).contiguous()
        self.blur_logits = nn.Parameter(logits)

        self.down = nn.AvgPool3d(kernel_size=self.scale, stride=self.scale)

        n = self.residual_channels
        self.base = nn.Conv3d(self.in_channels, self.out_channels, 1)
        self.res_head = nn.Conv3d(self.in_channels, n, 3, padding=1)
        self.res_body = nn.Sequential(
            nn.Conv3d(n, n, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(n, n, 3, padding=1),
        )
        self.res_tail = nn.Conv3d(n, self.out_channels, 3, padding=1)

        if self.use_skip:
            self.skip_proj = nn.Conv3d(self.in_channels, self.out_channels, 1)
        else:
            self.skip_proj = None

        self._init_physical_weights()

    def _init_physical_weights(self) -> None:
        # Identity-ish base map when channels match; residual / skip near 0.
        nn.init.zeros_(self.base.bias)
        with torch.no_grad():
            self.base.weight.zero_()
            for oc in range(self.out_channels):
                ic = oc if oc < self.in_channels else 0
                self.base.weight[oc, ic, 0, 0, 0] = 1.0

        nn.init.kaiming_uniform_(self.res_head.weight, a=0.0)
        nn.init.zeros_(self.res_head.bias)
        for mod in self.res_body:
            if isinstance(mod, nn.Conv3d):
                nn.init.kaiming_uniform_(mod.weight, a=0.0)
                nn.init.zeros_(mod.bias)
        # Residual near 0 at init so forward ≈ blur+pool (+ weak skip).
        nn.init.zeros_(self.res_tail.weight)
        nn.init.zeros_(self.res_tail.bias)

        if self.skip_proj is not None:
            nn.init.zeros_(self.skip_proj.weight)
            nn.init.zeros_(self.skip_proj.bias)

    def blur_kernel(self) -> torch.Tensor:
        """Softmax-normalized depthwise kernels ``(C_in, 1, k, k, k)``."""
        k = self.blur_k
        logits = self.blur_logits.view(self.in_channels, -1)
        return F.softmax(logits, dim=-1).view(self.in_channels, 1, k, k, k)

    def _depthwise_blur(self, x: torch.Tensor) -> torch.Tensor:
        k = self.blur_k
        weight = self.blur_kernel()
        return F.conv3d(x, weight, bias=None, stride=1, padding=k // 2, groups=self.in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"PhysicalCNNDegradation3D expects (B,C,D,H,W), got shape {tuple(x.shape)}"
            )
        b, c, d, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(
                f"expected in_channels={self.in_channels}, got C={c} (shape {tuple(x.shape)})"
            )
        if d % self.scale != 0 or h % self.scale != 0 or w % self.scale != 0:
            raise ValueError(
                f"spatial size {(d, h, w)} must be divisible by scale={self.scale}"
            )

        blurred = self._depthwise_blur(x)
        down = self.down(blurred)
        base = self.base(down)
        feat = F.relu(self.res_head(down), inplace=True)
        delta = self.res_tail(feat + self.res_body(feat))
        out = base + delta
        if self.use_skip and self.skip_proj is not None:
            out = out + self.skip_gain * self.skip_proj(self.down(x))
        return out


__all__ = [
    "DiscreteDegradationCNN3D",
    "PhysicalCNNDegradation3D",
    "PixelUnshuffle3d",
    "ResBlock3D",
    "DISCRETE_DEGRADATION_3D_NAMES",
    "PHYSICAL_CNN_DEGRADATION_3D_NAMES",
]
