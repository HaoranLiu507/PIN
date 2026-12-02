"""Generic 3D spectral transform Φ_q and frozen median/MAD spectral norm.

No radial averaging, selected bins, P4/P8/checker/orientation masks, or top-k.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

# Explicit absences (tests grep / API contract).
FORBIDDEN_SPECTRAL_OPS = (
    "radial_average",
    "selected_bins",
    "p4_mask",
    "p8_mask",
    "checker_mask",
    "orientation_mask",
    "top_k",
)


def hann_1d(n: int, *, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Periodic-style Hann window of length ``n`` (fixed, non-learnable)."""
    n = int(n)
    if n < 1:
        raise ValueError(f"Hann length must be >= 1, got {n}")
    if n == 1:
        return torch.ones(1, dtype=dtype, device=device)
    # Classic Hann: 0.5 - 0.5 cos(2π i / (n-1)) for i=0..n-1
    i = torch.arange(n, dtype=dtype, device=device)
    return 0.5 - 0.5 * torch.cos(2.0 * torch.pi * i / float(n - 1))


def separable_hann_3d(
    side: Union[int, Sequence[int]],
    *,
    dtype: torch.dtype = torch.float32,
    device=None,
) -> torch.Tensor:
    """Fixed separable 3D Hann: ``w[i,j,k] = wx[i] * wy[j] * wz[k]``."""
    if isinstance(side, int):
        shape = (int(side), int(side), int(side))
    else:
        shape = tuple(int(s) for s in side)
        if len(shape) != 3:
            raise ValueError(f"side must be int or length-3, got {side}")
    wx = hann_1d(shape[0], dtype=dtype, device=device)
    wy = hann_1d(shape[1], dtype=dtype, device=device)
    wz = hann_1d(shape[2], dtype=dtype, device=device)
    return wx[:, None, None] * wy[None, :, None] * wz[None, None, :]


def _as_ncdhw(v: torch.Tensor) -> torch.Tensor:
    if v.ndim == 4:
        return v.unsqueeze(0)
    if v.ndim == 5:
        return v
    raise ValueError(f"expected (C,D,H,W) or (B,C,D,H,W), got {tuple(v.shape)}")


def Phi_q(
    v: torch.Tensor,
    q: Optional[int] = None,
    *,
    window: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``log(1 + |fftshift(FFT3(w ⊙ V, norm=ortho))|^2)``.

    Full anisotropic 3D grid via ``torch.fft.fftn`` (not rfft) then
    ``fftshift`` on all spatial dims. Window is fixed (caller-supplied or
    constructed once from spatial size); never learnable.
    """
    x = _as_ncdhw(v)
    spatial = x.shape[-3:]
    if q is not None and (spatial[0] != int(q) or spatial[1] != int(q) or spatial[2] != int(q)):
        raise ValueError(f"Phi_q expects spatial {q}^3, got {spatial}")
    if window is None:
        w = separable_hann_3d(spatial, dtype=x.dtype, device=x.device)
    else:
        w = window.to(device=x.device, dtype=x.dtype)
        if w.shape != spatial:
            raise ValueError(f"window shape {tuple(w.shape)} != spatial {spatial}")
    # Broadcast window over batch/channel.
    xw = x * w.view(1, 1, *spatial)
    spec = torch.fft.fftn(xw, dim=(-3, -2, -1), norm="ortho")
    spec = torch.fft.fftshift(spec, dim=(-3, -2, -1))
    power = spec.real.square() + spec.imag.square()
    return torch.log1p(power)


def spectral_pair_s_q(
    c: torch.Tensor,
    r: torch.Tensor,
    q: Optional[int] = None,
    *,
    window: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``S_q = concat_channels [Phi_q(C), Phi_q(R)]`` → 2 channels."""
    phi_c = Phi_q(c, q, window=window)
    phi_r = Phi_q(r, q, window=window)
    return torch.cat([phi_c, phi_r], dim=1)


class SpectralNormalization(nn.Module):
    """Per-channel, per-frequency-coordinate median/MAD (frozen from train).

    Uninitialized / identity until ``freeze_from_train_stats``. Does **not**
    per-patch z-score. Stats must originate from prior-train only.
    """

    def __init__(
        self,
        channels: int = 2,
        spatial: Union[int, Sequence[int]] = 32,
        *,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if isinstance(spatial, int):
            shape = (int(channels), int(spatial), int(spatial), int(spatial))
        else:
            sp = tuple(int(s) for s in spatial)
            if len(sp) != 3:
                raise ValueError(f"spatial must be int or length-3, got {spatial}")
            shape = (int(channels),) + sp
        self.eps = float(eps)
        # Identity defaults: median=0, mad=1 → pass-through when "applied".
        self.register_buffer("median", torch.zeros(shape), persistent=True)
        self.register_buffer("mad", torch.ones(shape), persistent=True)
        self.register_buffer(
            "_frozen",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )
        self._stats_origin: Optional[str] = None

    @property
    def is_frozen(self) -> bool:
        return bool(self._frozen.item())

    @property
    def stats_origin(self) -> Optional[str]:
        return self._stats_origin

    def freeze_from_train_stats(
        self,
        median: torch.Tensor,
        mad: torch.Tensor,
        *,
        origin: str,
    ) -> "SpectralNormalization":
        """Freeze median/MAD. ``origin`` must be train / prior-train."""
        origin_key = (
            str(origin).strip().lower().replace(" ", "-").replace("_", "-")
        )
        if origin_key not in ("train", "prior-train"):
            raise ValueError(
                f"spectral norm freeze only accepts train-origin stats, "
                f"got origin={origin!r} (eval/probe/etc. refused)"
            )
        med = median.detach().to(dtype=self.median.dtype, device=self.median.device)
        madv = mad.detach().to(dtype=self.mad.dtype, device=self.mad.device)
        if med.shape != self.median.shape:
            raise ValueError(
                f"median shape {tuple(med.shape)} != buffer {tuple(self.median.shape)}"
            )
        if madv.shape != self.mad.shape:
            raise ValueError(
                f"mad shape {tuple(madv.shape)} != buffer {tuple(self.mad.shape)}"
            )
        self.median.copy_(med)
        self.mad.copy_(madv)
        self._frozen.fill_(True)
        self._stats_origin = "prior-train" if "prior" in origin_key else "train"
        return self

    def forward(self, s_q: torch.Tensor) -> torch.Tensor:
        """Apply frozen norm, or identity if not yet frozen."""
        if not self.is_frozen:
            return s_q
        # Broadcast buffers over batch dim.
        med = self.median
        mad = self.mad
        if s_q.ndim == 5 and med.ndim == 4:
            med = med.unsqueeze(0)
            mad = mad.unsqueeze(0)
        return (s_q - med) / (mad + self.eps)


# Ensure forbidden helper names are not defined as callables in this module.
assert not any(name in globals() and callable(globals()[name]) for name in FORBIDDEN_SPECTRAL_OPS)


__all__ = [
    "FORBIDDEN_SPECTRAL_OPS",
    "Phi_q",
    "SpectralNormalization",
    "hann_1d",
    "separable_hann_3d",
    "spectral_pair_s_q",
]
