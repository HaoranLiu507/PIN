"""Affine fitting, filtering and structural-energy helpers for registered pairs."""
from __future__ import annotations
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from nps_dp import N_BANDS, BandMachinery
from pair_conditioned_measurement import EPS


OPERATOR_FAMILY_BAND = "band_local_window"


OPERATOR_FAMILY_DOG = "dog_gaussian"


OPERATOR_FAMILIES: Tuple[str, ...] = (OPERATOR_FAMILY_BAND, OPERATOR_FAMILY_DOG)


DEFAULT_WINDOW_SIZES: Tuple[int, ...] = (5, 9)


DOG_SCALE_SPECS: Tuple[Tuple[str, str, float, Optional[float]], ...] = (
    ("b0", "lowpass", 1.00, None),
    ("b1", "dog", 0.50, 1.00),
    ("b2", "dog", 0.33, 0.50),
    ("b3", "highpass", 0.33, None),
)


def valid_intensity_mask(
    lr: torch.Tensor,
    *,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
) -> torch.Tensor:
    """Boolean mask excluding air/background and obvious saturation."""
    x = lr.float()
    return (x > float(air_hi)) & (x < float(sat_lo)) & torch.isfinite(x)


def robust_affine_per_volume(
    d_hr: torch.Tensor,
    lr: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    max_iter: int = 25,
    huber_delta: float = 0.05,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
    min_voxels: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """IRLS Huber fit of ``L_r ≈ a_v D(H_r) + b_v``.

    Train-pair only. ``H_r`` / ``D(H_r)`` condition this detached
    calibration — they are **not** the centre of ``L_obs``. Returns
    detached ``(a_v, b_v)`` (0-dim float32 tensors).

    Legacy helper: keeps the historical signature and silent ``a=b≈0`` on
    empty masks. Prefer ``robust_affine_per_volume_checked`` for training.
    """
    a, b, _info = robust_affine_per_volume_checked(
        d_hr,
        lr,
        mask,
        max_iter=max_iter,
        huber_delta=huber_delta,
        air_hi=air_hi,
        sat_lo=sat_lo,
        min_voxels=int(min_voxels),
        enforce_validity=False,
    )
    return a, b


def robust_affine_per_volume_checked(
    d_hr: torch.Tensor,
    lr: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    max_iter: int = 25,
    huber_delta: float = 0.05,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
    min_voxels: int = 64,
    var_eps: float = 1e-12,
    max_cond: float = 1e8,
    a_lo: float = 0.1,
    a_hi: float = 10.0,
    enforce_validity: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """IRLS Huber fit with explicit ``anchor_valid`` (never silent ``a=b=0``).

    When ``enforce_validity`` is True (default), failed checks set
    ``info['anchor_valid']=False`` and ``info['reason']``; ``(a, b)`` are
    still returned as finite placeholders but must not be treated as a
    successful calibration. Legacy ``robust_affine_per_volume`` calls this
    with ``enforce_validity=False`` to preserve old call-site behaviour.
    """
    if d_hr.shape != lr.shape:
        raise ValueError(f"d_hr shape {tuple(d_hr.shape)} != lr {tuple(lr.shape)}")
    device = d_hr.device
    info: Dict[str, Any] = {
        "anchor_valid": False,
        "reason": None,
        "n_valid": 0,
        "var_d": float("nan"),
        "cond_xtx": float("nan"),
        "a": float("nan"),
        "b": float("nan"),
    }
    # Train AMP autocast downcasts `@` so xty becomes Half while xtx stays
    # Float; linalg.solve then raises. Calibration must stay float32.
    with torch.autocast(device_type="cuda" if d_hr.is_cuda else "cpu", enabled=False):
        x = d_hr.detach().float().reshape(-1)
        y = lr.detach().float().reshape(-1)
        if mask is None:
            m = valid_intensity_mask(lr, air_hi=air_hi, sat_lo=sat_lo).reshape(-1)
        else:
            m = mask.detach().reshape(-1).bool()
            m = m & valid_intensity_mask(lr, air_hi=air_hi, sat_lo=sat_lo).reshape(-1)
        m = m & torch.isfinite(x) & torch.isfinite(y)
        n_valid = int(m.sum().item())
        info["n_valid"] = n_valid
        placeholder_a = torch.ones((), device=device, dtype=torch.float32)
        placeholder_b = torch.zeros((), device=device, dtype=torch.float32)

        if enforce_validity and n_valid < int(min_voxels):
            info["reason"] = f"n_valid<{int(min_voxels)}"
            return placeholder_a, placeholder_b, info

        if n_valid > 0:
            x_m = x[m]
            var_d = float(torch.var(x_m, unbiased=False).item()) if x_m.numel() > 1 else 0.0
        else:
            var_d = 0.0
        info["var_d"] = var_d
        if enforce_validity and not (var_d > float(var_eps)):
            info["reason"] = "var_d_too_small"
            return placeholder_a, placeholder_b, info

        w = m.to(dtype=x.dtype)
        ones = torch.ones_like(x)
        X = torch.stack([x, ones], dim=1)
        eye = torch.eye(2, device=X.device, dtype=X.dtype) * 1e-8
        beta = X.new_tensor([1.0, 0.0])
        xtx = eye
        try:
            for _ in range(max(1, int(max_iter))):
                wx = X * w.unsqueeze(1)
                xtx = wx.transpose(0, 1) @ X + eye
                xty = wx.transpose(0, 1) @ y
                beta = torch.linalg.solve(xtx, xty)
                resid = y - X @ beta
                abs_r = resid.abs().clamp_min(1e-12)
                w_h = torch.where(
                    abs_r <= float(huber_delta),
                    torch.ones_like(abs_r),
                    float(huber_delta) / abs_r,
                )
                w = m.to(dtype=x.dtype) * w_h
        except RuntimeError as exc:
            if enforce_validity:
                info["reason"] = f"solve_failed:{type(exc).__name__}"
                return placeholder_a, placeholder_b, info
            raise

        if not torch.isfinite(xtx).all():
            if enforce_validity:
                info["reason"] = "xtx_nonfinite"
                return placeholder_a, placeholder_b, info
        try:
            cond = float(torch.linalg.cond(xtx).item())
        except RuntimeError:
            cond = float("inf")
        info["cond_xtx"] = cond
        if enforce_validity and (not math.isfinite(cond) or cond > float(max_cond)):
            info["reason"] = "xtx_ill_conditioned"
            return placeholder_a, placeholder_b, info

        a = beta[0].to(dtype=torch.float32).detach().reshape(())
        b = beta[1].to(dtype=torch.float32).detach().reshape(())
        info["a"] = float(a.item())
        info["b"] = float(b.item())
        if enforce_validity:
            if not (torch.isfinite(a) and torch.isfinite(b)):
                info["reason"] = "ab_nonfinite"
                return placeholder_a, placeholder_b, info
            a_f = float(a.item())
            if not (float(a_lo) <= a_f <= float(a_hi)):
                info["reason"] = f"a_out_of_range[{a_lo},{a_hi}]"
                return placeholder_a, placeholder_b, info
            info["anchor_valid"] = True
            info["reason"] = None
            return a, b, info

        # Legacy path: return fit even when degenerate (may be a=b≈0).
        info["anchor_valid"] = True
        info["reason"] = None
        return a, b, info


def apply_affine(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``A_v(z) = a_v z + b_v`` with coefficients stop-grad (never a learned target)."""
    a_d = a.detach().to(device=z.device, dtype=z.dtype)
    b_d = b.detach().to(device=z.device, dtype=z.dtype)
    return a_d * z + b_d


def apply_frozen_d(
    d_model: nn.Module,
    h_real: torch.Tensor,
    *,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``D(H_real)`` without ``no_grad`` so input grads reach ``F``.

    ``D`` must already be ``eval()`` with ``requires_grad=False`` on
    parameters. Never wrap this call in ``torch.no_grad``.
    """
    y = d_model(h_real)
    if a is not None and b is not None:
        y = apply_affine(y, a, b)
    return y


def _require_family(family: str) -> str:
    fam = str(family)
    if fam not in OPERATOR_FAMILIES:
        raise ValueError(f"unknown operator family {fam!r}; use one of {OPERATOR_FAMILIES}")
    return fam


def _odd_windows(window_sizes: Optional[Sequence[int]]) -> Tuple[int, ...]:
    wins = tuple(int(w) for w in (window_sizes if window_sizes is not None else DEFAULT_WINDOW_SIZES))
    if not wins or any(w < 1 or w % 2 == 0 for w in wins):
        raise ValueError(f"window_sizes must be odd positive ints, got {wins}")
    return wins


def _band_machinery_for(r: torch.Tensor, mach: Optional[BandMachinery]) -> BandMachinery:
    side = int(r.shape[-1])
    if r.shape[-3] != side or r.shape[-2] != side:
        raise ValueError(f"band_local_window expects a cube, got {tuple(r.shape[-3:])}")
    if mach is None:
        return BandMachinery(side, r.device)
    if int(mach.side) != side:
        raise ValueError(f"BandMachinery.side={mach.side} != residual side {side}")
    if mach.device != r.device:
        return BandMachinery(side, r.device)
    return mach


def fft_bandpass(r: torch.Tensor, mach: BandMachinery, band: int) -> torch.Tensor:
    """Linear radial band-pass via ``rfft/irfft`` and ``BandMachinery`` masks.

    No Hann window — Hann would weight the crop centre and hide localization.
    """
    if band < 0 or band >= N_BANDS:
        raise ValueError(f"band index {band} not in [0, {N_BANDS})")
    spatial = (int(r.shape[-3]), int(r.shape[-2]), int(r.shape[-1]))
    x = r.float()
    X = torch.fft.rfftn(x, dim=(-3, -2, -1), norm="ortho")
    X_b = X * mach.masks[int(band)].to(device=X.device, dtype=X.real.dtype)
    return torch.fft.irfftn(X_b, s=spatial, dim=(-3, -2, -1), norm="ortho")


def local_mean_energy(field_sq: torch.Tensor, window: int) -> torch.Tensor:
    """Overlapping mean of ``field_sq`` with an odd window (same spatial size)."""
    w = int(window)
    if w < 1 or w % 2 == 0:
        raise ValueError(f"window must be odd and >=1, got {w}")
    pad = w // 2
    return F.avg_pool3d(field_sq, kernel_size=w, stride=1, padding=pad, count_include_pad=True)


def gaussian_kernel1d(sigma: float, *, device=None, dtype=None) -> torch.Tensor:
    """Normalized 1D Gaussian. Radius ``ceil(3σ)`` (min 1)."""
    sig = float(sigma)
    if sig <= 0:
        raise ValueError(f"sigma must be > 0, got {sig}")
    radius = max(1, int(math.ceil(3.0 * sig)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype or torch.float32)
    k = torch.exp(-0.5 * (x / sig) ** 2)
    return k / k.sum().clamp_min(EPS)


def separable_gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Depthwise separable 3D Gaussian (reflect-free zero pad via conv padding)."""
    k = gaussian_kernel1d(sigma, device=x.device, dtype=x.dtype)
    r = int(k.numel() // 2)
    c = int(x.shape[1])
    kz = k.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1)
    ky = k.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1)
    kx = k.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1)
    y = F.conv3d(x, kz, padding=(r, 0, 0), groups=c)
    y = F.conv3d(y, ky, padding=(0, r, 0), groups=c)
    y = F.conv3d(y, kx, padding=(0, 0, r), groups=c)
    return y


def dog_filter(r: torch.Tensor, kind: str, sigma: float, sigma_hi: Optional[float]) -> torch.Tensor:
    """Apply one preregistered Gaussian / DoG / high-pass kernel."""
    x = r.float()
    if kind == "lowpass":
        return separable_gaussian(x, sigma)
    if kind == "highpass":
        return x - separable_gaussian(x, sigma)
    if kind == "dog":
        if sigma_hi is None:
            raise ValueError("DoG requires sigma_hi")
        # Narrow minus wide → band-pass.
        return separable_gaussian(x, sigma) - separable_gaussian(x, float(sigma_hi))
    raise ValueError(f"unknown DoG kind {kind!r}")


def local_energy_maps(
    r: torch.Tensor,
    family: str,
    **kw: Any,
) -> Dict[str, torch.Tensor]:
    """Spatial energy maps ``e_s`` for a residual ``r = Lhat - L_r``.

    Parameters
    ----------
    r:
        ``(B, C, D, H, W)`` residual. Grads flow through ``r``.
    family:
        ``band_local_window`` or ``dog_gaussian``.
    window_sizes:
        Odd ints for ``band_local_window`` (default ``(5, 9)``).
    mach:
        Optional ``BandMachinery`` for ``band_local_window``.

    Returns
    -------
    dict[str, Tensor]
        ``b{band}_w{window}`` (family A) or ``b{band}`` (family B).
    """
    fam = _require_family(family)
    if r.ndim != 5:
        raise ValueError(f"r must be 5D (B,C,D,H,W), got {tuple(r.shape)}")
    if fam == OPERATOR_FAMILY_BAND:
        wins = _odd_windows(kw.get("window_sizes"))
        mach = _band_machinery_for(r, kw.get("mach"))
        out: Dict[str, torch.Tensor] = {}
        for b in range(N_BANDS):
            rb = fft_bandpass(r, mach, b)
            e_pt = rb * rb
            for w in wins:
                out[f"b{b}_w{int(w)}"] = local_mean_energy(e_pt, int(w))
        return out
    out = {}
    for name, kind, sig, sig_hi in DOG_SCALE_SPECS:
        filt = dog_filter(r, kind, sig, sig_hi)
        out[name] = filt * filt
    return out


def _band_index(band: Union[str, int]) -> int:
    if isinstance(band, int):
        b = int(band)
    else:
        s = str(band).lower()
        if s.startswith("b") and s[1:].isdigit():
            b = int(s[1:])
        elif s.isdigit():
            b = int(s)
        else:
            raise ValueError(f"band must be b0..b3 or 0..3, got {band!r}")
    if b < 0 or b >= N_BANDS:
        raise ValueError(f"band {b} out of range")
    return b


def spatial_grad_mag(x: torch.Tensor) -> torch.Tensor:
    """Forward-difference ``|∇|`` on a 5D volume (edge-padded)."""
    d = torch.zeros_like(x)
    d[:, :, 1:, :, :] += (x[:, :, 1:, :, :] - x[:, :, :-1, :, :]).abs()
    d[:, :, :, 1:, :] += (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).abs()
    d[:, :, :, :, 1:] += (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs()
    return d


def edge_mask_from_gradients(
    *volumes: torch.Tensor,
    q: float = 0.90,
) -> torch.Tensor:
    """``True`` on the upper-``q`` tail of ``|∇|`` (union over volumes).

    All volumes must share the LR lattice. Used to downweight edge-model
    error in ``n_hp``.
    """
    if not volumes:
        raise ValueError("edge_mask_from_gradients requires at least one volume")
    g = torch.zeros_like(volumes[0].float())
    for v in volumes:
        if v.shape != volumes[0].shape:
            raise ValueError("edge_mask volumes must share shape (LR lattice)")
        g = g + spatial_grad_mag(v.float().detach())
    thr = torch.quantile(g.reshape(-1), float(q))
    return g >= thr


def compute_alpha_hat(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    d_hr: torch.Tensor,
    *,
    band: Union[str, int] = "b3",
    edge_mask: Optional[torch.Tensor] = None,
    eps: float = EPS,
    mach: Optional[BandMachinery] = None,
) -> Dict[str, Any]:
    """Realized-discrepancy reproduction diagnostic (stop-grad, no loss).

    ``d_hr`` is the detached LR-domain reference ``A_v(D(H_r))``.
    ``n_hp = sg B_hp(L_r - A_v(D(H_r)))``.

    Two algebraic forms (linear ``B_hp``)::

        α̂ = <B_hp(Lhat - A_v(D(H_r))), n_hp> / (||n_hp||² + ε)
           = 1 + <B_hp(r), n_hp> / (||n_hp||² + ε)

    They differ only by the documented ``ε / (||n||²+ε)`` term. Both
    masked and unmasked values are recorded. ``edge_mask=True`` marks
    high-``|∇|`` locations to exclude.
    """
    if lhat.shape != lr.shape or lr.shape != d_hr.shape:
        raise ValueError("lhat, lr, d_hr must share shape")
    b = _band_index(band)
    mach_u = _band_machinery_for(lr, mach)
    # Entire diagnostic is stop-grad (log-only; do not enable L_nc).
    with torch.no_grad():
        lhat_d = lhat.float().detach()
        lr_d = lr.float().detach()
        ref = d_hr.float().detach()
        r = lhat_d - lr_d
        n_hp = fft_bandpass(lr_d - ref, mach_u, b)
        bh_lhat = fft_bandpass(lhat_d - ref, mach_u, b)
        bh_r = fft_bandpass(r, mach_u, b)

        def _forms(weight: Optional[torch.Tensor]) -> Dict[str, float]:
            if weight is None:
                w = None
                nh, bl, br = n_hp, bh_lhat, bh_r
            else:
                w = (~weight.bool()).to(dtype=n_hp.dtype)
                while w.ndim < n_hp.ndim:
                    w = w.unsqueeze(0)
                nh, bl, br = n_hp * w, bh_lhat * w, bh_r * w
            nsq = (nh * nh).sum()
            denom = nsq + float(eps)
            dot_lhat = (bl * nh).sum()
            dot_r = (br * nh).sum()
            form1 = dot_lhat / denom
            form2 = 1.0 + dot_r / denom
            # Linear identity: B(lhat-ref) = B(r) + B(lr-ref)
            ident = (bl - (br + nh)).abs().max()
            return {
                "form1": float(form1.item()),
                "form2": float(form2.item()),
                "n_hp_norm2": float(nsq.item()),
                "dot_r": float(dot_r.item()),
                "denom": float(denom.item()),
                "form_gap": float((form1 - form2).item()),
                "eps_over_denom": float(eps) / float(denom.item()),
                "linearity_maxabs": float(ident.item()),
            }

        unmasked = _forms(None)
        masked = _forms(edge_mask) if edge_mask is not None else dict(unmasked)
    return {
        "band": f"b{b}",
        "alpha_hat": unmasked["form1"],
        "alpha_hat_form2": unmasked["form2"],
        "alpha_hat_unmasked": unmasked["form1"],
        "alpha_hat_unmasked_form2": unmasked["form2"],
        "alpha_hat_masked": masked["form1"],
        "alpha_hat_masked_form2": masked["form2"],
        "unmasked": unmasked,
        "masked": masked,
        "n_hp": n_hp,  # detached (computed under no_grad)
        "stop_gradient": True,
        "log_only": True,
    }
