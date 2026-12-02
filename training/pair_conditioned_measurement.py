#!/usr/bin/env python3
"""Pair-conditioned real-pair measurement losses (PIN v1).

Used by ``measurement_train.py`` when
``measurement.pair_conditioned_measurement.enabled`` is true.

L_meas = w_pair L_pair + w_obs L_obs + w_sf L_sf

Reuses ``nps_dp.BandMachinery`` / ``one_sided_huber`` and production SF
upsample + patch-energy helpers. Does not alter the NPS-DP default path.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from nps_dp import N_BANDS, BandMachinery, one_sided_huber

# Numeric floor for MAD scales / divisions. nps_dp has no module-level eps;
# production SF/FCRP priors use 1e-8 — keep that convention here.
EPS = 1e-8

# L_obs reuses NPS-DP huber_beta (production yaml: 0.1).
DEFAULT_OBS_HUBER_BETA = 0.1

# L_sf reuses scripts.pin_sf_guardrail.barrier.huber_barrier default beta=1.0.
DEFAULT_SF_HUBER_BETA = 1.0

DEFAULT_SCALES = {
    "s_b": [1.0, 1.0, 1.0, 1.0],
    "s_sf": 1.0,
    "eps": EPS,
}

DEFAULT_WEIGHTS = {
    "w_pair": 1.0,
    "w_obs": 1.0,
    "w_sf": 1.0,
}


def pair_conditioned_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize ``measurement.pair_conditioned_measurement`` (default disabled)."""
    meas = dict(cfg.get("measurement") or {})
    raw = dict(meas.get("pair_conditioned_measurement") or {})
    raw.setdefault("enabled", False)
    raw.setdefault("replay_gain", 1.0)
    raw.setdefault(
        "weights_manifest",
        None,
    )
    raw.setdefault("scales_manifest", None)
    raw.setdefault(
        "huber_beta_obs",
        float((meas.get("noise_discrepancy") or {}).get("huber_beta", DEFAULT_OBS_HUBER_BETA)),
    )
    raw.setdefault("huber_beta_sf", DEFAULT_SF_HUBER_BETA)
    for sub in ("pair", "observation_envelope", "structural_envelope"):
        block = dict(raw.get(sub) or {})
        block.setdefault("enabled", True)
        raw[sub] = block
    if bool(raw["enabled"]):
        nd = meas.get("noise_discrepancy") or {}
        if bool(nd.get("enabled")):
            raise ValueError(
                "pair_conditioned_measurement.enabled cannot stack with "
                "noise_discrepancy.enabled"
            )
        sg = meas.get("sf_guardrail") or {}
        if bool(sg.get("enabled")):
            raise ValueError(
                "pair_conditioned_measurement.enabled cannot stack with "
                "sf_guardrail.enabled (use integrated L_sf)"
            )
        if meas.get("meas_lr_side") is None:
            raise ValueError(
                "pair_conditioned_measurement requires measurement.meas_lr_side"
            )
    return raw


def load_weights_dict(
    path: Optional[Union[str, Path]] = None,
    *,
    explicit: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Load ``w_pair/w_obs/w_sf``. Explicit overrides beat the manifest."""
    out = dict(DEFAULT_WEIGHTS)
    if path is not None:
        p = Path(path)
        if p.is_file():
            blob = json.loads(p.read_text())
            for k in ("w_pair", "w_obs", "w_sf"):
                if k in blob:
                    out[k] = float(blob[k])
                elif "weights" in blob and k in blob["weights"]:
                    out[k] = float(blob["weights"][k])
    if explicit is not None:
        for k in ("w_pair", "w_obs", "w_sf"):
            if k in explicit and explicit[k] is not None:
                out[k] = float(explicit[k])
    return out


def load_scales_dict(
    path: Optional[Union[str, Path]] = None,
    *,
    explicit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load MAD scales. Placeholders default to 1.0 until calibration writes them."""
    out: Dict[str, Any] = {
        "s_b": list(DEFAULT_SCALES["s_b"]),
        "s_sf": float(DEFAULT_SCALES["s_sf"]),
        "eps": float(DEFAULT_SCALES["eps"]),
    }
    if path is not None:
        p = Path(path)
        if p.is_file():
            blob = json.loads(p.read_text())
            if "s_b" in blob:
                out["s_b"] = [float(x) for x in blob["s_b"]]
            if "s_sf" in blob:
                out["s_sf"] = float(blob["s_sf"])
            if "eps" in blob:
                out["eps"] = float(blob["eps"])
            if "scales" in blob and isinstance(blob["scales"], dict):
                sc = blob["scales"]
                if "s_b" in sc:
                    out["s_b"] = [float(x) for x in sc["s_b"]]
                if "s_sf" in sc:
                    out["s_sf"] = float(sc["s_sf"])
    if explicit is not None:
        if "s_b" in explicit and explicit["s_b"] is not None:
            out["s_b"] = [float(x) for x in explicit["s_b"]]
        if "s_sf" in explicit and explicit["s_sf"] is not None:
            out["s_sf"] = float(explicit["s_sf"])
        if "eps" in explicit and explicit["eps"] is not None:
            out["eps"] = float(explicit["eps"])
    if len(out["s_b"]) != N_BANDS:
        raise ValueError(f"s_b must have length {N_BANDS}, got {out['s_b']}")
    eps = float(out["eps"])
    out["s_b"] = [max(float(s), eps) for s in out["s_b"]]
    out["s_sf"] = max(float(out["s_sf"]), eps)
    return out


def replay_seed_u64(
    *,
    global_seed: int,
    epoch: int,
    global_update: int,
    rank: int,
    volume_id: Union[str, int],
    crop_origin: Sequence[int],
) -> int:
    """Stable SHA256 → uint64 seed for an independent ``torch.Generator``."""
    z, y, x = (int(crop_origin[0]), int(crop_origin[1]), int(crop_origin[2]))
    payload = (
        f"{int(global_seed)}|{int(epoch)}|{int(global_update)}|{int(rank)}|"
        f"{volume_id}|{z},{y},{x}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**63)


def make_replay_generator(seed_u64: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed_u64) % (2**63))
    return g


def crop_hr_for_meas_origin(
    hr: torch.Tensor,
    origin_lr: Tuple[int, int, int],
    meas_lr_side: int,
    *,
    scale: int = 4,
) -> torch.Tensor:
    """Crop HR at ``(scale*z_m, scale*y_m, scale*x_m)`` with side ``scale*meas_lr_side``."""
    if hr.ndim != 5:
        raise ValueError(f"hr must be 5D (B,C,D,H,W), got {tuple(hr.shape)}")
    z0, y0, x0 = (int(origin_lr[0]), int(origin_lr[1]), int(origin_lr[2]))
    s = int(scale)
    side = int(meas_lr_side) * s
    hz, hy, hx = z0 * s, y0 * s, x0 * s
    d, h, w = int(hr.shape[-3]), int(hr.shape[-2]), int(hr.shape[-1])
    if hz + side > d or hy + side > h or hx + side > w:
        raise ValueError(
            f"HR crop OOB: origin_lr={origin_lr} scale={s} side={side} "
            f"hr_spatial={(d, h, w)}"
        )
    return hr[:, :, hz : hz + side, hy : hy + side, hx : hx + side]


def apply_synced_flip_transpose(
    lr: torch.Tensor,
    hr: torch.Tensor,
    *,
    flips: Optional[Sequence[int]] = None,
    transpose_axes: Optional[Tuple[int, int]] = None,
    scale: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply the same flip / axis-swap to LR and HR (no independent RNG).

    ``transpose_axes`` are spatial dim indices in {-3,-2,-1} applied to both
    volumes. HR/LR spatial correspondence is preserved without interpolation.
    """
    if lr.ndim != 5 or hr.ndim != 5:
        raise ValueError("lr/hr must be 5D")
    if int(hr.shape[-1]) != int(lr.shape[-1]) * int(scale):
        raise ValueError("HR spatial size must be scale× LR before aug")
    out_lr, out_hr = lr, hr
    if flips:
        dims = [int(d) for d in flips]
        out_lr = torch.flip(out_lr, dims=dims)
        out_hr = torch.flip(out_hr, dims=dims)
    if transpose_axes is not None:
        a, b = int(transpose_axes[0]), int(transpose_axes[1])
        # Map negative spatial dims to permute order on 5D (B,C,D,H,W).
        def _perm(t: torch.Tensor, d0: int, d1: int) -> torch.Tensor:
            dims = list(range(t.ndim))
            i0 = d0 if d0 >= 0 else t.ndim + d0
            i1 = d1 if d1 >= 0 else t.ndim + d1
            dims[i0], dims[i1] = dims[i1], dims[i0]
            return t.permute(*dims).contiguous()

        out_lr = _perm(out_lr, a, b)
        out_hr = _perm(out_hr, a, b)
    return out_lr, out_hr


def pearson_corr_flat(a: torch.Tensor, b: torch.Tensor, *, eps: float = EPS) -> float:
    """Pearson correlation of flattened tensors (diagnostic, no grad)."""
    x = a.detach().float().reshape(-1)
    y = b.detach().float().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).sum() * (y * y).sum()).clamp_min(eps)
    return float((x * y).sum().item() / float(denom.item()))


def synthesize_band_matched_replay(
    target_band_rms: torch.Tensor,
    mach: BandMachinery,
    generator: torch.Generator,
    *,
    batch_size: int = 1,
    gain: float = 1.0,
    eps: float = EPS,
    n_refine: int = 12,
) -> torch.Tensor:
    """Zero-mean residual whose windowed four-band RMS matches ``target_band_rms``.

    Random phase comes from white noise drawn on ``generator`` (CPU seed → tensor
    device). DC bin is excluded from band matching and forced to 0; ``mu_r`` is
    injected by the caller after synthesis.
    """
    S = int(mach.side)
    device = mach.device
    tgt = target_band_rms.detach().float() * float(gain)
    if tgt.dim() == 1:
        tgt = tgt.unsqueeze(0).expand(batch_size, -1)
    if tgt.shape != (batch_size, N_BANDS):
        raise ValueError(f"target_band_rms shape {tuple(tgt.shape)} != ({batch_size},{N_BANDS})")

    noise_cpu = torch.randn(
        batch_size, 1, S, S, S, dtype=torch.float32, generator=generator
    )
    noise = noise_cpu.to(device=device)
    noise = noise - noise.mean(dim=(-3, -2, -1), keepdim=True)

    w = mach.window
    dc_clear = torch.ones_like(mach.masks[0])
    dc_clear[0, 0, 0] = 0.0

    # Phase from windowed noise FFT; magnitudes set from target band powers.
    Xn = torch.fft.rfftn(noise * w, dim=(-3, -2, -1), norm="ortho")
    phase = Xn / Xn.abs().clamp_min(eps)
    mag = torch.zeros_like(Xn.real)
    for b in range(N_BANDS):
        m = mach.masks[b] * dc_clear
        denom = (m * mach.herm_w).sum().clamp_min(eps)
        # sum_band herm_w * |X|^2 = E^2 * n_vox  ⇒  |X| = E * sqrt(n_vox / denom)
        amp = (tgt[:, b] * math.sqrt(mach.n_vox / float(denom))).view(
            batch_size, 1, 1, 1, 1
        )
        mag = mag + amp * m
    Y = torch.complex(mag * phase.real, mag * phase.imag)
    Y = Y.clone()
    Y[..., 0, 0, 0] = 0
    xw_star = torch.fft.irfftn(Y, s=(S, S, S), dim=(-3, -2, -1), norm="ortho")

    # Landweber iterations for min ||w*R - xw_star|| (exact band match in the limit).
    R = xw_star.clone()
    step = 1.4
    for _ in range(max(1, int(n_refine))):
        resid = xw_star - R * w
        R = R + step * (w * resid)
        R = R - R.mean(dim=(-3, -2, -1), keepdim=True)

    # One corrective magnitude projection if relative error still large.
    E = mach.band_rms(R)
    if bool(((E - tgt).abs() / tgt.clamp_min(eps) > 0.02).any()):
        X = torch.fft.rfftn(R * w, dim=(-3, -2, -1), norm="ortho")
        X_new = torch.zeros_like(X)
        for b in range(N_BANDS):
            m = (mach.masks[b] * dc_clear).to(dtype=X.real.dtype)
            scale_b = (tgt[:, b] / E[:, b].clamp_min(eps)).view(
                batch_size, 1, 1, 1, 1
            )
            X_new = X_new + X * m * scale_b
        X_new = X_new.clone()
        X_new[..., 0, 0, 0] = 0
        xw_star = torch.fft.irfftn(X_new, s=(S, S, S), dim=(-3, -2, -1), norm="ortho")
        for _ in range(6):
            resid = xw_star - R * w
            R = R + step * (w * resid)
            R = R - R.mean(dim=(-3, -2, -1), keepdim=True)

    return R


@torch.no_grad()
def _param_buffer_digest(module: nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(module.named_parameters(), key=lambda kv: kv[0]):
        h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
    for _, b in sorted(module.named_buffers(), key=lambda kv: kv[0]):
        if torch.is_floating_point(b) or b.dtype in (torch.int32, torch.int64, torch.uint8):
            h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class PairConditionedScales(nn.Module):
    """Frozen MAD scales ``s_b``, ``s_sf`` (train-calib constants)."""

    def __init__(self, scales: Optional[Mapping[str, Any]] = None):
        super().__init__()
        sc = load_scales_dict(explicit=scales)
        self.eps = float(sc["eps"])
        self.register_buffer(
            "s_b",
            torch.tensor(sc["s_b"], dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "s_sf",
            torch.tensor(float(sc["s_sf"]), dtype=torch.float32),
            persistent=True,
        )
        self.s_b: torch.Tensor
        self.s_sf: torch.Tensor

    def load_from_dict(self, scales: Mapping[str, Any]) -> None:
        sc = load_scales_dict(explicit=scales)
        self.eps = float(sc["eps"])
        self.s_b.copy_(torch.tensor(sc["s_b"], dtype=torch.float32, device=self.s_b.device))
        self.s_sf.copy_(
            torch.tensor(float(sc["s_sf"]), dtype=torch.float32, device=self.s_sf.device)
        )


def sf_scalar_energy(
    sf_model: nn.Module,
    h: torch.Tensor,
    context: torch.Tensor,
    spatial_stats: Mapping[str, float],
) -> torch.Tensor:
    """Scalar ``E_SF`` = mean of production 8-patch SF energies (keeps H grads)."""
    from scripts.pin_sf_guardrail.prior import sf_patch_energies

    r = h - context
    energies, _ = sf_patch_energies(sf_model, context, r, spatial_stats)
    if not torch.isfinite(energies).all():
        raise RuntimeError("non-finite SF patch energies — aborting (no silent skip)")
    return energies.mean()


def compute_L_obs(
    lr_hat: torch.Tensor,
    lr: torch.Tensor,
    lr_hat_ref: torch.Tensor,
    *,
    mach: BandMachinery,
    scales: PairConditionedScales,
    beta: float = DEFAULT_OBS_HUBER_BETA,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Pair-relative observation envelope.

    ``lr_hat = D(H_real)`` (grads to H_real), ``lr_hat_ref = D(H_r)`` stopgrad.
    """
    eps = float(scales.eps)
    s_b = scales.s_b.to(device=lr.device, dtype=torch.float32).clamp_min(eps)
    dev_type = "cuda" if lr.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        e_pred = mach.band_rms((lr_hat.float() - lr.float()))
        e_ref = mach.band_rms((lr_hat_ref.float() - lr.float())).detach()
        a = (e_pred - e_ref) / s_b.view(1, -1)
        relu_a = torch.relu(a)
        # Exact zero (and zero grad) when all E_pred <= E_ref.
        if bool((relu_a > 0).any().item()):
            loss = one_sided_huber(relu_a, float(beta)).mean()
        else:
            loss = lr_hat.new_zeros(())
    stats = {
        "E_pred": [float(v) for v in e_pred.detach().mean(dim=0).cpu()],
        "E_ref": [float(v) for v in e_ref.detach().mean(dim=0).cpu()],
        "margin": [float(v) for v in (e_pred - e_ref).detach().mean(dim=0).cpu()],
        "activation": [float(v) for v in (relu_a > 0).float().mean(dim=0).cpu()],
        "L_obs": float(loss.detach().item()),
        "active": bool((relu_a > 0).any().item()),
    }
    return loss, stats


def compute_L_sf(
    s_pred: torch.Tensor,
    s_ref: torch.Tensor,
    *,
    scales: PairConditionedScales,
    beta: float = DEFAULT_SF_HUBER_BETA,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Pair-relative structural envelope on scalar SF energies."""
    if not torch.isfinite(s_pred).all() or not torch.isfinite(s_ref).all():
        raise RuntimeError("non-finite S_pred/S_ref — aborting (no silent skip)")
    eps = float(scales.eps)
    s_sf = float(scales.s_sf.item()) if torch.is_tensor(scales.s_sf) else float(scales.s_sf)
    s_sf = max(s_sf, eps)
    a = (s_pred - s_ref.detach()) / s_sf
    relu_a = torch.relu(a)
    if float(relu_a.detach().max().item()) > 0:
        # Production SF barrier: mean smooth_l1 on relu exceedance (beta=1).
        loss = F.smooth_l1_loss(
            relu_a, torch.zeros_like(relu_a), beta=float(beta), reduction="mean"
        )
    else:
        loss = s_pred.new_zeros(())
    stats = {
        "S_pred": float(s_pred.detach().item()) if s_pred.numel() == 1 else float(s_pred.detach().mean().item()),
        "S_ref": float(s_ref.detach().item()) if s_ref.numel() == 1 else float(s_ref.detach().mean().item()),
        "a_sf": float(a.detach().mean().item()),
        "L_sf": float(loss.detach().item()),
        "active": bool(float(relu_a.detach().max().item()) > 0),
    }
    return loss, stats


def build_L_replay(
    l_clean: torch.Tensor,
    mu_r: torch.Tensor,
    r_replay: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """``L_replay = clamp(L_clean + mu_r + R_replay, 0, 1)`` + clamp diagnostics."""
    pre = l_clean + mu_r.view(-1, 1, 1, 1, 1) + r_replay
    low = (pre < 0).float().mean()
    high = (pre > 1).float().mean()
    l_replay = pre.clamp(0.0, 1.0)
    return l_replay, {
        "clamp_low_frac": float(low.detach().item()),
        "clamp_high_frac": float(high.detach().item()),
        "mu_r": float(mu_r.detach().mean().item()),
    }


def compute_pair_branch(
    *,
    d_model: nn.Module,
    forward_d,
    h_r: torch.Tensor,
    l_r: torch.Tensor,
    mach: BandMachinery,
    generator: torch.Generator,
    replay_gain: float = 1.0,
    eps: float = EPS,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Build ``L_replay`` for the pair branch (no PIN forward).

    Returns ``(L_replay, R_replay_preclamp_zeromean, stats)``.
    ``L_clean = stopgrad(D(H_r))``; band match on ``R_r^0`` only.
    """
    # D(H_r) stopgrad — frozen operator, no PIN graph through this path yet.
    with torch.no_grad():
        l_clean = forward_d(d_model, h_r, l_r).detach()
    r_r = l_r - l_clean
    mu_r = r_r.mean(dim=(-3, -2, -1))
    r_r0 = r_r - mu_r.view(-1, 1, 1, 1, 1)
    dev_type = "cuda" if l_r.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        target_e = mach.band_rms(r_r0.float())
    r_replay = synthesize_band_matched_replay(
        target_e,
        mach,
        generator,
        batch_size=int(l_r.shape[0]),
        gain=float(replay_gain),
        eps=eps,
    )
    # Diagnostics on pre-clamp zero-mean replay vs real discrepancy.
    corr = pearson_corr_flat(r_replay, r_r0)
    with torch.autocast(device_type=dev_type, enabled=False):
        realized_e = mach.band_rms(r_replay.float())
    l_replay, clamp_stats = build_L_replay(l_clean, mu_r, r_replay)
    with torch.no_grad():
        r_eff = l_replay - l_clean
        r_eff0 = r_eff - r_eff.mean(dim=(-3, -2, -1), keepdim=True)
        realized_post = mach.band_rms(r_eff0.float())
        l1_replay_vs_lr = float((l_replay - l_r).abs().mean().item())
    stats: Dict[str, Any] = {
        **clamp_stats,
        "target_band_e": [float(v) for v in target_e.mean(dim=0).cpu()],
        "realized_band_e_preclamp": [float(v) for v in realized_e.mean(dim=0).cpu()],
        "realized_band_e_postclamp": [float(v) for v in realized_post.mean(dim=0).cpu()],
        "band_ratio_preclamp": [
            float(r / max(t, eps))
            for r, t in zip(
                realized_e.mean(dim=0).tolist(), target_e.mean(dim=0).tolist()
            )
        ],
        "replay_corr_vs_Rr0": corr,
        "diag_L1_Lreplay_Lr": l1_replay_vs_lr,
        "dc_target_mu_r": float(mu_r.mean().item()),
        "dc_replay_mean": float(r_replay.mean().item()),
    }
    return l_replay, r_replay, stats


def weighted_meas_total(
    l_pair: torch.Tensor,
    l_obs: torch.Tensor,
    l_sf: torch.Tensor,
    weights: Mapping[str, float],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    wp = float(weights.get("w_pair", 1.0))
    wo = float(weights.get("w_obs", 1.0))
    ws = float(weights.get("w_sf", 1.0))
    w_pair_t = wp * l_pair
    w_obs_t = wo * l_obs
    w_sf_t = ws * l_sf
    total = w_pair_t + w_obs_t + w_sf_t
    return total, {
        "L_pair": float(l_pair.detach().item()),
        "L_obs": float(l_obs.detach().item()),
        "L_sf": float(l_sf.detach().item()),
        "w_pair": wp,
        "w_obs": wo,
        "w_sf": ws,
        "w_pair_L_pair": float(w_pair_t.detach().item()),
        "w_obs_L_obs": float(w_obs_t.detach().item()),
        "w_sf_L_sf": float(w_sf_t.detach().item()),
        "L_meas_total": float(total.detach().item()),
    }


__all__ = [
    "DEFAULT_OBS_HUBER_BETA",
    "DEFAULT_SF_HUBER_BETA",
    "DEFAULT_SCALES",
    "DEFAULT_WEIGHTS",
    "EPS",
    "PairConditionedScales",
    "apply_synced_flip_transpose",
    "build_L_replay",
    "compute_L_obs",
    "compute_L_sf",
    "compute_pair_branch",
    "crop_hr_for_meas_origin",
    "load_scales_dict",
    "load_weights_dict",
    "make_replay_generator",
    "pair_conditioned_cfg",
    "pearson_corr_flat",
    "replay_seed_u64",
    "sf_scalar_energy",
    "synthesize_band_matched_replay",
    "weighted_meas_total",
    "_param_buffer_digest",
]
