"""Directional relations and validity masks for the geometric correction."""
from __future__ import annotations
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import torch
from nps_dp import one_sided_huber
from pair_conditioned_measurement import DEFAULT_OBS_HUBER_BETA, EPS
from pair_conditioned_measurement_bplus import separable_gaussian, valid_intensity_mask


KAPPA = 2.0


C_MU = 1.0


HUBER_BETA_OBS = float(DEFAULT_OBS_HUBER_BETA)


LP_FD_SIGMA = 1.0


FAMILY_SIGNED_FD = "signed_fd"


FAMILY_OPP_CONTRAST = "opp_contrast"


FAMILY_LP_FD = "lp_fd"


FAMILY_ORDINAL_NB6 = "ordinal_nb6"


RELATION_FAMILIES: Tuple[str, ...] = (
    FAMILY_SIGNED_FD,
    FAMILY_OPP_CONTRAST,
    FAMILY_LP_FD,
    FAMILY_ORDINAL_NB6,
)


AXES: Tuple[str, ...] = ("z", "y", "x")


OFFSETS: Tuple[int, ...] = (1, 2)


NB6_DIRS: Tuple[Tuple[str, int, str], ...] = (
    ("z", 1, "+z"),
    ("z", -1, "-z"),
    ("y", 1, "+y"),
    ("y", -1, "-y"),
    ("x", 1, "+x"),
    ("x", -1, "-x"),
)


OFFICIAL_H0_RULE = "crop_max_residual"


CROP_FAR_TARGET = 0.05


FALSE_ACTIVE_FRAC_TARGET = 0.005


FALSE_ACTIVE_TOL = 1e-12


_AXIS_DIM = {"z": -3, "y": -2, "x": -1}


StatLike = Union[float, torch.Tensor, Mapping[str, Any]]


def _axis_dim(axis: str, ndim: int) -> int:
    if axis not in _AXIS_DIM:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    d = _AXIS_DIM[axis]
    return ndim + d if d < 0 else d


def _shift(x: torch.Tensor, axis: str, offset: int) -> torch.Tensor:
    """``out[i] = x[i+offset]`` where in-bounds, else 0. Differentiable."""
    dim = _axis_dim(axis, x.ndim)
    n = int(x.shape[dim])
    d = int(offset)
    out = torch.zeros_like(x)
    if d == 0:
        return x.clone()
    src = [slice(None)] * x.ndim
    dst = [slice(None)] * x.ndim
    if d > 0:
        if d >= n:
            return out
        src[dim] = slice(d, n)
        dst[dim] = slice(0, n - d)
    else:
        if -d >= n:
            return out
        src[dim] = slice(0, n + d)
        dst[dim] = slice(-d, n)
    out[tuple(dst)] = x[tuple(src)]
    return out


def _shift_valid(
    shape: Sequence[int],
    axis: str,
    offset: int,
    *,
    device,
) -> torch.Tensor:
    """True where ``i+offset`` is in-bounds along ``axis``."""
    dim = _axis_dim(axis, len(shape))
    n = int(shape[dim])
    d = int(offset)
    m = torch.zeros(tuple(shape), dtype=torch.bool, device=device)
    sl = [slice(None)] * len(shape)
    if d == 0:
        return torch.ones(tuple(shape), dtype=torch.bool, device=device)
    if d > 0:
        if d >= n:
            return m
        sl[dim] = slice(0, n - d)
    else:
        if -d >= n:
            return m
        sl[dim] = slice(-d, n)
    m[tuple(sl)] = True
    return m


def _require_family(family: str) -> str:
    fam = str(family)
    if fam not in RELATION_FAMILIES:
        raise ValueError(
            f"unknown relation family {fam!r}; use one of {RELATION_FAMILIES}"
        )
    return fam


def _normalize_families(
    family: Optional[Union[str, Sequence[str]]],
) -> Tuple[str, ...]:
    if family is None:
        return RELATION_FAMILIES
    if isinstance(family, str):
        return (_require_family(family),)
    fams = tuple(_require_family(str(f)) for f in family)
    if not fams:
        raise ValueError("families must be non-empty")
    return fams


def _signed_fd_maps(
    x: torch.Tensor,
    *,
    prefix: str = FAMILY_SIGNED_FD,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    maps: Dict[str, torch.Tensor] = {}
    valids: Dict[str, torch.Tensor] = {}
    for ax in AXES:
        for d in OFFSETS:
            key = f"{prefix}/{ax}/{int(d)}"
            maps[key] = _shift(x, ax, int(d)) - x
            valids[key] = _shift_valid(x.shape, ax, int(d), device=x.device)
    return maps, valids


def _opp_contrast_maps(
    x: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    maps: Dict[str, torch.Tensor] = {}
    valids: Dict[str, torch.Tensor] = {}
    for ax in AXES:
        for d in OFFSETS:
            key = f"{FAMILY_OPP_CONTRAST}/{ax}/{int(d)}"
            maps[key] = _shift(x, ax, int(d)) - _shift(x, ax, -int(d))
            valids[key] = _shift_valid(
                x.shape, ax, int(d), device=x.device
            ) & _shift_valid(x.shape, ax, -int(d), device=x.device)
    return maps, valids


def _ordinal_nb6_maps(
    x: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    maps: Dict[str, torch.Tensor] = {}
    valids: Dict[str, torch.Tensor] = {}
    for ax, off, name in NB6_DIRS:
        key = f"{FAMILY_ORDINAL_NB6}/{name}"
        maps[key] = x - _shift(x, ax, int(off))
        valids[key] = _shift_valid(x.shape, ax, int(off), device=x.device)
    return maps, valids


def relation_maps(
    x: torch.Tensor,
    family: Optional[Union[str, Sequence[str]]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Signed relation maps ``Q(x)`` plus aligned interior-valid masks.

    Parameters
    ----------
    x:
        LR-resolution volume ``[B,C,D,H,W]``.
    family:
        One family name, a sequence, or ``None`` (all four). All
        preregistered families are implemented; this function does not
        pick a winner.

    Returns
    -------
    maps, valids
        Each value is aligned to ``x``. Invalid (boundary) sites in
        ``maps`` are 0; use ``valids`` / the pair-gate for eligibility.
    """
    if x.ndim != 5:
        raise ValueError(f"x must be 5D (B,C,D,H,W), got {tuple(x.shape)}")
    maps: Dict[str, torch.Tensor] = {}
    valids: Dict[str, torch.Tensor] = {}
    for fam in _normalize_families(family):
        if fam == FAMILY_SIGNED_FD:
            m, v = _signed_fd_maps(x)
        elif fam == FAMILY_OPP_CONTRAST:
            m, v = _opp_contrast_maps(x)
        elif fam == FAMILY_LP_FD:
            x_lp = separable_gaussian(x.float(), float(LP_FD_SIGMA))
            if x_lp.dtype != x.dtype:
                x_lp = x_lp.to(dtype=x.dtype)
            m, v = _signed_fd_maps(x_lp, prefix=FAMILY_LP_FD)
        else:
            m, v = _ordinal_nb6_maps(x)
        maps.update(m)
        valids.update(v)
    return maps, valids


def _stat_for_key(stat: StatLike, key: str, like: torch.Tensor) -> torch.Tensor:
    if isinstance(stat, Mapping):
        if key not in stat:
            raise KeyError(f"sigma missing key {key!r}")
        t = stat[key]
    else:
        t = stat
    if not torch.is_tensor(t):
        t = like.new_tensor(float(t))
    t = t.detach().to(device=like.device, dtype=like.dtype)
    while t.ndim < like.ndim:
        t = t.view(*t.shape, *([1] * (like.ndim - t.ndim)))
    return t


def _mad_scale(
    values: torch.Tensor,
    mask: Optional[torch.Tensor],
    *,
    eps: float,
) -> torch.Tensor:
    """Detached per-key MAD, floored at ``eps`` (default H0 / robust scale)."""
    v = values.detach().float().reshape(-1)
    if mask is not None:
        m = mask.detach().reshape(-1).bool()
        if int(m.numel()) == int(v.numel()):
            v = v[m]
    if v.numel() == 0:
        return values.detach().new_tensor(float(eps))
    med = v.median()
    mad = (v - med).abs().median()
    return mad.clamp_min(float(eps)).to(dtype=values.dtype).detach()


def _endpoint_intensity(
    valid_x: torch.Tensor,
    axis: str,
    offsets: Sequence[int],
) -> torch.Tensor:
    """Site plus every relation endpoint must be intensity-valid."""
    out = valid_x.bool()
    vf = valid_x.float()
    for off in offsets:
        out = out & (_shift(vf, axis, int(off)) > 0.5)
    return out


def _c_from_valid(
    key: str,
    interior: torch.Tensor,
    intensity: torch.Tensor,
) -> torch.Tensor:
    """Detached validity ``c``: intensity (not air/sat) and not-boundary."""
    c = interior.bool() & intensity.bool()
    # Endpoint intensity for this relation.
    if key.startswith(FAMILY_OPP_CONTRAST + "/"):
        _, ax, d_s = key.split("/")
        c = c & _endpoint_intensity(intensity, ax, (int(d_s), -int(d_s)))
    elif key.startswith(FAMILY_SIGNED_FD + "/") or key.startswith(FAMILY_LP_FD + "/"):
        _, ax, d_s = key.split("/")
        c = c & _endpoint_intensity(intensity, ax, (int(d_s),))
    elif key.startswith(FAMILY_ORDINAL_NB6 + "/"):
        name = key.split("/")[1]
        ax = name[-1]
        off = 1 if name[0] == "+" else -1
        c = c & _endpoint_intensity(intensity, ax, (off,))
    return c


def pair_gate_mask(
    lr: torch.Tensor,
    l_ref: torch.Tensor,
    *,
    families: Optional[Union[str, Sequence[str]]] = None,
    kappa: float = KAPPA,
    sigma: Optional[StatLike] = None,
    eps: float = EPS,
    maps_lr: Optional[Mapping[str, torch.Tensor]] = None,
    maps_ref: Optional[Mapping[str, torch.Tensor]] = None,
    valids: Optional[Mapping[str, torch.Tensor]] = None,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
) -> Dict[str, Any]:
    """Pair-conditioned accept/reject mask (fully stop-grad).

    ``m = 1[|Δ_LR| > κ σ] · 1[sign(Δ_LR)==sign(Δ_ref)] · c``

    ``H_r`` / ``D(H_r)`` (via ``l_ref = A_v(D(H_r))``) only vote on
    *sign*. Magnitude agreement is not required. ``σ`` defaults to a
    per-key MAD of ``Δ_LR`` with floor ``eps``.
    """
    fams = _normalize_families(families)
    with torch.no_grad():
        if maps_lr is None or valids is None:
            maps_lr, valids = relation_maps(lr.detach(), fams)
        else:
            maps_lr = {k: v.detach() for k, v in maps_lr.items()}
            valids = {k: v.detach().bool() for k, v in valids.items()}
        if maps_ref is None:
            maps_ref, _ = relation_maps(l_ref.detach(), fams)
        else:
            maps_ref = {k: v.detach() for k, v in maps_ref.items()}
        intensity = valid_intensity_mask(lr.detach(), air_hi=air_hi, sat_lo=sat_lo)
        m_out: Dict[str, torch.Tensor] = {}
        s_out: Dict[str, torch.Tensor] = {}
        c_out: Dict[str, torch.Tensor] = {}
        sig_out: Dict[str, torch.Tensor] = {}
        mu_out: Dict[str, torch.Tensor] = {}
        for key in sorted(maps_lr):
            d_lr = maps_lr[key].detach().float()
            d_ref = maps_ref[key].detach().float()
            interior = valids[key].bool()
            c = _c_from_valid(key, interior, intensity)
            if sigma is None:
                sig = _mad_scale(d_lr, c, eps=eps)
            else:
                sig = _stat_for_key(sigma, key, d_lr)
            sig = sig.detach().clamp_min(float(eps))
            s = torch.sign(d_lr)
            s_ref = torch.sign(d_ref)
            high = d_lr.abs() > (float(kappa) * sig)
            agree = s == s_ref
            # sign(0)==0 never agrees with a nonzero Δ_LR; low-confidence
            # zeros are also excluded by ``high``.
            m = (high & agree & c).to(dtype=d_lr.dtype)
            m_out[key] = m.detach()
            s_out[key] = s.detach()
            c_out[key] = c.detach()
            sig_out[key] = sig.detach()
            mu_out[key] = (sig * 0.0 + sig).detach()  # same value, 0-dim or broadcast
        return {
            "m": m_out,
            "s": s_out,
            "c": c_out,
            "sigma": sig_out,
            "mu_scale": sig_out,
            "maps_lr": dict(maps_lr),
            "maps_ref": dict(maps_ref),
            "valids": {k: v.bool() for k, v in valids.items()},
            "families": fams,
            "kappa": float(kappa),
            "eps": float(eps),
            "stop_gradient": True,
        }


def _resolve_sigma_ref_for_key(
    sigma_ref: Optional[StatLike],
    key: str,
    like: torch.Tensor,
    *,
    sigma_eff: torch.Tensor,
    sigma_ref_global: Optional[float],
    eps: float,
) -> torch.Tensor:
    """Per-key ``σ_ref`` with global fallback; default = ``σ_eff`` (factor 1)."""
    if sigma_ref is None:
        if sigma_ref_global is not None:
            return like.new_tensor(float(sigma_ref_global)).detach().clamp_min(float(eps))
        return sigma_eff.detach().clamp_min(float(eps))
    if isinstance(sigma_ref, Mapping):
        if key in sigma_ref:
            return _stat_for_key(sigma_ref, key, like).clamp_min(float(eps))
        if sigma_ref_global is not None:
            return like.new_tensor(float(sigma_ref_global)).detach().clamp_min(float(eps))
        # Missing key → global median of provided refs if any, else σ_eff.
        vals = [
            float(v.detach().item()) if torch.is_tensor(v) else float(v)
            for v in sigma_ref.values()
        ]
        if vals:
            med = float(sorted(vals)[len(vals) // 2])
            return like.new_tensor(med).detach().clamp_min(float(eps))
        return sigma_eff.detach().clamp_min(float(eps))
    return _stat_for_key(sigma_ref, key, like).clamp_min(float(eps))


def compute_L_obs_ord(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    l_ref: torch.Tensor,
    *,
    families: Optional[Union[str, Sequence[str]]] = None,
    kappa: float = KAPPA,
    c_mu: float = C_MU,
    eps: float = EPS,
    beta: float = HUBER_BETA_OBS,
    sigma: Optional[StatLike] = None,
    sigma_ref: Optional[StatLike] = None,
    sigma_floor: Optional[StatLike] = None,
    sigma_ref_global: Optional[float] = None,
    gate: Optional[Mapping[str, Any]] = None,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Pair-gated ordinal margin on ``Δ_pred = Q(Lhat)`` (V3 Layer-1).

    Detection unchanged: ``μ = c_μ · σ``, eligibility ``m``, signs ``s``.
    Dimensionless severity + Jacobian compensation::

        σ_eff = max(σ_key, σ_floor,key)
        z = ReLU(μ − s Δ_pred) / σ_eff
        L_geo = (σ_eff / σ_ref,key) · mean_eligible(m ρ(z))

    so ``∂L/∂h = ρ'(z)/σ_ref`` per eligible relation. Missing ``σ_ref`` keys
    fall back to ``sigma_ref_global`` (else ``σ_eff``, factor 1).

    ``σ``, ``m``, ``s``, floors/refs, and ``Δ_ref`` are stop-grad. Gradients
    flow only through ``Δ_pred`` (hence ``Lhat``).
    """
    if lhat.shape != lr.shape or lr.shape != l_ref.shape:
        raise ValueError(
            f"lhat/lr/l_ref shapes must match, got "
            f"{tuple(lhat.shape)} {tuple(lr.shape)} {tuple(l_ref.shape)}"
        )
    fams = _normalize_families(families)
    maps_pred, _ = relation_maps(lhat, fams)
    if gate is None:
        gate = pair_gate_mask(
            lr,
            l_ref,
            families=fams,
            kappa=kappa,
            sigma=sigma,
            eps=eps,
            air_hi=air_hi,
            sat_lo=sat_lo,
        )
    m_maps = {k: gate["m"][k].detach() for k in maps_pred}
    s_maps = {k: gate["s"][k].detach() for k in maps_pred}
    sig_maps = gate["sigma"]
    cmu = float(c_mu)
    eps_u = float(eps)
    dev_type = "cuda" if lhat.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        hinge_maps: Dict[str, torch.Tensor] = {}
        resid_maps: Dict[str, torch.Tensor] = {}
        mu_maps: Dict[str, torch.Tensor] = {}
        z_maps: Dict[str, torch.Tensor] = {}
        sig_eff_maps: Dict[str, torch.Tensor] = {}
        sig_ref_maps: Dict[str, torch.Tensor] = {}
        v_flat: List[torch.Tensor] = []
        m_flat: List[torch.Tensor] = []
        hinge_flat: List[torch.Tensor] = []
        z_flat: List[torch.Tensor] = []
        for key in sorted(maps_pred):
            d_pred = maps_pred[key].float()
            m = m_maps[key].to(dtype=d_pred.dtype)
            s = s_maps[key].to(dtype=d_pred.dtype)
            sig = _stat_for_key(sig_maps, key, d_pred).clamp_min(eps_u)
            if sigma_floor is None:
                sig_floor = sig.new_zeros(())
            elif isinstance(sigma_floor, Mapping) and key not in sigma_floor:
                # Missing floor key → 0 (σ_eff = σ_key).
                sig_floor = sig.new_zeros(())
            else:
                sig_floor = _stat_for_key(sigma_floor, key, d_pred).clamp_min(0.0)
            sig_eff = torch.maximum(sig, sig_floor.to(dtype=sig.dtype)).clamp_min(eps_u)
            sig_ref_k = _resolve_sigma_ref_for_key(
                sigma_ref,
                key,
                d_pred,
                sigma_eff=sig_eff,
                sigma_ref_global=sigma_ref_global,
                eps=eps_u,
            )
            mu = (cmu * sig).detach()
            # One-sided ordinal margin. No lower-side; no |Δ_pred-Δ_LR|.
            hinge = torch.relu(mu - s * d_pred)
            z = hinge / sig_eff
            rho_z = one_sided_huber(z, float(beta))
            # Compensation so ∂L/∂h = ρ'(z)/σ_ref per eligible site.
            compensated = (sig_eff / sig_ref_k) * rho_z
            resid = m * hinge
            hinge_maps[key] = hinge
            resid_maps[key] = resid
            mu_maps[key] = mu
            z_maps[key] = z.detach()
            sig_eff_maps[key] = sig_eff.detach()
            sig_ref_maps[key] = sig_ref_k.detach()
            v_flat.append((m * compensated).reshape(-1))
            m_flat.append(m.reshape(-1))
            hinge_flat.append(hinge.reshape(-1))
            z_flat.append((m * z).reshape(-1))
        m_cat = torch.cat(m_flat, dim=0)
        v_cat = torch.cat(v_flat, dim=0)
        h_cat = torch.cat(hinge_flat, dim=0)
        z_cat = torch.cat(z_flat, dim=0)
        n_elig = int((m_cat > 0).detach().sum().item())
        n_active = int(((m_cat > 0) & (h_cat > 0)).detach().sum().item())
        denom = max(float(n_elig), 1.0)
        # Exact zero loss *and* gradient when every eligible site meets μ.
        if n_active == 0:
            loss = lhat.sum() * 0.0
            z_mean = 0.0
        else:
            loss = v_cat.sum() / denom
            z_mean = float((z_cat.sum() / denom).detach().item())
    extras: Dict[str, Any] = {
        "maps_pred": maps_pred,
        "maps_lr": gate["maps_lr"],
        "maps_ref": gate["maps_ref"],
        "m": m_maps,
        "s": s_maps,
        "c": gate["c"],
        "sigma": {k: sig_maps[k].detach() for k in maps_pred},
        "sigma_eff": sig_eff_maps,
        "sigma_ref": sig_ref_maps,
        "mu": mu_maps,
        "hinge": hinge_maps,
        "z": z_maps,
        "z_geo_mean": z_mean,
        "residual": resid_maps,
        "families": fams,
        "kappa": float(kappa),
        "c_mu": cmu,
        "eps": float(eps),
        "N_eligible": n_elig,
        "N_active": n_active,
        "denom": denom,
        "active": n_active > 0,
        "L_obs_ord": float(loss.detach().item()),
        "uses_delta_lr_amplitude": False,
        "uses_d_hr_as_target": False,
        "uses_f_lr_minus_hr": False,
        "stop_gradient": True,
    }
    extras.update(crop_score_max_residual(extras))
    return loss, extras


def crop_score_max_residual(
    residual: Union[Mapping[str, Any], Mapping[str, torch.Tensor], torch.Tensor],
    m: Optional[Union[Mapping[str, torch.Tensor], torch.Tensor]] = None,
    *,
    tol: float = FALSE_ACTIVE_TOL,
) -> Dict[str, Any]:
    """Official crop score: max eligible residual (0 if none eligible).

    ``r_i = m_i · [μ - s Δ_pred]_+``. Eligibility is the pair-gate ``m``
    only. ``t_crop`` is *not* calibrated here (later cross-fit H0 so
    crop FAR ≈ 0.05). False-active = eligible and residual > ``tol``.
    Target (later campaign): median false-active fraction ≤ 0.005.
    """
    if m is None and isinstance(residual, Mapping) and "residual" in residual:
        m = residual["m"]  # type: ignore[index]
        residual = residual["residual"]  # type: ignore[index]
    if isinstance(residual, Mapping):
        keys = sorted(residual)
        r_list = [residual[k].detach().float().reshape(-1) for k in keys]
        if m is None:
            m_list = [torch.ones_like(t) for t in r_list]
        elif isinstance(m, Mapping):
            m_list = [m[k].detach().float().reshape(-1) for k in keys]
        else:
            raise TypeError("m must be a dict when residual is a dict")
        r_cat = torch.cat(r_list, dim=0)
        m_cat = torch.cat(m_list, dim=0)
    else:
        r_cat = residual.detach().float().reshape(-1)
        if m is None:
            m_cat = torch.ones_like(r_cat)
        else:
            if isinstance(m, Mapping):
                raise TypeError("m must be a tensor when residual is a tensor")
            m_cat = m.detach().float().reshape(-1)
        if int(m_cat.numel()) != int(r_cat.numel()):
            raise ValueError("residual and m must have the same number of elements")
    gated = m_cat * r_cat
    n_elig = int((m_cat > 0).sum().item())
    if n_elig == 0:
        score = r_cat.new_zeros(())
    else:
        score = gated.max()
        if float(score.item()) < 0.0:
            score = r_cat.new_zeros(())
    n_false = int(((m_cat > 0) & (gated > float(tol))).sum().item())
    frac = float(n_false) / float(max(n_elig, 1))
    return {
        "score": score.detach(),
        "crop_score": float(score.detach().item()),
        "n_eligible": n_elig,
        "n_false_active": n_false,
        "false_active_frac": frac,
        "rule": OFFICIAL_H0_RULE,
        "crop_far_target": CROP_FAR_TARGET,
        "false_active_frac_target": FALSE_ACTIVE_FRAC_TARGET,
        "tol": float(tol),
    }
