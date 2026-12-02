#!/usr/bin/env python3
"""Isolated Real-Pair Dual-Anchor measurement loss (PIN ``L_meas``).

This module is the exclusive trainer path when
``measurement.pair_conditioned_measurement_dual_anchor.enabled`` is true.
It does **not** launch training. It does **not** fall back to voxel L1.

Role split (implement exactly)::

    L_meas = 0.7 * Lbar_HR + 0.3 * Lbar_LR + λ_safe * L_safe_raw
    Lbar_HR = c_HR * loss_meas_hr
    Lbar_LR = c_LR * loss_meas_lr
    L_safe_raw = L_geo + ρ(v_copy) + (s_sf/s_sf_ref) ρ(v_struct) + L_energy
    L_geo / L_energy are V3 Layer-1 dimensionless + Jacobian-compensated
    (ρ per eligible geo site / per energy band). No max / WTA.
    λ_safe = SAFETY_COEFF = 1.0    # applied exactly once (assemble / da_mult)

Arm B (``lr_anchor.enabled: true``, this yaml after calib)::

    L_synth + 0.7 Lbar_HR + 0.3 Lbar_LR + L_safe

Arm A (``lr_anchor.enabled: false``)::

    L_synth + Lbar_HR + L_safe

``c_HR``, ``c_LR``, copy ``warning_threshold`` / ``hard_threshold`` default
to unset. Loading this recipe for training without filled calibration
**raises**. Placeholders such as ``1.0`` that silently train are forbidden
in the shipped yaml (comments say ``TO_BE_CALIBRATED``).

``loss_meas_hr`` is the validated PCM v1 pair path:
``compute_pair_branch`` + trainer HR L1 ``mean|H_replay - H_r|``.
It is not numerically modified.

``loss_meas_lr`` is filtered real-LR L1 (σ=1 separable Gaussian). Target
is filtered ``L_r``, never ``D(H_r)``. ``D(H_real)`` is frozen-but-open
(``apply_frozen_d``; never ``no_grad``). ``A_v`` coefficients are detached.

``L_meas_safe`` is a peer-level envelope. Internal diagnostics are
``safe_geo``, ``safe_copy``, ``safe_struct``, ``safe_energy``. Do not log
``L_ordinal`` / ``L_nc`` / ``L_sf`` / ``L_ceil`` as peer ``L_meas`` terms.

Gradient cap (stability ceiling, not a target share)::

    ||g_safe||_2  ≤  cap_ratio ||g_dense||_2   # V3 default 0.05

``g_dense = ∇_θ (L_synth + 0.7 Lbar_HR + 0.3 Lbar_LR)`` (Arm B).
Norm is the global L2 of concatenated trainable SR parameter gradients
(fp32, after AMP unscale). Rank-consistent after DDP allreduce.

Copy-safety POLICY (locked thresholds; do not retune on
object-eval / test volumes)::

    * Per-crop differentiable ``safe_copy`` hinge activates ABOVE
      ``warning_threshold`` (ReLU of α̂ − warning). Exact zero at/below.
    * Do **not** hard-stop training because one crop exceeds
      ``hard_threshold``. Acceptable-reference crop max already exceeds it.
    * Hard-stop only when **either**:
        (1) validation median α̂ ≥ warning for two consecutive *fixed*
            evaluations, or
        (2) validation p90 α̂ ≥ hard for two consecutive *fixed*
            evaluations.
    * Log hinge-activation fraction and the α̂ trajectory (median / p90).
    * Thresholds stay at the locked train-only ROC values. Never retune
      them on Femur_74 or TEST_REJECT_KEYS.

See ``evaluate_copy_hardstop_policy``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from nps_dp import BandMachinery, N_BANDS, one_sided_huber
from pair_conditioned_measurement import (
    DEFAULT_OBS_HUBER_BETA,
    DEFAULT_SF_HUBER_BETA,
    EPS,
    PairConditionedScales,
    compute_L_sf,
    compute_pair_branch,
    make_replay_generator,
    replay_seed_u64,
    sf_scalar_energy,
    _param_buffer_digest,
)
from pair_conditioned_measurement_bplus import (
    apply_affine,
    apply_frozen_d,
    compute_alpha_hat,
    edge_mask_from_gradients,
    fft_bandpass,
    gaussian_kernel1d,
    local_energy_maps,
    robust_affine_per_volume,
    robust_affine_per_volume_checked,
    separable_gaussian,
    valid_intensity_mask,
    _band_index,
    _band_machinery_for,
)
from pair_conditioned_measurement_ordinal import (
    FAMILY_LP_FD,
    compute_L_obs_ord,
)

# ---------------------------------------------------------------------------
# Locked constants (not estimated on val/test; not silent 1.0 calib)
# ---------------------------------------------------------------------------

assert EPS == 1e-8
HUBER_BETA_OBS = float(DEFAULT_OBS_HUBER_BETA)  # 0.1
HUBER_BETA_SF = float(DEFAULT_SF_HUBER_BETA)  # 1.0
GAUSSIAN_SIGMA_LR = 1.0
W_HR = 0.7
W_LR = 0.3
SAFETY_COEFF = 1.0
# V3 default. Configurable via yaml; hard equality lock only when
# ``lock_cap_ratio: true`` (v3 configs). Historical v2 yaml may keep 0.20.
CAP_RATIO = 0.05
# V3 §6 Layer-2: severity clamp for normalized_direction / cotangent.
Z_MAX = 4.0
LAYER2_COMPONENT_ORDER: Tuple[str, ...] = ("geo", "copy", "struct", "energy")
# V3.1 cotangent: relative dose bound ‖u‖ ≤ ρ_h ‖v_lr‖ (replaces hreal_gain
# + param-space cap on the production path). Locked when lock_rho_h=true.
SAFETY_RHO_H = 0.10
# Legacy V3 Layer-2 magnitude gain (loss / normalized_direction modes only).
# Pre-registered from from-scratch natural_fixed_panel_audit.json median
# raw_safe_over_dense ≈ 321 (seed 20260903, n=8 foreground train crops):
# target median ‖g_safe‖/‖g_dense‖ ≈ 0.02 → gain = 0.02 / 321.
# NOT used by gradient_mode=cotangent (production).
SAFETY_HREAL_GAIN = 6.230529595015576e-5
SAFETY_HREAL_GAIN_TARGET_RATIO = 0.02
SAFETY_HREAL_GAIN_PANEL_MEDIAN = 321.0

# Locked copy-safety thresholds (train-only crop ROC). Provisional — do not
# retune on object-eval / test volumes. Hinge is ABOVE warning, not hard-stop.
COPY_WARNING_THRESHOLD_LOCKED = 0.27926166355609894
COPY_HARD_THRESHOLD_LOCKED = 0.4476819008588791
COPY_HARDSTOP_CONSECUTIVE_EVALS = 2
COPY_REF = 1.0  # no inverse-frequency boost; optional unit scale

# Locked ordinal geometry floor (NOT the ordinal yaml default c_μ=1.0).
GEO_FAMILY = FAMILY_LP_FD
GEO_KAPPA = 2.0
GEO_C_MU = 0.15

# H-1 hard ceiling copied from the SURE experiment math (not imported).
# κ start value and s_b as specified for this dual-anchor lock.
ENERGY_KAPPA = 1.4856691902875903
ENERGY_S_B: Tuple[float, ...] = (
    0.004867542535066605,
    0.006810438819229603,
    0.003426080569624901,
    0.0004298407584428787,
)
# V3 §8: pre-declared BEFORE measuring gradients — median of ENERGY_S_B.
ENERGY_S_REF = float(
    sorted(ENERGY_S_B)[len(ENERGY_S_B) // 2 - 1]
    + sorted(ENERGY_S_B)[len(ENERGY_S_B) // 2]
) / 2.0
# Existing train-pair MAD s_sf (mad_scales.json); compensation factor = 1 until
# a future cal says otherwise. Locked as s_sf_ref.
S_SF_REF = 2.478597640991211

# V3 Layer-1 geo σ_ref / σ_floor (lp_fd keys). Locked from
# scripts/lmeas_dual_anchor/calibrate_v3_safety_refs.py (seed 3289493517, n=32).
GEO_SIGMA_REF: Optional[Dict[str, float]] = {
    "lp_fd/x/1": 0.02407899498939514,
    "lp_fd/x/2": 0.04160907864570618,
    "lp_fd/y/1": 0.027589667588472366,
    "lp_fd/y/2": 0.048863932490348816,
    "lp_fd/z/1": 0.015386998653411865,
    "lp_fd/z/2": 0.02703644335269928,
}
GEO_SIGMA_FLOOR: Optional[Dict[str, float]] = {
    "lp_fd/x/1": 0.012193804979324341,
    "lp_fd/x/2": 0.020985060930252077,
    "lp_fd/y/1": 0.013156029582023622,
    "lp_fd/y/2": 0.02243545949459076,
    "lp_fd/z/1": 0.009187796711921692,
    "lp_fd/z/2": 0.0164840966463089,
}
GEO_SIGMA_REF_GLOBAL: Optional[float] = 0.027313055470585823

TO_BE_CALIBRATED_TOKENS = frozenset(
    {"TO_BE_CALIBRATED", "NULL", "NONE", "UNSET", ""}
)

UNSET_CALIB_MSG = (
    "pair_conditioned_measurement_dual_anchor calibration constant {name} is "
    "unset (TO_BE_CALIBRATED/null). Refusing silent train. Fill a finite "
    "calibrated value before any optimizer step."
)

DUAL_ANCHOR_KEY = "pair_conditioned_measurement_dual_anchor"

_EXCLUSIVE_SIBLINGS: Tuple[str, ...] = (
    "pair_conditioned_measurement",
    "pair_conditioned_measurement_bplus",
    "pair_conditioned_measurement_ordinal",
    "pair_conditioned_measurement_sure",
    "noise_discrepancy",
    "sf_guardrail",
)


# ---------------------------------------------------------------------------
# Config / dispatch
# ---------------------------------------------------------------------------

def _parent_meas(meas: Mapping[str, Any]) -> Dict[str, Any]:
    if (
        "measurement" in meas
        and DUAL_ANCHOR_KEY not in meas
        and isinstance(meas.get("measurement"), Mapping)
    ):
        return dict(meas["measurement"])
    return dict(meas)


def _is_unset_calib(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().upper() in TO_BE_CALIBRATED_TOKENS:
        return True
    return False


def require_calib_float(value: Any, name: str) -> float:
    """Finite float or raise. ``None`` / ``TO_BE_CALIBRATED`` / NaN refuse."""
    if _is_unset_calib(value):
        raise ValueError(UNSET_CALIB_MSG.format(name=name))
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(UNSET_CALIB_MSG.format(name=name)) from exc
    if not math.isfinite(v):
        raise ValueError(UNSET_CALIB_MSG.format(name=name) + f" got {value!r}")
    return v


def dual_anchor_cfg(meas: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize ``measurement.pair_conditioned_measurement_dual_anchor``.

    Default ``enabled=False`` so old configs (key absent), including PCM v1,
    stay on their existing loss path. When enabled, mutually excludes v1 PCM,
    B+, ordinal, SURE, NPS-DP, and the independent SF guardrail.

    ``c_HR`` / ``c_LR`` / copy thresholds default to ``None``. Enabling
    without filled finite values raises (no silent ``1.0``).
    """
    parent = _parent_meas(meas)
    raw = dict(parent.get(DUAL_ANCHOR_KEY) or {})
    raw.setdefault("enabled", False)
    raw.setdefault("eps", EPS)
    raw.setdefault("huber_beta_obs", HUBER_BETA_OBS)
    raw.setdefault("huber_beta_sf", HUBER_BETA_SF)
    raw.setdefault("replay_gain", 1.0)
    raw.setdefault("w_hr", W_HR)
    raw.setdefault("w_lr", W_LR)
    raw.setdefault("safety_coeff", SAFETY_COEFF)
    raw.setdefault("cap_ratio", CAP_RATIO)
    raw.setdefault("lock_cap_ratio", False)
    raw.setdefault("gaussian_sigma_lr", GAUSSIAN_SIGMA_LR)
    # B0: 1 (global batch 2) or 2 (effective global batch 4). Default 1.
    raw.setdefault("gradient_accumulation", 1)
    # Calibration constants: NEVER default to 1.0.
    raw.setdefault("c_HR", None)
    raw.setdefault("c_LR", None)
    raw.setdefault("calibration_status", "TO_BE_CALIBRATED")
    lr_anchor = dict(raw.get("lr_anchor") or {})
    lr_anchor.setdefault("enabled", True)  # Arm B default
    raw["lr_anchor"] = lr_anchor
    geo = dict(raw.get("geometry") or raw.get("safe_geo") or {})
    geo.setdefault("family", GEO_FAMILY)
    geo.setdefault("kappa", GEO_KAPPA)
    geo.setdefault("c_mu", GEO_C_MU)
    geo.setdefault("sigma_ref", None)
    geo.setdefault("sigma_floor", None)
    geo.setdefault("sigma_ref_global", None)
    geo.setdefault("lock_sigma_refs", False)
    raw["geometry"] = geo
    copy_blk = dict(raw.get("copy") or raw.get("safe_copy") or {})
    copy_blk.setdefault("band", "b3")
    copy_blk.setdefault("warning_threshold", None)  # TO_BE_CALIBRATED
    copy_blk.setdefault("hard_threshold", None)  # TO_BE_CALIBRATED
    copy_blk.setdefault("copy_ref", COPY_REF)
    raw["copy"] = copy_blk
    energy = dict(raw.get("energy") or raw.get("safe_energy") or {})
    energy.setdefault("kappa", ENERGY_KAPPA)
    energy.setdefault("s_b", list(ENERGY_S_B))
    energy.setdefault("s_ref", ENERGY_S_REF)
    energy.setdefault("lock_s_ref", False)
    raw["energy"] = energy
    sf = dict(raw.get("sf") or raw.get("structural") or {})
    sf.setdefault("enabled", True)
    sf.setdefault("mode", "mean")
    sf.setdefault("s_sf_ref", S_SF_REF)
    sf.setdefault("lock_s_sf_ref", False)
    raw["sf"] = sf
    structural = dict(raw.get("structural") or {})
    structural.setdefault("enabled", True)
    structural.setdefault("s_sf_ref", sf.get("s_sf_ref", S_SF_REF))
    raw["structural"] = structural
    # V3.1 gradient mode. Code/v2 default ``loss`` (Layer-1 fallback);
    # V3.1 yaml sets ``cotangent``. ``loss`` / ``normalized_direction`` remain
    # selectable for tests/panels only (not production).
    safety = dict(raw.get("safety") or {})
    safety.setdefault("gradient_mode", "loss")
    safety.setdefault("z_max", Z_MAX)
    safety.setdefault("rho_h", SAFETY_RHO_H)
    safety.setdefault("lock_rho_h", False)
    # Timing A/B: enabled=false or timing_disable=true → u≡0 and skip stats island.
    safety.setdefault("enabled", True)
    safety.setdefault("timing_disable", False)
    # Statistics island dtype: fp32 (production) or amp (timing probe only).
    safety.setdefault("island_dtype", "fp32")
    # Layer-2 magnitude gain. Default 1.0 preserves historical v2 behaviour;
    # used only by loss / normalized_direction (legacy). Cotangent ignores it.
    if "hreal_gain" not in safety and raw.get("hreal_gain") is not None:
        safety["hreal_gain"] = raw.get("hreal_gain")
    safety.setdefault("hreal_gain", 1.0)
    safety.setdefault("lock_hreal_gain", False)
    raw["safety"] = safety
    pair = dict(raw.get("pair") or {})
    pair.setdefault("enabled", True)
    raw["pair"] = pair
    # Fixed Femur_74 val sentinel panel (training-/test-excluded). Not for tuning.
    panel = dict(raw.get("fixed_val_panel") or {})
    panel.setdefault("enabled", True)
    panel.setdefault(
        "sentinel_path",
        "assets/sentinel_crops.json",
    )
    panel.setdefault("max_crops", None)
    panel.setdefault("grad_health_crops", 2)
    # 0 = init audit; full-run schedule adds 20/100/500 + epoch hooks later.
    panel.setdefault("integrity_updates", [0])
    raw["fixed_val_panel"] = panel
    # Stratified foreground crop sampler (V3). Default OFF — None disables.
    sampler = dict(raw.get("sampler") or {})
    sampler.setdefault("foreground_frac", None)
    sampler.setdefault("air_hi", 0.05)
    sampler.setdefault("min_valid_frac", 0.01)
    sampler.setdefault("max_attempts", 64)
    raw["sampler"] = sampler
    # V3.1 precision: default ``dense`` = trainer amp_ctx (fp16 + GradScaler),
    # identical to synth / H_replay. Legacy: bf16 | fp16 | fp32.
    # safety_grad_scale (S_safe): used when dtype=fp16 under loss/normalized_direction
    # only; cotangent never uses a separate safety buffer.
    # h_real_query_chunk: null → measurement.query_chunk_size (not model.query_chunk).
    raw.setdefault("h_real_amp_dtype", "dense")
    raw.setdefault("safety_grad_scale", 1)
    raw.setdefault("h_real_query_chunk", None)

    raw["eps"] = float(raw["eps"])
    if abs(float(raw["eps"]) - float(EPS)) > 1e-20:
        raise ValueError(f"eps must match v1 ({EPS}), got {raw['eps']}")
    raw["w_hr"] = float(raw["w_hr"])
    raw["w_lr"] = float(raw["w_lr"])
    if abs(raw["w_hr"] - W_HR) > 1e-12 or abs(raw["w_lr"] - W_LR) > 1e-12:
        raise ValueError(
            f"dual-anchor mix is locked to {W_HR}/{W_LR}, got "
            f"w_hr={raw['w_hr']} w_lr={raw['w_lr']}"
        )
    raw["safety_coeff"] = float(raw["safety_coeff"])
    if abs(raw["safety_coeff"] - SAFETY_COEFF) > 1e-12:
        raise ValueError(
            f"safety coefficient is locked to {SAFETY_COEFF}, got {raw['safety_coeff']}"
        )
    raw["cap_ratio"] = float(raw["cap_ratio"])
    if not math.isfinite(raw["cap_ratio"]) or raw["cap_ratio"] <= 0.0:
        raise ValueError(f"cap_ratio must be a positive finite float, got {raw['cap_ratio']}")
    # Option (c): hard equality to CAP_RATIO only when lock_cap_ratio is true
    # (v3 yaml). Historical v2 configs with 0.20 still load.
    if bool(raw.get("lock_cap_ratio", False)):
        if abs(raw["cap_ratio"] - CAP_RATIO) > 1e-12:
            raise ValueError(
                f"cap_ratio is locked to {CAP_RATIO} (lock_cap_ratio=true), "
                f"got {raw['cap_ratio']}"
            )
    elif abs(raw["cap_ratio"] - CAP_RATIO) > 1e-12:
        # Soft mismatch: allow historical 0.20 while code default is 0.05.
        pass
    if str(geo.get("family")) != GEO_FAMILY:
        raise ValueError(f"geometry.family is locked to {GEO_FAMILY!r}")
    if abs(float(geo.get("kappa", GEO_KAPPA)) - GEO_KAPPA) > 1e-12:
        raise ValueError(f"geometry.kappa is locked to {GEO_KAPPA}")
    if abs(float(geo.get("c_mu", GEO_C_MU)) - GEO_C_MU) > 1e-12:
        raise ValueError(
            f"geometry.c_mu is locked to {GEO_C_MU} (not ordinal yaml default 1.0)"
        )
    geo["kappa"] = GEO_KAPPA
    geo["c_mu"] = GEO_C_MU
    geo["family"] = GEO_FAMILY
    if str(sf.get("mode", "mean")).lower() != "mean":
        raise ValueError(
            "dual-anchor safe_struct is mean one-sided SF only; "
            f"got mode={sf.get('mode')!r}"
        )
    s_b = [float(x) for x in energy["s_b"]]
    if len(s_b) != N_BANDS:
        raise ValueError(f"energy.s_b must have length {N_BANDS}, got {s_b}")
    energy["s_b"] = s_b
    energy["kappa"] = float(energy["kappa"])
    if abs(energy["kappa"] - ENERGY_KAPPA) > 1e-12:
        raise ValueError(f"energy.kappa is locked to {ENERGY_KAPPA}")
    for i, (a, b) in enumerate(zip(s_b, ENERGY_S_B)):
        if abs(float(a) - float(b)) > 1e-12:
            raise ValueError(
                f"energy.s_b[{i}] is locked to {ENERGY_S_B[i]}, got {a}"
            )
    energy["s_ref"] = float(energy.get("s_ref", ENERGY_S_REF))
    if bool(energy.get("lock_s_ref", False)):
        if abs(energy["s_ref"] - ENERGY_S_REF) > 1e-12:
            raise ValueError(
                f"energy.s_ref is locked to {ENERGY_S_REF}, got {energy['s_ref']}"
            )
    sf["s_sf_ref"] = float(sf.get("s_sf_ref", S_SF_REF))
    if bool(sf.get("lock_s_sf_ref", False)):
        if abs(sf["s_sf_ref"] - S_SF_REF) > 1e-12:
            raise ValueError(
                f"sf.s_sf_ref is locked to {S_SF_REF}, got {sf['s_sf_ref']}"
            )
    # Geometry σ_ref / σ_floor locks (v3).
    sig_ref = geo.get("sigma_ref")
    sig_floor = geo.get("sigma_floor")
    if bool(geo.get("lock_sigma_refs", False)):
        if GEO_SIGMA_REF is None or GEO_SIGMA_FLOOR is None:
            raise ValueError(
                "geometry.lock_sigma_refs=true but code GEO_SIGMA_REF/"
                "GEO_SIGMA_FLOOR are unset; run calibrate_v3_safety_refs.py"
            )
        if not isinstance(sig_ref, Mapping) or not isinstance(sig_floor, Mapping):
            raise ValueError(
                "geometry.sigma_ref / sigma_floor must be mappings when locked"
            )
        for k, v in GEO_SIGMA_REF.items():
            if k not in sig_ref or abs(float(sig_ref[k]) - float(v)) > 1e-12:
                raise ValueError(
                    f"geometry.sigma_ref[{k!r}] locked to {v}, got {sig_ref.get(k)!r}"
                )
        for k, v in GEO_SIGMA_FLOOR.items():
            if k not in sig_floor or abs(float(sig_floor[k]) - float(v)) > 1e-12:
                raise ValueError(
                    f"geometry.sigma_floor[{k!r}] locked to {v}, "
                    f"got {sig_floor.get(k)!r}"
                )
        gglob = geo.get("sigma_ref_global", GEO_SIGMA_REF_GLOBAL)
        if GEO_SIGMA_REF_GLOBAL is not None and gglob is not None:
            if abs(float(gglob) - float(GEO_SIGMA_REF_GLOBAL)) > 1e-12:
                raise ValueError(
                    f"geometry.sigma_ref_global locked to {GEO_SIGMA_REF_GLOBAL}, "
                    f"got {gglob}"
                )
    gm = str(safety.get("gradient_mode", "loss")).lower()
    if gm not in ("loss", "normalized_direction", "cotangent"):
        raise ValueError(
            "safety.gradient_mode must be 'loss', 'normalized_direction', or "
            f"'cotangent', got {safety.get('gradient_mode')!r}"
        )
    safety["gradient_mode"] = gm
    safety["enabled"] = bool(safety.get("enabled", True))
    safety["timing_disable"] = bool(safety.get("timing_disable", False))
    island_dtype = str(safety.get("island_dtype", "fp32") or "fp32").lower()
    if island_dtype not in ("fp32", "amp"):
        raise ValueError(
            "safety.island_dtype must be 'fp32' or 'amp', "
            f"got {safety.get('island_dtype')!r}"
        )
    safety["island_dtype"] = island_dtype
    z_max = float(safety.get("z_max", Z_MAX))
    if not math.isfinite(z_max) or z_max <= 0.0:
        raise ValueError(f"safety.z_max must be a positive finite float, got {z_max}")
    safety["z_max"] = z_max
    rho_h = float(safety.get("rho_h", SAFETY_RHO_H))
    if not math.isfinite(rho_h) or rho_h <= 0.0:
        raise ValueError(f"safety.rho_h must be a positive finite float, got {rho_h}")
    if bool(safety.get("lock_rho_h", False)):
        if abs(rho_h - float(SAFETY_RHO_H)) > 1e-12:
            raise ValueError(
                f"safety.rho_h is locked to {SAFETY_RHO_H} "
                f"(lock_rho_h=true), got {rho_h}"
            )
    safety["rho_h"] = rho_h
    safety["lock_rho_h"] = bool(safety.get("lock_rho_h", False))
    hreal_gain = float(safety.get("hreal_gain", 1.0))
    if not math.isfinite(hreal_gain) or hreal_gain <= 0.0:
        raise ValueError(
            f"safety.hreal_gain must be a positive finite float, got {hreal_gain}"
        )
    safety["hreal_gain"] = hreal_gain
    if bool(safety.get("lock_hreal_gain", False)):
        if abs(hreal_gain - float(SAFETY_HREAL_GAIN)) > 1e-18:
            raise ValueError(
                f"safety.hreal_gain is locked to {SAFETY_HREAL_GAIN} "
                f"(lock_hreal_gain=true), got {hreal_gain}"
            )
    safety["lock_hreal_gain"] = bool(safety.get("lock_hreal_gain", False))
    h_amp = str(raw.get("h_real_amp_dtype", "dense") or "dense").lower()
    if h_amp not in ("dense", "bf16", "fp16", "fp32"):
        raise ValueError(
            "h_real_amp_dtype must be dense|bf16|fp16|fp32, "
            f"got {raw.get('h_real_amp_dtype')!r}"
        )
    raw["h_real_amp_dtype"] = h_amp
    raw["safety"] = safety
    raw["geometry"] = geo
    raw["energy"] = energy
    raw["sf"] = sf
    raw["copy"] = copy_blk
    raw["structural"] = structural

    raw["_recognized"] = True
    raw["_trainer_dispatch"] = "dual_anchor" if bool(raw["enabled"]) else "off"

    if bool(raw["enabled"]):
        if parent.get("meas_lr_side") is None:
            raise ValueError(
                "pair_conditioned_measurement_dual_anchor requires "
                "measurement.meas_lr_side"
            )
        for key in _EXCLUSIVE_SIBLINGS:
            other = parent.get(key) or {}
            if bool(other.get("enabled")):
                raise ValueError(
                    "pair_conditioned_measurement_dual_anchor.enabled cannot "
                    f"stack with {key}.enabled"
                )
        # Refuse training with unset calibration (no silent 1.0).
        require_calib_float(raw.get("c_HR"), "c_HR")
        require_calib_float(raw.get("c_LR"), "c_LR")
        raw["c_HR"] = require_calib_float(raw.get("c_HR"), "c_HR")
        raw["c_LR"] = require_calib_float(raw.get("c_LR"), "c_LR")
        if safety["enabled"] or panel["enabled"]:
            wthr = require_calib_float(
                copy_blk.get("warning_threshold"), "copy.warning_threshold"
            )
            hthr = require_calib_float(
                copy_blk.get("hard_threshold"), "copy.hard_threshold"
            )
            if not (hthr > wthr):
                raise ValueError(
                    "copy.hard_threshold must be strictly greater than "
                    f"copy.warning_threshold (got hard={hthr}, warning={wthr})"
                )
            copy_blk["warning_threshold"] = wthr
            copy_blk["hard_threshold"] = hthr
    try:
        ga = int(raw.get("gradient_accumulation", 1) or 1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"gradient_accumulation must be 1 or 2, got {raw.get('gradient_accumulation')!r}"
        ) from exc
    if ga not in (1, 2):
        raise ValueError(f"gradient_accumulation must be 1 or 2, got {ga}")
    raw["gradient_accumulation"] = ga

    amp_dtype = str(raw.get("h_real_amp_dtype", "dense") or "dense").lower()
    if amp_dtype not in ("dense", "bf16", "fp16", "fp32"):
        raise ValueError(
            "h_real_amp_dtype must be one of dense|bf16|fp16|fp32, "
            f"got {raw.get('h_real_amp_dtype')!r}"
        )
    raw["h_real_amp_dtype"] = amp_dtype
    try:
        s_safe = float(raw.get("safety_grad_scale", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"safety_grad_scale must be a positive finite float, "
            f"got {raw.get('safety_grad_scale')!r}"
        ) from exc
    if not math.isfinite(s_safe) or s_safe <= 0.0:
        raise ValueError(
            f"safety_grad_scale must be a positive finite float, got {s_safe}"
        )
    raw["safety_grad_scale"] = s_safe
    hqc = raw.get("h_real_query_chunk", None)
    if hqc is not None:
        try:
            hqc_i = int(hqc)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"h_real_query_chunk must be null or int >= 1, got {hqc!r}"
            ) from exc
        if hqc_i < 1:
            raise ValueError(
                f"h_real_query_chunk must be null or int >= 1, got {hqc_i}"
            )
        raw["h_real_query_chunk"] = hqc_i
    else:
        raw["h_real_query_chunk"] = None
    return raw


def assert_dual_anchor_recognized(cfg: Mapping[str, Any]) -> None:
    """Raise if the yaml has the dual-anchor key but validate did not see it.

    Prevents the historical bug: an unknown PCM/NPS-DP-style key silently
    running voxel L1.
    """
    meas = cfg.get("measurement") if isinstance(cfg, Mapping) else None
    if not isinstance(meas, Mapping):
        return
    if DUAL_ANCHOR_KEY not in meas:
        return
    da = meas.get(DUAL_ANCHOR_KEY)
    if not isinstance(da, Mapping) or not bool(da.get("_recognized")):
        raise ValueError(
            "measurement.pair_conditioned_measurement_dual_anchor is present "
            "but was not recognized/normalized by validate_measurement_cfg. "
            "Refusing silent voxel-L1 fallback."
        )


def resolve_meas_dispatch(meas: Mapping[str, Any]) -> str:
    """Exclusive measurement dispatch label.

    Returns ``dual_anchor`` / ``pcm`` / ``npsdp`` / ``voxel_l1``.
    Dual-anchor enabled always wins and never resolves to voxel L1.
    """
    da = meas.get(DUAL_ANCHOR_KEY) or {}
    if bool(da.get("enabled")):
        if not bool(da.get("_recognized")):
            raise ValueError(
                "dual_anchor.enabled is true but the block was not recognized "
                "by validate_measurement_cfg; refusing voxel L1"
            )
        return "dual_anchor"
    pcm = meas.get("pair_conditioned_measurement") or {}
    if bool(pcm.get("enabled")):
        return "pcm"
    nd = meas.get("noise_discrepancy") or {}
    if bool(nd.get("enabled")):
        return "npsdp"
    return "voxel_l1"


def assert_not_voxel_l1_when_dual_anchor(meas: Mapping[str, Any]) -> None:
    """Hard stop: dual-anchor enabled ⇒ voxel L1 / stage_b_real_losses forbidden."""
    if resolve_meas_dispatch(meas) == "dual_anchor":
        raise RuntimeError(
            "pair_conditioned_measurement_dual_anchor.enabled is true: "
            "voxel L1 / stage_b_real_losses_on_batch is forbidden. "
            "Use dual_anchor_losses_and_backward."
        )


# ---------------------------------------------------------------------------
# HR anchor (validated PCM pair path; not numerically modified)
# ---------------------------------------------------------------------------

def compute_loss_meas_hr(
    h_replay: torch.Tensor,
    h_r: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Trainer HR L1: ``mean|H_replay - H_r|``.

    Caller builds ``L_replay`` with ``compute_pair_branch`` (same inputs,
    D-conditioning, replay RNG, crop alignment) and ``H_replay = F(L_replay)``.
    This function is that L1 only — do not change it.
    """
    if h_replay.shape != h_r.shape:
        raise ValueError(
            f"H_replay {tuple(h_replay.shape)} != H_r {tuple(h_r.shape)}"
        )
    loss = (h_replay - h_r).abs().mean()
    val = float(loss.detach().item())
    return loss, {
        "loss_meas_hr": val,
        "loss_pair": val,  # optional alias for old PCM tools
    }


# ---------------------------------------------------------------------------
# LR anchor (filtered real LR; never D(H_r) as a target)
# ---------------------------------------------------------------------------

def filter_lr_gaussian(
    x: torch.Tensor,
    sigma: float = GAUSSIAN_SIGMA_LR,
) -> torch.Tensor:
    """Separable 3D Gaussian σ=1 (bplus ``separable_gaussian``, zero pad)."""
    return separable_gaussian(x.float(), float(sigma))


def compute_loss_meas_lr(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    *,
    sigma: float = GAUSSIAN_SIGMA_LR,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """``mean(|G_σ * Lhat - G_σ * L_r|)`` with identical filter both sides.

    Target is filtered real LR. ``D(H_r)`` is not a centre. Primary loss is
    signed spatially localized voxel L1 of filtered volumes (not energy/L2
    / band RMS / full-band raw L1).
    """
    if lhat.shape != lr.shape:
        raise ValueError(f"lhat {tuple(lhat.shape)} != lr {tuple(lr.shape)}")
    sig = float(sigma)
    dev_type = "cuda" if lhat.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        pred_f = filter_lr_gaussian(lhat, sig)
        tgt_f = filter_lr_gaussian(lr, sig)
        delta = pred_f - tgt_f
        if mask is not None:
            m = mask.to(device=delta.device, dtype=torch.bool)
            if int(m.sum().item()) == 0:
                loss = delta.sum() * 0.0
            else:
                loss = delta[m].abs().mean()
        else:
            loss = delta.abs().mean()
    raw = (lhat.detach() - lr.detach()).abs()
    extras: Dict[str, Any] = {
        "loss_meas_lr": float(loss.detach().item()),
        "lp_meas_l1": float(loss.detach().item()),
        "raw_meas_l1": float(raw.mean().item()),
        "sigma": sig,
        "residual_map": delta.detach(),
        "raw_residual_map": raw.detach(),
        "uses_d_hr_as_target": False,
        "uses_fullband_raw_l1_as_primary": False,
    }
    return loss, extras


def dog_band_residual_energy(
    resid: torch.Tensor,
) -> Dict[str, float]:
    """B0–B3 residual energy via the existing DoG bank (diagnostic only)."""
    maps = local_energy_maps(resid.detach().float(), "dog_gaussian")
    return {k: float(v.detach().mean().item()) for k, v in maps.items()}


# ---------------------------------------------------------------------------
# Differentiable α̂ (n_hp / D(H_r) / A_v / edge mask detached)
# ---------------------------------------------------------------------------

def alpha_hat_differentiable(
    lhat: torch.Tensor,
    ref: torch.Tensor,
    n_hp: torch.Tensor,
    mach: BandMachinery,
    band: int,
    edge_mask: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    """``α̂ = <B_hp(Lhat - ref), n_hp> / (||n_hp||² + ε)``.

    Grads through ``lhat`` only. ``ref`` / ``n_hp`` / mask are detached.
    """
    ref_d = ref.detach().float()
    n = n_hp.detach().float()
    bh = fft_bandpass(lhat.float() - ref_d, mach, int(band))
    if edge_mask is not None:
        w = (~edge_mask.bool()).to(dtype=bh.dtype)
        while w.ndim < bh.ndim:
            w = w.unsqueeze(0)
        w = w.detach()
        bh = bh * w
        n = (n * w).detach()
    nsq = (n * n).sum()
    return (bh * n).sum() / (nsq + float(eps))


def dimensionless_violation(
    raw: torch.Tensor,
    threshold: float,
    transition_scale: float,
    *,
    connect: torch.Tensor,
    eps: float = EPS,
) -> Tuple[torch.Tensor, bool]:
    """``v = [(raw - threshold) / (scale + ε)]_+``. Exact zero inside envelope."""
    scale = float(transition_scale)
    if scale <= 0.0:
        raise ValueError(f"transition_scale must be > 0, got {scale}")
    z = torch.relu((raw.float() - float(threshold)) / (scale + float(eps)))
    active = bool(float(z.detach().reshape(-1).max().item()) > 0.0)
    if not active:
        v = connect.sum() * 0.0
    else:
        # Mandatory FP32 violation normalize — never downcast to fp16 connect dtype.
        v = z.reshape(()).float() if z.ndim == 0 else z.float().mean()
        if v.ndim > 0:
            v = v.mean()
    return v, active


# ---------------------------------------------------------------------------
# Copy-safety POLICY (hinge vs hard-stop)
# ---------------------------------------------------------------------------


def copy_hinge_active(alpha_hat: Any, warning_threshold: float) -> bool:
    """Per-crop hinge is on iff ``α̂ > warning`` (matches ReLU in ``compute_v_copy``)."""
    try:
        a = float(alpha_hat)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(a):
        return False
    return a > float(warning_threshold)


def copy_activation_fraction(
    alpha_hats: Sequence[Any],
    warning_threshold: float,
) -> float:
    """Fraction of finite α̂ values strictly above the warning hinge."""
    xs = []
    for v in alpha_hats:
        try:
            a = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(a):
            xs.append(a)
    if not xs:
        return 0.0
    return float(sum(1 for a in xs if a > float(warning_threshold))) / float(len(xs))


def alpha_hat_trajectory(alpha_hats: Sequence[Any]) -> Dict[str, Any]:
    """Median / p90 / max of finite crop α̂ (logging only; not a threshold retune)."""
    xs: List[float] = []
    for v in alpha_hats:
        try:
            a = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(a):
            xs.append(a)
    n = len(xs)
    if n == 0:
        return {
            "n": 0,
            "median": None,
            "p90": None,
            "max": None,
            "min": None,
            "mean": None,
        }
    xs_s = sorted(xs)
    def _q(p: float) -> float:
        if n == 1:
            return xs_s[0]
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return xs_s[lo]
        w = idx - lo
        return (1.0 - w) * xs_s[lo] + w * xs_s[hi]

    return {
        "n": n,
        "median": _q(0.5),
        "p90": _q(0.90),
        "max": xs_s[-1],
        "min": xs_s[0],
        "mean": float(sum(xs_s) / n),
    }


def new_copy_hardstop_tracker() -> Dict[str, Any]:
    """Empty consecutive-eval tracker. Single-crop hard exceed is ignored."""
    return {
        "consecutive_median_ge_warning": 0,
        "consecutive_p90_ge_hard": 0,
        "n_fixed_evals": 0,
        "hard_stop": False,
        "hard_stop_reason": None,
        "history": [],
        "policy": (
            "hard-stop only if val median α̂ ≥ warning for two consecutive "
            "fixed evaluations OR val p90 α̂ ≥ hard for two consecutive "
            "fixed evaluations; never stop on a single crop exceeding hard"
        ),
        "do_not_retune_on_object_eval": True,
    }


def evaluate_copy_hardstop_policy(
    tracker: Mapping[str, Any],
    val_alpha_hats: Sequence[Any],
    *,
    warning_threshold: float,
    hard_threshold: float,
    consecutive: int = COPY_HARDSTOP_CONSECUTIVE_EVALS,
) -> Dict[str, Any]:
    """Update tracker from one *fixed* validation α̂ evaluation.

    Empty ``val_alpha_hats`` is not an evaluation (no increment, no stop).
    A single crop with α̂ ≥ hard does **not** stop training.
    Thresholds are caller-supplied locked values — this function never retunes.
    """
    out = dict(tracker)
    out["history"] = list(tracker.get("history") or [])
    wthr = require_calib_float(warning_threshold, "copy.warning_threshold")
    hthr = require_calib_float(hard_threshold, "copy.hard_threshold")
    if not (hthr > wthr):
        raise ValueError(
            "copy.hard_threshold must be > warning_threshold "
            f"(got {hthr} vs {wthr})"
        )
    traj = alpha_hat_trajectory(val_alpha_hats)
    act = copy_activation_fraction(val_alpha_hats, wthr)
    n_crops_ge_hard = 0
    for v in val_alpha_hats:
        try:
            a = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(a) and a >= hthr:
            n_crops_ge_hard += 1
    record: Dict[str, Any] = {
        **traj,
        "activation_fraction": act,
        "n_crops_ge_hard": n_crops_ge_hard,
        "single_crop_hard_exceed_is_not_stop": True,
        "warning_threshold": wthr,
        "hard_threshold": hthr,
    }
    if int(traj["n"] or 0) <= 0:
        record["evaluated"] = False
        out["history"].append(record)
        out["hard_stop"] = False
        out["hard_stop_reason"] = None
        return out
    record["evaluated"] = True
    out["n_fixed_evals"] = int(out.get("n_fixed_evals") or 0) + 1
    med = traj["median"]
    p90 = traj["p90"]
    med_hit = med is not None and float(med) >= wthr
    p90_hit = p90 is not None and float(p90) >= hthr
    if med_hit:
        out["consecutive_median_ge_warning"] = int(
            out.get("consecutive_median_ge_warning") or 0
        ) + 1
    else:
        out["consecutive_median_ge_warning"] = 0
    if p90_hit:
        out["consecutive_p90_ge_hard"] = int(out.get("consecutive_p90_ge_hard") or 0) + 1
    else:
        out["consecutive_p90_ge_hard"] = 0
    need = int(consecutive)
    stop_med = int(out["consecutive_median_ge_warning"]) >= need
    stop_p90 = int(out["consecutive_p90_ge_hard"]) >= need
    out["hard_stop"] = bool(stop_med or stop_p90)
    if stop_med and stop_p90:
        out["hard_stop_reason"] = (
            f"val median α̂ ≥ warning and val p90 α̂ ≥ hard for {need} consecutive fixed evals"
        )
    elif stop_med:
        out["hard_stop_reason"] = (
            f"val median α̂ ≥ warning for {need} consecutive fixed evaluations"
        )
    elif stop_p90:
        out["hard_stop_reason"] = (
            f"val p90 α̂ ≥ hard for {need} consecutive fixed evaluations"
        )
    else:
        out["hard_stop_reason"] = None
    record["median_ge_warning"] = med_hit
    record["p90_ge_hard"] = p90_hit
    record["consecutive_median_ge_warning"] = out["consecutive_median_ge_warning"]
    record["consecutive_p90_ge_hard"] = out["consecutive_p90_ge_hard"]
    out["history"].append(record)
    out["last_activation_fraction"] = act
    out["last_trajectory"] = traj
    return out


# ---------------------------------------------------------------------------
# Safety envelope
# ---------------------------------------------------------------------------

def compute_v_geo(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    l_ref: torch.Tensor,
    *,
    families: Union[str, Sequence[str]] = GEO_FAMILY,
    kappa: float = GEO_KAPPA,
    c_mu: float = GEO_C_MU,
    eps: float = EPS,
    beta: float = HUBER_BETA_OBS,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
    sigma_ref: Optional[Mapping[str, float]] = None,
    sigma_floor: Optional[Mapping[str, float]] = None,
    sigma_ref_global: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Locked lp_fd ordinal geometry floor (V3 Layer-1). Empty relation set → 0."""
    if isinstance(families, (list, tuple)) and len(tuple(families)) == 0:
        zero = lhat.sum() * 0.0
        return zero, {
            "safe_geo": 0.0,
            "V_geo": 0.0,
            "active": False,
            "empty_relation_set": True,
            "N_eligible": 0,
            "N_active": 0,
            "families": (),
        }
    sig_ref = sigma_ref
    sig_floor = sigma_floor
    sig_glob = sigma_ref_global
    loss, extras = compute_L_obs_ord(
        lhat,
        lr,
        l_ref,
        families=families,
        kappa=float(kappa),
        c_mu=float(c_mu),
        eps=float(eps),
        beta=float(beta),
        sigma_ref=sig_ref,
        sigma_floor=sig_floor,
        sigma_ref_global=sig_glob,
        air_hi=air_hi,
        sat_lo=sat_lo,
    )
    extras = dict(extras)
    extras["safe_geo"] = float(loss.detach().item())
    extras["V_geo"] = extras["safe_geo"]
    extras["L_geo"] = extras["safe_geo"]
    extras["empty_relation_set"] = False
    extras.pop("L_obs_ord", None)  # not a peer L_meas name
    return loss, extras


def compute_v_copy(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    d_hr_aff: torch.Tensor,
    *,
    warning_threshold: float,
    hard_threshold: float,
    band: Union[str, int] = "b3",
    edge_mask: Optional[torch.Tensor] = None,
    eps: float = EPS,
    mach: Optional[BandMachinery] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """One-sided realized-copy violation above ``warning_threshold``.

    ``n_hp``, ``D(H_r)``, ``A_v``, edge mask detached. Grads through Lhat / F.
    Do not use old H0 ``α_max ≈ 0.052``.

    Hinge is per-crop and differentiable. It activates strictly ABOVE the
    warning threshold. Crossing ``hard_threshold`` on a single crop is a
    stronger violation of the same hinge — it is **not** a training
    hard-stop (see ``evaluate_copy_hardstop_policy``).

    ``z_copy = ReLU((α̂ − α_warn)/(α_hard − α_warn + ε))``; z=1 at hard.
    """
    wthr = require_calib_float(warning_threshold, "copy.warning_threshold")
    hthr = require_calib_float(hard_threshold, "copy.hard_threshold")
    if not (hthr > wthr):
        raise ValueError(
            "copy.hard_threshold must be > warning_threshold "
            f"(got {hthr} vs {wthr})"
        )
    b_idx = _band_index(band)
    mach_u = _band_machinery_for(lr, mach)
    if edge_mask is None:
        edge_mask = edge_mask_from_gradients(lr.detach(), d_hr_aff.detach())
    diag = compute_alpha_hat(
        lhat.detach(),
        lr.detach(),
        d_hr_aff.detach(),
        band=b_idx,
        edge_mask=edge_mask.detach(),
        eps=eps,
        mach=mach_u,
    )
    n_hp = diag["n_hp"]  # detached
    alpha = alpha_hat_differentiable(
        lhat, d_hr_aff.detach(), n_hp, mach_u, b_idx, None, eps
    )
    trans = hthr - wthr
    v, active = dimensionless_violation(
        alpha, wthr, trans, connect=lhat, eps=eps
    )
    z_copy = float(v.detach().item()) if torch.is_tensor(v) else float(v)
    extras: Dict[str, Any] = {
        "safe_copy": z_copy,
        "z_copy": z_copy,
        "alpha_hat": float(alpha.detach().item()),
        "alpha_hat_c1": float(diag.get("alpha_hat", float("nan"))),
        "warning_threshold": wthr,
        "hard_threshold": hthr,
        "active": active,
        "n_hp": n_hp.detach(),
        "band": f"b{b_idx}",
        "stop_gradient_aux": True,
    }
    return v, extras


def compute_v_struct(
    s_pred: torch.Tensor,
    s_ref: torch.Tensor,
    *,
    scales: PairConditionedScales,
    beta: float = HUBER_BETA_SF,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Mean one-sided SF dimensionless violation. Exact zero below envelope.

    Production ``L_sf`` / ``sf_scalar_energy`` remain the validated mean
    formulation. Returns the pre-ρ violation; ``compute_loss_meas_safe``
    applies ``ρ`` once then multiplies by ``s_sf / s_sf_ref``. Diagnostic
    ``L_sf_mean_diagnostic`` records the validated ``compute_L_sf`` (not a
    peer ``L_meas`` term).
    """
    l_sf, sf_stats = compute_L_sf(s_pred, s_ref, scales=scales, beta=float(beta))
    eps = float(scales.eps)
    s_sf = float(scales.s_sf.item()) if torch.is_tensor(scales.s_sf) else float(scales.s_sf)
    s_sf = max(s_sf, eps)
    a = (s_pred - s_ref.detach()) / s_sf
    v, active = dimensionless_violation(
        a if a.ndim == 0 else a.mean(),
        0.0,
        1.0,
        connect=s_pred,
        eps=eps,
    )
    extras = dict(sf_stats)
    extras.pop("L_sf", None)
    extras["safe_struct"] = float(v.detach().item())
    extras["L_sf_mean_diagnostic"] = float(l_sf.detach().item())
    extras["active"] = active
    extras["v_struct"] = v
    extras["s_sf"] = s_sf
    extras["l_sf_validated_diagnostic"] = l_sf
    return v, extras


def compute_v_energy(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    d_hr_aff: torch.Tensor,
    *,
    mach: BandMachinery,
    kappa: float = ENERGY_KAPPA,
    s_b: Sequence[float] = ENERGY_S_B,
    s_ref: float = ENERGY_S_REF,
    eps: float = EPS,
    beta: float = HUBER_BETA_OBS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """V3 Layer-1 energy: per-band ρ with ``s_b / s_ref`` compensation.

    ::

        L_energy = (1/N_b) Σ_b (s_b / s_ref) ρ(z_b)
        z_b = ReLU((E_pred_b - E_ref_b - κ s_b) / (s_b+ε))

    so ``∂L/∂E_b = ρ'(z_b)/(N_b s_ref)``. Inactive (all ``z_b==0``) → exact
    zero. ``ρ`` is applied **once per band** (not once on the mean z).
    """
    if lhat.shape != lr.shape or lr.shape != d_hr_aff.shape:
        raise ValueError("lhat, lr, d_hr_aff must share shape")
    eps_u = float(eps)
    s = torch.as_tensor(list(s_b), device=lhat.device, dtype=torch.float32).clamp_min(
        eps_u
    )
    if int(s.numel()) != N_BANDS:
        raise ValueError(f"s_b length {int(s.numel())} != {N_BANDS}")
    kap = float(kappa)
    s_ref_f = max(float(s_ref), eps_u)
    s = s.detach()
    beta_f = float(beta)
    dev_type = "cuda" if lhat.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        e_pred = mach.band_rms((lhat.float() - lr.float()))
        e_ref = mach.band_rms((d_hr_aff.float() - lr.float())).detach()
        z_b = torch.relu(
            (e_pred - e_ref - kap * s.view(1, -1)) / (s.view(1, -1) + eps_u)
        )
        # Mean over batch dim if present → (N_BANDS,).
        if z_b.ndim > 1:
            z_band = z_b.mean(dim=0)
        else:
            z_band = z_b
        active = bool(float(z_band.detach().max().item()) > 0.0)
        if not active:
            v = lhat.sum() * 0.0
            l_ceil_diag = v
        else:
            # Per-band ρ, then compensated mean.
            rho_b = one_sided_huber(z_band, beta_f)
            comp = (s / s_ref_f) * rho_b
            v = comp.mean()  # 1/N_b Σ_b ...
            l_ceil_diag = one_sided_huber(z_b, beta_f).mean()
    extras: Dict[str, Any] = {
        "safe_energy": float(v.detach().item()),
        "L_energy": float(v.detach().item()),
        "E_pred": [float(x) for x in e_pred.detach().mean(dim=0).cpu()],
        "E_ref": [float(x) for x in e_ref.detach().mean(dim=0).cpu()],
        "z_b": [float(x) for x in z_band.detach().cpu()],
        "z_energy_mean": float(z_band.detach().mean().item()),
        "kappa": kap,
        "s_b": [float(x) for x in s.detach().cpu()],
        "s_ref": s_ref_f,
        "N_b": int(N_BANDS),
        "active": active,
        "L_ceil_diagnostic": float(l_ceil_diag.detach().item()),
        "rho_applied_per_band": True,
    }
    return v, extras


def rho_huber(v: torch.Tensor, beta: float = HUBER_BETA_OBS) -> torch.Tensor:
    """One-sided Huber ρ (ordinal / H-1). ``ρ(0)=0``, ``ρ'(0)=0``."""
    return one_sided_huber(v, float(beta))


def severity_weight_d(z: float, z_max: float = Z_MAX) -> float:
    """``d(z) = min(z, z_max)`` with ``z ≥ 0`` (inactive / negative → 0)."""
    z_f = float(z)
    if not math.isfinite(z_f) or z_f <= 0.0:
        return 0.0
    z_m = float(z_max)
    if not math.isfinite(z_m) or z_m <= 0.0:
        raise ValueError(f"z_max must be positive finite, got {z_max}")
    return float(min(z_f, z_m))


def build_normalized_direction_u(
    h_real: torch.Tensor,
    components: Mapping[str, Mapping[str, Any]],
    *,
    z_max: float = Z_MAX,
    eps: float = EPS,
    component_order: Sequence[str] = LAYER2_COMPONENT_ORDER,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """V3 §6 Layer-2 cotangent at ``h_real``.

    For each **active** component ``c``::

        v_c = ∂L_c / ∂h_real   (via autograd; D/SF/FFT only)
        u  += d(z_c) * v_c / (‖v_c‖ + ε)

    Inactive components contribute exact zeros (no term in ``u``).
    Anti-aligned components still SUM (no max / argmax / top-k).

    ``L_c``: geo → ``L_geo``; copy/struct → compensated ``ρ``; energy → ``L_energy``.
    ``z``: geo eligible-mean; copy/struct scalars; energy ``mean_b z_b``.
    """
    if not torch.is_tensor(h_real):
        raise TypeError("h_real must be a torch.Tensor")
    eps_f = float(eps)
    z_max_f = float(z_max)
    u = torch.zeros(h_real.shape, device=h_real.device, dtype=torch.float32)
    terms: Dict[str, torch.Tensor] = {}
    stats: Dict[str, Any] = {
        "gradient_mode": "normalized_direction",
        "z_max": z_max_f,
        "layer2_active": [],
    }
    for name in component_order:
        c = components.get(name) or {}
        active = bool(c.get("active", False))
        z_c = float(c.get("z", 0.0) or 0.0)
        d_z = severity_weight_d(z_c, z_max_f) if active else 0.0
        stats[f"d_z_{name}"] = float(d_z)
        stats[f"z_{name}"] = float(z_c) if active else 0.0
        if not active:
            stats[f"v_norm_{name}"] = 0.0
            stats[f"u_share_{name}"] = 0.0
            continue
        L = c.get("L")
        if L is None or not torch.is_tensor(L):
            stats[f"v_norm_{name}"] = 0.0
            stats[f"u_share_{name}"] = 0.0
            continue
        L_c = L.reshape(()).float()
        if not bool(L_c.requires_grad):
            # Exact-zero connected stub without a live path — skip.
            stats[f"v_norm_{name}"] = 0.0
            stats[f"u_share_{name}"] = 0.0
            continue
        # Prefer .backward()+hook over autograd.grad: reentrant activation
        # checkpoint (SR/D) rejects .grad() / backward(inputs=...). Hook
        # captures ∂L/∂h_real and returns zeros so SR param grads stay clean.
        captured: Dict[str, torch.Tensor] = {}

        def _hook(grad: torch.Tensor) -> torch.Tensor:
            captured["v"] = grad.detach()
            return torch.zeros_like(grad)

        handle = h_real.register_hook(_hook)
        try:
            L_c.backward(retain_graph=True)
        finally:
            handle.remove()
        v = captured.get("v")
        if v is None:
            stats[f"v_norm_{name}"] = 0.0
            stats[f"u_share_{name}"] = 0.0
            continue
        v_f = v.float()
        v_norm = float(torch.linalg.vector_norm(v_f).item())
        stats[f"v_norm_{name}"] = v_norm
        if d_z == 0.0:
            stats[f"u_share_{name}"] = 0.0
            continue
        term = (d_z / (v_norm + eps_f)) * v_f
        terms[name] = term
        u = u + term
        stats["layer2_active"].append(name)

    u_norm = float(torch.linalg.vector_norm(u).item())
    sum_term_norms = 0.0
    for name in component_order:
        if name in terms:
            t_norm = float(torch.linalg.vector_norm(terms[name]).item())
            sum_term_norms += t_norm
            stats[f"u_share_{name}"] = (
                t_norm / (u_norm + eps_f) if u_norm > 0.0 else 0.0
            )
        elif f"u_share_{name}" not in stats:
            stats[f"u_share_{name}"] = 0.0
    if sum_term_norms > 0.0:
        r_cancel = (sum_term_norms - u_norm) / (sum_term_norms + eps_f)
    else:
        r_cancel = 0.0
    stats["u_norm"] = u_norm
    stats["sum_term_norms"] = float(sum_term_norms)
    stats["r_cancel"] = float(r_cancel)
    # Keep detached per-term tensors only for unit tests (not logged).
    stats["_terms"] = {k: t.detach() for k, t in terms.items()}
    return u, stats


def normalized_direction_loss_proxy(
    h_real: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """Scalar whose ``∂/∂h_real`` equals ``u`` (option B for AMP GradScaler).

    ``loss_proxy = ⟨h_real, u.detach()⟩``. Backward via ``_bwd_term`` /
    ``scaler.scale(m * loss_proxy)`` matches ``h_real.backward(m * u)`` then
    unscale — without post-multiply of grads.
    """
    return (h_real.float() * u.detach().to(device=h_real.device, dtype=torch.float32)).sum()


def build_bounded_cotangent_u(
    h_leaf: torch.Tensor,
    *,
    L_lr_leaf: torch.Tensor,
    m_lr: float,
    components: Mapping[str, Mapping[str, Any]],
    rho_h: float = SAFETY_RHO_H,
    z_max: float = Z_MAX,
    eps: float = EPS,
    safety_coeff: float = SAFETY_COEFF,
    component_order: Sequence[str] = LAYER2_COMPONENT_ORDER,
    anchor_valid: bool = True,
    keep_debug_tensors: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """V3.1 bounded cotangent at an FP32 statistics-island leaf.

    Statistics island only (D / SF on ``h_leaf``; no SR decoder checkpoint)::

        v_lr = ∂(m_lr · L_lr_leaf) / ∂h_leaf
        v_c  = ∂L_c / ∂h_leaf          (active components only)
        w    = Σ_c d(z_c) · v_c / (‖v_c‖ + ε)
        u    = λ_safe · ρ_h · ‖v_lr‖ · min(1, ‖w‖/z_max) · w/(‖w‖+ε)

    ``m_lr = λ_M · w_lr · c_LR / accum`` already folds ``1/accum`` into
    ``‖v_lr‖``, so ``u`` carries accumulation scaling automatically. Do **not**
    multiply by ``da_mult['safe']`` again.

    Inactive components / invalid anchor / no active term → ``u = 0`` exactly.
    Uses ``torch.autograd.grad`` (never ``.backward()`` + hook).

    Stats dict (returned) includes norms / shares / dose flags. Callers that
    probe the copy component may also attach::

        copy_first_order_dot = ⟨v_copy, −u⟩   # descent check on −u
        v_copy_dot_u         = −copy_first_order_dot = ⟨v_copy, u⟩
        copy_reduces_to_first_order = (copy_first_order_dot < 0)

    When ``keep_debug_tensors=True`` (tests / audits only), also attach
    detached ``_terms`` / ``_v_lr`` / ``_w``. Production training leaves these
    off so full-volume island tensors are not retained past the leaf scope.
    """
    if not torch.is_tensor(h_leaf):
        raise TypeError("h_leaf must be a torch.Tensor")
    eps_f = float(eps)
    z_max_f = float(z_max)
    rho_f = float(rho_h)
    coeff = float(safety_coeff)
    m_lr_f = float(m_lr)
    device = h_leaf.device
    u_zero = torch.zeros(h_leaf.shape, device=device, dtype=torch.float32)
    stats: Dict[str, Any] = {
        "gradient_mode": "cotangent",
        "z_max": z_max_f,
        "rho_h": rho_f,
        "safety_coeff": coeff,
        "m_lr": m_lr_f,
        "anchor_valid": bool(anchor_valid),
        "layer2_active": [],
        "v_lr_norm": 0.0,
        "w_norm": 0.0,
        "u_norm": 0.0,
        "u_over_v_lr": 0.0,
        "dose_saturated": False,
        "sum_d_z": 0.0,
    }
    for name in component_order:
        stats[f"d_z_{name}"] = 0.0
        stats[f"z_{name}"] = 0.0
        stats[f"v_norm_{name}"] = 0.0
        stats[f"u_share_{name}"] = 0.0
        stats[f"active_{name}"] = False

    if not bool(anchor_valid):
        stats["u_exact_zero"] = True
        return u_zero, stats

    if not bool(h_leaf.requires_grad):
        raise ValueError("h_leaf must require grad (detached leaf with requires_grad_)")

    # v_lr = ∂(m_lr · L_lr_leaf) / ∂h_leaf
    L_lr_s = L_lr_leaf.reshape(()).float() * m_lr_f
    if not bool(L_lr_s.requires_grad):
        stats["u_exact_zero"] = True
        return u_zero, stats
    (v_lr,) = torch.autograd.grad(
        L_lr_s, h_leaf, retain_graph=True, allow_unused=False
    )
    v_lr_f = v_lr.float()
    v_lr_norm = float(torch.linalg.vector_norm(v_lr_f).item())
    stats["v_lr_norm"] = v_lr_norm

    w = torch.zeros_like(u_zero)
    terms: Dict[str, torch.Tensor] = {}
    d_values: Dict[str, float] = {}
    sum_d = 0.0
    any_active = False
    for name in component_order:
        c = components.get(name) or {}
        active = bool(c.get("active", False))
        z_c = float(c.get("z", 0.0) or 0.0)
        d_z = severity_weight_d(z_c, z_max_f) if active else 0.0
        stats[f"d_z_{name}"] = float(d_z)
        stats[f"z_{name}"] = float(z_c) if active else 0.0
        stats[f"active_{name}"] = bool(active)
        if not active:
            continue
        L = c.get("L")
        if L is None or not torch.is_tensor(L):
            continue
        L_c = L.reshape(()).float()
        if not bool(L_c.requires_grad):
            continue
        (v_c,) = torch.autograd.grad(
            L_c, h_leaf, retain_graph=True, allow_unused=False
        )
        v_c_f = v_c.float()
        v_norm = float(torch.linalg.vector_norm(v_c_f).item())
        stats[f"v_norm_{name}"] = v_norm
        if d_z == 0.0:
            continue
        term = (d_z / (v_norm + eps_f)) * v_c_f
        terms[name] = term
        w = w + term
        d_values[name] = float(d_z)
        sum_d += float(d_z)
        any_active = True
        stats["layer2_active"].append(name)

    stats["sum_d_z"] = float(sum_d)
    if sum_d > 0.0:
        for name in component_order:
            stats[f"u_share_{name}"] = float(d_values.get(name, 0.0)) / (sum_d + eps_f)
    else:
        for name in component_order:
            stats[f"u_share_{name}"] = 0.0

    if not any_active:
        stats["u_exact_zero"] = True
        stats["w_norm"] = 0.0
        stats["u_norm"] = 0.0
        stats["u_over_v_lr"] = 0.0
        stats["dose_saturated"] = False
        if keep_debug_tensors:
            stats["_terms"] = {}
        return u_zero, stats

    w_norm = float(torch.linalg.vector_norm(w).item())
    stats["w_norm"] = w_norm
    dose_sat = bool(w_norm >= z_max_f)
    stats["dose_saturated"] = dose_sat
    # u = λ_safe · ρ_h · ‖v_lr‖ · min(1, ‖w‖/z_max) · w/(‖w‖+ε)
    # Build in float32 then hard-clamp ‖u‖ ≤ ρ_h ‖v_lr‖ so float32
    # roundoff cannot violate the dose bound.
    scale = coeff * rho_f * v_lr_norm * min(1.0, w_norm / z_max_f)
    u = (scale / (w_norm + eps_f)) * w
    u_norm = float(torch.linalg.vector_norm(u).item())
    max_u = coeff * rho_f * v_lr_norm
    if u_norm > max_u + 0.0 and u_norm > 0.0 and math.isfinite(u_norm):
        u = u * (max_u / u_norm)
        u_norm = float(torch.linalg.vector_norm(u).item())
    stats["u_norm"] = u_norm
    stats["u_over_v_lr"] = (
        float(u_norm / (v_lr_norm + eps_f)) if v_lr_norm > 0.0 else 0.0
    )
    stats["u_exact_zero"] = False
    if keep_debug_tensors:
        stats["_terms"] = {k: t.detach() for k, t in terms.items()}
        stats["_v_lr"] = v_lr_f.detach()
        stats["_w"] = w.detach()
    # Detach u so callers cannot accidentally retain the island graph via u.
    return u.detach(), stats


def cotangent_loss_h(
    h_real: torch.Tensor,
    L_lr: torch.Tensor,
    u: torch.Tensor,
    *,
    m_lr: float,
) -> torch.Tensor:
    """``loss_h = m_lr · L_lr + ⟨h_real, u.detach()⟩`` (one decoder backward).

    ``u`` already carries ``SAFETY_COEFF``, ``ρ_h``, and ``‖v_lr‖`` (hence
    ``1/accum`` via ``m_lr`` inside the leaf cotangent). GradScaler wraps this
    scalar exactly as dense synth / H_replay.
    """
    proxy = (
        h_real.float() * u.detach().to(device=h_real.device, dtype=torch.float32)
    ).sum()
    return L_lr.reshape(()).float() * float(m_lr) + proxy


def compute_loss_meas_safe(
    lhat: torch.Tensor,
    lr: torch.Tensor,
    l_ref: torch.Tensor,
    *,
    warning_threshold: float,
    hard_threshold: float,
    mach: BandMachinery,
    scales: PairConditionedScales,
    s_pred: Optional[torch.Tensor] = None,
    s_ref: Optional[torch.Tensor] = None,
    families: Union[str, Sequence[str]] = GEO_FAMILY,
    kappa_geo: float = GEO_KAPPA,
    c_mu: float = GEO_C_MU,
    kappa_energy: float = ENERGY_KAPPA,
    s_b_energy: Sequence[float] = ENERGY_S_B,
    s_ref_energy: float = ENERGY_S_REF,
    s_sf_ref: Optional[float] = None,
    copy_ref: float = COPY_REF,
    sigma_ref: Optional[Mapping[str, float]] = None,
    sigma_floor: Optional[Mapping[str, float]] = None,
    sigma_ref_global: Optional[float] = None,
    copy_band: Union[str, int] = "b3",
    edge_mask: Optional[torch.Tensor] = None,
    beta_obs: float = HUBER_BETA_OBS,
    beta_sf: float = HUBER_BETA_SF,
    eps: float = EPS,
    air_hi: float = 0.05,
    sat_lo: float = 0.98,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """``L_safe_raw = L_geo + ρ(v_copy)·copy_ref + (s_sf/s_sf_ref)ρ(v_struct) + L_energy``.

    V3 Layer-1: geo and energy are already ρ-shaped with Jacobian
    compensation. Copy/struct apply ``ρ`` once here. No ``max`` /
    ``argmax`` / winner-take-all. Returns the **raw** sum without
    ``SAFETY_COEFF`` / ``λ_safe`` — that coefficient is applied exactly
    once in ``assemble_dual_anchor_losses`` /
    ``dual_anchor_term_multipliers['safe']``.

    Violation normalize, ``ρ``, and the final scalar run in explicit FP32
    with autocast disabled for the **entire** envelope (inputs cast via
    ``.float()`` without detaching). Never ``.to(lhat.dtype)`` when
    ``lhat`` may be fp16.
    """
    dev_type = "cuda" if lhat.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        lhat_f = lhat.float()
        lr_f = lr.float()
        l_ref_f = l_ref.float()
        s_pred_f = s_pred.float() if s_pred is not None else None
        s_ref_f = s_ref.float() if s_ref is not None else None
        v_geo, geo_ex = compute_v_geo(
            lhat_f,
            lr_f,
            l_ref_f,
            families=families,
            kappa=kappa_geo,
            c_mu=c_mu,
            eps=eps,
            beta=beta_obs,
            air_hi=air_hi,
            sat_lo=sat_lo,
            sigma_ref=sigma_ref,
            sigma_floor=sigma_floor,
            sigma_ref_global=sigma_ref_global,
        )
        v_copy, copy_ex = compute_v_copy(
            lhat_f,
            lr_f,
            l_ref_f,
            warning_threshold=warning_threshold,
            hard_threshold=hard_threshold,
            band=copy_band,
            edge_mask=edge_mask,
            eps=eps,
            mach=mach,
        )
        if s_pred_f is None or s_ref_f is None:
            v_struct = lhat_f.sum() * 0.0
            struct_ex = {
                "safe_struct": 0.0,
                "active": False,
                "skipped": True,
                "s_sf": float(
                    scales.s_sf.item() if torch.is_tensor(scales.s_sf) else scales.s_sf
                ),
            }
        else:
            v_struct, struct_ex = compute_v_struct(
                s_pred_f, s_ref_f, scales=scales, beta=beta_sf
            )
        l_energy, energy_ex = compute_v_energy(
            lhat_f,
            lr_f,
            l_ref_f,
            mach=mach,
            kappa=kappa_energy,
            s_b=s_b_energy,
            s_ref=s_ref_energy,
            eps=eps,
            beta=beta_obs,
        )
        # Independent sum: each artifact contributes its own term; inactive
        # keeps exact-zero grads while remaining graph-connected.
        v_geo_f = v_geo.reshape(()).float()
        v_copy_f = v_copy.reshape(()).float()
        v_struct_f = v_struct.reshape(()).float()
        l_energy_f = l_energy.reshape(()).float()
        r_copy = rho_huber(v_copy_f, beta_obs) * float(copy_ref)
        s_sf_val = float(struct_ex.get("s_sf", S_SF_REF))
        # Default s_sf_ref = current scales.s_sf → compensation factor 1.
        s_sf_ref_f = max(
            float(s_sf_ref) if s_sf_ref is not None else s_sf_val,
            float(eps),
        )
        struct_scale = s_sf_val / s_sf_ref_f
        r_struct = rho_huber(v_struct_f, beta_obs) * struct_scale
        # L_energy already includes per-band ρ and s_b/s_ref compensation.
        v_artifact = r_copy + r_struct + l_energy_f
        loss = v_geo_f + v_artifact
    z_geo = float(geo_ex.get("z_geo_mean", 0.0) or 0.0)
    z_copy = float(copy_ex.get("z_copy", v_copy_f.detach().item()))
    z_struct = float(v_struct_f.detach().item())
    z_energy = float(energy_ex.get("z_energy_mean", 0.0) or 0.0)
    geo_active = bool(geo_ex.get("active", False))
    copy_active = bool(copy_ex.get("active", False))
    struct_active = bool(struct_ex.get("active", False))
    energy_active = bool(energy_ex.get("active", False))
    # Live component tensors for V3 §6 Layer-2 (not for JSON logging).
    layer2_components: Dict[str, Dict[str, Any]] = {
        "geo": {"L": v_geo_f, "z": z_geo, "active": geo_active},
        "copy": {"L": r_copy, "z": z_copy, "active": copy_active},
        "struct": {"L": r_struct, "z": z_struct, "active": struct_active},
        "energy": {"L": l_energy_f, "z": z_energy, "active": energy_active},
    }
    extras: Dict[str, Any] = {
        "loss_meas_safe": float(loss.detach().item()),
        "V_geo": float(v_geo_f.detach().item()),
        "L_geo": float(v_geo_f.detach().item()),
        "V_artifact": float(v_artifact.detach().item()),
        "safe_geo": float(geo_ex.get("safe_geo", v_geo_f.detach().item())),
        "safe_copy": float(r_copy.detach().item()),
        "safe_struct": float(r_struct.detach().item()),
        "safe_energy": float(l_energy_f.detach().item()),
        "v_copy": float(v_copy_f.detach().item()),
        "z_copy": z_copy,
        "z_geo": z_geo,
        "z_struct": z_struct,
        "z_energy": z_energy,
        "v_struct": float(v_struct_f.detach().item()),
        "v_energy": z_energy,
        "L_energy": float(l_energy_f.detach().item()),
        "rho_copy": float(r_copy.detach().item()),
        "rho_struct": float(r_struct.detach().item()),
        "rho_energy": float(l_energy_f.detach().item()),
        "struct_scale": float(struct_scale),
        "s_sf_ref": s_sf_ref_f,
        "s_ref_energy": float(s_ref_energy),
        "geo_active": geo_active,
        "copy_active": copy_active,
        "struct_active": struct_active,
        "energy_active": energy_active,
        "alpha_hat": copy_ex.get("alpha_hat"),
        "geo": geo_ex,
        "copy": copy_ex,
        "struct": struct_ex,
        "energy": energy_ex,
        "dtype_l_safe": str(loss.dtype),
        "_layer2": layer2_components,
    }
    return loss, extras


def assemble_dual_anchor_losses(
    *,
    loss_meas_hr: torch.Tensor,
    loss_meas_lr: torch.Tensor,
    loss_meas_safe: torch.Tensor,
    c_hr: float,
    c_lr: float,
    w_hr: float = W_HR,
    w_lr: float = W_LR,
    lr_anchor_enabled: bool = True,
    lambda_meas: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """``L_meas`` and the dense (pre-safe) measurement term.

    ``λ_safe`` (``SAFETY_COEFF``) is applied **once** here on the assembled
    scalar. The training backward path applies the same once via
    ``dual_anchor_term_multipliers['safe']``. ``loss_meas_safe`` must be the
    raw independent sum (no internal ``SAFETY_COEFF``).
    """
    c_hr_f = require_calib_float(c_hr, "c_HR")
    c_lr_f = require_calib_float(c_lr, "c_LR")
    lbar_hr = c_hr_f * loss_meas_hr
    lbar_lr = c_lr_f * loss_meas_lr
    if bool(lr_anchor_enabled):
        dense_meas = float(w_hr) * lbar_hr + float(w_lr) * lbar_lr
    else:
        dense_meas = lbar_hr
    l_meas = dense_meas + float(SAFETY_COEFF) * loss_meas_safe
    stats = {
        "c_HR": c_hr_f,
        "c_LR": c_lr_f,
        "Lbar_HR": float(lbar_hr.detach().item()),
        "Lbar_LR": float(lbar_lr.detach().item()),
        "loss_meas_hr": float(loss_meas_hr.detach().item()),
        "loss_meas_lr": float(loss_meas_lr.detach().item()),
        "loss_meas_safe": float(loss_meas_safe.detach().item()),
        "L_meas": float(l_meas.detach().item()),
        "lambda_meas": float(lambda_meas),
        "lr_anchor_enabled": bool(lr_anchor_enabled),
        "w_hr": float(w_hr),
        "w_lr": float(w_lr),
    }
    return float(lambda_meas) * dense_meas, float(lambda_meas) * l_meas, stats


# ---------------------------------------------------------------------------
# Parameter-gradient cap  ||g_safe|| ≤ 0.20 ||g_dense||
# ---------------------------------------------------------------------------

def _trainable(params: Iterable[nn.Parameter]) -> List[nn.Parameter]:
    return [p for p in params if p.requires_grad]


def clone_param_grads(
    params: Sequence[nn.Parameter],
) -> List[Optional[torch.Tensor]]:
    out: List[Optional[torch.Tensor]] = []
    for p in params:
        if p.grad is None:
            out.append(None)
        else:
            out.append(p.grad.detach().float().clone())
    return out


def write_param_grads(
    params: Sequence[nn.Parameter],
    grads: Sequence[Optional[torch.Tensor]],
) -> None:
    for p, g in zip(params, grads):
        if g is None:
            p.grad = None
        else:
            p.grad = g.to(device=p.device, dtype=p.dtype)


def zero_param_grads(params: Sequence[nn.Parameter]) -> None:
    for p in params:
        p.grad = None


def concat_grad_l2(
    grads: Sequence[Optional[torch.Tensor]],
    *,
    eps: float = 0.0,
) -> torch.Tensor:
    """Global L2 of concatenated (flattened) parameter gradients.

    Measured in fp32. **Fail-closed:** any non-finite entry yields a
    non-finite result (does not skip Inf/NaN slices). Missing grads are
    ignored; if every entry is missing the result is 0.
    """
    parts: List[torch.Tensor] = []
    device: Optional[torch.device] = None
    for g in grads:
        if g is None:
            continue
        gf = g.detach().float().reshape(-1)
        device = gf.device
        if not bool(torch.isfinite(gf).all().item()):
            return torch.tensor(float("nan"), dtype=torch.float32, device=device)
        parts.append(gf.square().sum())
    if not parts:
        return torch.zeros((), dtype=torch.float32, device=device)
    n = torch.stack(parts).sum().sqrt()
    if eps > 0:
        n = n.clamp_min(float(eps))
    return n


def cap_safety_param_grads(
    g_safe: Sequence[Optional[torch.Tensor]],
    g_dense: Sequence[Optional[torch.Tensor]],
    *,
    rho: float = CAP_RATIO,
    eps: float = EPS,
) -> Tuple[List[Optional[torch.Tensor]], float, float, float, bool]:
    """Scale ``g_safe`` iff ``||g_safe|| > rho ||g_dense||``. No-op inside.

    Pattern follows ``scripts/pin_sf_guardrail/gradcap.cap_barrier_grad``
    (``scale = clamp(rho * ref / raw, max=1)``) but the norm here is the
    global L2 of concatenated trainable SR parameter gradients, not SR-map RMS.

    Non-finite norms return ``scale=nan`` and leave ``g_safe`` unchanged
    (caller must skip the optimizer update — never sanitize to proceed).
    """
    n_dense = concat_grad_l2(g_dense)
    n_safe = concat_grad_l2(g_safe)
    n_d = float(n_dense.item()) if torch.is_tensor(n_dense) else float(n_dense)
    n_s = float(n_safe.item()) if torch.is_tensor(n_safe) else float(n_safe)
    if not math.isfinite(n_d) or not math.isfinite(n_s):
        return list(g_safe), float("nan"), n_s, n_d, True
    if n_d <= 0.0:
        zeros: List[Optional[torch.Tensor]] = []
        for g in g_safe:
            zeros.append(None if g is None else torch.zeros_like(g))
        return zeros, 0.0, n_s, 0.0, True
    limit = float(rho) * n_d
    # Scale applied iff raw ||g_safe|| exceeds the ceiling; no-op inside.
    if n_s <= limit:
        return list(g_safe), 1.0, n_s, n_d, False
    scale = min(1.0, limit / (n_s + float(eps)))
    capped: List[Optional[torch.Tensor]] = []
    st = n_safe.new_tensor(scale) if torch.is_tensor(n_safe) else torch.tensor(scale)
    for g in g_safe:
        if g is None:
            capped.append(None)
        else:
            capped.append(g * st.to(device=g.device, dtype=g.dtype))
    return capped, float(scale), n_s, n_d, True


def add_grad_lists(
    a: Sequence[Optional[torch.Tensor]],
    b: Sequence[Optional[torch.Tensor]],
) -> List[Optional[torch.Tensor]]:
    out: List[Optional[torch.Tensor]] = []
    for ga, gb in zip(a, b):
        if ga is None and gb is None:
            out.append(None)
        elif ga is None:
            out.append(gb)
        elif gb is None:
            out.append(ga)
        else:
            out.append(ga + gb)
    return out


def zeros_like_grad_list(
    grads: Sequence[Optional[torch.Tensor]],
) -> List[Optional[torch.Tensor]]:
    return [None if g is None else torch.zeros_like(g) for g in grads]


def dual_anchor_term_multipliers(
    *,
    c_hr: float,
    c_lr: float,
    w_hr: float = W_HR,
    w_lr: float = W_LR,
    lr_anchor_enabled: bool = True,
    lambda_meas: float = 1.0,
    loss_scale: float = 1.0,
) -> Dict[str, float]:
    """Per-term multipliers matching ``assemble_dual_anchor_losses`` + cap split.

    ``g_dense`` pieces: ``synth * loss_scale``, ``hr * this['hr']``, and
    (Arm B only) ``lr * this['lr']``. ``g_safe``: ``safe * this['safe']``.
    Arm A uses ``c_HR * L_hr`` (not ``w_hr * c_HR * L_hr``). Do not form
    ``0.0 * L_lr`` when the LR anchor is off — that would keep the graph.
    """
    c_hr_f = require_calib_float(c_hr, "c_HR")
    c_lr_f = require_calib_float(c_lr, "c_LR")
    scale = float(loss_scale)
    lm = float(lambda_meas)
    if bool(lr_anchor_enabled):
        m_hr = lm * float(w_hr) * c_hr_f * scale
        m_lr = lm * float(w_lr) * c_lr_f * scale
    else:
        m_hr = lm * c_hr_f * scale
        m_lr = 0.0
    return {
        "synth": scale,
        "hr": m_hr,
        "lr": m_lr,
        "safe": lm * float(SAFETY_COEFF) * scale,
    }


def backward_scaled_loss_grads(
    loss: torch.Tensor,
    params: Sequence[nn.Parameter],
    *,
    scaler: Optional[Any] = None,
    optimizer: Optional[Any] = None,
    retain_graph: bool = False,
) -> List[Optional[torch.Tensor]]:
    """Zero trainable grads, backward one scaled term, clone (AMP-scaled if any)."""
    trainable = _trainable(params)
    zero_param_grads(trainable)
    if torch.is_tensor(loss) and bool(loss.requires_grad):
        if scaler is not None and optimizer is not None:
            scaler.scale(loss).backward(retain_graph=bool(retain_graph))
        else:
            loss.backward(retain_graph=bool(retain_graph))
    return clone_param_grads(trainable)


def scale_grad_list(
    grads: Sequence[Optional[torch.Tensor]],
    scale: float,
) -> List[Optional[torch.Tensor]]:
    s = float(scale)
    if abs(s - 1.0) < 1e-20:
        return list(grads)
    out: List[Optional[torch.Tensor]] = []
    for g in grads:
        if g is None:
            out.append(None)
        else:
            out.append(g * s)
    return out


def is_safety_envelope_inactive(
    loss_meas_safe: Any,
    extras: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True iff the safety envelope is a real exact zero.

    Existing exact-zero semantics only: float ``0`` and (when extras are
    given) no geo/copy/struct/energy violation. Not a dead-zone. A
    connected ReLU-zero (``requires_grad`` True, value 0) is inactive.
    """
    if extras is not None:
        if any(
            bool(extras.get(k, False))
            for k in ("geo_active", "copy_active", "struct_active", "energy_active")
        ):
            return False
    if torch.is_tensor(loss_meas_safe):
        det = loss_meas_safe.detach()
        if det.numel() == 0 or not bool(torch.isfinite(det).all().item()):
            return False
        return float(det.float().abs().max().item()) == 0.0
    try:
        v = float(loss_meas_safe)
    except (TypeError, ValueError):
        return False
    return v == 0.0


def dual_anchor_microbatch_grads(
    *,
    loss_synth: torch.Tensor,
    loss_meas_hr: torch.Tensor,
    loss_meas_lr: torch.Tensor,
    loss_meas_safe: torch.Tensor,
    params: Sequence[nn.Parameter],
    c_hr: float,
    c_lr: float,
    w_hr: float = W_HR,
    w_lr: float = W_LR,
    lr_anchor_enabled: bool = True,
    lambda_meas: float = 1.0,
    scaler: Optional[Any] = None,
    optimizer: Optional[Any] = None,
    ddp_allreduce_fn: Optional[Callable[[], None]] = None,
    eps: float = EPS,
    loss_scale: float = 1.0,
    safety_extras: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], Dict[str, Any]]:
    """One microbatch of uncapped ``g_dense`` / ``g_safe`` (no write, no cap).

    ``loss_scale`` is ``1/accum``. Do not allreduce here when accumulating —
    sum local ``g_dense`` and ``g_safe``, allreduce, then cap once.

    Exact-zero safety (no component active): one dense backward with
    ``retain_graph=False``; ``g_safe`` is zeros like ``g_dense``. Active
    safety keeps the locked two-backward path. Ranks that skip the second
    backward still run the same allreduce sequence on zero ``g_safe``.

    Joint-graph helper (tests / single-tensor losses). The trainer phases
    ``H_real`` and ``H_replay`` so the two dense SR graphs are never live
    together; coefficients still come from ``dual_anchor_term_multipliers``.
    """
    trainable = _trainable(params)
    dense_meas, l_meas, mix_stats = assemble_dual_anchor_losses(
        loss_meas_hr=loss_meas_hr,
        loss_meas_lr=loss_meas_lr,
        loss_meas_safe=loss_meas_safe,
        c_hr=c_hr,
        c_lr=c_lr,
        w_hr=w_hr,
        w_lr=w_lr,
        lr_anchor_enabled=lr_anchor_enabled,
        lambda_meas=lambda_meas,
    )
    del l_meas
    scale = float(loss_scale)
    loss_dense = (loss_synth + dense_meas) * scale
    loss_safe = float(lambda_meas) * float(SAFETY_COEFF) * loss_meas_safe * scale
    inactive = is_safety_envelope_inactive(loss_meas_safe, safety_extras)

    g_dense = backward_scaled_loss_grads(
        loss_dense,
        trainable,
        scaler=scaler,
        optimizer=optimizer,
        retain_graph=False if inactive else bool(loss_safe.requires_grad),
    )
    if ddp_allreduce_fn is not None:
        ddp_allreduce_fn()
        g_dense = clone_param_grads(trainable)

    if inactive:
        g_safe = zeros_like_grad_list(g_dense)
        if ddp_allreduce_fn is not None:
            write_param_grads(trainable, g_safe)
            ddp_allreduce_fn()
            g_safe = clone_param_grads(trainable)
    else:
        g_safe = backward_scaled_loss_grads(
            loss_safe,
            trainable,
            scaler=scaler,
            optimizer=optimizer,
            retain_graph=False,
        )
        if ddp_allreduce_fn is not None:
            ddp_allreduce_fn()
            g_safe = clone_param_grads(trainable)
    mix_stats = {
        **mix_stats,
        "loss_synth": float(
            loss_synth.detach().item() if torch.is_tensor(loss_synth) else loss_synth
        ),
        "loss_scale": scale,
        "safety_inactive": bool(inactive),
        "safety_backward_skipped": bool(inactive),
    }
    return g_dense, g_safe, mix_stats


def _grad_list_any_nonfinite(gs: Sequence[Optional[torch.Tensor]]) -> bool:
    for g in gs:
        if g is None:
            continue
        if not bool(torch.isfinite(g).all().item()):
            return True
    return False


def _scaler_mark_overflow_for_update(
    scaler: Any,
    optimizer: Any,
    device: torch.device,
) -> None:
    """Record found_inf so the next ``scaler.update()`` backs off (no step)."""
    if scaler is None or optimizer is None:
        return
    if not bool(getattr(scaler, "is_enabled", lambda: True)()):
        return
    from torch.amp.grad_scaler import OptState, _refresh_per_optimizer_state

    if scaler._scale is None:
        scaler._lazy_init_scale_growth_tracker(device)
    scale_dev = scaler._scale.device
    opt_id = id(optimizer)
    if not hasattr(scaler, "_per_optimizer_states"):
        return
    if opt_id not in scaler._per_optimizer_states:
        scaler._per_optimizer_states[opt_id] = _refresh_per_optimizer_state()
    st = scaler._per_optimizer_states[opt_id]
    st["found_inf_per_device"] = {
        scale_dev: torch.ones((), dtype=torch.float32, device=scale_dev)
    }
    st["stage"] = OptState.UNSCALED


def _amp_unscale_dense_and_safe(
    trainable: Sequence[nn.Parameter],
    g_dense: Sequence[Optional[torch.Tensor]],
    g_safe: Sequence[Optional[torch.Tensor]],
    scaler: Any,
    optimizer: Any,
    *,
    safety_grad_scale: float = 1.0,
    safety_used_grad_scaler: bool = True,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], bool]:
    """Unscale dense (+ optionally safety) under GradScaler accounting.

    Dense always goes through ``scaler.unscale_``.

    Safety (pick ONE scale path — never GradScaler 65536 and ``S_safe`` together):

    * ``safety_used_grad_scaler=True`` (P-BF16 / fp32-ref / V2): safety was
      produced by ``scaler.scale(m_safe * L_safe).backward()``; unscale with
      the GradScaler inv-scale (same ``_unscale_grads_`` kernel as dense).
      If ``safety_grad_scale != 1``, also divide by ``S_safe`` after that.
    * ``safety_used_grad_scaler=False`` (preferred P-FP16+S_safe): safety was
      produced by ``(S_safe * m_safe * L_safe).backward()`` **without**
      ``scaler.scale``; divide by ``S_safe`` only. GradScaler found_inf is
      dense-only; safety finiteness is checked by the caller / finite flags.
    """
    write_param_grads(trainable, g_dense)
    scaler.unscale_(optimizer)
    g_dense_u = clone_param_grads(trainable)

    s_safe = float(safety_grad_scale)
    found = False

    if safety_used_grad_scaler:
        if scaler._scale is None:
            raise RuntimeError("GradScaler._scale is None after unscale_")
        inv_scale = scaler._scale.double().reciprocal().float()
        found_inf = torch.full((), 0.0, dtype=torch.float32, device=scaler._scale.device)
        write_param_grads(trainable, g_safe)
        per_dev = scaler._unscale_grads_(optimizer, inv_scale, found_inf, False)
        opt_state = scaler._per_optimizer_states[id(optimizer)]
        for dev, t in per_dev.items():
            if dev in opt_state["found_inf_per_device"]:
                opt_state["found_inf_per_device"][dev].add_(t)
            else:
                opt_state["found_inf_per_device"][dev] = t
        g_safe_u = clone_param_grads(trainable)
        for t in opt_state["found_inf_per_device"].values():
            if float(t.item()) > 0.0:
                found = True
                break
        # Optional extra /S_safe when != 1 (bf16/fp32 normally leave S_safe=1).
        if abs(s_safe - 1.0) > 1e-20:
            g_safe_u = scale_grad_list(g_safe_u, 1.0 / s_safe)
    else:
        # P-FP16+S_safe: NO GradScaler unscale on safety — /S_safe only.
        if abs(s_safe - 1.0) < 1e-20:
            g_safe_u = list(g_safe)
        else:
            g_safe_u = scale_grad_list(g_safe, 1.0 / s_safe)
        # Dense GradScaler found_inf already recorded by unscale_; OR safety.
        opt_state = scaler._per_optimizer_states.get(id(optimizer))
        if opt_state is not None:
            for t in opt_state.get("found_inf_per_device", {}).values():
                if float(t.item()) > 0.0:
                    found = True
                    break
        if _grad_list_any_nonfinite(g_safe_u):
            found = True
    return g_dense_u, g_safe_u, found


def dual_anchor_apply_capped_complete(
    params: Sequence[nn.Parameter],
    g_dense: Sequence[Optional[torch.Tensor]],
    g_safe: Sequence[Optional[torch.Tensor]],
    *,
    cap_ratio: float = CAP_RATIO,
    eps: float = EPS,
    scaler: Optional[Any] = None,
    optimizer: Optional[Any] = None,
    ddp_allreduce_fn: Optional[Callable[[], None]] = None,
    mix_stats: Optional[Mapping[str, Any]] = None,
    safety_grad_scale: float = 1.0,
    safety_used_grad_scaler: bool = True,
) -> Dict[str, Any]:
    """Allreduce (optional), AMP-unscale both buffers, cap ``g_safe`` once.

    Full-step overflow policy: local finite flags for dense/safety **before
    any mutation**, world all-reduce of flags, then either skip the entire
    optimizer update (scaler backoff; no dense-only proceed) or mean-reduce,
    unscale both under GradScaler accounting, cap, and write ``g_total``.

    ``safety_grad_scale`` (``S_safe``) / ``safety_used_grad_scaler`` select
    the P-FP16+S_safe unscale path (see ``_amp_unscale_dense_and_safe``).
    On safety-buffer non-finite (world OR) with the S_safe path, ``S_safe``
    is halved identically on every rank and returned in the stats.
    """
    trainable = _trainable(params)
    g_dense_l = list(g_dense)
    g_safe_l = list(g_safe)
    device = (
        trainable[0].device
        if trainable
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    s_safe = float(safety_grad_scale)
    s_safe_halved = False
    use_s_safe_path = not bool(safety_used_grad_scaler)

    def _maybe_halve_s_safe(*, bad_safe: bool) -> None:
        nonlocal s_safe, s_safe_halved
        if use_s_safe_path and bad_safe and math.isfinite(s_safe) and s_safe > 0.0:
            s_safe = 0.5 * s_safe
            s_safe_halved = True
            # Keep all ranks identical under DDP (world flags already agree).
            if (
                ddp_allreduce_fn is not None
                and dist.is_available()
                and dist.is_initialized()
            ):
                t = torch.tensor([s_safe], device=device, dtype=torch.float32)
                dist.all_reduce(t, op=dist.ReduceOp.MIN)
                s_safe = float(t.item())

    # 4. Local finite flags before any mutation (no nan_to_num).
    bad_dense_local = _grad_list_any_nonfinite(g_dense_l)
    bad_safe_local = _grad_list_any_nonfinite(g_safe_l)

    # 5. World-identical flags.
    if ddp_allreduce_fn is not None and dist.is_available() and dist.is_initialized():
        flags = torch.tensor(
            [
                1.0 if bad_dense_local else 0.0,
                1.0 if bad_safe_local else 0.0,
            ],
            device=device,
            dtype=torch.float32,
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        bad_dense_world = bool(flags[0].item() > 0.0)
        bad_safe_world = bool(flags[1].item() > 0.0)
    else:
        bad_dense_world = bad_dense_local
        bad_safe_world = bad_safe_local

    update_skipped = bool(bad_dense_world or bad_safe_world)
    amp_unscaled = False
    cap_scale = 1.0
    applied = False
    n_dense_f = 0.0
    n_safe_f = 0.0
    n_safe_capped_f = 0.0
    post_nonfinite = False
    scaler_found_inf = False

    if update_skipped:
        # 6. Skip entire update on every rank; sync GradScaler backoff.
        _maybe_halve_s_safe(bad_safe=bool(bad_safe_world))
        zero_param_grads(trainable)
        for p in trainable:
            p.grad = torch.zeros_like(p)
        _scaler_mark_overflow_for_update(scaler, optimizer, device)
        stats: Dict[str, Any] = {
            **dict(mix_stats or {}),
            "g_dense_l2": 0.0,
            "g_safe_l2_raw": 0.0,
            "g_safe_l2_capped": 0.0,
            "cap_scale": 0.0,
            "cap_applied": False,
            "cap_ratio": float(cap_ratio),
            "amp_unscaled": False,
            "grads_finite": False,
            "bad_dense_local": bool(bad_dense_local),
            "bad_safe_local": bool(bad_safe_local),
            "bad_dense_world": bool(bad_dense_world),
            "bad_safe_world": bool(bad_safe_world),
            "update_skipped": True,
            "overflow_skip": True,
            "safety_cleared_only": False,
            "pre_amp_nonfinite": bool(bad_dense_local or bad_safe_local),
            "post_unscale_nonfinite": False,
            "scaler_scale": (
                float(scaler.get_scale()) if scaler is not None else None
            ),
            "safety_grad_scale": float(s_safe),
            "s_safe_halved": bool(s_safe_halved),
            "safety_used_grad_scaler": bool(safety_used_grad_scaler),
            "norm": "global_l2_concat_trainable_sr_params",
        }
        return stats

    # 7. Mean-reduce dense and safety consistently (no nan_to_num).
    if ddp_allreduce_fn is not None:
        write_param_grads(trainable, g_dense_l)
        ddp_allreduce_fn()
        g_dense_l = clone_param_grads(trainable)
        write_param_grads(trainable, g_safe_l)
        ddp_allreduce_fn()
        g_safe_l = clone_param_grads(trainable)

    use_amp = scaler is not None and optimizer is not None
    if use_amp and any(g is not None for g in g_dense_l + g_safe_l):
        # 8. Unscale BOTH; GradScaler accounts for dense (+ safety if scaled).
        g_dense_l, g_safe_l, scaler_found_inf = _amp_unscale_dense_and_safe(
            trainable,
            g_dense_l,
            g_safe_l,
            scaler,
            optimizer,
            safety_grad_scale=s_safe,
            safety_used_grad_scaler=bool(safety_used_grad_scaler),
        )
        amp_unscaled = True
        post_nonfinite = _grad_list_any_nonfinite(g_dense_l + g_safe_l) or bool(
            scaler_found_inf
        )
        if post_nonfinite:
            bad_safe_post = _grad_list_any_nonfinite(g_safe_l)
            _maybe_halve_s_safe(bad_safe=bool(bad_safe_post))
            zero_param_grads(trainable)
            for p in trainable:
                p.grad = torch.zeros_like(p)
            _scaler_mark_overflow_for_update(scaler, optimizer, device)
            return {
                **dict(mix_stats or {}),
                "g_dense_l2": 0.0,
                "g_safe_l2_raw": 0.0,
                "g_safe_l2_capped": 0.0,
                "cap_scale": 0.0,
                "cap_applied": False,
                "cap_ratio": float(cap_ratio),
                "amp_unscaled": True,
                "grads_finite": False,
                "bad_dense_local": bool(bad_dense_local),
                "bad_safe_local": bool(bad_safe_local),
                "bad_dense_world": True,
                "bad_safe_world": True,
                "update_skipped": True,
                "overflow_skip": True,
                "safety_cleared_only": False,
                "pre_amp_nonfinite": False,
                "post_unscale_nonfinite": True,
                "scaler_scale": float(scaler.get_scale()),
                "safety_grad_scale": float(s_safe),
                "s_safe_halved": bool(s_safe_halved),
                "safety_used_grad_scaler": bool(safety_used_grad_scaler),
                "norm": "global_l2_concat_trainable_sr_params",
            }

    # 9. One total safety cap on the independent-sum buffer.
    g_safe_c, cap_scale, n_safe, n_dense, applied = cap_safety_param_grads(
        g_safe_l, g_dense_l, rho=float(cap_ratio), eps=float(eps)
    )
    n_dense_f = float(n_dense)
    n_safe_f = float(n_safe)
    if not math.isfinite(n_dense_f) or not math.isfinite(n_safe_f) or not math.isfinite(
        float(cap_scale)
    ):
        _maybe_halve_s_safe(bad_safe=not math.isfinite(n_safe_f))
        zero_param_grads(trainable)
        for p in trainable:
            p.grad = torch.zeros_like(p)
        _scaler_mark_overflow_for_update(scaler, optimizer, device)
        return {
            **dict(mix_stats or {}),
            "g_dense_l2": n_dense_f,
            "g_safe_l2_raw": n_safe_f,
            "g_safe_l2_capped": 0.0,
            "cap_scale": float(cap_scale) if math.isfinite(float(cap_scale)) else 0.0,
            "cap_applied": bool(applied),
            "cap_ratio": float(cap_ratio),
            "amp_unscaled": amp_unscaled,
            "grads_finite": False,
            "bad_dense_local": bool(bad_dense_local),
            "bad_safe_local": bool(bad_safe_local),
            "bad_dense_world": True,
            "bad_safe_world": True,
            "update_skipped": True,
            "overflow_skip": True,
            "safety_cleared_only": False,
            "pre_amp_nonfinite": False,
            "post_unscale_nonfinite": True,
            "scaler_scale": (
                float(scaler.get_scale()) if scaler is not None else None
            ),
            "safety_grad_scale": float(s_safe),
            "s_safe_halved": bool(s_safe_halved),
            "safety_used_grad_scaler": bool(safety_used_grad_scaler),
            "norm": "global_l2_concat_trainable_sr_params",
        }

    n_safe_capped_f = float(concat_grad_l2(g_safe_c).item())
    # 10. Combine; caller clips then performs exactly one step + scaler.update.
    write_param_grads(trainable, add_grad_lists(g_dense_l, g_safe_c))
    stats = {
        **dict(mix_stats or {}),
        "g_dense_l2": n_dense_f,
        "g_safe_l2_raw": n_safe_f,
        "g_safe_l2_capped": n_safe_capped_f,
        "cap_scale": float(cap_scale),
        "cap_applied": bool(applied),
        "cap_ratio": float(cap_ratio),
        "amp_unscaled": amp_unscaled,
        "grads_finite": True,
        "bad_dense_local": bool(bad_dense_local),
        "bad_safe_local": bool(bad_safe_local),
        "bad_dense_world": bool(bad_dense_world),
        "bad_safe_world": bool(bad_safe_world),
        "update_skipped": False,
        "overflow_skip": False,
        "safety_cleared_only": False,
        "pre_amp_nonfinite": False,
        "post_unscale_nonfinite": False,
        "scaler_scale": (
            float(scaler.get_scale()) if scaler is not None else None
        ),
        "safety_grad_scale": float(s_safe),
        "s_safe_halved": bool(s_safe_halved),
        "safety_used_grad_scaler": bool(safety_used_grad_scaler),
        "norm": "global_l2_concat_trainable_sr_params",
    }
    return stats


def dual_anchor_apply_dense_complete(
    params: Sequence[nn.Parameter],
    g_dense: Sequence[Optional[torch.Tensor]],
    *,
    scaler: Optional[Any] = None,
    optimizer: Optional[Any] = None,
    ddp_allreduce_fn: Optional[Callable[[], None]] = None,
    mix_stats: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """V3.1 cotangent / dense-only path: allreduce → unscale → write.

    No safety buffer, no parameter-space cap, no ``S_safe``. Overflow uses
    standard GradScaler ``found_inf`` (same as synth / H_replay dense).
    """
    trainable = _trainable(params)
    g_dense_l = list(g_dense)
    device = (
        trainable[0].device
        if trainable
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    bad_dense_local = _grad_list_any_nonfinite(g_dense_l)
    if ddp_allreduce_fn is not None and dist.is_available() and dist.is_initialized():
        flags = torch.tensor(
            [1.0 if bad_dense_local else 0.0],
            device=device,
            dtype=torch.float32,
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        bad_dense_world = bool(flags[0].item() > 0.0)
    else:
        bad_dense_world = bad_dense_local

    if bad_dense_world:
        zero_param_grads(trainable)
        for p in trainable:
            p.grad = torch.zeros_like(p)
        _scaler_mark_overflow_for_update(scaler, optimizer, device)
        return {
            **dict(mix_stats or {}),
            "g_dense_l2": 0.0,
            "g_safe_l2_raw": 0.0,
            "g_safe_l2_capped": 0.0,
            "cap_scale": 1.0,
            "cap_applied": False,
            "amp_unscaled": False,
            "grads_finite": False,
            "bad_dense_local": bool(bad_dense_local),
            "bad_safe_local": False,
            "bad_dense_world": True,
            "bad_safe_world": False,
            "update_skipped": True,
            "overflow_skip": True,
            "safety_cleared_only": False,
            "pre_amp_nonfinite": bool(bad_dense_local),
            "post_unscale_nonfinite": False,
            "scaler_scale": (
                float(scaler.get_scale()) if scaler is not None else None
            ),
            "safety_grad_scale": 1.0,
            "s_safe_halved": False,
            "safety_used_grad_scaler": True,
            "dense_only": True,
            "norm": "global_l2_concat_trainable_sr_params",
        }

    if ddp_allreduce_fn is not None:
        write_param_grads(trainable, g_dense_l)
        ddp_allreduce_fn()
        g_dense_l = clone_param_grads(trainable)

    amp_unscaled = False
    scaler_found_inf = False
    use_amp = scaler is not None and optimizer is not None
    if use_amp and any(g is not None for g in g_dense_l):
        write_param_grads(trainable, g_dense_l)
        scaler.unscale_(optimizer)
        amp_unscaled = True
        g_dense_l = clone_param_grads(trainable)
        # GradScaler found_inf is internal; also check tensors explicitly.
        scaler_found_inf = _grad_list_any_nonfinite(g_dense_l)
        if scaler_found_inf:
            zero_param_grads(trainable)
            for p in trainable:
                p.grad = torch.zeros_like(p)
            _scaler_mark_overflow_for_update(scaler, optimizer, device)
            return {
                **dict(mix_stats or {}),
                "g_dense_l2": 0.0,
                "g_safe_l2_raw": 0.0,
                "g_safe_l2_capped": 0.0,
                "cap_scale": 1.0,
                "cap_applied": False,
                "amp_unscaled": True,
                "grads_finite": False,
                "bad_dense_local": bool(bad_dense_local),
                "bad_safe_local": False,
                "bad_dense_world": True,
                "bad_safe_world": False,
                "update_skipped": True,
                "overflow_skip": True,
                "safety_cleared_only": False,
                "pre_amp_nonfinite": False,
                "post_unscale_nonfinite": True,
                "scaler_scale": float(scaler.get_scale()),
                "safety_grad_scale": 1.0,
                "s_safe_halved": False,
                "safety_used_grad_scaler": True,
                "dense_only": True,
                "norm": "global_l2_concat_trainable_sr_params",
            }
    else:
        write_param_grads(trainable, g_dense_l)

    n_dense_f = float(concat_grad_l2(g_dense_l).item())
    return {
        **dict(mix_stats or {}),
        "g_dense_l2": n_dense_f,
        "g_safe_l2_raw": 0.0,
        "g_safe_l2_capped": 0.0,
        "cap_scale": 1.0,
        "cap_applied": False,
        "amp_unscaled": amp_unscaled,
        "grads_finite": True,
        "bad_dense_local": bool(bad_dense_local),
        "bad_safe_local": False,
        "bad_dense_world": False,
        "bad_safe_world": False,
        "update_skipped": False,
        "overflow_skip": False,
        "safety_cleared_only": False,
        "pre_amp_nonfinite": False,
        "post_unscale_nonfinite": False,
        "scaler_scale": (
            float(scaler.get_scale()) if scaler is not None else None
        ),
        "safety_grad_scale": 1.0,
        "s_safe_halved": False,
        "safety_used_grad_scaler": True,
        "dense_only": True,
        "norm": "global_l2_concat_trainable_sr_params",
    }


def dual_anchor_losses_and_backward(
    *,
    loss_synth: torch.Tensor,
    loss_meas_hr: torch.Tensor,
    loss_meas_lr: torch.Tensor,
    loss_meas_safe: torch.Tensor,
    params: Sequence[nn.Parameter],
    c_hr: float,
    c_lr: float,
    w_hr: float = W_HR,
    w_lr: float = W_LR,
    lr_anchor_enabled: bool = True,
    lambda_meas: float = 1.0,
    cap_ratio: float = CAP_RATIO,
    scaler: Optional[Any] = None,
    optimizer: Optional[Any] = None,
    ddp_allreduce_fn: Optional[Callable[[], None]] = None,
    eps: float = EPS,
    safety_extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Dense-then-capped-safe backward on trainable SR params.

    AMP: norms are measured after unscale / in fp32. No online GradNorm.

    Single-step path (accum=1): allreduce ``g_dense`` then ``g_safe``
    *before* the L2 / cap. Accum=2 must sum uncapped lists across
    microbatches, allreduce, then cap once — see
    ``dual_anchor_microbatch_grads`` + ``dual_anchor_apply_capped_complete``.
    """
    g_dense, g_safe, mix_stats = dual_anchor_microbatch_grads(
        loss_synth=loss_synth,
        loss_meas_hr=loss_meas_hr,
        loss_meas_lr=loss_meas_lr,
        loss_meas_safe=loss_meas_safe,
        params=params,
        c_hr=c_hr,
        c_lr=c_lr,
        w_hr=w_hr,
        w_lr=w_lr,
        lr_anchor_enabled=lr_anchor_enabled,
        lambda_meas=lambda_meas,
        scaler=scaler,
        optimizer=optimizer,
        ddp_allreduce_fn=ddp_allreduce_fn,
        eps=eps,
        loss_scale=1.0,
        safety_extras=safety_extras,
    )
    return dual_anchor_apply_capped_complete(
        params,
        g_dense,
        g_safe,
        cap_ratio=float(cap_ratio),
        eps=float(eps),
        scaler=scaler,
        optimizer=optimizer,
        ddp_allreduce_fn=None,
        mix_stats=mix_stats,
    )


# ---------------------------------------------------------------------------
# Real-pair forward helper (no optimizer step)
# ---------------------------------------------------------------------------

def fit_affine_av(
    d_hr: torch.Tensor,
    lr: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detached ``A_v`` on ``D(H_r), L_r`` (existing convention)."""
    return robust_affine_per_volume(d_hr, lr, mask)


def lhat_from_h_real(
    d_model: nn.Module,
    h_real: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """``A_v(D(H_real))`` with frozen D (grads to F) and detached affine."""
    return apply_affine(apply_frozen_d(d_model, h_real), a, b)


__all__ = [
    "CAP_RATIO",
    "COPY_HARDSTOP_CONSECUTIVE_EVALS",
    "COPY_HARD_THRESHOLD_LOCKED",
    "COPY_WARNING_THRESHOLD_LOCKED",
    "DUAL_ANCHOR_KEY",
    "ENERGY_KAPPA",
    "ENERGY_S_B",
    "ENERGY_S_REF",
    "EPS",
    "GAUSSIAN_SIGMA_LR",
    "GEO_C_MU",
    "GEO_FAMILY",
    "GEO_KAPPA",
    "GEO_SIGMA_FLOOR",
    "GEO_SIGMA_REF",
    "GEO_SIGMA_REF_GLOBAL",
    "HUBER_BETA_OBS",
    "LAYER2_COMPONENT_ORDER",
    "SAFETY_COEFF",
    "SAFETY_HREAL_GAIN",
    "SAFETY_HREAL_GAIN_PANEL_MEDIAN",
    "SAFETY_HREAL_GAIN_TARGET_RATIO",
    "SAFETY_RHO_H",
    "S_SF_REF",
    "W_HR",
    "W_LR",
    "Z_MAX",
    "COPY_REF",
    "PairConditionedScales",
    "alpha_hat_differentiable",
    "alpha_hat_trajectory",
    "apply_affine",
    "apply_frozen_d",
    "assemble_dual_anchor_losses",
    "assert_dual_anchor_recognized",
    "add_grad_lists",
    "assert_not_voxel_l1_when_dual_anchor",
    "backward_scaled_loss_grads",
    "cap_safety_param_grads",
    "clone_param_grads",
    "build_bounded_cotangent_u",
    "build_normalized_direction_u",
    "cotangent_loss_h",
    "normalized_direction_loss_proxy",
    "severity_weight_d",
    "compute_loss_meas_hr",
    "compute_loss_meas_lr",
    "compute_loss_meas_safe",
    "compute_pair_branch",
    "compute_v_copy",
    "compute_v_energy",
    "copy_activation_fraction",
    "copy_hinge_active",
    "compute_v_geo",
    "compute_v_struct",
    "concat_grad_l2",
    "dimensionless_violation",
    "dog_band_residual_energy",
    "dual_anchor_apply_capped_complete",
    "dual_anchor_apply_dense_complete",
    "dual_anchor_cfg",
    "evaluate_copy_hardstop_policy",
    "dual_anchor_losses_and_backward",
    "dual_anchor_microbatch_grads",
    "dual_anchor_term_multipliers",
    "is_safety_envelope_inactive",
    "zeros_like_grad_list",
    "scale_grad_list",
    "filter_lr_gaussian",
    "fit_affine_av",
    "gaussian_kernel1d",
    "lhat_from_h_real",
    "make_replay_generator",
    "new_copy_hardstop_tracker",
    "replay_seed_u64",
    "require_calib_float",
    "resolve_meas_dispatch",
    "rho_huber",
    "robust_affine_per_volume",
    "robust_affine_per_volume_checked",
    "separable_gaussian",
    "sf_scalar_energy",
    "valid_intensity_mask",
    "_param_buffer_digest",
]
