"""Load frozen ``object_profile_defaults.yaml``."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from eval_object.errors import EvaluationError

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_PATH = REPO_ROOT / "protocol" / "defaults.yaml"

OUTPUT_ENV_VAR = "PIN_EVAL_OUTPUT_ROOT"


def repo_root() -> Path:
    return REPO_ROOT


def output_root() -> Path:
    import os

    raw = os.environ.get(OUTPUT_ENV_VAR, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return REPO_ROOT / "evaluation_outputs"


def load_profile_defaults(path: Path | None = None) -> Dict[str, Any]:
    cfg_path = DEFAULTS_PATH if path is None else Path(path)
    if not cfg_path.is_file():
        raise EvaluationError(f"missing frozen profile defaults: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise EvaluationError(f"invalid profile defaults YAML: {cfg_path}")
    return data


def morphology_percentiles(defaults: Dict[str, Any]) -> tuple[float, float]:
    morph = defaults.get("morphology") or {}
    return float(morph.get("percentile_low", 0.5)), float(morph.get("percentile_high", 99.5))


def histogram_bins(defaults: Dict[str, Any]) -> int:
    morph = defaults.get("morphology") or {}
    bins = int(morph.get("histogram_bins", 4096))
    if bins < 2:
        raise EvaluationError(f"histogram_bins must be >= 2, got {bins}")
    return bins


ANISO_RATIO = 1.01
FIJI_ENV = "PIN_FIJI"
BONEJ_ENV = "PIN_BONEJ"
SPACING_UNIT_ENV = "PIN_SPACING_UNIT"


def halo_policy(defaults: Dict[str, Any]) -> Dict[str, int]:
    """Surface and thickness halo caps.

    ``max_voxels`` is a legacy alias of ``surface_max_voxels`` only. Thickness
    must read ``thickness_max_voxels`` and must not treat the surface alias as
    its cap.
    """
    halo = defaults.get("halo") or {}
    initial = int(halo.get("initial_voxels", 32))
    if "surface_max_voxels" in halo:
        surface_max = int(halo["surface_max_voxels"])
    else:
        surface_max = int(halo.get("max_voxels", 64))
    if "thickness_max_voxels" in halo:
        thickness_max = int(halo["thickness_max_voxels"])
    else:
        thickness_max = 64
    return {
        "initial_voxels": initial,
        "max_voxels": surface_max,
        "surface_max_voxels": surface_max,
        "thickness_max_voxels": thickness_max,
    }


def porespy_method(defaults: Dict[str, Any]) -> str:
    morph = defaults.get("morphology") or {}
    method = str(morph.get("porespy_method", "imj")).strip() or "imj"
    if method != "imj":
        raise EvaluationError(f"non-bone local thickness is pinned to porespy_method='imj', got {method!r}")
    return method


def local_thickness_backend(profile: str, defaults: Optional[Mapping[str, Any]] = None) -> str:
    """Resolved local-thickness backend. Bone is always BoneJ.

    Non-bone defaults to BoneJ. YAML ``porespy`` / ``imj`` restores PoreSpy imj
    for non-bone only.
    """
    if str(profile) == "bone_trabecular":
        return "bonej"
    morph = (defaults or {}).get("morphology") or {}
    raw = str(morph.get("local_thickness_backend", "bonej")).strip().lower() or "bonej"
    return "porespy" if raw in ("porespy", "imj") else "bonej"


def r99_percentile(defaults: Dict[str, Any]) -> float:
    halo = defaults.get("halo") or {}
    return float(halo.get("r99_percentile", 99.0))


def thickness_convergence_bonej_rtol(defaults: Optional[Dict[str, Any]] = None) -> float:
    halo = (defaults or {}).get("halo") or {}
    raw = halo.get("thickness_convergence_bonej_rtol", halo.get("thickness_convergence_rtol", 1.0e-6))
    rtol = float(raw)
    if not math.isfinite(rtol) or rtol < 0.0:
        raise EvaluationError(f"halo.thickness_convergence_bonej_rtol must be >= 0, got {rtol}")
    return rtol


def thickness_convergence_bonej_atol_um(defaults: Optional[Dict[str, Any]] = None) -> float:
    """BoneJ diameter atol (µm). Must be << one inscribed-radius voxel (``2 s_iso``)."""
    halo = (defaults or {}).get("halo") or {}
    raw = halo.get("thickness_convergence_bonej_atol_um", halo.get("thickness_convergence_atol_um", 1.0e-4))
    if raw is None or (isinstance(raw, str) and str(raw).strip().lower() in ("", "null", "none")):
        atol = 1.0e-4
    else:
        atol = float(raw)
    if not math.isfinite(atol) or atol < 0.0:
        raise EvaluationError(f"halo.thickness_convergence_bonej_atol_um must be >= 0, got {atol}")
    return float(atol)


def thickness_convergence_payload(
    defaults: Optional[Dict[str, Any]],
    s_iso_um: Optional[float] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "porespy_mode": "exact_integer_radius",
        "thickness_convergence_bonej_atol_um": thickness_convergence_bonej_atol_um(defaults),
        "thickness_convergence_bonej_rtol": thickness_convergence_bonej_rtol(defaults),
    }
    if s_iso_um is not None:
        out["s_iso_um"] = float(s_iso_um)
        out["porespy_one_radius_voxel_diameter_um"] = 2.0 * float(s_iso_um)
    return out


def local_diameter_histogram_edges(defaults: Dict[str, Any]) -> "np.ndarray":
    import numpy as np

    morph = defaults.get("morphology") or {}
    hist = morph.get("local_diameter_histogram") or {}
    width = float(hist.get("bin_width_um", 1.0))
    lo = float(hist.get("min_um", 0.0))
    hi = float(hist.get("max_um", 256.0))
    if width <= 0.0 or hi <= lo:
        raise EvaluationError("morphology.local_diameter_histogram bins are invalid")
    n = int(round((hi - lo) / width))
    return np.linspace(lo, lo + n * width, n + 1, dtype=np.float64)


def da_protocol_version(defaults: Dict[str, Any]) -> Optional[str]:
    da = defaults.get("da") or {}
    ver = da.get("protocol_version")
    if ver is None or str(ver).strip() == "" or str(ver).strip().lower() == "null":
        return None
    return str(ver)


def epsilon_registration(defaults: Dict[str, Any]) -> Optional[float]:
    surface = defaults.get("surface") or {}
    raw = surface.get("epsilon_registration")
    if raw is None:
        return None
    return float(raw)


REQUIRED_TOLERANCE_FACTORS: Tuple[float, ...] = (0.5, 1.0, 2.0)


def _validate_tolerance_factors(factors: Sequence[float]) -> Tuple[float, ...]:
    fac = tuple(float(x) for x in factors)
    if not fac:
        raise EvaluationError("surface.tolerance_factors is empty")
    if len(fac) != len(set(fac)):
        raise EvaluationError(f"surface.tolerance_factors must be unique, got {list(fac)}")
    for f in fac:
        if not math.isfinite(f) or f <= 0.0:
            raise EvaluationError(f"surface.tolerance_factors must be finite and > 0, got {list(fac)}")
    if not any(abs(f - 1.0) < 1e-12 for f in fac):
        raise EvaluationError(
            "surface.tolerance_factors must include 1.0 (unsuffixed disagreement metrics are the 1.0× band)"
        )
    if len(fac) != len(REQUIRED_TOLERANCE_FACTORS) or any(
        abs(a - b) > 1e-12 for a, b in zip(fac, REQUIRED_TOLERANCE_FACTORS)
    ):
        raise EvaluationError(
            f"surface.tolerance_factors is frozen at {list(REQUIRED_TOLERANCE_FACTORS)}, got {list(fac)}"
        )
    return fac


def surface_tolerance_factors(defaults: Optional[Dict[str, Any]] = None) -> Tuple[float, ...]:
    """Read YAML ``surface.tolerance_factors``; must be exactly 0.5 / 1.0 / 2.0."""
    if not defaults:
        return REQUIRED_TOLERANCE_FACTORS
    surface = defaults.get("surface") or {}
    raw = surface.get("tolerance_factors")
    if not raw:
        return REQUIRED_TOLERANCE_FACTORS
    return _validate_tolerance_factors(raw)


def tolerance_factor_tag(factor: float) -> str:
    return f"{float(factor):.1f}".replace(".", "p")


def surface_tolerance_tags(
    defaults: Optional[Dict[str, Any]] = None,
    factors: Optional[Sequence[float]] = None,
) -> Tuple[str, ...]:
    fac = tuple(factors) if factors is not None else surface_tolerance_factors(defaults)
    return tuple(tolerance_factor_tag(f) for f in fac)


def halo_voxel_request(
    spacing_um: Sequence[float],
    defaults: Dict[str, Any],
    *,
    cap: str = "surface",
) -> Dict[str, Any]:
    """Initial halo: 32 voxels/axis and ``h_physical >= 2 * max(spacing)``.

    ``cap='surface'`` clips to ``surface_max_voxels`` (I2 / ASD expand).
    ``cap='thickness'`` clips to ``thickness_max_voxels`` (th_01 only).
    """
    pol = halo_policy(defaults)
    if cap == "thickness":
        max_v = int(pol["thickness_max_voxels"])
    else:
        max_v = int(pol["surface_max_voxels"])
    delta_max = max(float(s) for s in spacing_um)
    h_phys_min = 2.0 * delta_max
    needed = [int(math.ceil(h_phys_min / float(s) - 1e-12)) for s in spacing_um]
    requested = max(int(pol["initial_voxels"]), max(needed) if needed else int(pol["initial_voxels"]))
    used = min(int(max_v), requested)
    return {
        "requested_voxels": int(requested),
        "used_voxels": int(used),
        "clipped_to_max": bool(requested > int(max_v)),
        "h_physical_min_um": float(h_phys_min),
        "initial_voxels": int(pol["initial_voxels"]),
        "max_voxels": int(pol["max_voxels"]),
        "surface_max_voxels": int(pol["surface_max_voxels"]),
        "thickness_max_voxels": int(pol["thickness_max_voxels"]),
        "cap": str(cap),
        "cap_voxels": int(max_v),
    }


def requested_halo_voxels(
    spacing_um: Sequence[float],
    defaults: Dict[str, Any],
) -> int:
    """Initial 32 HR voxels/axis, also ``h_physical >= 2 * max(spacing)``. Thickness may double via R99."""
    return int(halo_voxel_request(spacing_um, defaults)["used_voxels"])


def assert_i2_halo_covers_delta_max(
    spacing_um: Sequence[float],
    defaults: Dict[str, Any],
) -> None:
    """Hard-fail if the largest YAML δ exceeds the guaranteed I2 search extent."""
    factors = surface_tolerance_factors(defaults)
    delta0 = max(float(s) for s in spacing_um)
    delta_max = max(factors) * delta0
    req = halo_voxel_request(spacing_um, defaults)
    extent = float(req["used_voxels"]) * min(float(s) for s in spacing_um)
    if delta_max > extent + 1e-9:
        raise EvaluationError(
            f"max surface δ={delta_max:.6g} µm exceeds guaranteed I2 halo extent "
            f"{extent:.6g} µm (tolerance_factors={list(factors)}, spacing_um={list(spacing_um)})"
        )


PLAN_SENSITIVITY_DELTAS: List[float] = [-0.050, -0.025, 0.0, 0.025, 0.050]


def threshold_sensitivity_deltas(defaults: Dict[str, Any]) -> List[float]:
    """Additive ``clip(T+d, 0, 1)`` offsets. Never multiplicative ``0.90T``/``1.10T``."""
    ts = defaults.get("threshold_sensitivity") or {}
    raw = ts.get("deltas", PLAN_SENSITIVITY_DELTAS)
    if not raw:
        return list(PLAN_SENSITIVITY_DELTAS)
    return [float(x) for x in raw]


def sensitivity_recompute_thickness(defaults: Dict[str, Any]) -> bool:
    """Bone T±δ BoneJ Local Thickness. Default false (not recomputed; δ=0 copies th_01)."""
    ts = defaults.get("threshold_sensitivity") or {}
    return bool(ts.get("recompute_thickness", False))


def sensitivity_recompute_connectivity(defaults: Dict[str, Any]) -> bool:
    """Bone T±δ Purify+χ on primary I2 cores. Default false (NaN except δ=0 / same masks)."""
    ts = defaults.get("threshold_sensitivity") or {}
    return bool(ts.get("recompute_connectivity", False))


REGISTRY_ENV_VAR = "PIN_OBJECT_REGISTRY"
REGISTRY_PATH = REPO_ROOT / "object_registry.yaml"


def spacing_default_unit(defaults: Optional[Dict[str, Any]] = None) -> str:
    """Unit used when OME axes omit ``unit``. Env wins over YAML. Not a CLI flag."""
    import os

    env = os.environ.get(SPACING_UNIT_ENV, "").strip()
    if env:
        raw = env
    else:
        block = (defaults or {}).get("spacing") or {}
        raw = str(block.get("default_unit", "micrometer")).strip() or "micrometer"
    return raw


def bonej_timeout_s(defaults: Optional[Dict[str, Any]] = None) -> float:
    block = (defaults or {}).get("bonej") or {}
    raw = block.get("timeout_s", 1800.0)
    t = float(raw)
    if not math.isfinite(t) or t <= 0.0:
        raise EvaluationError(f"bonej.timeout_s must be finite and > 0, got {raw!r}")
    return t


def track_a_config(defaults: Dict[str, Any]) -> Dict[str, Any]:
    block = defaults.get("track_a") or {}
    device = str(block.get("lpips_device", "cpu")).strip().lower()
    if device not in {"cpu", "cuda"}:
        raise EvaluationError(
            f"track_a.lpips_device must be 'cpu' or 'cuda', got {device!r}"
        )
    lpips_min_hw = int(block.get("lpips_min_hw", 32))
    ssim_min = int(block.get("ssim_min_dhw", 11))
    psi_min_hw = int(block.get("psi_min_hw", 96))
    if lpips_min_hw < 1 or ssim_min < 1 or psi_min_hw < 1:
        raise EvaluationError("track_a window minima must be >= 1")
    return {
        "lpips_device": device,
        "lpips_min_hw": lpips_min_hw,
        "ssim_min_dhw": ssim_min,
        "psi_min_hw": psi_min_hw,
    }


def auto_roi_config(defaults: Dict[str, Any]) -> Dict[str, Any]:
    block = defaults.get("auto_roi") or {}
    shape = block.get("core_shape", [96, 96, 96])
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise EvaluationError("auto_roi.core_shape must be length-3 [z,y,x]")
    core = (int(shape[0]), int(shape[1]), int(shape[2]))
    if min(core) < 1:
        raise EvaluationError(f"auto_roi.core_shape must be positive, got {core}")
    n_rois = int(block.get("n_rois", 4))
    if n_rois < 1:
        raise EvaluationError(f"auto_roi.n_rois must be >= 1, got {n_rois}")
    margin = int(block.get("fov_margin_voxels", 64))
    if margin < 0:
        raise EvaluationError(f"auto_roi.fov_margin_voxels must be >= 0, got {margin}")
    lo = float(block.get("min_solid_fraction", 0.02))
    hi = float(block.get("max_solid_fraction", 0.98))
    if not (0.0 <= lo < hi <= 1.0):
        raise EvaluationError(
            f"auto_roi solid-fraction window must satisfy 0 <= min < max <= 1, got {lo}, {hi}"
        )
    ta = track_a_config(defaults)
    if min(int(core[1]), int(core[2])) < int(ta["lpips_min_hw"]):
        raise EvaluationError(
            f"auto_roi.core_shape H/W {core[1:]} is below track_a.lpips_min_hw={ta['lpips_min_hw']}"
        )
    if min(core) < int(ta["ssim_min_dhw"]):
        raise EvaluationError(
            f"auto_roi.core_shape {core} is below track_a.ssim_min_dhw={ta['ssim_min_dhw']}"
        )
    if min(int(core[1]), int(core[2])) < int(ta["psi_min_hw"]):
        raise EvaluationError(
            f"auto_roi.core_shape H/W {core[1:]} is below track_a.psi_min_hw={ta['psi_min_hw']}"
        )
    thickness = _thickness_roi_config(block)
    return {
        "protocol_version": int(block.get("protocol_version", 2)),
        "n_rois": n_rois,
        "core_shape": core,
        "fov_margin_voxels": margin,
        "min_solid_fraction": lo,
        "max_solid_fraction": hi,
        "percentile_low": float(block.get("percentile_low", 0.5)),
        "percentile_high": float(block.get("percentile_high", 99.5)),
        "histogram_bins": int(block.get("histogram_bins", 4096)),
        "thickness_roi": thickness,
    }


THICKNESS_ROI_ID = "th_01"


def _thickness_roi_config(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    raw = block.get("thickness_roi")
    if not raw:
        return None
    tid = str(raw.get("id") or THICKNESS_ROI_ID).strip() or THICKNESS_ROI_ID
    if tid != THICKNESS_ROI_ID:
        raise EvaluationError(f"auto_roi.thickness_roi.id must be {THICKNESS_ROI_ID!r}, got {tid!r}")
    n = int(raw.get("n", 1))
    if n not in (0, 1):
        raise EvaluationError(f"auto_roi.thickness_roi.n must be 0 or 1, got {n}")
    if n == 0:
        return {
            "id": THICKNESS_ROI_ID,
            "n": 0,
            "core_shape": (0, 0, 0),
            "fov_margin_voxels": 0,
        }
    shape = raw.get("core_shape", [128, 128, 128])
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise EvaluationError("auto_roi.thickness_roi.core_shape must be length-3 [z,y,x]")
    core = (int(shape[0]), int(shape[1]), int(shape[2]))
    if min(core) < 1:
        raise EvaluationError(f"auto_roi.thickness_roi.core_shape must be positive, got {core}")
    margin = int(raw.get("fov_margin_voxels", 64))
    if margin < 0:
        raise EvaluationError(
            f"auto_roi.thickness_roi.fov_margin_voxels must be >= 0, got {margin}"
        )
    return {
        "id": THICKNESS_ROI_ID,
        "n": n,
        "core_shape": core,
        "fov_margin_voxels": margin,
    }


def lr_config(defaults: Dict[str, Any]) -> Dict[str, Any]:
    block = defaults.get("lr") or {}
    return {"auto_from_hr": bool(block.get("auto_from_hr", True))}


def object_registry_path() -> Path:
    import os

    raw = os.environ.get(REGISTRY_ENV_VAR, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return REGISTRY_PATH
