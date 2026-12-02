"""Local-diameter morphology: BoneJ default, optional PoreSpy, R99 halo, stats, W1.

Default local thickness is BoneJ for every profile. PoreSpy
``local_thickness(..., method='imj')`` is an optional non-bone backend.
PoreSpy labels voxels by inscribed-sphere **radius** in voxel units.
Convert exactly once:

    LocalDiameter_um = 2 * R_PoreSpy * s_iso

BoneJ thickness maps are diameters and are handled in ``eval_object.bonej``.
Column names stay profile-based (``tb_th``/``tb_sp`` vs
``solid_local_diameter``/``void_local_diameter``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wasserstein_distance

from eval_object.config import ANISO_RATIO, halo_policy, halo_voxel_request, local_thickness_backend
from eval_object.errors import EvaluationError
from eval_object.io import HaloWindow, as_float01, halo_window, read_expanded_block
from eval_object.roi import RoiBox
from eval_object.surface import CropBoundaryFlags
from eval_object.threshold import MorphologyReference, solid_mask

STAT_PERCENTILES = (10.0, 25.0, 75.0, 90.0)
R99_PERCENTILE = 99.0
PORESPY_METHOD = "imj"
THICKNESS_R99_PHASES: Tuple[str, ...] = ("hr_solid", "hr_void", "sr_solid", "sr_void")
DEFAULT_THICKNESS_CONVERGENCE_RTOL = 1.0e-3


def porespy_version() -> Optional[str]:
    try:
        import importlib.metadata

        return str(importlib.metadata.version("porespy"))
    except Exception:
        try:
            import porespy

            return str(getattr(porespy, "__version__", None))
        except Exception:
            return None


def s_iso_um(spacing_um: Sequence[float]) -> float:
    return float(min(float(s) for s in spacing_um))


def needs_isotropic_resample(spacing_um: Sequence[float], ratio: float = ANISO_RATIO) -> bool:
    s = np.asarray(spacing_um, dtype=np.float64)
    lo = float(np.min(s))
    if lo <= 0.0:
        raise EvaluationError(f"spacing must be positive, got {tuple(float(x) for x in s)}")
    return float(np.max(s) / lo) > float(ratio)


def zoom_factors(spacing_um: Sequence[float]) -> np.ndarray:
    s = np.asarray(spacing_um, dtype=np.float64)
    return s / float(np.min(s))


def native_to_iso_index(native_i: float, zoom: float) -> int:
    """Global isotropic index for a native voxel index on the HR lattice."""
    return int(np.round(float(native_i) * float(zoom)))


def iso_to_native_index(iso_j: float, zoom: float) -> int:
    """Nearest native index for a global isotropic coordinate (same NN as resample)."""
    return int(np.rint(float(iso_j) / float(zoom)))


def resample_binary_nn(
    mask: np.ndarray,
    spacing_um: Sequence[float],
    *,
    native_origin_zyx: Sequence[int] = (0, 0, 0),
    native_vol_shape: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Nearest-neighbour resample of a binary halo mask to ``s_iso = min(spacing)``.

    The isotropic lattice is anchored at native index 0 of the full HR volume
    (``native_origin_zyx`` is the crop's global start). Adjacent halo sizes
    therefore share the same sampling phase in the core.
    """
    m = np.asarray(mask, dtype=bool)
    iso = s_iso_um(spacing_um)
    zf = zoom_factors(spacing_um)
    if not needs_isotropic_resample(spacing_um):
        return m, iso, zf
    origin = tuple(int(x) for x in native_origin_zyx)
    crop_shape = tuple(int(s) for s in m.shape)
    j0 = [native_to_iso_index(origin[ax], float(zf[ax])) for ax in range(3)]
    j1 = [
        native_to_iso_index(origin[ax] + crop_shape[ax], float(zf[ax])) for ax in range(3)
    ]
    for ax in range(3):
        if j1[ax] <= j0[ax]:
            j1[ax] = j0[ax] + 1
    jz = np.arange(j0[0], j1[0], dtype=np.float64)[:, None, None]
    jy = np.arange(j0[1], j1[1], dtype=np.float64)[None, :, None]
    jx = np.arange(j0[2], j1[2], dtype=np.float64)[None, None, :]
    iz = np.rint(jz / float(zf[0])).astype(np.int64) - origin[0]
    iy = np.rint(jy / float(zf[1])).astype(np.int64) - origin[1]
    ix = np.rint(jx / float(zf[2])).astype(np.int64) - origin[2]
    iz = np.clip(iz, 0, crop_shape[0] - 1)
    iy = np.clip(iy, 0, crop_shape[1] - 1)
    ix = np.clip(ix, 0, crop_shape[2] - 1)
    out = np.asarray(m[iz, iy, ix], dtype=bool)
    _ = native_vol_shape
    return out, iso, zf


def map_core_slices(
    core: Tuple[slice, slice, slice],
    zoom: Sequence[float],
    iso_shape: Sequence[int],
    *,
    native_origin_zyx: Sequence[int] = (0, 0, 0),
) -> Tuple[slice, slice, slice]:
    """Map the native half-open core onto iso voxels whose NN source is inside it.

    An iso sample belongs to the core iff ``rint(j / zoom)`` is in the native
    ``[start, stop)`` interval. Rounding the exclusive stop independently can
    pull in the first halo voxel (or drop the last core voxel) under half-even.
    """
    origin = tuple(int(x) for x in native_origin_zyx)
    mapped: List[slice] = []
    for ax, (sl, zf, n) in enumerate(zip(core, zoom, iso_shape)):
        start_n = origin[ax] + (0 if sl.start is None else int(sl.start))
        stop_n = origin[ax] + int(sl.stop)
        iso_origin = native_to_iso_index(origin[ax], float(zf))
        n_ax = int(n)
        if n_ax <= 0:
            mapped.append(slice(0, 0))
            continue
        k = np.arange(n_ax, dtype=np.int64)
        native = np.rint((iso_origin + k).astype(np.float64) / float(zf)).astype(np.int64)
        keep = (native >= int(start_n)) & (native < int(stop_n))
        if not bool(np.any(keep)):
            mapped.append(slice(0, 0))
            continue
        idx = np.flatnonzero(keep)
        mapped.append(slice(int(idx[0]), int(idx[-1]) + 1))
    return mapped[0], mapped[1], mapped[2]


def resampling_record(
    spacing_um: Sequence[float],
    *,
    applied: bool,
    zoom: Sequence[float],
    native_shape: Sequence[int],
    iso_shape: Sequence[int],
    native_origin_zyx: Sequence[int] = (0, 0, 0),
) -> Dict[str, Any]:
    return {
        "applied": bool(applied),
        "reason": "max/min spacing > 1.01" if applied else "isotropic_or_near_isotropic",
        "s_iso_um": s_iso_um(spacing_um),
        "spacing_native_um": [float(s) for s in spacing_um],
        "zoom_zyx": [float(z) for z in zoom],
        "interpolation": "nearest_neighbour",
        "grid_anchor": "global_native_origin",
        "native_origin_zyx": [int(x) for x in native_origin_zyx],
        "native_halo_shape": [int(s) for s in native_shape],
        "iso_halo_shape": [int(s) for s in iso_shape],
        "aniso_ratio": float(max(spacing_um) / min(spacing_um)),
    }


def porespy_local_radius(mask: np.ndarray, *, method: str = PORESPY_METHOD) -> np.ndarray:
    """Inscribed-sphere **radius** (voxel units) via pinned PoreSpy ``method='imj'``."""
    m = np.asarray(mask, dtype=bool)
    out = np.zeros(m.shape, dtype=np.float64)
    if not np.any(m):
        return out
    try:
        from porespy.filters._lt_methods import local_thickness
    except Exception as exc:
        raise EvaluationError(
            "PoreSpy is required for non-bone local thickness "
            "(pip install porespy==3.1.0 --ignore-requires-python on Python 3.14)"
        ) from exc
    if method != "imj":
        raise EvaluationError(f"non-bone local thickness is pinned to method='imj', got {method!r}")
    lt = local_thickness(m, method="imj")
    return np.asarray(lt, dtype=np.float64) * m.astype(np.float64)


def radius_to_diameter_um(radius_voxels: np.ndarray, s_iso: float) -> np.ndarray:
    """Convert PoreSpy radius (voxels) to local diameter in micrometres. Multiply by 2 once."""
    return 2.0 * np.asarray(radius_voxels, dtype=np.float64) * float(s_iso)


def local_diameter_um_porespy(
    mask: np.ndarray,
    spacing_um: Sequence[float],
    *,
    method: str = PORESPY_METHOD,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Hildebrand local-diameter map in µm on the (possibly resampled) isotropic grid."""
    iso_mask, iso, zf = resample_binary_nn(mask, spacing_um)
    applied = needs_isotropic_resample(spacing_um)
    radius = porespy_local_radius(iso_mask, method=method)
    diam = radius_to_diameter_um(radius, iso)
    rec = resampling_record(
        spacing_um,
        applied=applied,
        zoom=zf,
        native_shape=np.asarray(mask).shape,
        iso_shape=iso_mask.shape,
        native_origin_zyx=(0, 0, 0),
    )
    rec["porespy_method"] = method
    rec["porespy_output"] = "radius_voxels"
    rec["diameter_conversion"] = "2 * R * s_iso"
    rec["s_iso_um"] = iso
    return diam, rec


def extract_core(arr: np.ndarray, core: Tuple[slice, slice, slice]) -> np.ndarray:
    return np.asarray(arr)[core]


def nonzero_core_samples(
    diameter_um: np.ndarray,
    phase_mask: np.ndarray,
    core: Tuple[slice, slice, slice],
) -> np.ndarray:
    """Valid, non-zero local-diameter samples in the core (volume-weighted voxel samples)."""
    d = extract_core(diameter_um, core)
    m = extract_core(phase_mask, core)
    samples = np.asarray(d, dtype=np.float64)[np.asarray(m, dtype=bool)]
    samples = samples[np.isfinite(samples) & (samples > 0.0)]
    return samples.astype(np.float64, copy=False)


def distribution_stats(samples: np.ndarray) -> Dict[str, float]:
    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    nan = float("nan")
    if x.size == 0:
        return {
            "mean": nan,
            "sd": nan,
            "median": nan,
            "max": nan,
            "p10": nan,
            "p25": nan,
            "p75": nan,
            "p90": nan,
            "n_valid": 0.0,
        }
    sd = nan if x.size < 2 else float(np.std(x, ddof=1))
    p10, p25, p75, p90 = (float(v) for v in np.percentile(x, list(STAT_PERCENTILES)))
    return {
        "mean": float(np.mean(x)),
        "sd": sd,
        "median": float(np.median(x)),
        "max": float(np.max(x)),
        "p10": p10,
        "p25": p25,
        "p75": p75,
        "p90": p90,
        "n_valid": float(x.size),
    }


def wasserstein_1_um(hr_samples: np.ndarray, sr_samples: np.ndarray) -> float:
    """W1 from samples (not from a histogram). Empty side → NaN."""
    a = np.asarray(hr_samples, dtype=np.float64).ravel()
    b = np.asarray(sr_samples, dtype=np.float64).ravel()
    a = a[np.isfinite(a) & (a > 0.0)]
    b = b[np.isfinite(b) & (b > 0.0)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(wasserstein_distance(a, b))


def diameter_overflow_stats(samples: np.ndarray, *, max_um: float = 256.0) -> Dict[str, float]:
    """Percentiles and 0–max_um histogram overflow. Does not affect W1."""
    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x[np.isfinite(x) & (x > 0.0)]
    nan = float("nan")
    if x.size == 0:
        return {
            "diameter_max": nan,
            "diameter_p99": nan,
            "diameter_p99_9": nan,
            "hist_overflow_fraction": nan,
            "n_overflow": 0.0,
        }
    n_over = int(np.count_nonzero(x > float(max_um)))
    return {
        "diameter_max": float(np.max(x)),
        "diameter_p99": float(np.percentile(x, 99.0)),
        "diameter_p99_9": float(np.percentile(x, 99.9)),
        "hist_overflow_fraction": float(n_over / float(x.size)),
        "n_overflow": float(n_over),
    }


def compare_phase_samples(
    hr_samples: np.ndarray,
    sr_samples: np.ndarray,
    *,
    hist_max_um: float = 256.0,
) -> Dict[str, float]:
    hs = distribution_stats(hr_samples)
    ss = distribution_stats(sr_samples)
    out: Dict[str, float] = {}
    for key, val in hs.items():
        out[f"hr_{key}"] = val
    for key, val in ss.items():
        out[f"sr_{key}"] = val
    out["delta_mean"] = float(ss["mean"] - hs["mean"]) if np.isfinite(ss["mean"]) and np.isfinite(hs["mean"]) else float("nan")
    out["delta_median"] = (
        float(ss["median"] - hs["median"])
        if np.isfinite(ss["median"]) and np.isfinite(hs["median"])
        else float("nan")
    )
    out["delta_p10"] = float(ss["p10"] - hs["p10"]) if np.isfinite(ss["p10"]) and np.isfinite(hs["p10"]) else float("nan")
    out["delta_p90"] = float(ss["p90"] - hs["p90"]) if np.isfinite(ss["p90"]) and np.isfinite(hs["p90"]) else float("nan")
    out["w1_um"] = wasserstein_1_um(hr_samples, sr_samples)
    out["n_hr"] = float(np.asarray(hr_samples).size)
    out["n_sr"] = float(np.asarray(sr_samples).size)
    hr_over = diameter_overflow_stats(hr_samples, max_um=hist_max_um)
    sr_over = diameter_overflow_stats(sr_samples, max_um=hist_max_um)
    out["hr_diameter_max"] = hr_over["diameter_max"]
    out["hr_diameter_p99"] = hr_over["diameter_p99"]
    out["hr_diameter_p99_9"] = hr_over["diameter_p99_9"]
    out["hr_hist_overflow_fraction"] = hr_over["hist_overflow_fraction"]
    out["sr_diameter_max"] = sr_over["diameter_max"]
    out["sr_diameter_p99"] = sr_over["diameter_p99"]
    out["sr_diameter_p99_9"] = sr_over["diameter_p99_9"]
    out["sr_hist_overflow_fraction"] = sr_over["hist_overflow_fraction"]
    return out


def nan_phase_comparison() -> Dict[str, float]:
    keys = [
        "hr_mean",
        "hr_sd",
        "hr_median",
        "hr_max",
        "hr_p10",
        "hr_p25",
        "hr_p75",
        "hr_p90",
        "hr_n_valid",
        "sr_mean",
        "sr_sd",
        "sr_median",
        "sr_max",
        "sr_p10",
        "sr_p25",
        "sr_p75",
        "sr_p90",
        "sr_n_valid",
        "delta_mean",
        "delta_median",
        "delta_p10",
        "delta_p90",
        "w1_um",
        "n_hr",
        "n_sr",
        "hr_diameter_max",
        "hr_diameter_p99",
        "hr_diameter_p99_9",
        "hr_hist_overflow_fraction",
        "sr_diameter_max",
        "sr_diameter_p99",
        "sr_diameter_p99_9",
        "sr_hist_overflow_fraction",
    ]
    return {k: float("nan") if k not in ("hr_n_valid", "sr_n_valid", "n_hr", "n_sr") else 0.0 for k in keys}


def physical_halo_min_um(window: HaloWindow, spacing_um: Sequence[float]) -> float:
    """Min halo including true FOV faces (those directions contribute 0)."""
    spacing = [float(s) for s in spacing_um]
    vals: List[float] = []
    for i in range(3):
        vals.append(float(window.available_neg_zyx[i]) * spacing[i])
        vals.append(float(window.available_pos_zyx[i]) * spacing[i])
    return float(min(vals)) if vals else 0.0


def physical_halo_artificial_min_um(
    window: HaloWindow,
    spacing_um: Sequence[float],
    vol_shape: Sequence[int],
) -> float:
    """Min physical halo on **artificial** crop faces only.

    A true volume face is not a truncation of context; that direction does not
    participate in the minimum (conceptually ``+inf``). If every face is a true
    FOV face, the result is ``+inf``.
    """
    spacing = [float(s) for s in spacing_um]
    d, h, w = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
    zs, ys, xs = window.start_zyx
    ze, ye, xe = window.end_zyx
    vals: List[float] = []
    if zs > 0:
        vals.append(float(window.available_neg_zyx[0]) * spacing[0])
    if ze < d:
        vals.append(float(window.available_pos_zyx[0]) * spacing[0])
    if ys > 0:
        vals.append(float(window.available_neg_zyx[1]) * spacing[1])
    if ye < h:
        vals.append(float(window.available_pos_zyx[1]) * spacing[1])
    if xs > 0:
        vals.append(float(window.available_neg_zyx[2]) * spacing[2])
    if xe < w:
        vals.append(float(window.available_pos_zyx[2]) * spacing[2])
    if not vals:
        return float("inf")
    return float(min(vals))


def solid_touches_artificial_crop(
    solid_halo: np.ndarray,
    faces: CropBoundaryFlags,
) -> bool:
    m = np.asarray(solid_halo, dtype=bool)
    if m.ndim != 3:
        raise EvaluationError(f"solid halo must be 3D, got shape {m.shape}")
    if faces.neg_z and np.any(m[0, :, :]):
        return True
    if faces.pos_z and np.any(m[-1, :, :]):
        return True
    if faces.neg_y and np.any(m[:, 0, :]):
        return True
    if faces.pos_y and np.any(m[:, -1, :]):
        return True
    if faces.neg_x and np.any(m[:, :, 0]):
        return True
    if faces.pos_x and np.any(m[:, :, -1]):
        return True
    return False


BONE_MATERIAL_PROFILES = frozenset({"bone_trabecular", "bone_compact_porous"})
TRABECULAR_PROFILES = frozenset({"bone_trabecular"})


def morphology_phase_names(analysis_profile: str) -> Tuple[str, str]:
    if analysis_profile == "bone_trabecular":
        return "tb_th", "tb_sp"
    return "solid_local_diameter", "void_local_diameter"


def nan_per_roi_thickness(analysis_profile: str) -> Dict[str, float]:
    solid_n, void_n = morphology_phase_names(analysis_profile)
    out: Dict[str, float] = {}
    out.update(_pair_from_comparison(nan_phase_comparison(), solid_n))
    out.update(_pair_from_comparison(nan_phase_comparison(), void_n))
    return out


def is_bone_profile(analysis_profile: str) -> bool:
    """True when the material is bone (BV/TV terminology). Not a Conn.D gate."""
    return str(analysis_profile) in BONE_MATERIAL_PROFILES


def connectivity_enabled(analysis_profile: str) -> bool:
    """BoneJ Conn.D / nested Conn.D. Only trabecular network bone."""
    return str(analysis_profile) in TRABECULAR_PROFILES


def skeleton_enabled(analysis_profile: str) -> bool:
    """Solid-phase Lee skeleton. Disabled on compact-porous bone."""
    return str(analysis_profile) != "bone_compact_porous"


@dataclass
class ThicknessHaloDecision:
    window: HaloWindow
    used_voxels: int
    steps: List[int]
    r99_radius_um: float
    h_physical_available_min_um: float
    h_physical_policy_min_um: float
    required_um: float
    satisfied: bool
    qc_insufficient: bool
    interior_override: bool
    clipped_by_volume: bool
    clipped_to_max: bool
    r99_backend: str = "porespy"
    r99_by_phase: Dict[str, float] = field(default_factory=dict)
    sufficient_by_phase: Dict[str, bool] = field(default_factory=dict)
    convergence_checked: bool = False
    converged_by_phase: Dict[str, bool] = field(default_factory=dict)
    volume_boundary_by_phase: Dict[str, bool] = field(default_factory=dict)
    crop_boundary_by_phase: Dict[str, bool] = field(default_factory=dict)
    crop_contact_stable_by_phase: Dict[str, bool] = field(default_factory=dict)
    crop_contact_unstable_by_phase: Dict[str, bool] = field(default_factory=dict)
    convergence_mode: str = "porespy_radius"
    convergence_atol_um: float = float("nan")
    convergence_rtol: float = float("nan")
    bonej_thickness_cache: Optional[Dict[str, Any]] = None

    @property
    def h_physical_min_um(self) -> float:
        """Available min physical halo (not the I2 policy ``2*max(spacing)``)."""
        return float(self.h_physical_available_min_um)


def _solid_on_window(
    array: Any,
    window: HaloWindow,
    morph: MorphologyReference,
    *,
    native_hr: bool,
) -> np.ndarray:
    if native_hr:
        block = read_expanded_block(array, window)
    else:
        block = as_float01(array[window.slicer])
    return solid_mask(block, morph)


def _phase_sufficient(r99_um: float, h_phys_um: float) -> bool:
    if not np.isfinite(r99_um):
        return True
    if not np.isfinite(h_phys_um):
        return True
    return bool(h_phys_um + 1e-12 >= 2.0 * float(r99_um))


def _max_finite_r99(r99_by_phase: Mapping[str, float]) -> float:
    finite = [float(v) for v in r99_by_phase.values() if np.isfinite(v)]
    return float(max(finite)) if finite else float("nan")


def _r99_from_diameter_samples(
    diameter_um: np.ndarray,
    phase_mask: np.ndarray,
    core: Tuple[slice, slice, slice],
    percentile: float,
) -> float:
    samples = nonzero_core_samples(diameter_um, phase_mask, core)
    return _r99_from_samples(samples, percentile)


def _r99_from_samples(samples: np.ndarray, percentile: float) -> float:
    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, float(percentile)) / 2.0)


def _empty_phase_samples() -> Dict[str, np.ndarray]:
    empty = np.zeros((0,), dtype=np.float64)
    return {key: empty.copy() for key in THICKNESS_R99_PHASES}


def _window_grows(current: HaloWindow, nxt: HaloWindow) -> bool:
    return current.start_zyx != nxt.start_zyx or current.end_zyx != nxt.end_zyx


def _window_is_full_volume(window: HaloWindow, vol_shape: Sequence[int]) -> bool:
    d, h, w = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
    z0, y0, x0 = window.start_zyx
    z1, y1, x1 = window.end_zyx
    return z0 == 0 and y0 == 0 and x0 == 0 and z1 == d and y1 == h and x1 == w


def _phase_touches_flags(phase_mask: np.ndarray, flags: CropBoundaryFlags) -> bool:
    """True if this phase has voxels on any flagged window face."""
    m = np.asarray(phase_mask, dtype=bool)
    if m.ndim != 3 or m.size == 0 or not bool(np.any(m)) or not flags.any():
        return False
    if flags.neg_z and bool(np.any(m[0])):
        return True
    if flags.pos_z and bool(np.any(m[-1])):
        return True
    if flags.neg_y and bool(np.any(m[:, 0, :])):
        return True
    if flags.pos_y and bool(np.any(m[:, -1, :])):
        return True
    if flags.neg_x and bool(np.any(m[:, :, 0])):
        return True
    if flags.pos_x and bool(np.any(m[:, :, -1])):
        return True
    return False


def _phase_touches_volume_face(
    phase_mask: np.ndarray,
    window: HaloWindow,
    vol_shape: Sequence[int],
) -> bool:
    """True if this phase has voxels on a window face that is a true volume face."""
    return _phase_touches_flags(
        phase_mask, CropBoundaryFlags.volume_from_window(window, vol_shape)
    )


def _phase_touches_artificial_crop_face(
    phase_mask: np.ndarray,
    window: HaloWindow,
    vol_shape: Sequence[int],
) -> bool:
    """True if this phase meets an artificial crop (data exists beyond that face)."""
    return _phase_touches_flags(
        phase_mask, CropBoundaryFlags.from_window(window, vol_shape)
    )


def _as_int_radius(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    return np.rint(x).astype(np.int64)


def _phase_core_converged(
    prev: np.ndarray,
    current: np.ndarray,
    *,
    mode: str = "porespy_radius",
    atol_um: float = 0.0,
    rtol: float = 0.0,
) -> bool:
    """PoreSpy: exact integer radius samples. BoneJ: frozen diameter |Δ| ≤ max(atol, rtol|D|)."""
    if mode == "porespy_radius":
        a = _as_int_radius(prev)
        b = _as_int_radius(current)
        if a.size == 0 and b.size == 0:
            return True
        if a.size != b.size:
            return False
        return bool(np.array_equal(np.sort(a), np.sort(b)))
    a = np.asarray(prev, dtype=np.float64).ravel()
    b = np.asarray(current, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 and b.size == 0:
        return True
    if a.size != b.size:
        return False
    aa = np.sort(a)
    bb = np.sort(b)
    tol = np.maximum(float(atol_um), float(rtol) * np.abs(bb))
    return bool(np.all(np.abs(aa - bb) <= tol))


def _r99_radius_um_solid(
    hr_solid_native: np.ndarray,
    core_native: Tuple[slice, slice, slice],
    spacing_um: Sequence[float],
    *,
    method: str,
    r99_percentile: float = R99_PERCENTILE,
    analysis_profile: str = "porous_tubular",
    defaults: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, Dict[str, Any], np.ndarray, Tuple[slice, slice, slice]]:
    iso_mask, iso, zf = resample_binary_nn(hr_solid_native, spacing_um)
    core_iso = map_core_slices(core_native, zf, iso_mask.shape)
    rec = resampling_record(
        spacing_um,
        applied=needs_isotropic_resample(spacing_um),
        zoom=zf,
        native_shape=hr_solid_native.shape,
        iso_shape=iso_mask.shape,
    )
    rec["r99_percentile"] = float(r99_percentile)
    if local_thickness_backend(analysis_profile, defaults) == "bonej":
        from eval_object.bonej import BoneJUnavailable, bonej_is_available, bonej_thickness_maps

        if not bonej_is_available(defaults):
            raise EvaluationError(
                "bonej_r99_failed: BoneJ is required for R99 when "
                "local_thickness_backend is bonej (no PoreSpy fallback)"
            )
        try:
            th, _sp = bonej_thickness_maps(iso_mask, iso, defaults)
            r99 = _r99_from_diameter_samples(th, iso_mask, core_iso, r99_percentile)
            rec["r99_backend"] = "bonej"
            rec["r99_source"] = "BoneJ Tb.Th diameter / 2"
            return r99, rec, iso_mask, core_iso
        except BoneJUnavailable as exc:
            raise EvaluationError(f"bonej_r99_failed: {exc}") from exc
        except EvaluationError as exc:
            raise EvaluationError(f"bonej_r99_failed: {exc}") from exc
        except Exception as exc:
            raise EvaluationError(f"bonej_r99_failed: {exc}") from exc
    radius = porespy_local_radius(iso_mask, method=method)
    diam = radius_to_diameter_um(radius, iso)
    r99 = _r99_from_diameter_samples(diam, iso_mask, core_iso, r99_percentile)
    rec["r99_backend"] = "porespy"
    rec["r99_source"] = "PoreSpy radius→diameter / 2"
    return r99, rec, iso_mask, core_iso


def _core_samples_and_r99(
    diameter_um: np.ndarray,
    phase_mask: np.ndarray,
    core: Tuple[slice, slice, slice],
    percentile: float,
) -> Tuple[np.ndarray, float]:
    samples = nonzero_core_samples(diameter_um, phase_mask, core)
    return samples, _r99_from_samples(samples, percentile)


def _core_radius_samples(
    radius_voxels: np.ndarray,
    phase_mask: np.ndarray,
    core: Tuple[slice, slice, slice],
) -> np.ndarray:
    return nonzero_core_samples(radius_voxels, phase_mask, core)


def _r99_four_phases(
    hr_solid_native: np.ndarray,
    sr_solid_native: np.ndarray,
    core_native: Tuple[slice, slice, slice],
    spacing_um: Sequence[float],
    *,
    method: str,
    r99_percentile: float,
    analysis_profile: str,
    defaults: Optional[Mapping[str, Any]],
    native_origin_zyx: Sequence[int] = (0, 0, 0),
) -> Tuple[Dict[str, float], Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """R99 radius (µm), core diameter samples, and PoreSpy radius samples.

    BoneJ also returns a fifth mapping of thickness maps for the primary table.
    """
    origin = tuple(int(x) for x in native_origin_zyx)
    iso_hr, iso, zf = resample_binary_nn(
        hr_solid_native, spacing_um, native_origin_zyx=origin
    )
    iso_sr, _, _ = resample_binary_nn(
        sr_solid_native, spacing_um, native_origin_zyx=origin
    )
    core_iso = map_core_slices(
        core_native, zf, iso_hr.shape, native_origin_zyx=origin
    )
    rec = resampling_record(
        spacing_um,
        applied=needs_isotropic_resample(spacing_um),
        zoom=zf,
        native_shape=hr_solid_native.shape,
        iso_shape=iso_hr.shape,
        native_origin_zyx=origin,
    )
    rec["r99_percentile"] = float(r99_percentile)
    r99 = {key: float("nan") for key in THICKNESS_R99_PHASES}
    samples = _empty_phase_samples()
    radius_samples = _empty_phase_samples()
    identical = np.array_equal(iso_hr, iso_sr)
    if local_thickness_backend(analysis_profile, defaults) == "bonej":
        from eval_object.bonej import BoneJUnavailable, bonej_is_available, bonej_thickness_maps

        if not bonej_is_available(defaults):
            raise EvaluationError(
                "bonej_r99_failed: BoneJ is required for R99 when "
                "local_thickness_backend is bonej (no PoreSpy fallback)"
            )
        try:
            th_hr, sp_hr = bonej_thickness_maps(iso_hr, iso, defaults)
            if identical:
                th_sr, sp_sr = th_hr, sp_hr
            else:
                th_sr, sp_sr = bonej_thickness_maps(iso_sr, iso, defaults)
            samples["hr_solid"], r99["hr_solid"] = _core_samples_and_r99(
                th_hr, iso_hr, core_iso, r99_percentile
            )
            samples["hr_void"], r99["hr_void"] = _core_samples_and_r99(
                sp_hr, np.logical_not(iso_hr), core_iso, r99_percentile
            )
            samples["sr_solid"], r99["sr_solid"] = _core_samples_and_r99(
                th_sr, iso_sr, core_iso, r99_percentile
            )
            samples["sr_void"], r99["sr_void"] = _core_samples_and_r99(
                sp_sr, np.logical_not(iso_sr), core_iso, r99_percentile
            )
            rec["r99_backend"] = "bonej"
            rec["r99_source"] = "BoneJ Tb.Th/Tb.Sp diameter / 2; max of HR/SR solid/void"
            rec["r99_by_phase"] = dict(r99)
            maps = {
                "th_hr": th_hr,
                "sp_hr": sp_hr,
                "th_sr": th_sr,
                "sp_sr": sp_sr,
                "iso_hr": iso_hr,
                "iso_sr": iso_sr,
            }
            return r99, rec, samples, radius_samples, maps
        except BoneJUnavailable as exc:
            raise EvaluationError(f"bonej_r99_failed: {exc}") from exc
        except EvaluationError as exc:
            raise EvaluationError(f"bonej_r99_failed: {exc}") from exc
        except Exception as exc:
            raise EvaluationError(f"bonej_r99_failed: {exc}") from exc
    pairs = (
        ("hr_solid", iso_hr),
        ("hr_void", np.logical_not(iso_hr)),
        ("sr_solid", iso_sr),
        ("sr_void", np.logical_not(iso_sr)),
    )
    for key, mask in pairs:
        if identical and key.startswith("sr_"):
            src = "hr_" + key[3:]
            r99[key] = r99[src]
            samples[key] = np.asarray(samples[src], dtype=np.float64).copy()
            radius_samples[key] = np.asarray(radius_samples[src], dtype=np.float64).copy()
            continue
        radius = porespy_local_radius(mask, method=method)
        diam = radius_to_diameter_um(radius, iso)
        samples[key], r99[key] = _core_samples_and_r99(diam, mask, core_iso, r99_percentile)
        radius_samples[key] = _core_radius_samples(radius, mask, core_iso)
    rec["r99_backend"] = "porespy"
    rec["r99_source"] = "PoreSpy radius→diameter / 2; max of HR/SR solid/void"
    rec["r99_by_phase"] = dict(r99)
    return r99, rec, samples, radius_samples


def _unpack_four_phase_r99(
    result: Tuple[Any, ...],
    s_iso: float,
) -> Tuple[
    Dict[str, float],
    Dict[str, Any],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Optional[Dict[str, Any]],
]:
    r99, rec = result[0], result[1]
    samples = _empty_phase_samples()
    radius = _empty_phase_samples()
    if len(result) >= 3 and isinstance(result[2], Mapping):
        for key in THICKNESS_R99_PHASES:
            if key in result[2]:
                samples[key] = np.asarray(result[2][key], dtype=np.float64).ravel()
    if len(result) >= 4 and isinstance(result[3], Mapping):
        for key in THICKNESS_R99_PHASES:
            if key in result[3]:
                radius[key] = np.asarray(result[3][key], dtype=np.float64).ravel()
    scale = 2.0 * float(s_iso) if float(s_iso) > 0.0 else 2.0
    for key in THICKNESS_R99_PHASES:
        if radius[key].size == 0 and samples[key].size:
            radius[key] = np.asarray(samples[key], dtype=np.float64) / scale
    maps: Optional[Dict[str, Any]] = None
    if len(result) >= 5 and isinstance(result[4], Mapping) and "th_hr" in result[4]:
        maps = dict(result[4])
    return r99, rec, samples, radius, maps


def expand_thickness_halo(
    roi: RoiBox,
    vol_shape: Sequence[int],
    spacing_um: Sequence[float],
    hr_array: Any,
    sr_array: Any,
    morph: MorphologyReference,
    defaults: Mapping[str, Any],
    *,
    method: str = PORESPY_METHOD,
    r99_percentile: float = R99_PERCENTILE,
    analysis_profile: str = "porous_tubular",
) -> Tuple[ThicknessHaloDecision, Dict[str, Any]]:
    """Thickness halo: I2 size, then double toward YAML ``halo.thickness_max_voxels``.

    Probe-gun: measure at the initial halo first. Grow vs skip is **per-phase**,
    not ``2 max(R99)`` alone. A phase with ``2 R99 > cap * s_iso`` is hopeless
    (NaN; never drives a window past the YAML cap). If **any** phase has
    ``init * s_iso < 2 R99 ≤ cap * s_iso``, grow to ``thickness_max`` and keep
    that phase if it converges / is enclosed at the cap. If every remaining
    phase already fits in the initial halo **or** already exceeds the cap,
    skip the next doubling (no 256³). BoneJ still runs Th+Sp together once
    per window; accepted maps are reused for the table.

    R99 is a grow heuristic only. A halo is accepted early only when **every
    non-hopeless** phase has a matching core sample vector **and** does not
    meet an artificial crop face. PoreSpy compares exact integer radii; BoneJ
    compares diameters with frozen atol/rtol.

    At the YAML max-voxel cap, a phase whose full core sample vector has
    converged is **accepted even if it still percolates through the artificial
    crop** (recorded as ``qc_thickness_crop_contact_stable``, warn). Unconverged
    samples at the cap, or a true-volume-face phase without a stability proof,
    are NaN. ``h_physical`` ignores true FOV faces.
    """
    from eval_object.config import (
        r99_percentile as _r99_from_defaults,
        thickness_convergence_bonej_atol_um,
        thickness_convergence_bonej_rtol,
    )

    req = halo_voxel_request(spacing_um, defaults, cap="thickness")
    pol = halo_policy(defaults)
    pct = float(_r99_from_defaults(defaults)) if defaults is not None else float(r99_percentile)
    h = int(req["used_voxels"])
    max_v = int(pol["thickness_max_voxels"])
    policy_min = float(req["h_physical_min_um"])
    s_iso = s_iso_um(spacing_um)
    cap_phys = float(max_v) * float(s_iso)
    atol_um = thickness_convergence_bonej_atol_um(defaults)
    rtol = thickness_convergence_bonej_rtol(defaults)
    steps: List[int] = []
    resample_rec: Dict[str, Any] = {}
    prev: Optional[Dict[str, Any]] = None

    def _two_r(step: Mapping[str, Any], key: str) -> float:
        r = step["r99_map"][key]
        if not np.isfinite(r):
            return float("nan")
        return 2.0 * float(r)

    def _phase_exceeds_cap(step: Mapping[str, Any], key: str) -> bool:
        d = _two_r(step, key)
        return bool(np.isfinite(d) and d > cap_phys + 1e-12)

    def _phase_fits_halo(step: Mapping[str, Any], key: str, halo_phys: float) -> bool:
        d = _two_r(step, key)
        return bool(np.isfinite(d) and d <= float(halo_phys) + 1e-12)

    def _any_benefits_from_cap(step: Mapping[str, Any], halo_phys: float) -> bool:
        for key in THICKNESS_R99_PHASES:
            d = _two_r(step, key)
            if np.isfinite(d) and (float(halo_phys) + 1e-12 < d <= cap_phys + 1e-12):
                return True
        return False

    def _tracked_phases(step: Mapping[str, Any]) -> List[str]:
        return [key for key in THICKNESS_R99_PHASES if not _phase_exceeds_cap(step, key)]

    def _measure(used_voxels: int) -> Dict[str, Any]:
        window = halo_window(roi, vol_shape, used_voxels)
        hr_solid = _solid_on_window(hr_array, window, morph, native_hr=True)
        sr_solid = _solid_on_window(sr_array, window, morph, native_hr=False)
        r99_map, rec, samples, radius, maps = _unpack_four_phase_r99(
            _r99_four_phases(
                hr_solid,
                sr_solid,
                window.core_in_expanded,
                spacing_um,
                method=method,
                r99_percentile=pct,
                analysis_profile=analysis_profile,
                defaults=defaults,
                native_origin_zyx=window.start_zyx,
            ),
            s_iso,
        )
        h_phys = physical_halo_artificial_min_um(window, spacing_um, vol_shape)
        r99_ok = {key: _phase_sufficient(r99_map[key], h_phys) for key in THICKNESS_R99_PHASES}
        r_req = _max_finite_r99(r99_map)
        required = 2.0 * float(r_req) if np.isfinite(r_req) else float("nan")
        hr_void = np.logical_not(hr_solid)
        sr_void = np.logical_not(sr_solid)
        touches_vol = {
            "hr_solid": _phase_touches_volume_face(hr_solid, window, vol_shape),
            "hr_void": _phase_touches_volume_face(hr_void, window, vol_shape),
            "sr_solid": _phase_touches_volume_face(sr_solid, window, vol_shape),
            "sr_void": _phase_touches_volume_face(sr_void, window, vol_shape),
        }
        touches_crop = {
            "hr_solid": _phase_touches_artificial_crop_face(hr_solid, window, vol_shape),
            "hr_void": _phase_touches_artificial_crop_face(hr_void, window, vol_shape),
            "sr_solid": _phase_touches_artificial_crop_face(sr_solid, window, vol_shape),
            "sr_void": _phase_touches_artificial_crop_face(sr_void, window, vol_shape),
        }
        return {
            "used": int(used_voxels),
            "window": window,
            "r99_map": r99_map,
            "rec": rec,
            "samples": samples,
            "radius": radius,
            "r99_ok": r99_ok,
            "r_req": r_req,
            "required": required,
            "h_phys": h_phys,
            "touches": touches_vol,
            "touches_crop": touches_crop,
            "maps": maps,
        }

    def _conv_mode(step: Mapping[str, Any]) -> str:
        backend = str(step["rec"].get("r99_backend") or "porespy")
        return "bonej_diameter" if backend == "bonej" else "porespy_radius"

    def _decision(
        step: Mapping[str, Any],
        suff: Mapping[str, bool],
        *,
        conv: Optional[Mapping[str, bool]] = None,
        checked: bool = False,
        crop_stable: Optional[Mapping[str, bool]] = None,
        crop_unstable: Optional[Mapping[str, bool]] = None,
    ) -> ThicknessHaloDecision:
        r99_map = step["r99_map"]
        r_req = step["r_req"]
        required = step["required"]
        ok = all(bool(suff[key]) for key in THICKNESS_R99_PHASES)
        mode = _conv_mode(step)
        return ThicknessHaloDecision(
            window=step["window"],
            used_voxels=int(step["used"]),
            steps=list(steps),
            r99_radius_um=float(r_req) if np.isfinite(r_req) else float("nan"),
            h_physical_available_min_um=float(step["h_phys"]),
            h_physical_policy_min_um=policy_min,
            required_um=float(required) if np.isfinite(required) else float("nan"),
            satisfied=bool(ok),
            qc_insufficient=not bool(ok),
            interior_override=False,
            clipped_by_volume=bool(step["window"].clipped_by_volume),
            clipped_to_max=bool(req["clipped_to_max"] or int(step["used"]) >= max_v),
            r99_backend=str(step["rec"].get("r99_backend") or "porespy"),
            r99_by_phase={key: float(r99_map[key]) for key in THICKNESS_R99_PHASES},
            sufficient_by_phase={key: bool(suff[key]) for key in THICKNESS_R99_PHASES},
            convergence_checked=bool(checked),
            converged_by_phase={key: bool((conv or {}).get(key, False)) for key in THICKNESS_R99_PHASES},
            volume_boundary_by_phase={
                key: bool((step.get("touches") or {}).get(key, False)) for key in THICKNESS_R99_PHASES
            },
            crop_boundary_by_phase={
                key: bool((step.get("touches_crop") or {}).get(key, False)) for key in THICKNESS_R99_PHASES
            },
            crop_contact_stable_by_phase={
                key: bool((crop_stable or {}).get(key, False)) for key in THICKNESS_R99_PHASES
            },
            crop_contact_unstable_by_phase={
                key: bool((crop_unstable or {}).get(key, False)) for key in THICKNESS_R99_PHASES
            },
            convergence_mode=mode,
            convergence_atol_um=float(atol_um) if mode == "bonej_diameter" else 0.0,
            convergence_rtol=float(rtol) if mode == "bonej_diameter" else 0.0,
            bonej_thickness_cache=step.get("maps"),
        )

    while True:
        used = min(int(h), max_v)
        if not steps or steps[-1] != used:
            steps.append(used)
        cur = _measure(used)
        resample_rec = cur["rec"]
        window = cur["window"]
        mode = _conv_mode(cur)
        conv = {key: False for key in THICKNESS_R99_PHASES}
        if prev is not None:
            for key in THICKNESS_R99_PHASES:
                if mode == "bonej_diameter":
                    left, right = prev["samples"][key], cur["samples"][key]
                else:
                    left, right = prev["radius"][key], cur["radius"][key]
                conv[key] = _phase_core_converged(
                    left,
                    right,
                    mode=mode,
                    atol_um=atol_um,
                    rtol=rtol,
                )
        r_req = cur["r_req"]
        init_phys = float(used) * float(s_iso)
        if prev is None and np.isfinite(r_req) and (2.0 * float(r_req) > cap_phys + 1e-12):
            if not _any_benefits_from_cap(cur, init_phys):
                suff = {
                    key: _phase_fits_halo(cur, key, init_phys)
                    for key in THICKNESS_R99_PHASES
                }
                return _decision(cur, suff, conv=conv, checked=False), resample_rec
        next_h = min(max_v, max(used * 2, used + 1))
        nxt = halo_window(roi, vol_shape, next_h)
        can_grow = next_h > used and _window_grows(window, nxt)

        if can_grow:
            enclosed = {
                key: (not bool(cur["touches_crop"].get(key))) for key in THICKNESS_R99_PHASES
            }
            tracked = _tracked_phases(cur)
            if prev is not None and tracked and all(conv[key] and enclosed[key] for key in tracked):
                if all(prev["r99_ok"][key] for key in tracked):
                    suff = {
                        key: bool(not _phase_exceeds_cap(prev, key) and prev["r99_ok"][key])
                        for key in THICKNESS_R99_PHASES
                    }
                    return _decision(prev, suff, conv=conv, checked=True), prev["rec"]
                if all(cur["r99_ok"][key] for key in tracked):
                    suff = {
                        key: bool(not _phase_exceeds_cap(cur, key) and cur["r99_ok"][key])
                        for key in THICKNESS_R99_PHASES
                    }
                    return _decision(cur, suff, conv=conv, checked=True), resample_rec
            prev = cur
            h = next_h
            continue

        checked = prev is not None
        full_volume = _window_is_full_volume(window, vol_shape)
        artificial_cap = (used >= max_v) and not full_volume
        touches = cur["touches"]
        touches_crop = cur["touches_crop"]
        suff: Dict[str, bool] = {}
        crop_stable: Dict[str, bool] = {key: False for key in THICKNESS_R99_PHASES}
        crop_unstable: Dict[str, bool] = {key: False for key in THICKNESS_R99_PHASES}
        for key in THICKNESS_R99_PHASES:
            if _phase_exceeds_cap(cur, key):
                suff[key] = False
                continue
            conv_ok = bool(checked and conv[key])
            on_crop = bool(touches_crop.get(key))
            on_vol = bool(touches.get(key))
            if conv_ok:
                ok = True
                if artificial_cap and on_crop:
                    crop_stable[key] = True
            elif checked:
                ok = False
                if artificial_cap and on_crop:
                    crop_unstable[key] = True
            elif on_vol:
                ok = False
            else:
                ok = bool(cur["r99_ok"][key]) and not on_crop
            suff[key] = bool(ok)
        return (
            _decision(
                cur,
                suff,
                conv=conv,
                checked=checked,
                crop_stable=crop_stable,
                crop_unstable=crop_unstable,
            ),
            resample_rec,
        )


def _pair_from_comparison(comp: Mapping[str, float], prefix: str) -> Dict[str, float]:
    hr_m = float(comp.get("hr_mean", float("nan")))
    sr_m = float(comp.get("sr_mean", float("nan")))
    signed = sr_m - hr_m if np.isfinite(sr_m) and np.isfinite(hr_m) else float("nan")
    abs_err = abs(signed) if np.isfinite(signed) else float("nan")
    if np.isfinite(hr_m) and abs(hr_m) > 0.0 and np.isfinite(abs_err):
        rel = abs_err / abs(hr_m)
    else:
        rel = float("nan")
    denom = abs(sr_m) + abs(hr_m) if np.isfinite(sr_m) and np.isfinite(hr_m) else 0.0
    srd = float("nan") if denom <= 0.0 else (2.0 * signed / denom)
    return {
        f"{prefix}_hr": hr_m,
        f"{prefix}_sr": sr_m,
        f"{prefix}_signed_error": signed,
        f"{prefix}_absolute_error": abs_err,
        f"{prefix}_relative_absolute_error": float(rel),
        f"{prefix}_symmetric_relative_difference": srd,
        f"{prefix}_w1": float(comp.get("w1_um", float("nan"))),
    }


@dataclass
class LocalDiameterResult:
    roi_id: str
    backend: str
    solid_name: str
    void_name: str
    s_iso_um: float
    halo: ThicknessHaloDecision
    resampling: Dict[str, Any]
    solid: Dict[str, float]
    void: Dict[str, float]
    per_roi: Dict[str, float]
    hr_solid_samples: np.ndarray
    sr_solid_samples: np.ndarray
    hr_void_samples: np.ndarray
    sr_void_samples: np.ndarray
    qc_insufficient: bool
    qc_flags: List[Dict[str, Any]] = field(default_factory=list)
    iso_hr_solid: Optional[np.ndarray] = None
    iso_sr_solid: Optional[np.ndarray] = None
    iso_core: Optional[Tuple[slice, slice, slice]] = None
    native_hr_solid: Optional[np.ndarray] = None
    native_sr_solid: Optional[np.ndarray] = None
    hr_solid_map: Optional[np.ndarray] = None
    sr_solid_map: Optional[np.ndarray] = None
    hr_void_map: Optional[np.ndarray] = None
    sr_void_map: Optional[np.ndarray] = None


def _empty_result(
    roi_id: str,
    profile: str,
    halo: ThicknessHaloDecision,
    resampling: Dict[str, Any],
    *,
    backend: str,
    qc_insufficient: bool,
    message: str,
    iso_hr_solid: Optional[np.ndarray] = None,
    iso_sr_solid: Optional[np.ndarray] = None,
    iso_core: Optional[Tuple[slice, slice, slice]] = None,
    native_hr_solid: Optional[np.ndarray] = None,
    native_sr_solid: Optional[np.ndarray] = None,
) -> LocalDiameterResult:
    solid_n, void_n = morphology_phase_names(profile)
    nan_s = nan_phase_comparison()
    nan_v = nan_phase_comparison()
    flags = [
        {
            "scope": "roi",
            "roi_id": roi_id,
            "flag": "halo_r99_insufficient" if qc_insufficient else "local_thickness_failed",
            "severity": "metric_fail" if qc_insufficient else "fail",
            "message": message,
        }
    ]
    if qc_insufficient:
        flags.append(
            {
                "scope": "roi",
                "roi_id": roi_id,
                "flag": "qc_thickness_halo_insufficient",
                "severity": "metric_fail",
                "message": message,
            }
        )
    per = {}
    per.update(_pair_from_comparison(nan_s, solid_n))
    per.update(_pair_from_comparison(nan_v, void_n))
    empty = np.zeros((0,), dtype=np.float64)
    return LocalDiameterResult(
        roi_id=roi_id,
        backend=backend,
        solid_name=solid_n,
        void_name=void_n,
        s_iso_um=float(resampling.get("s_iso_um", float("nan"))),
        halo=halo,
        resampling=resampling,
        solid=nan_s,
        void=nan_v,
        per_roi=per,
        hr_solid_samples=empty,
        sr_solid_samples=empty,
        hr_void_samples=empty,
        sr_void_samples=empty,
        qc_insufficient=qc_insufficient,
        qc_flags=flags,
        iso_hr_solid=iso_hr_solid,
        iso_sr_solid=iso_sr_solid,
        iso_core=iso_core,
        native_hr_solid=native_hr_solid,
        native_sr_solid=native_sr_solid,
    )


def _thickness_qc_flags(roi_id: str, halo: ThicknessHaloDecision) -> List[Dict[str, Any]]:
    flags: List[Dict[str, Any]] = []
    suff = halo.sufficient_by_phase or {}
    boundary = halo.volume_boundary_by_phase or {}
    if halo.qc_insufficient:
        bad = [k for k, ok in suff.items() if not ok]
        h_txt = (
            "unrestricted"
            if not np.isfinite(halo.h_physical_available_min_um)
            else f"{halo.h_physical_available_min_um:.4g} µm"
        )
        msg = (
            f"thickness halo insufficient for {bad or ['R99']}: "
            f"h_physical={h_txt} "
            f"vs 2*R_req={halo.required_um:.4g} µm "
            f"(per-phase NaN; volume boundary, failed sample convergence, or YAML max halo cap)"
        )
        common = {
            "scope": "roi",
            "roi_id": roi_id,
            "severity": "metric_fail",
            "message": msg,
        }
        flags.extend(
            [
                {**common, "flag": "halo_r99_insufficient"},
                {**common, "flag": "qc_thickness_halo_insufficient"},
            ]
        )
        for key in THICKNESS_R99_PHASES:
            if boundary.get(key) and not suff.get(key, True):
                flags.append(
                    {
                        "scope": "roi",
                        "roi_id": roi_id,
                        "severity": "metric_fail",
                        "flag": f"qc_thickness_volume_boundary_{key}",
                        "message": (
                            f"{key} meets a true volume face and is not proven sufficient "
                            "(FOV may truncate this phase)"
                        ),
                    }
                )
            if (halo.crop_contact_unstable_by_phase or {}).get(key):
                flags.append(
                    {
                        "scope": "roi",
                        "roi_id": roi_id,
                        "severity": "metric_fail",
                        "flag": f"qc_thickness_crop_contact_unstable_{key}",
                        "message": (
                            f"{key} still meets an artificial {halo.used_voxels}-voxel crop face and the core "
                            "sample vector did not converge"
                        ),
                    }
                )
    for key in THICKNESS_R99_PHASES:
        if (halo.crop_contact_stable_by_phase or {}).get(key):
            flags.append(
                {
                    "scope": "roi",
                    "roi_id": roi_id,
                    "severity": "warn",
                    "flag": f"qc_thickness_crop_contact_stable_{key}",
                    "message": (
                        f"{key} still percolates through the artificial {halo.used_voxels}-voxel crop face, "
                        "but the core sample vector converged (accepted)"
                    ),
                }
            )
    return flags


def _mask_phase_samples(
    hr_samples: np.ndarray,
    sr_samples: np.ndarray,
    hr_ok: bool,
    sr_ok: bool,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    empty = np.zeros((0,), dtype=np.float64)
    hr_s = hr_samples if hr_ok else empty
    sr_s = sr_samples if sr_ok else empty
    return compare_phase_samples(hr_s, sr_s), hr_s, sr_s


def evaluate_local_diameter_porespy(
    *,
    roi: RoiBox,
    hr_solid_native: np.ndarray,
    sr_solid_native: np.ndarray,
    spacing_um: Sequence[float],
    halo: ThicknessHaloDecision,
    analysis_profile: str,
    method: str = PORESPY_METHOD,
) -> LocalDiameterResult:
    """Solid/void local diameters on the thickness halo (PoreSpy imj, core summaries)."""
    solid_n, void_n = morphology_phase_names(analysis_profile)
    origin = halo.window.start_zyx
    iso_hr, iso, zf = resample_binary_nn(
        hr_solid_native, spacing_um, native_origin_zyx=origin
    )
    iso_sr, _, _ = resample_binary_nn(
        sr_solid_native, spacing_um, native_origin_zyx=origin
    )
    applied = needs_isotropic_resample(spacing_um)
    rec = resampling_record(
        spacing_um,
        applied=applied,
        zoom=zf,
        native_shape=hr_solid_native.shape,
        iso_shape=iso_hr.shape,
        native_origin_zyx=origin,
    )
    rec["porespy_method"] = method
    rec["porespy_output"] = "radius_voxels"
    rec["diameter_conversion"] = "2 * R * s_iso"
    core_iso = map_core_slices(
        halo.window.core_in_expanded, zf, iso_hr.shape, native_origin_zyx=origin
    )
    hr_void = np.logical_not(iso_hr)
    sr_void = np.logical_not(iso_sr)
    identical = np.array_equal(iso_hr, iso_sr)
    hr_d_solid = radius_to_diameter_um(porespy_local_radius(iso_hr, method=method), iso)
    sr_d_solid = hr_d_solid if identical else radius_to_diameter_um(
        porespy_local_radius(iso_sr, method=method), iso
    )
    hr_d_void = radius_to_diameter_um(porespy_local_radius(hr_void, method=method), iso)
    sr_d_void = hr_d_void if identical else radius_to_diameter_um(
        porespy_local_radius(sr_void, method=method), iso
    )
    hr_ss = nonzero_core_samples(hr_d_solid, iso_hr, core_iso)
    sr_ss = nonzero_core_samples(sr_d_solid, iso_sr, core_iso)
    hr_vs = nonzero_core_samples(hr_d_void, hr_void, core_iso)
    sr_vs = nonzero_core_samples(sr_d_void, sr_void, core_iso)
    suf = halo.sufficient_by_phase or {}
    solid, hr_ss, sr_ss = _mask_phase_samples(
        hr_ss, sr_ss, suf.get("hr_solid", True), suf.get("sr_solid", True)
    )
    void, hr_vs, sr_vs = _mask_phase_samples(
        hr_vs, sr_vs, suf.get("hr_void", True), suf.get("sr_void", True)
    )
    per = {}
    per.update(_pair_from_comparison(solid, solid_n))
    per.update(_pair_from_comparison(void, void_n))
    flags = _thickness_qc_flags(roi.id, halo)
    return LocalDiameterResult(
        roi_id=roi.id,
        backend="porespy",
        solid_name=solid_n,
        void_name=void_n,
        s_iso_um=iso,
        halo=halo,
        resampling=rec,
        solid=solid,
        void=void,
        per_roi=per,
        hr_solid_samples=hr_ss,
        sr_solid_samples=sr_ss,
        hr_void_samples=hr_vs,
        sr_void_samples=sr_vs,
        qc_insufficient=bool(halo.qc_insufficient),
        qc_flags=flags,
        iso_hr_solid=iso_hr,
        iso_sr_solid=iso_sr,
        iso_core=core_iso,
        native_hr_solid=np.asarray(hr_solid_native, dtype=bool),
        native_sr_solid=np.asarray(sr_solid_native, dtype=bool),
        hr_solid_map=hr_d_solid,
        sr_solid_map=sr_d_solid,
        hr_void_map=hr_d_void,
        sr_void_map=sr_d_void,
    )


def _reusable_bonej_maps(
    cache: Optional[Mapping[str, Any]],
    iso_hr: np.ndarray,
    iso_sr: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return cached Tb.Th/Tb.Sp maps when they match the resampled iso masks."""
    if not cache:
        return None
    need = ("th_hr", "sp_hr", "th_sr", "sp_sr", "iso_hr", "iso_sr")
    if any(key not in cache for key in need):
        return None
    cached_hr = np.asarray(cache["iso_hr"], dtype=bool)
    cached_sr = np.asarray(cache["iso_sr"], dtype=bool)
    if cached_hr.shape != iso_hr.shape or cached_sr.shape != iso_sr.shape:
        return None
    if not np.array_equal(cached_hr, iso_hr) or not np.array_equal(cached_sr, iso_sr):
        return None
    return (
        np.asarray(cache["th_hr"], dtype=np.float64),
        np.asarray(cache["sp_hr"], dtype=np.float64),
        np.asarray(cache["th_sr"], dtype=np.float64),
        np.asarray(cache["sp_sr"], dtype=np.float64),
    )


def evaluate_local_diameter_bonej(
    *,
    roi: RoiBox,
    hr_solid_native: np.ndarray,
    sr_solid_native: np.ndarray,
    spacing_um: Sequence[float],
    halo: ThicknessHaloDecision,
    defaults: Mapping[str, Any],
    analysis_profile: str,
    precomputed: Optional[Mapping[str, Any]] = None,
) -> LocalDiameterResult:
    """BoneJ local-thickness diameter maps (µm). Do not multiply by two.

    Column names follow ``analysis_profile`` (``tb_th``/``tb_sp`` on bone;
    ``solid_local_diameter``/``void_local_diameter`` otherwise).

    When ``precomputed`` (or ``halo.bonej_thickness_cache``) matches the
    resampled iso masks, Fiji is not run again — R99 already produced the maps.
    """
    from eval_object.bonej import BoneJUnavailable, bonej_is_available, bonej_thickness_maps

    solid_n, void_n = morphology_phase_names(analysis_profile)
    origin = halo.window.start_zyx
    iso_hr, iso, zf = resample_binary_nn(
        hr_solid_native, spacing_um, native_origin_zyx=origin
    )
    iso_sr, _, _ = resample_binary_nn(
        sr_solid_native, spacing_um, native_origin_zyx=origin
    )
    rec = resampling_record(
        spacing_um,
        applied=needs_isotropic_resample(spacing_um),
        zoom=zf,
        native_shape=hr_solid_native.shape,
        iso_shape=iso_hr.shape,
        native_origin_zyx=origin,
    )
    rec["backend"] = "bonej"
    rec["diameter_conversion"] = "none_maps_are_diameters_um"
    rec["bonej_maps_reused_from_r99"] = False
    core_iso = map_core_slices(
        halo.window.core_in_expanded, zf, iso_hr.shape, native_origin_zyx=origin
    )
    if not bonej_is_available(defaults):
        res = _empty_result(
            roi.id,
            analysis_profile,
            halo,
            rec,
            backend="bonej",
            qc_insufficient=False,
            message="Fiji/BoneJ unavailable for mandatory local thickness",
        )
        res.qc_flags[0]["flag"] = "bonej_unavailable"
        return res
    cache = precomputed if precomputed is not None else halo.bonej_thickness_cache
    reused = _reusable_bonej_maps(cache, iso_hr, iso_sr)
    try:
        if reused is not None:
            th_hr, sp_hr, th_sr, sp_sr = reused
            rec["bonej_maps_reused_from_r99"] = True
        else:
            th_hr, sp_hr = bonej_thickness_maps(iso_hr, iso, defaults)
            if np.array_equal(iso_hr, iso_sr):
                th_sr, sp_sr = th_hr, sp_hr
            else:
                th_sr, sp_sr = bonej_thickness_maps(iso_sr, iso, defaults)
    except (BoneJUnavailable, EvaluationError) as exc:
        res = _empty_result(
            roi.id,
            analysis_profile,
            halo,
            rec,
            backend="bonej",
            qc_insufficient=False,
            message=str(exc),
        )
        res.qc_flags[0]["flag"] = "bonej_subprocess_failed"
        return res
    hr_ss = nonzero_core_samples(th_hr, iso_hr, core_iso)
    sr_ss = nonzero_core_samples(th_sr, iso_sr, core_iso)
    hr_vs = nonzero_core_samples(sp_hr, np.logical_not(iso_hr), core_iso)
    sr_vs = nonzero_core_samples(sp_sr, np.logical_not(iso_sr), core_iso)
    suf = halo.sufficient_by_phase or {}
    solid, hr_ss, sr_ss = _mask_phase_samples(
        hr_ss, sr_ss, suf.get("hr_solid", True), suf.get("sr_solid", True)
    )
    void, hr_vs, sr_vs = _mask_phase_samples(
        hr_vs, sr_vs, suf.get("hr_void", True), suf.get("sr_void", True)
    )
    per = {}
    per.update(_pair_from_comparison(solid, solid_n))
    per.update(_pair_from_comparison(void, void_n))
    flags = _thickness_qc_flags(roi.id, halo)
    return LocalDiameterResult(
        roi_id=roi.id,
        backend="bonej",
        solid_name=solid_n,
        void_name=void_n,
        s_iso_um=iso,
        halo=halo,
        resampling=rec,
        solid=solid,
        void=void,
        per_roi=per,
        hr_solid_samples=hr_ss,
        sr_solid_samples=sr_ss,
        hr_void_samples=hr_vs,
        sr_void_samples=sr_vs,
        qc_insufficient=bool(halo.qc_insufficient),
        qc_flags=flags,
        iso_hr_solid=iso_hr,
        iso_sr_solid=iso_sr,
        iso_core=core_iso,
        native_hr_solid=np.asarray(hr_solid_native, dtype=bool),
        native_sr_solid=np.asarray(sr_solid_native, dtype=bool),
        hr_solid_map=th_hr,
        sr_solid_map=th_sr,
        hr_void_map=sp_hr,
        sr_void_map=sp_sr,
    )


def stats_csv_row(
    roi_id: str,
    phase: str,
    name: str,
    comp: Mapping[str, float],
    *,
    backend: str,
    qc_halo: bool,
) -> Dict[str, Any]:
    row = {
        "roi_id": roi_id,
        "phase": phase,
        "name": name,
        "backend": backend,
        "qc_halo_insufficient": bool(qc_halo),
    }
    row.update(comp)
    return row


def histogram_with_under_over(
    samples: np.ndarray,
    edges: np.ndarray,
) -> Dict[str, np.ndarray]:
    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x[np.isfinite(x) & (x > 0.0)]
    counts, _ = np.histogram(x, bins=edges)
    under = int(np.count_nonzero(x < float(edges[0])))
    over = int(np.count_nonzero(x > float(edges[-1])))
    return {
        "counts": counts.astype(np.int64),
        "n_underflow": np.int64(under),
        "n_overflow": np.int64(over),
        "n_samples": np.int64(x.size),
    }
