"""Tolerance-aware unsupported and missing volume rates (§16) on the core ROI."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from eval_object.surface import TOLERANCE_FACTORS, TOLERANCE_TAGS, delta_0_um


def _core_view(mask: np.ndarray, core_slices: Tuple[slice, slice, slice]) -> np.ndarray:
    return np.asarray(mask, dtype=bool)[core_slices]


def _edt_to_solid(solid_halo: np.ndarray, spacing_um: Sequence[float]) -> np.ndarray:
    """Physical EDT of the void: distance to nearest solid, in µm.

    ``distance_transform_edt`` of an all-void array is not inf, so empty solid
    is handled explicitly.
    """
    solid = np.asarray(solid_halo, dtype=bool)
    if not solid.any():
        return np.full(solid.shape, np.inf, dtype=np.float64)
    void = np.logical_not(solid)
    return np.asarray(
        distance_transform_edt(void, sampling=tuple(float(s) for s in spacing_um)),
        dtype=np.float64,
    )


def volume_disagreement_rates(
    hr_halo: np.ndarray,
    sr_halo: np.ndarray,
    *,
    core_slices: Tuple[slice, slice, slice],
    spacing_um: Sequence[float],
    epsilon_registration: Optional[float] = None,
) -> Dict[str, Any]:
    """Unsupported / missing rates at 0.5×, 1.0×, 2.0× ``delta_0``.

    EDT is computed on the halo; rates are restricted to core voxels.
    Empty denominator → NaN.
    """
    delta_0 = delta_0_um(spacing_um, epsilon_registration)
    hr_c = _core_view(hr_halo, core_slices)
    sr_c = _core_view(sr_halo, core_slices)
    n_hr = int(np.count_nonzero(hr_c))
    n_sr = int(np.count_nonzero(sr_c))
    d_hr = _edt_to_solid(hr_halo, spacing_um)[core_slices]
    d_sr = _edt_to_solid(sr_halo, spacing_um)[core_slices]

    out: Dict[str, Any] = {
        "delta_0_um": float(delta_0),
        "qc_empty_sr_volume": bool(n_sr == 0),
        "qc_empty_hr_volume": bool(n_hr == 0),
    }
    for factor, tag in zip(TOLERANCE_FACTORS, TOLERANCE_TAGS):
        delta = float(factor) * float(delta_0)
        if n_sr == 0:
            unsupported = float("nan")
        else:
            unsupported = float(np.count_nonzero(sr_c & (d_hr > delta)) / float(n_sr))
        if n_hr == 0:
            missing = float("nan")
        else:
            missing = float(np.count_nonzero(hr_c & (d_sr > delta)) / float(n_hr))
        out[f"hr_unsupported_sr_volume_rate_{tag}"] = unsupported
        out[f"hr_missing_volume_rate_{tag}"] = missing
        out[f"volume_rate_tolerance_{tag}_um"] = delta
    out["hr_unsupported_sr_volume_rate"] = out["hr_unsupported_sr_volume_rate_1p0"]
    out["hr_missing_volume_rate"] = out["hr_missing_volume_rate_1p0"]
    return out


def disagreement_nan_row(epsilon_registration: Optional[float] = None) -> Dict[str, Any]:
    nan = float("nan")
    out: Dict[str, Any] = {
        "delta_0_um": nan,
        "qc_empty_sr_volume": False,
        "qc_empty_hr_volume": True,
    }
    for tag in TOLERANCE_TAGS:
        out[f"hr_unsupported_sr_volume_rate_{tag}"] = nan
        out[f"hr_missing_volume_rate_{tag}"] = nan
        out[f"volume_rate_tolerance_{tag}_um"] = nan
    out["hr_unsupported_sr_volume_rate"] = nan
    out["hr_missing_volume_rate"] = nan
    return out
