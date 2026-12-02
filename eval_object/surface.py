# Border distance transforms and surfel areas are adapted from
# google-deepmind/surface-distance (Apache-2.0).
# Copyright 2018 Google Inc. All Rights Reserved.
# The PIN authors modified these calculations to filter surfaces by halo and core.

"""Halo-aware surface fidelity using DeepMind ``surface-distance``.

Surfaces and distance maps are computed with the library's neighbour-code
tables, correlation kernel, and border EDT. Source surfels are kept when
their centers lie in the core ROI; nearest target surfaces may lie anywhere
in the halo. Surfels created only by an outer halo crop (data exists beyond
the crop) are dropped. When the core is the full domain and both objects are
interior, the adapter matches unmodified ``compute_surface_distances``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from eval_object.errors import EvaluationError
from eval_object.io import HaloWindow

try:
    from surface_distance import (
        compute_average_surface_distance,
        compute_robust_hausdorff,
        compute_surface_dice_at_tolerance,
        compute_surface_distances,
        compute_surface_overlap_at_tolerance,
    )
    from surface_distance import metrics as sd_metrics
    from surface_distance.lookup_tables import (
        ENCODE_NEIGHBOURHOOD_3D_KERNEL,
        create_table_neighbour_code_to_surface_area,
    )
except ImportError as exc:  # pragma: no cover - environment missing the pin
    raise EvaluationError(
        "DeepMind surface-distance is required for I2 surface metrics "
        "(pip install surface-distance from google-deepmind/surface-distance)"
    ) from exc

TOLERANCE_FACTORS: Tuple[float, float, float] = (0.5, 1.0, 2.0)
TOLERANCE_TAGS: Tuple[str, str, str] = ("0p5", "1p0", "2p0")
UNBOUNDED_KEYS: Tuple[str, ...] = ("ASD_HR_to_SR", "ASD_SR_to_HR", "ASSD", "HD95")
ALIGNMENT_WARN_VOXELS = 0.5
_UM_PER_MM = 1000.0
_FULL_TRUE_NEIGHBOURS = 0b11111111


@dataclass(frozen=True)
class CropBoundaryFlags:
    """True when that halo face is an interior crop (volume data exists beyond it)."""

    neg_z: bool
    pos_z: bool
    neg_y: bool
    pos_y: bool
    neg_x: bool
    pos_x: bool

    def any(self) -> bool:
        return bool(
            self.neg_z
            or self.pos_z
            or self.neg_y
            or self.pos_y
            or self.neg_x
            or self.pos_x
        )

    def as_dict(self) -> Dict[str, bool]:
        return {
            "neg_z": self.neg_z,
            "pos_z": self.pos_z,
            "neg_y": self.neg_y,
            "pos_y": self.pos_y,
            "neg_x": self.neg_x,
            "pos_x": self.pos_x,
        }

    @classmethod
    def none(cls) -> "CropBoundaryFlags":
        return cls(False, False, False, False, False, False)

    @classmethod
    def from_window(cls, window: HaloWindow, vol_shape: Sequence[int]) -> "CropBoundaryFlags":
        zs, ys, xs = window.start_zyx
        ze, ye, xe = window.end_zyx
        d, h, w = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
        return cls(
            neg_z=zs > 0,
            pos_z=ze < d,
            neg_y=ys > 0,
            pos_y=ye < h,
            neg_x=xs > 0,
            pos_x=xe < w,
        )

    @classmethod
    def volume_from_window(cls, window: HaloWindow, vol_shape: Sequence[int]) -> "CropBoundaryFlags":
        """True when that halo face sits on a true acquisition / volume face."""
        zs, ys, xs = window.start_zyx
        ze, ye, xe = window.end_zyx
        d, h, w = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
        return cls(
            neg_z=zs == 0,
            pos_z=ze == d,
            neg_y=ys == 0,
            pos_y=ye == h,
            neg_x=xs == 0,
            pos_x=xe == w,
        )


def surface_distance_version() -> str:
    try:
        import importlib.metadata

        return str(importlib.metadata.version("surface-distance"))
    except Exception:
        import surface_distance as sd

        return str(getattr(sd, "__version__", "0.1"))


def delta_0_um(
    spacing_um: Sequence[float],
    epsilon_registration: Optional[float] = None,
) -> float:
    smax = float(max(float(s) for s in spacing_um))
    if epsilon_registration is None:
        return smax
    return max(smax, float(epsilon_registration))


def spacing_um_to_mm(spacing_um: Sequence[float]) -> Tuple[float, float, float]:
    return (
        float(spacing_um[0]) / _UM_PER_MM,
        float(spacing_um[1]) / _UM_PER_MM,
        float(spacing_um[2]) / _UM_PER_MM,
    )


def mm_to_um(value_mm: float) -> float:
    if value_mm is None or not np.isfinite(value_mm):
        return float("nan")
    return float(value_mm) * _UM_PER_MM


def iter_tolerance_factors(
    factors: Optional[Sequence[float]] = None,
) -> List[Tuple[float, str]]:
    fac = tuple(float(x) for x in (factors if factors is not None else TOLERANCE_FACTORS))
    return [(f, f"{f:.1f}".replace(".", "p")) for f in fac]


def _finite_or_nan(value: float) -> float:
    v = float(value)
    return v if np.isfinite(v) else float("nan")


def _slice_bounds(sl: slice, length: int) -> Tuple[int, int]:
    start = 0 if sl.start is None else int(sl.start)
    stop = int(length) if sl.stop is None else int(sl.stop)
    return start, stop


def _keep_surfels(
    halo_coords: np.ndarray,
    *,
    halo_shape: Tuple[int, int, int],
    core_slices: Tuple[slice, slice, slice],
    faces: CropBoundaryFlags,
    filter_core: bool,
    filter_crop_boundary: bool,
) -> np.ndarray:
    n = int(halo_coords.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=bool)
    keep = np.ones(n, dtype=bool)
    if filter_core:
        center = halo_coords.astype(np.float64) + 0.5
        for ax, sl in enumerate(core_slices):
            lo, hi = _slice_bounds(sl, halo_shape[ax])
            keep &= (center[:, ax] >= float(lo)) & (center[:, ax] < float(hi))
    if filter_crop_boundary and faces.any():
        hz = halo_coords[:, 0]
        hy = halo_coords[:, 1]
        hx = halo_coords[:, 2]
        d, h, w = halo_shape
        bad = np.zeros(n, dtype=bool)
        if faces.neg_z:
            bad |= hz <= 0
        if faces.pos_z:
            bad |= hz >= (d - 2)
        if faces.neg_y:
            bad |= hy <= 0
        if faces.pos_y:
            bad |= hy >= (h - 2)
        if faces.neg_x:
            bad |= hx <= 0
        if faces.pos_x:
            bad |= hx >= (w - 2)
        keep &= np.logical_not(bad)
    return keep


def core_filtered_surface_distances(
    mask_gt: np.ndarray,
    mask_pred: np.ndarray,
    spacing_mm: Sequence[float],
    *,
    core_slices: Tuple[slice, slice, slice],
    faces: CropBoundaryFlags,
    filter_core: bool = True,
    filter_crop_boundary: bool = True,
) -> Dict[str, np.ndarray]:
    """Library surface extraction on ``mask_*`` (halo), then core/crop filters.

    Returns the same dict keys as ``compute_surface_distances`` (distances in mm).
    """
    gt = np.asarray(mask_gt, dtype=bool)
    pred = np.asarray(mask_pred, dtype=bool)
    if gt.shape != pred.shape:
        raise EvaluationError(f"HR/SR halo mask shape mismatch: {gt.shape} vs {pred.shape}")
    if gt.ndim != 3:
        raise EvaluationError(f"surface adapter requires a 3D mask, got shape {gt.shape}")

    neighbour_code_to_surface_area = create_table_neighbour_code_to_surface_area(spacing_mm)
    kernel = ENCODE_NEIGHBOURHOOD_3D_KERNEL

    bbox_min, bbox_max = sd_metrics._compute_bounding_box(gt | pred)
    if bbox_min is None:
        empty = np.array([], dtype=np.float64)
        empty_c = np.zeros((0, 3), dtype=np.int64)
        return {
            "distances_gt_to_pred": empty,
            "distances_pred_to_gt": empty,
            "surfel_areas_gt": empty,
            "surfel_areas_pred": empty,
            "coords_gt": empty_c,
            "coords_pred": empty_c,
            "unbounded_may_be_truncated": np.asarray(False),
        }

    cropmask_gt = sd_metrics._crop_to_bounding_box(gt, bbox_min, bbox_max)
    cropmask_pred = sd_metrics._crop_to_bounding_box(pred, bbox_min, bbox_max)

    # Same correlate / border EDT path as DeepMind metrics.compute_surface_distances.
    neighbour_code_map_gt = ndimage.correlate(
        cropmask_gt.astype(np.uint8), kernel, mode="constant", cval=0
    )
    neighbour_code_map_pred = ndimage.correlate(
        cropmask_pred.astype(np.uint8), kernel, mode="constant", cval=0
    )
    borders_gt = (neighbour_code_map_gt != 0) & (neighbour_code_map_gt != _FULL_TRUE_NEIGHBOURS)
    borders_pred = (neighbour_code_map_pred != 0) & (
        neighbour_code_map_pred != _FULL_TRUE_NEIGHBOURS
    )

    if borders_gt.any():
        distmap_gt = ndimage.distance_transform_edt(~borders_gt, sampling=spacing_mm)
    else:
        distmap_gt = np.full(borders_gt.shape, np.inf, dtype=np.float64)

    if borders_pred.any():
        distmap_pred = ndimage.distance_transform_edt(~borders_pred, sampling=spacing_mm)
    else:
        distmap_pred = np.full(borders_pred.shape, np.inf, dtype=np.float64)

    surface_area_map_gt = neighbour_code_to_surface_area[neighbour_code_map_gt]
    surface_area_map_pred = neighbour_code_to_surface_area[neighbour_code_map_pred]

    distances_gt_to_pred = distmap_pred[borders_gt]
    distances_pred_to_gt = distmap_gt[borders_pred]
    surfel_areas_gt = surface_area_map_gt[borders_gt]
    surfel_areas_pred = surface_area_map_pred[borders_pred]

    halo_shape = tuple(int(s) for s in gt.shape)
    core_covers_halo = all(
        _slice_bounds(sl, halo_shape[i]) == (0, halo_shape[i])
        for i, sl in enumerate(core_slices)
    )
    do_core = bool(filter_core) and not core_covers_halo
    do_crop = bool(filter_crop_boundary) and faces.any()
    apply_filter = do_core or do_crop
    bbox = np.asarray(bbox_min, dtype=np.int64)
    coords_gt = np.zeros((0, 3), dtype=np.int64)
    coords_pred = np.zeros((0, 3), dtype=np.int64)
    if distances_gt_to_pred.size:
        coords_gt = np.argwhere(borders_gt) + bbox.reshape(1, 3)
        if apply_filter:
            keep_gt = _keep_surfels(
                coords_gt,
                halo_shape=halo_shape,
                core_slices=core_slices,
                faces=faces,
                filter_core=do_core,
                filter_crop_boundary=do_crop,
            )
            distances_gt_to_pred = distances_gt_to_pred[keep_gt]
            surfel_areas_gt = surfel_areas_gt[keep_gt]
            coords_gt = coords_gt[keep_gt]
    if distances_pred_to_gt.size:
        coords_pred = np.argwhere(borders_pred) + bbox.reshape(1, 3)
        if apply_filter:
            keep_pred = _keep_surfels(
                coords_pred,
                halo_shape=halo_shape,
                core_slices=core_slices,
                faces=faces,
                filter_core=do_core,
                filter_crop_boundary=do_crop,
            )
            distances_pred_to_gt = distances_pred_to_gt[keep_pred]
            surfel_areas_pred = surfel_areas_pred[keep_pred]
            coords_pred = coords_pred[keep_pred]

    spacing_um = tuple(float(s) * _UM_PER_MM for s in spacing_mm)
    may_trunc = unbounded_may_truncate(
        {
            "distances_gt_to_pred": np.asarray(distances_gt_to_pred, dtype=np.float64),
            "distances_pred_to_gt": np.asarray(distances_pred_to_gt, dtype=np.float64),
            "coords_gt": coords_gt,
            "coords_pred": coords_pred,
        },
        faces=faces,
        spacing_um=spacing_um,
        halo_shape=halo_shape,
    )

    if np.asarray(distances_gt_to_pred).shape != (0,):
        distances_gt_to_pred, surfel_areas_gt = sd_metrics._sort_distances_surfels(
            distances_gt_to_pred, surfel_areas_gt
        )
    if np.asarray(distances_pred_to_gt).shape != (0,):
        distances_pred_to_gt, surfel_areas_pred = sd_metrics._sort_distances_surfels(
            distances_pred_to_gt, surfel_areas_pred
        )

    return {
        "distances_gt_to_pred": np.asarray(distances_gt_to_pred, dtype=np.float64),
        "distances_pred_to_gt": np.asarray(distances_pred_to_gt, dtype=np.float64),
        "surfel_areas_gt": np.asarray(surfel_areas_gt, dtype=np.float64),
        "surfel_areas_pred": np.asarray(surfel_areas_pred, dtype=np.float64),
        "coords_gt": np.asarray(coords_gt, dtype=np.int64).reshape(-1, 3),
        "coords_pred": np.asarray(coords_pred, dtype=np.int64).reshape(-1, 3),
        "unbounded_may_be_truncated": np.asarray(bool(may_trunc)),
    }


def _min_crop_dist_mm(
    coord_zyx: np.ndarray,
    faces: CropBoundaryFlags,
    spacing_mm: Sequence[float],
    halo_shape: Tuple[int, int, int],
) -> float:
    z, y, x = (float(coord_zyx[0]) + 0.5, float(coord_zyx[1]) + 0.5, float(coord_zyx[2]) + 0.5)
    d, h, w = halo_shape
    sz, sy, sx = (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2]))
    dists: List[float] = []
    if faces.neg_z:
        dists.append(z * sz)
    if faces.pos_z:
        dists.append((float(d) - z) * sz)
    if faces.neg_y:
        dists.append(y * sy)
    if faces.pos_y:
        dists.append((float(h) - y) * sy)
    if faces.neg_x:
        dists.append(x * sx)
    if faces.pos_x:
        dists.append((float(w) - x) * sx)
    if not dists:
        return float("inf")
    return float(min(dists))


def unbounded_may_truncate(
    surface_distances: Mapping[str, np.ndarray],
    *,
    faces: CropBoundaryFlags,
    spacing_um: Sequence[float],
    halo_shape: Sequence[int],
    certificate: str = "artificial_crop",
) -> bool:
    """True when a kept source surfel's nearest-target distance is not certified.

    ``artificial_crop``: conservative half-voxel slack (discretization of a
    crop that may hide a nearer target just outside the window).

    ``true_volume``: geometric upper bound. Any point outside the volume is at
    least ``d_face`` away, so ``d_target <= d_face + eps`` (and ``d_target = 0``)
    proves no nearer exterior target exists.
    """
    if not faces.any():
        return False
    n_gt = int(np.asarray(surface_distances.get("distances_gt_to_pred", [])).reshape(-1).size)
    n_pred = int(np.asarray(surface_distances.get("distances_pred_to_gt", [])).reshape(-1).size)
    if n_gt == 0 and n_pred == 0:
        return certificate != "true_volume"
    spacing_mm = spacing_um_to_mm(spacing_um)
    slack = 0.0
    if certificate == "artificial_crop":
        slack = 0.5 * max(spacing_mm)
    shape = (int(halo_shape[0]), int(halo_shape[1]), int(halo_shape[2]))
    pairs = (
        ("distances_gt_to_pred", "coords_gt"),
        ("distances_pred_to_gt", "coords_pred"),
    )
    num_eps = 1e-12
    for dist_key, coord_key in pairs:
        dist = np.asarray(surface_distances.get(dist_key, []), dtype=np.float64).reshape(-1)
        coords = np.asarray(surface_distances.get(coord_key, np.zeros((0, 3))), dtype=np.int64)
        if coords.ndim != 2 or coords.shape[0] == 0 or dist.size == 0:
            continue
        n = min(int(dist.size), int(coords.shape[0]))
        for i in range(n):
            if not np.isfinite(dist[i]):
                return True
            crop_d = _min_crop_dist_mm(coords[i], faces, spacing_mm, shape)
            if certificate == "true_volume":
                if float(dist[i]) <= num_eps:
                    continue
                if float(dist[i]) > crop_d + num_eps:
                    return True
            elif dist[i] + num_eps >= crop_d - slack:
                return True
    return False


def faces_reached_by_solid(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    faces: CropBoundaryFlags,
) -> CropBoundaryFlags:
    """Subset of ``faces`` that actually carry HR or SR solid."""
    if not faces.any():
        return CropBoundaryFlags.none()
    solid = np.asarray(mask_a, dtype=bool) | np.asarray(mask_b, dtype=bool)
    if solid.size == 0 or not bool(solid.any()):
        return CropBoundaryFlags.none()
    return CropBoundaryFlags(
        neg_z=bool(faces.neg_z and solid[0].any()),
        pos_z=bool(faces.pos_z and solid[-1].any()),
        neg_y=bool(faces.neg_y and solid[:, 0, :].any()),
        pos_y=bool(faces.pos_y and solid[:, -1, :].any()),
        neg_x=bool(faces.neg_x and solid[:, :, 0].any()),
        pos_x=bool(faces.pos_x and solid[:, :, -1].any()),
    )


def apply_volume_boundary_insufficient(row: Mapping[str, Any], *, insufficient: bool) -> Dict[str, Any]:
    """NaN ASD/ASSD/HD95 when a true FOV face may hide a nearer target."""
    out = dict(row)
    out["qc_surface_volume_boundary"] = bool(insufficient)
    if insufficient:
        for key in UNBOUNDED_KEYS:
            out[key] = float("nan")
    return out


def apply_unbounded_insufficient(row: Mapping[str, Any], *, insufficient: bool) -> Dict[str, Any]:
    """NaN ASD/ASSD/HD95 when the I2 halo cannot bound them; Coverage/Dice stay as given."""
    out = dict(row)
    out["qc_surface_halo_insufficient"] = bool(insufficient)
    if insufficient:
        for key in UNBOUNDED_KEYS:
            out[key] = float("nan")
    return out


def _weighted_asd_mm(distances: np.ndarray, areas: np.ndarray) -> float:
    dist = np.asarray(distances, dtype=np.float64).reshape(-1)
    area = np.asarray(areas, dtype=np.float64).reshape(-1)
    if dist.size == 0:
        return float("nan")
    finite = np.isfinite(dist)
    if not finite.any():
        return float("nan")
    d = dist[finite]
    if area.size == dist.size:
        w = area[finite]
        if float(np.sum(w)) > 0.0:
            return float(np.average(d, weights=w))
    return float(np.mean(d))


def _hd95_available_mm(surface_distances: Mapping[str, np.ndarray]) -> float:
    d_gt = np.asarray(surface_distances.get("distances_gt_to_pred", []), dtype=np.float64).reshape(-1)
    d_pred = np.asarray(surface_distances.get("distances_pred_to_gt", []), dtype=np.float64).reshape(-1)
    n_gt = int(d_gt.size)
    n_pred = int(d_pred.size)
    if n_gt > 0 and n_pred > 0:
        return float(compute_robust_hausdorff(surface_distances, 95))
    parts: List[float] = []
    for dist in (d_gt, d_pred):
        x = dist[np.isfinite(dist)]
        if x.size:
            parts.append(float(np.percentile(x, 95)))
    return max(parts) if parts else float("nan")


def _area_weighted_assd_mm(surface_distances: Mapping[str, np.ndarray]) -> float:
    d_gt = np.asarray(surface_distances["distances_gt_to_pred"], dtype=np.float64)
    d_pred = np.asarray(surface_distances["distances_pred_to_gt"], dtype=np.float64)
    a_gt = np.asarray(surface_distances["surfel_areas_gt"], dtype=np.float64)
    a_pred = np.asarray(surface_distances["surfel_areas_pred"], dtype=np.float64)
    num = float(np.sum(d_gt * a_gt) + np.sum(d_pred * a_pred))
    den = float(np.sum(a_gt) + np.sum(a_pred))
    if den <= 0.0:
        return float("nan")
    return num / den


def _empty_surface_row(
    *,
    roi_id: str,
    status: str,
    fail_reason: str,
    delta_0: float,
    hr_voxel: float,
    qc_empty_sr: bool,
    covered: float,
    supported: float,
    surface_dice: float,
    tolerance_factors: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    nan = float("nan")
    row: Dict[str, Any] = {
        "roi_id": roi_id,
        "status": status,
        "fail_reason": fail_reason,
        "qc_empty_sr": bool(qc_empty_sr),
        "qc_surface_halo_insufficient": False,
        "qc_surface_volume_boundary": False,
        "unbounded_may_be_truncated": False,
        "delta_0_um": float(delta_0),
        "hr_voxel_size_um": float(hr_voxel),
        "ASD_HR_to_SR": nan,
        "ASD_SR_to_HR": nan,
        "ASSD": nan,
        "HD95": nan,
        "n_surfels_hr": 0,
        "n_surfels_sr": 0,
    }
    for factor, tag in iter_tolerance_factors(tolerance_factors):
        tol = float(factor) * float(delta_0)
        row[f"HRSurfaceCovered_{tag}"] = covered
        row[f"SRSurfaceSupported_{tag}"] = supported
        row[f"SurfaceDice_{tag}"] = surface_dice
        dice_err = nan if not np.isfinite(surface_dice) else abs(1.0 - float(surface_dice))
        row[f"SurfaceDice_{tag}_absolute_error"] = dice_err
        row[f"tolerance_{tag}_um"] = tol
        row[f"tolerance_{tag}_over_hr_voxel"] = (
            nan if hr_voxel <= 0.0 else tol / float(hr_voxel)
        )
    return row


def surface_metrics_from_halo(
    hr_halo: np.ndarray,
    sr_halo: np.ndarray,
    *,
    core_slices: Tuple[slice, slice, slice],
    spacing_um: Sequence[float],
    faces: CropBoundaryFlags,
    roi_id: str,
    status: str = "ok",
    fail_reason: str = "",
    epsilon_registration: Optional[float] = None,
    empty_hr_core: bool = False,
    empty_sr_core: bool = False,
    filter_core: bool = True,
    filter_crop_boundary: bool = True,
    tolerance_factors: Optional[Sequence[float]] = None,
    volume_faces: Optional[CropBoundaryFlags] = None,
) -> Dict[str, Any]:
    """ASD/HD95/overlap in µm. Empty SR → NaN distances, not 0."""
    delta_0 = delta_0_um(spacing_um, epsilon_registration)
    hr_voxel = float(max(float(s) for s in spacing_um))
    if empty_hr_core:
        return _empty_surface_row(
            roi_id=roi_id,
            status=status,
            fail_reason=fail_reason,
            delta_0=delta_0,
            hr_voxel=hr_voxel,
            qc_empty_sr=False,
            covered=float("nan"),
            supported=float("nan"),
            surface_dice=float("nan"),
            tolerance_factors=tolerance_factors,
        )
    if empty_sr_core:
        return _empty_surface_row(
            roi_id=roi_id,
            status=status,
            fail_reason=fail_reason,
            delta_0=delta_0,
            hr_voxel=hr_voxel,
            qc_empty_sr=True,
            covered=0.0,
            supported=float("nan"),
            surface_dice=0.0,
            tolerance_factors=tolerance_factors,
        )

    spacing_mm = spacing_um_to_mm(spacing_um)
    hr_bool = np.asarray(hr_halo, dtype=bool)
    sr_bool = np.asarray(sr_halo, dtype=bool)
    sd_mm = core_filtered_surface_distances(
        hr_bool,
        sr_bool,
        spacing_mm,
        core_slices=core_slices,
        faces=faces,
        filter_core=filter_core,
        filter_crop_boundary=filter_crop_boundary,
    )
    truncated = bool(np.asarray(sd_mm.get("unbounded_may_be_truncated", False)).reshape(-1)[0])
    asd_gt_mm = _weighted_asd_mm(sd_mm["distances_gt_to_pred"], sd_mm["surfel_areas_gt"])
    asd_pred_mm = _weighted_asd_mm(sd_mm["distances_pred_to_gt"], sd_mm["surfel_areas_pred"])
    hd95_mm = _hd95_available_mm(sd_mm)
    assd_mm = _area_weighted_assd_mm(sd_mm)

    row: Dict[str, Any] = {
        "roi_id": roi_id,
        "status": status,
        "fail_reason": fail_reason,
        "qc_empty_sr": False,
        "qc_surface_halo_insufficient": False,
        "qc_surface_volume_boundary": False,
        "unbounded_may_be_truncated": bool(truncated),
        "delta_0_um": float(delta_0),
        "hr_voxel_size_um": hr_voxel,
        "ASD_HR_to_SR": mm_to_um(_finite_or_nan(float(asd_gt_mm))),
        "ASD_SR_to_HR": mm_to_um(_finite_or_nan(float(asd_pred_mm))),
        "ASSD": mm_to_um(_finite_or_nan(float(assd_mm))),
        "HD95": mm_to_um(_finite_or_nan(float(hd95_mm))),
        "n_surfels_hr": int(np.asarray(sd_mm["distances_gt_to_pred"]).size),
        "n_surfels_sr": int(np.asarray(sd_mm["distances_pred_to_gt"]).size),
    }
    for factor, tag in iter_tolerance_factors(tolerance_factors):
        tol_um = float(factor) * float(delta_0)
        tol_mm = tol_um / _UM_PER_MM
        covered, supported = compute_surface_overlap_at_tolerance(sd_mm, tol_mm)
        dice = compute_surface_dice_at_tolerance(sd_mm, tol_mm)
        row[f"HRSurfaceCovered_{tag}"] = _finite_or_nan(float(covered))
        row[f"SRSurfaceSupported_{tag}"] = _finite_or_nan(float(supported))
        dice_f = _finite_or_nan(float(dice))
        row[f"SurfaceDice_{tag}"] = dice_f
        row[f"SurfaceDice_{tag}_absolute_error"] = (
            float("nan") if not np.isfinite(dice_f) else abs(1.0 - dice_f)
        )
        row[f"tolerance_{tag}_um"] = tol_um
        row[f"tolerance_{tag}_over_hr_voxel"] = (
            float("nan") if hr_voxel <= 0.0 else tol_um / hr_voxel
        )
    if volume_faces is not None and volume_faces.any():
        reached = faces_reached_by_solid(hr_bool, sr_bool, volume_faces)
        vol_trunc = unbounded_may_truncate(
            sd_mm,
            faces=reached,
            spacing_um=spacing_um,
            halo_shape=tuple(int(s) for s in hr_bool.shape),
            certificate="true_volume",
        )
        row = apply_volume_boundary_insufficient(row, insufficient=bool(vol_trunc))
    return row


def unmodified_library_surface_distances(
    mask_gt: np.ndarray,
    mask_pred: np.ndarray,
    spacing_mm: Sequence[float],
) -> Dict[str, np.ndarray]:
    """Thin wrapper so tests call the unmodified DeepMind entry point."""
    return compute_surface_distances(
        mask_gt=np.asarray(mask_gt, dtype=bool),
        mask_pred=np.asarray(mask_pred, dtype=bool),
        spacing_mm=spacing_mm,
    )


def core_flush_solid_faces(
    hr_core: np.ndarray,
    sr_core: np.ndarray,
    roi_start_zyx: Sequence[int],
    roi_end_zyx: Sequence[int],
    vol_shape: Sequence[int],
) -> Tuple[str, ...]:
    """Core faces that coincide with the volume and carry solid (crop would dominate)."""
    solid = np.asarray(hr_core, dtype=bool) | np.asarray(sr_core, dtype=bool)
    d, h, w = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
    z0, y0, x0 = (int(roi_start_zyx[0]), int(roi_start_zyx[1]), int(roi_start_zyx[2]))
    z1, y1, x1 = (int(roi_end_zyx[0]), int(roi_end_zyx[1]), int(roi_end_zyx[2]))
    faces = []
    if z0 == 0 and solid[0].any():
        faces.append("-z")
    if z1 == d and solid[-1].any():
        faces.append("+z")
    if y0 == 0 and solid[:, 0, :].any():
        faces.append("-y")
    if y1 == h and solid[:, -1, :].any():
        faces.append("+y")
    if x0 == 0 and solid[:, :, 0].any():
        faces.append("-x")
    if x1 == w and solid[:, :, -1].any():
        faces.append("+x")
    return tuple(faces)
