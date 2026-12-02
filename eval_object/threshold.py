"""HR-only morphology percentiles, 4096-bin histogram, and Otsu T."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence, Tuple

import numpy as np

from eval_object.errors import EvaluationError
from eval_object.io import read_roi_block
from eval_object.roi import RoiBox


@dataclass
class MorphologyReference:
    p_low: float
    p_high: float
    percentile_low: float
    percentile_high: float
    histogram_bins: int
    bin_edges: np.ndarray
    bin_centers: np.ndarray
    raw_counts: np.ndarray
    morph_counts: np.ndarray
    T: float
    n_voxels: int
    clip_low_hr: float
    clip_high_hr: float


def morph_normalize(x: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    if not (p_high > p_low):
        raise EvaluationError(
            f"HR morphology intensity range is zero: P_low={p_low} P_high={p_high}"
        )
    return np.clip((x - p_low) / (p_high - p_low), 0.0, 1.0)


def _bin_edges(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, int(n_bins) + 1, dtype=np.float64)


def _accumulate_histogram(array: Any, rois: Sequence[RoiBox], edges: np.ndarray) -> np.ndarray:
    counts = np.zeros(int(edges.size) - 1, dtype=np.int64)
    for roi in rois:
        block = read_roi_block(array, roi).ravel()
        c, _ = np.histogram(block, bins=edges)
        counts += c.astype(np.int64, copy=False)
    return counts


def _accumulate_morph_histogram(
    array: Any,
    rois: Sequence[RoiBox],
    edges: np.ndarray,
    p_low: float,
    p_high: float,
) -> Tuple[np.ndarray, int, float, float]:
    counts = np.zeros(int(edges.size) - 1, dtype=np.int64)
    n = 0
    n_low = 0
    n_high = 0
    for roi in rois:
        block = read_roi_block(array, roi)
        n += int(block.size)
        n_low += int(np.count_nonzero(block < p_low))
        n_high += int(np.count_nonzero(block > p_high))
        mapped = morph_normalize(block, p_low, p_high).ravel()
        c, _ = np.histogram(mapped, bins=edges)
        counts += c.astype(np.int64, copy=False)
    if n <= 0:
        raise EvaluationError("HR core ROIs contain no voxels")
    return counts, n, n_low / float(n), n_high / float(n)


def percentile_from_histogram(counts: np.ndarray, edges: np.ndarray, q: float) -> float:
    total = int(np.sum(counts))
    if total <= 0:
        raise EvaluationError("cannot compute percentile from an empty histogram")
    q = float(q)
    if q <= 0.0:
        idx = int(np.flatnonzero(counts)[0])
        return float(edges[idx])
    if q >= 100.0:
        idx = int(np.flatnonzero(counts)[-1])
        return float(edges[idx + 1])
    target = (q / 100.0) * float(total)
    cdf = np.cumsum(counts, dtype=np.float64)
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), int(counts.size) - 1)
    left = 0.0 if idx == 0 else float(cdf[idx - 1])
    right = float(cdf[idx])
    lo = float(edges[idx])
    hi = float(edges[idx + 1])
    if right <= left:
        return lo
    frac = (target - left) / (right - left)
    frac = min(max(frac, 0.0), 1.0)
    return lo + frac * (hi - lo)


def otsu_from_histogram(
    counts: np.ndarray,
    bin_centers: np.ndarray,
    bin_edges: np.ndarray,
) -> float:
    """Otsu on a fixed [0, 1] histogram.

    Empty interior bins create a plateau of equal between-class variance.
    Use the median tied split and the bin *edge* so T sits in the gap
    (returning the first tied bin *center* can reclassify the background
    bin when comparing with ``>= T``).
    """
    counts_f = np.asarray(counts, dtype=np.float64).reshape(-1)
    centers = np.asarray(bin_centers, dtype=np.float64).reshape(-1)
    edges = np.asarray(bin_edges, dtype=np.float64).reshape(-1)
    if counts_f.size != centers.size or edges.size != counts_f.size + 1:
        raise EvaluationError("histogram counts/centers/edges length mismatch")
    if int(np.count_nonzero(counts_f)) < 2:
        raise EvaluationError("Otsu requires at least two occupied histogram bins")
    total = float(np.sum(counts_f))
    w1 = np.cumsum(counts_f)
    sum1 = np.cumsum(counts_f * centers)
    sum_total = float(sum1[-1])
    w1s = w1[:-1]
    w2s = total - w1s
    valid = (w1s > 0.0) & (w2s > 0.0)
    if not np.any(valid):
        raise EvaluationError("Otsu failed: no valid two-class split")
    m1 = np.divide(sum1[:-1], w1s, out=np.zeros_like(w1s), where=w1s > 0.0)
    m2 = np.divide(sum_total - sum1[:-1], w2s, out=np.zeros_like(w2s), where=w2s > 0.0)
    var = np.full_like(w1s, -np.inf)
    var[valid] = w1s[valid] * w2s[valid] * (m1[valid] - m2[valid]) ** 2
    tied = np.flatnonzero(var == np.max(var))
    idx = int(tied[len(tied) // 2])
    return float(edges[idx + 1])


def derive_hr_threshold(
    hr_array: Any,
    rois: Sequence[RoiBox],
    *,
    percentile_low: float,
    percentile_high: float,
    n_bins: int,
) -> MorphologyReference:
    edges = _bin_edges(n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    raw_counts = _accumulate_histogram(hr_array, rois, edges)
    n_raw = int(np.sum(raw_counts))
    if n_raw <= 0:
        raise EvaluationError("HR core ROIs contain no voxels")
    p_low = percentile_from_histogram(raw_counts, edges, percentile_low)
    p_high = percentile_from_histogram(raw_counts, edges, percentile_high)
    if not (p_high > p_low):
        raise EvaluationError(
            f"HR morphology intensity range is zero: P_low={p_low} P_high={p_high}"
        )
    morph_counts, n_vox, clip_low, clip_high = _accumulate_morph_histogram(
        hr_array, rois, edges, p_low, p_high
    )
    t = otsu_from_histogram(morph_counts, centers, edges)
    return MorphologyReference(
        p_low=float(p_low),
        p_high=float(p_high),
        percentile_low=float(percentile_low),
        percentile_high=float(percentile_high),
        histogram_bins=int(n_bins),
        bin_edges=edges,
        bin_centers=centers,
        raw_counts=raw_counts,
        morph_counts=morph_counts,
        T=float(t),
        n_voxels=int(n_vox),
        clip_low_hr=float(clip_low),
        clip_high_hr=float(clip_high),
    )


def derive_full_volume_threshold(
    hr_array: Any,
    *,
    percentile_low: float,
    percentile_high: float,
    n_bins: int,
    slab: int = 32,
) -> MorphologyReference:
    """HR-only Otsu on the **full volume** (auto-ROI prepass). Not T_eval."""
    from eval_object.io import as_float01

    edges = _bin_edges(n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shape = tuple(int(s) for s in hr_array.shape[:3])
    raw_counts = np.zeros(int(edges.size) - 1, dtype=np.int64)
    depth = int(shape[0])
    take = max(1, int(slab))
    for z0 in range(0, depth, take):
        z1 = min(depth, z0 + take)
        block = as_float01(hr_array[z0:z1]).ravel()
        c, _ = np.histogram(block, bins=edges)
        raw_counts += c.astype(np.int64, copy=False)
    n_raw = int(np.sum(raw_counts))
    if n_raw <= 0:
        raise EvaluationError("full-volume HR histogram is empty")
    p_low = percentile_from_histogram(raw_counts, edges, percentile_low)
    p_high = percentile_from_histogram(raw_counts, edges, percentile_high)
    if not (p_high > p_low):
        raise EvaluationError(
            f"auto-ROI HR intensity range is zero: P_low={p_low} P_high={p_high}"
        )
    morph_counts = np.zeros(int(edges.size) - 1, dtype=np.int64)
    n_low = 0
    n_high = 0
    for z0 in range(0, depth, take):
        z1 = min(depth, z0 + take)
        block = as_float01(hr_array[z0:z1])
        n_low += int(np.count_nonzero(block < p_low))
        n_high += int(np.count_nonzero(block > p_high))
        mapped = morph_normalize(block, p_low, p_high).ravel()
        c, _ = np.histogram(mapped, bins=edges)
        morph_counts += c.astype(np.int64, copy=False)
    t = otsu_from_histogram(morph_counts, centers, edges)
    return MorphologyReference(
        p_low=float(p_low),
        p_high=float(p_high),
        percentile_low=float(percentile_low),
        percentile_high=float(percentile_high),
        histogram_bins=int(n_bins),
        bin_edges=edges,
        bin_centers=centers,
        raw_counts=raw_counts,
        morph_counts=morph_counts,
        T=float(t),
        n_voxels=int(n_raw),
        clip_low_hr=float(n_low / float(n_raw)),
        clip_high_hr=float(n_high / float(n_raw)),
    )


def solid_mask(x01: np.ndarray, ref: MorphologyReference) -> np.ndarray:
    return morph_normalize(x01, ref.p_low, ref.p_high) >= ref.T
