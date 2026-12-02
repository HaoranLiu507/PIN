from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence, Tuple
import numpy as np

UINT16_SCALE = 65535.0
from .roi import RoiBox
from .errors import EvaluationError

@dataclass(frozen=True)
class HaloWindow:
    start_zyx: Tuple[int, int, int]
    end_zyx: Tuple[int, int, int]
    core_in_expanded: Tuple[slice, slice, slice]
    requested_voxels: int
    clipped_by_volume: bool
    available_neg_zyx: Tuple[int, int, int]
    available_pos_zyx: Tuple[int, int, int]

    @property
    def slicer(self) -> Tuple[slice, slice, slice]:
        z0, y0, x0 = self.start_zyx
        z1, y1, x1 = self.end_zyx
        return slice(z0, z1), slice(y0, y1), slice(x0, x1)


def _integer_intensity_scale(dtype: np.dtype) -> float:
    dt = np.dtype(dtype)
    if dt == np.uint16:
        return UINT16_SCALE
    if np.issubdtype(dt, np.bool_):
        return 1.0
    if np.issubdtype(dt, np.integer):
        return float(np.iinfo(dt).max)
    raise EvaluationError(f"unsupported integer intensity dtype {dt}")


def as_float01(block: Any) -> np.ndarray:
    x = np.asarray(block)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = x[..., 0]
    if np.issubdtype(x.dtype, np.integer) or np.issubdtype(x.dtype, np.bool_):
        x = x.astype(np.float64, copy=False) / _integer_intensity_scale(x.dtype)
    else:
        x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise EvaluationError("NaN or infinite intensities in volume block")
    return np.clip(x, 0.0, 1.0)


def read_roi_block(array: Any, roi: RoiBox) -> np.ndarray:
    """Read one core ROI (zarr chunk I/O only for this box)."""
    return as_float01(array[roi.slicer])


def read_expanded_block(array: Any, window: HaloWindow) -> np.ndarray:
    z0, y0, x0 = window.start_zyx
    z1, y1, x1 = window.end_zyx
    return as_float01(array[z0:z1, y0:y1, x0:x1])


def halo_window(
    roi: RoiBox,
    vol_shape: Sequence[int],
    halo_voxels: int,
) -> HaloWindow:
    d, h, w = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
    z0, y0, x0 = roi.start_zyx
    z1, y1, x1 = roi.end_zyx
    hz = int(halo_voxels)
    zs = max(0, z0 - hz)
    ys = max(0, y0 - hz)
    xs = max(0, x0 - hz)
    ze = min(d, z1 + hz)
    ye = min(h, y1 + hz)
    xe = min(w, x1 + hz)
    core = (
        slice(z0 - zs, z0 - zs + (z1 - z0)),
        slice(y0 - ys, y0 - ys + (y1 - y0)),
        slice(x0 - xs, x0 - xs + (x1 - x0)),
    )
    clipped = zs != z0 - hz or ys != y0 - hz or xs != x0 - hz or ze != z1 + hz or ye != y1 + hz or xe != x1 + hz
    return HaloWindow(
        start_zyx=(zs, ys, xs),
        end_zyx=(ze, ye, xe),
        core_in_expanded=core,
        requested_voxels=hz,
        clipped_by_volume=bool(clipped),
        available_neg_zyx=(z0 - zs, y0 - ys, x0 - xs),
        available_pos_zyx=(ze - z1, ye - y1, xe - x1),
    )
