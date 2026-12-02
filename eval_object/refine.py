from __future__ import annotations
import numpy as np
from .surface import CropBoundaryFlags, apply_unbounded_insufficient, surface_metrics_from_halo, UNBOUNDED_KEYS
from .io import halo_window, as_float01, read_expanded_block
from .threshold import solid_mask
from .config import halo_policy

def _needs_unbounded_expand(surf: Mapping[str, Any], faces: CropBoundaryFlags) -> bool:
    if surf.get("unbounded_may_be_truncated"):
        return True
    if not faces.any():
        return False
    n_hr = int(surf.get("n_surfels_hr") or 0)
    n_sr = int(surf.get("n_surfels_sr") or 0)
    return n_hr == 0 and n_sr == 0


def _refine_unbounded_surface(
    surf: Dict[str, Any],
    *,
    roi_box: Any,
    hr_vol: OpenedVolume,
    sr_np: np.ndarray,
    morph: MorphologyReference,
    window: Any,
    defaults: Dict[str, Any],
    eps_reg: Optional[float],
    factors: Any,
) -> Dict[str, Any]:
    """Keep Coverage on the I2 halo; expand only ASD/ASSD/HD95 when truncated."""
    if surf.get("qc_empty_sr"):
        return dict(surf)
    faces0 = CropBoundaryFlags.from_window(window, hr_vol.shape)
    if not _needs_unbounded_expand(surf, faces0):
        return apply_unbounded_insufficient(surf, insufficient=False)
    h = int(window.requested_voxels)
    maxv = int(halo_policy(defaults)["surface_max_voxels"])
    last = surf
    prev = window
    while h < maxv:
        nxt = min(maxv, max(h * 2, h + 1))
        if nxt <= h:
            break
        h = nxt
        win2 = halo_window(roi_box, hr_vol.shape, h)
        if win2.start_zyx == prev.start_zyx and win2.end_zyx == prev.end_zyx:
            break
        faces2 = CropBoundaryFlags.from_window(win2, hr_vol.shape)
        hr2 = solid_mask(read_expanded_block(hr_vol.array, win2), morph)
        sr2 = solid_mask(as_float01(sr_np[win2.slicer]), morph)
        last = surface_metrics_from_halo(
            hr2,
            sr2,
            core_slices=win2.core_in_expanded,
            spacing_um=hr_vol.spacing_um,
            faces=faces2,
            roi_id=roi_box.id,
            status=str(surf.get("status") or "ok"),
            fail_reason=str(surf.get("fail_reason") or ""),
            epsilon_registration=eps_reg,
            empty_hr_core=False,
            empty_sr_core=False,
            tolerance_factors=factors,
            volume_faces=CropBoundaryFlags.volume_from_window(win2, hr_vol.shape),
        )
        prev = win2
        if not _needs_unbounded_expand(last, faces2):
            out = dict(surf)
            for key in UNBOUNDED_KEYS:
                out[key] = last[key]
            out["unbounded_may_be_truncated"] = False
            out["qc_surface_volume_boundary"] = bool(last.get("qc_surface_volume_boundary"))
            return apply_unbounded_insufficient(out, insufficient=False)
    out = dict(surf)
    for key in UNBOUNDED_KEYS:
        out[key] = last.get(key, float("nan"))
    out["unbounded_may_be_truncated"] = True
    out["qc_surface_volume_boundary"] = bool(last.get("qc_surface_volume_boundary"))
    return apply_unbounded_insufficient(out, insufficient=True)
