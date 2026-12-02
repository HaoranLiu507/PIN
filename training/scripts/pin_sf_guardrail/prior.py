"""Load and freeze Observed-context VariantSF prior for PIN guardrail.

Prior: ``eval()``, ``requires_grad=False``, spectral norms frozen, no
optimizer, no running-stat updates — but input-grads w.r.t. ``H_hat`` remain.

Shared production geometry (the only allowed design)::

    meas_lr_side=32 → one dense SR128 → L_meas on full 128³
    center 64³ of (C128, R128) → frozen SF (8×32³ local + 64³ spectral)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn

from models.fcrp_energy import freeze_energy_parameters
from torch.nn.parallel import DistributedDataParallel as DDP
from models.fcrp_energy import FCRPEnergy, PATCH_SIDE
from scripts.ca_afcrp_probe.energy import SpatialTrunk, VariantSF
from scripts.pin_sf_guardrail.context import assert_ncdhw

VALID_INTERIOR_SIDE = 64
EPS = 1e-8
MAD_SCALE = 1.4826

def apply_global_norm(
    x: torch.Tensor, median: float, mad: float, *, eps: float = EPS
) -> torch.Tensor:
    scale = max(float(MAD_SCALE) * float(mad), float(eps))
    return (x - float(median)) / scale

def apply_spatial_norm(
    c: torch.Tensor,
    r: torch.Tensor,
    stats: Optional[Mapping[str, float]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if stats is None:
        return c, r
    cn = apply_global_norm(c, float(stats["c_median"]), float(stats["c_mad"]))
    rn = apply_global_norm(r, float(stats["r_median"]), float(stats["r_mad"]))
    return cn, rn

def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the bare energy module (``model.module`` under DDP)."""
    if isinstance(model, DDP):
        return model.module
    return model

def extract_cube(vol: torch.Tensor, origin: Sequence[int], side: int) -> torch.Tensor:
    z, y, x = (int(o) for o in origin)
    s = int(side)
    return vol[..., z : z + s, y : y + s, x : x + s]

def patch_grid_origins(
    interior_side: int = VALID_INTERIOR_SIDE,
    patch_side: int = PATCH_SIDE,
) -> List[Tuple[int, int, int]]:
    """Non-overlapping 32³ origins in interior coordinates (not crop coordinates)."""
    if interior_side != VALID_INTERIOR_SIDE:
        raise ValueError("Diagnostic interior is frozen at 64³")
    if patch_side != PATCH_SIDE:
        raise ValueError("Diagnostic energy patch is frozen at 32³")
    n = interior_side // patch_side
    if n * patch_side != interior_side:
        raise ValueError(f"{patch_side} does not tile {interior_side}")
    out: List[Tuple[int, int, int]] = []
    for z in range(n):
        for y in range(n):
            for x in range(n):
                out.append((z * patch_side, y * patch_side, x * patch_side))
    return out

DEFAULT_CKPT = Path("assets/structural_diagnostic_v1.pt")
DEFAULT_BANKS = None

# Shared PIN ↔ SF geometry (production meas_lr_side=32, scale=4).
LR_MEAS_SIDE = 32
SR_SIDE = 128  # LR_MEAS_SIDE * 4
CENTER64_LO = 32  # (SR_SIDE - VALID_INTERIOR_SIDE) // 2
CENTER64_HI = 96
# Back-compat alias used by hook asserts / exports.
HR_CROP_SIDE = SR_SIDE


def freeze_sf_prior(model: nn.Module) -> nn.Module:
    """Freeze SF params like ``freeze_degradation`` / ``freeze_energy_parameters``.

    Does **not** wrap forward in ``no_grad`` — input grads must flow.
    """
    freeze_energy_parameters(model)
    bare = unwrap_model(model)
    if isinstance(bare, VariantSF):
        # Spectral buffers already frozen via freeze_spectral_from_bank;
        # ensure modules stay in eval (no running-stat updates).
        bare.spectral_norm32.eval()
        bare.spectral_norm64.eval()
    return model


def load_frozen_sf_prior(
    *,
    checkpoint: Union[str, Path] = DEFAULT_CKPT,
    banks_dir: Union[str, Path] = DEFAULT_BANKS,
    seed: int = 2,
    device: Optional[torch.device] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[nn.Module, Dict[str, float]]:
    """Load the frozen diagnostic and its spatial normalization statistics."""
    device = device or torch.device("cpu")
    blob = torch.load(checkpoint, map_location=map_location, weights_only=True)
    spatial = blob["spatial_norm"]
    torch.manual_seed(int(seed))
    model = VariantSF(SpatialTrunk(FCRPEnergy()))
    model.load_state_dict(blob["energy"], strict=True)
    for layer in (model.spectral_norm32, model.spectral_norm64):
        if not layer.is_frozen:
            raise ValueError("Expected frozen spectral normalization buffers")
        layer._stats_origin = "prior-train"
    model.to(device)
    freeze_sf_prior(model)
    return model, spatial


def _as_n1ddd_keep_grad(t: torch.Tensor) -> torch.Tensor:
    """(1,D,H,W) view without detaching (grads through R must survive)."""
    x = t
    while x.ndim > 4:
        x = x.squeeze(0)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected (1,D,H,W), got {tuple(x.shape)}")
    return x


def _fp32_keep_grad(t: torch.Tensor) -> torch.Tensor:
    """Cast to float32 without ``detach`` so residual→SR→PIN grads survive."""
    if t.dtype == torch.float32:
        return t
    return t.to(dtype=torch.float32)


def _sf_autocast_disabled(device: torch.device):
    """Disable AMP for the SF stack (PIN/degradation may stay under autocast)."""
    dt = device.type
    if dt not in ("cuda", "cpu", "mps"):
        dt = "cuda" if device.type == "cuda" else "cpu"
    return torch.autocast(device_type=dt, enabled=False)

def center64_slices(
    sr_side: int = SR_SIDE,
    interior: int = VALID_INTERIOR_SIDE,
) -> Tuple[slice, slice, slice]:
    """Center ``interior``³ window inside ``sr_side``³ (tensor VIEW, no clone)."""
    side = int(sr_side)
    inn = int(interior)
    if side < inn:
        raise ValueError(f"sr_side {side} < interior {inn}")
    lo = (side - inn) // 2
    hi = lo + inn
    return slice(lo, hi), slice(lo, hi), slice(lo, hi)


def extract_sf_tiles(
    c: torch.Tensor,
    r: torch.Tensor,
    *,
    sr_side: int = SR_SIDE,
    interior: int = VALID_INTERIOR_SIDE,
    patch_side: int = PATCH_SIDE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]:
    """Tile shared SR128 into 8×32³ patches + shared 64³ center.

    ``c`` / ``r``: ``(1,1,128,128,128)`` or ``(1,128,128,128)``.

    Center 64³ is a tensor **view** of the 128³ (``[..., 32:96]``). Local
    32³ patches are taken with ``patch_grid_origins(64, 32)`` **directly on
    that 64³** (origins 0/32). Do **not** apply ``crop_xyz_from_interior``
    with margin=64 on the 64³ (would go OOB).

    Returns ``c_p, r_p, c64, r64, c_means`` with patch batch dim = 8.
    """
    want = (int(sr_side),) * 3
    if c.ndim == 5:
        if int(c.shape[0]) != 1:
            raise ValueError("extract_sf_tiles expects batch=1 for SR128 crops")
        assert_ncdhw(c, name="c", channels=1, spatial=want, finite=True)
        assert_ncdhw(r, name="r", channels=1, spatial=want, finite=True)
        c0 = c[0]
        r0 = r[0]
    elif c.ndim == 4:
        if tuple(int(s) for s in c.shape[-3:]) != want:
            raise ValueError(
                f"SF guardrail requires SR crop {sr_side}³, "
                f"got {tuple(c.shape[-3:])}"
            )
        c0, r0 = c, r
    else:
        raise ValueError(f"unexpected c ndim={c.ndim}")
    if int(c0.shape[0]) != 1:
        c0 = c0[:1]
        r0 = r0[:1]

    sl = center64_slices(sr_side=sr_side, interior=interior)
    # Views — no full-128 clone.
    c64 = c0[(slice(None),) + sl]
    r64 = r0[(slice(None),) + sl]
    if tuple(int(s) for s in c64.shape[-3:]) != (int(interior),) * 3:
        raise RuntimeError(
            f"C64 spatial={tuple(c64.shape[-3:])} expected {(interior,) * 3}"
        )

    c_list = []
    r_list = []
    c_means = []
    # Origins live on the 64³ grid (0 and 32) — not on the 128³ with halo=64.
    for iz, iy, ix in patch_grid_origins(interior, patch_side):
        cp = extract_cube(c64, (iz, iy, ix), patch_side)
        rp = extract_cube(r64, (iz, iy, ix), patch_side)
        c_list.append(_as_n1ddd_keep_grad(cp))
        r_list.append(_as_n1ddd_keep_grad(rp))
        c_means.append(float(cp.detach().mean().item()))
    c_p = torch.stack(c_list, 0)
    r_p = torch.stack(r_list, 0)
    c64_b = c64.unsqueeze(0)
    r64_b = r64.unsqueeze(0)
    return c_p, r_p, c64_b, r64_b, c_means


def sf_patch_energies(
    model: nn.Module,
    c: torch.Tensor,
    r: torch.Tensor,
    spatial_stats: Mapping[str, float],
) -> Tuple[torch.Tensor, list]:
    """Forward SF on shared-128 center tiles; returns ``(energies[8], c_means)``.

    Gradients flow through ``r`` (and thus ``H_hat``); not through frozen params.

    Spatial branch, frequency transform, normalization, and energy run in
    **FP32** under ``autocast(enabled=False)`` so trainer AMP on PIN/degradation
    does not leak into the SF stack. Casts do **not** ``detach`` residual ``r``.
    """
    c_p, r_p, c64, r64, c_means = extract_sf_tiles(c, r)
    # FP32 tiles without detach — R64/R32 grads must reach SR/PIN.
    c_p = _fp32_keep_grad(c_p)
    r_p = _fp32_keep_grad(r_p)
    c64 = _fp32_keep_grad(c64)
    r64 = _fp32_keep_grad(r64)
    # Broadcast crop64 to all 8 patches (same as run_frozen_eval.score_patches).
    b = c_p.shape[0]
    with _sf_autocast_disabled(c_p.device):
        c_p, r_p = apply_spatial_norm(c_p, r_p, spatial_stats)
        c64, r64 = apply_spatial_norm(
            c64.expand(b, -1, -1, -1, -1),
            r64.expand(b, -1, -1, -1, -1),
            spatial_stats,
        )
        e = model(
            c_p,
            r_p,
            c_crop=c64,
            r_crop=r64,
        )
        e = _fp32_keep_grad(e)
    return e, c_means


__all__ = [
    "CENTER64_HI",
    "CENTER64_LO",
    "DEFAULT_BANKS",
    "DEFAULT_CKPT",
    "HR_CROP_SIDE",
    "LR_MEAS_SIDE",
    "SR_SIDE",
    "center64_slices",
    "extract_sf_tiles",
    "freeze_sf_prior",
    "load_frozen_sf_prior",
    "sf_patch_energies",
]
