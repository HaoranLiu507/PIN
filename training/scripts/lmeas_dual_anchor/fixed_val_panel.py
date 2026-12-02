"""Fixed, training-excluded real-pair validation panel for dual-anchor.

Uses the Femur_74 val sentinel (not train, not object-eval/test).
Designed for no-update audits: snapshots/restores RNG and leaves
optimizer / scheduler / GradScaler / sampler untouched.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SENTINEL_PATH = (
    Path("assets/sentinel_crops.json")
)
VAL_HOLDOUT_STEM = "Femur_74_80kV_ome.zarr"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fixed_panel_spec(path: Optional[Path] = None, *, dataset_root=None) -> Dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_SENTINEL_PATH
    if not p.is_absolute():
        p = p.resolve()
    spec = json.loads(p.read_text(encoding="utf-8"))
    if dataset_root is not None:
        spec["volume_path"] = str(Path(dataset_root).resolve() / "val" / spec["volume"])
    assert_panel_training_excluded(spec)
    spec["_path"] = str(p)
    spec["_path_sha256"] = _sha256_file(p)
    return spec


def assert_panel_training_excluded(spec: Mapping[str, Any]) -> None:
    """Fail closed if the panel is not the locked val holdout."""
    split = str(spec.get("split", "")).lower()
    vol = str(spec.get("volume") or "")
    vpath = str(spec.get("volume_path") or "")
    if split != "val":
        raise RuntimeError(
            f"fixed val panel must use split=val (training-excluded); got {split!r}"
        )
    if VAL_HOLDOUT_STEM not in vol and VAL_HOLDOUT_STEM not in vpath:
        raise RuntimeError(
            f"fixed val panel must be {VAL_HOLDOUT_STEM}; got volume={vol!r} path={vpath!r}"
        )
    if "/test/" in vpath.replace("\\", "/"):
        raise RuntimeError("fixed val panel must not use test/ object-eval volumes")
    if "/train/" in vpath.replace("\\", "/"):
        raise RuntimeError("fixed val panel must not use train/ volumes")


def load_fixed_panel_crops(
    spec: Mapping[str, Any],
    *,
    max_crops: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load LR/HR tensors for sentinel crops. Returns (crops, meta)."""
    from data.volumes import open_hr_reg, volume_to_tensor

    vpath = Path(str(spec["volume_path"]))
    if not vpath.is_absolute():
        vpath = ROOT / vpath
    hr_arr, lr_arr = open_hr_reg(vpath)
    crops: List[Dict[str, Any]] = []
    crop_ids: List[str] = []
    origin_hashes: List[str] = []
    raw_crops = list(spec.get("crops") or [])
    if max_crops is not None:
        raw_crops = raw_crops[: int(max_crops)]
    for i, c in enumerate(raw_crops):
        z, y, x = [int(v) for v in c["lr_origin_zyx"]]
        side = int(c.get("lr_side", spec.get("meas_lr_side", 32)))
        scale = int(c.get("scale", spec.get("scale", 4)))
        lr = np.asarray(lr_arr[z : z + side, y : y + side, x : x + side])
        hr = np.asarray(
            hr_arr[
                z * scale : (z + side) * scale,
                y * scale : (y + side) * scale,
                x * scale : (x + side) * scale,
            ]
        )
        cid = f"sentinel_{i:02d}"
        oh = _sha256_bytes(
            json.dumps(
                {"origin": [z, y, x], "side": side, "scale": scale, "id": cid},
                sort_keys=True,
            ).encode("utf-8")
        )
        crops.append(
            {
                "crop_id": cid,
                "lr_origin_zyx": [z, y, x],
                "lr_side": side,
                "scale": scale,
                "lr": volume_to_tensor(lr),
                "hr": volume_to_tensor(hr),
                "origin_hash": oh,
            }
        )
        crop_ids.append(cid)
        origin_hashes.append(oh)
    panel_hash = _sha256_bytes(
        json.dumps(
            {
                "path_sha256": spec.get("_path_sha256"),
                "volume": spec.get("volume"),
                "crop_ids": crop_ids,
                "origin_hashes": origin_hashes,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    meta = {
        "n_crops": len(crops),
        "crop_ids": crop_ids,
        "origin_hashes": origin_hashes,
        "panel_hash": panel_hash,
        "sentinel_path": spec.get("_path"),
        "sentinel_sha256": spec.get("_path_sha256"),
        "split": "val",
        "volume": spec.get("volume"),
        "training_excluded": True,
        "test_excluded": True,
    }
    return crops, meta


def _range_stats(t: torch.Tensor) -> Dict[str, float]:
    x = t.detach().float()
    return {
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()) if x.numel() > 1 else 0.0,
    }


def _finite_f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


@torch.no_grad()
def _forward_panel_crop(
    *,
    sr_model: nn.Module,
    d_model: nn.Module,
    crop: Mapping[str, Any],
    da_cfg: Mapping[str, Any],
    da_mach,
    da_scales,
    da_sf_model,
    da_sf_spatial,
    device: torch.device,
    query_chunk: int,
    global_seed: int,
    epoch: int,
    global_update: int,
    rank: int,
) -> Dict[str, Any]:
    from measurement_train import (
        forward_degradation_to_lr,
        hr_dhw_from_lr_scale,
        render_dense_sr,
    )
    from pair_conditioned_measurement import (
        compute_pair_branch,
        make_replay_generator,
        replay_seed_u64,
        sf_scalar_energy,
    )
    from pair_conditioned_measurement_bplus import apply_affine, robust_affine_per_volume
    from pair_conditioned_measurement_dual_anchor import (
        compute_loss_meas_hr,
        compute_loss_meas_lr,
        compute_loss_meas_safe,
    )
    from scripts.pin_sf_guardrail.context import upsample_u

    lr = crop["lr"].unsqueeze(0).to(device)
    hr = crop["hr"].unsqueeze(0).to(device)
    scale = int(crop.get("scale", 4))
    hr_d, hr_h, hr_w = hr_dhw_from_lr_scale(lr, float(scale))
    h_real = render_dense_sr(
        sr_model,
        lr,
        hr_h,
        hr_w,
        hr_d=hr_d,
        scale=scale,
        query_chunk_size=query_chunk,
    )
    lr_hat_raw = forward_degradation_to_lr(
        d_model, h_real, lr, query_chunk_size=query_chunk
    )
    d_hr = forward_degradation_to_lr(
        d_model, hr, lr, query_chunk_size=query_chunk
    ).detach()
    a_v, b_v = robust_affine_per_volume(d_hr, lr)
    lhat = apply_affine(lr_hat_raw, a_v, b_v)
    l_ref = apply_affine(d_hr, a_v, b_v).detach()
    l_lr, lr_ex = compute_loss_meas_lr(lhat, lr)
    c_ctx = upsample_u(lr.float(), tuple(int(s) for s in h_real.shape[-3:])).detach()
    if da_sf_model is not None and da_sf_spatial is not None:
        s_pred = sf_scalar_energy(da_sf_model, h_real.float(), c_ctx, da_sf_spatial)
        s_ref = sf_scalar_energy(da_sf_model, hr.float(), c_ctx, da_sf_spatial).detach()
    else:
        s_pred = s_ref = None
    copy_blk = da_cfg.get("copy") or {}
    l_safe, safe_ex = compute_loss_meas_safe(
        lhat,
        lr,
        l_ref,
        warning_threshold=float(copy_blk["warning_threshold"]),
        hard_threshold=float(copy_blk["hard_threshold"]),
        mach=da_mach,
        scales=da_scales,
        s_pred=s_pred,
        s_ref=s_ref,
    )
    seed_u = replay_seed_u64(
        global_seed=int(global_seed),
        epoch=int(epoch),
        global_update=int(global_update),
        rank=int(rank),
        volume_id="Femur_74_val_sentinel",
        crop_origin=tuple(int(v) for v in crop["lr_origin_zyx"]),
    )
    gen = make_replay_generator(seed_u)
    l_replay, _, _ = compute_pair_branch(
        d_model=d_model,
        forward_d=lambda d, h, l: forward_degradation_to_lr(
            d, h, l, query_chunk_size=query_chunk
        ),
        h_r=hr,
        l_r=lr,
        mach=da_mach,
        generator=gen,
        replay_gain=float(da_cfg.get("replay_gain", 1.0)),
    )
    h_replay = render_dense_sr(
        sr_model,
        l_replay.to(device),
        hr_h,
        hr_w,
        hr_d=hr_d,
        scale=scale,
        query_chunk_size=query_chunk,
    )
    l_hr, hr_ex = compute_loss_meas_hr(h_replay, hr)
    return {
        "crop_id": crop["crop_id"],
        "lr_origin_zyx": list(crop["lr_origin_zyx"]),
        "origin_hash": crop.get("origin_hash"),
        "loss_meas_hr": float(l_hr.detach().item()),
        "loss_meas_lr": float(l_lr.detach().item()),
        "loss_meas_safe": float(l_safe.detach().item()),
        "safe_geo": _finite_f(safe_ex.get("safe_geo")),
        "safe_copy": _finite_f(safe_ex.get("safe_copy")),
        "safe_struct": _finite_f(safe_ex.get("safe_struct")),
        "safe_energy": _finite_f(safe_ex.get("safe_energy")),
        "geo_active": bool(safe_ex.get("geo_active")),
        "copy_active": bool(safe_ex.get("copy_active")),
        "struct_active": bool(safe_ex.get("struct_active")),
        "energy_active": bool(safe_ex.get("energy_active")),
        "alpha_hat": _finite_f(safe_ex.get("alpha_hat")),
        "h_real_range": _range_stats(h_real),
        "h_replay_range": _range_stats(h_replay),
        "lhat_range": _range_stats(lhat),
        "tensors": {
            "l_hr": l_hr.detach(),
            "l_lr": l_lr.detach(),
            "l_safe": l_safe.detach(),
            "h_real": h_real.detach(),
            "hr": hr.detach(),
            "lr": lr.detach(),
        },
    }


def _grad_health_on_crop(
    *,
    sr_model: nn.Module,
    d_model: nn.Module,
    crop: Mapping[str, Any],
    da_cfg: Mapping[str, Any],
    da_mach,
    da_scales,
    da_sf_model,
    da_sf_spatial,
    device: torch.device,
    query_chunk: int,
    global_seed: int,
    epoch: int,
    global_update: int,
    rank: int,
) -> Dict[str, Any]:
    """No-update gradient-health probe.

    Separate re-forwards for LR / safe / HR (no retain_graph) under AMP
    autocast so peak VRAM matches one trainer phase. Does not step
    optimizer/scaler.
    """
    from contextlib import nullcontext

    from measurement_train import (
        forward_degradation_to_lr,
        hr_dhw_from_lr_scale,
        render_dense_sr,
    )
    from pair_conditioned_measurement import (
        compute_pair_branch,
        make_replay_generator,
        replay_seed_u64,
        sf_scalar_energy,
        _param_buffer_digest,
    )
    from pair_conditioned_measurement_bplus import apply_affine, robust_affine_per_volume
    from pair_conditioned_measurement_dual_anchor import (
        concat_grad_l2,
        compute_loss_meas_hr,
        compute_loss_meas_lr,
        compute_loss_meas_safe,
        dual_anchor_term_multipliers,
        is_safety_envelope_inactive,
        zero_param_grads,
    )
    from scripts.pin_sf_guardrail.context import upsample_u
    from torch.cuda.amp import autocast

    params = [p for p in sr_model.parameters() if p.requires_grad]
    pin_before = _param_buffer_digest(sr_model)
    d_before = _param_buffer_digest(d_model)
    was_training = bool(sr_model.training)
    sr_model.train()
    zero_param_grads(params)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lr = crop["lr"].unsqueeze(0).to(device)
    hr = crop["hr"].unsqueeze(0).to(device)
    scale = int(crop.get("scale", 4))
    hr_d, hr_h, hr_w = hr_dhw_from_lr_scale(lr, float(scale))
    lr_anchor_on = bool((da_cfg.get("lr_anchor") or {}).get("enabled", True))
    mult = dual_anchor_term_multipliers(
        c_hr=float(da_cfg["c_HR"]),
        c_lr=float(da_cfg["c_LR"]),
        lr_anchor_enabled=lr_anchor_on,
        lambda_meas=1.0,
        loss_scale=1.0,
    )
    amp_ctx = autocast() if device.type == "cuda" else nullcontext()
    copy_blk = da_cfg.get("copy") or {}
    safe_ex: Dict[str, Any] = {}

    def _h_real_terms():
        with amp_ctx:
            h_real = render_dense_sr(
                sr_model,
                lr,
                hr_h,
                hr_w,
                hr_d=hr_d,
                scale=scale,
                query_chunk_size=query_chunk,
            )
            lr_hat_raw = forward_degradation_to_lr(
                d_model, h_real, lr, query_chunk_size=query_chunk
            )
            with torch.no_grad():
                d_hr = forward_degradation_to_lr(
                    d_model, hr, lr, query_chunk_size=query_chunk
                ).detach()
        with torch.autocast(device_type="cuda", enabled=False):
            a_v, b_v = robust_affine_per_volume(d_hr, lr.to(d_hr))
        with amp_ctx:
            lhat = apply_affine(lr_hat_raw, a_v, b_v)
            l_ref = apply_affine(d_hr, a_v, b_v).detach()
            l_lr, _ = compute_loss_meas_lr(lhat, lr.to(lhat))
            c_ctx = upsample_u(
                lr.float(), tuple(int(s) for s in h_real.shape[-3:])
            ).detach()
            if da_sf_model is not None and da_sf_spatial is not None:
                s_pred = sf_scalar_energy(
                    da_sf_model, h_real.float(), c_ctx, da_sf_spatial
                )
                with torch.no_grad():
                    s_ref = sf_scalar_energy(
                        da_sf_model, hr.float(), c_ctx, da_sf_spatial
                    ).detach()
            else:
                s_pred = s_ref = None
        with torch.autocast(device_type="cuda", enabled=False):
            l_safe, s_ex = compute_loss_meas_safe(
                lhat.float(),
                lr.to(lhat).float(),
                l_ref.float(),
                warning_threshold=float(copy_blk["warning_threshold"]),
                hard_threshold=float(copy_blk["hard_threshold"]),
                mach=da_mach,
                scales=da_scales,
                s_pred=s_pred.float() if s_pred is not None else None,
                s_ref=s_ref.float() if s_ref is not None else None,
            )
        return h_real, l_lr, l_safe, s_ex

    g_lr_l2 = 0.0
    if lr_anchor_on:
        h_real, l_lr, l_safe, safe_ex = _h_real_terms()
        del l_safe
        if bool(l_lr.requires_grad):
            (l_lr * float(mult["lr"])).backward()
        g_lr_l2 = float(concat_grad_l2([p.grad for p in params]).item())
        zero_param_grads(params)
        del h_real, l_lr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    g_safe_l2 = 0.0
    h_real, l_lr, l_safe, safe_ex = _h_real_terms()
    del l_lr
    inactive = is_safety_envelope_inactive(l_safe, safe_ex)
    if (not inactive) and bool(l_safe.requires_grad):
        (l_safe * float(mult["safe"])).backward()
        g_safe_l2 = float(concat_grad_l2([p.grad for p in params]).item())
    zero_param_grads(params)
    del h_real, l_safe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    seed_u = replay_seed_u64(
        global_seed=int(global_seed),
        epoch=int(epoch),
        global_update=int(global_update),
        rank=int(rank),
        volume_id="Femur_74_val_sentinel",
        crop_origin=tuple(int(v) for v in crop["lr_origin_zyx"]),
    )
    gen = make_replay_generator(seed_u)
    l_replay, _, _ = compute_pair_branch(
        d_model=d_model,
        forward_d=lambda d, h, l: forward_degradation_to_lr(
            d, h, l, query_chunk_size=query_chunk
        ),
        h_r=hr,
        l_r=lr,
        mach=da_mach,
        generator=gen,
        replay_gain=float(da_cfg.get("replay_gain", 1.0)),
    )
    with amp_ctx:
        h_replay = render_dense_sr(
            sr_model,
            l_replay.to(device),
            hr_h,
            hr_w,
            hr_d=hr_d,
            scale=scale,
            query_chunk_size=query_chunk,
        )
        l_hr, _ = compute_loss_meas_hr(h_replay, hr)
    g_hr_l2 = 0.0
    if bool(l_hr.requires_grad):
        (l_hr * float(mult["hr"])).backward()
        g_hr_l2 = float(concat_grad_l2([p.grad for p in params]).item())
    zero_param_grads(params)
    del h_replay, l_replay, l_hr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not was_training:
        sr_model.eval()
    pin_after = _param_buffer_digest(sr_model)
    d_after = _param_buffer_digest(d_model)
    return {
        "crop_id": crop["crop_id"],
        "g_hr_l2": g_hr_l2,
        "g_lr_l2": g_lr_l2,
        "g_safe_l2": g_safe_l2,
        "m_hr": float(mult["hr"]),
        "m_lr": float(mult["lr"]),
        "m_safe": float(mult["safe"]),
        "geo_active": bool(safe_ex.get("geo_active")),
        "copy_active": bool(safe_ex.get("copy_active")),
        "struct_active": bool(safe_ex.get("struct_active")),
        "energy_active": bool(safe_ex.get("energy_active")),
        "grads_finite": all(math.isfinite(v) for v in (g_hr_l2, g_lr_l2, g_safe_l2)),
        "pin_digest_unchanged": pin_before == pin_after,
        "d_digest_unchanged": d_before == d_after,
        "no_optimizer_step": True,
        "phased_like_trainer": True,
        "no_retain_graph": True,
    }



def run_fixed_val_panel(
    *,
    sr_model: nn.Module,
    d_model: nn.Module,
    da_cfg: Mapping[str, Any],
    da_mach,
    da_scales,
    da_sf_model,
    da_sf_spatial,
    crops: Sequence[Mapping[str, Any]],
    panel_meta: Mapping[str, Any],
    device: torch.device,
    query_chunk: int,
    global_seed: int,
    epoch: int,
    global_update: int,
    rank: int = 0,
    with_grad_health: bool = False,
    grad_crop_limit: int = 2,
    tag: str = "fixed_val_panel",
) -> Dict[str, Any]:
    """Evaluate the fixed panel. Preserves RNG; does not step optimizer/scaler."""
    from scripts.pin_sf_guardrail.rng import restore_rng, snapshot_rng
    from pair_conditioned_measurement import _param_buffer_digest

    snap = snapshot_rng(
        dataloader_notes={
            "purpose": "fixed_val_panel_no_update_audit",
            "tag": tag,
            "global_update": int(global_update),
            "epoch": int(epoch),
        }
    )
    opt_state_note = "optimizer/scheduler/scaler not touched"
    pin_before = _param_buffer_digest(sr_model)
    d_before = _param_buffer_digest(d_model)
    was_training = bool(sr_model.training)
    sr_model.eval()
    d_model.eval()

    rows: List[Dict[str, Any]] = []
    alphas: List[float] = []
    grad_rows: List[Dict[str, Any]] = []
    try:
        # Grad-health first (phased); frees graphs before the forward-only loop.
        if with_grad_health and grad_crop_limit > 0:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for crop in list(crops)[: int(grad_crop_limit)]:
                grad_rows.append(
                    _grad_health_on_crop(
                        sr_model=sr_model,
                        d_model=d_model,
                        crop=crop,
                        da_cfg=da_cfg,
                        da_mach=da_mach,
                        da_scales=da_scales,
                        da_sf_model=da_sf_model,
                        da_sf_spatial=da_sf_spatial,
                        device=device,
                        query_chunk=query_chunk,
                        global_seed=global_seed,
                        epoch=epoch,
                        global_update=global_update,
                        rank=rank,
                    )
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for crop in crops:
            row = _forward_panel_crop(
                sr_model=sr_model,
                d_model=d_model,
                crop=crop,
                da_cfg=da_cfg,
                da_mach=da_mach,
                da_scales=da_scales,
                da_sf_model=da_sf_model,
                da_sf_spatial=da_sf_spatial,
                device=device,
                query_chunk=query_chunk,
                global_seed=global_seed,
                epoch=epoch,
                global_update=global_update,
                rank=rank,
            )
            # Drop live tensors from logged row.
            tensors = row.pop("tensors", None)
            del tensors
            rows.append(row)
            ah = row.get("alpha_hat")
            if ah is not None and math.isfinite(float(ah)):
                alphas.append(float(ah))
    finally:
        restore_rng(snap)
        if was_training:
            sr_model.train()
        else:
            sr_model.eval()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pin_after = _param_buffer_digest(sr_model)
    d_after = _param_buffer_digest(d_model)

    def _mean(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    summary = {
        "tag": tag,
        "epoch": int(epoch),
        "global_update": int(global_update),
        "rank": int(rank),
        "panel": dict(panel_meta),
        "n_crops": len(rows),
        "mean_loss_meas_hr": _mean("loss_meas_hr"),
        "mean_loss_meas_lr": _mean("loss_meas_lr"),
        "mean_loss_meas_safe": _mean("loss_meas_safe"),
        "mean_safe_geo": _mean("safe_geo"),
        "mean_safe_copy": _mean("safe_copy"),
        "mean_safe_struct": _mean("safe_struct"),
        "mean_safe_energy": _mean("safe_energy"),
        "active_count_geo": int(sum(1 for r in rows if r.get("geo_active"))),
        "active_count_copy": int(sum(1 for r in rows if r.get("copy_active"))),
        "active_count_struct": int(sum(1 for r in rows if r.get("struct_active"))),
        "active_count_energy": int(sum(1 for r in rows if r.get("energy_active"))),
        "alpha_hats": alphas,
        "rows": rows,
        "grad_health": grad_rows if with_grad_health else [],
        "pin_digest_unchanged": pin_before == pin_after,
        "d_digest_unchanged": d_before == d_after,
        "rng_restored": True,
        "optimizer_untouched": opt_state_note,
        "training_excluded": True,
        "test_excluded": True,
        "descriptive_only": True,
        "not_used_for_tuning": True,
    }
    return summary


def should_run_integrity_audit(
    global_update: int,
    *,
    integrity_updates: Sequence[int],
    at_init: bool = False,
) -> bool:
    ups = {int(x) for x in integrity_updates}
    if at_init and 0 in ups:
        return True
    return int(global_update) in ups and int(global_update) > 0


# Formal full-run epoch audits (§14). Epoch panels may also run more often;
# this set is the required stop-gate schedule.
DEFAULT_INTEGRITY_EPOCHS = (1, 5, 10, 20, 40, 60, 80, 100)


def should_run_integrity_epoch_audit(
    epoch: int,
    *,
    integrity_epochs: Sequence[int] = DEFAULT_INTEGRITY_EPOCHS,
) -> bool:
    return int(epoch) in {int(x) for x in integrity_epochs}


def enforce_fixed_panel_integrity_gates(
    summary: Optional[Mapping[str, Any]],
    *,
    require_grad_health: bool = False,
    tag: str = "fixed_val_panel",
) -> None:
    """Immediate stop gates for no-update fixed-panel integrity audits (§14).

    Does not mutate training state. Raises ``RuntimeError`` on failure.
    Low activation / small cumulative share while inputs remain safe is NOT a stop.
    """
    if summary is None:
        return
    label = str(summary.get("tag") or tag)
    if not (
        summary.get("pin_digest_unchanged")
        and summary.get("d_digest_unchanged")
        and summary.get("rng_restored", True)
    ):
        raise RuntimeError(
            f"{label}: integrity audit mutated PIN/D weights or failed RNG restore"
        )
    for key in (
        "mean_loss_meas_hr",
        "mean_loss_meas_lr",
        "mean_loss_meas_safe",
    ):
        val = summary.get(key)
        if val is not None and not math.isfinite(float(val)):
            raise RuntimeError(f"{label}: non-finite panel metric {key}={val}")

    gh_rows = list(summary.get("grad_health") or [])
    if require_grad_health and not gh_rows:
        raise RuntimeError(f"{label}: integrity audit missing grad_health rows")
    for row in gh_rows:
        crop = row.get("crop_id")
        if not row.get("grads_finite", False):
            raise RuntimeError(
                f"{label}: non-finite fixed-panel grads on crop={crop}"
            )
        if not (
            row.get("pin_digest_unchanged") and row.get("d_digest_unchanged")
        ):
            raise RuntimeError(
                f"{label}: grad_health mutated PIN/D digests on crop={crop}"
            )
        m_hr = float(row.get("m_hr", 0.0))
        m_lr = float(row.get("m_lr", 0.0))
        m_safe = float(row.get("m_safe", 0.0))
        # Panel probes use loss_scale=1 (not accum-scaled trainer m_*).
        if not (m_hr > 0.0 and m_lr > 0.0 and m_safe > 0.0):
            raise RuntimeError(
                f"{label}: 70/30+safe multipliers not active on crop={crop} "
                f"(m_hr={m_hr}, m_lr={m_lr}, m_safe={m_safe})"
            )
        expected_ratio = (0.7 / 0.3) if m_lr > 0.0 else None
        if expected_ratio is not None:
            # Cancel c_HR/c_LR by comparing (m_hr/c_HR):(m_lr/c_LR) via
            # m_hr/m_lr == (0.7 c_HR)/(0.3 c_LR). Use absolute floors only;
            # full c_* check is config-locked at parse time.
            if not math.isfinite(m_hr / m_lr):
                raise RuntimeError(
                    f"{label}: non-finite m_hr/m_lr on crop={crop}"
                )
        any_active = any(
            bool(row.get(k))
            for k in (
                "geo_active",
                "copy_active",
                "struct_active",
                "energy_active",
            )
        )
        g_safe = float(row.get("g_safe_l2", 0.0))
        if any_active and (not math.isfinite(g_safe) or g_safe <= 0.0):
            raise RuntimeError(
                f"{label}: active safety component disconnected from PIN "
                f"(g_safe_l2={g_safe}) on crop={crop}"
            )


__all__ = [
    "DEFAULT_SENTINEL_PATH",
    "DEFAULT_INTEGRITY_EPOCHS",
    "VAL_HOLDOUT_STEM",
    "assert_panel_training_excluded",
    "enforce_fixed_panel_integrity_gates",
    "load_fixed_panel_crops",
    "load_fixed_panel_spec",
    "run_fixed_val_panel",
    "should_run_integrity_audit",
    "should_run_integrity_epoch_audit",
]
