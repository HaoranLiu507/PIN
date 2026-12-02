"""Optional two-stage real measurement-consistency training helpers.

Opt-in via ``measurement.enabled``. Stage ``degradation`` fits D on real
paired HR→LR; stage ``sr`` trains SR with optional synthetic loss plus
``D(SR(lr_real))→lr_real`` (never direct real SR↔HR).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from torch.utils.data.distributed import DistributedSampler

from data.coords import full_image_coords, full_volume_coords
from data.loaders import build_loader, build_real_paired_dataset, build_synth_dataset
from losses import (
    L1GradLoss,
    L1OnlyLoss,
    LPIPSLoss,
    antigrid_fft_flat,
    fft_band_mag_l1,
    laplacian_l1,
    make_hr_negative_pair,
    margin_relu,
    require_lpips,
)
from models import build_degradation, build_model, is_discrete_sr
from models.common import DISCRETE_SR_NAMES
from utils import (
    append_csv,
    count_parameters,
    load_checkpoint,
    load_degradation_checkpoint,
    preds_to_image,
    preds_to_volume,
    save_checkpoint,
    save_json,
)


def export_sr_weights(path, model):
    """Write only the unwrapped SR parameters and buffers for inference."""
    temporary = path.with_suffix(".pt.tmp")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)


def _resolve_resume_ckpt(cfg: Dict[str, Any]) -> Optional[str]:
    """Opt-in SR weight path: top-level ``resume_ckpt`` or ``train.resume_ckpt``."""
    top = cfg.get("resume_ckpt")
    if top:
        return str(top)
    tcfg = cfg.get("train") or {}
    if isinstance(tcfg, dict) and tcfg.get("resume_ckpt"):
        return str(tcfg["resume_ckpt"])
    return None


def _resolve_train_resume(cfg: Dict[str, Any]) -> Optional[str]:
    """Complete Stage-B resume path: top-level ``resume`` or ``train.resume``.

    Restores model + optimizer + scheduler + scaler + epoch/global_step + RNG.
    Distinct from weights-only ``resume_ckpt``.
    """
    top = cfg.get("resume")
    if top:
        return str(top)
    tcfg = cfg.get("train") or {}
    if isinstance(tcfg, dict) and tcfg.get("resume"):
        return str(tcfg["resume"])
    return None


def _resolve_stop_file(cfg: Dict[str, Any], out_dir: Path) -> Path:
    """Path checked at epoch boundary for graceful stop (default ``STOP_AFTER_EPOCH``)."""
    tcfg = cfg.get("train") or {}
    raw = None
    if isinstance(tcfg, dict):
        raw = tcfg.get("stop_file")
    if raw:
        return Path(str(raw))
    return Path(out_dir) / "STOP_AFTER_EPOCH"


def _sha256_tensor_bytes(t: torch.Tensor) -> str:
    """SHA-256 of contiguous float32 CPU bytes (dtype-stable pairing hashes)."""
    arr = t.detach().contiguous().cpu().to(torch.float32).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _capture_rng_state() -> Dict[str, Any]:
    """Python / Torch / NumPy / CUDA RNG blobs for complete resume payloads."""
    import numpy as np

    out: Dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
    }
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _restore_rng_state(rng: Optional[Dict[str, Any]]) -> None:
    """Best-effort restore of blobs from ``_capture_rng_state`` / ckpt meta."""
    if not isinstance(rng, dict):
        return
    import numpy as np

    if "python" in rng and rng["python"] is not None:
        random.setstate(rng["python"])
    if "torch" in rng and rng["torch"] is not None:
        # Checkpoints may be loaded with a CUDA map_location; RNG states must be
        # CPU ByteTensors.
        torch.set_rng_state(torch.as_tensor(rng["torch"]).to("cpu", torch.uint8))
    if "numpy" in rng and rng["numpy"] is not None:
        np.random.set_state(rng["numpy"])
    if "cuda" in rng and rng["cuda"] is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(
                [torch.as_tensor(s).to("cpu", torch.uint8) for s in rng["cuda"]]
            )
        except Exception:
            # Device-count mismatch across resume hosts is non-fatal.
            pass


def _append_batch_hash_row(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def measurement_enabled(cfg: Dict[str, Any]) -> bool:
    meas = cfg.get("measurement")
    if not isinstance(meas, dict):
        return False
    return bool(meas.get("enabled", False))


def planned_ckpt_epochs(cfg_train: Dict[str, Any], epochs: int) -> set:
    """Epochs (1-indexed) that should write ``ckpt_epoch_XXXX.pt``.

    Union of:
      * ``train.ckpt_epochs`` explicit list (if set)
      * ``train.ckpt_every_epochs`` grid ``e % N == 0`` for ``e in 1..epochs``
      * ``train.ckpt_schedule``: ``from_epoch``, ``every``, plus always the final
        epoch when a schedule is present

    ``ckpt_schedule.always_last`` is not part of this set (controls
    ``ckpt_last.pt`` separately).
    """
    if not isinstance(cfg_train, dict):
        cfg_train = {}
    epochs = int(epochs)
    if epochs < 1:
        return set()
    planned: set = set()

    raw_list = cfg_train.get("ckpt_epochs")
    if raw_list is not None:
        planned.update(int(e) for e in raw_list)

    every_ep = cfg_train.get("ckpt_every_epochs")
    if every_ep is not None:
        every_ep = int(every_ep)
        if every_ep < 1:
            raise ValueError(
                f"train.ckpt_every_epochs must be >= 1 when set, got {every_ep}"
            )
        for e in range(every_ep, epochs + 1, every_ep):
            planned.add(e)

    sched = cfg_train.get("ckpt_schedule")
    if sched is not None:
        if not isinstance(sched, dict):
            raise ValueError(
                f"train.ckpt_schedule must be a dict when set, got {type(sched).__name__}"
            )
        if "from_epoch" not in sched or "every" not in sched:
            raise ValueError(
                "train.ckpt_schedule requires integer keys 'from_epoch' and 'every'"
            )
        from_epoch = int(sched["from_epoch"])
        every = int(sched["every"])
        if from_epoch < 1:
            raise ValueError(
                f"train.ckpt_schedule.from_epoch must be >= 1, got {from_epoch}"
            )
        if every < 1:
            raise ValueError(f"train.ckpt_schedule.every must be >= 1, got {every}")
        for e in range(from_epoch, epochs + 1, every):
            planned.add(e)
        planned.add(epochs)

    return {e for e in planned if 1 <= int(e) <= epochs}


def validate_measurement_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize measurement block. Raises ValueError on bad config."""
    if not measurement_enabled(cfg):
        return {}
    meas = dict(cfg.get("measurement") or {})
    stage = str(meas.get("stage", "")).strip().lower()
    if stage not in ("degradation", "sr"):
        raise ValueError(
            "measurement.stage must be 'degradation' or 'sr' when measurement.enabled is true "
            f"(got {meas.get('stage')!r})"
        )
    meas["stage"] = stage
    validate_train_parallel_flags(cfg, stage=stage)

    for key in (
        "lambda_degrade",
        "lambda_synth",
        "lambda_meas",
        "lambda_lf",
        "lambda_lpips_synth",
        "lambda_lpips_real",
        "lambda_antigrid",
        "antigrid_flat_frac",
        "d_lr",
        # Stage-A Phase-1 extras (optional; validated when present).
        "lambda_grad",
        "lambda_lap",
        "lambda_fft",
        "fft_fmin",
        "fft_fmax",
        "lambda_margin",
        "margin",
    ):
        if key in meas and meas[key] is not None:
            val = float(meas[key])
            if val < 0:
                raise ValueError(f"measurement.{key} must be >= 0, got {val}")
            meas[key] = val

    qcs = meas.get("query_chunk_size", 65536)
    qcs_i = int(qcs)
    if qcs_i < 1:
        raise ValueError(f"measurement.query_chunk_size must be >= 1, got {qcs_i}")
    meas["query_chunk_size"] = qcs_i

    # Volumetric Stage-B only: random/center LR subcube for dense meas render.
    # None / absent / 0 → full LR volume (legacy). 2D path ignores this knob.
    if "meas_lr_side" in meas and meas["meas_lr_side"] is not None:
        mls = int(meas["meas_lr_side"])
        if mls < 0:
            raise ValueError(f"measurement.meas_lr_side must be >= 0, got {mls}")
        meas["meas_lr_side"] = mls if mls > 0 else None
    else:
        meas["meas_lr_side"] = None

    # Stage-B opt-in model parallel. Absent / none / null / "" → off (D with SR).
    # Do not float() this key. Stage A stores it but ignores it at runtime.
    raw_dd = meas.get("d_device", None)
    if raw_dd is None:
        meas["d_device"] = None
    elif isinstance(raw_dd, str):
        stripped = raw_dd.strip()
        if stripped.lower() in ("", "none", "null"):
            meas["d_device"] = None
        else:
            meas["d_device"] = stripped
    else:
        raise ValueError(
            f"measurement.d_device must be a device string or null, got {raw_dd!r}"
        )

    meas.setdefault("lambda_degrade", 1.0)
    meas.setdefault("lambda_synth", 1.0)
    meas.setdefault("lambda_meas", 1.0)
    # New Stage-B terms default off for backward-compatible old configs.
    meas.setdefault("lambda_lf", 0.0)
    meas.setdefault("lf_kernel", 5)
    meas.setdefault("lambda_lpips_synth", 0.0)
    meas.setdefault("lambda_lpips_real", 0.0)
    meas.setdefault("lambda_antigrid", 0.0)
    meas.setdefault("antigrid_flat_frac", 0.2)
    meas.setdefault("antigrid_win", 16)
    meas.setdefault("freeze_d", True)
    meas.setdefault("d_lr", 1.0e-5)
    meas.setdefault("d_optimizer", "adam")
    meas.setdefault("d_scheduler", "none")
    meas.setdefault("allow_untrained_d", False)
    # Stage-A Phase-1 extras default off so A0 configs are unchanged.
    # lambda_grad is NOT defaulted here: fall back to loss.lambda_grad when absent.
    meas.setdefault("lambda_lap", 0.0)
    meas.setdefault("lambda_fft", 0.0)
    meas.setdefault("fft_fmin", 0.15)
    meas.setdefault("fft_fmax", 0.50)
    meas.setdefault("fft_log1p", True)
    meas.setdefault("lambda_margin", 0.0)
    meas.setdefault("margin", 0.03)
    meas.setdefault("neg_noise_std", [0.02, 0.08])
    meas.setdefault("neg_grid_amp", [0.03, 0.10])
    meas.setdefault("margin_bone_std", 0.0)
    mbs = float(meas["margin_bone_std"])
    if mbs < 0:
        raise ValueError(f"measurement.margin_bone_std must be >= 0, got {mbs}")
    meas["margin_bone_std"] = mbs
    # Stage-A best-ckpt gap floor when lambda_margin > 0 (null → use margin).
    if "best_ckpt_min_gap" in meas and meas["best_ckpt_min_gap"] is not None:
        bcg = float(meas["best_ckpt_min_gap"])
        if bcg < 0:
            raise ValueError(
                f"measurement.best_ckpt_min_gap must be >= 0, got {bcg}"
            )
        meas["best_ckpt_min_gap"] = bcg
    else:
        meas["best_ckpt_min_gap"] = None

    for range_key in ("neg_noise_std", "neg_grid_amp"):
        rng = meas[range_key]
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            raise ValueError(
                f"measurement.{range_key} must be a length-2 [lo, hi] list, got {rng!r}"
            )
        lo, hi = float(rng[0]), float(rng[1])
        if lo < 0 or hi < 0:
            raise ValueError(f"measurement.{range_key} entries must be >= 0, got {rng!r}")
        meas[range_key] = [lo, hi]

    if "neg_grid_period" in meas and meas["neg_grid_period"] is not None:
        rng = meas["neg_grid_period"]
        if not isinstance(rng, (list, tuple)) or len(rng) != 2:
            raise ValueError(
                "measurement.neg_grid_period must be a length-2 [lo, hi] list, "
                f"got {rng!r}"
            )
        lo, hi = float(rng[0]), float(rng[1])
        if lo < 0 or hi < 0 or hi < lo:
            raise ValueError(
                "measurement.neg_grid_period must satisfy 0 <= lo <= hi, "
                f"got {rng!r}"
            )
        meas["neg_grid_period"] = [lo, hi]
    else:
        meas["neg_grid_period"] = None

    if float(meas["fft_fmax"]) < float(meas["fft_fmin"]):
        raise ValueError(
            f"measurement.fft_fmax must be >= fft_fmin "
            f"(got fmin={meas['fft_fmin']}, fmax={meas['fft_fmax']})"
        )
    meas["fft_log1p"] = bool(meas["fft_log1p"])

    lf_kernel = int(meas["lf_kernel"])
    meas["lf_kernel"] = lf_kernel
    if float(meas["lambda_lf"]) > 0:
        if lf_kernel < 3 or lf_kernel % 2 == 0:
            raise ValueError(
                f"measurement.lf_kernel must be an odd int >= 3 when lambda_lf > 0 "
                f"(got {lf_kernel})"
            )

    antigrid_win = int(meas["antigrid_win"])
    meas["antigrid_win"] = antigrid_win
    if float(meas["lambda_antigrid"]) > 0:
        if antigrid_win < 2:
            raise ValueError(
                f"measurement.antigrid_win must be >= 2 when lambda_antigrid > 0 "
                f"(got {antigrid_win})"
            )
        frac = float(meas["antigrid_flat_frac"])
        if not (0.0 < frac < 1.0):
            raise ValueError(
                f"measurement.antigrid_flat_frac must be in (0,1), got {frac}"
            )

    if float(meas["lambda_lpips_synth"]) > 0 or float(meas["lambda_lpips_real"]) > 0:
        require_lpips("measurement LPIPS weights > 0")

    if stage == "sr" and not (meas.get("pair_conditioned_measurement_dual_anchor") or {}).get("enabled"):
        raise ValueError("Stage B requires the PIN dual-anchor configuration")

    if stage == "sr":
        real_w = (
            float(meas["lambda_meas"])
            + float(meas["lambda_lf"])
            + float(meas["lambda_lpips_real"])
            + float(meas["lambda_antigrid"])
        )
        if float(meas["lambda_synth"]) <= 0 and real_w <= 0:
            raise ValueError(
                "measurement stage 'sr' requires lambda_synth > 0 and/or a real-branch "
                "weight (lambda_meas / lambda_lf / lambda_lpips_real / lambda_antigrid) > 0"
            )
        dcfg = meas.get("degradation") or {}
        ckpt = dcfg.get("ckpt") if isinstance(dcfg, dict) else None
        if not ckpt and not bool(meas.get("allow_untrained_d", False)):
            raise ValueError(
                "measurement.stage 'sr' requires measurement.degradation.ckpt "
                "unless measurement.allow_untrained_d is true"
            )
        init_ckpt = dcfg.get("init_ckpt") if isinstance(dcfg, dict) else None
        if init_ckpt:
            raise ValueError(
                "measurement.degradation.init_ckpt is Stage-A only; "
                "Stage B uses measurement.degradation.ckpt. "
                f"Got init_ckpt={init_ckpt!r}"
            )

    # Opt-in NPS-discrepancy measurement barrier (default off → legacy L1).
    # Normalizes defaults and raises on bad enabled config; see nps_dp.py.
    from nps_dp import noise_discrepancy_cfg

    nd_cfg = noise_discrepancy_cfg(cfg)
    if bool(nd_cfg.get("enabled")):
        if stage != "sr":
            raise ValueError("measurement.noise_discrepancy requires stage 'sr'")
        cal = Path(str(nd_cfg["calibration"]))
        if not cal.is_file():
            raise ValueError(f"noise_discrepancy.calibration not found: {cal}")
        if meas.get("meas_lr_side") is None:
            raise ValueError(
                "noise_discrepancy requires volumetric meas_lr_side (e.g. 32)"
            )
    meas["noise_discrepancy"] = nd_cfg

    # Opt-in pair-conditioned measurement (default off → NPS-DP / legacy unchanged).
    from pair_conditioned_measurement import pair_conditioned_cfg

    pcm_cfg = pair_conditioned_cfg({"measurement": meas})
    meas["pair_conditioned_measurement"] = pcm_cfg

    # Exclusive real-pair dual-anchor (default off). Must be recognized here:
    # a missing handler used to fall through to voxel L1.
    from pair_conditioned_measurement_dual_anchor import dual_anchor_cfg

    da_cfg = dual_anchor_cfg({"measurement": meas})
    meas["pair_conditioned_measurement_dual_anchor"] = da_cfg

    cfg["measurement"] = meas
    return meas


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad = bool(flag)


def freeze_degradation(d_model: nn.Module) -> None:
    """Disable D parameter grads; keep input-grad flow for Stage B.

    Sets ``requires_grad=False`` on parameters and calls ``eval()`` so BN-like
    layers use frozen running stats. ``eval()`` is **not** "no checkpoint / no
    input grads": D must still run with grads enabled so ``L_meas`` backprops
    through D into SR. Never wrap D in ``torch.no_grad``. 3D discrete D
    checkpoints on ``torch.is_grad_enabled()``, not ``self.training``.
    """
    set_requires_grad(d_model, False)
    d_model.eval()


_DP_REMOVED_MSG = (
    "train.data_parallel is no longer supported. "
    "Use train.ddp: true with torchrun (--nproc_per_node) and NCCL "
    "(torch.distributed.init_process_group(backend='nccl'))."
)
_DDP_NEEDS_MEAS_MSG = (
    "train.ddp requires measurement.enabled with stage 'degradation' or 'sr'."
)
_DDP_STAGE_B_MP_MSG = (
    "train.ddp Stage B is same-card replicas; do not set measurement.d_device "
    "(D must .to the same device as SR). Use measurement.d_device only for "
    "single-process model-parallel Stage B."
)


def _d_device_split_requested(meas: Dict[str, Any]) -> bool:
    """True when Stage-B MP ``d_device`` is an on/split request (not null)."""
    raw = meas.get("d_device")
    if raw is None:
        return False
    if isinstance(raw, str) and raw.strip().lower() in ("", "none", "null"):
        return False
    return True


def validate_train_parallel_flags(
    cfg: Dict[str, Any], *, stage: Optional[str] = None
) -> bool:
    """Validate ``train.data_parallel`` / ``train.ddp``. Returns whether DDP is on.

    ``data_parallel`` is removed (hard-error pointing at DDP+NCCL). The two flags
    are mutually exclusive. DDP is Stage A (degradation) or same-card Stage B
    (sr); Stage B + ``measurement.d_device`` split is a hard-error.
    """
    tcfg = cfg.get("train") or {}
    dp = bool(tcfg.get("data_parallel", False))
    ddp = bool(tcfg.get("ddp", False))
    if dp and ddp:
        raise RuntimeError(
            "train.data_parallel and train.ddp are mutually exclusive; "
            "use train.ddp: true with torchrun and NCCL."
        )
    if dp:
        raise RuntimeError(_DP_REMOVED_MSG)
    meas = cfg.get("measurement") or {}
    meas_on = isinstance(meas, dict) and bool(meas.get("enabled", False))
    if stage is None:
        stage = str(meas.get("stage", "")).strip().lower() if meas_on else ""
    else:
        stage = str(stage).strip().lower()
    if ddp:
        if not meas_on or stage not in ("degradation", "sr"):
            raise RuntimeError(_DDP_NEEDS_MEAS_MSG)
        if stage == "sr" and _d_device_split_requested(meas):
            raise RuntimeError(_DDP_STAGE_B_MP_MSG)
    return ddp


def ddp_env_ranks() -> Tuple[int, int, int]:
    """``(rank, local_rank, world_size)`` from torchrun env. Hard-error if missing."""
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except KeyError as exc:
        raise RuntimeError(
            "train.ddp=true requires torchrun/torch.distributed.run "
            f"(missing env {exc.args[0]}; need RANK, LOCAL_RANK, WORLD_SIZE). "
            "Example: CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run "
            "--nproc_per_node=2 train.py --config configs/<stage_a_degrade>.yaml "
            "--device cuda"
        ) from exc
    if world_size < 1 or rank < 0 or local_rank < 0:
        raise RuntimeError(
            f"invalid DDP env RANK={rank} LOCAL_RANK={local_rank} WORLD_SIZE={world_size}"
        )
    return rank, local_rank, world_size


def init_stage_a_nccl(local_rank: int) -> torch.device:
    """Bind this rank to ``cuda:LOCAL_RANK`` and ``init_process_group(backend='nccl')``."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "train.ddp requires CUDA with NCCL "
            "(torch.distributed.init_process_group(backend='nccl'))."
        )
    torch.cuda.set_device(int(local_rank))
    dist.init_process_group(backend="nccl")
    return torch.device(f"cuda:{int(local_rank)}")


def stage_a_per_gpu_batch(global_batch: int, world_size: int) -> int:
    """Per-rank loader batch. ``train.batch_size`` is GLOBAL; must divide ``world_size``."""
    world_size = int(world_size)
    global_batch = int(global_batch)
    if world_size < 1:
        raise RuntimeError(f"DDP world_size must be >= 1, got {world_size}")
    if global_batch % world_size != 0:
        raise RuntimeError(
            f"train.batch_size ({global_batch}) is GLOBAL and must be divisible by "
            f"DDP world_size ({world_size})"
        )
    return global_batch // world_size


def unwrap_module(model: nn.Module) -> nn.Module:
    """Strip ``DataParallel`` / ``DistributedDataParallel`` (no ``module.`` on save)."""
    while isinstance(model, (nn.DataParallel, DistributedDataParallel)):
        model = model.module
    return model


@contextmanager
def d_forward_without_reentrant_ckpt(d_model: nn.Module):
    """Disable D body ``checkpoint_sequential`` for ``autograd.grad`` islands.

    ``DiscreteDegradationCNN3D`` uses ``use_reentrant=True`` segments, which are
    incompatible with ``torch.autograd.grad`` (V3.1 cotangent stats island).
    Temporarily force ``checkpoint_segments=1`` so the body runs eagerly.
    """
    core = unwrap_module(d_model)
    if not hasattr(core, "checkpoint_segments"):
        yield
        return
    old = int(core.checkpoint_segments)
    core.checkpoint_segments = 1
    try:
        yield
    finally:
        core.checkpoint_segments = old


def _ddp_average_gradients(model: nn.Module, world_size: int) -> None:
    """Mean-reduce ``.grad`` across ranks with **one** NCCL allreduce.

    Dense ``L_meas`` uses ``gen_feat`` / ``query``, not ``DDP.forward``, so
    autograd hooks are disabled (``require_backward_grad_sync=False``).
    Every trainable parameter participates (zeros if ``.grad`` is None) so
    ranks cannot skip a collective. Non-finite values are **not** sanitized
    (fail-closed: Inf/NaN propagate; dual-anchor overflow policy skips the
    entire step before this path when flags are bad).
    """
    world_size = int(world_size)
    if world_size <= 1:
        return
    core = unwrap_module(model)
    params = [p for p in core.parameters() if p.requires_grad]
    if not params:
        return
    flats = []
    shapes = []
    for p in params:
        if p.grad is None:
            g = torch.zeros_like(p)
        else:
            g = p.grad
        shapes.append(p.shape)
        flats.append(g.reshape(-1).float())
    flat = torch.cat(flats, dim=0)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(float(world_size))
    off = 0
    for p, shape in zip(params, shapes):
        n = int(p.numel())
        p.grad = flat[off : off + n].to(dtype=p.dtype).view(shape)
        off += n


def stage_b_split_bwd_first_sync_ctx(
    sr_model: nn.Module, *, ddp_on: bool, split_bwd: bool
):
    """``no_sync`` on the first (synth) backward when DDP + split-bwd.

    Second backward (``L_meas``) is outside this ctx. ``_ddp_average_gradients``
    still runs after both backwards (INR dense render bypasses ``DDP.forward``).
    """
    if ddp_on and split_bwd:
        return sr_model.no_sync()
    return nullcontext()


def install_outer_reentrant_checkpoint(module: nn.Module) -> None:
    """Outer reentrant ckpt on inner D.forward (not DDP.forward).

    Split-margin runs D three times; inner ``checkpoint_sequential`` graphs
    otherwise stay alive until ``loss.backward()``. Install on the unwrapped
    module **before** DDP wrap.
    """
    if getattr(module, "_outer_reentrant_ckpt", False):
        return
    inner_fwd = module.forward

    def forward_with_outer_ckpt(x, *args, **kwargs):
        if not torch.is_grad_enabled():
            return inner_fwd(x, *args, **kwargs)
        dummy = x.new_empty((), requires_grad=True)

        def _run(t: torch.Tensor, _dummy: torch.Tensor):
            return inner_fwd(t, *args, **kwargs)

        return checkpoint(_run, x, dummy, use_reentrant=True)

    module.forward = forward_with_outer_ckpt
    module._outer_reentrant_ckpt = True


def stage_a_data_parallel_n_gpu(cfg: Dict[str, Any], device: torch.device) -> int:
    """Removed DataParallel path. Errors if ``train.data_parallel`` is true.

    ``device`` is unused (kept for call-site compatibility). Returns 0 when DP
    is off. Multi-GPU Stage A uses ``train.ddp`` + NCCL instead.
    """
    del device
    validate_train_parallel_flags(cfg)
    return 0


def _device_cuda_index(dev: torch.device) -> int:
    """CUDA ordinal; ``cuda`` (index None) uses ``current_device()``."""
    if dev.index is not None:
        return int(dev.index)
    return int(torch.cuda.current_device())


def _resolve_stage_b_d_device(
    meas: Dict[str, Any], sr_device: torch.device
) -> Tuple[torch.device, bool]:
    """Return ``(d_dev, mp_on)``. Off / same CUDA index → ``(sr_device, False)``."""
    raw = meas.get("d_device")
    if raw is None:
        return sr_device, False
    req = str(raw).strip()
    if not req:
        return sr_device, False
    try:
        parsed = torch.device(req)
    except Exception as exc:
        raise ValueError(
            f"measurement.d_device is not a valid torch device: {req!r}"
        ) from exc
    if parsed.type != "cuda" or sr_device.type != "cuda":
        if parsed.type == "cpu" and sr_device.type == "cpu":
            return sr_device, False
        raise ValueError(
            "measurement.d_device model-parallel requires two CUDA devices "
            f"(sr_device={sr_device}, d_device={req!r})"
        )
    n_cuda = int(torch.cuda.device_count())
    d_idx = _device_cuda_index(parsed)
    if d_idx < 0 or d_idx >= n_cuda:
        raise ValueError(
            f"measurement.d_device index {d_idx} is out of range "
            f"(torch.cuda.device_count()={n_cuda})"
        )
    sr_idx = _device_cuda_index(sr_device)
    if d_idx == sr_idx:
        return sr_device, False
    if n_cuda < 2:
        raise ValueError(
            "measurement.d_device model-parallel requires two CUDA devices "
            f"(device_count={n_cuda}, sr_device={sr_device}, d_device={req!r})"
        )
    return torch.device(f"cuda:{d_idx}"), True


def unfreeze_degradation(d_model: nn.Module) -> None:
    set_requires_grad(d_model, True)
    d_model.train()


def build_d_optimizer(d_model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    meas = cfg.get("measurement") or {}
    lr = float(meas.get("d_lr", 1.0e-5))
    name = str(meas.get("d_optimizer", "adam")).lower()
    params = [p for p in d_model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr)
    raise ValueError(f"Unknown measurement.d_optimizer: {name}")


def build_d_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict[str, Any]):
    meas = cfg.get("measurement") or {}
    name = str(meas.get("d_scheduler", "none")).lower()
    tcfg = cfg.get("train", {})
    epochs = int(tcfg.get("epochs", 2))
    eta_min = float(tcfg.get("eta_min", 1e-6))
    if name in ("none", "null", ""):
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=eta_min
        )
    if name in ("sgdr", "cosine_warm_restarts"):
        t0 = int(tcfg.get("t_0", 50))
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=t0, eta_min=eta_min
        )
    raise ValueError(f"Unknown measurement.d_scheduler: {name}")


def _batch_scale_value(batch: Dict[str, Any], default: float = 4.0) -> float:
    scale = batch.get("scale")
    if scale is None:
        return float(default)
    if torch.is_tensor(scale):
        return float(scale.reshape(-1)[0].item())
    if isinstance(scale, (list, tuple)) and scale:
        s0 = scale[0]
        if torch.is_tensor(s0):
            return float(s0.reshape(-1)[0].item())
        return float(s0)
    return float(scale)


def hr_hw_from_lr_scale(lr: torch.Tensor, scale: float) -> Tuple[int, int]:
    """HR spatial size from LR shape and numeric scale (never from HR pixels)."""
    h, w = int(lr.shape[-2]), int(lr.shape[-1])
    s = float(scale)
    if abs(s - round(s)) < 1e-5:
        si = int(round(s))
        return h * si, w * si
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def hr_dhw_from_lr_scale(lr: torch.Tensor, scale: float) -> Tuple[int, int, int]:
    """HR (D,H,W) from 5D LR ``(B,C,D,H,W)`` and numeric scale."""
    if lr.ndim != 5:
        raise ValueError(f"hr_dhw_from_lr_scale expects 5D LR, got shape {tuple(lr.shape)}")
    d, h, w = int(lr.shape[-3]), int(lr.shape[-2]), int(lr.shape[-1])
    s = float(scale)
    if abs(s - round(s)) < 1e-5:
        si = int(round(s))
        return d * si, h * si, w * si
    return (
        max(1, int(round(d * s))),
        max(1, int(round(h * s))),
        max(1, int(round(w * s))),
    )


def _spatial_match(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True if trailing spatial dims match (HW or DHW)."""
    return a.shape[2:] == b.shape[2:]


def _meas_origin_from_batch(
    batch: Dict[str, Any],
) -> Optional[Tuple[int, int, int]]:
    """Frozen meas-crop origin from paired-replay batch metadata (if present)."""
    if "meas_z0" not in batch:
        return None

    def _as_int(v: Any) -> int:
        if torch.is_tensor(v):
            return int(v.reshape(-1)[0].item())
        if isinstance(v, (list, tuple)):
            x = v[0]
            if torch.is_tensor(x):
                return int(x.reshape(-1)[0].item())
            return int(x)
        return int(v)

    return (_as_int(batch["meas_z0"]), _as_int(batch["meas_y0"]), _as_int(batch["meas_x0"]))


def crop_paired_meas_lr_hr(
    lr: torch.Tensor,
    hr: torch.Tensor,
    meas_lr_side: int,
    *,
    scale: int = 4,
    center: bool = False,
    origin: Optional[Tuple[int, int, int]] = None,
    stratified: bool = False,
    foreground_frac: float = 0.95,
    air_hi: float = 0.05,
    min_valid_frac: float = 0.01,
    max_attempts: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int]]:
    """Crop aligned ``L_r`` (meas_lr_side³) and ``H_r`` (scale× side) without interp.

    HR origin is exactly ``(scale*z_m, scale*y_m, scale*x_m)`` inside the HR patch.
    """
    from pair_conditioned_measurement import crop_hr_for_meas_origin

    lr_m, origin_used = crop_lr_meas_subcube(
        lr,
        int(meas_lr_side),
        center=center,
        origin=origin,
        return_origin=True,
        stratified=stratified,
        foreground_frac=foreground_frac,
        air_hi=air_hi,
        min_valid_frac=min_valid_frac,
        max_attempts=max_attempts,
    )
    hr_m = crop_hr_for_meas_origin(
        hr, origin_used, int(meas_lr_side), scale=int(scale)
    )
    return lr_m, hr_m, origin_used


def crop_lr_meas_subcube(
    lr: torch.Tensor,
    meas_lr_side: Optional[int],
    *,
    center: bool = False,
    origin: Optional[Tuple[int, int, int]] = None,
    return_origin: bool = False,
    stratified: bool = False,
    foreground_frac: float = 0.95,
    air_hi: float = 0.05,
    min_valid_frac: float = 0.01,
    max_attempts: int = 64,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[int, int, int]]]:
    """Crop a cubic LR subcube for volumetric dense measurement render.

    Applies only to 5D ``(B,C,D,H,W)``. 2D / 4D LR is returned unchanged.
    If ``meas_lr_side`` is None or >= every spatial dim, return ``lr`` as-is.
    Side is clamped to ``min(D,H,W)`` when the volume is smaller than requested.

    Optional ``origin=(z0,y0,x0)`` freezes the crop (paired-replay); otherwise
    ``center`` or ``torch.randint`` on the default generator. When
    ``stratified=True`` and ``origin is None``, rejection-resample so that
    foreground crops (valid-voxel frac ≥ ``min_valid_frac``) make up
    ``foreground_frac`` of draws.
    """
    if lr.ndim != 5 or meas_lr_side is None:
        if return_origin:
            return lr, (0, 0, 0)
        return lr
    side = int(meas_lr_side)
    if side <= 0:
        if return_origin:
            return lr, (0, 0, 0)
        return lr
    d, h, w = int(lr.shape[-3]), int(lr.shape[-2]), int(lr.shape[-1])
    side = min(side, d, h, w)
    if side >= d and side >= h and side >= w:
        if return_origin:
            return lr, (0, 0, 0)
        return lr
    if origin is not None:
        z0, y0, x0 = (int(origin[0]), int(origin[1]), int(origin[2]))
        z0 = max(0, min(z0, max(0, d - side)))
        y0 = max(0, min(y0, max(0, h - side)))
        x0 = max(0, min(x0, max(0, w - side)))
    elif center:
        z0 = max(0, (d - side) // 2)
        y0 = max(0, (h - side) // 2)
        x0 = max(0, (w - side) // 2)
    elif stratified:
        z0, y0, x0 = _stratified_meas_origin(
            lr,
            side,
            foreground_frac=float(foreground_frac),
            air_hi=float(air_hi),
            min_valid_frac=float(min_valid_frac),
            max_attempts=int(max_attempts),
        )
    else:
        z0 = int(torch.randint(0, d - side + 1, (1,)).item()) if d > side else 0
        y0 = int(torch.randint(0, h - side + 1, (1,)).item()) if h > side else 0
        x0 = int(torch.randint(0, w - side + 1, (1,)).item()) if w > side else 0
    cropped = lr[:, :, z0 : z0 + side, y0 : y0 + side, x0 : x0 + side]
    if return_origin:
        return cropped, (z0, y0, x0)
    return cropped


def _stratified_meas_origin(
    lr: torch.Tensor,
    side: int,
    *,
    foreground_frac: float,
    air_hi: float,
    min_valid_frac: float,
    max_attempts: int,
) -> Tuple[int, int, int]:
    """Rejection-resample a 32³ origin inside a 48³ LR batch crop."""
    d, h, w = int(lr.shape[-3]), int(lr.shape[-2]), int(lr.shape[-1])
    z_max = max(0, d - side)
    y_max = max(0, h - side)
    x_max = max(0, w - side)
    want_fg = random.random() < float(foreground_frac)
    thr = float(min_valid_frac)
    n = float(side * side * side)
    fg_fallback: Optional[Tuple[int, int, int]] = None
    bg_fallback: Optional[Tuple[int, int, int]] = None
    for _ in range(max(1, int(max_attempts))):
        z0 = int(torch.randint(0, z_max + 1, (1,)).item()) if z_max > 0 else 0
        y0 = int(torch.randint(0, y_max + 1, (1,)).item()) if y_max > 0 else 0
        x0 = int(torch.randint(0, x_max + 1, (1,)).item()) if x_max > 0 else 0
        patch = lr[:, :, z0 : z0 + side, y0 : y0 + side, x0 : x0 + side]
        frac = float(
            ((patch > float(air_hi)) & torch.isfinite(patch)).sum().item()
        ) / n
        is_fg = frac >= thr
        if is_fg:
            fg_fallback = (z0, y0, x0)
        else:
            bg_fallback = (z0, y0, x0)
        if want_fg and is_fg:
            return z0, y0, x0
        if (not want_fg) and (not is_fg):
            return z0, y0, x0
    if want_fg and fg_fallback is not None:
        return fg_fallback
    if (not want_fg) and bg_fallback is not None:
        return bg_fallback
    if fg_fallback is not None:
        return fg_fallback
    if bg_fallback is not None:
        return bg_fallback
    return 0, 0, 0

def render_dense_sr(
    model: nn.Module,
    lr: torch.Tensor,
    hr_h: int,
    hr_w: int,
    *,
    hr_d: Optional[int] = None,
    scale: Optional[int] = None,
    query_chunk_size: int = 65536,
    activation_checkpoint: bool = True,
) -> torch.Tensor:
    """Differentiable dense SR: ``(B,C,H,W)`` or ``(B,C,D,H,W)`` when ``lr`` is 5D.

    Not wrapped in no_grad. For volumes pass ``hr_d`` (or it is inferred from
    ``lr`` scale via caller). Unwraps DDP so ``gen_feat`` / ``query`` hit the
    inner INR (DDP.forward is not used for chunked dense render).

    ``activation_checkpoint`` (default True): volumetric query slabs use
    ``torch.utils.checkpoint`` so peak VRAM scales with chunk size. V3 §12 may
    disable this on ``H_real`` only when a VRAM probe stays ≤ 29 GiB.
    """
    model = unwrap_module(model)
    if is_discrete_sr(model):
        if hasattr(model, "scales") and scale is not None:
            pred = model(lr, scale=int(scale))
        elif hasattr(model, "scales") and getattr(model, "scale", None) is not None:
            pred = model(lr, scale=int(model.scale))
        else:
            pred = model(lr)
        if lr.ndim == 5:
            if hr_d is None:
                raise ValueError("hr_d required for 5D discrete SR render")
            if pred.shape[2:] != (hr_d, hr_h, hr_w):
                raise RuntimeError(
                    f"Discrete SR spatial mismatch: pred={tuple(pred.shape)} "
                    f"expected DxHxW=({hr_d},{hr_h},{hr_w})"
                )
        elif pred.shape[-2:] != (hr_h, hr_w):
            raise RuntimeError(
                f"Discrete SR spatial mismatch: pred={tuple(pred.shape)} "
                f"expected HxW=({hr_h},{hr_w})"
            )
        return pred

    b = lr.shape[0]
    device = lr.device
    volumetric = lr.ndim == 5
    if volumetric:
        if hr_d is None:
            raise ValueError("hr_d required for volumetric INR dense render")
        coords, cell = full_volume_coords(
            hr_d, hr_h, hr_w, batch_size=b, device=device, dtype=lr.dtype
        )
    else:
        coords, cell = full_image_coords(hr_h, hr_w, batch=b, device=device, dtype=lr.dtype)
    chunk = int(query_chunk_size)
    # Volumetric dense render: checkpoint query slabs so peak VRAM scales with
    # chunk size rather than full HR³ activation storage.
    use_ckpt = (
        bool(volumetric)
        and bool(torch.is_grad_enabled())
        and bool(activation_checkpoint)
    )
    if hasattr(model, "gen_feat") and hasattr(model, "query"):
        feat = model.gen_feat(lr)
        outs = []
        q = coords.shape[1]
        for s in range(0, q, chunk):
            e = min(s + chunk, q)
            c_s, cell_s = coords[:, s:e], cell[:, s:e]
            if use_ckpt:
                outs.append(
                    checkpoint(
                        model.query,
                        feat,
                        c_s,
                        cell_s,
                        use_reentrant=False,
                    )
                )
            else:
                outs.append(model.query(feat, c_s, cell_s))
        pred_q = torch.cat(outs, dim=1)
    else:
        outs = []
        q = coords.shape[1]

        def _fwd_chunk(lr_t: torch.Tensor, c_t: torch.Tensor, cell_t: torch.Tensor):
            return model(lr_t, c_t, cell_t)

        for s in range(0, q, chunk):
            e = min(s + chunk, q)
            c_s, cell_s = coords[:, s:e], cell[:, s:e]
            if use_ckpt:
                outs.append(
                    checkpoint(_fwd_chunk, lr, c_s, cell_s, use_reentrant=False)
                )
            else:
                outs.append(model(lr, c_s, cell_s))
        pred_q = torch.cat(outs, dim=1)
    if volumetric:
        return preds_to_volume(pred_q, hr_d, hr_h, hr_w)
    return preds_to_image(pred_q, hr_h, hr_w)


def forward_degradation_to_lr(
    d_model: nn.Module,
    img: torch.Tensor,
    lr: torch.Tensor,
    *,
    query_chunk_size: int = 65536,
) -> torch.Tensor:
    """Map HR/SR-domain ``img`` to dense LR ``(B,C,H,W)`` via discrete D.

    ``lr`` / ``query_chunk_size`` are kept for call-site compatibility; discrete
    D ignores them (output spatial size is ``img`` / D.scale).
    """
    del lr, query_chunk_size
    return d_model(img)


def _forward_degradation_to_lr_checkpointed(
    d_model: nn.Module,
    img: torch.Tensor,
    lr: torch.Tensor,
    *,
    query_chunk_size: int,
) -> torch.Tensor:
    """``forward_degradation_to_lr`` with an outer reentrant checkpoint.

    Split-margin runs D three times (pos / noise / grid). Inner
    ``checkpoint_sequential`` saved tensors otherwise stay alive until
    ``loss.backward()``, so peak ≈ 3× L1-only and OOMs at patch-48 bs=1 on
    32 GiB. Outer checkpoint drops those graphs after each call; backward
    recomputes (inner segments still apply). ``λ_margin=0`` does not use this.

    Always checkpoints the unwrapped inner module — never ``DDP.forward``.
    DDP+margin installs the same outer ckpt on inner ``forward`` before wrap.
    """
    del lr, query_chunk_size
    core = unwrap_module(d_model)
    if not torch.is_grad_enabled():
        return core(img)

    # HR inputs do not require grad; checkpoint would then skip and leave
    # D params with no grad_fn. A dummy that requires grad keeps the hook.
    # Always checkpoint the inner module — never DDP.forward.
    dummy = img.new_empty((), requires_grad=True)

    def _run(t: torch.Tensor, _dummy: torch.Tensor) -> torch.Tensor:
        return core(t)

    return checkpoint(_run, img, dummy, use_reentrant=True)


def _resolve_paired_schedule_path(cfg: Dict[str, Any]) -> Optional[Path]:
    tcfg = cfg.get("train") or {}
    ecfg = cfg.get("experiment") or {}
    raw = None
    if isinstance(tcfg, dict):
        raw = tcfg.get("paired_schedule")
    if raw is None and isinstance(ecfg, dict):
        raw = ecfg.get("paired_schedule")
    if raw is None:
        return None
    return Path(str(raw))


def load_paired_schedule_rows(
    path: Union[str, Path],
    *,
    rank: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load paired-schedule jsonl; optionally filter to one DDP rank."""
    path = Path(path)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rank is not None and int(rec.get("rank", -1)) != int(rank):
                continue
            rows.append(rec)
    rows.sort(key=lambda r: int(r["global_update"]))
    return rows


def _stream_rows_from_schedule(
    schedule_rows: Sequence[Dict[str, Any]],
    stream: str,
) -> List[Dict[str, Any]]:
    """Extract per-stream frozen specs in global_update order."""
    out: List[Dict[str, Any]] = []
    for rec in schedule_rows:
        if stream not in rec:
            raise KeyError(f"schedule row missing stream={stream!r}: keys={list(rec)}")
        spec = dict(rec[stream])
        spec.setdefault("global_update", rec.get("global_update"))
        spec.setdefault("rank", rec.get("rank"))
        out.append(spec)
    return out


def build_measurement_loaders(
    cfg: Dict[str, Any],
    *,
    train_drop_last: bool = False,
    train_batch_size: Optional[int] = None,
    ddp_world_size: int = 1,
    ddp_rank: int = 0,
) -> Dict[str, Any]:
    """Separate opt-in synth / real loaders. Does not mutate caller's data.paired.

    Stage A passes already-divided per-rank ``train_batch_size`` (YAML
    ``train.batch_size`` is GLOBAL). Stage B DDP omits the override so YAML
    ``train.batch_size`` is per-GPU. ``ddp_world_size>1`` adds
    DistributedSampler on train_real and train_synth (shuffle off, drop_last)
    unless ``train.paired_schedule`` / ``experiment.paired_schedule`` is set —
    then each rank uses a fixed-index Sequential sampler over frozen rows and
    ``num_workers`` is forced to 0.
    """
    meas = validate_measurement_cfg(cfg)
    stage = meas["stage"]
    tcfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    bs = int(
        train_batch_size if train_batch_size is not None else tcfg.get("batch_size", 4)
    )
    nw = int(data_cfg.get("num_workers", 0))
    pin = bool(data_cfg.get("pin_memory", False))
    from data.loaders import _loader_mp_opts

    mp_opts = _loader_mp_opts(data_cfg)
    ddp_world_size = int(ddp_world_size)
    ddp_rank = int(ddp_rank)

    schedule_path = _resolve_paired_schedule_path(cfg)
    schedule_rows: Optional[List[Dict[str, Any]]] = None
    if schedule_path is not None:
        schedule_rows = load_paired_schedule_rows(schedule_path, rank=ddp_rank)
        nw = 0  # kill worker-order risk for record/replay
        pin = False

    out: Dict[str, Any] = {"stage": stage, "paired_schedule": schedule_path}

    # Stratified sampler (V3): default OFF when foreground_frac is None.
    da_blk = meas.get("pair_conditioned_measurement_dual_anchor") or {}
    samp_blk = dict(da_blk.get("sampler") or {})
    samp_fg = samp_blk.get("foreground_frac")
    samp_air = float(samp_blk.get("air_hi", 0.05))
    samp_min = float(samp_blk.get("min_valid_frac", 0.01))
    samp_attempts = int(samp_blk.get("max_attempts", 64))
    stratified_meas = samp_fg is not None
    out["stratified_sampler"] = {
        "enabled": bool(stratified_meas),
        "foreground_frac": samp_fg,
        "air_hi": samp_air,
        "min_valid_frac": samp_min,
        "max_attempts": samp_attempts,
    }

    def _maybe_configure_stratified(ds: Any) -> Any:
        if samp_fg is None:
            return ds
        inner = ds
        # Unwrap VolIdxDataset etc.
        while hasattr(inner, "dataset") and not hasattr(inner, "configure_stratified_sampler"):
            inner = inner.dataset
        if hasattr(inner, "configure_stratified_sampler"):
            inner.configure_stratified_sampler(
                foreground_frac=float(samp_fg),
                air_hi=samp_air,
                min_valid_frac=samp_min,
                max_attempts=samp_attempts,
            )
        elif hasattr(inner, "foreground_frac"):
            inner.foreground_frac = float(samp_fg)
            inner.air_hi = samp_air
            inner.min_valid_frac = samp_min
            inner.stratified_max_attempts = samp_attempts
        return ds

    # Always need real paired for degradation stage and for SR real branch.
    need_real = stage == "degradation" or (
        float(meas.get("lambda_meas", 1.0)) > 0
        or float(meas.get("lambda_lf", 0.0)) > 0
        or float(meas.get("lambda_lpips_real", 0.0)) > 0
        or float(meas.get("lambda_antigrid", 0.0)) > 0
    )
    need_synth = stage == "sr" and (
        float(meas.get("lambda_synth", 1.0)) > 0
        or float(meas.get("lambda_lpips_synth", 0.0)) > 0
    )

    def _train_sampler(dataset):
        if schedule_rows is not None:
            # Fixed order: dataset already holds this-rank schedule rows.
            return None
        if ddp_world_size <= 1:
            return None
        return DistributedSampler(
            dataset,
            num_replicas=ddp_world_size,
            rank=ddp_rank,
            shuffle=True,
            drop_last=True,
        )

    if need_real:
        train_ds = build_real_paired_dataset(cfg, "train")
        train_ds = _maybe_configure_stratified(train_ds)
        if schedule_rows is not None:
            if not hasattr(train_ds, "enable_paired_replay"):
                raise TypeError(
                    "paired_schedule requires VoDaSuRe3DDataset.enable_paired_replay"
                )
            train_ds.enable_paired_replay(_stream_rows_from_schedule(schedule_rows, "real"))
        if bool((meas.get("noise_discrepancy") or {}).get("enabled")):
            # NPS-DP needs per-volume tau lookup: attach dataset_idx and fail
            # fast if the dataset volume order drifts from the calibration.
            from nps_dp import CalibrationTable, VolIdxDataset, assert_volume_order_matches

            nd_table = CalibrationTable(meas["noise_discrepancy"]["calibration"])
            assert_volume_order_matches(nd_table, train_ds)
            train_ds = VolIdxDataset(train_ds)
        train_sampler = _train_sampler(train_ds)
        train_shuffle = train_sampler is None and schedule_rows is None
        if train_sampler is not None:
            train_drop_last = True
        out["train_real"] = build_loader(
            train_ds,
            batch_size=bs,
            shuffle=train_shuffle,
            num_workers=nw,
            pin_memory=pin,
            drop_last=train_drop_last if schedule_rows is None else False,
            sampler=train_sampler,
            **(mp_opts if nw > 0 else {}),
        )
        out["val_real"] = build_loader(
            _maybe_configure_stratified(build_real_paired_dataset(cfg, "val")),
            batch_size=1,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin,
            **(mp_opts if nw > 0 else {}),
        )

    if need_synth:
        # Ensure discrete fixed_scale without mutating caller's top-level unexpectedly:
        # build_synth_dataset / build_loaders copy-path uses a shallow-safe cfg copy.
        synth_cfg = copy.deepcopy(cfg)
        mcfg = synth_cfg.get("model", {})
        if str(mcfg.get("name", "")).lower() in DISCRETE_SR_NAMES:
            synth_cfg.setdefault("data", {})
            if synth_cfg["data"].get("fixed_scale") is None:
                synth_cfg["data"]["fixed_scale"] = float(mcfg.get("scale", 4))
        train_synth_ds = _maybe_configure_stratified(build_synth_dataset(synth_cfg, "train"))
        if schedule_rows is not None:
            if not hasattr(train_synth_ds, "enable_paired_replay"):
                raise TypeError(
                    "paired_schedule requires VoDaSuRe3DDataset.enable_paired_replay"
                )
            train_synth_ds.enable_paired_replay(
                _stream_rows_from_schedule(schedule_rows, "synth")
            )
        synth_sampler = _train_sampler(train_synth_ds)
        synth_shuffle = synth_sampler is None and schedule_rows is None
        synth_drop_last = (
            bool(train_drop_last) if synth_sampler is not None else False
        )
        out["train_synth"] = build_loader(
            train_synth_ds,
            batch_size=bs,
            shuffle=synth_shuffle,
            num_workers=nw,
            pin_memory=pin,
            drop_last=synth_drop_last,
            sampler=synth_sampler,
            **(mp_opts if nw > 0 else {}),
        )
        out["val_synth"] = build_loader(
            _maybe_configure_stratified(build_synth_dataset(synth_cfg, "val")),
            batch_size=1,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin,
            **(mp_opts if nw > 0 else {}),
        )

    return out


def _cycle(loader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _l1_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean |pred-target| over all non-batch dims → ``(B,)``."""
    dims = tuple(range(1, pred.ndim))
    return (pred - target).abs().mean(dim=dims)


def degrade_loss_on_batch(
    d_model: nn.Module,
    batch: Dict[str, Any],
    criterion: L1GradLoss,
    device: torch.device,
    *,
    lambda_degrade: float,
    query_chunk_size: int,
    lambda_lap: float = 0.0,
    lambda_fft: float = 0.0,
    fft_fmin: float = 0.15,
    fft_fmax: float = 0.50,
    fft_log1p: bool = True,
    lambda_margin: float = 0.0,
    margin: float = 0.03,
    neg_noise_std: Tuple[float, float] = (0.02, 0.08),
    neg_grid_amp: Tuple[float, float] = (0.03, 0.10),
    neg_grid_period: Optional[Tuple[float, float]] = None,
    margin_bone_std: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage-A degradation loss: L_A = L_pos + λ_m L_margin, then × λ_degrade.

    ``L_pos`` = L1±grad (+ optional Lap / band-FFT). Margin uses plain L1 errors
    with **separate** stop-grad fakes H_noise and H_grid (grads through D only):

      e+ = ||D(H)-L||_1
      e_n = ||D(H_noise)-L||_1
      e_g = ||D(H_grid)-L||_1
      L_margin = 0.5 * ( ReLU(m-(e_n-e+)) + ReLU(m-(e_g-e+)) )

    Returns ``(λ_degrade * L_A, info)``. ``info["loss_pos"]`` is λ_degrade * L_pos
    (preferred val / best-ckpt metric). When margin is on, logs per-axis gaps plus
    CSV-compat ``e_neg``/``gap`` as the mean of the two axes; ``gap_min`` is
    ``min(gap_noise, gap_grid)`` per batch (epoch ``val_gap_min`` = mean of those,
    stricter than ``min(val_gap_noise, val_gap_grid)`` used for ckpt eligibility).
    """
    batch = _move_batch(batch, device)
    hr = batch["hr"]
    lr = batch["lr"]
    is_ddp = isinstance(d_model, DistributedDataParallel)
    use_margin = float(lambda_margin) > 0
    # DDP: call DDP.forward (inner already has outer ckpt). Never checkpoint DDP.forward.
    # Non-DDP margin: outer reentrant ckpt on the unwrapped module.
    _fwd = (
        forward_degradation_to_lr
        if is_ddp or not use_margin
        else _forward_degradation_to_lr_checkpointed
    )

    def _d_fwd(img: torch.Tensor) -> torch.Tensor:
        return _fwd(d_model, img, lr, query_chunk_size=query_chunk_size)

    if is_ddp and use_margin:
        with d_model.no_sync():
            pred = _d_fwd(hr)
    else:
        pred = _d_fwd(hr)
    if not _spatial_match(pred, lr):
        raise RuntimeError(
            f"D/LR spatial mismatch: pred={tuple(pred.shape)} lr={tuple(lr.shape)}"
        )
    # Image-gradient / Lap / FFT extras on dense 2D (B,C,H,W) or 3D (B,C,D,H,W).
    use_img = pred.ndim in (4, 5)
    l_pos = criterion(
        pred,
        lr,
        pred_img=pred if use_img else None,
        target_img=lr if use_img else None,
    )
    if use_img and float(lambda_lap) > 0:
        l_pos = l_pos + float(lambda_lap) * laplacian_l1(pred, lr)
    if use_img and float(lambda_fft) > 0:
        fft_term = fft_band_mag_l1(
            pred,
            lr,
            fmin=float(fft_fmin),
            fmax=float(fft_fmax),
            use_log1p=bool(fft_log1p),
        )
        # Spectral term is fp32 by design; cast back for AMP-friendly add.
        l_pos = l_pos + float(lambda_fft) * fft_term.to(dtype=l_pos.dtype)

    info: Dict[str, float] = {
        "loss_pos": float(lambda_degrade) * float(l_pos.detach().item()),
    }
    l_a = l_pos
    if use_margin:
        pair_kw: Dict[str, Any] = {
            "noise_std": neg_noise_std,
            "grid_amp": neg_grid_amp,
        }
        # 4D ignores YAML period (stays 4–12). 5D uses YAML or rank default 8–16.
        if hr.ndim == 5 and neg_grid_period is not None:
            pair_kw["period_range"] = tuple(neg_grid_period)
        hr_noise, hr_grid = make_hr_negative_pair(hr, **pair_kw)
        if is_ddp:
            with d_model.no_sync():
                pred_noise = _d_fwd(hr_noise)
            pred_grid = _d_fwd(hr_grid)
        else:
            pred_noise = _d_fwd(hr_noise)
            pred_grid = _d_fwd(hr_grid)

        bone_std = float(margin_bone_std)
        use_bone = hr.ndim == 5 and bone_std > 0
        if use_bone:
            e_pos_s = _l1_per_sample(pred, lr)
            e_neg_noise_s = _l1_per_sample(pred_noise, lr)
            e_neg_grid_s = _l1_per_sample(pred_grid, lr)
            hr_std = hr.detach().float().std(
                dim=tuple(range(1, hr.ndim)), unbiased=False
            )
            bone = hr_std > bone_std
            n_bone = int(bone.sum().item())
            info["bone_frac"] = float(bone.float().mean().item())
            info["n_bone"] = float(n_bone)
            if n_bone == 0:
                # Keep neg D calls in the graph for DDP; drop from L_margin / gap_*.
                l_margin = (e_pos_s + e_neg_noise_s + e_neg_grid_s).mean() * 0.0
                info["e_pos"] = float(e_pos_s.mean().detach().item())
            else:
                e_pos = e_pos_s[bone].mean()
                e_neg_noise = e_neg_noise_s[bone].mean()
                e_neg_grid = e_neg_grid_s[bone].mean()
                l_margin = 0.5 * (
                    margin_relu(e_pos, e_neg_noise, float(margin))
                    + margin_relu(e_pos, e_neg_grid, float(margin))
                )
                gap_noise = e_neg_noise - e_pos
                gap_grid = e_neg_grid - e_pos
                gap_min = torch.minimum(gap_noise, gap_grid)
                e_neg = 0.5 * (e_neg_noise + e_neg_grid)
                gap = 0.5 * (gap_noise + gap_grid)
                info["e_pos"] = float(e_pos.detach().item())
                info["e_neg_noise"] = float(e_neg_noise.detach().item())
                info["e_neg_grid"] = float(e_neg_grid.detach().item())
                info["e_neg"] = float(e_neg.detach().item())
                info["gap_noise"] = float(gap_noise.detach().item())
                info["gap_grid"] = float(gap_grid.detach().item())
                info["gap_min"] = float(gap_min.detach().item())
                info["gap"] = float(gap.detach().item())
        else:
            e_pos = F.l1_loss(pred, lr)
            e_neg_noise = F.l1_loss(pred_noise, lr)
            e_neg_grid = F.l1_loss(pred_grid, lr)
            l_margin = 0.5 * (
                margin_relu(e_pos, e_neg_noise, float(margin))
                + margin_relu(e_pos, e_neg_grid, float(margin))
            )
            gap_noise = e_neg_noise - e_pos
            gap_grid = e_neg_grid - e_pos
            gap_min = torch.minimum(gap_noise, gap_grid)
            e_neg = 0.5 * (e_neg_noise + e_neg_grid)
            gap = 0.5 * (gap_noise + gap_grid)
            info["e_pos"] = float(e_pos.detach().item())
            info["e_neg_noise"] = float(e_neg_noise.detach().item())
            info["e_neg_grid"] = float(e_neg_grid.detach().item())
            info["e_neg"] = float(e_neg.detach().item())
            info["gap_noise"] = float(gap_noise.detach().item())
            info["gap_grid"] = float(gap_grid.detach().item())
            info["gap_min"] = float(gap_min.detach().item())
            info["gap"] = float(gap.detach().item())
            info["bone_frac"] = 1.0
        l_a = l_pos + float(lambda_margin) * l_margin

    loss = float(lambda_degrade) * l_a
    info["loss"] = float(loss.detach().item())
    return loss, info


def _stage_a_loss_kwargs(meas: Dict[str, Any]) -> Dict[str, Any]:
    """Kwargs for ``degrade_loss_on_batch`` from a validated measurement block."""
    kw: Dict[str, Any] = {
        "lambda_degrade": float(meas["lambda_degrade"]),
        "query_chunk_size": int(meas["query_chunk_size"]),
        "lambda_lap": float(meas.get("lambda_lap", 0.0)),
        "lambda_fft": float(meas.get("lambda_fft", 0.0)),
        "fft_fmin": float(meas.get("fft_fmin", 0.15)),
        "fft_fmax": float(meas.get("fft_fmax", 0.50)),
        "fft_log1p": bool(meas.get("fft_log1p", True)),
        "lambda_margin": float(meas.get("lambda_margin", 0.0)),
        "margin": float(meas.get("margin", 0.03)),
        "neg_noise_std": tuple(meas.get("neg_noise_std", [0.02, 0.08])),
        "neg_grid_amp": tuple(meas.get("neg_grid_amp", [0.03, 0.10])),
        "margin_bone_std": float(meas.get("margin_bone_std", 0.0)),
    }
    ngp = meas.get("neg_grid_period")
    if ngp is not None:
        kw["neg_grid_period"] = tuple(ngp)
    return kw


def select_stage_a_best(
    history: List[Dict[str, Any]],
    *,
    lambda_margin: float = 0.0,
    margin: float = 0.03,
    best_ckpt_min_gap: Optional[float] = None,
) -> Dict[str, Any]:
    """Choose Stage-A ``ckpt_best`` epoch from logged validation rows.

    Rules:
      * ``lambda_margin <= 0`` (A0): lowest ``val_loss_pos``.
      * ``lambda_margin > 0`` (A1/A2): among epochs with eligibility gap
        ``>= gap_thr`` (``best_ckpt_min_gap`` if set, else ``margin``),
        pick lowest ``val_loss_pos``. Eligibility gap prefers
        ``min(val_gap_noise, val_gap_grid)`` (min of epoch-mean axis gaps)
        when those columns exist; else ``val_gap_min``; else legacy ``val_gap``.
        Note: ``val_gap_min`` is the mean of per-sample mins (stricter than
        min of epoch means) and remains logged as a secondary diagnostic.
        If none eligible, fall back to lowest ``val_loss_pos`` and set
        ``fallback_used=True``.

    Always reports unconstrained best-pos fields (``best_pos_*``) for diagnostics.
    ``ckpt_best_pos`` remains unconstrained (lowest ``val_loss_pos``).
    """
    empty = {
        "best_ckpt_metric": "val_loss_pos",
        "best_epoch": None,
        "best_val_loss_pos": float("inf"),
        "best_val_gap": None,
        "best_val_gap_min": None,
        "best_pos_epoch": None,
        "best_pos_val_loss_pos": float("inf"),
        "best_pos_val_gap": None,
        "best_pos_val_gap_min": None,
        "fallback_used": False,
        "gap_thr": None,
    }
    if not history:
        return empty

    def _pos(row: Dict[str, Any]) -> float:
        if row.get("val_loss_pos") is not None:
            return float(row["val_loss_pos"])
        return float(row.get("val_loss", float("inf")))

    def _gap_mean(row: Dict[str, Any]) -> Optional[float]:
        if row.get("val_gap") is None:
            return None
        return float(row["val_gap"])

    def _logged_gap_min(row: Dict[str, Any]) -> Optional[float]:
        """Logged ``val_gap_min`` (mean of per-sample mins); else eligibility gap."""
        if row.get("val_gap_min") is not None:
            return float(row["val_gap_min"])
        return _eligibility_gap(row)

    def _eligibility_gap(row: Dict[str, Any]) -> Optional[float]:
        """Gap used for ckpt eligibility.

        Prefer ``min(val_gap_noise, val_gap_grid)`` of epoch-mean axis gaps when
        present; else ``val_gap_min`` (mean of per-sample mins, stricter); else
        legacy ``val_gap``.
        """
        vn = row.get("val_gap_noise")
        vg = row.get("val_gap_grid")
        if vn is not None and vg is not None:
            return float(min(float(vn), float(vg)))
        if row.get("val_gap_min") is not None:
            return float(row["val_gap_min"])
        return _gap_mean(row)

    def _epoch(row: Dict[str, Any]) -> int:
        return int(row.get("epoch", 10**9))

    best_pos_row = min(history, key=lambda r: (_pos(r), _epoch(r)))
    best_pos_epoch = int(best_pos_row["epoch"])
    best_pos_val = _pos(best_pos_row)
    best_pos_gap = _gap_mean(best_pos_row)
    best_pos_gap_min = _logged_gap_min(best_pos_row)

    if float(lambda_margin) <= 0:
        return {
            "best_ckpt_metric": "val_loss_pos",
            "best_epoch": best_pos_epoch,
            "best_val_loss_pos": best_pos_val,
            "best_val_gap": best_pos_gap,
            "best_val_gap_min": best_pos_gap_min,
            "best_pos_epoch": best_pos_epoch,
            "best_pos_val_loss_pos": best_pos_val,
            "best_pos_val_gap": best_pos_gap,
            "best_pos_val_gap_min": best_pos_gap_min,
            "fallback_used": False,
            "gap_thr": None,
        }

    gap_thr = float(margin) if best_ckpt_min_gap is None else float(best_ckpt_min_gap)
    eligible = []
    for r in history:
        g = _eligibility_gap(r)
        if g is not None and g >= gap_thr:
            eligible.append(r)
    if eligible:
        best_row = min(eligible, key=lambda r: (_pos(r), _epoch(r)))
        return {
            "best_ckpt_metric": "val_loss_pos_gap_constrained",
            "best_epoch": int(best_row["epoch"]),
            "best_val_loss_pos": _pos(best_row),
            "best_val_gap": _gap_mean(best_row),
            "best_val_gap_min": _logged_gap_min(best_row),
            "best_pos_epoch": best_pos_epoch,
            "best_pos_val_loss_pos": best_pos_val,
            "best_pos_val_gap": best_pos_gap,
            "best_pos_val_gap_min": best_pos_gap_min,
            "fallback_used": False,
            "gap_thr": gap_thr,
        }

    return {
        "best_ckpt_metric": "val_loss_pos",
        "best_epoch": best_pos_epoch,
        "best_val_loss_pos": best_pos_val,
        "best_val_gap": best_pos_gap,
        "best_val_gap_min": best_pos_gap_min,
        "best_pos_epoch": best_pos_epoch,
        "best_pos_val_loss_pos": best_pos_val,
        "best_pos_val_gap": best_pos_gap,
        "best_pos_val_gap_min": best_pos_gap_min,
        "fallback_used": True,
        "gap_thr": gap_thr,
    }

def measurement_loss_on_batch(
    sr_model: nn.Module,
    d_model: nn.Module,
    batch: Dict[str, Any],
    criterion: L1GradLoss,
    device: torch.device,
    *,
    lambda_meas: float,
    query_chunk_size: int,
    meas_lr_side: Optional[int] = None,
    meas_center_crop: bool = False,
    d_device: Optional[torch.device] = None,
) -> torch.Tensor:
    """L_meas = λ * L1Grad(D(SR(lr_real)), lr_real). Does not use real HR pixels.

    For volumetric (5D) batches, optional ``meas_lr_side`` crops a random/center
    LR subcube before dense SR so peak VRAM stays tractable (MC-PA on that
    subcube). 2D path ignores ``meas_lr_side``.

    ``d_device`` (Stage-B opt-in): run D / L_meas on this device. Crop + dense
    SR stay on ``device``. Same-device ``.to()`` is a no-op; no detach.
    """
    d_dev = d_device if d_device is not None else device
    batch = _move_batch(batch, device)
    lr = batch["lr"]
    if lr.ndim == 5:
        lr = crop_lr_meas_subcube(
            lr,
            meas_lr_side,
            center=bool(meas_center_crop),
            origin=_meas_origin_from_batch(batch),
        )
    scale = _batch_scale_value(batch, default=float(getattr(sr_model, "scale", 4) or 4))
    scale_i = int(round(scale)) if abs(scale - round(scale)) < 1e-5 else None
    if lr.ndim == 5:
        hr_d, hr_h, hr_w = hr_dhw_from_lr_scale(lr, scale)
        sr = render_dense_sr(
            sr_model,
            lr,
            hr_h,
            hr_w,
            hr_d=hr_d,
            scale=scale_i,
            query_chunk_size=query_chunk_size,
        )
    else:
        hr_h, hr_w = hr_hw_from_lr_scale(lr, scale)
        sr = render_dense_sr(
            sr_model,
            lr,
            hr_h,
            hr_w,
            scale=scale_i,
            query_chunk_size=query_chunk_size,
        )
    sr_d = sr.to(d_dev)
    lr_d = lr.to(d_dev)
    lr_hat = forward_degradation_to_lr(d_model, sr_d, lr_d, query_chunk_size=query_chunk_size)
    if not _spatial_match(lr_hat, lr_d):
        raise RuntimeError(
            f"meas D/LR spatial mismatch: pred={tuple(lr_hat.shape)} lr={tuple(lr_d.shape)}"
        )
    use_img = lr_hat.ndim == 4
    loss = criterion(
        lr_hat,
        lr_d,
        pred_img=lr_hat if use_img else None,
        target_img=lr_d if use_img else None,
    )
    return float(lambda_meas) * loss


def bicubic_upsample(lr: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Bicubic upsample LR to ``size`` (H, W). Used as Stage-B real ref (not HR)."""
    return F.interpolate(lr, size=size, mode="bicubic", align_corners=False)


def lf_anchor_l1(sr: torch.Tensor, ref: torch.Tensor, kernel: int) -> torch.Tensor:
    """Size-preserving avg-pool L1: ||AvgPool(sr) - AvgPool(ref)||_1."""
    k = int(kernel)
    if k < 3 or k % 2 == 0:
        raise ValueError(f"lf_kernel must be odd >= 3, got {k}")
    if sr.shape[-2:] != ref.shape[-2:]:
        raise RuntimeError(
            f"LF spatial mismatch: sr={tuple(sr.shape)} ref={tuple(ref.shape)}"
        )
    pad = k // 2
    sr_lf = F.avg_pool2d(sr, kernel_size=k, stride=1, padding=pad)
    ref_lf = F.avg_pool2d(ref, kernel_size=k, stride=1, padding=pad)
    return F.l1_loss(sr_lf, ref_lf)


def stage_b_real_losses_on_batch(
    sr_model: nn.Module,
    d_model: nn.Module,
    batch: Dict[str, Any],
    criterion: L1GradLoss,
    device: torch.device,
    *,
    lambda_meas: float,
    lambda_lf: float,
    lf_kernel: int,
    lambda_lpips_real: float,
    lpips_fn: Optional[nn.Module],
    query_chunk_size: int,
    lambda_antigrid: float = 0.0,
    antigrid_flat_frac: float = 0.2,
    antigrid_win: int = 16,
    meas_lr_side: Optional[int] = None,
    meas_center_crop: bool = False,
    d_device: Optional[torch.device] = None,
    return_sr: bool = False,
    meas_loss_fn: Optional[Any] = None,
    meas: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, ...]:
    """Real Stage-B terms with a single dense SR forward.

    Returns ``(L_meas, L_lf, L_lpips_real, L_antigrid)`` already λ-weighted.
    When ``return_sr=True``, appends dense ``sr`` and the LR used for meas
    (``lr_meas``) for the optional SF guardrail hook — does **not** change
    L_meas values.

    Ref for LF / real LPIPS is bicubic Up(LR), never HR_real.

    Volumetric: optional ``meas_lr_side`` crops LR before dense render (meas
    only). LF/LPIPS/antigrid remain 2D-only.

    ``d_device`` (Stage-B opt-in): D / L_meas on this device; crop + render
    and LF/LPIPS/antigrid stay on ``device``. No detach on ``SR.to(d_device)``.

    ``meas_loss_fn`` (opt-in, NPS-DP): callable ``(lr_hat, lr) -> loss`` that
    replaces the voxel ``criterion`` for the measurement term only (still
    λ_meas-weighted; same dense render, same D forward, grad flows to SR).
    Default ``None`` keeps the legacy L1 path bit-identical.

    ``meas`` (optional): if dual-anchor is enabled, this function **raises**
    instead of computing voxel L1.
    """
    if meas is not None:
        from pair_conditioned_measurement_dual_anchor import (
            assert_not_voxel_l1_when_dual_anchor,
        )

        assert_not_voxel_l1_when_dual_anchor(meas)
    d_dev = d_device if d_device is not None else device
    batch = _move_batch(batch, device)
    lr_full = batch["lr"]
    # Meas subcube (volumetric only) — do not affect 2D LF/LPIPS/antigrid path.
    if lr_full.ndim == 5:
        lr_meas = crop_lr_meas_subcube(
            lr_full,
            meas_lr_side,
            center=bool(meas_center_crop),
            origin=_meas_origin_from_batch(batch),
        )
    else:
        lr_meas = lr_full
    scale = _batch_scale_value(batch, default=float(getattr(sr_model, "scale", 4) or 4))
    scale_i = int(round(scale)) if abs(scale - round(scale)) < 1e-5 else None

    # Dense SR only for terms that need it. Volumetric Stage B typically uses
    # meas only; crop keeps HR ≤ meas_lr_side * scale (e.g. 24→96³).
    need_dense = (
        float(lambda_meas) > 0
        or (
            lr_full.ndim == 4
            and (
                float(lambda_lf) > 0
                or float(lambda_lpips_real) > 0
                or float(lambda_antigrid) > 0
            )
        )
    )
    sr = None
    if need_dense:
        # 2D: render from full LR (LF/LPIPS need full map). 3D meas: cropped LR.
        lr_for_sr = lr_meas if lr_full.ndim == 5 else lr_full
        if lr_for_sr.ndim == 5:
            hr_d, hr_h, hr_w = hr_dhw_from_lr_scale(lr_for_sr, scale)
            sr = render_dense_sr(
                sr_model,
                lr_for_sr,
                hr_h,
                hr_w,
                hr_d=hr_d,
                scale=scale_i,
                query_chunk_size=query_chunk_size,
            )
        else:
            hr_h, hr_w = hr_hw_from_lr_scale(lr_for_sr, scale)
            sr = render_dense_sr(
                sr_model,
                lr_for_sr,
                hr_h,
                hr_w,
                scale=scale_i,
                query_chunk_size=query_chunk_size,
            )

    zero = torch.zeros((), device=device, dtype=lr_full.dtype)
    lm = zero
    llf = zero
    llp = zero
    lag = zero

    if float(lambda_meas) > 0:
        assert sr is not None
        sr_d = sr.to(d_dev)
        lr_d = lr_meas.to(d_dev)
        lr_hat = forward_degradation_to_lr(
            d_model, sr_d, lr_d, query_chunk_size=query_chunk_size
        )
        if not _spatial_match(lr_hat, lr_d):
            raise RuntimeError(
                f"meas D/LR spatial mismatch: pred={tuple(lr_hat.shape)} "
                f"lr={tuple(lr_d.shape)}"
            )
        if meas_loss_fn is not None:
            lm = float(lambda_meas) * meas_loss_fn(lr_hat, lr_d)
        else:
            # Volumetric (5D): never pass dense maps (historical GradLoss no-op).
            # 2D may pass maps; PIN Stage-B uses L1OnlyLoss which ignores them.
            use_img = lr_hat.ndim == 4
            lm = float(lambda_meas) * criterion(
                lr_hat,
                lr_d,
                pred_img=lr_hat if use_img else None,
                target_img=lr_d if use_img else None,
            )

    # LF / real LPIPS / antigrid are 2D image helpers — skip on volumes.
    if lr_full.ndim == 4:
        assert sr is not None or not (
            float(lambda_lf) > 0
            or float(lambda_lpips_real) > 0
            or float(lambda_antigrid) > 0
        )
        need_ref = float(lambda_lf) > 0 or float(lambda_lpips_real) > 0
        ref = bicubic_upsample(lr_full, size=sr.shape[-2:]) if need_ref else None

        if float(lambda_lf) > 0:
            assert ref is not None and sr is not None
            llf = float(lambda_lf) * lf_anchor_l1(sr, ref, int(lf_kernel))

        if float(lambda_lpips_real) > 0:
            if lpips_fn is None:
                raise RuntimeError("lambda_lpips_real > 0 but lpips_fn is None")
            assert ref is not None and sr is not None
            llp = float(lambda_lpips_real) * lpips_fn(sr, ref)

        if float(lambda_antigrid) > 0:
            assert sr is not None
            lag = float(lambda_antigrid) * antigrid_fft_flat(
                sr,
                scale,
                flat_frac=float(antigrid_flat_frac),
                win=int(antigrid_win),
            )
    elif (
        float(lambda_lf) > 0
        or float(lambda_lpips_real) > 0
        or float(lambda_antigrid) > 0
    ):
        raise RuntimeError(
            "Stage-B LF/LPIPS/antigrid terms require 2D SR maps; "
            "disable them for volumetric 3D batches"
        )

    if return_sr:
        return lm, llf, llp, lag, sr, lr_meas
    return lm, llf, llp, lag


def synth_antigrid_on_pred(
    sr_model: nn.Module,
    batch: Dict[str, Any],
    pred: torch.Tensor,
    dense: bool,
    device: torch.device,
    *,
    lambda_antigrid: float,
    antigrid_flat_frac: float,
    antigrid_win: int,
    query_chunk_size: int,
) -> torch.Tensor:
    """Optional λ-weighted antigrid on synth dense SR (no-op when λ<=0)."""
    if float(lambda_antigrid) <= 0:
        return torch.zeros((), device=device)
    batch = _move_batch(batch, device)
    scale = _batch_scale_value(batch, default=float(getattr(sr_model, "scale", 4) or 4))
    if dense:
        sr = pred
    else:
        lr = batch["lr"]
        hr = batch["hr"]
        scale_i = int(round(scale)) if abs(scale - round(scale)) < 1e-5 else None
        if lr.ndim == 5:
            hr_d, hr_h, hr_w = int(hr.shape[-3]), int(hr.shape[-2]), int(hr.shape[-1])
            sr = render_dense_sr(
                sr_model,
                lr,
                hr_h,
                hr_w,
                hr_d=hr_d,
                scale=scale_i,
                query_chunk_size=query_chunk_size,
            )
        else:
            hr_h, hr_w = int(hr.shape[-2]), int(hr.shape[-1])
            sr = render_dense_sr(
                sr_model,
                lr,
                hr_h,
                hr_w,
                scale=scale_i,
                query_chunk_size=query_chunk_size,
            )
    if sr.ndim != 4:
        raise RuntimeError(
            "synth antigrid requires 2D dense SR (B,C,H,W); "
            f"got shape {tuple(sr.shape)}"
        )
    return float(lambda_antigrid) * antigrid_fft_flat(
        sr,
        scale,
        flat_frac=float(antigrid_flat_frac),
        win=int(antigrid_win),
    )

def synth_lpips_on_pred(
    sr_model: nn.Module,
    batch: Dict[str, Any],
    pred: torch.Tensor,
    target: torch.Tensor,
    dense: bool,
    device: torch.device,
    *,
    lambda_lpips_synth: float,
    lpips_fn: nn.Module,
    query_chunk_size: int,
) -> torch.Tensor:
    """λ-weighted synth LPIPS(SR, HR_syn). Uses dense maps (INR: dense render)."""
    if float(lambda_lpips_synth) <= 0:
        return torch.zeros((), device=device)
    if dense:
        pred_img, tgt_img = pred, target
    else:
        batch = _move_batch(batch, device)
        lr = batch["lr"]
        hr = batch["hr"]
        scale = _batch_scale_value(batch, default=float(getattr(sr_model, "scale", 4) or 4))
        scale_i = int(round(scale)) if abs(scale - round(scale)) < 1e-5 else None
        if lr.ndim == 5:
            hr_d, hr_h, hr_w = int(hr.shape[-3]), int(hr.shape[-2]), int(hr.shape[-1])
            pred_img = render_dense_sr(
                sr_model,
                lr,
                hr_h,
                hr_w,
                hr_d=hr_d,
                scale=scale_i,
                query_chunk_size=query_chunk_size,
            )
        else:
            hr_h, hr_w = int(hr.shape[-2]), int(hr.shape[-1])
            pred_img = render_dense_sr(
                sr_model,
                lr,
                hr_h,
                hr_w,
                scale=scale_i,
                query_chunk_size=query_chunk_size,
            )
        tgt_img = hr
    if pred_img.ndim != 4:
        raise RuntimeError(
            "synth LPIPS requires 2D dense maps (B,C,H,W); "
            f"got shape {tuple(pred_img.shape)}"
        )
    return float(lambda_lpips_synth) * lpips_fn(pred_img, tgt_img)


def run_measurement_training(
    cfg: Dict[str, Any],
    *,
    device: torch.device,
    out_dir: Path,
    build_optimizer,
    build_scheduler,
    batch_forward,
) -> None:
    """Full Stage A / Stage B training loop (opt-in measurement path)."""
    meas = validate_measurement_cfg(cfg)
    stage = meas["stage"]
    query_chunk = int(meas["query_chunk_size"])
    # Stage B (PIN SR): pure L1 only. Historical YAML ``loss.lambda_grad: 0.05``
    # never fired on 3D branches (dense maps were not passed), so GradLoss was a
    # documented no-op bug — do not activate it by wiring dense maps.
    if stage == "sr":
        criterion: nn.Module = L1OnlyLoss()
    else:
        criterion = L1GradLoss(
            lambda_grad=float(cfg.get("loss", {}).get("lambda_grad", 0.0))
        )
    tcfg = cfg.get("train", {})
    ddp_on = bool(tcfg.get("ddp", False))
    ddp_rank, ddp_world = 0, 1
    train_bs_override = None
    if ddp_on:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "train.ddp=true requires torchrun with NCCL "
                "(process group is not initialized)."
            )
        ddp_rank = int(dist.get_rank())
        ddp_world = int(dist.get_world_size())
        if stage == "degradation":
            # Stage A: YAML train.batch_size is GLOBAL.
            train_bs_override = stage_a_per_gpu_batch(
                int(tcfg.get("batch_size", 1)), ddp_world
            )
        # Stage B: YAML train.batch_size is per-GPU (1 → global 2 at nproc=2).
    is_main = (not ddp_on) or ddp_rank == 0
    loaders = build_measurement_loaders(
        cfg,
        train_drop_last=ddp_on,
        train_batch_size=train_bs_override,
        ddp_world_size=ddp_world if ddp_on else 1,
        ddp_rank=ddp_rank,
    )

    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp) if use_amp else None
    epochs = int(tcfg.get("epochs", 2))
    max_iters = tcfg.get("iters_per_epoch", None)
    if max_iters is not None:
        max_iters = int(max_iters)
    # Opt-in early stop by optimizer updates (smoke); default None → epoch math unchanged.
    max_updates = tcfg.get("max_updates", None)
    if max_updates is not None:
        max_updates = int(max_updates)
        if max_updates < 1:
            raise ValueError(f"train.max_updates must be >= 1 when set, got {max_updates}")
    grad_clip = float(tcfg.get("grad_clip", 0.0))

    history = []
    best_val = float("inf")

    if stage == "degradation":
        d_model = build_degradation(cfg).to(device)
        dcfg_a = meas.get("degradation") or {}
        init_ckpt = dcfg_a.get("init_ckpt") if isinstance(dcfg_a, dict) else None
        if init_ckpt:
            load_degradation_checkpoint(init_ckpt, d_model, map_location=device)
        lambda_margin_val = float(meas.get("lambda_margin", 0.0))
        margin_on = lambda_margin_val > 0
        if ddp_on:
            if margin_on:
                install_outer_reentrant_checkpoint(d_model)
            local_rank = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
            d_model = DistributedDataParallel(
                d_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            global_bs = int(tcfg.get("batch_size", 1))
            if is_main:
                print(
                    f"ddp=True backend=nccl n_gpu={ddp_world} "
                    f"global_batch={global_bs} per_gpu={global_bs // ddp_world}"
                )
        core = unwrap_module(d_model)
        n_params = count_parameters(core)
        if is_main:
            if init_ckpt:
                print(f"loaded init_ckpt={init_ckpt} D params={n_params}")
            print(
                f"measurement.stage=degradation D params={n_params} device={device} "
                f"name={type(core).__name__}"
            )
        # Stage A uses train.lr / train optimizer for D (primary trainee).
        # Prefer measurement.lambda_grad when set; else loss.lambda_grad (A0 path).
        if "lambda_grad" in meas and meas["lambda_grad"] is not None:
            lambda_grad_a = float(meas["lambda_grad"])
        else:
            lambda_grad_a = float(cfg.get("loss", {}).get("lambda_grad", 0.0))
        criterion = L1GradLoss(lambda_grad=lambda_grad_a)
        degrade_kw = _stage_a_loss_kwargs(meas)
        lambda_margin_val = float(meas.get("lambda_margin", 0.0))
        margin_val = float(meas.get("margin", 0.03))
        best_ckpt_min_gap = meas.get("best_ckpt_min_gap")
        margin_on = lambda_margin_val > 0
        optimizer = build_optimizer(d_model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
        # Track which epochs were last written to best ckpt files.
        saved_best_epoch: Optional[int] = None
        saved_best_pos_epoch: Optional[int] = None
        sel: Dict[str, Any] = select_stage_a_best(
            [],
            lambda_margin=lambda_margin_val,
            margin=margin_val,
            best_ckpt_min_gap=best_ckpt_min_gap,
        )

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            d_model.train()
            train_sampler = getattr(loaders["train_real"], "sampler", None)
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch)
            total = 0.0
            total_pos = 0.0
            sum_e_pos = 0.0
            sum_e_neg = 0.0
            sum_e_neg_noise = 0.0
            sum_e_neg_grid = 0.0
            sum_gap = 0.0
            sum_gap_noise = 0.0
            sum_gap_grid = 0.0
            sum_gap_min = 0.0
            sum_bone_frac = 0.0
            n = 0
            n_gap = 0
            for i, batch in enumerate(loaders["train_real"]):
                if max_iters is not None and i >= max_iters:
                    break
                optimizer.zero_grad(set_to_none=True)
                if use_amp and scaler is not None:
                    with autocast():
                        loss, info = degrade_loss_on_batch(
                            d_model,
                            batch,
                            criterion,
                            device,
                            **degrade_kw,
                        )
                    scaler.scale(loss).backward()
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(d_model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss, info = degrade_loss_on_batch(
                        d_model,
                        batch,
                        criterion,
                        device,
                        **degrade_kw,
                    )
                    loss.backward()
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(d_model.parameters(), grad_clip)
                    optimizer.step()
                if epoch == 1 and is_main and (
                    i == 0 or (max_iters is not None and int(max_iters) <= 8)
                ):
                    tag = "first_step" if i == 0 else f"step={i}"
                    print(
                        f"{tag} loss={info.get('loss')} loss_pos={info.get('loss_pos')} "
                        f"e_pos={info.get('e_pos')} gap_noise={info.get('gap_noise')} "
                        f"gap_grid={info.get('gap_grid')} gap_min={info.get('gap_min')} "
                        f"bone_frac={info.get('bone_frac')}",
                        flush=True,
                    )
                total += float(loss.item())
                total_pos += float(info["loss_pos"])
                if margin_on:
                    if "bone_frac" in info:
                        sum_bone_frac += float(info["bone_frac"])
                    if "gap_grid" in info:
                        sum_e_pos += float(info.get("e_pos", 0.0))
                        sum_e_neg += float(info.get("e_neg", 0.0))
                        sum_e_neg_noise += float(info.get("e_neg_noise", 0.0))
                        sum_e_neg_grid += float(info.get("e_neg_grid", 0.0))
                        sum_gap += float(info.get("gap", 0.0))
                        sum_gap_noise += float(info.get("gap_noise", 0.0))
                        sum_gap_grid += float(info.get("gap_grid", 0.0))
                        sum_gap_min += float(info.get("gap_min", 0.0))
                        n_gap += 1
                n += 1

            # Val — best-ckpt uses mean λ_degrade * L_pos (not full L_A),
            # optionally gap_min-constrained when lambda_margin > 0.
            # Rank 0 only, unwrapped core (val batch_size=1). Other ranks wait.
            d_model.eval()
            v_total = 0.0
            v_pos = 0.0
            v_e_pos = 0.0
            v_e_neg = 0.0
            v_e_neg_noise = 0.0
            v_e_neg_grid = 0.0
            v_gap = 0.0
            v_gap_noise = 0.0
            v_gap_grid = 0.0
            v_gap_min = 0.0
            v_bone_frac = 0.0
            v_n = 0
            v_n_gap = 0
            if is_main:
                with torch.no_grad():
                    for i, batch in enumerate(loaders["val_real"]):
                        if max_iters is not None and i >= max_iters:
                            break
                        vloss, vinfo = degrade_loss_on_batch(
                            core,
                            batch,
                            criterion,
                            device,
                            **degrade_kw,
                        )
                        v_total += float(vloss.item())
                        v_pos += float(vinfo["loss_pos"])
                        if margin_on:
                            if "bone_frac" in vinfo:
                                v_bone_frac += float(vinfo["bone_frac"])
                            if "gap_grid" in vinfo:
                                v_e_pos += float(vinfo.get("e_pos", 0.0))
                                v_e_neg += float(vinfo.get("e_neg", 0.0))
                                v_e_neg_noise += float(vinfo.get("e_neg_noise", 0.0))
                                v_e_neg_grid += float(vinfo.get("e_neg_grid", 0.0))
                                v_gap += float(vinfo.get("gap", 0.0))
                                v_gap_noise += float(vinfo.get("gap_noise", 0.0))
                                v_gap_grid += float(vinfo.get("gap_grid", 0.0))
                                v_gap_min += float(vinfo.get("gap_min", 0.0))
                                v_n_gap += 1
                        v_n += 1
            if scheduler is not None:
                scheduler.step()
            if is_main:
                val_loss = v_pos / max(1, v_n)
                row = {
                    "epoch": epoch,
                    "loss": total / max(1, n),
                    "val_loss": val_loss,
                    "loss_degrade": total / max(1, n),
                    "loss_pos": total_pos / max(1, n),
                    "val_loss_pos": val_loss,
                    "val_loss_total": v_total / max(1, v_n),
                    "lr": optimizer.param_groups[0]["lr"],
                    "seconds": round(time.time() - t0, 3),
                }
                if margin_on:
                    den = max(1, n)
                    gden = max(1, n_gap)
                    vden = max(1, v_n)
                    vgden = max(1, v_n_gap)
                    row["bone_frac"] = sum_bone_frac / den
                    row["e_pos"] = sum_e_pos / gden
                    row["e_neg"] = sum_e_neg / gden
                    row["e_neg_noise"] = sum_e_neg_noise / gden
                    row["e_neg_grid"] = sum_e_neg_grid / gden
                    row["gap"] = sum_gap / gden
                    row["gap_noise"] = sum_gap_noise / gden
                    row["gap_grid"] = sum_gap_grid / gden
                    row["gap_min"] = sum_gap_min / gden
                    row["val_bone_frac"] = v_bone_frac / vden
                    row["val_e_pos"] = v_e_pos / vgden
                    row["val_e_neg"] = v_e_neg / vgden
                    row["val_e_neg_noise"] = v_e_neg_noise / vgden
                    row["val_e_neg_grid"] = v_e_neg_grid / vgden
                    row["val_gap"] = v_gap / vgden
                    row["val_gap_noise"] = v_gap_noise / vgden
                    row["val_gap_grid"] = v_gap_grid / vgden
                    row["val_gap_min"] = v_gap_min / vgden
                history.append(row)
                append_csv(out_dir / "curves.csv", row)
                print(row)

                sel = select_stage_a_best(
                    history,
                    lambda_margin=lambda_margin_val,
                    margin=margin_val,
                    best_ckpt_min_gap=best_ckpt_min_gap,
                )
                meta = {
                    "params": n_params,
                    "val_loss": val_loss,
                    "measurement_stage": "degradation",
                    "best_ckpt_metric": sel["best_ckpt_metric"],
                    "best_epoch": sel["best_epoch"],
                    "best_val_gap": sel["best_val_gap"],
                    "best_val_gap_min": sel["best_val_gap_min"],
                    "best_val_loss_pos": sel["best_val_loss_pos"],
                    "fallback_used": sel["fallback_used"],
                    "gap_thr": sel["gap_thr"],
                }
                save_checkpoint(
                    out_dir / "ckpt_last.pt",
                    core,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    meta=meta,
                    degradation=core,
                )

                # Unconstrained best L_pos → ckpt_best_pos (margin runs) / ckpt_best (A0).
                if sel["best_pos_epoch"] == epoch and epoch != saved_best_pos_epoch:
                    saved_best_pos_epoch = epoch
                    pos_meta = {
                        **meta,
                        "role": "best_pos",
                        "best_val_loss": sel["best_pos_val_loss_pos"],
                        "best_epoch": sel["best_pos_epoch"],
                        "best_val_gap": sel["best_pos_val_gap"],
                        "best_val_loss_pos": sel["best_pos_val_loss_pos"],
                        "best_ckpt_metric": "val_loss_pos",
                    }
                    if margin_on:
                        save_checkpoint(
                            out_dir / "ckpt_best_pos.pt",
                            core,
                            optimizer,
                            scheduler,
                            epoch=epoch,
                            meta=pos_meta,
                            degradation=core,
                        )
                        print(
                            f"  saved ckpt_best_pos.pt "
                            f"(val_loss_pos={sel['best_pos_val_loss_pos']:.6f})"
                        )
                    else:
                        best_val = float(sel["best_val_loss_pos"])
                        saved_best_epoch = epoch
                        save_checkpoint(
                            out_dir / "ckpt_best.pt",
                            core,
                            optimizer,
                            scheduler,
                            epoch=epoch,
                            meta={**pos_meta, "role": "best"},
                            degradation=core,
                        )
                        print(f"  saved ckpt_best.pt (val_loss={best_val:.6f})")

                # Gap-constrained best (only when an eligible epoch exists; no mid-run fallback).
                if (
                    margin_on
                    and not sel["fallback_used"]
                    and sel["best_epoch"] == epoch
                    and epoch != saved_best_epoch
                ):
                    saved_best_epoch = epoch
                    best_val = float(sel["best_val_loss_pos"])
                    save_checkpoint(
                        out_dir / "ckpt_best.pt",
                        core,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        meta={
                            **meta,
                            "role": "best",
                            "best_val_loss": best_val,
                        },
                        degradation=core,
                    )
                    print(
                        f"  saved ckpt_best.pt "
                        f"(val_loss_pos={best_val:.6f}, "
                        f"val_gap_min={sel['best_val_gap_min']:.6f}, "
                        f"val_gap={sel['best_val_gap']:.6f}, "
                        f"gap_thr={sel['gap_thr']})"
                    )
            if ddp_on:
                dist.barrier()

        # End-of-run: if margin never reached gap_thr, fall back to best L_pos.
        if is_main:
            if margin_on and sel.get("fallback_used"):
                gap_thr_msg = sel.get("gap_thr")
                print(
                    "WARNING: Stage-A best-ckpt fallback — no epoch reached "
                    f"eligibility gap >= gap_thr={gap_thr_msg} "
                    f"(prefer min(val_gap_noise, val_gap_grid); "
                    f"val_gap_min is mean of per-sample mins, secondary); "
                    f"ckpt_best.pt = unconstrained best val_loss_pos "
                    f"(epoch={sel['best_epoch']}, val_loss_pos={sel['best_val_loss_pos']:.6f})."
                )
                src = out_dir / "ckpt_best_pos.pt"
                dst = out_dir / "ckpt_best.pt"
                if src.is_file():
                    shutil.copy2(src, dst)
                best_val = float(sel["best_val_loss_pos"])
                saved_best_epoch = sel["best_epoch"]
            elif margin_on and not sel.get("fallback_used"):
                best_val = float(sel["best_val_loss_pos"])
            elif not margin_on:
                best_val = (
                    float(sel["best_val_loss_pos"])
                    if sel["best_epoch"] is not None
                    else best_val
                )

            save_json(out_dir / "history.json", history)
            save_json(
                out_dir / "best_checkpoint.json",
                {
                    "best_ckpt_metric": sel["best_ckpt_metric"],
                    "best_epoch": sel["best_epoch"],
                    "best_val_gap": sel["best_val_gap"],
                    "best_val_gap_min": sel["best_val_gap_min"],
                    "best_val_loss_pos": sel["best_val_loss_pos"],
                    "best_pos_epoch": sel["best_pos_epoch"],
                    "best_pos_val_loss_pos": sel["best_pos_val_loss_pos"],
                    "best_pos_val_gap": sel["best_pos_val_gap"],
                    "best_pos_val_gap_min": sel["best_pos_val_gap_min"],
                    "fallback_used": sel["fallback_used"],
                    "gap_thr": sel["gap_thr"],
                },
            )
            print(
                f"done -> {out_dir} best_val_loss={best_val} "
                f"metric={sel['best_ckpt_metric']} epoch={sel['best_epoch']} "
                f"fallback={sel['fallback_used']}"
            )
        if ddp_on:
            dist.barrier()
        return

    # ---- Stage SR ----
    # Stage B uses L1OnlyLoss (GradLoss removed / historically a 3D no-op).
    sr_device = device
    d_dev, mp_on = _resolve_stage_b_d_device(meas, sr_device)
    sr_model = build_model(cfg).to(sr_device)
    # Complete resume (train.resume) takes precedence over weights-only resume_ckpt.
    complete_resume = _resolve_train_resume(cfg)
    resume_ckpt = None if complete_resume else _resolve_resume_ckpt(cfg)
    if resume_ckpt:
        load_checkpoint(resume_ckpt, sr_model, map_location=sr_device)
        if is_main or ddp_on:
            print(
                f"resume_ckpt weights-only (no opt/sched/scaler) from {resume_ckpt}",
                flush=True,
            )
    d_model = build_degradation(cfg).to(d_dev)
    dcfg = meas.get("degradation") or {}
    ckpt_path = dcfg.get("ckpt") if isinstance(dcfg, dict) else None
    if ckpt_path:
        load_degradation_checkpoint(ckpt_path, d_model, map_location=d_dev)
        print(f"loaded D from {ckpt_path}", flush=True)
    elif not bool(meas.get("allow_untrained_d", False)):
        raise ValueError("internal: missing D ckpt after validation")

    freeze_d = bool(meas.get("freeze_d", True))
    if freeze_d:
        freeze_degradation(d_model)
        d_optimizer = None
        d_scheduler = None
    else:
        unfreeze_degradation(d_model)
        d_optimizer = build_d_optimizer(d_model, cfg)
        d_scheduler = build_d_scheduler(d_optimizer, cfg)

    da_manual_ddp = False
    if ddp_on:
        if mp_on:
            raise RuntimeError(_DDP_STAGE_B_MP_MSG)
        local_rank = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
        # Dual-anchor dense render uses gen_feat/query, not DDP.forward, so the
        # autograd reducer still fires on backward. Different copy-hinge graphs
        # across ranks then deadlock NCCL (A6 used the *same* crop on both
        # ranks, so the reducer never saw unused-param mismatch). Broadcast
        # once and allreduce grads manually — do not wrap.
        da_manual_ddp = bool(
            (meas.get("pair_conditioned_measurement_dual_anchor") or {}).get("enabled")
        )
        if da_manual_ddp:
            for p in sr_model.parameters():
                dist.broadcast(p.data, src=0)
            for b in sr_model.buffers():
                dist.broadcast(b.data, src=0)
        else:
            sr_model = DistributedDataParallel(
                sr_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
                broadcast_buffers=False,
            )
        per_gpu = int(tcfg.get("batch_size", 1))
        print(
            f"ddp=True backend=nccl n_gpu={ddp_world} "
            f"global_batch={per_gpu * ddp_world} per_gpu={per_gpu} "
            f"wrap={'manual_broadcast' if da_manual_ddp else 'DistributedDataParallel'}",
            flush=True,
        )
    sr_core = unwrap_module(sr_model)
    n_params = count_parameters(sr_core)
    if is_main or ddp_on:
        print(
            f"measurement.stage=sr SR params={n_params} freeze_d={freeze_d} device={device}"
            + (
                f" meas_lr_side={meas.get('meas_lr_side')}"
                if meas.get("meas_lr_side") is not None
                else ""
            )
            + (f" sr_device={sr_device} d_device={d_dev}" if mp_on else "")
            + (f" ddp={bool(ddp_on)}" if ddp_on else "")
        )
    # Fresh opt / sched (scaler created above). Complete ``train.resume`` restores
    # Adam + CosineAnnealingLR + GradScaler; weights-only resume_ckpt does not.
    optimizer = build_optimizer(sr_model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    start_epoch = 1
    resume_global_step = 0
    if complete_resume:
        ckpt_resume = load_checkpoint(
            complete_resume,
            sr_core,
            optimizer,
            scheduler,
            map_location=sr_device,
            scaler=scaler,
        )
        start_epoch = int(ckpt_resume.get("epoch", 0)) + 1
        meta_r = ckpt_resume.get("meta") or {}
        if not isinstance(meta_r, dict):
            meta_r = {}
        resume_global_step = int(meta_r.get("global_step", 0) or 0)
        if "best_val_loss" in meta_r and meta_r["best_val_loss"] is not None:
            try:
                best_val = float(meta_r["best_val_loss"])
            except (TypeError, ValueError):
                pass
        elif meta_r.get("val_loss") is not None:
            # Seed best_val from last epoch val so we do not clobber ckpt_best.
            try:
                best_val = min(best_val, float(meta_r["val_loss"]))
            except (TypeError, ValueError):
                pass
        _rng_blob = (
            meta_r.get("rng") if isinstance(meta_r.get("rng"), dict) else None
        )
        if _rng_blob is None:
            if is_main or ddp_on:
                print(
                    "WARNING: train.resume ckpt missing meta.rng; "
                    "proceeding without RNG restore",
                    flush=True,
                )
        else:
            _restore_rng_state(_rng_blob)
        # Re-broadcast weights after load so manual-DDP ranks stay bitwise aligned.
        if ddp_on and da_manual_ddp:
            for p in sr_model.parameters():
                dist.broadcast(p.data, src=0)
            for b in sr_model.buffers():
                dist.broadcast(b.data, src=0)
        if is_main or ddp_on:
            print(
                f"train.resume complete from {complete_resume} "
                f"ckpt_epoch={int(ckpt_resume.get('epoch', 0))} "
                f"start_epoch={start_epoch} global_step={resume_global_step} "
                f"sched_last_epoch={getattr(scheduler, 'last_epoch', None)} "
                f"lr={optimizer.param_groups[0]['lr']:.8g} "
                f"scaler_scale="
                f"{float(scaler.get_scale()) if scaler is not None else None}",
                flush=True,
            )

    exp_cfg = cfg.get("experiment") or {}
    if not isinstance(exp_cfg, dict):
        exp_cfg = {}
    metrics_dir = exp_cfg.get("metrics_dir")
    figures_dir = exp_cfg.get("figures_dir")
    traj_path = exp_cfg.get("trajectory_path")
    if traj_path is None and metrics_dir:
        traj_path = str(Path(metrics_dir) / "training_trajectory.jsonl")
    log_trajectory = bool(exp_cfg.get("log_trajectory", traj_path is not None))
    qa_steps_cfg = exp_cfg.get("qa_steps")
    qa_steps: Sequence[int] = (
        tuple(int(s) for s in qa_steps_cfg)
        if qa_steps_cfg is not None
        else (0, 250, 500, 750, 1000)
    )
    batch_hash_n = int(exp_cfg.get("batch_hash_first_n", 0) or 0)
    batch_hash_tmpl = exp_cfg.get("batch_hash_path")
    if batch_hash_tmpl is None and metrics_dir and batch_hash_n > 0:
        batch_hash_tmpl = str(
            Path(metrics_dir) / f"batch_hashes_rank{ddp_rank}.jsonl"
        )
    elif isinstance(batch_hash_tmpl, str) and "{rank}" in batch_hash_tmpl:
        batch_hash_tmpl = batch_hash_tmpl.format(rank=ddp_rank)
    batch_hash_path = Path(batch_hash_tmpl) if batch_hash_tmpl else None
    geo_assert_path = exp_cfg.get("geometry_assert_path")
    if geo_assert_path is None and metrics_dir:
        geo_assert_path = str(Path(metrics_dir) / "geometry_assert.json")
    ckpt_every = tcfg.get("ckpt_every")
    if ckpt_every is not None:
        ckpt_every = int(ckpt_every)
        if ckpt_every < 1:
            raise ValueError(f"train.ckpt_every must be >= 1 when set, got {ckpt_every}")
    ckpt_epoch_planned = planned_ckpt_epochs(tcfg, epochs)
    ckpt_always_last = True
    _ckpt_sched = tcfg.get("ckpt_schedule")
    if isinstance(_ckpt_sched, dict):
        ckpt_always_last = bool(_ckpt_sched.get("always_last", True))
    if is_main and ckpt_epoch_planned:
        planned_str = ",".join(str(e) for e in sorted(ckpt_epoch_planned))
        print(
            f"planned ckpt_epoch saves (epochs={epochs}): {planned_str}",
            flush=True,
        )

    if batch_hash_path is not None and (is_main or ddp_on):
        print(
            f"batch_hash first_n={batch_hash_n} -> {batch_hash_path}",
            flush=True,
        )

    lambda_synth = float(meas["lambda_synth"])
    lambda_meas = float(meas["lambda_meas"])
    lambda_lf = float(meas["lambda_lf"])
    lf_kernel = int(meas["lf_kernel"])
    lambda_lpips_synth = float(meas["lambda_lpips_synth"])
    lambda_lpips_real = float(meas["lambda_lpips_real"])
    lambda_antigrid = float(meas["lambda_antigrid"])
    antigrid_flat_frac = float(meas["antigrid_flat_frac"])
    antigrid_win = int(meas["antigrid_win"])
    meas_lr_side = meas.get("meas_lr_side")
    if meas_lr_side is not None:
        meas_lr_side = int(meas_lr_side)
    use_synth = lambda_synth > 0 or lambda_lpips_synth > 0
    use_real = (
        lambda_meas > 0
        or lambda_lf > 0
        or lambda_lpips_real > 0
        or lambda_antigrid > 0
    )

    lpips_fn: Optional[nn.Module] = None
    if lambda_lpips_synth > 0 or lambda_lpips_real > 0:
        lpips_fn = LPIPSLoss().to(device)

    # Opt-in NPS-discrepancy barrier for L_meas (measurement.noise_discrepancy).
    # Default off → legacy voxel L1 criterion path, bit-identical.
    nd_cfg = meas.get("noise_discrepancy") or {}
    npsdp_on = bool(nd_cfg.get("enabled"))
    npsdp_table = npsdp_mach = None
    npsdp_beta = 0.1
    npsdp_stats_path: Optional[Path] = None
    _npsdp_last: List[Optional[Dict[str, Any]]] = [None]
    if npsdp_on:
        from nps_dp import (
            BandMachinery,
            CalibrationTable,
            npsdp_meas_loss_and_stats,
            vol_names_from_batch,
        )

        if meas_lr_side is None:
            raise ValueError("noise_discrepancy requires meas_lr_side")
        npsdp_table = CalibrationTable(nd_cfg["calibration"])
        npsdp_mach = BandMachinery(int(meas_lr_side), d_dev)
        npsdp_beta = float(nd_cfg.get("huber_beta", 0.1))
        if metrics_dir:
            npsdp_stats_path = Path(metrics_dir) / f"npsdp_stats_rank{ddp_rank}.jsonl"
            npsdp_stats_path.parent.mkdir(parents=True, exist_ok=True)
        if is_main:
            print(
                f"npsdp enabled beta={npsdp_beta} "
                f"calibration={nd_cfg['calibration']}",
                flush=True,
            )

    def _npsdp_loss_fn_for_batch(rbatch: Dict[str, Any]):
        """Per-batch measurement loss callback (volume-specific tau)."""
        if not npsdp_on:
            return None
        assert npsdp_table is not None and npsdp_mach is not None
        names = vol_names_from_batch(rbatch, npsdp_table)
        mus, taus, raws = [], [], []
        for nm in names:
            mu, tau, raw, _pooled = npsdp_table.lookup(nm, allow_pooled=False)
            mus.append(mu)
            taus.append(tau)
            raws.append(raw)
        mu_t = torch.tensor(mus, dtype=torch.float32)
        tau_t = torch.stack(taus, dim=0)
        raw_t = torch.tensor(raws, dtype=torch.float32)

        def _fn(lr_hat: torch.Tensor, lr_d: torch.Tensor) -> torch.Tensor:
            loss, stats = npsdp_meas_loss_and_stats(
                lr_hat, lr_d, mach=npsdp_mach, mu_v=mu_t, tau_vb=tau_t,
                tau_raw_v=raw_t, beta=npsdp_beta,
            )
            stats["vol"] = names[0] if len(names) == 1 else names
            _npsdp_last[0] = stats
            return loss

        return _fn

    # Opt-in pair-conditioned measurement (L_pair + L_obs + L_sf). Default off.
    pcm_cfg = meas.get("pair_conditioned_measurement") or {}
    pcm_on = bool(pcm_cfg.get("enabled"))
    pcm_mach = None
    pcm_scales = None
    pcm_weights: Dict[str, float] = {}
    pcm_sf_model = None
    pcm_sf_spatial: Optional[Dict[str, float]] = None
    pcm_stats_path: Optional[Path] = None
    pcm_beta_obs = 0.1
    pcm_beta_sf = 1.0
    pcm_replay_gain = 1.0
    if pcm_on:
        from nps_dp import BandMachinery
        from pair_conditioned_measurement import (
            PairConditionedScales,
            load_scales_dict,
            load_weights_dict,
        )
        from scripts.pin_sf_guardrail.prior import load_frozen_sf_prior

        if npsdp_on:
            raise RuntimeError("internal: pcm_on with npsdp_on should be rejected in cfg")
        if meas_lr_side is None:
            raise ValueError("pair_conditioned_measurement requires meas_lr_side")
        pcm_mach = BandMachinery(int(meas_lr_side), d_dev)
        pcm_scales = PairConditionedScales(
            load_scales_dict(pcm_cfg.get("scales_manifest"))
        ).to(d_dev)
        pcm_weights = load_weights_dict(pcm_cfg.get("weights_manifest"))
        pcm_beta_obs = float(pcm_cfg.get("huber_beta_obs", 0.1))
        pcm_beta_sf = float(pcm_cfg.get("huber_beta_sf", 1.0))
        pcm_replay_gain = float(pcm_cfg.get("replay_gain", 1.0))
        se = pcm_cfg.get("structural_envelope") or {}
        if bool(se.get("enabled", True)):
            ckpt = se.get("checkpoint", "assets/structural_diagnostic_v1.pt")
            banks = None
            seed_sf = int(se.get("seed", 2))
            pcm_sf_model, pcm_sf_spatial = load_frozen_sf_prior(
                checkpoint=ckpt,
                banks_dir=banks,
                seed=seed_sf,
                device=device,
                map_location="cpu",
            )
            pcm_sf_model.eval()
            for p in pcm_sf_model.parameters():
                p.requires_grad_(False)
        if metrics_dir:
            pcm_stats_path = Path(metrics_dir) / f"pcm_stats_rank{ddp_rank}.jsonl"
            pcm_stats_path.parent.mkdir(parents=True, exist_ok=True)
        if is_main:
            print(
                f"pair_conditioned_measurement enabled "
                f"w=({pcm_weights['w_pair']:.4g},{pcm_weights['w_obs']:.4g},"
                f"{pcm_weights['w_sf']:.4g}) replay_gain={pcm_replay_gain} "
                f"beta_obs={pcm_beta_obs} beta_sf={pcm_beta_sf}",
                flush=True,
            )

    # Exclusive dual-anchor (default off). If enabled, MUST run that branch
    # or raise — never voxel L1.
    da_cfg = meas.get("pair_conditioned_measurement_dual_anchor") or {}
    da_on = bool(da_cfg.get("enabled"))
    da_mach = None
    da_scales = None
    da_sf_model = None
    da_sf_spatial: Optional[Dict[str, float]] = None
    da_stats_path: Optional[Path] = None
    da_cap_applied = 0
    da_cap_steps = 0
    da_nonfinite_g_steps = 0
    # V3 §4: mutable S_safe state (P-FP16 path). Synced / halved on safety overflow.
    da_s_safe = float((da_cfg.get("safety_grad_scale", 1) if da_on else 1) or 1)
    da_copy_tracker = None
    da_epoch_alphas: list = []
    da_epoch_copy_active = 0
    da_val_alphas: list = []
    if da_on:
        from nps_dp import BandMachinery
        from pair_conditioned_measurement import (
            PairConditionedScales,
            load_scales_dict,
        )
        from pair_conditioned_measurement_dual_anchor import (
            resolve_meas_dispatch,
        )
        from scripts.pin_sf_guardrail.prior import load_frozen_sf_prior

        if resolve_meas_dispatch(meas) != "dual_anchor":
            raise RuntimeError("internal: da_on but dispatch is not dual_anchor")
        if npsdp_on or pcm_on:
            raise RuntimeError("internal: dual_anchor stacked with pcm/npsdp")
        if meas_lr_side is None:
            raise ValueError("pair_conditioned_measurement_dual_anchor requires meas_lr_side")
        if not use_real:
            raise ValueError(
                "pair_conditioned_measurement_dual_anchor.enabled requires "
                "lambda_meas > 0 (real branch)"
            )
        da_mach = BandMachinery(int(meas_lr_side), d_dev)
        da_scales = PairConditionedScales(
            load_scales_dict(None, explicit={"s_sf": da_cfg["sf"]["s_sf_ref"], "s_b": da_cfg["energy"]["s_b"]})
        ).to(d_dev)
        se = da_cfg.get("structural") or da_cfg.get("sf") or {}
        if bool(se.get("enabled", True)):
            ckpt = se.get("checkpoint", "assets/structural_diagnostic_v1.pt")
            banks = None
            seed_sf = int(se.get("seed", 2))
            da_sf_model, da_sf_spatial = load_frozen_sf_prior(
                checkpoint=ckpt,
                banks_dir=banks,
                seed=seed_sf,
                device=device,
                map_location="cpu",
            )
            da_sf_model.eval()
            for p in da_sf_model.parameters():
                p.requires_grad_(False)
        if metrics_dir:
            da_stats_path = Path(metrics_dir) / f"dual_anchor_stats_rank{ddp_rank}.jsonl"
            da_stats_path.parent.mkdir(parents=True, exist_ok=True)
        from pair_conditioned_measurement_dual_anchor import (
            new_copy_hardstop_tracker,
        )

        # Copy-safety POLICY (locked thresholds):
        # per-crop safe_copy hinge activates ABOVE warning; do NOT hard-stop
        # because one crop exceeds hard (acceptable-ref max already does).
        # Hard-stop only if val median α̂ ≥ warning for two consecutive fixed
        # evaluations OR val p90 α̂ ≥ hard for two consecutive fixed
        # evaluations. Log activation fraction + α̂ trajectory. Never retune
        # thresholds on object-eval / test volumes.
        da_copy_tracker = new_copy_hardstop_tracker()
        if is_main:
            print(
                "pair_conditioned_measurement_dual_anchor enabled "
                f"c_HR={da_cfg.get('c_HR')} c_LR={da_cfg.get('c_LR')} "
                f"lr_anchor={bool((da_cfg.get('lr_anchor') or {}).get('enabled', True))} "
                f"cap_ratio={da_cfg.get('cap_ratio')} "
                f"h_real_amp_dtype={da_cfg.get('h_real_amp_dtype', 'bf16')} "
                f"safety_grad_scale={da_cfg.get('safety_grad_scale', 1)} "
                f"h_real_query_chunk={da_cfg.get('h_real_query_chunk')} "
                f"copy_warning={da_cfg.get('copy', {}).get('warning_threshold')} "
                f"copy_hard={da_cfg.get('copy', {}).get('hard_threshold')} "
                f"accum={da_cfg.get('gradient_accumulation', 1)} "
                "(dispatch=dual_anchor; voxel L1 forbidden; "
                "copy hinge>warning; no single-crop hard-stop; "
                "accum sums g_dense/g_safe then caps once; "
                "phased H_real/H_replay graphs)",
                flush=True,
            )

    # Fixed Femur_74 val sentinel panel (training-/test-excluded).
    da_panel_crops: Optional[List[Dict[str, Any]]] = None
    da_panel_meta: Optional[Dict[str, Any]] = None
    da_panel_cfg: Dict[str, Any] = {}
    if da_on:
        da_panel_cfg = dict(da_cfg.get("fixed_val_panel") or {})
        if bool(da_panel_cfg.get("enabled", True)):
            from scripts.lmeas_dual_anchor.fixed_val_panel import (
                load_fixed_panel_crops,
                load_fixed_panel_spec,
            )

            _pspec = load_fixed_panel_spec(da_panel_cfg.get("sentinel_path"), dataset_root=cfg["data"]["root"])
            da_panel_crops, da_panel_meta = load_fixed_panel_crops(
                _pspec,
                max_crops=da_panel_cfg.get("max_crops"),
            )
            if is_main:
                print(
                    "fixed_val_panel loaded "
                    f"n_crops={da_panel_meta.get('n_crops')} "
                    f"panel_hash={da_panel_meta.get('panel_hash')} "
                    f"split=val training_excluded=True test_excluded=True",
                    flush=True,
                )
                if metrics_dir:
                    save_json(
                        Path(metrics_dir) / "fixed_val_panel_manifest.json",
                        da_panel_meta,
                    )

    synth_iter = _cycle(loaders["train_synth"]) if use_synth else None
    real_iter = _cycle(loaders["train_real"]) if use_real else None

    def _sync_sr_grads() -> None:
        if ddp_on:
            _ddp_average_gradients(sr_model, ddp_world)

    def _run_da_fixed_panel(
        *,
        epoch: int,
        global_update: int,
        with_grad_health: bool,
        tag: str,
    ) -> Optional[Dict[str, Any]]:
        """Rank-0 fixed panel; no optimizer/scheduler/scaler/sampler mutation."""
        if not da_on or da_panel_crops is None or da_panel_meta is None:
            return None
        if not is_main:
            return None
        from scripts.lmeas_dual_anchor.fixed_val_panel import run_fixed_val_panel

        summary = run_fixed_val_panel(
            sr_model=sr_core,
            d_model=d_model,
            da_cfg=da_cfg,
            da_mach=da_mach,
            da_scales=da_scales,
            da_sf_model=da_sf_model,
            da_sf_spatial=da_sf_spatial,
            crops=da_panel_crops,
            panel_meta=da_panel_meta,
            device=device,
            query_chunk=int(query_chunk),
            global_seed=int(cfg.get("seed", 0)),
            epoch=int(epoch),
            global_update=int(global_update),
            rank=int(ddp_rank),
            with_grad_health=bool(with_grad_health),
            grad_crop_limit=int(
                2
                if da_panel_cfg.get("grad_health_crops") is None
                else da_panel_cfg.get("grad_health_crops")
            ),
            tag=tag,
        )
        if metrics_dir:
            outp = Path(metrics_dir) / f"{tag}.json"
            save_json(outp, summary)
            print(
                f"[{tag}] n={summary.get('n_crops')} "
                f"HR={summary.get('mean_loss_meas_hr')} "
                f"LR={summary.get('mean_loss_meas_lr')} "
                f"safe={summary.get('mean_loss_meas_safe')} "
                f"pin_unchanged={summary.get('pin_digest_unchanged')} "
                f"d_unchanged={summary.get('d_digest_unchanged')}",
                flush=True,
            )
        return summary

    # Determine steps per epoch
    if max_iters is not None:
        steps = max_iters
    else:
        lengths = []
        if use_synth:
            lengths.append(len(loaders["train_synth"]))
        if use_real:
            lengths.append(len(loaders["train_real"]))
        steps = max(lengths) if lengths else 1

    global_update_count = int(resume_global_step)
    _hash_logged = [0]
    _final_sr = [None]
    _final_lr = [None]
    global_seed = int(cfg.get("seed", 0))

    # Prefer appending curves history across resume rather than wiping memory.
    hist_path = out_dir / "history.json"
    if complete_resume and hist_path.is_file():
        try:
            prev_hist = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(prev_hist, list):
                history = prev_hist
        except Exception:
            pass

    stop_file_path = _resolve_stop_file(cfg, out_dir)
    if is_main:
        print(f"stop_file={stop_file_path}", flush=True)

    # Init no-update integrity audit (smoke + full-run). Does not advance training.
    if da_on and da_panel_crops is not None:
        from scripts.lmeas_dual_anchor.fixed_val_panel import should_run_integrity_audit

        _integ_ups = list(
            [0]
            if da_panel_cfg.get("integrity_updates") is None
            else da_panel_cfg.get("integrity_updates")
        )
        if should_run_integrity_audit(0, integrity_updates=_integ_ups, at_init=True):
            from scripts.lmeas_dual_anchor.fixed_val_panel import (
                enforce_fixed_panel_integrity_gates,
            )

            _init_panel = _run_da_fixed_panel(
                epoch=0,
                global_update=0,
                with_grad_health=True,
                tag="fixed_val_panel_init",
            )
            if is_main:
                enforce_fixed_panel_integrity_gates(
                    _init_panel,
                    require_grad_health=True,
                    tag="fixed_val_panel_init",
                )
            if ddp_on:
                dist.barrier()

    for epoch in range(int(start_epoch), epochs + 1):
        if max_updates is not None and global_update_count >= int(max_updates):
            break
        t0 = time.time()
        sr_model.train()
        if not freeze_d:
            d_model.train()
        else:
            d_model.eval()
        if pcm_sf_model is not None:
            pcm_sf_model.eval()
        if da_sf_model is not None:
            da_sf_model.eval()
        if ddp_on:
            for key in ("train_synth", "train_real"):
                loader = loaders.get(key)
                if loader is None:
                    continue
                sampler = getattr(loader, "sampler", None)
                if isinstance(sampler, DistributedSampler):
                    sampler.set_epoch(epoch)
            synth_iter = _cycle(loaders["train_synth"]) if use_synth else None
            real_iter = _cycle(loaders["train_real"]) if use_real else None

        sum_total = 0.0
        sum_synth = 0.0
        sum_meas = 0.0
        sum_surr = 0.0
        sum_pair = 0.0
        sum_obs = 0.0
        sum_sf = 0.0
        sum_lf = 0.0
        sum_lpips_synth = 0.0
        sum_lpips_real = 0.0
        sum_antigrid = 0.0
        n = 0
        stop_updates = False
        da_epoch_alphas = []
        da_epoch_copy_active = 0
        da_val_alphas = []
        # Mutable holders so nested _real_terms can update without nonlocal issues.
        _sf_counts = {"skipped_nonfinite": 0, "true_dead_zone": 0}
        for i in range(steps):
            if max_updates is not None and global_update_count >= int(max_updates):
                stop_updates = True
                break
            optimizer.zero_grad(set_to_none=True)
            if d_optimizer is not None:
                d_optimizer.zero_grad(set_to_none=True)

            # When meas_lr_side is set, run synth and real backward separately so
            # peak VRAM ≈ max(synth, meas) instead of their sum (volumetric).
            # Model-parallel also needs split-bwd so L_meas (d_device) is not
            # added to sr-device tensors.
            split_bwd = meas_lr_side is not None or mp_on or pcm_on or da_on

            # Holder so _real_terms / trajectory can log the latest L_synth.
            _last_ls = [0.0]
            _last_surr = [0.0]
            _last_sr = [None]
            _last_lr = [None]

            def _synth_terms():
                loss = torch.zeros((), device=device)
                ls = torch.zeros((), device=device)
                lps = torch.zeros((), device=device)
                las = torch.zeros((), device=device)
                if use_synth and synth_iter is not None:
                    sbatch = next(synth_iter)
                    if (
                        batch_hash_path is not None
                        and batch_hash_n > 0
                        and _hash_logged[0] < batch_hash_n
                    ):
                        row_h: Dict[str, Any] = {
                            "global_update": int(global_update_count),
                            "rank": int(ddp_rank),
                            "stream": "synth",
                        }
                        for key in ("lr", "hr", "coords", "gt", "cell"):
                            t = sbatch.get(key)
                            if torch.is_tensor(t):
                                # 192^3 HR hash on the train process delayed one
                                # rank into NCCL while the other was still in
                                # SHA256 (step-1 hang). Skip huge tensors.
                                if int(t.numel()) > 1_000_000:
                                    row_h[f"{key}_sha256"] = f"skipped_numel_{int(t.numel())}"
                                else:
                                    row_h[f"{key}_sha256"] = _sha256_tensor_bytes(t)
                                row_h[f"{key}_shape"] = list(t.shape)
                        for meta_k in (
                            "crop_z0",
                            "crop_y0",
                            "crop_x0",
                            "flip_x",
                            "flip_y",
                            "flip_z",
                            "coord_seed",
                            "dataset_idx",
                            "scale",
                            "valid_voxel_frac",
                            "is_foreground",
                        ):
                            if meta_k in sbatch:
                                v = sbatch[meta_k]
                                if torch.is_tensor(v):
                                    row_h[meta_k] = (
                                        float(v.reshape(-1)[0].item())
                                        if v.is_floating_point()
                                        else int(v.reshape(-1)[0].item())
                                    )
                                else:
                                    row_h[meta_k] = v
                        _append_batch_hash_row(batch_hash_path, row_h)
                        _hash_logged[0] += 1
                    pred, target, dense = batch_forward(sr_core, sbatch, device)
                    if lambda_synth > 0:
                        # PIN Stage-B: L1 only — never pass dense maps (GradLoss off).
                        ls = float(lambda_synth) * criterion(pred, target)
                        loss = loss + ls
                    _last_ls[0] = (
                        float(ls.detach().item()) if torch.is_tensor(ls) else float(ls)
                    )
                    if lambda_lpips_synth > 0:
                        assert lpips_fn is not None
                        lps = synth_lpips_on_pred(
                            sr_core,
                            sbatch,
                            pred,
                            target,
                            dense,
                            device,
                            lambda_lpips_synth=lambda_lpips_synth,
                            lpips_fn=lpips_fn,
                            query_chunk_size=query_chunk,
                        )
                        loss = loss + lps
                    if lambda_antigrid > 0 and dense:
                        las = synth_antigrid_on_pred(
                            sr_core,
                            sbatch,
                            pred,
                            True,
                            device,
                            lambda_antigrid=lambda_antigrid,
                            antigrid_flat_frac=antigrid_flat_frac,
                            antigrid_win=antigrid_win,
                            query_chunk_size=query_chunk,
                        )
                        loss = loss + las
                return loss, ls, lps, las

            # ---- Dual-anchor exclusive path (gated). Never voxel L1. ----
            if da_on and use_real and real_iter is not None:
                from pair_conditioned_measurement_dual_anchor import (
                    ENERGY_S_REF,
                    S_SF_REF,
                    SAFETY_RHO_H,
                    Z_MAX,
                    add_grad_lists,
                    apply_affine,
                    assemble_dual_anchor_losses,
                    backward_scaled_loss_grads,
                    build_bounded_cotangent_u,
                    build_normalized_direction_u,
                    compute_loss_meas_hr,
                    compute_loss_meas_lr,
                    compute_loss_meas_safe,
                    compute_pair_branch,
                    cotangent_loss_h,
                    dog_band_residual_energy,
                    dual_anchor_apply_capped_complete,
                    dual_anchor_apply_dense_complete,
                    dual_anchor_term_multipliers,
                    is_safety_envelope_inactive,
                    make_replay_generator,
                    normalized_direction_loss_proxy,
                    replay_seed_u64,
                    sf_scalar_energy,
                    zeros_like_grad_list,
                )
                from pair_conditioned_measurement_bplus import (
                    robust_affine_per_volume_checked,
                )
                from scripts.pin_sf_guardrail.context import upsample_u

                # B0: accum=2 sums uncapped g_dense / g_safe across microbatches,
                # allreduces, then caps once. DDP no_sync on EVERY backward so
                # autograd hooks never fire (A6 pattern). Manual allreduce is
                # identical on every rank inside dual_anchor_apply_capped_complete.
                # 70:30 / T_max=100 / epoch count unchanged.
                # Phase H_real then free, then H_replay — same additive grads
                # as one joint backward; the two dense SR graphs are never live
                # together. empty_cache runs after optimizer.step only.

                da_accum = int(da_cfg.get("gradient_accumulation", 1) or 1)
                if da_accum not in (1, 2):
                    raise ValueError(
                        "pair_conditioned_measurement_dual_anchor.gradient_accumulation "
                        f"must be 1 or 2, got {da_accum}"
                    )
                g_dense_acc = None
                g_safe_acc = None
                mb_mix = None
                amp_ctx = autocast() if (use_amp and scaler is not None) else nullcontext()
                # V3.1: default ``dense`` = same amp_ctx as synth / H_replay (fp16
                # GradScaler). Legacy bf16 / fp16 / fp32 kept for panels.
                h_real_amp_dtype = str(
                    da_cfg.get("h_real_amp_dtype", "dense") or "dense"
                ).lower()
                if h_real_amp_dtype not in ("dense", "bf16", "fp16", "fp32"):
                    raise ValueError(
                        "h_real_amp_dtype must be dense|bf16|fp16|fp32, "
                        f"got {h_real_amp_dtype!r}"
                    )
                # P-FP16+S_safe: only for legacy loss/normalized_direction under fp16.
                use_s_safe_path = h_real_amp_dtype == "fp16"
                safety_grad_mode = str(
                    (da_cfg.get("safety") or {}).get("gradient_mode", "loss")
                ).lower()
                if safety_grad_mode not in (
                    "loss",
                    "normalized_direction",
                    "cotangent",
                ):
                    raise ValueError(
                        "safety.gradient_mode must be 'loss', "
                        "'normalized_direction', or 'cotangent', "
                        f"got {safety_grad_mode!r}"
                    )
                cotangent_mode = safety_grad_mode == "cotangent"
                _safety_blk = da_cfg.get("safety") or {}
                safety_enabled = bool(_safety_blk.get("enabled", True))
                safety_timing_disable = bool(
                    _safety_blk.get("timing_disable", False)
                )
                # Timing A/B: u≡0 and skip stats island; L_LR dense path unchanged.
                safety_compute = bool(
                    safety_enabled and (not safety_timing_disable)
                )
                safety_island_dtype = str(
                    _safety_blk.get("island_dtype", "fp32") or "fp32"
                ).lower()
                if safety_island_dtype not in ("fp32", "amp"):
                    raise ValueError(
                        "safety.island_dtype must be 'fp32' or 'amp', "
                        f"got {safety_island_dtype!r}"
                    )
                safety_z_max = float(_safety_blk.get("z_max", Z_MAX))
                safety_rho_h = float(_safety_blk.get("rho_h", SAFETY_RHO_H))
                if not math.isfinite(safety_rho_h) or safety_rho_h <= 0.0:
                    raise ValueError(
                        "safety.rho_h must be a positive finite float, "
                        f"got {safety_rho_h!r}"
                    )
                safety_hreal_gain = float(_safety_blk.get("hreal_gain", 1.0))
                if (
                    not math.isfinite(safety_hreal_gain)
                    or safety_hreal_gain <= 0.0
                ):
                    raise ValueError(
                        "safety.hreal_gain must be a positive finite float, "
                        f"got {safety_hreal_gain!r}"
                    )
                _phase_timing = bool(tcfg.get("phase_timing", False))
                _pt_acc: Dict[str, float] = {}
                _pt_upd0 = time.perf_counter()

                def _pt_add(name: str, t0: float) -> None:
                    if _phase_timing:
                        _pt_acc[name] = float(_pt_acc.get(name, 0.0)) + (
                            time.perf_counter() - t0
                        )

                zero = torch.zeros((), device=device)
                ls = lm = llf = lps = lpr = lag = zero
                lhat_det = None
                lr_ex = {}
                hr_ex = {}
                safe_ex = {}
                sr_params = [p for p in sr_core.parameters() if p.requires_grad]
                da_samp = dict(da_cfg.get("sampler") or {})
                da_stratified = da_samp.get("foreground_frac") is not None
                da_fg_frac = float(da_samp.get("foreground_frac") or 0.95)
                da_air_hi = float(da_samp.get("air_hi", 0.05))
                da_min_valid = float(da_samp.get("min_valid_frac", 0.01))
                da_max_attempts = int(da_samp.get("max_attempts", 64))
                anchor_invalid_reason = None
                _da_nosync = (
                    sr_model.no_sync()
                    if isinstance(sr_model, DistributedDataParallel)
                    else nullcontext()
                )
                _amp_scaler = scaler if (use_amp and scaler is not None) else None
                _amp_opt = optimizer if (use_amp and scaler is not None) else None
                lr_anchor_on = bool((da_cfg.get("lr_anchor") or {}).get("enabled", True))
                da_mult = dual_anchor_term_multipliers(
                    c_hr=da_cfg["c_HR"],
                    c_lr=da_cfg["c_LR"],
                    lr_anchor_enabled=lr_anchor_on,
                    lambda_meas=float(lambda_meas),
                    loss_scale=1.0 / float(da_accum),
                )

                # mem_stats: one end-of-update memory_stats() → JSONL / step line.
                # mem_probe_debug (or PIN_DA_MEM_DEBUG=1): per-phase [da_mem …] probes.
                _mem_stats_on = bool(tcfg.get("mem_stats", False))
                _mem_probe_debug = (
                    bool(tcfg.get("mem_probe_debug", False))
                    or os.environ.get("PIN_DA_MEM_DEBUG", "0") == "1"
                )
                _mem_peak_phase = "init"
                _mem_peak_alloc = 0.0
                _mem_peak_reserved = 0.0
                _mem_retries0 = 0

                def _mem_probe(tag: str) -> None:
                    nonlocal _mem_peak_phase, _mem_peak_alloc, _mem_peak_reserved
                    if not (_mem_probe_debug and torch.cuda.is_available()):
                        return
                    alloc = float(torch.cuda.memory_allocated() / 2**30)
                    peak_alloc = float(torch.cuda.max_memory_allocated() / 2**30)
                    reserved = float(torch.cuda.memory_reserved() / 2**30)
                    peak_reserved = float(torch.cuda.max_memory_reserved() / 2**30)
                    retries = 0
                    try:
                        retries = int(
                            torch.cuda.memory_stats().get("num_alloc_retries", 0)
                        )
                    except Exception:
                        retries = -1
                    # First tag that reaches a new high-water mark owns peak_phase
                    # (use strict >; later equal peaks must not overwrite).
                    if peak_alloc > _mem_peak_alloc + 1e-9:
                        _mem_peak_alloc = peak_alloc
                        _mem_peak_phase = str(tag)
                    elif _mem_peak_alloc <= 0.0 and peak_alloc >= 0.0:
                        _mem_peak_alloc = peak_alloc
                        _mem_peak_phase = str(tag)
                    if peak_reserved > _mem_peak_reserved:
                        _mem_peak_reserved = peak_reserved
                    print(
                        f"[da_mem rank{ddp_rank} upd{global_update_count}] {tag}: "
                        f"alloc={alloc:.2f}GiB "
                        f"peak_alloc={peak_alloc:.2f}GiB "
                        f"reserved={reserved:.2f}GiB "
                        f"peak_reserved={peak_reserved:.2f}GiB "
                        f"retries={retries} "
                        f"peak_phase={_mem_peak_phase}",
                        flush=True,
                    )

                if torch.cuda.is_available() and (_mem_stats_on or _mem_probe_debug):
                    torch.cuda.reset_peak_memory_stats()
                if _mem_probe_debug and torch.cuda.is_available():
                    try:
                        _mem_retries0 = int(
                            torch.cuda.memory_stats().get("num_alloc_retries", 0)
                        )
                    except Exception:
                        _mem_retries0 = 0
                    _mem_peak_phase = "init"
                    _mem_peak_alloc = 0.0
                    _mem_peak_reserved = 0.0

                def _d_fwd(h_in: torch.Tensor, l_ref: torch.Tensor) -> torch.Tensor:
                    return forward_degradation_to_lr(
                        d_model,
                        h_in.to(d_dev),
                        l_ref.to(d_dev),
                        query_chunk_size=query_chunk,
                    )

                def _acc_dense(g_mb):
                    nonlocal g_dense_acc
                    g_dense_acc = (
                        g_mb if g_dense_acc is None else add_grad_lists(g_dense_acc, g_mb)
                    )

                def _acc_safe(g_mb):
                    nonlocal g_safe_acc
                    g_safe_acc = (
                        g_mb if g_safe_acc is None else add_grad_lists(g_safe_acc, g_mb)
                    )

                def _bwd_term(loss, *, retain_graph: bool = False):
                    with _da_nosync:
                        return backward_scaled_loss_grads(
                            loss,
                            sr_params,
                            scaler=_amp_scaler,
                            optimizer=_amp_opt,
                            retain_graph=retain_graph,
                        )

                for mb in range(da_accum):
                    _mem_probe('mb_start')
                    # Phase 1: synth — backward and drop before any dense SR.
                    _t_synth = time.perf_counter()
                    with amp_ctx:
                        loss_s, ls, lps, las = _synth_terms()
                    lag = las
                    _acc_dense(_bwd_term(loss_s * float(da_mult["synth"])))
                    _pt_add("synth", _t_synth)
                    _mem_probe('after_synth_bwd')
                    loss_s = loss_s.detach()

                    rbatch = next(real_iter)
                    rbatch = _move_batch(rbatch, device)
                    lr_full = rbatch["lr"]
                    hr_full = rbatch["hr"]
                    scale_b = _batch_scale_value(rbatch, default=4.0)
                    scale_i = int(round(scale_b))
                    meas_origin_frozen = _meas_origin_from_batch(rbatch)
                    lr_meas, hr_meas, origin_m = crop_paired_meas_lr_hr(
                        lr_full,
                        hr_full,
                        int(meas_lr_side),
                        scale=scale_i,
                        center=False,
                        origin=meas_origin_frozen,
                        stratified=bool(da_stratified and meas_origin_frozen is None),
                        foreground_frac=da_fg_frac,
                        air_hi=da_air_hi,
                        min_valid_frac=da_min_valid,
                        max_attempts=da_max_attempts,
                    )
                    lr_meas = lr_meas.to(device)
                    hr_meas = hr_meas.to(device)
                    del lr_full, hr_full
                    meas_valid_frac = float(
                        (
                            (lr_meas > da_air_hi) & torch.isfinite(lr_meas)
                        ).float().mean().item()
                    )
                    meas_is_fg = meas_valid_frac >= da_min_valid
                    anchor_invalid_reason = None
                    u_cot = None

                    # Phase 2: H_real → L_lr (Arm B) + L_safe, then free.
                    # V3 §4: restore AMP on the H_real chain (bf16 / fp16 /
                    # fp32-reference). Inner FP32 islands remain inside
                    # compute_loss_* / band_rms / ordinal. Synth / H_replay
                    # stay under amp_ctx (fp16 GradScaler autocast).
                    #
                    # h_real_query_chunk: null → measurement.query_chunk_size
                    # (candidate 262144). Do NOT silently fall back to
                    # model.query_chunk (65536).
                    _hqc_raw = da_cfg.get("h_real_query_chunk", None)
                    if _hqc_raw is None:
                        h_real_qc = int(query_chunk)
                        _hqc_src = "measurement.query_chunk_size"
                    else:
                        h_real_qc = int(_hqc_raw)
                        _hqc_src = "h_real_query_chunk"
                    if device.type == "cuda" and use_amp and scaler is not None:
                        if h_real_amp_dtype in ("dense", "fp16"):
                            h_real_amp_ctx = amp_ctx
                        elif h_real_amp_dtype == "bf16":
                            h_real_amp_ctx = torch.autocast(
                                device_type="cuda", dtype=torch.bfloat16
                            )
                        else:  # fp32 reference = V2 whole-chain disable
                            h_real_amp_ctx = torch.autocast(
                                device_type="cuda", enabled=False
                            )
                    else:
                        h_real_amp_ctx = (
                            torch.autocast(device_type="cuda", enabled=False)
                            if (device.type == "cuda" and h_real_amp_dtype == "fp32")
                            else nullcontext()
                        )
                    if int(global_update_count) == 0 and mb == 0 and ddp_rank == 0:
                        print(
                            f"[dual_anchor] H_real amp={h_real_amp_dtype}; "
                            f"safety_mode={safety_grad_mode}; "
                            f"safety_compute={safety_compute}; "
                            f"island_dtype={safety_island_dtype}; "
                            f"render query_chunk={h_real_qc} (from {_hqc_src}); "
                            f"S_safe="
                            f"{'N/A(cotangent/dense GradScaler)' if cotangent_mode or not use_s_safe_path else float(da_s_safe)} "
                            f"(measurement.query_chunk_size={query_chunk})",
                            flush=True,
                        )
                    _t_hreal = time.perf_counter()
                    with h_real_amp_ctx:
                        with torch.no_grad():
                            d_hr = _d_fwd(hr_meas.float(), lr_meas.float()).detach()
                        a_v, b_v, aff_info = robust_affine_per_volume_checked(
                            d_hr, lr_meas.to(d_hr)
                        )
                        anchor_valid = bool(aff_info.get("anchor_valid", False))
                        anchor_invalid_reason = (
                            None if anchor_valid else str(aff_info.get("reason") or "invalid")
                        )
                        if not anchor_valid:
                            # Degenerate affine: L_LR + all safety components are
                            # inactive exact zeros (same DDP collective sequence).
                            # L_HR (phase 3) stays connected.
                            _pt_add("h_real_render", _t_hreal)
                            l_lr = torch.zeros((), device=device, dtype=torch.float32)
                            lr_ex = {
                                "loss_meas_lr": 0.0,
                                "raw_meas_l1": 0.0,
                                "lp_meas_l1": 0.0,
                            }
                            l_safe = torch.zeros((), device=device, dtype=torch.float32)
                            safe_ex = {
                                "loss_meas_safe": 0.0,
                                "safe_geo": 0.0,
                                "safe_copy": 0.0,
                                "safe_struct": 0.0,
                                "safe_energy": 0.0,
                                "geo_active": False,
                                "copy_active": False,
                                "struct_active": False,
                                "energy_active": False,
                                "alpha_hat": None,
                                "anchor_valid": False,
                                "anchor_invalid_reason": anchor_invalid_reason,
                            }
                            lhat_det = None
                            h_real = None
                        else:
                            hr_d, hr_h, hr_w = hr_dhw_from_lr_scale(lr_meas, scale_b)
                            # V3 §12: H_real activation checkpoint default ON.
                            # Disable only after a 1-mb probe with peak ≤ 29 GiB.
                            h_real_act_ckpt = bool(
                                da_cfg.get("h_real_activation_checkpoint", True)
                            )
                            h_real = render_dense_sr(
                                sr_core,
                                lr_meas.float(),
                                hr_h,
                                hr_w,
                                hr_d=hr_d,
                                scale=scale_i,
                                query_chunk_size=h_real_qc,
                                activation_checkpoint=h_real_act_ckpt,
                            )
                            l_ref = apply_affine(d_hr, a_v, b_v).detach()
                            assert da_mach is not None and da_scales is not None
                            copy_blk = da_cfg.get("copy") or {}
                            geo_blk = da_cfg.get("geometry") or {}
                            energy_blk = da_cfg.get("energy") or {}
                            sf_blk = da_cfg.get("sf") or {}
                            c_ctx = upsample_u(
                                lr_meas.float(),
                                tuple(int(s) for s in h_real.shape[-3:]),
                            ).detach()
                            if cotangent_mode:
                                # Dense LR anchor on live decoder graph (amp_ctx).
                                lr_hat_raw = _d_fwd(h_real, lr_meas.float())
                                lhat = apply_affine(lr_hat_raw, a_v, b_v)
                                l_lr, lr_ex = compute_loss_meas_lr(
                                    lhat, lr_meas.to(lhat)
                                )
                                lhat_det = lhat.detach()
                                _pt_add("h_real_render", _t_hreal)
                                if not safety_compute:
                                    # Timing disable / safety.off: u≡0, skip island.
                                    u_cot = torch.zeros(
                                        h_real.shape,
                                        device=h_real.device,
                                        dtype=torch.float32,
                                    )
                                    l_safe = torch.zeros(
                                        (), device=device, dtype=torch.float32
                                    )
                                    safe_ex = {
                                        "loss_meas_safe": 0.0,
                                        "safe_geo": 0.0,
                                        "safe_copy": 0.0,
                                        "safe_struct": 0.0,
                                        "safe_energy": 0.0,
                                        "geo_active": False,
                                        "copy_active": False,
                                        "struct_active": False,
                                        "energy_active": False,
                                        "alpha_hat": None,
                                        "anchor_valid": True,
                                        "anchor_invalid_reason": None,
                                        "loss_meas_safe_value_only": True,
                                        "gradient_mode": "cotangent",
                                        "u_norm": 0.0,
                                        "v_lr_norm": 0.0,
                                        "w_norm": 0.0,
                                        "u_over_v_lr": 0.0,
                                        "dose_saturated": False,
                                        "safety_compute": False,
                                        "timing_disable": bool(
                                            safety_timing_disable
                                        ),
                                    }
                                    del lr_hat_raw, lhat, c_ctx, l_ref, d_hr
                                    _pt_add("stats_island", time.perf_counter())
                                else:
                                    # Statistics island on a detached leaf.
                                    # Production: FP32. Timing probe: island_dtype=amp.
                                    # D uses use_reentrant=False segments (compat with
                                    # autograd.grad); do not disable ckpt here (OOM).
                                    _dev_t = "cuda" if h_real.is_cuda else "cpu"
                                    _t_island = time.perf_counter()
                                    _island_ctx = (
                                        nullcontext()
                                        if safety_island_dtype == "amp"
                                        else torch.autocast(
                                            device_type=_dev_t, enabled=False
                                        )
                                    )
                                    with _island_ctx:
                                        h_leaf = (
                                            h_real.detach()
                                            .float()
                                            .requires_grad_(True)
                                        )
                                        lhat_leaf = apply_affine(
                                            _d_fwd(h_leaf, lr_meas.float()),
                                            a_v,
                                            b_v,
                                        )
                                        if (
                                            da_sf_model is not None
                                            and da_sf_spatial is not None
                                        ):
                                            s_pred_leaf = sf_scalar_energy(
                                                da_sf_model,
                                                h_leaf,
                                                c_ctx,
                                                da_sf_spatial,
                                            )
                                            with torch.no_grad():
                                                s_ref = sf_scalar_energy(
                                                    da_sf_model,
                                                    hr_meas.float(),
                                                    c_ctx,
                                                    da_sf_spatial,
                                                ).detach()
                                        else:
                                            s_pred_leaf = s_ref = None
                                        l_safe, safe_ex = compute_loss_meas_safe(
                                            lhat_leaf,
                                            lr_meas.to(lhat_leaf),
                                            l_ref,
                                            warning_threshold=copy_blk[
                                                "warning_threshold"
                                            ],
                                            hard_threshold=copy_blk[
                                                "hard_threshold"
                                            ],
                                            mach=da_mach,
                                            scales=da_scales,
                                            s_pred=s_pred_leaf,
                                            s_ref=s_ref,
                                            sigma_ref=geo_blk.get("sigma_ref"),
                                            sigma_floor=geo_blk.get(
                                                "sigma_floor"
                                            ),
                                            sigma_ref_global=geo_blk.get(
                                                "sigma_ref_global"
                                            ),
                                            s_ref_energy=float(
                                                energy_blk.get(
                                                    "s_ref", ENERGY_S_REF
                                                )
                                            ),
                                            s_sf_ref=float(
                                                sf_blk.get("s_sf_ref", S_SF_REF)
                                            ),
                                            copy_ref=float(
                                                copy_blk.get("copy_ref", 1.0)
                                            ),
                                        )
                                        l_safe = l_safe.float()
                                        L_lr_leaf, _ = compute_loss_meas_lr(
                                            lhat_leaf, lr_meas.to(lhat_leaf)
                                        )
                                        layer2 = safe_ex.pop("_layer2", None)
                                        if layer2 is None:
                                            raise RuntimeError(
                                                "cotangent requires _layer2 from "
                                                "compute_loss_meas_safe"
                                            )
                                        u_cot, u_stats = build_bounded_cotangent_u(
                                            h_leaf,
                                            L_lr_leaf=L_lr_leaf,
                                            m_lr=float(da_mult["lr"]),
                                            components=layer2,
                                            rho_h=safety_rho_h,
                                            z_max=safety_z_max,
                                            anchor_valid=True,
                                        )
                                        # copy_first_order_dot = ⟨v_copy, −u⟩;
                                        # v_copy_dot_u = −copy_first_order_dot = ⟨v_copy, u⟩.
                                        if bool(safe_ex.get("copy_active")) and "copy" in layer2:
                                            Lc = layer2["copy"].get("L")
                                            if (
                                                Lc is not None
                                                and torch.is_tensor(Lc)
                                                and bool(Lc.requires_grad)
                                            ):
                                                (v_copy_chk,) = torch.autograd.grad(
                                                    Lc.reshape(()).float(),
                                                    h_leaf,
                                                    retain_graph=True,
                                                    allow_unused=False,
                                                )
                                                copy_dot = float(
                                                    torch.dot(
                                                        v_copy_chk.float().reshape(-1),
                                                        (-u_cot.detach()).reshape(-1),
                                                    ).item()
                                                )
                                                u_stats["copy_first_order_dot"] = copy_dot
                                                u_stats["v_copy_dot_u"] = float(-copy_dot)
                                                u_stats["copy_reduces_to_first_order"] = (
                                                    bool(copy_dot < 0.0)
                                                )
                                    _pt_add("stats_island", _t_island)
                                    # loss_meas_safe is logged as VALUE only —
                                    # not backpropagated under cotangent.
                                    # Detach immediately so the island graph
                                    # (h_leaf / D / SF) cannot stay alive via
                                    # l_safe into loss_h / H_replay.
                                    if torch.is_tensor(l_safe):
                                        l_safe = l_safe.detach()
                                    u_stats.pop("_terms", None)
                                    u_stats.pop("_v_lr", None)
                                    u_stats.pop("_w", None)
                                    safe_ex = {
                                        **safe_ex,
                                        **u_stats,
                                        "anchor_valid": True,
                                        "anchor_invalid_reason": None,
                                        "loss_meas_safe_value_only": True,
                                        "safety_compute": True,
                                        "island_dtype": safety_island_dtype,
                                    }
                                    del (
                                        lr_hat_raw,
                                        lhat,
                                        lhat_leaf,
                                        h_leaf,
                                        L_lr_leaf,
                                        s_pred_leaf,
                                        c_ctx,
                                        layer2,
                                        l_ref,
                                        d_hr,
                                    )
                                    try:
                                        del s_ref
                                    except NameError:
                                        pass
                                    _mem_probe("after_island_free")
                            else:
                                # Legacy loss / normalized_direction path.
                                lr_hat_raw = _d_fwd(h_real, lr_meas.float())
                                lhat = apply_affine(lr_hat_raw, a_v, b_v)
                                l_lr, lr_ex = compute_loss_meas_lr(
                                    lhat, lr_meas.to(lhat)
                                )
                                if (
                                    da_sf_model is not None
                                    and da_sf_spatial is not None
                                ):
                                    s_pred = sf_scalar_energy(
                                        da_sf_model,
                                        h_real.float(),
                                        c_ctx,
                                        da_sf_spatial,
                                    )
                                    with torch.no_grad():
                                        s_ref = sf_scalar_energy(
                                            da_sf_model,
                                            hr_meas.float(),
                                            c_ctx,
                                            da_sf_spatial,
                                        ).detach()
                                else:
                                    s_pred = s_ref = None
                                l_safe, safe_ex = compute_loss_meas_safe(
                                    lhat,
                                    lr_meas.to(lhat),
                                    l_ref,
                                    warning_threshold=copy_blk[
                                        "warning_threshold"
                                    ],
                                    hard_threshold=copy_blk["hard_threshold"],
                                    mach=da_mach,
                                    scales=da_scales,
                                    s_pred=s_pred,
                                    s_ref=s_ref,
                                    sigma_ref=geo_blk.get("sigma_ref"),
                                    sigma_floor=geo_blk.get("sigma_floor"),
                                    sigma_ref_global=geo_blk.get(
                                        "sigma_ref_global"
                                    ),
                                    s_ref_energy=float(
                                        energy_blk.get("s_ref", ENERGY_S_REF)
                                    ),
                                    s_sf_ref=float(
                                        sf_blk.get("s_sf_ref", S_SF_REF)
                                    ),
                                    copy_ref=float(
                                        copy_blk.get("copy_ref", 1.0)
                                    ),
                                )
                                l_safe = l_safe.float()
                                safe_ex = {
                                    **safe_ex,
                                    "anchor_valid": True,
                                    "anchor_invalid_reason": None,
                                }
                                lhat_det = lhat.detach()
                                del lr_hat_raw, lhat, l_ref, s_pred, c_ctx
                    inactive = (not anchor_valid) or is_safety_envelope_inactive(
                        l_safe, safe_ex
                    )
                    _mem_probe('after_phase2_fwd')
                    if cotangent_mode:
                        # ONE decoder backward: L_lr + ⟨h_real, u⟩ into dense.
                        # Single graph (no second L_lr retain). No safety buffer /
                        # hreal_gain. Dense-only apply: never allocate / allreduce
                        # g_safe_acc.
                        if lr_anchor_on and anchor_valid and h_real is not None:
                            _t_loss_h = time.perf_counter()
                            loss_h = cotangent_loss_h(
                                h_real,
                                l_lr,
                                u_cot,
                                m_lr=float(da_mult["lr"]),
                            )
                            _acc_dense(_bwd_term(loss_h))
                            _pt_add("loss_h_backward", _t_loss_h)
                            _mem_probe('after_loss_h_bwd')
                            del u_cot
                        elif lr_anchor_on:
                            # Rank-symmetric dense collective (invalid → exact zeros).
                            _acc_dense(
                                [
                                    torch.zeros(
                                        p.shape,
                                        device=p.device,
                                        dtype=torch.float32,
                                    )
                                    for p in sr_params
                                ]
                            )
                    else:
                        if lr_anchor_on and anchor_valid:
                            _acc_dense(
                                _bwd_term(
                                    l_lr * float(da_mult["lr"]),
                                    retain_graph=(
                                        (not inactive)
                                        and bool(l_safe.requires_grad)
                                    ),
                                )
                            )
                            _mem_probe('after_lr_bwd')
                        elif lr_anchor_on:
                            _acc_dense(
                                [
                                    torch.zeros(
                                        p.shape,
                                        device=p.device,
                                        dtype=torch.float32,
                                    )
                                    for p in sr_params
                                ]
                            )
                        # Inactive microbatches must contribute exact zeros.
                        if (not inactive) and bool(l_safe.requires_grad):
                            if l_safe.dtype != torch.float32:
                                raise RuntimeError(
                                    "L_safe must be fp32 for AMP safety path, "
                                    f"got {l_safe.dtype}"
                                )
                            if (
                                safety_grad_mode == "normalized_direction"
                                and h_real is not None
                            ):
                                layer2 = safe_ex.pop("_layer2", None)
                                if layer2 is None:
                                    raise RuntimeError(
                                        "normalized_direction requires _layer2 "
                                        "component tensors from "
                                        "compute_loss_meas_safe"
                                    )
                                u_nd, u_stats = build_normalized_direction_u(
                                    h_real,
                                    layer2,
                                    z_max=safety_z_max,
                                )
                                u_nd = u_nd * float(safety_hreal_gain)
                                u_stats["hreal_gain"] = float(safety_hreal_gain)
                                u_stats["u_norm_pre_gain"] = float(
                                    u_stats.get("u_norm", 0.0)
                                )
                                u_stats["u_norm"] = float(
                                    torch.linalg.vector_norm(u_nd).item()
                                )
                                u_stats.pop("_terms", None)
                                safe_ex.update(u_stats)
                                safe_bwd_loss = normalized_direction_loss_proxy(
                                    h_real, u_nd
                                ).float()
                            else:
                                safe_ex.pop("_layer2", None)
                                safe_bwd_loss = (
                                    l_safe * float(safety_hreal_gain)
                                ).float()
                                safe_ex["hreal_gain"] = float(safety_hreal_gain)
                            if use_s_safe_path:
                                _s = float(da_s_safe)
                                with _da_nosync:
                                    _acc_safe(
                                        backward_scaled_loss_grads(
                                            (
                                                _s
                                                * safe_bwd_loss
                                                * float(da_mult["safe"])
                                            ),
                                            sr_params,
                                            scaler=None,
                                            optimizer=None,
                                            retain_graph=False,
                                        )
                                    )
                            else:
                                _acc_safe(
                                    _bwd_term(
                                        safe_bwd_loss
                                        * float(da_mult["safe"])
                                    )
                                )
                            _mem_probe('after_safe_bwd')
                        else:
                            safe_ex.pop("_layer2", None)
                            _acc_safe(
                                [
                                    torch.zeros(
                                        p.shape,
                                        device=p.device,
                                        dtype=torch.float32,
                                    )
                                    for p in sr_params
                                ]
                            )
                    if h_real is not None:
                        del h_real
                    _mem_probe('after_phase2_free')

                    # Phase 3: replay is stop-grad; only H_replay is a PIN graph.
                    vol_id = "unknown"
                    if "dataset_idx" in rbatch:
                        vol_id = int(rbatch["dataset_idx"].reshape(-1)[0].item())
                    elif "volume_name" in rbatch:
                        vol_id = str(rbatch["volume_name"])
                    seed_u = replay_seed_u64(
                        global_seed=global_seed,
                        epoch=int(epoch),
                        global_update=int(global_update_count) * int(da_accum) + int(mb),
                        rank=int(ddp_rank),
                        volume_id=vol_id,
                        crop_origin=origin_m,
                    )
                    gen = make_replay_generator(seed_u)
                    _t_replay = time.perf_counter()
                    l_replay, _r_rep, pair_build_stats = compute_pair_branch(
                        d_model=d_model,
                        forward_d=lambda d, h, l: forward_degradation_to_lr(
                            d, h.to(d_dev), l.to(d_dev), query_chunk_size=query_chunk
                        ),
                        h_r=hr_meas,
                        l_r=lr_meas,
                        mach=da_mach,
                        generator=gen,
                        replay_gain=float(da_cfg.get("replay_gain", 1.0)),
                    )
                    with amp_ctx:
                        h_replay = render_dense_sr(
                            sr_core,
                            l_replay.to(device),
                            hr_h,
                            hr_w,
                            hr_d=hr_d,
                            scale=scale_i,
                            query_chunk_size=query_chunk,
                        )
                        l_hr, hr_ex = compute_loss_meas_hr(h_replay, hr_meas)
                    _acc_dense(_bwd_term(l_hr * float(da_mult["hr"])))
                    _pt_add("h_replay", _t_replay)
                    _mem_probe('after_hr_bwd')
                    _, _, mb_mix = assemble_dual_anchor_losses(
                        loss_meas_hr=l_hr,
                        loss_meas_lr=l_lr,
                        loss_meas_safe=l_safe,
                        c_hr=da_cfg["c_HR"],
                        c_lr=da_cfg["c_LR"],
                        lr_anchor_enabled=lr_anchor_on,
                        lambda_meas=float(lambda_meas),
                    )
                    mb_mix = {
                        **mb_mix,
                        "loss_synth": float(
                            loss_s.detach().item()
                            if torch.is_tensor(loss_s)
                            else loss_s
                        ),
                        "loss_scale": float(da_mult["synth"]),
                        "m_synth": float(da_mult["synth"]),
                        "m_hr": float(da_mult["hr"]),
                        "m_lr": float(da_mult["lr"]),
                        "m_safe": float(da_mult["safe"]),
                        "safety_inactive": bool(inactive),
                        "safety_backward_skipped": bool(inactive),
                        "phased_sr_graphs": True,
                        "loss_meas_hr_last_mb": float(hr_ex["loss_meas_hr"]),
                        "loss_meas_lr_last_mb": float(lr_ex["loss_meas_lr"]),
                        "loss_meas_safe_last_mb": float(safe_ex["loss_meas_safe"]),
                        "volume_id": vol_id,
                        "crop_origin": list(origin_m),
                        "replay_seed": int(seed_u),
                        "anchor_valid": bool(anchor_valid),
                        "anchor_invalid_reason": anchor_invalid_reason,
                        "valid_voxel_frac": float(meas_valid_frac),
                        "is_foreground": bool(meas_is_fg),
                    }
                    h_replay = h_replay.detach()
                    l_hr = l_hr.detach()
                    l_lr = l_lr.detach()
                    l_safe = l_safe.detach()
                    del l_replay
                ddp_fn = (lambda: _sync_sr_grads()) if ddp_on else None
                _t_opt = time.perf_counter()
                if cotangent_mode:
                    # V3.1: no safety buffer / param-space cap. Dense allreduce
                    # → unscale → clip → step (standard GradScaler found_inf).
                    # Safety list stays unset; dense-complete never reads it.
                    bwd_stats = dual_anchor_apply_dense_complete(
                        sr_params,
                        g_dense_acc,
                        scaler=scaler if (use_amp and scaler is not None) else None,
                        optimizer=(
                            optimizer if (use_amp and scaler is not None) else None
                        ),
                        ddp_allreduce_fn=ddp_fn,
                        mix_stats=mb_mix,
                    )
                else:
                    if g_safe_acc is None:
                        g_safe_acc = (
                            zeros_like_grad_list(g_dense_acc)
                            if g_dense_acc is not None
                            else []
                        )
                    bwd_stats = dual_anchor_apply_capped_complete(
                        sr_params,
                        g_dense_acc,
                        g_safe_acc,
                        cap_ratio=float(da_cfg.get("cap_ratio", 0.20)),
                        scaler=scaler if (use_amp and scaler is not None) else None,
                        optimizer=(
                            optimizer if (use_amp and scaler is not None) else None
                        ),
                        ddp_allreduce_fn=ddp_fn,
                        mix_stats=mb_mix,
                        # P-FP16+S_safe: safety was NOT GradScaler-scaled; unscale /S_safe.
                        # P-BF16 / fp32-ref: GradScaler on safety; pass S_safe=1 (ignored).
                        safety_grad_scale=float(da_s_safe) if use_s_safe_path else 1.0,
                        safety_used_grad_scaler=not use_s_safe_path,
                    )
                _pt_add("optimizer", _t_opt)
                bwd_stats["gradient_accumulation"] = int(da_accum)
                bwd_stats["h_real_amp_dtype"] = str(h_real_amp_dtype)
                bwd_stats["safety_gradient_mode"] = str(safety_grad_mode)
                bwd_stats["rho_h"] = float(safety_rho_h)
                bwd_stats["safety_compute"] = bool(safety_compute)
                bwd_stats["island_dtype"] = str(safety_island_dtype)
                if _phase_timing:
                    bwd_stats["phase_timing_s"] = {
                        k: float(v) for k, v in _pt_acc.items()
                    }
                    bwd_stats["update_wall_s"] = float(
                        time.perf_counter() - _pt_upd0
                    )
                if _mem_stats_on and torch.cuda.is_available():
                    # Exactly one memory_stats() per update (end of update, per rank).
                    _retries_now = 0
                    try:
                        _retries_now = int(
                            torch.cuda.memory_stats().get("num_alloc_retries", 0)
                        )
                    except Exception:
                        _retries_now = -1
                    bwd_stats["mem_stats"] = {
                        "num_alloc_retries": int(_retries_now),
                        "max_memory_allocated": int(
                            torch.cuda.max_memory_allocated()
                        ),
                        "max_memory_reserved": int(
                            torch.cuda.max_memory_reserved()
                        ),
                    }
                elif _mem_probe_debug and torch.cuda.is_available():
                    _retries_now = 0
                    try:
                        _retries_now = int(
                            torch.cuda.memory_stats().get("num_alloc_retries", 0)
                        )
                    except Exception:
                        _retries_now = -1
                    bwd_stats["mem_stats"] = {
                        "max_memory_allocated_gib": float(
                            torch.cuda.max_memory_allocated() / 2**30
                        ),
                        "max_memory_reserved_gib": float(
                            torch.cuda.max_memory_reserved() / 2**30
                        ),
                        "memory_allocated_gib": float(
                            torch.cuda.memory_allocated() / 2**30
                        ),
                        "memory_reserved_gib": float(
                            torch.cuda.memory_reserved() / 2**30
                        ),
                        "num_alloc_retries": int(_retries_now),
                        "num_alloc_retries_delta": int(
                            max(0, _retries_now - int(_mem_retries0))
                            if _retries_now >= 0
                            else -1
                        ),
                        "peak_phase": str(_mem_peak_phase),
                        "probe_peak_alloc_gib": float(_mem_peak_alloc),
                        "probe_peak_reserved_gib": float(_mem_peak_reserved),
                    }
                    print(
                        f"[da_mem rank{ddp_rank} upd{global_update_count}] SUMMARY: "
                        f"max_alloc={bwd_stats['mem_stats']['max_memory_allocated_gib']:.2f}GiB "
                        f"max_reserved={bwd_stats['mem_stats']['max_memory_reserved_gib']:.2f}GiB "
                        f"retries={bwd_stats['mem_stats']['num_alloc_retries']} "
                        f"retries_delta={bwd_stats['mem_stats']['num_alloc_retries_delta']} "
                        f"peak_phase={bwd_stats['mem_stats']['peak_phase']}",
                        flush=True,
                    )
                if use_s_safe_path and bwd_stats.get("safety_grad_scale") is not None:
                    _new_s = float(bwd_stats["safety_grad_scale"])
                    if bool(bwd_stats.get("s_safe_halved")) and ddp_rank == 0:
                        print(
                            f"[dual_anchor] S_safe overflow backoff: "
                            f"{float(da_s_safe):.6g} -> {_new_s:.6g} "
                            f"(update_skipped=True)",
                            flush=True,
                        )
                    da_s_safe = _new_s
                update_skipped = bool(bwd_stats.get("update_skipped"))
                # §14 immediate stop: safety-only clear / partial dense-only update
                # must never occur on the repaired path.
                if bool(bwd_stats.get("safety_cleared_only")):
                    raise RuntimeError(
                        "dual-anchor integrity stop: safety-only gradient clear "
                        "(partial update) is forbidden"
                    )
                if bool(bwd_stats.get("pre_amp_nonfinite")) and not update_skipped:
                    raise RuntimeError(
                        "dual-anchor integrity stop: pre_amp_nonfinite without "
                        "synchronized full-step skip/backoff"
                    )
                _cap_s = bwd_stats.get("cap_scale")
                if _cap_s is not None and math.isfinite(float(_cap_s)):
                    if float(_cap_s) < 0.0 or float(_cap_s) > 1.0 + 1e-6:
                        raise RuntimeError(
                            f"dual-anchor integrity stop: cap_scale out of bound "
                            f"({_cap_s})"
                        )
                if not update_skipped:
                    da_cap_steps += 1
                    if bwd_stats.get("cap_applied"):
                        da_cap_applied += 1
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                    if use_amp and scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                else:
                    # Full-step overflow: do not step optimizer / scheduler /
                    # global_update. Synchronously back off GradScaler.
                    if use_amp and scaler is not None:
                        scaler.update()
                    if bool(tcfg.get("smoke", False)):
                        raise RuntimeError(
                            "dual-anchor smoke hard-fail: non-finite dense/safety "
                            f"grads (bad_dense_world={bwd_stats.get('bad_dense_world')}, "
                            f"bad_safe_world={bwd_stats.get('bad_safe_world')})"
                        )
                    da_nonfinite_g_steps += 1
                    if da_nonfinite_g_steps >= 3:
                        raise RuntimeError(
                            "g_dense/g_safe non-finite for 3 consecutive optimizer "
                            "attempts; stopping rather than fake-train"
                        )
                # Dual-anchor peaks near the 32 GB cliff; cached blocks grew
                # 26→30.6 GB over ~40 steps and desynced DDP. Release unused
                # cached blocks after the decision on every rank.
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                lm = torch.tensor(
                    float(bwd_stats.get("L_meas", 0.0)), device=device
                )
                loss = loss_s.detach() + lm.detach()
                _last_sr[0] = h_replay.detach()
                _last_lr[0] = lr_meas.detach()
                _final_sr[0] = _last_sr[0]
                _final_lr[0] = _last_lr[0]
                dog_e = {}
                try:
                    if lhat_det is not None:
                        dog_e = dog_band_residual_energy(
                            (lhat_det - lr_meas.to(lhat_det)).float()
                        )
                except Exception:
                    dog_e = {}

                _ah = safe_ex.get("alpha_hat")
                if _ah is not None:
                    try:
                        _ah_f = float(_ah)
                    except (TypeError, ValueError):
                        _ah_f = None
                    if _ah_f is not None and math.isfinite(_ah_f):
                        da_epoch_alphas.append(_ah_f)
                        if bool(safe_ex.get("copy_active")):
                            da_epoch_copy_active += 1
                if da_stats_path is not None and (
                    update_skipped
                    or bool(tcfg.get("metrics_every_microbatch", False))
                    or global_update_count % max(1, int(tcfg.get("log_every", 10))) == 0
                ):
                    _alloc_retries = None
                    _mem_blk = bwd_stats.get("mem_stats")
                    if isinstance(_mem_blk, dict):
                        _alloc_retries = _mem_blk.get("num_alloc_retries")
                    row_da = {
                        "epoch": int(epoch),
                        "global_update": int(global_update_count),
                        "rank": int(ddp_rank),
                        "loss_synth": float(bwd_stats.get("loss_synth", _last_ls[0])),
                        "loss_meas_hr_last_mb": float(hr_ex["loss_meas_hr"]),
                        "loss_pair_last_mb": float(
                            hr_ex.get("loss_pair", hr_ex["loss_meas_hr"])
                        ),
                        "loss_meas_lr_last_mb": float(lr_ex["loss_meas_lr"]),
                        "loss_meas_safe_last_mb": float(safe_ex["loss_meas_safe"]),
                        "safe_geo": float(safe_ex.get("safe_geo", 0.0)),
                        "safe_copy": float(safe_ex.get("safe_copy", 0.0)),
                        "safe_struct": float(safe_ex.get("safe_struct", 0.0)),
                        "safe_energy": float(safe_ex.get("safe_energy", 0.0)),
                        "geo_active": bool(safe_ex.get("geo_active")),
                        "copy_active": bool(safe_ex.get("copy_active")),
                        "struct_active": bool(safe_ex.get("struct_active")),
                        "energy_active": bool(safe_ex.get("energy_active")),
                        "safety_gradient_mode": str(safety_grad_mode),
                        "rho_h": float(safety_rho_h),
                        "v_lr_norm": safe_ex.get("v_lr_norm"),
                        "w_norm": safe_ex.get("w_norm"),
                        "u_over_v_lr": safe_ex.get("u_over_v_lr"),
                        "dose_saturated": safe_ex.get("dose_saturated"),
                        "safety_compute": bool(safe_ex.get("safety_compute", safety_compute)),
                        "island_dtype": str(safety_island_dtype),
                        "phase_timing_s": bwd_stats.get("phase_timing_s"),
                        "update_wall_s": bwd_stats.get("update_wall_s"),
                        "mem_stats": bwd_stats.get("mem_stats"),
                        "alloc_retries": _alloc_retries,
                        "d_z_geo": safe_ex.get("d_z_geo"),
                        "d_z_copy": safe_ex.get("d_z_copy"),
                        "d_z_struct": safe_ex.get("d_z_struct"),
                        "d_z_energy": safe_ex.get("d_z_energy"),
                        "z_geo": safe_ex.get("z_geo"),
                        "z_copy": safe_ex.get("z_copy"),
                        "z_struct": safe_ex.get("z_struct"),
                        "z_energy": safe_ex.get("z_energy"),
                        "v_norm_geo": safe_ex.get("v_norm_geo"),
                        "v_norm_copy": safe_ex.get("v_norm_copy"),
                        "v_norm_struct": safe_ex.get("v_norm_struct"),
                        "v_norm_energy": safe_ex.get("v_norm_energy"),
                        "u_share_geo": safe_ex.get("u_share_geo"),
                        "u_share_copy": safe_ex.get("u_share_copy"),
                        "u_share_struct": safe_ex.get("u_share_struct"),
                        "u_share_energy": safe_ex.get("u_share_energy"),
                        "r_cancel": safe_ex.get("r_cancel"),
                        "u_norm": safe_ex.get("u_norm"),
                        "loss_meas_safe_value_only": bool(
                            safe_ex.get("loss_meas_safe_value_only", False)
                        ),
                        "dense_only": bool(bwd_stats.get("dense_only", False)),
                        "raw_meas_l1": float(lr_ex.get("raw_meas_l1", 0.0)),
                        "lp_meas_l1": float(lr_ex.get("lp_meas_l1", 0.0)),
                        "alpha_hat": safe_ex.get("alpha_hat"),
                        "copy_hinge_active": bool(safe_ex.get("copy_active")),
                        "copy_activation_fraction_epoch": (
                            float(da_epoch_copy_active) / float(max(len(da_epoch_alphas), 1))
                        ),
                        "m_synth": float(da_mult["synth"]),
                        "m_hr": float(da_mult["hr"]),
                        "m_lr": float(da_mult["lr"]),
                        "m_safe": float(da_mult["safe"]),
                        "cap_scale": bwd_stats.get("cap_scale"),
                        "cap_applied": bwd_stats.get("cap_applied"),
                        "cap_frequency": (
                            float(da_cap_applied) / float(max(da_cap_steps, 1))
                        ),
                        "g_dense_l2": bwd_stats.get("g_dense_l2"),
                        "g_safe_l2_raw": bwd_stats.get("g_safe_l2_raw"),
                        "grads_finite": bwd_stats.get("grads_finite"),
                        "bad_dense_world": bwd_stats.get("bad_dense_world"),
                        "bad_safe_world": bwd_stats.get("bad_safe_world"),
                        "found_inf": bool(
                            bwd_stats.get("bad_dense_world")
                            or bwd_stats.get("bad_safe_world")
                            or bwd_stats.get("overflow_skip")
                        ),
                        "update_skipped": bool(update_skipped),
                        "overflow_skip": bool(bwd_stats.get("overflow_skip")),
                        "amp_unscaled": bwd_stats.get("amp_unscaled"),
                        "pre_amp_nonfinite": bwd_stats.get("pre_amp_nonfinite"),
                        "post_unscale_nonfinite": bwd_stats.get("post_unscale_nonfinite"),
                        "scaler_scale": bwd_stats.get("scaler_scale"),
                        "safety_grad_scale": bwd_stats.get("safety_grad_scale"),
                        "s_safe_halved": bwd_stats.get("s_safe_halved"),
                        "h_real_amp_dtype": bwd_stats.get("h_real_amp_dtype"),
                        "dog_band_energy": dog_e,
                        "volume_id": vol_id,
                        "crop_origin": list(origin_m),
                        "replay_seed": int(seed_u),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "anchor_valid": bool(bwd_stats.get("anchor_valid", True)),
                        "anchor_invalid_reason": bwd_stats.get("anchor_invalid_reason"),
                        "valid_voxel_frac": bwd_stats.get("valid_voxel_frac"),
                        "is_foreground": bwd_stats.get("is_foreground"),
                    }
                    with open(da_stats_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row_da) + "\n")

                if update_skipped:
                    # Distinct from inactive envelope: overflow skip does not
                    # advance the successful-update counter.
                    continue

                da_nonfinite_g_steps = 0

                global_update_count += 1
                n += 1
                sum_total += float(loss.item()) if torch.is_tensor(loss) else float(loss)
                sum_synth += float(ls.detach().item()) if torch.is_tensor(ls) else float(ls)
                sum_meas += float(lm.item()) if torch.is_tensor(lm) else float(lm)
                sum_lpips_synth += (
                    float(lps.detach().item()) if torch.is_tensor(lps) else float(lps)
                )
                # Scheduled no-update integrity audits (full-run: 20/100/500).
                if da_panel_crops is not None:
                    from scripts.lmeas_dual_anchor.fixed_val_panel import (
                        should_run_integrity_audit,
                    )

                    _integ_ups = list(
                        [0]
                        if da_panel_cfg.get("integrity_updates") is None
                        else da_panel_cfg.get("integrity_updates")
                    )
                    if should_run_integrity_audit(
                        int(global_update_count), integrity_updates=_integ_ups
                    ):
                        from scripts.lmeas_dual_anchor.fixed_val_panel import (
                            enforce_fixed_panel_integrity_gates,
                        )

                        _aud_tag = (
                            f"fixed_val_panel_update_{int(global_update_count):04d}"
                        )
                        _aud = _run_da_fixed_panel(
                            epoch=int(epoch),
                            global_update=int(global_update_count),
                            with_grad_health=True,
                            tag=_aud_tag,
                        )
                        if is_main:
                            enforce_fixed_panel_integrity_gates(
                                _aud,
                                require_grad_health=True,
                                tag=_aud_tag,
                            )
                        if ddp_on:
                            dist.barrier()
                if (
                    is_main
                    and int(tcfg.get("log_every", 10)) > 0
                    and global_update_count % int(tcfg.get("log_every", 10)) == 0
                ):
                    _ar_log = None
                    _ms_log = bwd_stats.get("mem_stats")
                    if isinstance(_ms_log, dict):
                        _ar_log = _ms_log.get("num_alloc_retries")
                    print(
                        f"step={global_update_count} epoch={epoch} "
                        f"loss_synth={float(bwd_stats.get('loss_synth', 0.0)):.6g} "
                        f"loss_meas_hr_last_mb={float(hr_ex['loss_meas_hr']):.6g} "
                        f"loss_meas_lr_last_mb={float(lr_ex['loss_meas_lr']):.6g} "
                        f"loss_meas_safe_last_mb={float(safe_ex['loss_meas_safe']):.6g} "
                        f"safe_geo={float(safe_ex.get('safe_geo', 0.0)):.6g} "
                        f"safe_copy={float(safe_ex.get('safe_copy', 0.0)):.6g} "
                        f"safe_struct={float(safe_ex.get('safe_struct', 0.0)):.6g} "
                        f"safe_energy={float(safe_ex.get('safe_energy', 0.0)):.6g} "
                        f"m_hr={float(da_mult['hr']):.6g} m_lr={float(da_mult['lr']):.6g} "
                        f"m_safe={float(da_mult['safe']):.6g} "
                        f"u_over_v_lr={safe_ex.get('u_over_v_lr')} "
                        f"cap_scale={bwd_stats.get('cap_scale')} "
                        f"scaler_scale={bwd_stats.get('scaler_scale')} "
                        f"overflow_skip={bool(bwd_stats.get('overflow_skip'))} "
                        f"alloc_retries={_ar_log} "
                        f"cap_freq={float(da_cap_applied) / float(max(da_cap_steps, 1)):.4g}"
                        + (
                            f" wall_s={bwd_stats.get('update_wall_s')} "
                            f"phases={bwd_stats.get('phase_timing_s')}"
                            if _phase_timing
                            else ""
                        ),
                        flush=True,
                    )
                # Dual-anchor path owns update counting; skip shared post-step.
                if max_updates is not None and global_update_count >= int(max_updates):
                    stop_updates = True
                    break
                continue

            # ---- Pair-conditioned 3-phase DDP path (gated) ----
            if pcm_on and use_real and real_iter is not None:
                from pair_conditioned_measurement import (
                    compute_L_obs,
                    compute_L_sf,
                    compute_pair_branch,
                    make_replay_generator,
                    replay_seed_u64,
                    sf_scalar_energy,
                    weighted_meas_total,
                )
                from scripts.pin_sf_guardrail.context import upsample_u

                zero = torch.zeros((), device=device)
                ls = lm = llf = lps = lpr = lag = zero
                l_pair = l_obs = l_sf = zero
                _first_bwd_ctx = stage_b_split_bwd_first_sync_ctx(
                    sr_model, ddp_on=ddp_on, split_bwd=True
                )
                amp_ctx = autocast() if (use_amp and scaler is not None) else nullcontext()

                with amp_ctx:
                    loss_s, ls, lps, las = _synth_terms()
                lag = las
                if use_amp and scaler is not None:
                    with _first_bwd_ctx:
                        if loss_s.requires_grad:
                            scaler.scale(loss_s).backward()
                else:
                    with _first_bwd_ctx:
                        if loss_s.requires_grad:
                            loss_s.backward()

                rbatch = next(real_iter)
                rbatch = _move_batch(rbatch, device)
                lr_full = rbatch["lr"]
                hr_full = rbatch["hr"]
                scale_b = _batch_scale_value(rbatch, default=4.0)
                scale_i = int(round(scale_b))
                lr_meas, hr_meas, origin_m = crop_paired_meas_lr_hr(
                    lr_full,
                    hr_full,
                    int(meas_lr_side),
                    scale=scale_i,
                    center=False,
                    origin=_meas_origin_from_batch(rbatch),
                )
                lr_meas = lr_meas.to(device)
                hr_meas = hr_meas.to(device)

                def _d_fwd(h_in: torch.Tensor, l_ref: torch.Tensor) -> torch.Tensor:
                    return forward_degradation_to_lr(
                        d_model,
                        h_in.to(d_dev),
                        l_ref.to(d_dev),
                        query_chunk_size=query_chunk,
                    )

                # Phase 2: actual-LR forward → w_obs L_obs + w_sf L_sf (no_sync)
                with amp_ctx:
                    hr_d, hr_h, hr_w = hr_dhw_from_lr_scale(lr_meas, scale_b)
                    h_real = render_dense_sr(
                        sr_core,
                        lr_meas,
                        hr_h,
                        hr_w,
                        hr_d=hr_d,
                        scale=scale_i,
                        query_chunk_size=query_chunk,
                    )
                    lr_hat = _d_fwd(h_real, lr_meas)
                    with torch.no_grad():
                        lr_hat_ref = _d_fwd(hr_meas, lr_meas).detach()
                    assert pcm_mach is not None and pcm_scales is not None
                    l_obs, obs_stats = compute_L_obs(
                        lr_hat,
                        lr_meas.to(d_dev),
                        lr_hat_ref,
                        mach=pcm_mach,
                        scales=pcm_scales,
                        beta=pcm_beta_obs,
                    )
                    l_obs = l_obs.to(device)
                    c_ctx = upsample_u(
                        lr_meas.float(), tuple(int(s) for s in h_real.shape[-3:])
                    ).detach()
                    if pcm_sf_model is not None and pcm_sf_spatial is not None:
                        s_pred = sf_scalar_energy(
                            pcm_sf_model, h_real.float(), c_ctx, pcm_sf_spatial
                        )
                        with torch.no_grad():
                            s_ref = sf_scalar_energy(
                                pcm_sf_model, hr_meas.float(), c_ctx, pcm_sf_spatial
                            ).detach()
                        l_sf, sf_stats = compute_L_sf(
                            s_pred, s_ref, scales=pcm_scales, beta=pcm_beta_sf
                        )
                        l_sf = l_sf.to(device)
                    else:
                        l_sf = zero
                        sf_stats = {"S_pred": 0.0, "S_ref": 0.0, "L_sf": 0.0, "active": False}
                    loss_os = (
                        float(pcm_weights["w_obs"]) * l_obs
                        + float(pcm_weights["w_sf"]) * l_sf
                    )
                    loss_os = float(lambda_meas) * loss_os

                skip_os = (
                    float(l_obs.detach().item()) == 0.0
                    and float(l_sf.detach().item()) == 0.0
                )
                _os_ctx = (
                    sr_model.no_sync()
                    if ddp_on
                    else nullcontext()
                )
                if use_amp and scaler is not None:
                    with _os_ctx:
                        if (not skip_os) and loss_os.requires_grad:
                            scaler.scale(loss_os).backward()
                else:
                    with _os_ctx:
                        if (not skip_os) and loss_os.requires_grad:
                            loss_os.backward()

                # Free actual-LR graph before replay forward.
                diag_l1_dhre_lr = float((lr_hat.detach() - lr_meas.to(lr_hat)).abs().mean().item())
                diag_l1_dhr_lr = float((lr_hat_ref.detach() - lr_meas.to(lr_hat_ref)).abs().mean().item())
                del h_real, lr_hat, loss_os
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # Phase 3: replay forward → w_pair L_pair (sync backward)
                vol_id = "unknown"
                if "dataset_idx" in rbatch:
                    vol_id = int(rbatch["dataset_idx"].reshape(-1)[0].item())
                elif "volume_name" in rbatch:
                    vol_id = str(rbatch["volume_name"])
                seed_u = replay_seed_u64(
                    global_seed=global_seed,
                    epoch=int(epoch),
                    global_update=int(global_update_count),
                    rank=int(ddp_rank),
                    volume_id=vol_id,
                    crop_origin=origin_m,
                )
                gen = make_replay_generator(seed_u)
                l_replay, _r_rep, pair_build_stats = compute_pair_branch(
                    d_model=d_model,
                    forward_d=lambda d, h, l: forward_degradation_to_lr(
                        d, h.to(d_dev), l.to(d_dev), query_chunk_size=query_chunk
                    ),
                    h_r=hr_meas,
                    l_r=lr_meas,
                    mach=pcm_mach,
                    generator=gen,
                    replay_gain=pcm_replay_gain,
                )
                with amp_ctx:
                    h_replay = render_dense_sr(
                        sr_core,
                        l_replay.to(device),
                        hr_h,
                        hr_w,
                        hr_d=hr_d,
                        scale=scale_i,
                        query_chunk_size=query_chunk,
                    )
                    l_pair = (h_replay - hr_meas).abs().mean()
                    loss_p = float(lambda_meas) * float(pcm_weights["w_pair"]) * l_pair

                if use_amp and scaler is not None:
                    if loss_p.requires_grad:
                        scaler.scale(loss_p).backward()
                    _sync_sr_grads()
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if loss_p.requires_grad:
                        loss_p.backward()
                    _sync_sr_grads()
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                    optimizer.step()

                l_meas_total, wt_stats = weighted_meas_total(
                    l_pair, l_obs, l_sf, pcm_weights
                )
                lm = float(lambda_meas) * l_meas_total.detach()
                loss = loss_s.detach() + lm
                _last_sr[0] = h_replay.detach()
                _last_lr[0] = lr_meas.detach()
                _final_sr[0] = _last_sr[0]
                _final_lr[0] = _last_lr[0]

                if pcm_stats_path is not None and (
                    global_update_count % max(1, int(tcfg.get("log_every", 10))) == 0
                ):
                    row_pcm = {
                        "epoch": int(epoch),
                        "global_update": int(global_update_count),
                        "rank": int(ddp_rank),
                        "L_synth": float(_last_ls[0]),
                        **wt_stats,
                        **obs_stats,
                        **sf_stats,
                        **pair_build_stats,
                        "diag_L1_DHreal_Lr": diag_l1_dhre_lr,
                        "diag_L1_DHr_Lr": diag_l1_dhr_lr,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "crop_origin": list(origin_m),
                        "replay_seed": int(seed_u),
                    }
                    with open(pcm_stats_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row_pcm) + "\n")

                global_update_count += 1
                n += 1
                sum_total += float(loss.item()) if torch.is_tensor(loss) else float(loss)
                sum_synth += float(ls.detach().item()) if torch.is_tensor(ls) else float(ls)
                sum_meas += float(lm.item()) if torch.is_tensor(lm) else float(lm)
                sum_pair += float(l_pair.detach().item())
                sum_obs += float(l_obs.detach().item())
                sum_sf += float(l_sf.detach().item())
                sum_lpips_synth += (
                    float(lps.detach().item()) if torch.is_tensor(lps) else float(lps)
                )
                if (
                    is_main
                    and int(tcfg.get("log_every", 10)) > 0
                    and global_update_count % int(tcfg.get("log_every", 10)) == 0
                ):
                    print(
                        f"step={global_update_count} epoch={epoch} "
                        f"L_synth={float(_last_ls[0]):.6g} "
                        f"L_meas={float(lm.item() if torch.is_tensor(lm) else lm):.6g} "
                        f"L_pair={float(l_pair.detach().item()):.6g} "
                        f"L_obs={float(l_obs.detach().item()):.6g} "
                        f"L_sf={float(l_sf.detach().item()):.6g}",
                        flush=True,
                    )
                continue

            def _real_terms():
                if da_on:
                    raise RuntimeError(
                        "pair_conditioned_measurement_dual_anchor.enabled: "
                        "voxel L1 / _real_terms is forbidden. "
                        "Use dual_anchor_losses_and_backward."
                    )
                loss = torch.zeros((), device=device)
                lm = torch.zeros((), device=device)
                llf = torch.zeros((), device=device)
                lpr = torch.zeros((), device=device)
                lar = torch.zeros((), device=device)
                if use_real and real_iter is not None:
                    rbatch = next(real_iter)
                    if (
                        batch_hash_path is not None
                        and batch_hash_n > 0
                        and _hash_logged[0] < batch_hash_n
                    ):
                        row_h = {
                            "global_update": int(global_update_count),
                            "rank": int(ddp_rank),
                            "stream": "real",
                        }
                        lr_t = rbatch.get("lr")
                        if torch.is_tensor(lr_t):
                            row_h["lr_sha256"] = _sha256_tensor_bytes(lr_t)
                            row_h["lr_shape"] = list(lr_t.shape)
                            if lr_t.ndim == 5 and meas_lr_side is not None:
                                lr_meas_h = crop_lr_meas_subcube(
                                    lr_t,
                                    meas_lr_side,
                                    center=False,
                                    origin=_meas_origin_from_batch(rbatch),
                                )
                                row_h["lr_meas_sha256"] = _sha256_tensor_bytes(lr_meas_h)
                                row_h["lr_meas_shape"] = list(lr_meas_h.shape)
                        hr_t = rbatch.get("hr")
                        if torch.is_tensor(hr_t):
                            row_h["hr_sha256"] = _sha256_tensor_bytes(hr_t)
                            row_h["hr_shape"] = list(hr_t.shape)
                        for meta_k in (
                            "crop_z0",
                            "crop_y0",
                            "crop_x0",
                            "flip_x",
                            "flip_y",
                            "flip_z",
                            "meas_z0",
                            "meas_y0",
                            "meas_x0",
                            "dataset_idx",
                            "scale",
                            "valid_voxel_frac",
                            "is_foreground",
                        ):
                            if meta_k in rbatch:
                                v = rbatch[meta_k]
                                if torch.is_tensor(v):
                                    row_h[meta_k] = (
                                        float(v.reshape(-1)[0].item())
                                        if v.is_floating_point()
                                        else int(v.reshape(-1)[0].item())
                                    )
                                else:
                                    row_h[meta_k] = v
                        _append_batch_hash_row(batch_hash_path, row_h)
                        _hash_logged[0] += 1
                    want_sr = float(lambda_meas) > 0 and figures_dir is not None
                    out_real = stage_b_real_losses_on_batch(
                        sr_core,
                        d_model,
                        rbatch,
                        criterion,
                        device,
                        lambda_meas=lambda_meas,
                        lambda_lf=lambda_lf,
                        lf_kernel=lf_kernel,
                        lambda_lpips_real=lambda_lpips_real,
                        lpips_fn=lpips_fn,
                        query_chunk_size=query_chunk,
                        lambda_antigrid=lambda_antigrid,
                        antigrid_flat_frac=antigrid_flat_frac,
                        antigrid_win=antigrid_win,
                        meas_lr_side=meas_lr_side,
                        meas_center_crop=False,
                        d_device=d_dev,
                        return_sr=want_sr,
                        meas_loss_fn=_npsdp_loss_fn_for_batch(rbatch),
                        meas=meas,
                    )
                    if npsdp_on and npsdp_stats_path is not None:
                        _st = _npsdp_last[0]
                        if _st is not None:
                            _st = dict(_st)
                            _st["epoch"] = int(epoch)
                            _st["global_update"] = int(global_update_count)
                            with open(npsdp_stats_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(_st) + "\n")
                            _npsdp_last[0] = None
                    if want_sr:
                        lm, llf, lpr, lar, sr_real, lr_meas = out_real
                        _last_sr[0] = sr_real
                        _last_lr[0] = lr_meas
                        _final_sr[0] = sr_real
                        _final_lr[0] = lr_meas
                    else:
                        lm, llf, lpr, lar = out_real
                        sr_real = lr_meas = None
                    if mp_on:
                        # lm lives on d_dev; do not add it to sr-device terms.
                        loss = loss + llf + lpr + lar
                    else:
                        loss = loss + lm + llf + lpr + lar

                return loss, lm, llf, lpr, lar

            zero = torch.zeros((), device=device)
            ls = lm = llf = lps = lpr = lag = zero
            loss = zero

            if split_bwd:
                _first_bwd_ctx = stage_b_split_bwd_first_sync_ctx(
                    sr_model, ddp_on=ddp_on, split_bwd=True
                )
                if use_amp and scaler is not None:
                    with autocast():
                        loss_s, ls, lps, las = _synth_terms()
                    with _first_bwd_ctx:
                        if loss_s.requires_grad:
                            scaler.scale(loss_s).backward()
                    lag = las
                    with autocast():
                        loss_r, lm, llf, lpr, lar = _real_terms()
                    if loss_r.requires_grad:
                        scaler.scale(loss_r).backward()
                    if mp_on and lm.requires_grad:
                        scaler.scale(lm).backward()
                    lag = lag + lar
                    if mp_on:
                        loss = (
                            float(loss_s.detach().item())
                            + float(lm.detach().item())
                            + float(loss_r.detach().item())
                        )
                    else:
                        loss = loss_s.detach() + loss_r.detach()
                    _sync_sr_grads()
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                        if d_optimizer is not None:
                            torch.nn.utils.clip_grad_norm_(d_model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    if d_optimizer is not None:
                        scaler.step(d_optimizer)
                    scaler.update()
                else:
                    loss_s, ls, lps, las = _synth_terms()
                    with _first_bwd_ctx:
                        if loss_s.requires_grad:
                            loss_s.backward()
                    lag = las
                    loss_r, lm, llf, lpr, lar = _real_terms()
                    if loss_r.requires_grad:
                        loss_r.backward()
                    if mp_on and lm.requires_grad:
                        lm.backward()
                    lag = lag + lar
                    if mp_on:
                        loss = (
                            float(loss_s.detach().item())
                            + float(lm.detach().item())
                            + float(loss_r.detach().item())
                        )
                    else:
                        loss = loss_s.detach() + loss_r.detach()
                    _sync_sr_grads()
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                        if d_optimizer is not None:
                            torch.nn.utils.clip_grad_norm_(d_model.parameters(), grad_clip)
                    optimizer.step()
                    if d_optimizer is not None:
                        d_optimizer.step()
            else:
                def _compute_loss():
                    loss_s, ls_, lps_, las_ = _synth_terms()
                    loss_r, lm_, llf_, lpr_, lar_ = _real_terms()
                    return (
                        loss_s + loss_r,
                        ls_,
                        lm_,
                        llf_,
                        lps_,
                        lpr_,
                        las_ + lar_,
                    )

                if use_amp and scaler is not None:
                    with autocast():
                        loss, ls, lm, llf, lps, lpr, lag = _compute_loss()
                    scaler.scale(loss).backward()
                    _sync_sr_grads()
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                        if d_optimizer is not None:
                            torch.nn.utils.clip_grad_norm_(d_model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    if d_optimizer is not None:
                        scaler.step(d_optimizer)
                    scaler.update()
                else:
                    loss, ls, lm, llf, lps, lpr, lag = _compute_loss()
                    loss.backward()
                    _sync_sr_grads()
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(sr_model.parameters(), grad_clip)
                        if d_optimizer is not None:
                            torch.nn.utils.clip_grad_norm_(d_model.parameters(), grad_clip)
                    optimizer.step()
                    if d_optimizer is not None:
                        d_optimizer.step()

            def _as_float(x) -> float:
                return float(x.item()) if torch.is_tensor(x) else float(x)

            sum_total += _as_float(loss)
            sum_synth += _as_float(ls)
            sum_meas += _as_float(lm)
            sum_surr += float(_last_surr[0])
            sum_lf += _as_float(llf)
            sum_lpips_synth += _as_float(lps)
            sum_lpips_real += _as_float(lpr)
            sum_antigrid += _as_float(lag)
            n += 1
            global_update_count += 1
            if is_main:
                le = int(tcfg.get("log_every", 0) or 0)
                if global_update_count == 1 or (le > 0 and global_update_count % le == 0):
                    print(
                        f"step={global_update_count} epoch={epoch} "
                        f"L_synth={_as_float(_last_ls[0]):.6g} "
                        f"L_meas={_as_float(lm):.6g} "
                        f"loss_surr={float(_last_surr[0]):.6g}",
                        flush=True,
                    )
            # Opt-in periodic complete checkpoints.
            if (
                is_main
                and ckpt_every is not None
                and global_update_count > 0
                and global_update_count % int(ckpt_every) == 0
            ):
                step_meta = {
                    "params": n_params,
                    "measurement_stage": "sr",
                    "freeze_d": freeze_d,
                    "global_step": int(global_update_count),
                    "schedule_index": int(global_update_count),
                    "rng": _capture_rng_state(),
                }
                save_checkpoint(
                    out_dir / f"ckpt_step_{global_update_count:04d}.pt",
                    sr_core,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    meta=step_meta,
                    degradation=d_model,
                    d_optimizer=d_optimizer,
                    d_scheduler=d_scheduler,
                    scaler=scaler,
                )
                print(
                    f"  saved ckpt_step_{global_update_count:04d}.pt "
                    f"(global_step={global_update_count})",
                    flush=True,
                )
            if max_updates is not None and global_update_count >= int(max_updates):
                stop_updates = True
                break

        # Validation: synth L1 remains descriptive only when present.
        # Dual-anchor also runs the fixed Femur_74 val panel (not for tuning).
        # Rank 0 only (unwrapped core) so DDP.forward is not required of other ranks.
        sr_model.eval()
        d_model.eval()
        v_total = 0.0
        v_n = 0
        da_panel_summary: Optional[Dict[str, Any]] = None
        if is_main:
            with torch.no_grad():
                if lambda_synth > 0 and "val_synth" in loaders:
                    for i, batch in enumerate(loaders["val_synth"]):
                        if max_iters is not None and i >= max_iters:
                            break
                        pred, target, dense = batch_forward(sr_core, batch, device)
                        # PIN Stage-B val: L1 only (no GradLoss / dense-map path).
                        vloss = criterion(pred, target)
                        v_total += float(vloss.item())
                        v_n += 1
                elif (not da_on) and lambda_meas > 0 and "val_real" in loaders:
                    for i, batch in enumerate(loaders["val_real"]):
                        if max_iters is not None and i >= max_iters:
                            break
                        vloss = measurement_loss_on_batch(
                            sr_core,
                            d_model,
                            batch,
                            criterion,
                            device,
                            lambda_meas=lambda_meas,
                            query_chunk_size=query_chunk,
                            meas_lr_side=meas_lr_side,
                            meas_center_crop=True,
                            d_device=d_dev,
                        )
                        v_total += float(vloss.item())
                        v_n += 1
            if da_on:
                # Outside no_grad: panel may run no-update grad-health probes.
                from scripts.lmeas_dual_anchor.fixed_val_panel import (
                    enforce_fixed_panel_integrity_gates,
                    should_run_integrity_epoch_audit,
                )

                _ep_tag = f"fixed_val_panel_epoch_{int(epoch):04d}"
                # Always collect descriptive panel; hard gates on §14 epoch set.
                da_panel_summary = _run_da_fixed_panel(
                    epoch=int(epoch),
                    global_update=int(global_update_count),
                    with_grad_health=False,
                    tag=_ep_tag,
                )
                if should_run_integrity_epoch_audit(int(epoch)):
                    enforce_fixed_panel_integrity_gates(
                        da_panel_summary,
                        require_grad_health=False,
                        tag=_ep_tag,
                    )
                if da_panel_summary is not None:
                    da_val_alphas = list(da_panel_summary.get("alpha_hats") or [])
                    if v_n == 0:
                        # Descriptive stand-in when synth val is absent.
                        hr_m = da_panel_summary.get("mean_loss_meas_hr") or 0.0
                        lr_m = da_panel_summary.get("mean_loss_meas_lr") or 0.0
                        v_total = float(hr_m) + float(lr_m)
                        v_n = 1

        if scheduler is not None:
            scheduler.step()
        if d_scheduler is not None:
            d_scheduler.step()

        if is_main:
            val_loss = v_total / max(1, v_n)
            logged_loss = sum_total / max(1, n)
            row = {
                "epoch": epoch,
                "loss": logged_loss,
                "val_loss": val_loss,
                "loss_synth": sum_synth / max(1, n),
                "loss_meas": sum_meas / max(1, n),
                "loss_lf": sum_lf / max(1, n),
                "loss_lpips_synth": sum_lpips_synth / max(1, n),
                "loss_lpips_real": sum_lpips_real / max(1, n),
                "loss_antigrid": sum_antigrid / max(1, n),
                "lr": optimizer.param_groups[0]["lr"],
                "d_lr": (
                    d_optimizer.param_groups[0]["lr"]
                    if d_optimizer is not None
                    else 0.0
                ),
                "seconds": round(time.time() - t0, 3),
            }
            if da_on:
                from pair_conditioned_measurement_dual_anchor import (
                    alpha_hat_trajectory,
                    copy_activation_fraction,
                    evaluate_copy_hardstop_policy,
                )

                _copy_blk = da_cfg.get("copy") or {}
                _wthr = _copy_blk.get("warning_threshold")
                _hthr = _copy_blk.get("hard_threshold")
                _train_traj = alpha_hat_trajectory(da_epoch_alphas)
                _train_act = copy_activation_fraction(da_epoch_alphas, float(_wthr)) if _wthr is not None else None
                row["copy_activation_fraction_train"] = _train_act
                row["alpha_hat_train_trajectory"] = _train_traj
                if da_panel_summary is not None:
                    row["fixed_val_panel"] = {
                        "mean_loss_meas_hr": da_panel_summary.get("mean_loss_meas_hr"),
                        "mean_loss_meas_lr": da_panel_summary.get("mean_loss_meas_lr"),
                        "mean_loss_meas_safe": da_panel_summary.get("mean_loss_meas_safe"),
                        "mean_safe_geo": da_panel_summary.get("mean_safe_geo"),
                        "mean_safe_copy": da_panel_summary.get("mean_safe_copy"),
                        "mean_safe_struct": da_panel_summary.get("mean_safe_struct"),
                        "mean_safe_energy": da_panel_summary.get("mean_safe_energy"),
                        "active_count_geo": da_panel_summary.get("active_count_geo"),
                        "active_count_copy": da_panel_summary.get("active_count_copy"),
                        "active_count_struct": da_panel_summary.get("active_count_struct"),
                        "active_count_energy": da_panel_summary.get("active_count_energy"),
                        "panel_hash": (da_panel_summary.get("panel") or {}).get(
                            "panel_hash"
                        ),
                        "training_excluded": True,
                        "test_excluded": True,
                        "descriptive_only": True,
                        "not_used_for_tuning": True,
                    }
                    row["val_loss_note"] = (
                        "synth_L1_descriptive"
                        if (lambda_synth > 0 and "val_synth" in loaders)
                        else "fixed_panel_hr_lr_descriptive"
                    )
                # Fixed val evaluation only (da_val_alphas). Train crops are
                # trajectory logs, not a hard-stop. Single-crop hard exceed
                # is never a stop. Do not retune thresholds on object-eval.
                if da_copy_tracker is not None and _wthr is not None and _hthr is not None:
                    da_copy_tracker = evaluate_copy_hardstop_policy(
                        da_copy_tracker,
                        da_val_alphas,
                        warning_threshold=float(_wthr),
                        hard_threshold=float(_hthr),
                    )
                    row["copy_hardstop"] = {
                        "hard_stop": da_copy_tracker.get("hard_stop"),
                        "hard_stop_reason": da_copy_tracker.get("hard_stop_reason"),
                        "n_fixed_evals": da_copy_tracker.get("n_fixed_evals"),
                        "consecutive_median_ge_warning": da_copy_tracker.get(
                            "consecutive_median_ge_warning"
                        ),
                        "consecutive_p90_ge_hard": da_copy_tracker.get(
                            "consecutive_p90_ge_hard"
                        ),
                        "last_activation_fraction": da_copy_tracker.get(
                            "last_activation_fraction"
                        ),
                        "single_crop_hard_exceed_is_not_stop": True,
                    }
                    if da_copy_tracker.get("hard_stop"):
                        raise RuntimeError(
                            "dual-anchor copy hard-stop: "
                            + str(da_copy_tracker.get("hard_stop_reason"))
                        )
            meta = {
                "params": n_params,
                "val_loss": val_loss,
                "measurement_stage": "sr",
                "freeze_d": freeze_d,
                "global_step": int(global_update_count),
                "schedule_index": int(global_update_count),
                "rng": _capture_rng_state(),
            }
            if pcm_on:
                meta["protocol"] = "PIN_PAIR_CONDITIONED_MEASUREMENT_V1"
            if ckpt_always_last:
                save_checkpoint(
                    out_dir / "ckpt_last.pt",
                    sr_core,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    meta=meta,
                    degradation=d_model,
                    d_optimizer=d_optimizer,
                    d_scheduler=d_scheduler,
                    scaler=scaler,
                )
                export_sr_weights(out_dir / "sr_last.pt", sr_core)
                print(
                    f"  saved ckpt_last.pt (epoch={epoch} "
                    f"global_step={global_update_count})",
                    flush=True,
                )
            save_epoch_ckpt = int(epoch) in ckpt_epoch_planned
            if save_epoch_ckpt:
                save_checkpoint(
                    out_dir / f"ckpt_epoch_{epoch:04d}.pt",
                    sr_core,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    meta=meta,
                    degradation=d_model,
                    d_optimizer=d_optimizer,
                    d_scheduler=d_scheduler,
                    scaler=scaler,
                )
                print(
                    f"  saved ckpt_epoch_{epoch:04d}.pt (global_step={global_update_count})",
                    flush=True,
                )
            if val_loss < best_val:
                best_val = val_loss
                best_name = "ckpt_best_val.pt" if pcm_on else "ckpt_best.pt"
                save_checkpoint(
                    out_dir / best_name,
                    sr_core,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    meta={
                        **meta,
                        "best_val_loss": best_val,
                        "note": (
                            "diagnostic only; official endpoint is epoch 100"
                            if pcm_on
                            else ""
                        ),
                    },
                    degradation=d_model,
                    d_optimizer=d_optimizer,
                    d_scheduler=d_scheduler,
                    scaler=scaler,
                )
                export_sr_weights(out_dir / "sr_best.pt", sr_core)
                print(f"  saved {best_name} (val_loss={best_val:.6f})")
            if pcm_on:
                row["loss_pair"] = sum_pair / max(1, n)
                row["loss_obs"] = sum_obs / max(1, n)
                row["loss_sf"] = sum_sf / max(1, n)
                row["w_pair"] = float(pcm_weights.get("w_pair", 0.0))
                row["w_obs"] = float(pcm_weights.get("w_obs", 0.0))
                row["w_sf"] = float(pcm_weights.get("w_sf", 0.0))
            history.append(row)
            append_csv(out_dir / "curves.csv", row)
            print(row)
        if ddp_on:
            dist.barrier()
        # Graceful epoch-boundary stop: rank0 checks stop_file after ckpt_last
        # save + barrier, then broadcasts so all ranks exit together (EXIT 0).
        stop_flag = torch.zeros(1, device=device, dtype=torch.int64)
        if is_main and stop_file_path.is_file():
            stop_flag[0] = 1
            print(
                f"graceful_stop_after_epoch={epoch} stop_file={stop_file_path}",
                flush=True,
            )
        if ddp_on:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            if (not is_main) and ddp_on:
                print(
                    f"graceful_stop_after_epoch={epoch} (broadcast)",
                    flush=True,
                )
            break
        if stop_updates:
            break

    if is_main:
        save_json(out_dir / "history.json", history)
        print(f"done -> {out_dir} best_val_loss={best_val}")
    if ddp_on:
        dist.barrier()
