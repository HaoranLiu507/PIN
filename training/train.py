"""Train the frozen forward operator or the PIN super-resolution model."""
from __future__ import annotations

import sys
import argparse
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.loaders import build_loaders
from losses import L1GradLoss, L1OnlyLoss
from measurement_train import (
    ddp_env_ranks,
    init_stage_a_nccl,
    measurement_enabled,
    run_measurement_training,
    validate_measurement_cfg,
    validate_train_parallel_flags,
)
from models import build_model, is_discrete_sr
from utils import (
    append_csv,
    count_parameters,
    load_config,
    save_checkpoint,
    save_json,
    select_device,
    set_seed,
)


def build_optimizer(model: torch.nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    tcfg = cfg.get("train", {})
    lr = float(tcfg.get("lr", 4e-4))
    name = str(tcfg.get("optimizer", "adam")).lower()
    # V3 §12: fused/foreach are objective-preserving when the step matches.
    # Prefer fused when requested; else foreach; else default.
    fused = bool(tcfg.get("optimizer_fused", False))
    foreach = bool(tcfg.get("optimizer_foreach", False))
    opt_kw: Dict[str, Any] = {"lr": lr}
    if fused:
        opt_kw["fused"] = True
    elif foreach:
        opt_kw["foreach"] = True
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **opt_kw)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **opt_kw)
    raise ValueError(f"Unknown optimizer: {name}")


def resolve_scheduler_spec(cfg: Dict[str, Any]) -> tuple:
    """Scheduler name, Cosine ``T_max``, ``eta_min``.

    Accepts historical ``train.scheduler: cosine`` (``T_max = train.epochs``)
    or a mapping ``train.scheduler: {name: cosine, T_max: 200}`` so a 100-epoch
    protocol can keep the full_v1 200-epoch cosine trajectory.
    """
    tcfg = cfg.get("train", {}) or {}
    raw = tcfg.get("scheduler", "cosine")
    epochs = int(tcfg.get("epochs", 2))
    eta_min = float(tcfg.get("eta_min", 1e-6))
    tmax = tcfg.get("T_max", tcfg.get("t_max"))
    if isinstance(raw, dict):
        name = str(raw.get("name", raw.get("type", "cosine"))).lower()
        if raw.get("T_max", raw.get("t_max")) is not None:
            tmax = raw.get("T_max", raw.get("t_max"))
        if raw.get("eta_min") is not None:
            eta_min = float(raw["eta_min"])
        t0 = raw.get("t_0", raw.get("T_0", tcfg.get("t_0", 50)))
    else:
        name = str(raw).lower()
        t0 = tcfg.get("t_0", 50)
    if tmax is None:
        tmax = epochs
    return name, max(1, int(tmax)), float(eta_min), int(t0)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict[str, Any]):
    name, tmax, eta_min, t0 = resolve_scheduler_spec(cfg)
    if name in ("none", "null", ""):
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=tmax, eta_min=eta_min
        )
    if name in ("sgdr", "cosine_warm_restarts"):
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=t0, eta_min=eta_min
        )
    raise ValueError(f"Unknown scheduler: {name}")


def _batch_forward(model, batch, device):
    """INR: (lr,coords,cell)->(B,Q,C); discrete SR: lr->dense vs hr (2D or 3D)."""
    lr = batch["lr"].to(device)
    if is_discrete_sr(model):
        hr = batch["hr"].to(device)
        if isinstance(hr, list) or isinstance(lr, list):
            raise RuntimeError(
                "Discrete SR training requires fixed-scale batches with uniform shapes; "
                "set data.fixed_scale (auto-filled from model.scale)."
            )
        scale = getattr(model, "scale", None)
        if hasattr(model, "scales") and scale is not None:
            pred = model(lr, scale=int(scale))
        else:
            pred = model(lr)
        # Compare trailing spatial dims (HW for 4D, DHW for 5D).
        if pred.shape[2:] != hr.shape[2:]:
            raise RuntimeError(
                f"SR/HR spatial mismatch: pred={tuple(pred.shape)} hr={tuple(hr.shape)} "
                f"(model.scale={scale}). Use integer fixed_scale matching model.scale."
            )
        return pred, hr, True
    coords = batch["coords"].to(device)
    gt = batch["gt"].to(device)
    cell = batch["cell"].to(device)
    pred = model(lr, coords, cell)
    return pred, gt, False


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: L1GradLoss,
    device: torch.device,
    scaler: Optional[GradScaler],
    max_iters: Optional[int],
    use_amp: bool,
    grad_clip: float,
) -> Dict[str, float]:
    model.train()
    total = 0.0
    n = 0
    for i, batch in enumerate(loader):
        if max_iters is not None and i >= max_iters:
            break

        optimizer.zero_grad(set_to_none=True)
        if use_amp and device.type == "cuda" and scaler is not None:
            with autocast():
                pred, target, dense = _batch_forward(model, batch, device)
                loss = criterion(
                    pred,
                    target,
                    pred_img=pred if dense else None,
                    target_img=target if dense else None,
                )
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred, target, dense = _batch_forward(model, batch, device)
            loss = criterion(
                pred,
                target,
                pred_img=pred if dense else None,
                target_img=target if dense else None,
            )
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total += float(loss.item())
        n += 1
    return {"loss": total / max(1, n)}


@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    loader,
    criterion: L1GradLoss,
    device: torch.device,
    max_iters: Optional[int] = 5,
) -> Dict[str, float]:
    model.eval()
    total = 0.0
    n = 0
    for i, batch in enumerate(loader):
        if max_iters is not None and i >= max_iters:
            break
        pred, target, dense = _batch_forward(model, batch, device)
        loss = criterion(
            pred,
            target,
            pred_img=pred if dense else None,
            target_img=target if dense else None,
        )
        total += float(loss.item())
        n += 1
    return {"val_loss": total / max(1, n)}


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="PIN Phase-0 INR-SR trainer")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--device", type=str, default=None, help="cpu|cuda (overrides config)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    ddp = validate_train_parallel_flags(cfg)
    ddp_inited = False
    rank = 0
    if ddp:
        # Stage A/B DDP: ranks before mkdir/save_json; bind cuda:LOCAL_RANK (not GPU0).
        _, local_rank, _ = ddp_env_ranks()
        device = init_stage_a_nccl(local_rank)
        ddp_inited = True
        rank = int(dist.get_rank())
    else:
        device_req = args.device or cfg.get("device", "cuda")
        device = select_device(device_req)

    exp = cfg.get("experiment", {})
    out_dir = Path(args.out or exp.get("out_dir", "experiments")) / exp.get(
        "name", Path(args.config).stem
    )
    try:
        if (not ddp) or rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            save_json(out_dir / "config.json", cfg)
        if ddp:
            dist.barrier()

        # Opt-in measurement pipeline (Stage degradation / Stage sr).
        if measurement_enabled(cfg):
            validate_measurement_cfg(cfg)
            from pair_conditioned_measurement_dual_anchor import (
                assert_dual_anchor_recognized,
            )

            assert_dual_anchor_recognized(cfg)
            run_measurement_training(
                cfg,
                device=device,
                out_dir=out_dir,
                build_optimizer=build_optimizer,
                build_scheduler=build_scheduler,
                batch_forward=_batch_forward,
            )
            return

        model = build_model(cfg).to(device)
        n_params = count_parameters(model)
        print(f"model={cfg.get('model', {}).get('name')} params={n_params} device={device}")

        loaders = build_loaders(cfg)
        # Volumetric PIN / 3D: pure L1 (GradLoss historically a no-op on 3D INR).
        data_name = str((cfg.get("data") or {}).get("name", "")).lower()
        model_name = str((cfg.get("model") or {}).get("name", "")).lower()
        is_vol_3d = data_name in {"vodasure3d", "ct3d"} or "3d" in model_name
        if is_vol_3d:
            criterion = L1OnlyLoss()
        else:
            criterion = L1GradLoss(
                lambda_grad=float(cfg.get("loss", {}).get("lambda_grad", 0.0))
            )
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)

        tcfg = cfg.get("train", {})
        use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
        scaler = GradScaler(enabled=use_amp) if use_amp else None
        epochs = int(tcfg.get("epochs", 2))
        max_iters = tcfg.get("iters_per_epoch", None)
        if max_iters is not None:
            max_iters = int(max_iters)
        grad_clip = float(tcfg.get("grad_clip", 0.0))

        history = []
        best_val = float("inf")
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr = train_one_epoch(
                model,
                loaders["train"],
                optimizer,
                criterion,
                device,
                scaler,
                max_iters,
                use_amp,
                grad_clip,
            )
            va = validate_epoch(model, loaders["val"], criterion, device, max_iters=max_iters)
            if scheduler is not None:
                scheduler.step()
            val_loss = float(va["val_loss"])
            row = {
                "epoch": epoch,
                "loss": tr["loss"],
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - t0, 3),
            }
            history.append(row)
            append_csv(out_dir / "curves.csv", row)
            print(row)

            meta = {"params": n_params, "val_loss": val_loss}
            save_checkpoint(
                out_dir / "ckpt_last.pt",
                model,
                optimizer,
                scheduler,
                epoch=epoch,
                meta=meta,
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    out_dir / "ckpt_best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    meta={**meta, "best_val_loss": best_val},
                )
                print(f"  saved ckpt_best.pt (val_loss={best_val:.6f})")

        save_json(out_dir / "history.json", history)
        print(f"done -> {out_dir} best_val_loss={best_val}")
    finally:
        if ddp_inited and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
