"""Shared utilities: config, device, metrics, checkpoint, image IO."""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import yaml
from PIL import Image


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg if cfg is not None else {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "cuda") -> torch.device:
    req = (requested or "cuda").strip().lower()
    if req.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda") if req == "cuda" else torch.device(req)
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Any = None,
    epoch: int = 0,
    meta: Optional[Dict[str, Any]] = None,
    *,
    degradation: Any = None,
    d_optimizer: Optional[torch.optim.Optimizer] = None,
    d_scheduler: Any = None,
    scaler: Any = None,
) -> None:
    """Save training checkpoint.

    Legacy / eval / infer always read ``model``. Optional measurement keys:
    ``degradation``, ``d_optimizer``, ``d_scheduler``. Stage-A saves D under
    both ``model`` and ``degradation`` so Stage-B can load either.

    Opt-in ``scaler`` (e.g. ``torch.cuda.amp.GradScaler``): written only when
    not None so default callers keep the historical payload keys.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model": model.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if degradation is not None:
        payload["degradation"] = (
            degradation.state_dict() if hasattr(degradation, "state_dict") else degradation
        )
    if d_optimizer is not None:
        payload["d_optimizer"] = d_optimizer.state_dict()
    if d_scheduler is not None:
        payload["d_scheduler"] = d_scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = (
            scaler.state_dict() if hasattr(scaler, "state_dict") else scaler
        )
    # Atomic replace in the same directory so readers never see a partial file.
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Any = None,
    map_location: Union[str, torch.device] = "cpu",
    *,
    scaler: Any = None,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Drop a leading ``module.`` from DDP/DP keys when present."""
    if not state_dict:
        return state_dict
    return {
        (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def load_degradation_checkpoint(
    path: Union[str, Path],
    degradation: torch.nn.Module,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load D weights from Stage-A (``model`` and/or ``degradation``) or Stage-B.

    Prefers ``degradation`` when present; falls back to ``model`` for Stage-A
    checkpoints that store D under the legacy key. Unwraps ``module.`` prefixes.
    """
    path = Path(path)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "degradation" in ckpt:
        sd = ckpt["degradation"]
    elif "model" in ckpt:
        sd = ckpt["model"]
    else:
        raise KeyError(
            f"Checkpoint {path} has neither 'degradation' nor 'model' state_dict for D"
        )
    degradation.load_state_dict(_strip_module_prefix(sd))
    return ckpt


def shave_border(img: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return img
    if img.ndim == 3:
        return img[border:-border, border:-border, :]
    return img[border:-border, border:-border]


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """PSNR over all elements (2D HxW, RGB HxWxC, or 3D DxHxW volumes)."""
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    mse = np.mean((pred - target) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((data_range ** 2) / mse))


# PIN Gaussian SSIM (Wang-style; skimage ``gaussian_weights=True``).
# VoxelSR currently passes ``gaussian_weight`` (singular), which may not
# enable Gaussian weights — PIN does not copy that typo.
VODASURE_SSIM_KW = {
    "gaussian_weights": True,
    "sigma": 1.5,
    "use_sample_covariance": False,
    "win_size": 11,
}


def ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0, **kwargs) -> float:
    """SSIM for 2D gray, RGB (channel last), or 3D gray volumes (D,H,W).

    Extra ``kwargs`` are forwarded to ``skimage.metrics.structural_similarity``.
    PIN VoDaSuRe eval uses ``VODASURE_SSIM_KW`` (correct Gaussian). VoxelSR's
    public evaluator currently passes ``gaussian_weight`` (singular) and may
    not enable Gaussian weights; PIN does not copy that typo.
    """
    from skimage.metrics import structural_similarity as ski_ssim

    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"ssim shape mismatch: {pred.shape} vs {target.shape}")
    call = dict(data_range=data_range)
    call.update(kwargs)
    if pred.ndim == 2:
        return float(ski_ssim(pred, target, **call))
    if pred.ndim == 3 and pred.shape[-1] in (1, 3, 4):
        # HxWxC image
        call.setdefault("channel_axis", -1)
        return float(ski_ssim(pred, target, **call))
    if pred.ndim == 3:
        # Volumetric grayscale (D, H, W)
        return float(ski_ssim(pred, target, **call))
    if pred.ndim == 4:
        # (D,H,W,C) — rare; treat last axis as channels
        call.setdefault("channel_axis", -1)
        return float(ski_ssim(pred, target, **call))
    raise ValueError(f"ssim expects 2D/3D/4D arrays, got shape {pred.shape}")


def tensor_to_numpy_image(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) or (H,W) float [0,1] -> HxW or HxWxC numpy."""
    x = t.detach().float().cpu().clamp(0, 1)
    if x.ndim == 2:
        return x.numpy()
    if x.ndim == 3:
        c, h, w = x.shape
        if c == 1:
            return x[0].numpy()
        return x.permute(1, 2, 0).numpy()
    raise ValueError(f"Unexpected tensor shape: {tuple(x.shape)}")


def tensor_to_numpy_volume(t: torch.Tensor) -> np.ndarray:
    """(C,D,H,W) or (D,H,W) float [0,1] -> DxHxW (C=1) or DxHxWxC numpy."""
    x = t.detach().float().cpu().clamp(0, 1)
    if x.ndim == 3:
        return x.numpy()
    if x.ndim == 4:
        c, d, h, w = x.shape
        if c == 1:
            return x[0].numpy()
        return x.permute(1, 2, 3, 0).numpy()
    raise ValueError(f"Unexpected volume tensor shape: {tuple(x.shape)}")


def resolve_grid_axis(axis: Any) -> int:
    """Map ``z|y|x`` or ``0|1|2`` to DHW axis index (0=z/D, 1=y/H, 2=x/W)."""
    if axis is None:
        return 0
    if isinstance(axis, str):
        key = axis.strip().lower()
        mapping = {"z": 0, "d": 0, "y": 1, "h": 1, "x": 2, "w": 2}
        if key in mapping:
            return mapping[key]
        if key.isdigit():
            return int(key)
        raise ValueError(f"Unknown grid_axis {axis!r}; use z|y|x or 0|1|2")
    return int(axis)


def extract_volume_slice(
    vol: np.ndarray,
    axis: Any = "z",
    index: Optional[int] = None,
) -> np.ndarray:
    """Extract a 2D plane from a volume for PNG grids.

    ``vol`` is DxHxW or DxHxWxC. Default axis is mid-z (axis=0).
    Returns HxW or HxWxC.
    """
    ax = resolve_grid_axis(axis)
    if vol.ndim not in (3, 4):
        raise ValueError(f"extract_volume_slice expects DxHxW[xC], got {vol.shape}")
    size = int(vol.shape[ax])
    if size < 1:
        raise ValueError(f"empty volume axis {ax} in shape {vol.shape}")
    idx = size // 2 if index is None else int(index)
    idx = max(0, min(size - 1, idx))
    return np.take(vol, idx, axis=ax)


def save_image(path: Union[str, Path], img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(img, 0, 1)
    if x.ndim == 2:
        arr = (x * 255.0).round().astype(np.uint8)
        Image.fromarray(arr, mode="L").save(path)
    else:
        arr = (x * 255.0).round().astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)


def save_uint16_tif(
    path: Union[str, Path],
    img: np.ndarray,
    *,
    intensity_scale: float = 65535.0,
) -> None:
    """Save float ``[0, 1]`` grayscale as 16-bit TIFF (``I;16``).

    Inverse of CT/VoDaSuRe load scaling (``/65535``). RGB is not supported;
    pass HxW (or HxWx1). For 3D volumes use ``save_uint16_volume_tif``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(img, dtype=np.float64)
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2:
        raise ValueError(
            f"save_uint16_tif expects HxW grayscale in [0,1], got shape {x.shape}; "
            "use save_uint16_volume_tif for DxHxW volumes"
        )
    if intensity_scale <= 0:
        raise ValueError(f"Invalid intensity_scale: {intensity_scale}")
    arr = (np.clip(x, 0.0, 1.0) * float(intensity_scale)).round().astype(np.uint16)
    Image.fromarray(arr).save(path)


def save_uint16_volume_tif(
    path: Union[str, Path],
    vol: np.ndarray,
    *,
    intensity_scale: float = 65535.0,
) -> None:
    """Save float ``[0, 1]`` grayscale volume as multi-page uint16 TIFF.

    ``vol`` is DxHxW (or DxHxWx1). Values are ``round(clamp(x)*scale)``.
    Uses ``tifffile`` when available; else PIL multi-frame ``I;16``.
    Inverse load: ``arr.astype(float) / intensity_scale``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(vol, dtype=np.float64)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 3:
        raise ValueError(
            f"save_uint16_volume_tif expects DxHxW grayscale in [0,1], got shape {x.shape}"
        )
    if intensity_scale <= 0:
        raise ValueError(f"Invalid intensity_scale: {intensity_scale}")
    arr = (np.clip(x, 0.0, 1.0) * float(intensity_scale)).round().astype(np.uint16)
    try:
        import tifffile

        tifffile.imwrite(str(path), arr, photometric="minisblack")
    except ImportError:
        frames = [Image.fromarray(arr[i], mode="I;16") for i in range(arr.shape[0])]
        if not frames:
            raise ValueError("empty volume")
        frames[0].save(path, save_all=True, append_images=frames[1:])


def save_image_grid(
    path: Union[str, Path],
    images: List[np.ndarray],
    nrow: Optional[int] = None,
) -> None:
    """Simple horizontal/stacked grid of HxW or HxWxC float images."""
    if not images:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    for im in images:
        if im.ndim == 2:
            im = np.stack([im, im, im], axis=-1)
        imgs.append(np.clip(im, 0, 1))
    h = max(im.shape[0] for im in imgs)
    w = max(im.shape[1] for im in imgs)
    padded = []
    for im in imgs:
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        canvas[: im.shape[0], : im.shape[1]] = im[..., :3]
        padded.append(canvas)
    nrow = nrow or len(padded)
    rows = []
    for i in range(0, len(padded), nrow):
        rows.append(np.concatenate(padded[i : i + nrow], axis=1))
    # Pad row widths
    max_w = max(r.shape[1] for r in rows)
    rows2 = []
    for r in rows:
        if r.shape[1] < max_w:
            pad = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.float32)
            r = np.concatenate([r, pad], axis=1)
        rows2.append(r)
    grid = np.concatenate(rows2, axis=0)
    save_image(path, grid)


def append_csv(path: Union[str, Path], row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_json(path: Union[str, Path], obj: Any) -> None:
    """Write JSON atomically (temp file + replace) so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2) + "\n"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def preds_to_image(
    pred: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor:
    """Reshape (B,Q,C) dense query to (B,C,H,W). Requires Q==H*W in row-major."""
    b, q, c = pred.shape
    if q != h * w:
        raise ValueError(f"Cannot reshape Q={q} to HxW={h}x{w}")
    return pred.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()


def preds_to_volume(
    pred: torch.Tensor,
    d: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """Reshape (B,Q,C) dense query to (B,C,D,H,W). Requires Q==D*H*W in z-y-x order."""
    b, q, c = pred.shape
    if q != d * h * w:
        raise ValueError(f"Cannot reshape Q={q} to DxHxW={d}x{h}x{w}")
    return pred.view(b, d, h, w, c).permute(0, 4, 1, 2, 3).contiguous()
