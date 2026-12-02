"""DataLoader builders (Windows-safe defaults)."""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Optional

from torch.utils.data import DataLoader, Dataset

from data.datasets import CTINRDataset, CTPairedSRDataset, DIV2KINRDataset, collate_inr
from data.volumes import VoDaSuRe3DDataset
from models.common import DISCRETE_SR_NAMES

# Datasets that provide real HR/LR pairs for MC-PA (measurement consistency).
REAL_PAIRED_DATASET_NAMES = frozenset(
    {"ct", "ct_inr", "ct_paired", "vodasure3d", "ct3d"}
)
VOLUME_DATASET_NAMES = frozenset({"vodasure3d", "ct3d"})


def build_dataset(cfg: Dict[str, Any], split: str) -> Dataset:
    data_cfg = cfg.get("data", cfg)
    name = str(data_cfg.get("name", "div2k")).lower()
    root = data_cfg.get("root")
    # 3D volumes default to small LR cubes (16³ → HR 64³ at ×4); 2D keeps 48.
    default_patch = 16 if name in VOLUME_DATASET_NAMES else 48
    patch = int(data_cfg.get("patch_size", default_patch))
    n_samples = int(data_cfg.get("n_samples", 2304 if name not in VOLUME_DATASET_NAMES else 1024))
    scale_range = tuple(data_cfg.get("scale_range", [1.0, 4.0]))
    seed = data_cfg.get("seed", cfg.get("seed", 0))
    augment = bool(data_cfg.get("augment", True)) and split == "train"
    channels = data_cfg.get("channels")
    fixed_scale = data_cfg.get("fixed_scale")
    fixed_scale_f = float(fixed_scale) if fixed_scale is not None else None

    mcfg = cfg.get("model", {})
    mname = str(mcfg.get("name", "baseline_inr")).lower()
    paired = data_cfg.get("paired")
    if paired is None:
        # Discrete CT / 3D peers default to real LR–HR pairs; INR stays synthetic.
        paired = mname in DISCRETE_SR_NAMES and name in (
            "ct",
            "ct_inr",
            "ct_paired",
            "vodasure3d",
            "ct3d",
        )
    else:
        paired = bool(paired)

    if name in VOLUME_DATASET_NAMES:
        scale = fixed_scale_f if fixed_scale_f is not None else float(mcfg.get("scale", 4))
        return_coords = data_cfg.get("return_coords")
        ds = VoDaSuRe3DDataset(
            root=root,
            split=split,
            patch_size=patch,
            lr_patch=data_cfg.get("lr_patch"),
            hr_patch=data_cfg.get("hr_patch"),
            scale_range=(float(scale_range[0]), float(scale_range[1])),
            fixed_scale=scale if paired else fixed_scale_f,
            n_samples=n_samples,
            augment=augment,
            paired=paired,
            return_coords=bool(return_coords) if return_coords is not None else None,
            patches_per_volume=int(data_cfg.get("patches_per_volume", 32)),
            seed=seed,
            val_holdout=str(data_cfg.get("val_holdout", "Femur_74_80kV_ome.zarr")),
            volume_set=data_cfg.get("volume_set", "subset"),
            foreground_frac=data_cfg.get("foreground_frac"),
            air_hi=float(data_cfg.get("air_hi", 0.05)),
            min_valid_frac=float(data_cfg.get("min_valid_frac", 0.01)),
            stratified_max_attempts=int(data_cfg.get("stratified_max_attempts", 64)),
        )
        # Build/load shared on-disk SAT indices once in the main process so
        # DataLoader workers never pay the 20–120s first-touch mask/SAT cost.
        if getattr(ds, "stratified_enabled", False) and bool(
            data_cfg.get("prepare_stratified_cache", True)
        ):
            ds.prepare_stratified_cache()
        return ds


    if name in ("ct", "ct_inr", "ct_paired") and paired:
        scale = int(fixed_scale_f if fixed_scale_f is not None else mcfg.get("scale", 4))
        return CTPairedSRDataset(
            root=root,
            split=split,
            patch_size=patch,
            scale=scale,
            augment=augment,
            seed=seed,
            channels=int(channels) if channels is not None else 1,
        )

    if name in ("div2k", "div2k_inr"):
        return DIV2KINRDataset(
            root=root,
            split="train" if split == "train" else "val",
            patch_size=patch,
            scale_range=(float(scale_range[0]), float(scale_range[1])),
            n_samples=n_samples,
            augment=augment,
            fixed_scale=fixed_scale_f,
            seed=seed,
        )
    if name in ("ct", "ct_inr"):
        return CTINRDataset(
            root=root,
            split=split,
            patch_size=patch,
            scale_range=(float(scale_range[0]), float(scale_range[1])),
            n_samples=n_samples,
            augment=augment,
            fixed_scale=fixed_scale_f,
            seed=seed,
            channels=int(channels) if channels is not None else 1,
        )
    raise ValueError(f"Unknown dataset name: {name}")


def build_real_paired_dataset(cfg: Dict[str, Any], split: str) -> Dataset:
    """Opt-in real HR/LR pairs for measurement training (does not mutate ``cfg``)."""
    data_name = str((cfg.get("data") or {}).get("name", "div2k")).lower()
    if data_name not in REAL_PAIRED_DATASET_NAMES:
        raise ValueError(
            f"Real paired measurement data is unsupported for dataset name={data_name!r}; "
            "use CT (data.name: ct | ct_inr | ct_paired), or volumes "
            "(vodasure3d | ct3d). DIV2K has no real LR pairs for MC-PA."
        )
    cfg_r = copy.deepcopy(cfg)
    cfg_r.setdefault("data", {})
    cfg_r["data"]["paired"] = True
    # Paired path needs an integer scale.
    mcfg = cfg_r.get("model", {})
    if cfg_r["data"].get("fixed_scale") is None:
        cfg_r["data"]["fixed_scale"] = float(mcfg.get("scale", 4))
    return build_dataset(cfg_r, split)


def build_synth_dataset(cfg: Dict[str, Any], split: str) -> Dataset:
    """Opt-in synthetic bicubic HR→LR dataset (does not mutate ``cfg``)."""
    cfg_s = copy.deepcopy(cfg)
    cfg_s.setdefault("data", {})
    cfg_s["data"]["paired"] = False
    name = str(cfg_s["data"].get("name", "div2k")).lower()
    if name == "ct_paired":
        cfg_s["data"]["name"] = "ct"
    return build_dataset(cfg_s, split)


def _unwrap_dataset(dataset: Dataset) -> Dataset:
    seen: set[int] = set()
    ds: Any = dataset
    while True:
        ident = id(ds)
        if ident in seen:
            return ds
        seen.add(ident)
        inner = getattr(ds, "dataset", None)
        if inner is None:
            return ds
        ds = inner


def _vodasure_worker_init_fn(worker_id: int) -> None:
    """Re-open zarr handles in each worker (fork-safe) and warm them."""
    from torch.utils.data import get_worker_info

    info = get_worker_info()
    if info is None:
        return
    folder = _unwrap_dataset(info.dataset)
    handles = getattr(folder, "_handles", None)
    warmup = getattr(folder, "warmup_handles", None)
    if handles is not None:
        handles.clear()
    if callable(warmup):
        warmup()


def _multiprocess_loader_kwargs(
    num_workers: int,
    worker_init_fn: Optional[Callable[[int], None]] = None,
    *,
    persistent_workers: bool = True,
    prefetch_factor: int = 1,
) -> Dict[str, Any]:
    """Extra DataLoader kwargs. Do not pass ``persistent_workers`` when nw==0."""
    if num_workers <= 0:
        return {}
    pf = max(1, int(prefetch_factor))
    kwargs: Dict[str, Any] = {
        "persistent_workers": bool(persistent_workers),
        "prefetch_factor": pf,
    }
    if worker_init_fn is not None:
        kwargs["worker_init_fn"] = worker_init_fn
    return kwargs


def build_loader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    sampler=None,
    *,
    persistent_workers: bool = True,
    prefetch_factor: int = 1,
) -> DataLoader:
    """Build DataLoader. Default num_workers=0 for Windows reliability.

    When ``sampler`` is set, ``shuffle`` is forced off (DistributedSampler).
    ``num_workers>0`` sets ``persistent_workers`` (default True) and
    ``prefetch_factor`` (default 1; V3 §12 may raise to 2–4).
    """
    if sampler is not None:
        shuffle = False
    extra: Dict[str, Any] = {}
    if num_workers > 0:
        inner = _unwrap_dataset(dataset)
        init_fn = (
            _vodasure_worker_init_fn if hasattr(inner, "warmup_handles") else None
        )
        extra = _multiprocess_loader_kwargs(
            num_workers,
            init_fn,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_inr,
        drop_last=drop_last,
        sampler=sampler,
        **extra,
    )


def _loader_mp_opts(data_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve ``data.persistent_workers`` / ``data.prefetch_factor`` for build_loader."""
    pw = bool(data_cfg.get("persistent_workers", True))
    pf_raw = data_cfg.get("prefetch_factor", 1)
    pf = 1 if pf_raw is None else max(1, int(pf_raw))
    return {"persistent_workers": pw, "prefetch_factor": pf}


def build_loaders(cfg: Dict[str, Any]) -> Dict[str, DataLoader]:
    # Discrete fixed-scale SR needs an integer ``fixed_scale`` matching model.scale.
    mcfg = cfg.get("model", {})
    name = str(mcfg.get("name", "baseline_inr")).lower()
    if name in DISCRETE_SR_NAMES:
        data_cfg = cfg.setdefault("data", {})
        if data_cfg.get("fixed_scale") is None:
            data_cfg["fixed_scale"] = float(mcfg.get("scale", 4))

    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    bs = int(train_cfg.get("batch_size", 4))
    nw = int(data_cfg.get("num_workers", 0))
    pin = bool(data_cfg.get("pin_memory", False))
    mp_opts = _loader_mp_opts(data_cfg)
    loaders = {
        "train": build_loader(
            build_dataset(cfg, "train"),
            batch_size=bs,
            shuffle=True,
            num_workers=nw,
            pin_memory=pin,
            **mp_opts,
        ),
        "val": build_loader(
            build_dataset(cfg, "val"),
            batch_size=1,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin,
            **mp_opts,
        ),
    }
    return loaders
