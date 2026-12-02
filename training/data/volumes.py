"""VoDaSuRe native OME-Zarr 3D volume datasets (HR/0 + REG/0 only).

Reads ``datasets/VoDaSuRe/{train,val,test}/*.zarr`` on the fly. Val is
``val/Femur_74_80kV_ome.zarr`` (not under ``train/``). Never uses native
LR groups or the 2D prepared tree ``VoDaSuRe_x4``.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from data.coords import random_sample_coords3d

# On-disk stratified index cache (shared by workers / ranks via memmap).
STRATIFIED_CACHE_VERSION = "v2"

# Allowlists under datasets/VoDaSuRe/{train,test}/. Val is not in TRAIN_VOLUMES.
TRAIN_VOLUMES = [
    "Femur_15_80kV_ome.zarr",
    "Femur_21_80kV_ome.zarr",
    "Vertebrae_A_80kV_ome.zarr",
    "MDF_A_bin1x1_ome_1.zarr",
]
TEST_VOLUMES = [
    "Femur_01_80kV_ome.zarr",
    "Vertebrae_D_80kV_ome.zarr",
    "MDF_A_bin1x1_ome_0.zarr",
]
# Volume-disjoint val holdout. Lives in ``val/``, never trained on.
VAL_HOLDOUT = "Femur_74_80kV_ome.zarr"
VAL_SPLIT_DIR = "val"
# ``subset`` = 7-volume allowlist (4 train + 3 test; val is separate).
# ``full`` = every ``*.zarr`` under train/ or test/ (val is always ``val/``).
VOLUME_SET_SUBSET = "subset"
VOLUME_SET_FULL = "full"

UINT16_SCALE = 65535.0
PatchSpec = Union[int, Sequence[int]]


def _as_dhw(size: PatchSpec, name: str = "patch") -> Tuple[int, int, int]:
    if isinstance(size, int):
        if size < 1:
            raise ValueError(f"{name} must be >= 1, got {size}")
        return (size, size, size)
    if len(size) != 3:
        raise ValueError(f"{name} must be int or length-3 (D,H,W), got {size}")
    d, h, w = (int(size[0]), int(size[1]), int(size[2]))
    if min(d, h, w) < 1:
        raise ValueError(f"{name} sides must be >= 1, got {(d, h, w)}")
    return (d, h, w)


def _list_zarrs(directory: Path, *, skip_names: Optional[set] = None) -> List[Path]:
    if not directory.is_dir():
        return []
    skip = skip_names or set()
    out: List[Path] = []
    for p in directory.iterdir():
        if p.suffix != ".zarr" or p.name in skip:
            continue
        # Directory symlinks are OK (Z=1 ``test/`` points at the native 160³
        # store). ``is_dir()`` follows links; leftover ``train/Femur_74`` is
        # excluded by ``skip_names``, not by ignoring every symlink.
        if not p.is_dir():
            continue
        out.append(p)
    return sorted(out)


def val_holdout_path(root: Path, val_holdout: str = VAL_HOLDOUT) -> Path:
    """PIN val volume: ``{root}/val/{name}``. Not under ``train/``."""
    p = Path(root) / VAL_SPLIT_DIR / val_holdout
    if not p.is_dir():
        raise FileNotFoundError(
            f"Val holdout missing: {p} (expected under {VAL_SPLIT_DIR}/, not train/)"
        )
    return p


def open_hr_reg(zarr_path: Union[str, Path]):
    """Open OME-Zarr groups ``HR/0`` and ``REG/0`` (read-only)."""
    import zarr

    root = zarr.open(str(zarr_path), mode="r")
    return root["HR"]["0"], root["REG"]["0"]


def open_hr(zarr_path: Union[str, Path]):
    """Open OME-Zarr group ``HR/0`` (read-only)."""
    import zarr

    root = zarr.open(str(zarr_path), mode="r")
    return root["HR"]["0"]


def _ome_hr_level0_attrs() -> Dict[str, Any]:
    """OME-NGFF 0.5 multiscale attrs matching VoDaSuRe HR (full-res only)."""
    return {
        "ome": {
            "version": "0.5",
            "multiscales": [
                {
                    "name": "/HR",
                    "axes": [
                        {"name": "z", "type": "space", "unit": "micrometer"},
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [1.0, 1.0, 1.0]}
                            ],
                        }
                    ],
                }
            ],
        }
    }


def save_sr_like_hr_zarr(
    out_path: Union[str, Path],
    vol01: np.ndarray,
    *,
    like: Any = None,
    intensity_scale: float = UINT16_SCALE,
) -> Path:
    """Write float ``[0, 1]`` SR as OME-Zarr ``HR/0`` uint16 (same layout as GT).

    Copies chunk size and compressors from ``like`` (a zarr ``HR/0`` array)
    when provided. Full-res only — no REG and no pyramid levels 1–3.

    Quantizes and writes one chunk at a time so Vertebrae-scale volumes do not
    materialize a full float64/uint16 copy of ``vol01``.
    """
    import shutil

    import zarr

    path = Path(out_path)
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    x = np.asarray(vol01)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 3:
        raise ValueError(f"SR zarr expects DxHxW grayscale, got shape {x.shape}")
    if float(intensity_scale) <= 0:
        raise ValueError(f"Invalid intensity_scale: {intensity_scale}")
    scale = float(intensity_scale)
    dhw = tuple(int(s) for s in x.shape)

    chunks: Any = "auto"
    compressors: Any = "auto"
    fill_value: Any = 0
    if like is not None and hasattr(like, "chunks") and hasattr(like, "shape"):
        src_chunks = tuple(int(c) for c in like.chunks)
        if len(src_chunks) == 3:
            chunks = tuple(min(c, int(s)) for c, s in zip(src_chunks, dhw))
        src_c = getattr(like, "compressors", None)
        if src_c is not None:
            compressors = src_c
        fv = getattr(like, "fill_value", None)
        if fv is not None:
            fill_value = fv

    root = zarr.open(str(path), mode="w")
    hr_grp = root.create_group("HR")
    hr_grp.attrs.update(_ome_hr_level0_attrs())
    arr = hr_grp.create_array(
        "0",
        shape=dhw,
        dtype=np.uint16,
        chunks=chunks,
        compressors=compressors,
        fill_value=fill_value,
        dimension_names=("z", "y", "x"),
        overwrite=True,
    )
    cd, ch, cw = (int(c) for c in arr.chunks)
    d, h, w = dhw
    for z0 in range(0, d, cd):
        z1 = min(z0 + cd, d)
        for y0 in range(0, h, ch):
            y1 = min(y0 + ch, h)
            for x0 in range(0, w, cw):
                x1 = min(x0 + cw, w)
                block = np.asarray(x[z0:z1, y0:y1, x0:x1], dtype=np.float64)
                arr[z0:z1, y0:y1, x0:x1] = (
                    np.clip(block, 0.0, 1.0) * scale
                ).round().astype(np.uint16)
    return path


def volume_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """uint16 (D,H,W) → float (1,D,H,W) in [0, 1] via /65535."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {arr.shape}")
    x = arr.astype(np.float32) / UINT16_SCALE
    return torch.from_numpy(x).unsqueeze(0).contiguous()


# ---------------------------------------------------------------------------
# Stratified foreground / background crop sampling (V3; default OFF)
# ---------------------------------------------------------------------------

DEFAULT_AIR_HI = 0.05
DEFAULT_MIN_VALID_FRAC = 0.01
DEFAULT_FOREGROUND_FRAC = 0.95
DEFAULT_STRATIFIED_MAX_ATTEMPTS = 64
_FG_ORIGIN_CAP = 4096


def valid_voxel_fraction(
    lr: Union[torch.Tensor, np.ndarray],
    *,
    air_hi: float = DEFAULT_AIR_HI,
) -> float:
    """Fraction of voxels with intensity ``> air_hi`` (finite)."""
    if torch.is_tensor(lr):
        x = lr.detach().float().reshape(-1)
        n = int(x.numel())
        if n == 0:
            return 0.0
        return float(((x > float(air_hi)) & torch.isfinite(x)).sum().item()) / float(n)
    x = np.asarray(lr, dtype=np.float32).reshape(-1)
    n = int(x.size)
    if n == 0:
        return 0.0
    return float(np.count_nonzero(np.isfinite(x) & (x > float(air_hi)))) / float(n)


def _integral3(mask01: np.ndarray) -> np.ndarray:
    """Inclusive 3D prefix sums for a 0/1 volume.

    Uses int32 end-to-end. VoDaSuRe LR volumes are ≤3e8 voxels, so the total
    sum fits in int32; forcing dtype avoids NumPy promoting cumsum to int64
    (~2× RAM for large wood volumes).
    """
    x = np.asarray(mask01, dtype=np.int32)
    return np.cumsum(
        np.cumsum(np.cumsum(x, axis=0, dtype=np.int32), axis=1, dtype=np.int32),
        axis=2,
        dtype=np.int32,
    )


def _window_sum_sat(sat: np.ndarray, z0: int, y0: int, x0: int, zd: int, yd: int, xd: int) -> int:
    z1, y1, x1 = z0 + zd - 1, y0 + yd - 1, x0 + xd - 1

    def _at(z: int, y: int, x: int) -> int:
        if z < 0 or y < 0 or x < 0:
            return 0
        return int(sat[z, y, x])

    total = _at(z1, y1, x1)
    total -= _at(z0 - 1, y1, x1)
    total -= _at(z1, y0 - 1, x1)
    total -= _at(z1, y1, x0 - 1)
    total += _at(z0 - 1, y0 - 1, x1)
    total += _at(z0 - 1, y1, x0 - 1)
    total += _at(z1, y0 - 1, x0 - 1)
    total -= _at(z0 - 1, y0 - 1, x0 - 1)
    return total


def crop_valid_fraction_from_mask(
    mask: Optional[np.ndarray],
    origin: Tuple[int, int, int],
    patch: Tuple[int, int, int],
    *,
    sat: Optional[np.ndarray] = None,
    shape_dhw: Optional[Tuple[int, int, int]] = None,
) -> float:
    """Valid-voxel fraction of a cubic/rect crop inside a boolean LR mask.

    When ``sat`` is provided, ``mask`` may be ``None`` (SAT-only path used by
    the on-disk stratified cache).
    """
    z0, y0, x0 = (int(origin[0]), int(origin[1]), int(origin[2]))
    pd, ph, pw = (int(patch[0]), int(patch[1]), int(patch[2]))
    if shape_dhw is not None:
        d, h, w = (int(shape_dhw[0]), int(shape_dhw[1]), int(shape_dhw[2]))
    elif mask is not None:
        d, h, w = mask.shape
    elif sat is not None:
        d, h, w = (int(sat.shape[0]), int(sat.shape[1]), int(sat.shape[2]))
    else:
        raise ValueError("crop_valid_fraction_from_mask needs mask, sat, or shape_dhw")
    if pd < 1 or ph < 1 or pw < 1:
        return 0.0
    z0 = max(0, min(z0, max(0, d - pd)))
    y0 = max(0, min(y0, max(0, h - ph)))
    x0 = max(0, min(x0, max(0, w - pw)))
    n = pd * ph * pw
    if sat is not None:
        return float(_window_sum_sat(sat, z0, y0, x0, pd, ph, pw)) / float(n)
    if mask is None:
        raise ValueError("mask is required when sat is None")
    return float(np.count_nonzero(mask[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw])) / float(n)


def choose_stratified_origin(
    *,
    shape_dhw: Tuple[int, int, int],
    patch_dhw: Tuple[int, int, int],
    mask: Optional[np.ndarray],
    sat: Optional[np.ndarray],
    want_foreground: bool,
    min_valid_frac: float,
    max_attempts: int,
    fg_origins: Sequence[Tuple[int, int, int]],
    bg_origins: Sequence[Tuple[int, int, int]],
    rng: Optional[random.Random] = None,
) -> Tuple[Tuple[int, int, int], float, bool]:
    """Rejection-resample a crop origin; fall back to a precomputed list.

    Returns ``(origin, valid_frac, is_foreground)``.
    ``mask`` may be ``None`` when ``sat`` is provided (disk-cache path).
    """
    _rng = rng if rng is not None else random
    zd, yh, xw = (int(shape_dhw[0]), int(shape_dhw[1]), int(shape_dhw[2]))
    pd, ph, pw = (int(patch_dhw[0]), int(patch_dhw[1]), int(patch_dhw[2]))
    z_max = max(0, zd - pd)
    y_max = max(0, yh - ph)
    x_max = max(0, xw - pw)
    thr = float(min_valid_frac)
    attempts = max(1, int(max_attempts))

    def _rand_origin() -> Tuple[int, int, int]:
        return (
            _rng.randint(0, z_max) if z_max > 0 else 0,
            _rng.randint(0, y_max) if y_max > 0 else 0,
            _rng.randint(0, x_max) if x_max > 0 else 0,
        )

    for _ in range(attempts):
        origin = _rand_origin()
        frac = crop_valid_fraction_from_mask(
            mask, origin, (pd, ph, pw), sat=sat, shape_dhw=shape_dhw
        )
        is_fg = frac >= thr
        if want_foreground and is_fg:
            return origin, frac, True
        if (not want_foreground) and (not is_fg):
            return origin, frac, False

    pool = list(fg_origins if want_foreground else bg_origins)
    if not pool:
        pool = list(bg_origins if want_foreground else fg_origins)
    if pool:
        origin = pool[_rng.randrange(len(pool))]
        frac = crop_valid_fraction_from_mask(
            mask, origin, (pd, ph, pw), sat=sat, shape_dhw=shape_dhw
        )
        return (int(origin[0]), int(origin[1]), int(origin[2])), frac, frac >= thr

    origin = _rand_origin()
    frac = crop_valid_fraction_from_mask(
        mask, origin, (pd, ph, pw), sat=sat, shape_dhw=shape_dhw
    )
    return origin, frac, frac >= thr


def build_lr_valid_mask_from_reg(
    reg_arr: Any,
    *,
    air_hi: float = DEFAULT_AIR_HI,
    chunk: int = 64,
) -> np.ndarray:
    """Boolean ``REG > air_hi`` at full LR resolution (chunked read)."""
    shape = tuple(int(s) for s in reg_arr.shape)
    out = np.zeros(shape, dtype=np.bool_)
    thr_u16 = float(air_hi) * UINT16_SCALE
    cd = max(1, int(chunk))
    for z0 in range(0, shape[0], cd):
        z1 = min(z0 + cd, shape[0])
        block = np.asarray(reg_arr[z0:z1], dtype=np.float32)
        out[z0:z1] = block > thr_u16
    return out


def build_lr_valid_mask_from_hr(
    hr_arr: Any,
    scale: int,
    *,
    air_hi: float = DEFAULT_AIR_HI,
    chunk: int = 16,
) -> np.ndarray:
    """Approx LR-resolution valid mask via block-mean of HR (synth path)."""
    scale_i = max(1, int(scale))
    hs = tuple(int(s) for s in hr_arr.shape)
    ls = tuple(s // scale_i for s in hs)
    out = np.zeros(ls, dtype=np.bool_)
    thr = float(air_hi)
    cd = max(1, int(chunk))
    for z0 in range(0, ls[0], cd):
        z1 = min(z0 + cd, ls[0])
        hz0, hz1 = z0 * scale_i, z1 * scale_i
        block = np.asarray(hr_arr[hz0:hz1], dtype=np.float32) / UINT16_SCALE
        # Reshape to (lz, s, ly, s, lx, s) and mean — clamp to multiple of scale.
        bz = block.shape[0] - (block.shape[0] % scale_i)
        by = hs[1] - (hs[1] % scale_i)
        bx = hs[2] - (hs[2] % scale_i)
        block = block[:bz, :by, :bx]
        lz = bz // scale_i
        ly = by // scale_i
        lx = bx // scale_i
        block = block.reshape(lz, scale_i, ly, scale_i, lx, scale_i).mean(axis=(1, 3, 5))
        out[z0 : z0 + lz] = block > thr
    return out


def precompute_stratified_origins(
    mask: np.ndarray,
    patch_dhw: Tuple[int, int, int],
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    sat: Optional[np.ndarray] = None,
    max_keep: int = _FG_ORIGIN_CAP,
    stride: int = 8,
    seed: int = 0,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]], np.ndarray]:
    """Build foreground/background origin lists via a coarse stride + fill."""
    pd, ph, pw = (int(patch_dhw[0]), int(patch_dhw[1]), int(patch_dhw[2]))
    d, h, w = mask.shape
    if sat is None:
        sat = _integral3(mask.astype(np.int32))
    z_max = max(0, d - pd)
    y_max = max(0, h - ph)
    x_max = max(0, w - pw)
    thr = float(min_valid_frac)
    fg: List[Tuple[int, int, int]] = []
    bg: List[Tuple[int, int, int]] = []
    st = max(1, int(stride))
    for z0 in range(0, z_max + 1, st):
        for y0 in range(0, y_max + 1, st):
            for x0 in range(0, x_max + 1, st):
                frac = crop_valid_fraction_from_mask(
                    mask, (z0, y0, x0), (pd, ph, pw), sat=sat
                )
                if frac >= thr:
                    fg.append((z0, y0, x0))
                else:
                    bg.append((z0, y0, x0))
    rng = random.Random(int(seed))
    if len(fg) > int(max_keep):
        fg = rng.sample(fg, int(max_keep))
    if len(bg) > int(max_keep):
        bg = rng.sample(bg, int(max_keep))
    # Guarantee non-empty pools when the volume admits any crop.
    if not fg and not bg and z_max >= 0:
        o = (0, 0, 0)
        frac = crop_valid_fraction_from_mask(mask, o, (pd, ph, pw), sat=sat)
        (fg if frac >= thr else bg).append(o)
    return fg, bg, sat


def stratified_coin_want_foreground(
    foreground_frac: float,
    rng: Optional[random.Random] = None,
) -> bool:
    _rng = rng if rng is not None else random
    return _rng.random() < float(foreground_frac)


def stratified_cache_root(dataset_root: Union[str, Path]) -> Path:
    """``{VoDaSuRe}/_cache/stratified_v2`` — shared across ranks/workers."""
    return Path(os.environ.get("PIN_CACHE_DIR", str(Path(dataset_root) / "_cache"))) / f"stratified_{STRATIFIED_CACHE_VERSION}"


def stratified_cache_key(
    *,
    volume_name: str,
    volume_path: Optional[Union[str, Path]] = None,
    volume_shape: Optional[Sequence[int]] = None,
    seed: int = 0,
    source: str,
    air_hi: float,
    min_valid_frac: float,
    patch_dhw: Tuple[int, int, int],
    scale: float,
    stride: int,
) -> str:
    pd, ph, pw = (int(patch_dhw[0]), int(patch_dhw[1]), int(patch_dhw[2]))
    # Drop trailing .zarr for a stable short stem.
    stem = volume_name[:-5] if volume_name.endswith(".zarr") else volume_name
    normalized_path = os.path.normcase(
        str(Path(volume_path if volume_path is not None else volume_name).resolve())
    )
    shape = tuple(int(s) for s in (volume_shape or ()))
    identity = json.dumps(
        [normalized_path, shape, int(seed), float(air_hi), float(min_valid_frac), float(scale)],
        separators=(",", ":"), allow_nan=False,
    )
    identity_digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return (
        f"{stem}__id-{identity_digest}__src-{source}__air{float(air_hi):.4f}"
        f"__min{float(min_valid_frac):.4f}"
        f"__p{pd}x{ph}x{pw}__scale{float(scale):.4f}__stride{int(stride)}"
    )


def _atomic_np_save(path: Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(arr))
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, path)


def load_or_build_stratified_index(
    *,
    cache_dir: Path,
    build_fn,
    expected_shape: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Load a stratified index from disk, or build once under an exclusive lock.

    ``build_fn`` must return a dict with keys ``sat`` (int32 ndarray),
    ``fg_origins``, ``bg_origins``, ``shape``, ``source``, plus optional
    timing metadata. SAT is stored as ``sat.npy`` and re-opened as a read-only
    memmap so workers/ranks share pages via the OS cache.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / "READY"
    lock_path = cache_dir / ".lock"
    sat_path = cache_dir / "sat.npy"
    fg_path = cache_dir / "fg.npy"
    bg_path = cache_dir / "bg.npy"
    meta_path = cache_dir / "meta.json"

    def _load() -> Dict[str, Any]:
        meta = json.loads(meta_path.read_text())
        shape = tuple(meta["shape"])
        if expected_shape is not None:
            expected = tuple(int(s) for s in expected_shape)
            if shape != expected or not all(type(size) is int for size in shape):
                raise ValueError(
                    f"stratified cache shape mismatch in {cache_dir}: "
                    f"metadata has {shape}, but the current volume requires {expected}"
                )
        sat = np.load(str(sat_path), mmap_mode="r")
        fg_arr = np.load(str(fg_path))
        bg_arr = np.load(str(bg_path))
        fg = [tuple(int(x) for x in row) for row in fg_arr.reshape(-1, 3)]
        bg = [tuple(int(x) for x in row) for row in bg_arr.reshape(-1, 3)]
        return {
            "mask": None,
            "sat": sat,
            "shape": shape,
            "fg_origins": fg,
            "bg_origins": bg,
            "cache_dir": str(cache_dir),
            "from_cache": True,
            "build_s": float(meta.get("build_s", 0.0)),
            "source": str(meta.get("source", "")),
        }

    if ready.is_file() and sat_path.is_file() and fg_path.is_file() and bg_path.is_file():
        out = _load()
        out["from_cache"] = True
        return out

    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        # Re-check after acquiring the lock (another process may have finished).
        if ready.is_file() and sat_path.is_file() and fg_path.is_file() and bg_path.is_file():
            out = _load()
            out["from_cache"] = True
            return out
        t0 = time.perf_counter()
        built = build_fn()
        build_s = time.perf_counter() - t0
        sat = np.asarray(built["sat"], dtype=np.int32)
        fg_list = list(built["fg_origins"])
        bg_list = list(built["bg_origins"])
        shape = tuple(int(s) for s in built["shape"])
        fg_arr = (
            np.asarray(fg_list, dtype=np.int32).reshape(-1, 3)
            if fg_list
            else np.zeros((0, 3), dtype=np.int32)
        )
        bg_arr = (
            np.asarray(bg_list, dtype=np.int32).reshape(-1, 3)
            if bg_list
            else np.zeros((0, 3), dtype=np.int32)
        )
        _atomic_np_save(sat_path, sat)
        _atomic_np_save(fg_path, fg_arr)
        _atomic_np_save(bg_path, bg_arr)
        meta = {
            "shape": list(shape),
            "source": str(built.get("source", "")),
            "build_s": float(built.get("build_s", build_s)),
            "sat_dtype": "int32",
            "n_fg": int(fg_arr.shape[0]),
            "n_bg": int(bg_arr.shape[0]),
            "version": STRATIFIED_CACHE_VERSION,
        }
        _write_json_atomic(meta_path, meta)
        # READY last so readers never see a partial cache.
        ready.write_text("ok\n")
        # Re-open as memmap (drop the large owning ndarray).
        out = _load()
        out["from_cache"] = False
        out["build_s"] = float(meta["build_s"])
        return out


def build_stratified_index_arrays(
    mask: np.ndarray,
    patch_dhw: Tuple[int, int, int],
    *,
    min_valid_frac: float,
    seed: int,
    stride: int = 8,
    source: str = "",
) -> Dict[str, Any]:
    """Build SAT + fg/bg origin pools (exact V3 stratified rule inputs)."""
    pd, ph, pw = (int(patch_dhw[0]), int(patch_dhw[1]), int(patch_dhw[2]))
    d, h, w = (int(s) for s in mask.shape)
    if d < pd or h < ph or w < pw:
        raise ValueError(
            "volume shape "
            f"{(d, h, w)} is smaller than lr_patch {(pd, ph, pw)}; "
            "adjust data.lr_patch and the corresponding hr_patch, or use a larger volume"
        )
    t0 = time.perf_counter()
    fg, bg, sat = precompute_stratified_origins(
        mask,
        patch_dhw,
        min_valid_frac=min_valid_frac,
        seed=int(seed),
        stride=int(stride),
    )
    return {
        "sat": np.asarray(sat, dtype=np.int32),
        "fg_origins": fg,
        "bg_origins": bg,
        "shape": tuple(int(s) for s in mask.shape),
        "source": source,
        "build_s": time.perf_counter() - t0,
    }

def trilinear_downsample(hr: torch.Tensor, scale: float) -> torch.Tensor:
    """Trilinear downsample HR (C,D,H,W) by continuous scale (>=1)."""
    if scale < 1.0:
        raise ValueError(f"scale must be >= 1, got {scale}")
    _, d, h, w = hr.shape
    nd = max(1, int(round(d / scale)))
    nh = max(1, int(round(h / scale)))
    nw = max(1, int(round(w / scale)))
    lr = F.interpolate(
        hr.unsqueeze(0),
        size=(nd, nh, nw),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)
    return lr.clamp(0.0, 1.0)


def _pad_cdhw(vol: torch.Tensor, need_d: int, need_h: int, need_w: int) -> torch.Tensor:
    """Reflect-pad (C,D,H,W) on the trailing side if smaller than need_*."""
    _, d, h, w = vol.shape
    pad_w = max(0, need_w - w)
    pad_h = max(0, need_h - h)
    pad_d = max(0, need_d - d)
    if pad_d or pad_h or pad_w:
        # F.pad order: (W_left, W_right, H_left, H_right, D_left, D_right)
        vol = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")
    return vol


def random_crop_hr3d(
    hr: torch.Tensor, lr_patch: Tuple[int, int, int], scale: float
) -> torch.Tensor:
    """Crop HR so LR patch is approximately ``lr_patch`` after downsample."""
    pd, ph, pw = lr_patch
    hd = max(int(round(pd * scale)), pd)
    hh = max(int(round(ph * scale)), ph)
    hw = max(int(round(pw * scale)), pw)
    hr = _pad_cdhw(hr, hd, hh, hw)
    _, d, h, w = hr.shape
    z0 = random.randint(0, d - hd)
    y0 = random.randint(0, h - hh)
    x0 = random.randint(0, w - hw)
    return hr[:, z0 : z0 + hd, y0 : y0 + hh, x0 : x0 + hw]


def random_crop_paired3d(
    hr: torch.Tensor,
    lr: torch.Tensor,
    lr_patch: Tuple[int, int, int],
    scale: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Crop LR/HR with exact integer ``scale`` alignment on all axes."""
    scale = int(scale)
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    pd, ph, pw = lr_patch
    lr = _pad_cdhw(lr, pd, ph, pw)
    hr = _pad_cdhw(hr, pd * scale, ph * scale, pw * scale)
    _, ld, lh, lw = lr.shape
    _, hd, hh, hw = hr.shape
    need_d, need_h, need_w = ld * scale, lh * scale, lw * scale
    if hd < need_d or hh < need_h or hw < need_w:
        hr = _pad_cdhw(hr, need_d, need_h, need_w)

    z0 = random.randint(0, ld - pd)
    y0 = random.randint(0, lh - ph)
    x0 = random.randint(0, lw - pw)
    lr_crop = lr[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
    hr_crop = hr[
        :,
        z0 * scale : (z0 + pd) * scale,
        y0 * scale : (y0 + ph) * scale,
        x0 * scale : (x0 + pw) * scale,
    ]
    return hr_crop, lr_crop


def augment_volume_pair(
    hr: torch.Tensor,
    lr: Optional[torch.Tensor] = None,
    flips: Optional[Sequence[int]] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Independent random flips on z/y/x; same transform on HR and optional LR.

    If ``flips`` is provided (paired-replay), use those dims and skip RNG.
    """
    if flips is None:
        flips_list: List[int] = []
        if random.random() < 0.5:
            flips_list.append(-1)  # x
        if random.random() < 0.5:
            flips_list.append(-2)  # y
        if random.random() < 0.5:
            flips_list.append(-3)  # z
    else:
        flips_list = [int(f) for f in flips]

    def _apply(x: torch.Tensor) -> torch.Tensor:
        if flips_list:
            x = torch.flip(x, dims=flips_list)
        return x.contiguous()

    hr = _apply(hr)
    if lr is None:
        return hr
    return hr, _apply(lr)


def normalize_volume_set(volume_set: Optional[str] = None) -> str:
    """``subset`` (train+test allowlist) or ``full`` (all zarrs on disk)."""
    raw = VOLUME_SET_SUBSET if volume_set is None else str(volume_set).strip().lower()
    if raw in (VOLUME_SET_SUBSET, "allowlist"):
        return VOLUME_SET_SUBSET
    if raw in (VOLUME_SET_FULL, "all"):
        return VOLUME_SET_FULL
    raise ValueError(
        f"Unknown volume_set={volume_set!r}; use 'subset' (train+test allowlist) or 'full'"
    )


def resolve_split_paths(
    root: Path,
    split: str,
    val_holdout: str = VAL_HOLDOUT,
    volume_set: Optional[str] = None,
) -> List[Path]:
    """Map split → zarr paths (volume-disjoint train / val / test).

    ``volume_set='subset'`` (default) uses ``TRAIN_VOLUMES`` / ``TEST_VOLUMES``.
    ``volume_set='full'`` lists every directory ``*.zarr`` in ``train/`` or
    ``test/`` (directory symlinks included). Train leftover ``{val_holdout}``
    is skipped by name. Val is always ``val/{val_holdout}``.
    """
    split = split.lower()
    manifest = os.environ.get("PIN_SPLIT_MANIFEST")
    if manifest:
        ids = json.loads(Path(manifest).read_text())[split]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Empty or duplicate {split} identifiers")
        paths = [Path(root) / split / name for name in ids]
        for p in paths:
            if not p.is_dir(): raise FileNotFoundError(p)
        return paths
    volume_set = normalize_volume_set(volume_set)
    train_dir = root / "train"
    test_dir = root / "test"
    skip_holdout = {val_holdout}
    if split == "test":
        if volume_set == VOLUME_SET_FULL:
            paths = _list_zarrs(test_dir)
            if not paths:
                raise FileNotFoundError(f"No test zarr volumes under {test_dir}")
            return paths
        paths = [test_dir / n for n in TEST_VOLUMES if (test_dir / n).is_dir()]
        if not paths:
            paths = _list_zarrs(test_dir)
        return paths
    if split == "val":
        return [val_holdout_path(root, val_holdout)]
    if split == "train":
        if volume_set == VOLUME_SET_FULL:
            paths = _list_zarrs(train_dir, skip_names=skip_holdout)
            if not paths:
                raise FileNotFoundError(
                    f"No train zarr volumes under {train_dir} (excluding {val_holdout})"
                )
            return paths
        paths = [
            train_dir / n
            for n in TRAIN_VOLUMES
            if n != val_holdout and (train_dir / n).is_dir()
        ]
        if not paths:
            paths = _list_zarrs(train_dir, skip_names=skip_holdout)
        return paths
    raise ValueError(f"Unknown split: {split!r}")


class VoDaSuRe3DDataset(Dataset):
    """Native VoDaSuRe OME-Zarr volume patches (HR/0, REG/0).

    Patch size conventions
    ----------------------
    - ``patch_size`` (default **16**): LR cubic side. At scale 4, HR is 64³.
    - ``lr_patch``: optional int or ``(D,H,W)`` LR crop; overrides ``patch_size``.
    - ``hr_patch``: optional int or ``(D,H,W)`` HR crop. In paired mode, if set
      without ``lr_patch``, LR size is ``hr_patch // scale`` (must divide evenly).
      In synth mode, HR crop is derived from LR size × scale (``hr_patch`` ignored
      unless you also set ``lr_patch``).

    Modes
    -----
    - ``paired=False`` (synth): sample HR patch, trilinear-downsample to LR;
      returns INR keys ``lr, hr, coords, gt, cell, scale``.
    - ``paired=True``: REG patch as LR + aligned HR (×scale on z,y,x). Dense
      ``lr, hr, scale`` by default; set ``return_coords=True`` to also emit INR
      query keys.

    Splits
    ------
    - ``train``: allowlist, or all real ``train/*.zarr`` when ``volume_set='full'``
    - ``val``: ``val/Femur_74_80kV_ome.zarr``
    - ``test``: allowlist, or all ``test/*.zarr`` when ``volume_set='full'``
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        patch_size: int = 16,
        lr_patch: Optional[PatchSpec] = None,
        hr_patch: Optional[PatchSpec] = None,
        scale_range: Tuple[float, float] = (1.0, 4.0),
        fixed_scale: Optional[float] = None,
        n_samples: int = 1024,
        augment: bool = True,
        paired: bool = False,
        return_coords: Optional[bool] = None,
        patches_per_volume: int = 32,
        seed: Optional[int] = None,
        val_holdout: str = VAL_HOLDOUT,
        volume_set: Optional[str] = None,
        foreground_frac: Optional[float] = None,
        air_hi: float = DEFAULT_AIR_HI,
        min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
        stratified_max_attempts: int = DEFAULT_STRATIFIED_MAX_ATTEMPTS,
    ) -> None:
        self.root = Path(root)
        self.split = split.lower()
        self.scale_range = scale_range
        self.fixed_scale = float(fixed_scale) if fixed_scale is not None else None
        self.n_samples = int(n_samples)
        self.augment = bool(augment) and self.split == "train"
        self.paired = bool(paired)
        self.return_coords = (
            (not self.paired) if return_coords is None else bool(return_coords)
        )
        self.patches_per_volume = max(1, int(patches_per_volume))
        self.seed = seed
        self.val_holdout = val_holdout
        self.volume_set = normalize_volume_set(volume_set)
        # Stratified sampler (V3). ``foreground_frac is None`` → disabled.
        self.foreground_frac = (
            None if foreground_frac is None else float(foreground_frac)
        )
        self.air_hi = float(air_hi)
        self.min_valid_frac = float(min_valid_frac)
        self.stratified_max_attempts = max(1, int(stratified_max_attempts))

        self.paths = resolve_split_paths(
            self.root,
            self.split,
            val_holdout=val_holdout,
            volume_set=self.volume_set,
        )
        if not self.paths:
            raise FileNotFoundError(
                f"No VoDaSuRe zarr volumes for split={self.split!r} under {self.root}"
            )

        # Resolve LR/HR patch sizes
        if lr_patch is not None:
            self.lr_patch = _as_dhw(lr_patch, "lr_patch")
        elif hr_patch is not None and self.paired:
            scale_i = int(self.fixed_scale if self.fixed_scale is not None else 4)
            hp = _as_dhw(hr_patch, "hr_patch")
            if any(s % scale_i != 0 for s in hp):
                raise ValueError(
                    f"hr_patch {hp} must be divisible by scale={scale_i} when "
                    "lr_patch is omitted"
                )
            self.lr_patch = (hp[0] // scale_i, hp[1] // scale_i, hp[2] // scale_i)
        else:
            self.lr_patch = _as_dhw(int(patch_size), "patch_size")

        self._handles: Dict[str, Tuple[Any, Any]] = {}
        # Paired-replay: list of frozen per-step specs; when set, __getitem__(i)
        # applies rows[i] and skips live random/torch.rand.
        self._replay_rows: Optional[List[Dict[str, Any]]] = None
        # Lazy per-volume stratified caches: mask / sat / fg / bg origins.
        # Must stay empty across DataLoader worker spawn: default start method
        # is forkserver, and pickling np.memmap serializes the full array
        # (~1 GiB/volume → multi-GiB/worker → host RAM blow-up / NCCL stalls).
        self._strat_cache: Dict[str, Dict[str, Any]] = {}

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_strat_cache"] = {}
        state["_handles"] = {}
        return state

    def configure_stratified_sampler(
        self,
        *,
        foreground_frac: Optional[float],
        air_hi: float = DEFAULT_AIR_HI,
        min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
        max_attempts: int = DEFAULT_STRATIFIED_MAX_ATTEMPTS,
        prepare_cache: bool = True,
    ) -> None:
        """Enable/disable stratified sampling after construction (loader hook)."""
        self.foreground_frac = (
            None if foreground_frac is None else float(foreground_frac)
        )
        self.air_hi = float(air_hi)
        self.min_valid_frac = float(min_valid_frac)
        self.stratified_max_attempts = max(1, int(max_attempts))
        self._strat_cache.clear()
        if prepare_cache and self.stratified_enabled:
            self.prepare_stratified_cache()

    @property
    def stratified_enabled(self) -> bool:
        return self.foreground_frac is not None

    def prepare_stratified_cache(
        self,
        *,
        scales: Optional[Sequence[float]] = None,
        stride: int = 8,
    ) -> List[Dict[str, Any]]:
        """Build/load on-disk stratified indices for all volumes (main process).

        Safe under multi-rank / multi-worker contention via per-key file locks.
        Returns one meta dict per (path, scale) touched.
        """
        if not self.stratified_enabled:
            return []
        if scales is None:
            if self.fixed_scale is not None:
                scale_list = [float(self.fixed_scale)]
            else:
                scale_list = [float(self.scale_range[0]), float(self.scale_range[1])]
                if scale_list[0] == scale_list[1]:
                    scale_list = [scale_list[0]]
        else:
            scale_list = [float(s) for s in scales]
        metas: List[Dict[str, Any]] = []
        for path in self.paths:
            for scale in scale_list:
                entry = self._strat_entry(path, scale=scale, stride=int(stride))
                metas.append(
                    {
                        "path": path.name,
                        "paired": bool(self.paired),
                        "scale": float(scale),
                        "shape": list(entry["shape"]),
                        "from_cache": bool(entry.get("from_cache", False)),
                        "cache_dir": entry.get("cache_dir"),
                        "build_s": float(entry.get("build_s", 0.0)),
                        "source": entry.get("source"),
                    }
                )
        # Drop in-process SAT memmaps after ensuring on-disk READY. Keeping them
        # would pickle ~10 GiB into every forkserver/spawn worker (A5 failure).
        self._strat_cache.clear()
        return metas

    def enable_paired_replay(self, rows: Sequence[Dict[str, Any]]) -> None:
        """Freeze crop/aug/coord/meas params from a schedule slice (this rank)."""
        self._replay_rows = [dict(r) for r in rows]

    def __len__(self) -> int:
        if self._replay_rows is not None:
            return len(self._replay_rows)
        return len(self.paths) * self.patches_per_volume

    def _volume_index(self, idx: int) -> int:
        return int(idx) % len(self.paths)

    def _path_for_vol_id(self, vol_id: str) -> Path:
        for p in self.paths:
            if p.name == vol_id:
                return p
        raise KeyError(f"vol_id={vol_id!r} not in dataset paths under {self.root}")

    def _get_arrays(self, path: Path):
        key = str(path)
        if key not in self._handles:
            hr, reg = open_hr_reg(path)
            self._handles[key] = (hr, reg)
        return self._handles[key]

    def _strat_cache_info(
        self, path: Path, *, scale: float, stride: int = 8
    ) -> Tuple[Path, Tuple[int, int, int]]:
        source = "reg" if self.paired else "hr"
        hr_arr, reg_arr = self._get_arrays(path)
        source_arr = reg_arr if self.paired else hr_arr
        if self.paired:
            expected_shape = tuple(int(s) for s in reg_arr.shape)
        else:
            scale_i = max(1, int(round(float(scale))))
            expected_shape = tuple(int(s) // scale_i for s in hr_arr.shape)
        key = stratified_cache_key(
            volume_name=path.name,
            volume_path=path,
            volume_shape=tuple(int(s) for s in source_arr.shape),
            seed=self.seed or 0,
            source=source,
            air_hi=self.air_hi,
            min_valid_frac=self.min_valid_frac,
            patch_dhw=self.lr_patch,
            scale=float(scale),
            stride=int(stride),
        )
        return stratified_cache_root(self.root) / key, expected_shape

    def _strat_cache_dir(self, path: Path, *, scale: float, stride: int = 8) -> Path:
        return self._strat_cache_info(path, scale=scale, stride=stride)[0]

    def _strat_entry(
        self,
        path: Path,
        *,
        scale: float,
        stride: int = 8,
    ) -> Dict[str, Any]:
        mem_key = (
            f"{path}|paired={int(self.paired)}|s={float(scale)}|seed={self.seed or 0}"
            f"|p={self.lr_patch}|stride={int(stride)}"
        )
        if mem_key in self._strat_cache:
            return self._strat_cache[mem_key]

        cache_dir, expected_shape = self._strat_cache_info(
            path, scale=scale, stride=stride
        )
        source = "reg" if self.paired else "hr"
        name_digest = hashlib.sha256(path.name.encode("utf-8")).digest()
        name_seed = int.from_bytes(name_digest[:8], "big") % 10007
        seed = (self.seed or 0) + name_seed

        def _build() -> Dict[str, Any]:
            hr_arr, reg_arr = self._get_arrays(path)
            t_mask = time.perf_counter()
            if self.paired:
                mask = build_lr_valid_mask_from_reg(reg_arr, air_hi=self.air_hi)
            else:
                scale_i = max(1, int(round(float(scale))))
                mask = build_lr_valid_mask_from_hr(
                    hr_arr, scale_i, air_hi=self.air_hi
                )
            mask_s = time.perf_counter() - t_mask
            built = build_stratified_index_arrays(
                mask,
                self.lr_patch,
                min_valid_frac=self.min_valid_frac,
                seed=seed,
                stride=int(stride),
                source=source,
            )
            built["build_s"] = float(built["build_s"]) + float(mask_s)
            # Drop owning mask before returning (SAT alone is enough).
            del mask
            return built

        t_load = time.perf_counter()
        entry = load_or_build_stratified_index(
            cache_dir=cache_dir,
            build_fn=_build,
            expected_shape=expected_shape,
        )
        load_s = time.perf_counter() - t_load
        entry["load_s"] = float(load_s)
        # Book-keeping for profilers / tests.
        events = getattr(self, "_strat_build_events", None)
        if events is not None:
            sat = entry["sat"]
            events.append(
                {
                    "path": path.name,
                    "paired": bool(self.paired),
                    "scale": float(scale),
                    "from_cache": bool(entry.get("from_cache", False)),
                    "build_s": float(entry.get("build_s", 0.0)),
                    "load_s": float(load_s),
                    "cache_dir": entry.get("cache_dir"),
                    "cache_key": Path(cache_dir).name,
                    "shape": list(entry["shape"]),
                    # nbytes on memmap is metadata only — never np.asarray(sat).
                    "sat_bytes": int(getattr(sat, "nbytes", 0)),
                    "sat_type": type(sat).__name__,
                }
            )
        self._strat_cache[mem_key] = entry
        return entry

    def _pick_stratified_origin(
        self,
        path: Path,
        *,
        scale: float,
        shape_dhw: Tuple[int, int, int],
        patch_dhw: Tuple[int, int, int],
    ) -> Tuple[Tuple[int, int, int], float, bool]:
        entry = self._strat_entry(path, scale=scale)
        want_fg = stratified_coin_want_foreground(float(self.foreground_frac))
        # For synth, mask is at LR-equivalent res while origins are in HR space.
        if self.paired:
            return choose_stratified_origin(
                shape_dhw=shape_dhw,
                patch_dhw=patch_dhw,
                mask=entry["mask"],
                sat=entry["sat"],
                want_foreground=want_fg,
                min_valid_frac=self.min_valid_frac,
                max_attempts=self.stratified_max_attempts,
                fg_origins=entry["fg_origins"],
                bg_origins=entry["bg_origins"],
            )
        # Synth: origins are HR; mask/SAT are LR-equivalent. Map via scale.
        scale_i = max(1, int(round(float(scale))))
        lr_shape = entry["shape"]
        lr_patch = (
            max(1, int(round(patch_dhw[0] / scale_i))),
            max(1, int(round(patch_dhw[1] / scale_i))),
            max(1, int(round(patch_dhw[2] / scale_i))),
        )
        lr_origin, frac, is_fg = choose_stratified_origin(
            shape_dhw=lr_shape,
            patch_dhw=lr_patch,
            mask=entry["mask"],
            sat=entry["sat"],
            want_foreground=want_fg,
            min_valid_frac=self.min_valid_frac,
            max_attempts=self.stratified_max_attempts,
            fg_origins=entry["fg_origins"],
            bg_origins=entry["bg_origins"],
        )
        hr_origin = (
            int(lr_origin[0]) * scale_i,
            int(lr_origin[1]) * scale_i,
            int(lr_origin[2]) * scale_i,
        )
        return hr_origin, frac, is_fg

    def _scale(self, idx: int) -> float:
        if self.paired:
            return float(self.fixed_scale if self.fixed_scale is not None else 4.0)
        if self.fixed_scale is not None:
            return float(self.fixed_scale)
        if self.split != "train":
            return 0.5 * (self.scale_range[0] + self.scale_range[1])
        return random.uniform(self.scale_range[0], self.scale_range[1])

    def _read_region(self, arr, z0: int, y0: int, x0: int, zd: int, yd: int, xd: int) -> torch.Tensor:
        patch = np.asarray(arr[z0 : z0 + zd, y0 : y0 + yd, x0 : x0 + xd])
        if patch.shape != (zd, yd, xd):
            # Edge: pad with edge values if zarr short (should be rare after shape checks)
            out = np.zeros((zd, yd, xd), dtype=patch.dtype)
            out[: patch.shape[0], : patch.shape[1], : patch.shape[2]] = patch
            patch = out
        return volume_to_tensor(patch)

    def _sample_synth(
        self,
        path: Path,
        scale: float,
        *,
        origin: Optional[Tuple[int, int, int]] = None,
        flips: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int], List[int]]:
        hr_arr, _reg_arr = self._get_arrays(path)
        shape = tuple(int(s) for s in hr_arr.shape)
        pd, ph, pw = self.lr_patch
        hd = max(int(round(pd * scale)), pd)
        hh = max(int(round(ph * scale)), ph)
        hw = max(int(round(pw * scale)), pw)
        zd, yh, xw = shape
        meta_frac = float("nan")
        meta_fg = False
        # Clamp crop into volume; if volume smaller, take from 0 and pad later
        if origin is not None:
            z0, y0, x0 = (int(origin[0]), int(origin[1]), int(origin[2]))
            z0 = max(0, min(z0, max(0, zd - hd)))
            y0 = max(0, min(y0, max(0, yh - hh)))
            x0 = max(0, min(x0, max(0, xw - hw)))
        elif self.stratified_enabled:
            (z0, y0, x0), meta_frac, meta_fg = self._pick_stratified_origin(
                path,
                scale=scale,
                shape_dhw=(zd, yh, xw),
                patch_dhw=(hd, hh, hw),
            )
            z0 = max(0, min(z0, max(0, zd - hd)))
            y0 = max(0, min(y0, max(0, yh - hh)))
            x0 = max(0, min(x0, max(0, xw - hw)))
        else:
            z0 = random.randint(0, max(0, zd - hd)) if zd >= hd else 0
            y0 = random.randint(0, max(0, yh - hh)) if yh >= hh else 0
            x0 = random.randint(0, max(0, xw - hw)) if xw >= hw else 0
        take_d = min(hd, zd - z0)
        take_h = min(hh, yh - y0)
        take_w = min(hw, xw - x0)
        hr = self._read_region(hr_arr, z0, y0, x0, take_d, take_h, take_w)
        hr = _pad_cdhw(hr, hd, hh, hw)
        used_flips: List[int] = []
        if self.augment:
            if flips is not None:
                used_flips = [int(f) for f in flips]
                hr = augment_volume_pair(hr, flips=used_flips)  # type: ignore[assignment]
            else:
                hr = augment_volume_pair(hr)  # type: ignore[assignment]
        # Re-crop to exact size after pad (already exact) then downsample
        hr = hr[:, :hd, :hh, :hw]
        lr = trilinear_downsample(hr, scale)
        if not math.isfinite(meta_frac):
            meta_frac = valid_voxel_fraction(lr, air_hi=self.air_hi)
            meta_fg = meta_frac >= float(self.min_valid_frac)
        self._last_valid_voxel_frac = float(meta_frac)
        self._last_is_foreground = bool(meta_fg)
        return hr, lr, (z0, y0, x0), used_flips

    def _sample_paired(
        self,
        path: Path,
        scale: int,
        *,
        origin: Optional[Tuple[int, int, int]] = None,
        flips: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int], List[int]]:
        hr_arr, reg_arr = self._get_arrays(path)
        hr_shape = tuple(int(s) for s in hr_arr.shape)
        lr_shape = tuple(int(s) for s in reg_arr.shape)
        for a in range(3):
            if hr_shape[a] != lr_shape[a] * scale:
                raise ValueError(
                    f"{path.name}: expected HR == REG×{scale} on axis {a}, "
                    f"got HR={hr_shape} REG={lr_shape}"
                )
        pd, ph, pw = self.lr_patch
        ld, lh, lw = lr_shape
        meta_frac = float("nan")
        meta_fg = False
        if origin is not None:
            z0, y0, x0 = (int(origin[0]), int(origin[1]), int(origin[2]))
            z0 = max(0, min(z0, max(0, ld - pd)))
            y0 = max(0, min(y0, max(0, lh - ph)))
            x0 = max(0, min(x0, max(0, lw - pw)))
        elif self.stratified_enabled:
            (z0, y0, x0), meta_frac, meta_fg = self._pick_stratified_origin(
                path,
                scale=float(scale),
                shape_dhw=(ld, lh, lw),
                patch_dhw=(pd, ph, pw),
            )
        else:
            z0 = random.randint(0, max(0, ld - pd)) if ld >= pd else 0
            y0 = random.randint(0, max(0, lh - ph)) if lh >= ph else 0
            x0 = random.randint(0, max(0, lw - pw)) if lw >= pw else 0
        take_d = min(pd, ld - z0)
        take_h = min(ph, lh - y0)
        take_w = min(pw, lw - x0)
        lr = self._read_region(reg_arr, z0, y0, x0, take_d, take_h, take_w)
        hr = self._read_region(
            hr_arr,
            z0 * scale,
            y0 * scale,
            x0 * scale,
            take_d * scale,
            take_h * scale,
            take_w * scale,
        )
        lr = _pad_cdhw(lr, pd, ph, pw)[:, :pd, :ph, :pw]
        hr = _pad_cdhw(hr, pd * scale, ph * scale, pw * scale)[
            :, : pd * scale, : ph * scale, : pw * scale
        ]
        used_flips: List[int] = []
        if self.augment:
            if flips is not None:
                used_flips = [int(f) for f in flips]
                hr, lr = augment_volume_pair(hr, lr, flips=used_flips)  # type: ignore[misc]
            else:
                hr, lr = augment_volume_pair(hr, lr)  # type: ignore[misc]
        if not math.isfinite(meta_frac):
            meta_frac = valid_voxel_fraction(lr, air_hi=self.air_hi)
            meta_fg = meta_frac >= float(self.min_valid_frac)
        self._last_valid_voxel_frac = float(meta_frac)
        self._last_is_foreground = bool(meta_fg)
        return hr, lr, (z0, y0, x0), used_flips

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self._replay_rows is not None:
            return self._getitem_replay(int(idx))

        if self.split != "train" and self.seed is not None:
            random.seed(self.seed + idx)
            torch.manual_seed(self.seed + idx)

        path = self.paths[self._volume_index(idx)]
        scale = self._scale(idx)

        if self.paired:
            hr, lr, origin, _flips = self._sample_paired(path, int(round(scale)))
        else:
            hr, lr, origin, _flips = self._sample_synth(path, scale)

        vfrac = float(getattr(self, "_last_valid_voxel_frac", float("nan")))
        is_fg = bool(getattr(self, "_last_is_foreground", False))
        out: Dict[str, torch.Tensor] = {
            "lr": lr,
            "hr": hr,
            "scale": torch.tensor(float(scale), dtype=torch.float32),
            "crop_z0": torch.tensor(origin[0], dtype=torch.int64),
            "crop_y0": torch.tensor(origin[1], dtype=torch.int64),
            "crop_x0": torch.tensor(origin[2], dtype=torch.int64),
            "valid_voxel_frac": torch.tensor(vfrac, dtype=torch.float32),
            "is_foreground": torch.tensor(int(is_fg), dtype=torch.int64),
        }

        if self.return_coords:
            if self.split == "train":
                coords, gt, cell = random_sample_coords3d(hr.unsqueeze(0), self.n_samples)
            else:
                g = torch.Generator()
                g.manual_seed((self.seed or 0) + idx)
                coords, gt, cell = random_sample_coords3d(
                    hr.unsqueeze(0), self.n_samples, generator=g
                )
            out["coords"] = coords[0]
            out["gt"] = gt[0]
            out["cell"] = cell[0]

        return out

    def _getitem_replay(self, idx: int) -> Dict[str, torch.Tensor]:
        assert self._replay_rows is not None
        row = self._replay_rows[idx]
        vol_id = str(row.get("vol_id") or row.get("volume_id") or "")
        if vol_id:
            path = self._path_for_vol_id(vol_id)
            dataset_idx = int(row.get("dataset_idx", self.paths.index(path)))
        else:
            dataset_idx = int(row["dataset_idx"])
            path = self.paths[self._volume_index(dataset_idx)]
            vol_id = path.name
        scale = float(row.get("scale", self._scale(dataset_idx)))
        origin = (
            int(row["crop_z0"]),
            int(row["crop_y0"]),
            int(row["crop_x0"]),
        )
        flips = [int(f) for f in (row.get("flips") or [])]
        # Replay must reproduce frozen origins (no stratified resample).
        if self.paired:
            hr, lr, origin, flips = self._sample_paired(
                path, int(round(scale)), origin=origin, flips=flips
            )
        else:
            hr, lr, origin, flips = self._sample_synth(
                path, scale, origin=origin, flips=flips
            )

        vfrac = float(getattr(self, "_last_valid_voxel_frac", float("nan")))
        is_fg = bool(getattr(self, "_last_is_foreground", False))
        out: Dict[str, Any] = {
            "lr": lr,
            "hr": hr,
            "scale": torch.tensor(float(scale), dtype=torch.float32),
            "crop_z0": torch.tensor(origin[0], dtype=torch.int64),
            "crop_y0": torch.tensor(origin[1], dtype=torch.int64),
            "crop_x0": torch.tensor(origin[2], dtype=torch.int64),
            "dataset_idx": torch.tensor(dataset_idx, dtype=torch.int64),
            "valid_voxel_frac": torch.tensor(vfrac, dtype=torch.float32),
            "is_foreground": torch.tensor(int(is_fg), dtype=torch.int64),
        }
        # Encode flips as three bools for collation (dims -1/-2/-3).
        out["flip_x"] = torch.tensor(int(-1 in flips), dtype=torch.int64)
        out["flip_y"] = torch.tensor(int(-2 in flips), dtype=torch.int64)
        out["flip_z"] = torch.tensor(int(-3 in flips), dtype=torch.int64)

        if self.return_coords:
            n_samples = int(row.get("n_samples", self.n_samples))
            coord_seed = int(row["coord_seed"])
            g = torch.Generator()
            g.manual_seed(coord_seed)
            coords, gt, cell = random_sample_coords3d(
                hr.unsqueeze(0), n_samples, generator=g
            )
            out["coords"] = coords[0]
            out["gt"] = gt[0]
            out["cell"] = cell[0]
            out["coord_seed"] = torch.tensor(coord_seed, dtype=torch.int64)

        if self.paired and "meas_z0" in row:
            out["meas_z0"] = torch.tensor(int(row["meas_z0"]), dtype=torch.int64)
            out["meas_y0"] = torch.tensor(int(row["meas_y0"]), dtype=torch.int64)
            out["meas_x0"] = torch.tensor(int(row["meas_x0"]), dtype=torch.int64)

        return out  # type: ignore[return-value]
