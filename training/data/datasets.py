"""Dataset utilities for INR-SR and discrete peer SR.

- **INR / synthetic path** (``DIV2KINRDataset``, ``CTINRDataset``): HR-only;
  LR is bicubic-downsampled from HR (continuous or fixed scale).
- **Discrete CT paired path** (``CTPairedSRDataset``): reads real
  ``CT/{HR,LR}`` pairs with integer-scale aligned crops (no bicubic synth).

Bit depth / channels come from each file. Intensity maps to float [0, 1] by a
linear dtype scale (e.g. /255 or /65535). Paired HR/LR share one scale.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from data.coords import random_sample_coords

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _list_images(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def _read_split_txt(path: Path) -> List[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def dtype_intensity_scale(dtype: np.dtype) -> float:
    """Full-range divisor for integer images; 1.0 if already float."""
    if np.issubdtype(dtype, np.floating):
        return 1.0
    if np.issubdtype(dtype, np.integer):
        return float(np.iinfo(dtype).max)
    raise TypeError(f"Unsupported image dtype: {dtype}")


def bit_depth_from_dtype(dtype: np.dtype) -> int:
    if np.issubdtype(dtype, np.floating):
        return 32
    if np.issubdtype(dtype, np.integer):
        return int(np.iinfo(dtype).bits)
    raise TypeError(f"Unsupported image dtype: {dtype}")


def read_image_array(path: Union[str, Path]) -> np.ndarray:
    """Load image array preserving native bit depth (no mode downcast)."""
    path = Path(path)
    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def probe_image(path: Union[str, Path]) -> Dict[str, Union[int, str, Tuple[int, ...]]]:
    """Inspect channels / bit depth / shape from file contents."""
    arr = read_image_array(path)
    if arr.ndim == 2:
        channels = 1
        hw = (int(arr.shape[0]), int(arr.shape[1]))
    elif arr.ndim == 3:
        channels = int(arr.shape[-1])
        hw = (int(arr.shape[0]), int(arr.shape[1]))
    else:
        raise ValueError(f"Unexpected image ndim={arr.ndim} for {path}")
    return {
        "path": str(path),
        "channels": channels,
        "bit_depth": bit_depth_from_dtype(arr.dtype),
        "dtype": str(arr.dtype),
        "shape_hw": hw,
    }


def array_to_tensor(
    arr: np.ndarray,
    *,
    channels: Optional[int] = None,
    intensity_scale: Optional[float] = None,
) -> torch.Tensor:
    """Convert HWC/HW array to float CHW tensor in [0, 1] via linear scale."""
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]

    if channels is None:
        channels = 1 if arr.ndim == 2 else int(arr.shape[-1])

    if channels == 1:
        if arr.ndim == 3:
            # Caller asked for gray: use first channel / luminance-ish first plane
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D gray array, got shape {arr.shape}")
    elif channels == 3:
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] >= 3:
            arr = arr[..., :3]
        else:
            raise ValueError(f"Cannot form RGB from shape {arr.shape}")
    else:
        raise ValueError(f"Unsupported channel count: {channels}")

    scale = float(intensity_scale if intensity_scale is not None else dtype_intensity_scale(arr.dtype))
    if scale <= 0:
        raise ValueError(f"Invalid intensity scale: {scale}")
    x = arr.astype(np.float32) / scale
    # Float sources may already be normalized or slightly out of range; keep values.
    if channels == 1:
        return torch.from_numpy(x).unsqueeze(0).contiguous()
    return torch.from_numpy(x).permute(2, 0, 1).contiguous()


def load_image(
    path: Union[str, Path],
    mode: Optional[str] = None,
    channels: Optional[int] = None,
    intensity_scale: Optional[float] = None,
) -> torch.Tensor:
    """Load image as float CHW tensor.

    Bit depth and default channel count come from the file. Optional ``mode``
    ('rgb' / 'gray') or ``channels`` overrides channel layout. Intensity uses
    a linear dtype scale (shared ``intensity_scale`` when provided for pairs).
    """
    path = Path(path)
    if mode is not None:
        m = mode.lower()
        if m == "gray":
            channels = 1
        elif m == "rgb":
            channels = 3
        else:
            raise ValueError(f"Unknown mode: {mode}")

    arr = read_image_array(path)
    if channels is None:
        channels = 1 if arr.ndim == 2 else min(3, int(arr.shape[-1]))
        # Pillow RGB PNGs are 3-channel; single-channel TIFF stays 1.
        if arr.ndim == 3 and arr.shape[-1] == 4:
            channels = 3  # drop alpha
    return array_to_tensor(arr, channels=channels, intensity_scale=intensity_scale)


def load_image_pair(
    hr_path: Union[str, Path],
    lr_path: Union[str, Path],
    channels: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load HR/LR with one shared intensity scale (aligned radiometry)."""
    hr_arr = read_image_array(hr_path)
    lr_arr = read_image_array(lr_path)
    scale = max(dtype_intensity_scale(hr_arr.dtype), dtype_intensity_scale(lr_arr.dtype))
    if channels is None:
        # Prefer HR layout; require LR to be compatible after conversion.
        channels = 1 if hr_arr.ndim == 2 else min(3, int(hr_arr.shape[-1]))
        if hr_arr.ndim == 3 and hr_arr.shape[-1] == 4:
            channels = 3
    hr = array_to_tensor(hr_arr, channels=channels, intensity_scale=scale)
    lr = array_to_tensor(lr_arr, channels=channels, intensity_scale=scale)
    return hr, lr


def robust_normalize_gray(arr: np.ndarray, p_low: float = 0.5, p_high: float = 99.5) -> np.ndarray:
    """Deprecated percentile stretch (clips dynamic range). Prefer dtype scaling.

    Kept for older call sites/tests; new training/eval paths do not use this.
    """
    x = arr.astype(np.float32)
    lo = float(np.percentile(x, p_low))
    hi = float(np.percentile(x, p_high))
    if hi <= lo:
        hi = lo + 1.0
    x = (x - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0)


def bicubic_downsample(hr: torch.Tensor, scale: float) -> torch.Tensor:
    """Bicubic downsample HR (C,H,W) by continuous scale (>=1)."""
    if scale < 1.0:
        raise ValueError(f"scale must be >= 1, got {scale}")
    c, h, w = hr.shape
    nh = max(1, int(round(h / scale)))
    nw = max(1, int(round(w / scale)))
    lr = TF.resize(
        hr.unsqueeze(0),
        size=[nh, nw],
        interpolation=TF.InterpolationMode.BICUBIC,
        antialias=True,
    ).squeeze(0)
    return lr.clamp(0.0, 1.0)


def random_crop_hr(hr: torch.Tensor, patch: int, scale: float) -> torch.Tensor:
    """Crop HR so LR patch side is approximately ``patch`` after downsample."""
    c, h, w = hr.shape
    hr_patch = max(int(round(patch * scale)), patch)
    if h < hr_patch or w < hr_patch:
        pad_h = max(0, hr_patch - h)
        pad_w = max(0, hr_patch - w)
        hr = TF.pad(hr, [0, 0, pad_w, pad_h], padding_mode="reflect")
        c, h, w = hr.shape
    top = random.randint(0, h - hr_patch)
    left = random.randint(0, w - hr_patch)
    return hr[:, top : top + hr_patch, left : left + hr_patch]


def random_crop_paired(
    hr: torch.Tensor,
    lr: torch.Tensor,
    lr_patch: int,
    scale: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Crop LR/HR so the HR window is exactly ``scale``× the LR window.

    Crop position is chosen in LR pixel space, then mapped to HR by
    ``top_hr = top_lr * scale`` (same for width). Reflect-pads both if needed
    while preserving that integer alignment.
    """
    scale = int(scale)
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    if lr_patch < 1:
        raise ValueError(f"lr_patch must be >= 1, got {lr_patch}")

    _, lh, lw = lr.shape
    _, hh, hw = hr.shape
    if lh < lr_patch or lw < lr_patch:
        pad_h = max(0, lr_patch - lh)
        pad_w = max(0, lr_patch - lw)
        lr = TF.pad(lr, [0, 0, pad_w, pad_h], padding_mode="reflect")
        hr = TF.pad(hr, [0, 0, pad_w * scale, pad_h * scale], padding_mode="reflect")
        _, lh, lw = lr.shape
        _, hh, hw = hr.shape

    need_h, need_w = lh * scale, lw * scale
    if hh < need_h or hw < need_w:
        hr = TF.pad(
            hr,
            [0, 0, max(0, need_w - hw), max(0, need_h - hh)],
            padding_mode="reflect",
        )

    top = random.randint(0, lh - lr_patch)
    left = random.randint(0, lw - lr_patch)
    lr_crop = lr[:, top : top + lr_patch, left : left + lr_patch]
    hr_crop = hr[
        :,
        top * scale : (top + lr_patch) * scale,
        left * scale : (left + lr_patch) * scale,
    ]
    return hr_crop, lr_crop


def augment_pair(
    hr: torch.Tensor, lr: Optional[torch.Tensor] = None
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Random flip / 90-degree rotate; same transform on HR and optional LR."""
    do_flip_x = random.random() < 0.5
    do_flip_y = random.random() < 0.5
    k = random.randint(0, 3)

    def _apply(x: torch.Tensor) -> torch.Tensor:
        if do_flip_x:
            x = torch.flip(x, dims=[-1])
        if do_flip_y:
            x = torch.flip(x, dims=[-2])
        if k:
            x = torch.rot90(x, k, dims=[-2, -1])
        return x.contiguous()

    hr = _apply(hr)
    if lr is None:
        return hr
    return hr, _apply(lr)


class DIV2KINRDataset(Dataset):
    """DIV2K HR-only: synthetic continuous bicubic INR training/val dataset."""

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        patch_size: int = 48,
        scale_range: Tuple[float, float] = (1.0, 4.0),
        n_samples: int = 2304,
        augment: bool = True,
        fixed_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.patch_size = patch_size
        self.scale_range = scale_range
        self.n_samples = n_samples
        self.augment = augment and split == "train"
        self.fixed_scale = fixed_scale
        self.seed = seed

        self.hr_dir = self.root / ("DIV2K_train_HR" if split == "train" else "DIV2K_valid_HR")
        split_txt = self.root / "splits" / f"{split}.txt"
        if split_txt.is_file():
            names = _read_split_txt(split_txt)
            self.paths = [self.hr_dir / n for n in names if (self.hr_dir / n).is_file()]
        else:
            self.paths = _list_images(self.hr_dir)

    def __len__(self) -> int:
        return len(self.paths)

    def _scale(self, idx: int) -> float:
        if self.fixed_scale is not None:
            return float(self.fixed_scale)
        if self.split != "train":
            return 0.5 * (self.scale_range[0] + self.scale_range[1])
        return random.uniform(self.scale_range[0], self.scale_range[1])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.split != "train" and self.seed is not None:
            random.seed(self.seed + idx)
            torch.manual_seed(self.seed + idx)

        # Auto channel/bit-depth from file (DIV2K: 8-bit RGB)
        hr = load_image(self.paths[idx])
        scale = self._scale(idx)
        if self.augment:
            hr = augment_pair(hr)  # type: ignore[assignment]
        hr = random_crop_hr(hr, self.patch_size, scale)
        lr = bicubic_downsample(hr, scale)

        if self.split == "train":
            coords, gt, cell = random_sample_coords(hr.unsqueeze(0), self.n_samples)
            coords, gt, cell = coords[0], gt[0], cell[0]
        else:
            g = torch.Generator()
            g.manual_seed((self.seed or 0) + idx)
            coords, gt, cell = random_sample_coords(hr.unsqueeze(0), self.n_samples, generator=g)
            coords, gt, cell = coords[0], gt[0], cell[0]

        return {
            "lr": lr,
            "hr": hr,
            "coords": coords,
            "gt": gt,
            "cell": cell,
            "scale": torch.tensor(scale, dtype=torch.float32),
        }


class CTINRDataset(Dataset):
    """CT HR-only: synthetic continuous bicubic INR training/val dataset.

    Same degradation recipe as ``DIV2KINRDataset`` (bicubic downsample of HR).
    Real fixed LR–HR pairs are never used here; see ``eval.py`` for paired eval.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        patch_size: int = 48,
        scale_range: Tuple[float, float] = (1.0, 4.0),
        n_samples: int = 2304,
        augment: bool = True,
        fixed_scale: Optional[float] = None,
        seed: Optional[int] = None,
        channels: Optional[int] = 1,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.patch_size = patch_size
        self.scale_range = scale_range
        self.n_samples = n_samples
        self.augment = augment and split == "train"
        self.fixed_scale = fixed_scale
        self.seed = seed
        self.channels = channels

        self.hr_dir = self.root / "HR"
        split_txt = self.root / "splits" / f"{split}.txt"
        if split_txt.is_file():
            names = _read_split_txt(split_txt)
        else:
            names = [p.name for p in _list_images(self.hr_dir)]

        self.names = names
        self.hr_paths = [self.hr_dir / n for n in names]

    def __len__(self) -> int:
        return len(self.names)

    def _scale(self, idx: int) -> float:
        if self.fixed_scale is not None:
            return float(self.fixed_scale)
        if self.split != "train":
            return 0.5 * (self.scale_range[0] + self.scale_range[1])
        return random.uniform(self.scale_range[0], self.scale_range[1])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.split != "train" and self.seed is not None:
            random.seed(self.seed + idx)
            torch.manual_seed(self.seed + idx)

        hr = load_image(self.hr_paths[idx], channels=self.channels)
        scale = self._scale(idx)
        if self.augment:
            hr = augment_pair(hr)  # type: ignore[assignment]
        hr = random_crop_hr(hr, self.patch_size, scale)
        lr = bicubic_downsample(hr, scale)

        if self.split == "train":
            coords, gt, cell = random_sample_coords(hr.unsqueeze(0), self.n_samples)
            coords, gt, cell = coords[0], gt[0], cell[0]
        else:
            g = torch.Generator()
            g.manual_seed((self.seed or 0) + idx)
            coords, gt, cell = random_sample_coords(hr.unsqueeze(0), self.n_samples, generator=g)
            coords, gt, cell = coords[0], gt[0], cell[0]

        return {
            "lr": lr,
            "hr": hr,
            "coords": coords,
            "gt": gt,
            "cell": cell,
            "scale": torch.tensor(scale, dtype=torch.float32),
        }


class CTPairedSRDataset(Dataset):
    """CT discrete SR: real fixed-scale LR–HR pairs with aligned crops.

    Reads ``{root}/HR`` and ``{root}/LR`` (same filenames). Does **not**
    bicubic-downsample HR. ``patch_size`` is the LR crop side; HR crop is
    ``patch_size * scale``.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        patch_size: int = 48,
        scale: int = 4,
        augment: bool = True,
        seed: Optional[int] = None,
        channels: Optional[int] = 1,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.patch_size = int(patch_size)
        self.scale = int(scale)
        if self.scale < 1:
            raise ValueError(f"scale must be >= 1, got {self.scale}")
        self.augment = augment and split == "train"
        self.seed = seed
        self.channels = channels

        self.hr_dir = self.root / "HR"
        self.lr_dir = self.root / "LR"
        split_txt = self.root / "splits" / f"{split}.txt"
        if split_txt.is_file():
            names = _read_split_txt(split_txt)
        else:
            names = [p.name for p in _list_images(self.hr_dir)]

        self.names: List[str] = []
        self.hr_paths: List[Path] = []
        self.lr_paths: List[Path] = []
        for n in names:
            hr_p = self.hr_dir / n
            lr_p = self.lr_dir / n
            if hr_p.is_file() and lr_p.is_file():
                self.names.append(n)
                self.hr_paths.append(hr_p)
                self.lr_paths.append(lr_p)
        if not self.names:
            raise FileNotFoundError(
                f"No HR/LR pairs for split={split!r} under {self.root}"
            )

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.split != "train" and self.seed is not None:
            random.seed(self.seed + idx)
            torch.manual_seed(self.seed + idx)

        hr, lr = load_image_pair(
            self.hr_paths[idx], self.lr_paths[idx], channels=self.channels
        )
        _, hh, hw = hr.shape
        _, lh, lw = lr.shape
        if lh == 0 or lw == 0:
            raise ValueError(f"Empty LR image: {self.lr_paths[idx]}")
        # Exact integer scale (CT prep guarantees ×4); tolerate tiny float noise.
        if abs(hh / lh - self.scale) > 1e-3 or abs(hw / lw - self.scale) > 1e-3:
            raise ValueError(
                f"Scale mismatch for {self.names[idx]}: HR={hh}x{hw} LR={lh}x{lw} "
                f"expected x{self.scale}"
            )

        if self.augment:
            hr, lr = augment_pair(hr, lr)  # type: ignore[misc]
        hr, lr = random_crop_paired(hr, lr, self.patch_size, self.scale)

        return {
            "lr": lr,
            "hr": hr,
            "scale": torch.tensor(float(self.scale), dtype=torch.float32),
        }


def collate_inr(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Collate variable-size LR/HR by stacking when shapes match else list."""
    keys = batch[0].keys()
    out: Dict[str, Union[torch.Tensor, List]] = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            shapes = [tuple(v.shape) for v in vals]
            if len(set(shapes)) == 1:
                out[k] = torch.stack(vals, dim=0)
            else:
                out[k] = vals
        else:
            out[k] = vals
    return out  # type: ignore[return-value]
