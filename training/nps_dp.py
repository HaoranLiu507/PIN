#!/usr/bin/env python3
"""NPS-discrepancy (noise-power-spectrum discrepancy) measurement machinery.

Definitions (frozen):

* Residual sign conventions:
    calibration   e     = LR - D(HR)            (offline only)
    training      raw_r = D(SR) - LR
    corrected_r   = raw_r + mu_v  (volume-level robust DC correction;
                    at SR == HR this equals -(e - mu_v), sign-irrelevant
                    for band RMS)
* Window: separable 3D Hann, ``torch.hann_window(side, periodic=False)``.
* FFT: ``torch.fft.rfftn(windowed, dim=(-3,-2,-1), norm="ortho")`` in float32.
* Normalized radial frequency:
    nu = sqrt(fz^2 + fy^2 + fx^2) / (sqrt(3) * 0.5),  f* in cycles/sample.
* Bands: B0=[0,0.25) B1=[0.25,0.5) B2=[0.5,0.75) B3=[0.75,1.0] (nu units).
* Band RMS (windowed): sqrt( sum_{bins in band} herm_w * |X|^2 / side^3 ).
  With the Hermitian weights (2 for interior rfft x-bins, 1 for x=0 and
  x=Nyquist planes) and ortho norm, sum_b band_RMS_b^2 == mean(windowed^2).
* One-sided barrier per band:
    z_b = relu(E_b / tau_vb - 1)
    L_b = tau_vb * huber(z_b, beta)   [huber: 0.5 z^2/beta if z<=beta else z-beta/2]
    L_meas_dp = mean_b L_b
  E_b <= tau_vb  =>  dL/dSR == 0 exactly (relu gate + huber'(0)=0).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

N_BANDS = 4
BAND_EDGES = (0.0, 0.25, 0.50, 0.75, 1.0)
POOLED_KEY = "__pooled__"


class BandMachinery:
    """Cached Hann window + band masks + Hermitian weights for one cube side."""

    def __init__(self, side: int, device: torch.device):
        self.side = int(side)
        self.device = device
        w1 = torch.hann_window(self.side, periodic=False, dtype=torch.float32)
        self.window = (
            w1.view(-1, 1, 1) * w1.view(1, -1, 1) * w1.view(1, 1, -1)
        ).to(device)
        fz = torch.fft.fftfreq(self.side, dtype=torch.float32)
        fy = torch.fft.fftfreq(self.side, dtype=torch.float32)
        fx = torch.fft.rfftfreq(self.side, dtype=torch.float32)
        nu = torch.sqrt(
            fz.view(-1, 1, 1) ** 2 + fy.view(1, -1, 1) ** 2 + fx.view(1, 1, -1) ** 2
        ) / (math.sqrt(3.0) * 0.5)
        masks = []
        for b in range(N_BANDS):
            lo, hi = BAND_EDGES[b], BAND_EDGES[b + 1]
            if b == N_BANDS - 1:
                m = (nu >= lo) & (nu <= hi + 1e-6)
            else:
                m = (nu >= lo) & (nu < hi)
            masks.append(m)
        self.masks = torch.stack(masks, dim=0).to(device=device, dtype=torch.float32)
        herm = torch.full_like(nu, 2.0)
        herm[..., 0] = 1.0
        if self.side % 2 == 0:
            herm[..., -1] = 1.0
        self.herm_w = herm.to(device)
        self.n_vox = float(self.side**3)

    def band_rms(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,1,S,S,S) float32, already mu-corrected. Returns (B, N_BANDS)."""
        if x.dtype != torch.float32:
            raise TypeError(f"band_rms expects float32, got {x.dtype}")
        if x.shape[-3:] != (self.side,) * 3:
            raise ValueError(f"band_rms side mismatch: {tuple(x.shape)} vs {self.side}")
        xw = x * self.window
        X = torch.fft.rfftn(xw, dim=(-3, -2, -1), norm="ortho")
        p = (X.real**2 + X.imag**2) * self.herm_w  # (B,1,zf,yf,xfr)
        # (B,1,1,zf,yf,xfr) * (NB,zf,yf,xfr) -> sum over spatial
        band_pow = (p.unsqueeze(2) * self.masks).sum(dim=(-3, -2, -1)).squeeze(1)
        return torch.sqrt(torch.clamp(band_pow / self.n_vox, min=0.0))


def one_sided_huber(z: torch.Tensor, beta: float) -> torch.Tensor:
    """Smooth one-sided huber; z >= 0. huber(0)=0, huber'(0)=0, C1 at z=beta."""
    b = float(beta)
    return torch.where(z <= b, 0.5 * z * z / b, z - 0.5 * b)


def npsdp_barrier(
    band_rms: torch.Tensor, tau: torch.Tensor, *, beta: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """band_rms (B,NB), tau (B,NB) or (NB,). Returns (scalar loss, z (B,NB))."""
    if tau.dim() == 1:
        tau = tau.unsqueeze(0).expand_as(band_rms)
    if bool((tau <= 0).any()):
        raise ValueError("tau must be > 0 for all bands")
    z = torch.relu(band_rms / tau - 1.0)
    loss_b = tau * one_sided_huber(z, beta)
    return loss_b.mean(), z


def npsdp_meas_loss_and_stats(
    lr_hat: torch.Tensor,
    lr: torch.Tensor,
    *,
    mach: BandMachinery,
    mu_v: torch.Tensor,
    tau_vb: torch.Tensor,
    tau_raw_v: torch.Tensor,
    beta: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """NPS-DP measurement loss on a (B,1,S,S,S) residual pair.

    ``lr_hat = D(SR)`` keeps grad; FFT/barrier are forced to float32 outside
    autocast. ``mu_v`` (B,) ``tau_vb`` (B,NB) ``tau_raw_v`` (B,) are frozen
    calibration tensors (no grad).
    """
    if lr_hat.ndim != 5 or lr.ndim != 5:
        raise ValueError("npsdp expects 5D (B,1,D,H,W) tensors")
    dev_type = "cuda" if lr_hat.is_cuda else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        raw_r = lr_hat.float() - lr.float()
        corrected = raw_r + mu_v.view(-1, 1, 1, 1, 1).to(raw_r.device)
        e_b = mach.band_rms(corrected)  # (B,NB)
        tau = tau_vb.to(raw_r.device).float()
        loss, z = npsdp_barrier(e_b, tau, beta=beta)
        raw_l1 = raw_r.detach().abs().mean()
    ratio = (e_b.detach() / tau).squeeze(0) if e_b.shape[0] == 1 else (
        e_b.detach() / tau
    ).mean(dim=0)
    tau_row = tau[0] if tau.dim() == 2 else tau
    tau_raw = float(tau_raw_v.reshape(-1)[0].item())
    stats: Dict[str, Any] = {
        "raw_meas_l1": float(raw_l1.item()),
        "dp_meas_loss": float(loss.detach().item()),
        "tau_raw_v": tau_raw,
        "raw_to_tau_ratio": float(raw_l1.item()) / max(tau_raw, 1e-12),
        "band_rms": [float(v) for v in e_b.detach().mean(dim=0).cpu()],
        "tau_b": [float(v) for v in tau_row.cpu()],
        "band_ratio": [float(v) for v in ratio.cpu()],
        "active_band_fraction": float((z.detach() > 0).float().mean().item()),
        "max_band_ratio": float(ratio.max().item()),
    }
    return loss, stats


class CalibrationTable:
    """Frozen per-volume thresholds loaded from calibration/nps_discrepancy.json."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        blob = json.loads(self.path.read_text())
        self.blob = blob
        self.volume_order: List[str] = list(blob["volume_order_sorted"])
        self.entries: Dict[str, Dict[str, Any]] = dict(blob["volumes"])
        self.pooled: Dict[str, Any] = dict(blob["pooled"])
        self.beta_default = float(
            blob.get("definitions", {}).get("huber_beta", 0.1)
        )
        for name, ent in self.entries.items():
            taus = [float(b["tau"]) for b in ent["bands"]]
            if len(taus) != N_BANDS or any(t <= 0 for t in taus):
                raise ValueError(f"bad taus for {name}: {taus}")

    def _entry(self, vol_name: str, *, allow_pooled: bool) -> Tuple[Dict[str, Any], bool]:
        if vol_name in self.entries:
            return self.entries[vol_name], False
        if allow_pooled:
            return self.pooled, True
        raise KeyError(
            f"volume {vol_name!r} has no calibration entry and pooled fallback "
            f"is not allowed for training volumes"
        )

    def lookup(
        self, vol_name: str, *, allow_pooled: bool = False
    ) -> Tuple[float, torch.Tensor, float, bool]:
        """-> (mu_v, tau_vb (NB,) float32 cpu, tau_raw_v, used_pooled)."""
        ent, pooled = self._entry(vol_name, allow_pooled=allow_pooled)
        tau = torch.tensor([float(b["tau"]) for b in ent["bands"]], dtype=torch.float32)
        return float(ent["mu_v"]), tau, float(ent["tau_raw_v"]), pooled

    def vol_name_for_dataset_idx(self, dataset_idx: int) -> str:
        return self.volume_order[int(dataset_idx) % len(self.volume_order)]


def noise_discrepancy_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """measurement.noise_discrepancy with defaults; disabled unless enabled=true."""
    nd = dict(((cfg.get("measurement") or {}).get("noise_discrepancy")) or {})
    nd.setdefault("enabled", False)
    nd.setdefault("mode", "bandwise_rms_barrier")
    nd.setdefault("threshold_quantile", 0.95)
    nd.setdefault("n_bands", N_BANDS)
    nd.setdefault("window", "hann")
    nd.setdefault("barrier", "one_sided_huber")
    nd.setdefault("huber_beta", 0.1)
    if nd["enabled"]:
        if int(nd["n_bands"]) != N_BANDS:
            raise ValueError("noise_discrepancy supports n_bands=4 only")
        if nd["mode"] != "bandwise_rms_barrier" or nd["window"] != "hann":
            raise ValueError("noise_discrepancy supports bandwise_rms_barrier + hann only")
        if nd["barrier"] != "one_sided_huber":
            raise ValueError("noise_discrepancy supports one_sided_huber only")
        if not nd.get("calibration"):
            raise ValueError("noise_discrepancy.enabled requires calibration path")
    return nd


class VolIdxDataset(torch.utils.data.Dataset):
    """Delegates to the paired VoDaSuRe dataset and adds ``dataset_idx``.

    ``.dataset`` attribute keeps ``_unwrap_dataset`` / zarr worker-init
    working. Consumes no RNG itself, so batch pairing/replay is unaffected.
    """

    def __init__(self, inner: Any):
        self.dataset = inner

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        out = self.dataset[int(idx)]
        out["dataset_idx"] = torch.tensor(int(idx), dtype=torch.int64)
        return out


def assert_volume_order_matches(table: CalibrationTable, dataset: Any) -> None:
    """Fail fast if dataset volume order != calibration volume order.

    ``dataset_idx % n_volumes`` indexes ``dataset.paths`` (VoDaSuRe3DDataset),
    so the calibration ``volume_order_sorted`` must equal the dataset's path
    names in order.
    """
    inner = getattr(dataset, "dataset", dataset)
    paths = getattr(inner, "paths", None)
    if not paths:
        raise RuntimeError("cannot verify volume order: dataset has no .paths")
    names = [Path(p).name for p in paths]
    if names != list(table.volume_order):
        raise RuntimeError(
            "calibration volume order mismatch:\n"
            f"  dataset: {names}\n  table:   {table.volume_order}"
        )


def vol_names_from_batch(
    batch: Mapping[str, Any], table: CalibrationTable
) -> List[str]:
    di = batch.get("dataset_idx")
    if di is None:
        raise RuntimeError("real batch missing dataset_idx (VolIdxDataset not active)")
    return [table.vol_name_for_dataset_idx(int(v)) for v in di.reshape(-1).tolist()]
