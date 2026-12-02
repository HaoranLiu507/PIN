"""Losses package."""

from losses.antigrid import antigrid_fft_flat
from losses.degrade_extra import (
    fft_band_mag_l1,
    laplacian_l1,
    make_hr_negative_pair,
    make_hr_negatives,
    margin_relu,
)
from losses.lpips_loss import LPIPSLoss, lpips_available, require_lpips
from losses.pixel import L1GradLoss, L1OnlyLoss

__all__ = [
    "L1GradLoss",
    "L1OnlyLoss",
    "LPIPSLoss",
    "lpips_available",
    "require_lpips",
    "antigrid_fft_flat",
    "laplacian_l1",
    "fft_band_mag_l1",
    "make_hr_negatives",
    "make_hr_negative_pair",
    "margin_relu",
]
