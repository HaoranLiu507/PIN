"""Construct the released 3D SR model and learned degradation operator."""
from pin.model import BaselineINR3D
from .degradation3d import DiscreteDegradationCNN3D


def build_model(cfg):
    opts = dict(cfg["model"])
    if opts.pop("name") != "baseline_inr3d":
        raise ValueError("Expected the volumetric PIN architecture")
    return BaselineINR3D(**opts)


def build_degradation(cfg):
    opts = dict(cfg["measurement"]["degradation"])
    if opts.pop("name") != "discrete_cnn3d":
        raise ValueError("Expected the 3D degradation operator")
    opts.pop("ckpt", None)
    opts.pop("init_ckpt", None)
    return DiscreteDegradationCNN3D(in_channels=1, out_channels=1, **opts)
