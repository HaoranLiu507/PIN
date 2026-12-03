# PIN for volumetric CT super-resolution

PIN reconstructs a single-channel 3D CT volume at 4× the sampling resolution along Z, Y, and X. At inference you supply only a low-resolution volume and one shared SR checkpoint. The frozen degradation operator and structural diagnostic are used only during training.

[Paper and supplement · Real Pairs Are Not Enough: Physically Anchored Supervision for Volumetric CT Super-Resolution](https://arxiv.org/abs/2611.15514)

## Reconstruct the example

First install a PyTorch build matching your CPU or GPU, then install the inference dependencies and run from the repository root:

```bash
python -m pip install -r requirements.txt
python predict.py --input examples/femur_lr.tif --output femur_pin_x4.tif
```

The first run automatically downloads `pin_vodasure_x4_v1.pt` (62.0 MB) from Hugging Face and caches it locally. For offline use, download the same file from Hugging Face or the [Zenodo archive](https://doi.org/10.5281/zenodo.24755398) and pass `--weights /path/to/pin_vodasure_x4_v1.pt`. Both paths verify the SHA-256 checksum before loading. CUDA is selected when available; pass `--device cpu` for CPU inference.

`examples/femur_lr.tif` is a standalone 16 × 40 × 40 LR crop from the VoDaSuRe `Femur_01` test acquisition (`REG/0`), reconstructed to a 64 × 160 × 160 `float32` OME-TIFF. The preview shows the central axial slice under a shared intensity window; the registered HR panel is for visual comparison only and is not needed for inference. This crop is only for quickstart inference—benchmark scoring in [docs/evaluation.md](docs/evaluation.md) runs on full registered VoDaSuRe volumes. [Crop coordinates and data credit](examples/README.md)

![Trilinear LR, PIN and registered HR on the central axial slice](examples/femur_preview.png)

## Reconstruct your own volume

Supply a single-channel 3D TIFF stack in ZYX order or a 3D Zarr array. Omit `--key` when opening a Zarr array directly; pass `--key` for a Zarr group (such as `REG/0` in VoDaSuRe or `0` in PIN's Zarr output):

```bash
# 3D TIFF
python predict.py --input sample.tif --output sample_pin_x4.tif

# OME-Zarr group
python predict.py --input sample.zarr --key REG/0 --output sample_pin_x4.zarr
```

PIN automatically divides `uint16` inputs by 65,535. Floating-point inputs must already be finite and in `[0, 1]`. Map scanner-specific units to `[0, 1]` before inference and retain the mapping if you need to restore those units. Outputs are `float32` by default (`.tif`/`.tiff` OME-TIFF or `.zarr` containing array `0`), and `predict.py` does not overwrite an existing output path. Pass `--dtype uint16` to clip to `[0, 1]`, multiply by 65,535, and round to `uint16`. When physical spacing is present, output spacing along each axis is divided by 4 with aligned voxel edges (first voxel center offset by −3/8 of the input spacing); unitless inputs remain a voxel grid.

The paper preset uses `--tile 96 --overlap 8 --chunk 65536` (with halo 2 and Hann blending). For memory planning, the two `float32` CPU accumulation buffers alone require 8 GiB for a 256³ LR input and 52.73 GiB for a 480³ LR input; the input, temporary tensors, normalization, and output require additional memory. Try a representative crop first. Lower `--chunk` to reduce GPU query memory, or pass `--overlap 0` to drop the second CPU buffer (note that disabling overlap blending or changing `--tile` alters tile boundary context and can change boundary predictions).

## Python

```python
import torch
from predict import load_pin
from pin.tiling import query_full_volume_tiled
from pin.volume_io import normalized, read_volume

lr, _ = read_volume("examples/femur_lr.tif")
x = torch.from_numpy(normalized(lr[:]))[None, None]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_pin(device)  # or load_pin(device, weights="/path/to/pin_vodasure_x4_v1.pt")
with torch.inference_mode():
    sr = query_full_volume_tiled(
        model,
        x,
        *(4 * n for n in x.shape[-3:]),
        device=device,
        out_device=torch.device("cpu"),
        tile_lr=96,
        tile_overlap=8,
        tile_halo=2,
        tile_blend="hann",
        chunk_size=65536,
    )
```

## Training and comparison

- [Train PIN on VoDaSuRe or registered pairs from a new domain](docs/training.md) (full V3.1 reproduction uses `pin_training_assets_v1.zip` from the [Zenodo archive](https://doi.org/10.5281/zenodo.24755398))
- [Score an SR volume and compare against the paper](docs/evaluation.md) (benchmark definitions and Table 1 reference files are already included in `protocol/`)
- [Model card and inference weights on Hugging Face](https://huggingface.co/FengShaner/PIN)

PIN code is licensed under `AGPL-3.0-only`. Author model weights use `CC BY-NC-SA 4.0`. The VoDaSuRe Femur example and preview are provided under `CC BY 4.0`. Third-party components are credited in [NOTICES.md](NOTICES.md). See [CITATION.cff](CITATION.cff) to cite PIN.
