# Training

The benchmark uses registered LR–HR pairs, synthetic supervision and the two physical anchors. The full V3.1 recipe adds a bounded correction and a validation panel. The released encoder and decoder are shared by inference and training.

## Prepare the benchmark

Use Linux with CUDA and a PyTorch / torchvision pair built for the same CUDA runtime. Install `python -m pip install -r requirements-train.txt`. Zenodo archive: pending release. Obtain the official VoDaSuRe OME-Zarr stores. When the archive becomes available, extract `pin_training_assets_v1.zip` from the companion Zenodo archive in the repository root. This creates `assets/d_frozen_vodasure_v1.pt`, `assets/structural_diagnostic_v1.pt` and `assets/sentinel_crops.json`. Run from the repository root.

```bash
python prepare_split.py --source /path/to/VoDaSuRe/ome --root datasets/VoDaSuRe
export PIN_SPLIT_MANIFEST="$PWD/protocol/splits.json"
export PIN_CACHE_DIR="$PWD/runs/cache"
torchrun --standalone --nproc-per-node=2 training/train.py --config configs/train_full.yaml
```

The preparation script links stores into three directories without moving source data. Of the 14 official training volumes, Femur_74_80kV is held out for validation. The manifest names 13 training, 1 validation and 10 test acquisitions. Each store contains `REG/0` and `HR/0` in ZYX order, with matching voxel-edge field of view and 4× spacing ratio. Use uint16 VoDaSuRe-format stores for training. Place the cache on a writable volume with enough space.

The release starts SR training from scratch. The V3.1 coefficients are c_HR = 2.364342842 and c_LR = 0.8824529122. The training configuration retains the frozen structural and spectral normalization, the energy band scales and s_sf = 2.478597640991211. The 8 sentinel crops are read from the validation set. For single-GPU execution make a copy of the YAML, set `train.ddp: false` and run `python training/train.py --config PATH`. An optimizer update and panel check exercise the implementation. The paper checkpoint is the result of 60 epochs.

[Official VoDaSuRe stores](https://huggingface.co/datasets/AugustHoeg/VoDaSuRe/tree/ca6dad9fc47830e75d01aec1f8a24a565e47091a)

## Train on registered pairs from another domain

1. Arrange paired volumes as above. Define disjoint train, val and test lists in a JSON manifest using the schema in `protocol/splits.json`. Store one folder per acquisition. Set `PIN_SPLIT_MANIFEST` to this manifest and `data.root` in each YAML to your prepared root.
2. Run `python training/train.py --config configs/train_stage_a.yaml` for single-GPU Stage A (one pair per update). For one pair per GPU on two GPUs, set `train.ddp: true` and `train.batch_size: 2` and launch with `torchrun --standalone --nproc-per-node=2`. The paper used a global batch of four across two GPUs. Use the resulting Stage A checkpoint as the frozen degradation operator in `measurement.degradation.ckpt` of a copy of `configs/train_core.yaml`.
3. Choose representative SR states from your training process. Estimate the reciprocal median parameter-gradient norm for each **unweighted** anchor. The utility samples informative crops only from your training split and records the positions, replay seeds, parameter-state identifiers, forward-operator digest and raw norms. Use the pure Stage B export `sr_last.pt` or `sr_best.pt`. Repeat `--state` to include multiple states. Each median uses positive finite norms and reports its support. Invalid affine fits are excluded from the LR median. You may choose `--state random` for a seeded initialization. Smaller crops or different SR states define a different calibration.
4. Copy the two resulting coefficients into `measurement.pair_conditioned_measurement_dual_anchor.c_HR` and `c_LR` in your core YAML. Train using that configuration. The core configuration disables the correction, structural diagnostic, copy thresholds and validation sentinel. Evaluate on held-out data from your acquisition process.

```bash
python training/calibrate.py --root datasets/my_ct --manifest my_splits.json \
  --degradation runs/stage_a/ckpt_best.pt --state my_sr_state.pt \
  --crops 2 --side 32 --out my_anchor_calibration.json
```

The paper's locked calibration used four SR states × 13 training volumes × two crops. The new-domain utility defines an explicit float32, training-only sampling recipe. Its outputs depend on the selected states, crop geometry, scanner intensities and fitted operator.

Use a separate `PIN_CACHE_DIR` for each independent dataset. The calibration example uses 32³ LR crops, while `configs/train_core.yaml` uses 48³ LR crops and requires at least 48 voxels on every LR axis unless you reduce `data.lr_patch` and the corresponding `data.hr_patch` together.

A single-GPU core run uses `train.ddp: false`. Launch it with `python training/train.py --config PATH_TO_CORE_YAML`. To reconstruct the example with its exported weights:

```bash
python predict.py --input examples/femur_lr.tif --custom-weights runs/dual_anchor_core/sr_last.pt --output femur_custom.tif
```
