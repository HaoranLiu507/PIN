# Compare an SR volume with PIN

Install `python -m pip install -r requirements-eval.txt`. The default path needs a registered SR/HR pair and a benchmark object ID. It computes the three image measures and the surface and material columns applicable to the object. It also computes the enclosed-pore erasure statistic. The default LPIPS device is CPU. Select CUDA explicitly with `--device cuda`. LPIPS 0.1.4 uses its bundled AlexNet v0.1 calibration weights and torchvision's ImageNet AlexNet trunk. Cache the upstream AlexNet weights before offline use.

The command below scores a prediction on the full registered HR grid of `Femur_01_80kV_ome` (960 × 1440 × 1600). The quickstart file `examples/femur_lr.tif` is a small crop and cannot be used to reproduce the paper scores.

```bash
python score.py --object Femur_01_80kV_ome \
  --sr my_femur_sr.zarr --sr-key 0 \
  --hr /data/VoDaSuRe/ome/test/Femur_01_80kV_ome.zarr --hr-key HR/0 \
  --out femur_scores.json
python aggregate.py femur_scores.json --compare-pin --out comparison.csv
python aggregate.py protocol/reference.json --out paper_reference.csv
```

For a root HR Zarr array, pass `--hr-key=`. For a full comparison, give the aggregator the ten object JSON files. Use `--part structure` or `--part image` for a restricted evaluation. An incomplete dataset is reported with its actual support. On the primary benchmark use the provided object IDs and frozen thresholds. For other paired acquisitions, supply `--protocol my_objects.json` in the same schema, choose HR-space primary ROIs, and omit the three threshold fields to derive them from HR only. Include the ZYX volume shape, profile and a thickness ROI for trabecular bone. A new protocol measures the new dataset. Use ordinary aggregation for custom grids and older score files. Paired PIN comparison requires the frozen grid, ROI coordinates and thresholds. Complete paired ASSD requires common finite values in all 40 core ROIs across all ten evaluation units.

## Reading the columns

- PSNR, Gaussian-window SSIM and AlexNet LPIPS are averaged over axial slices with HR range ≥ 1e−10 and then equally over acquisitions. The SSIM window is 11 with sigma 1.5, population covariance and data range 1. Image scoring streams Zarr slices. TIFF input is materialized in memory. Float predictions at inference supplied the paper's full-volume image scores. Reopening a uint16 export introduces quantization. Use the input dtype, LPIPS device and package versions in each result when comparing numbers. The original full-volume implementation followed the evaluation device, while the supplement describes CPU LPIPS for the ROI route.
- Surface distances and tolerance are in native HR voxels. The relative tolerance factor 1.0 follows the frozen surface protocol. ASSD and HD95 can have different finite support from the overlap measures. `--compare-pin` also computes the two ASSD means on the intersection of finite ROI measurements. Both the automatic halo expansion and the finite-support handling match the surface evaluator used for Table 1.
- Material precision uses SR-solid voxels as its denominator. Unsupported SR solid is shown as a percentage. Absolute volume-fraction error is evaluated across all objects. BV/TV uses the femur, vertebra and compact Ox bone. Only the femur and vertebra contribute to trabecular thickness.
- Thresholds come from HR using fixed histogram bins and percentile clipping. Both volumes use the same threshold. Structure scoring reads the 4 × 192³ primary cores with their halos. Optional thickness uses separate 128³ cores, with the BoneJ convergence checks preserved.
- The pore statistic uses 6-connectivity and a 32-voxel halo. Enclosed HR voids with at least 64 voxels in the expanded region contribute their core volume. A void is erased when no SR void survives anywhere in that HR component. Sum filled and eligible core volume within an acquisition, then average the ratios equally over acquisitions. The PIN reference is 10.41%, with eligible voids in 39 of 40 cores. The separate opposite-face path-loss count in the paper was 39 of 250.

## Optional trabecular thickness

On Linux install BoneJ inside Fiji and configure the launcher (`PIN_BONEJ` records the installation path), then add `--thickness` to `score.py`. The routine uses the BoneJ local thickness maps and the frozen halo-convergence rule. When thickness is omitted the JSON field is null. The Linux installation used for these checks contained ImageJ2 2.18.0, ImageJ1 1.54p99, BoneJ 7.2.2 and Java 21.0.7.

```bash
export PIN_FIJI=/path/to/Fiji/fiji
export PIN_BONEJ=/path/to/BoneJ-update-site
```

The machine-readable reference gives all 12 Table 1 values, object-level finite support and pore counts. [Table 1 and pore reference](../protocol/table1_reference.csv) · [Object definitions](../protocol/objects.json) · [Object-level reference](../protocol/reference.json)
