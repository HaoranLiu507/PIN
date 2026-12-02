# Femur crop

The example comes from the VoDaSuRe test acquisition `Femur_01_80kV_ome.zarr`, registered LR array `REG/0`. Zero-based ZYX origin is (184, 140, 172), inclusive. Shape is (16, 40, 40). The crop is centered on the benchmark’s trabecular-thickness ROI (`th_01`). The TIFF preserves the original uint16 values (0–58025). PIN divides them by 65535. The output shape is (64, 160, 160).

The preview uses output plane z = 32 and the same [0,1] grayscale window for trilinear LR, PIN and registered HR. The registered HR crop begins at (736, 560, 688). The PIN panel was reconstructed from this isolated LR block. Its boundary context differs from whole-volume reconstruction.

**Data attribution.** August Leander Høeg, Sophia Wiinberg Bardenfleth, Hans Martin Kjer, Tim Bjørn Dyrby, Vedrana Andersen Dahl and Anders Bjorholm Dahl, *VoDaSuRe: A Large-Scale Dataset Revealing Domain Shift in Volumetric Super-Resolution*, CVPR 2026. Changes for this release comprise cropping, TIFF export, SR inference, interpolation and a labeled axial comparison. The example and comparison are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Data at revision ca6dad9](https://huggingface.co/datasets/AugustHoeg/VoDaSuRe/tree/ca6dad9fc47830e75d01aec1f8a24a565e47091a)
