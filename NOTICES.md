# Component and data credits

## PIN source

Original code by the PIN authors is licensed under [AGPL-3.0-only](LICENSE). The 3D encoder follows Zhang et al., *Residual Dense Network for Image Super-Resolution*. [RDN](https://github.com/yulunzhang/RDN)

## Adapted source distributed with PIN

- [Inference coordinates](pin/coords.py), [training coordinates](training/data/coords.py), and the [implicit decoder](pin/liif.py) adapt coordinate construction and local-ensemble decoding from Chen, Liu, and Wang's LIIF. The PIN authors extended these operations to 3D voxel queries and an eight-corner local ensemble. Copyright (c) 2020, Yinbo Chen. [LIIF source](https://github.com/yinboc/liif) · [BSD-3-Clause license](THIRD_PARTY_LICENSES/LIIF-BSD-3-Clause.txt)
- The [surface metric adapter](eval_object/surface.py) adapts border distance transforms and surfel area calculations from DeepMind's surface-distance library. The PIN authors added halo and core filtering for region-of-interest evaluation. Copyright 2018 Google Inc. All Rights Reserved. [Upstream implementation](https://github.com/google-deepmind/surface-distance/blob/master/surface_distance/metrics.py) · [Apache-2.0 license](THIRD_PARTY_LICENSES/surface-distance-Apache-2.0.txt)

## External runtime dependencies

Surface evaluation also uses lookup tables and metric functions from surface-distance. The perceptual metric uses Zhang et al.'s LPIPS implementation and its pretrained AlexNet trunk. Optional trabecular thickness evaluation uses Fiji and BoneJ. Each dependency and its pretrained assets are distributed under the upstream terms. [surface-distance](https://github.com/google-deepmind/surface-distance) · [LPIPS](https://github.com/richzhang/PerceptualSimilarity) · [Fiji](https://fiji.sc/) · [BoneJ](https://bonej.org/)

## VoDaSuRe example and preview

The Femur crop and preview derive from Høeg et al., *VoDaSuRe: A Large-Scale Dataset Revealing Domain Shift in Volumetric Super-Resolution* (CVPR 2026), and are distributed under CC BY 4.0. The sample notes give the full attribution, source revision, and modifications. [Sample provenance](examples/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
