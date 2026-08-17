# Final 3D configuration

- MedicalNet-compatible 3D ResNet-18 encoder.
- Five overlapping 16-slice subvolumes: `[0:16]`, `[12:28]`, `[24:40]`, `[36:52]`, `[48:64]`.
- Label-wise gated attention for scan-level aggregation.
- 17 active outputs; 10 Masked BCE + 7 nnPU.
- Pretrained weights are not redistributed in this repository.

## Role in the resolution-matched benchmark

The selected MedicalNet-pretrained 3D ResNet-18 configuration uses 256 × 256
in-plane subvolumes. It is therefore compared with the additional 2.5D
256 × 256 configuration to remove the original in-plane resolution mismatch.

The comparison remains configuration-level because backbone, pretraining, and
volumetric representation are different.
