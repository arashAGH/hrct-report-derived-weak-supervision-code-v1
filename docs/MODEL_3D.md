# Final 3D configuration

- MedicalNet-compatible 3D ResNet-18 encoder.
- Five overlapping 16-slice subvolumes: `[0:16]`, `[12:28]`, `[24:40]`, `[36:52]`, `[48:64]`.
- Label-wise gated attention for scan-level aggregation.
- 17 active outputs; 10 Masked BCE + 7 nnPU.
- Pretrained weights are not redistributed in this repository.
