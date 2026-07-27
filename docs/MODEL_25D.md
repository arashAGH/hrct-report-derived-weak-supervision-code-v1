# Final 2.5D configuration

- HU triplets `[z-1, z, z+1]`.
- 384x384 spatial resolution.
- Fully trainable EfficientNet-B3 encoder.
- Gated Attention-MIL scan aggregation.
- 17 active outputs; 10 Masked BCE + 7 nnPU.
- Validation macro balanced accuracy over four supported targets for checkpoint selection.
