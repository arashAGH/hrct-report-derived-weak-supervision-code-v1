# Final 2.5D configuration

- HU triplets `[z-1, z, z+1]`.
- 384x384 spatial resolution.
- Fully trainable EfficientNet-B3 encoder.
- Gated Attention-MIL scan aggregation.
- 17 active outputs; 10 Masked BCE + 7 nnPU.
- Validation macro balanced accuracy over four supported targets for checkpoint selection.

## Resolution-matched 256 × 256 configuration

A second three-slice EfficientNet-B3 gated-attention MIL configuration was
trained at 256 × 256 for the resolution-matched benchmark. It preserves the
17-output supervision contract and fixed patient-disjoint partitions used by
the study. The selected checkpoint was determined from validation data only.

The locked 301-study internal-test result for this configuration was:

- Primary mean balanced accuracy: 0.869898
- Four-target macro balanced accuracy: 0.866412
- Four-target macro AUROC: 0.934332
- Four-target macro AUPRC: 0.929060

See `docs/RESOLUTION_MATCHED_BENCHMARK.md`.
