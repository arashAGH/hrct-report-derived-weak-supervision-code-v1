# Reproducibility map

1. `scripts/data_preparation/`: inventory, pairing, de-identification and HU-preserving preprocessing.
2. `scripts/weak_labels/`: canonical report manifest, schema and weak-label v6 generation/audits.
3. `scripts/training_manifest/`: 17-active supervision and 2.5D triplet manifests.
4. `scripts/modeling_25d/`: corrected 2.5D protocol and training.
5. `scripts/modeling_3d/`: final five-subvolume 3D production components and runtime guards.
6. `scripts/evaluation/`: label-blind inference and separately locked evaluation.
7. `scripts/analysis/`: paired model comparison, bootstrap/McNemar reporting and manuscript tables.

The transformed scripts preserve scientific constants and relative phase contracts while replacing local absolute paths with environment-driven roots. Their original and transformed SHA256 values are recorded in `provenance/source_map.csv`.

## Resolution-matched 256 × 256 benchmark

The additional 2.5D configuration was developed using Train and Validation only.
Its internal-Test predictions were generated once and cryptographically locked
before the canonical Test supervision was read. Label-based evaluation was then
performed in a separate stage with no retraining, no inference rerun, and no
Test threshold search.

Public-safe protocol copies are provided at:

- `scripts/modeling_25d/resolution_matched_256_models_v1_2.py`
- `scripts/modeling_25d/resolution_matched_256_trainer_v1_4.py`
- `scripts/evaluation/25d/phase6b_resolution_matched_256_locked_test_inference_v1.sh`
- `scripts/analysis/phase6c_resolution_matched_256_vs_3d_256_test_comparison_v1_1.sh`

Set the environment variables documented in the script headers to local
workspace paths before use. Private study-level predictions and labels are not
distributed in this code repository.

Aggregate locked results are recorded in
`results/resolution_matched_256_benchmark_v1_1.json`.
