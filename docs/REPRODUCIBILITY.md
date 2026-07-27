# Reproducibility map

1. `scripts/data_preparation/`: inventory, pairing, de-identification and HU-preserving preprocessing.
2. `scripts/weak_labels/`: canonical report manifest, schema and weak-label v6 generation/audits.
3. `scripts/training_manifest/`: 17-active supervision and 2.5D triplet manifests.
4. `scripts/modeling_25d/`: corrected 2.5D protocol and training.
5. `scripts/modeling_3d/`: final five-subvolume 3D production components and runtime guards.
6. `scripts/evaluation/`: label-blind inference and separately locked evaluation.
7. `scripts/analysis/`: paired model comparison, bootstrap/McNemar reporting and manuscript tables.

The transformed scripts preserve scientific constants and relative phase contracts while replacing local absolute paths with environment-driven roots. Their original and transformed SHA256 values are recorded in `provenance/source_map.csv`.
