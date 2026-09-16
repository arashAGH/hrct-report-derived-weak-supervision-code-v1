# External Validation Reproducibility

This repository includes the code required to reproduce the preprocessing, series selection, triplet manifest generation, and report-derived weak-label construction workflow used for the external validation cohort.

## Data availability

External validation images, reports, patient identifiers, and private metadata are not redistributed in this repository.

Users must provide their locally approved external validation dataset through environment variables before running the corresponding scripts.

## EV1 standardized cohort

The standardized external validation release contains:

- 411 analytic units
- 410 source cases
- 17 structured prediction targets

The external validation label ontology follows the same active 17-target contract used by the main study dataset.

## Included reproducibility scripts

### Image preparation

- `scripts/data_preparation/phase4_build_external_ev1_hu384_v1.py`

Builds HU-preserving 384-resolution image representations from locally available external validation DICOM data.

- `scripts/data_preparation/phase4_build_external_ev1_triplet_manifest_v1.py`

Creates the three-slice 2.5D inference manifest.

### Quality control

- `scripts/qc/phase4_external_ev1_selection_validation_v1.py`

- `scripts/qc/phase4_external_ev1_series_selection_audit_v1.py`

Validate external series selection and dataset consistency.

### Weak supervision

- `scripts/weak_labels/ev1_build_standardized_weak_labels_v1.py`

Builds the standardized EV1 weak-label release artifact from the validated report-derived label source.

## Separation of images and reports

Reports are used only for structured supervision and evaluation label construction.

Raw report text is not provided to image models during training, validation, testing, or inference.

## Reproducibility contract

The released scripts preserve:

- fixed 17-target ontology
- analytic unit alignment
- source-case alignment
- image-only inference separation
- environment-based local data paths
