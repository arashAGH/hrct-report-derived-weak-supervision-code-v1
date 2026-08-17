# HRCT Report-Derived Weak Supervision

Code for report-derived structured weak supervision and image-only prediction
of HRCT findings using corrected 2.5D and 3D modeling pipelines.

## Repository status

**Private pre-publication release candidate.**

The software release has been authorized and the repository has passed the
locked local build, import, test, configuration, reference, CLI, privacy, and
path-portability audits. The repository is intentionally kept private before
manuscript submission. After submission, the same audited repository can be
made public without replacing its scientific source files.

This repository is licensed under the Apache License 2.0.

## Study contract

- 19-label report schema.
- 17 active model outputs.
- 10 Masked-BCE targets and 7 nnPU targets.
- `traction_bronchiectasis` and `tree_in_bud` excluded because of insufficient
  positive support.
- Reports generate training supervision only; report text is not used at
  validation, test, or inference.
- Final image-only branches:
  - 2.5D EfficientNet-B3 with gated attention multiple-instance learning.
  - MedicalNet-compatible 3D ResNet-18 with five overlapping 16-slice
    subvolumes and label-wise attention.

## Included

- Data inventory, DICOM de-identification, and HU-preserving preprocessing.
- Canonical weak-label v6 construction and audit scripts.
- Canonical 17-output supervision and 2.5D manifest construction.
- Corrected 2.5D training, inference, and evaluation.
- Final 3D training components, MedicalNet compatibility checks, inference,
  and evaluation.
- Paired statistical comparison and manuscript-table generation.
- SHA256 provenance mapping from each transformed public file to its verified
  project source.

## Excluded

- DICOM images, reports, labels, private mappings, and patient identifiers.
- Checkpoints, model weights, predictions, logs, and dataset archives.
- MedicalNet source code and pretrained weights.
- Superseded, failed, retired, and private-source scripts.

## Installation

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e .
```

Set local paths through environment variables or a local configuration file:

```bash
export HRCT_PROJECT_ROOT=/path/to/project_root
export HRCT_ORIGINAL_SOURCE_ROOT=/path/to/original_paired_hrct_and_reports
export HRCT_REPORT_PDF_DIR=/path/to/deidentified_report_pdfs
export HRCT_REPORT_TEXT_DIR=/path/to/output_report_text
```

See `docs/DATA_CONTRACT.md`, `docs/REPRODUCIBILITY.md`, and
`docs/PRIVACY_AND_RELEASE.md` before running the preserved research scripts.

## Verification

```bash
python tests/test_label_contract.py
python tests/test_paths.py
python tests/test_repository_safety.py
```

The locked local runtime audit additionally verifies an isolated wheel build,
temporary installation, package imports, example configurations, internal and
external source references, and CLI `--help` behavior.

## MedicalNet dependency

The final 3D pathway used a MedicalNet-compatible ResNet-18 initialization.
MedicalNet source code and pretrained weights are not redistributed here.
Users must obtain them from the upstream MedicalNet project and comply with its
MIT license and citation requirements. See `THIRD_PARTY_NOTICES.md`.

## Intended use

This repository supports research reproducibility. It is not a medical device
and is not intended for direct clinical diagnosis, treatment, or patient
management.

## Citation

Use `CITATION.cff` and cite the associated manuscript and dataset release after
their final bibliographic records are available.

## License

Copyright 2026 Arash Aghaei.

Licensed under the Apache License, Version 2.0. See `LICENSE`.

<!-- RESOLUTION_MATCHED_256_UPDATE_BEGIN -->

## Resolution-matched 2.5D–3D benchmark

An additional three-slice 2.5D configuration was evaluated at 256 × 256 to
match the in-plane resolution of the selected MedicalNet 3D configuration.
This removes the original 384-versus-256 in-plane resolution mismatch while
retaining the fixed cohort, target definitions, validation-derived thresholds,
and locked internal-test protocol.

| Metric | 2.5D, 256 × 256 | 3D, 256 × 256 |
|---|---:|---:|
| Primary mean balanced accuracy | 0.869898 | 0.606831 |
| Four-target macro balanced accuracy | 0.866412 | 0.603439 |
| Four-target macro AUROC | 0.934332 | 0.647668 |
| Four-target macro AUPRC | 0.929060 | 0.576429 |

The paired four-target macro balanced-accuracy difference was 0.262973 with a
95% paired bootstrap confidence interval from 0.191360 to 0.332688. All four
confirmatory McNemar comparisons remained significant after Holm adjustment.

This is an in-plane resolution-matched comparison of complete configurations,
not an experiment that isolates 2.5D versus 3D dimensionality. Backbone,
pretraining source, and volumetric representation remain different.

See [the benchmark documentation](docs/RESOLUTION_MATCHED_BENCHMARK.md) and the
aggregate locked result in
`results/resolution_matched_256_benchmark_v1_1.json`.

Repository: https://github.com/arashAGH/hrct-report-derived-weak-supervision-code-v1

<!-- RESOLUTION_MATCHED_256_UPDATE_END -->
