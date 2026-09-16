# HRCT Report-Derived Weak Supervision

Code for report-derived structured weak supervision and image-only prediction
of HRCT findings using corrected 2.5D and 3D modeling pipelines.

## Repository status

**Private pre-publication release candidate. Current code release candidate: `v1.1.0-rc3`.**

The repository has passed the locked local build, import, test, configuration, reference, privacy, provenance, and path-portability audits. It is intentionally kept private during the pre-submission stage. Public release can proceed after final release approval without replacing the validated scientific source files.

This repository is licensed under the Apache License 2.0.

## Study contract

- 19-label report schema.
- 17 active model outputs.
- 10 Masked-BCE targets and 7 nnPU targets.
- `traction_bronchiectasis` and `tree_in_bud` excluded because of insufficient positive support.
- Reports are used only to derive structured supervision and evaluation labels; raw report text is never provided to the image models during training, validation, internal testing, or inference.
- Final image-only configurations:
  - Canonical three-slice 2.5D EfficientNet-B3 with gated-attention multiple-instance learning at 384 × 384.
  - Resolution-matched three-slice 2.5D EfficientNet-B3 configuration at 256 × 256.
  - MedicalNet-compatible 3D ResNet-18 at 256 × 256 with five overlapping 16-slice subvolumes and label-wise attention.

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
python -m pytest -q tests/test_resolution_matched_256_contract.py
```

For development and release verification, install the additional test and build dependencies with:

```bash
pip install -r requirements-dev.txt
```

The locked local runtime audit additionally verifies an isolated wheel build, temporary installation, package imports, example configurations, internal and external source references, and CLI `--help` behavior.

## MedicalNet dependency

The final 3D pathway used a MedicalNet-compatible ResNet-18 initialization.
MedicalNet source code and pretrained weights are not redistributed here.
Users must obtain them from the upstream MedicalNet project and comply with its
MIT license and citation requirements. See `THIRD_PARTY_NOTICES.md`.

## Intended use

This repository supports research reproducibility. It is not a medical device
and is not intended for direct clinical diagnosis, treatment, or patient
management.



## External validation reproducibility

The repository includes reproducibility scripts for the external validation workflow.

The external validation cohort is not redistributed with this repository. Images, reports, and private metadata must be provided locally by the user through environment-based paths.

The standardized external validation workflow preserves:

- 411 analytic units from 410 source cases.
- The same 17-target ontology used by the main study dataset.
- Report-derived weak supervision construction separated from image-only inference.
- Local-path based execution without redistribution of private data.

Included components:

- External HU-preserving image preparation.
- Three-slice 2.5D manifest generation.
- External series selection quality control.
- Standardized weak-label release construction.

See `docs/EXTERNAL_VALIDATION.md` for the reproducibility contract and execution details.


## Citation

Use `CITATION.cff` and cite the associated manuscript and dataset release after
their final bibliographic records are available.

## License

Copyright 2026 Arash Aghaei.

Licensed under the Apache License, Version 2.0. See `LICENSE`.

<!-- RESOLUTION_MATCHED_256_UPDATE_BEGIN -->

## Resolution-matched 2.5D–3D benchmark

The canonical three-slice 2.5D configuration used 384 × 384 inputs. To assess whether the previously observed configuration-level performance difference could be explained by unequal in-plane resolution, an additional three-slice 2.5D configuration was evaluated at 256 × 256, matching the in-plane resolution of the selected MedicalNet 3D configuration. The resolution-matched sensitivity analysis used the same fixed cohort and 301-study internal-test partition, with thresholds selected on validation data.

| Metric | Canonical 2.5D, 384 × 384 | Resolution-matched 2.5D, 256 × 256 | 3D, 256 × 256 |
|---|---:|---:|---:|
| Primary mean balanced accuracy | 0.871994 | 0.869898 | 0.606831 |
| Four-target macro balanced accuracy | 0.872000 | 0.866412 | 0.603439 |
| Four-target macro AUROC | 0.939136 | 0.934332 | 0.647668 |
| Four-target macro AUPRC | 0.931260 | 0.929060 | 0.576429 |

The canonical 384 × 384 column is included for context. The formal resolution-matched sensitivity comparison is between the 256 × 256 2.5D and 3D configurations. For that comparison, the paired primary mean balanced-accuracy difference was 0.263067, with a 95% paired bootstrap confidence interval from 0.201156 to 0.327287. The paired four-target macro balanced-accuracy difference was 0.262973, with a 95% paired bootstrap confidence interval from 0.191360 to 0.332688. McNemar comparisons for all four prespecified confirmatory targets remained significant after Holm adjustment.

The similar performance of the canonical 384 × 384 and resolution-matched 256 × 256 2.5D configurations shows that the large observed configuration-level gap relative to the selected 3D benchmark persists after matching in-plane resolution. This comparison does not isolate an inherent advantage of 2.5D over 3D modeling because backbone architecture, pretraining source, and volumetric representation remain different.

See [the benchmark documentation](docs/RESOLUTION_MATCHED_BENCHMARK.md) and the aggregate locked 256 × 256 comparison result in `results/resolution_matched_256_benchmark_v1_1.json`.

Repository: https://github.com/arashAGH/hrct-report-derived-weak-supervision-code-v1
