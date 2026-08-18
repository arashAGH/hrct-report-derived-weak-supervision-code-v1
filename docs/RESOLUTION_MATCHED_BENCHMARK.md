# Resolution-matched 2.5D–3D benchmark

## Purpose

The original 2.5D study configuration used 384 × 384 in-plane inputs, whereas
the MedicalNet 3D configuration used 256 × 256 in-plane inputs. To test whether
the observed configuration-level difference could be explained by this
resolution mismatch, an additional three-slice 2.5D configuration was trained
and evaluated at 256 × 256.

This analysis matches in-plane resolution. It does not equate backbone
architecture, pretraining source, or volumetric representation, and therefore
should not be interpreted as an experiment that isolates dimensionality alone.

## Locked design

- 2.5D: three adjacent axial HU slices, EfficientNet-B3, gated-attention MIL
- 2.5D in-plane resolution: 256 × 256
- 3D: MedicalNet-pretrained ResNet-18 with five overlapping 16-slice subvolumes
- 3D in-plane resolution: 256 × 256
- Fixed patient-disjoint partitions
- Internal Test: 301 examinations
- Validation-derived thresholds
- Test predictions locked before label-based evaluation
- 2,000 paired examination-level bootstrap replicates
- Exact McNemar tests with Holm adjustment across four confirmatory targets

## Locked internal-test results

| Metric | 2.5D, 256 × 256 | 3D, 256 × 256 |
|---|---:|---:|
| Primary mean balanced accuracy | 0.869898 | 0.606831 |
| Four-target macro balanced accuracy | 0.866412 | 0.603439 |
| Four-target macro AUROC | 0.934332 | 0.647668 |
| Four-target macro AUPRC | 0.929060 | 0.576429 |

The paired primary balanced-accuracy difference was 0.263067 with a 95% paired
bootstrap confidence interval from 0.201156 to 0.327287. The four-target macro
balanced-accuracy difference was 0.262973 with a 95% paired bootstrap confidence
interval from 0.191360 to 0.332688. All four confirmatory target-level McNemar
comparisons remained significant after Holm adjustment.

These findings show that the large observed performance difference persisted
after matching in-plane resolution. They do not establish an inherent advantage
of 2.5D modeling over all 3D modeling approaches.

## Public-release boundary

This repository contains code, configuration examples, documentation, and
aggregate benchmark results only. It does not contain patient-level labels,
internal-test predictions, checkpoints, source DICOM files, radiology reports,
or private linkage material.

<!-- CANONICAL_384_CONTEXT_BEGIN -->

## Canonical 384 × 384 context

The canonical three-slice 2.5D configuration used 384 × 384 inputs and achieved a primary mean balanced accuracy of 0.871994, a four-target macro balanced accuracy of 0.872000, a four-target macro AUROC of 0.939136, and a four-target macro AUPRC of 0.931260 on the locked internal test set.

| Metric | Canonical 2.5D, 384 × 384 | Resolution-matched 2.5D, 256 × 256 | 3D, 256 × 256 |
|---|---:|---:|---:|
| Primary mean balanced accuracy | 0.871994 | 0.869898 | 0.606831 |
| Four-target macro balanced accuracy | 0.872000 | 0.866412 | 0.603439 |
| Four-target macro AUROC | 0.939136 | 0.934332 | 0.647668 |
| Four-target macro AUPRC | 0.931260 | 0.929060 | 0.576429 |

The canonical 384 × 384 values are provided for context only. The formal resolution-matched sensitivity analysis compares the 256 × 256 2.5D configuration with the 256 × 256 3D configuration. For this matched-resolution comparison, the paired primary mean balanced-accuracy difference was 0.263067 with a 95% paired bootstrap confidence interval of 0.201156 to 0.327287, and the paired four-target macro balanced-accuracy difference was 0.262973 with a 95% paired bootstrap confidence interval of 0.191360 to 0.332688. McNemar comparisons for all four prespecified confirmatory targets remained significant after Holm adjustment.

The close performance of the 384 × 384 and 256 × 256 2.5D configurations indicates that the large configuration-level difference relative to the selected 3D benchmark persists after matching in-plane resolution. The comparison does not equate backbone architecture, pretraining source, or volumetric representation and therefore does not establish an inherent advantage of 2.5D over 3D modeling.

<!-- CANONICAL_384_CONTEXT_END -->
