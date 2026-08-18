# Private release-candidate status

## Completed

- Software release authorization confirmed.
- 87 canonical/supporting project sources selected from SHA256-verified files.
- Private-source, failed, retired, and third-party source snapshots excluded.
- User-specific absolute paths removed.
- Project-specific pseudonymous case keys replaced with synthetic fixtures.
- Python and shell syntax validated.
- Secret, privacy-literal, path-portability, and conversational-text scans passed.
- Package wheel build and isolated temporary installation passed.
- Public package imports passed.
- Label contract, path behavior, and repository-safety tests passed.
- Example configuration parsing passed.
- Internal Python source references resolved.
- Two MedicalNet `resnet.py` references explicitly recorded as external.
- All detected CLI `--help` checks passed.
- Apache License 2.0 applied.
- Git repository initialized; the locked v1.0.0-rc2 baseline is preserved on `main` and the resolution-matched 256 update is developed on a dedicated branch.

## Before changing GitHub visibility to public

1. Submit the manuscript.
2. Confirm the final public GitHub owner and repository URL.
3. Add the final repository URL to `README.md`, `CITATION.cff`, and
   `pyproject.toml`.
4. Add the manuscript citation and dataset DOI when available.
5. Confirm the final software-author list.
6. Re-run the release safety and runtime audits.
7. Create the public `v1.0.0` tag and archived release.


## Resolution-matched 256 update

- Three-slice 2.5D EfficientNet-B3 configuration trained at 256 × 256.
- Test inference completed once on the locked 301-study internal partition.
- Predictions were cryptographically locked before Test supervision was parsed.
- Resolution-matched 2.5D–3D paired evaluation completed.
- Four-target macro balanced accuracy: 0.866412 versus 0.603439.
- Four-target macro AUROC: 0.934332 versus 0.647668.
- Four-target macro AUPRC: 0.929060 versus 0.576429.
- Paired four-target macro balanced-accuracy difference: 0.262973.
- 95% paired bootstrap confidence interval: 0.191360 to 0.332688.
- Holm-adjusted McNemar significance retained for all four confirmatory targets.
- No patient-level predictions, labels, checkpoints, or private linkage files are added to this repository.
- The resolution-matched update is merged into `main` and finalized as release candidate `v1.1.0-rc2`.
