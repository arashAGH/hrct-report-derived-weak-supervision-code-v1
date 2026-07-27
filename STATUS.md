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
- Repository remains pre-Git and private-release ready.

## Before changing GitHub visibility to public

1. Submit the manuscript.
2. Confirm the final public GitHub owner and repository URL.
3. Add the final repository URL to `README.md`, `CITATION.cff`, and
   `pyproject.toml`.
4. Add the manuscript citation and dataset DOI when available.
5. Confirm the final software-author list.
6. Re-run the release safety and runtime audits.
7. Create the public `v1.0.0` tag and archived release.
