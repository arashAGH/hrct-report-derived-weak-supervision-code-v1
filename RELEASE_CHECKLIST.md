# Private-to-public release checklist

## Private repository creation

- Create an empty **private** GitHub repository.
- Do not pre-create a README, license, or `.gitignore` on GitHub.
- Initialize Git only inside the audited release-candidate directory.
- Verify `git status --short` before the first commit.
- Push the `main` branch to the private remote.
- Do not upload dataset files, reports, DICOM images, checkpoints, or ZIP
  archives.

## Before manuscript submission

- Keep repository visibility private.
- Record the private commit SHA used for the submitted manuscript.
- Keep the code-availability statement factually accurate.

## After manuscript submission

- Re-run the safety and runtime audits.
- Add the final public GitHub URL.
- Add dataset DOI and manuscript citation when available.
- Confirm author metadata.
- Change repository visibility to public.
- Create and push the `v1.0.0` tag.
- Archive the public release and record its DOI if an archival service is used.
