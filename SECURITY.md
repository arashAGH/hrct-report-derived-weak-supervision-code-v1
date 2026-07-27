# Security and privacy

Never commit patient data, DICOM files, radiology reports, private mappings,
raw annotations, model checkpoints, predictions, credentials, tokens, or local
`.env` files.

A private GitHub repository is not a substitute for data minimization or
de-identification. Only the audited code-release tree may be committed.

Before each push or release:

```bash
python tests/test_repository_safety.py
python tests/test_label_contract.py
git status --short
```

If sensitive content has ever been committed, deleting it from the working tree
is insufficient; it must also be removed from Git history before any public
release.
