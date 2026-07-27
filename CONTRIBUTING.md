# Contributing

This repository preserves a locked research pipeline. Changes that alter the
scientific data contract, label policy, split definitions, model architecture,
loss assignment, checkpoint selection, or statistical analysis must be proposed
in a separate branch and documented explicitly.

Before submitting a change:

```bash
python tests/test_label_contract.py
python tests/test_paths.py
python tests/test_repository_safety.py
```

Do not include patient data, reports, DICOM files, private mappings, model
weights, predictions, credentials, or local absolute paths.
