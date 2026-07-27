# Data contract

The final study used 1,992 paired HRCT studies and de-identified radiology reports with fixed Train/Validation/Test partitions of 1,393/298/301 cases. The repository contains no study data.

Expected image representations include HU-preserving volumes and fixed triplet/subvolume manifests. Reports are used only to derive weak supervision. Case-level report text must not be supplied to validation, test or image-model inference code.

Public dataset packaging must be audited separately for de-identification, provenance, checksums and institutional approval.
