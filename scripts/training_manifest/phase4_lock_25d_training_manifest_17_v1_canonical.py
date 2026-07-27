#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import shutil
import stat
import tempfile


PHASE4 = Path(
    str(phase4_root())
)

TRIPLET_ROOT = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
)

SOURCE_ROOT = (
    TRIPLET_ROOT
    / "final_v1"
)

SCRIPTS_ROOT = (
    TRIPLET_ROOT
    / "scripts"
)

AUDIT_ROOT = (
    TRIPLET_ROOT
    / "audits"
    / "official_triplet_manifest_v1"
)

RELEASES_ROOT = (
    TRIPLET_ROOT
    / "releases"
)

RELEASE_ROOT = (
    RELEASES_ROOT
    / "phase4_25d_training_manifest_17_v1_canonical"
)

CURRENT_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_25D_TRAINING_MANIFEST_17.json"
)

VALIDATION_PATH = (
    SOURCE_ROOT
    / "phase4_25d_training_manifest_validation_v1.json"
)

OUTPUT_CHECKSUMS_PATH = (
    SOURCE_ROOT
    / "phase4_25d_training_manifest_sha256_v1.csv"
)

SOURCE_POINTER = (
    SOURCE_ROOT
    / "CURRENT_25D_TRAINING_MANIFEST_17.json"
)

SUPERVISION_RELEASE_ROOT = (
    PHASE4
    / "04_training_manifest"
    / "releases"
    / "training_supervision_17_v2_canonical"
)

SUPERVISION_POINTER = (
    PHASE4
    / "04_training_manifest"
    / "releases"
    / "CURRENT_CANONICAL_TRAINING_SUPERVISION.json"
)

SUPERVISION_LOCK = (
    SUPERVISION_RELEASE_ROOT
    / "LOCK_MANIFEST.json"
)

SUPERVISION_POLICY = (
    SUPERVISION_RELEASE_ROOT
    / "supervision_v2"
    / "phase4_training_supervision_policy_v2.csv"
)

SUPERVISION_VALIDATION = (
    SUPERVISION_RELEASE_ROOT
    / "supervision_v2"
    / "phase4_training_supervision_validation_v2.json"
)

SUPERVISION_INPUTS = (
    SUPERVISION_RELEASE_ROOT
    / "CANONICAL_TRAINING_INPUTS.json"
)

OFFICIAL_VALID_TRIPLETS = (
    PHASE4
    / "02_trainready_dataset"
    / "manifests"
    / "phase4_image_valid_triplets_v1.csv"
)

OFFICIAL_AUDIT_SUMMARY = (
    AUDIT_ROOT
    / "official_triplet_manifest_audit_summary_v1.json"
)


EXPECTED_COUNTS = {
    "cases": 1992,
    "targets": 17,
    "valid_triplets": 73756,
    "invalid_triplets_excluded": 16,
    "duplicate_triplets": 0,
    "index_order_issues": 0,
    "missing_volume_paths": 0,
    "volume_header_issues": 0,
    "triplet_bounds_issues": 0,
    "depth_mismatches": 0,
}

EXPECTED_SPLITS = {
    "train": {
        "cases": 1393,
        "valid_triplets": 51646,
    },
    "val": {
        "cases": 298,
        "valid_triplets": 11031,
    },
    "test": {
        "cases": 301,
        "valid_triplets": 11079,
    },
}

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]


ARTIFACTS = [
    (
        SOURCE_ROOT
        / "phase4_25d_valid_triplets_v1.csv",
        Path(
            "manifest/"
            "phase4_25d_valid_triplets_v1.csv"
        ),
    ),
    (
        SOURCE_ROOT
        / "phase4_25d_case_manifest_17_v1.csv",
        Path(
            "manifest/"
            "phase4_25d_case_manifest_17_v1.csv"
        ),
    ),
    (
        SOURCE_ROOT
        / "phase4_25d_case_manifest_17_v1.jsonl",
        Path(
            "manifest/"
            "phase4_25d_case_manifest_17_v1.jsonl"
        ),
    ),
    (
        SOURCE_ROOT
        / "phase4_25d_case_triplet_summary_v1.csv",
        Path(
            "manifest/"
            "phase4_25d_case_triplet_summary_v1.csv"
        ),
    ),
    (
        SOURCE_ROOT
        / "phase4_25d_split_summary_v1.csv",
        Path(
            "manifest/"
            "phase4_25d_split_summary_v1.csv"
        ),
    ),
    (
        SOURCE_ROOT
        / "phase4_25d_geometry_qc_summary_v1.csv",
        Path(
            "manifest/"
            "phase4_25d_geometry_qc_summary_v1.csv"
        ),
    ),
    (
        VALIDATION_PATH,
        Path(
            "manifest/"
            "phase4_25d_training_manifest_validation_v1.json"
        ),
    ),
    (
        OUTPUT_CHECKSUMS_PATH,
        Path(
            "manifest/"
            "phase4_25d_training_manifest_sha256_v1.csv"
        ),
    ),
    (
        SOURCE_POINTER,
        Path(
            "manifest/"
            "CURRENT_25D_TRAINING_MANIFEST_17.json"
        ),
    ),
    (
        SCRIPTS_ROOT
        / "phase4_build_25d_training_manifest_17_v1.py",
        Path(
            "scripts/"
            "phase4_build_25d_training_manifest_17_v1.py"
        ),
    ),
    (
        SCRIPTS_ROOT
        / "phase4_audit_official_triplet_manifest_v1.py",
        Path(
            "scripts/"
            "phase4_audit_official_triplet_manifest_v1.py"
        ),
    ),
    (
        AUDIT_ROOT
        / "official_triplet_manifest_audit_summary_v1.json",
        Path(
            "audits/official_triplet_manifest_v1/"
            "official_triplet_manifest_audit_summary_v1.json"
        ),
    ),
    (
        AUDIT_ROOT
        / "official_triplet_manifest_audit_report_v1.txt",
        Path(
            "audits/official_triplet_manifest_v1/"
            "official_triplet_manifest_audit_report_v1.txt"
        ),
    ),
    (
        AUDIT_ROOT
        / "official_invalid_triplets_v1.csv",
        Path(
            "audits/official_triplet_manifest_v1/"
            "official_invalid_triplets_v1.csv"
        ),
    ),
    (
        AUDIT_ROOT
        / "official_triplet_split_summary_v1.csv",
        Path(
            "audits/official_triplet_manifest_v1/"
            "official_triplet_split_summary_v1.csv"
        ),
    ),
    (
        AUDIT_ROOT
        / "official_triplet_qc_summary_v1.csv",
        Path(
            "audits/official_triplet_manifest_v1/"
            "official_triplet_qc_summary_v1.csv"
        ),
    ),
    (
        SUPERVISION_POLICY,
        Path(
            "dependencies/training_supervision_v2/"
            "phase4_training_supervision_policy_v2.csv"
        ),
    ),
    (
        SUPERVISION_VALIDATION,
        Path(
            "dependencies/training_supervision_v2/"
            "phase4_training_supervision_validation_v2.json"
        ),
    ),
    (
        SUPERVISION_INPUTS,
        Path(
            "dependencies/training_supervision_v2/"
            "CANONICAL_TRAINING_INPUTS.json"
        ),
    ),
]


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file_object:
        for chunk in iter(
            lambda: file_object.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv_rows(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        return list(
            csv.DictReader(
                file_object
            )
        )


def write_json(path, value):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def verify_output_checksums():
    rows = read_csv_rows(
        OUTPUT_CHECKSUMS_PATH
    )

    issues = []

    for row in rows:
        path = Path(
            row["absolute_path"]
        )

        if not path.exists():
            issues.append(
                f"missing:{path}"
            )
            continue

        actual = sha256_file(
            path
        )

        if actual != row["sha256"]:
            issues.append(
                f"checksum:{path}"
            )

    if issues:
        raise RuntimeError(
            "2.5D output checksum failure: "
            + " | ".join(issues)
        )

    return len(rows)


def verify_validation():
    validation = read_json(
        VALIDATION_PATH
    )

    if validation.get("status") != "PASSED":
        raise RuntimeError(
            "2.5D validation is not PASSED."
        )

    if validation.get("issues"):
        raise RuntimeError(
            "2.5D validation contains issues."
        )

    counts = validation["counts"]

    for key, expected in (
        EXPECTED_COUNTS.items()
    ):
        actual = counts.get(key)

        if actual != expected:
            raise RuntimeError(
                f"Unexpected {key}: "
                f"expected={expected}, actual={actual}"
            )

    split_lookup = {
        row["split"]: row
        for row in validation[
            "split_summary"
        ]
        if row["split"] != "all"
    }

    for split, expected in (
        EXPECTED_SPLITS.items()
    ):
        actual = split_lookup.get(split)

        if actual is None:
            raise RuntimeError(
                f"Missing split summary: {split}"
            )

        if int(
            actual["cases"]
        ) != expected["cases"]:
            raise RuntimeError(
                f"{split} case count changed."
            )

        if int(
            actual["valid_triplets"]
        ) != expected[
            "valid_triplets"
        ]:
            raise RuntimeError(
                f"{split} triplet count changed."
            )

    if validation[
        "primary_targets"
    ] != PRIMARY_TARGETS:
        raise RuntimeError(
            "Primary target order changed."
        )

    if validation[
        "sampling_policy"
    ][
        "invalid_triplets_used"
    ]:
        raise RuntimeError(
            "Invalid triplets are marked as used."
        )

    if validation[
        "sampling_policy"
    ][
        "triplet_duplication_allowed"
    ]:
        raise RuntimeError(
            "Triplet duplication is marked allowed."
        )

    privacy = validation[
        "privacy_and_input_policy"
    ]

    if not privacy[
        "image_input_only"
    ]:
        raise RuntimeError(
            "Manifest is not image-input-only."
        )

    if privacy[
        "report_text_used_as_model_input"
    ]:
        raise RuntimeError(
            "Report text input detected."
        )

    if privacy[
        "report_path_in_outputs"
    ]:
        raise RuntimeError(
            "Report path detected."
        )

    if privacy[
        "dicom_path_in_outputs"
    ]:
        raise RuntimeError(
            "DICOM path detected."
        )

    return validation


def verify_dependencies():
    supervision_pointer = read_json(
        SUPERVISION_POINTER
    )

    if supervision_pointer.get(
        "status"
    ) != "CANONICAL":
        raise RuntimeError(
            "Training supervision is not canonical."
        )

    if Path(
        supervision_pointer[
            "release_root"
        ]
    ) != SUPERVISION_RELEASE_ROOT:
        raise RuntimeError(
            "Supervision release root mismatch."
        )

    actual_lock_hash = sha256_file(
        SUPERVISION_LOCK
    )

    if actual_lock_hash != supervision_pointer[
        "lock_manifest_sha256"
    ]:
        raise RuntimeError(
            "Canonical supervision lock hash mismatch."
        )

    audit = read_json(
        OFFICIAL_AUDIT_SUMMARY
    )

    if audit.get("status") != "PASSED":
        raise RuntimeError(
            "Official triplet audit is not PASSED."
        )

    audit_counts = audit["counts"]

    expected_audit = {
        "cases": 1992,
        "slices": 77756,
        "all_triplets": 73772,
        "valid_triplets": 73756,
        "invalid_triplets": 16,
        "valid_manifest_mismatches": 0,
        "missing_cache_paths": 0,
        "case_consistency_issues": 0,
    }

    for key, expected in (
        expected_audit.items()
    ):
        if audit_counts.get(key) != expected:
            raise RuntimeError(
                f"Official audit changed: {key}"
            )

    if not OFFICIAL_VALID_TRIPLETS.exists():
        raise FileNotFoundError(
            OFFICIAL_VALID_TRIPLETS
        )

    return {
        "canonical_supervision_pointer_sha256": (
            sha256_file(
                SUPERVISION_POINTER
            )
        ),
        "canonical_supervision_lock_sha256": (
            actual_lock_hash
        ),
        "official_triplet_audit_sha256": (
            sha256_file(
                OFFICIAL_AUDIT_SUMMARY
            )
        ),
        "official_valid_triplets_sha256": (
            sha256_file(
                OFFICIAL_VALID_TRIPLETS
            )
        ),
    }


def make_read_only(path):
    for item in path.rglob("*"):
        if item.is_file():
            item.chmod(
                stat.S_IRUSR
                | stat.S_IRGRP
                | stat.S_IROTH
            )

    directories = sorted(
        [
            item
            for item in path.rglob("*")
            if item.is_dir()
        ],
        key=lambda item: len(
            item.parts
        ),
        reverse=True,
    )

    for directory in directories:
        directory.chmod(
            stat.S_IRUSR
            | stat.S_IXUSR
            | stat.S_IRGRP
            | stat.S_IXGRP
            | stat.S_IROTH
            | stat.S_IXOTH
        )

    path.chmod(
        stat.S_IRUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


def main():
    print()
    print("=" * 104)
    print(
        " Phase 4 Canonical 2.5D Training "
        "Manifest 17-Target Lock"
    )
    print("=" * 104)

    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Canonical 2.5D release already exists: "
            f"{RELEASE_ROOT}"
        )

    validation = verify_validation()

    output_checksum_rows = (
        verify_output_checksums()
    )

    dependency_hashes = (
        verify_dependencies()
    )

    RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=".phase4_25d_manifest_",
            dir=str(RELEASES_ROOT),
        )
    )

    try:
        artifact_records = []

        for source, relative_path in ARTIFACTS:
            if not source.exists():
                raise FileNotFoundError(
                    source
                )

            destination = (
                temporary_root
                / relative_path
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            source_hash = sha256_file(
                source
            )

            shutil.copy2(
                source,
                destination,
            )

            destination_hash = sha256_file(
                destination
            )

            if source_hash != destination_hash:
                raise RuntimeError(
                    "Checksum changed during copy: "
                    f"{relative_path}"
                )

            artifact_records.append(
                {
                    "relative_path": (
                        relative_path.as_posix()
                    ),
                    "source_path": str(source),
                    "size_bytes": int(
                        destination.stat().st_size
                    ),
                    "sha256": destination_hash,
                }
            )

        locked_utc = utc_now()

        canonical_inputs = {
            "version": (
                "phase4_25d_training_manifest_17_v1"
            ),
            "release_status": "CANONICAL",
            "locked_utc": locked_utc,
            "release_root": str(
                RELEASE_ROOT
            ),
            "primary_case_training_input": (
                "manifest/"
                "phase4_25d_case_manifest_17_v1.jsonl"
            ),
            "triplet_index": (
                "manifest/"
                "phase4_25d_valid_triplets_v1.csv"
            ),
            "case_manifest_csv": (
                "manifest/"
                "phase4_25d_case_manifest_17_v1.csv"
            ),
            "target_policy": (
                "dependencies/training_supervision_v2/"
                "phase4_training_supervision_policy_v2.csv"
            ),
            "cases": 1992,
            "targets": 17,
            "valid_triplets": 73756,
            "invalid_triplets_excluded": 16,
            "primary_targets": PRIMARY_TARGETS,
            "default_loader_configuration": {
                "requested_windows": 32,
                "selection": (
                    "deterministic_even_selection_"
                    "over_sorted_valid_triplets"
                ),
                "triplet_duplication_allowed": False,
                "variable_bag_handling": (
                    "zero_padding_with_"
                    "bag_attention_mask"
                ),
                "hu_clip_min": -1000,
                "hu_clip_max": 400,
                "normalization": (
                    "clip_then_scale_to_0_1"
                ),
            },
            "privacy_policy": {
                "image_input_only": True,
                "report_text_used_at_training": False,
                "report_text_used_at_inference": False,
                "dicom_path_in_manifest": False,
            },
        }

        write_json(
            temporary_root
            / "CANONICAL_25D_INPUTS.json",
            canonical_inputs,
        )

        lock_manifest = {
            "release_name": (
                "phase4_25d_training_manifest_17_v1_canonical"
            ),
            "version": (
                "phase4_25d_training_manifest_17_v1"
            ),
            "release_status": "CANONICAL",
            "locked_utc": locked_utc,
            "source_root": str(
                SOURCE_ROOT
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "read_only_release": True,
            "overwrite_policy": "forbidden",
            "validation_status": (
                validation["status"]
            ),
            "counts": validation["counts"],
            "split_summary": (
                validation[
                    "split_summary"
                ]
            ),
            "target_order": (
                validation[
                    "target_order"
                ]
            ),
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "sampling_policy": (
                validation[
                    "sampling_policy"
                ]
            ),
            "dependency_hashes": (
                dependency_hashes
            ),
            "output_checksum_rows_verified": (
                output_checksum_rows
            ),
            "artifact_count": int(
                len(artifact_records)
            ),
            "artifacts": artifact_records,
        }

        write_json(
            temporary_root
            / "LOCK_MANIFEST.json",
            lock_manifest,
        )

        readme = f"""================================================================================
CANONICAL PHASE 4 2.5D TRAINING MANIFEST
================================================================================

Version:
phase4_25d_training_manifest_17_v1

Locked UTC:
{locked_utc}

Cases:
1992

Targets:
17

Official valid triplets:
73756

Official invalid triplets excluded:
16

Primary targets:
- ground_glass_opacity
- reticulation_or_fibrosis

Sampling:
- All candidates come from the official geometry-valid triplet manifest.
- Triplet duplication is forbidden.
- k = min(requested_windows, valid_triplet_count).
- Selection is deterministic and evenly distributed.
- Variable bag lengths must be padded with a bag attention mask.

Input:
- HU-preserving HRCT images only.
- No report text or DICOM path is included as model input.

This release is checksum-verified and read-only.
"""

        (
            temporary_root
            / "README_LOCK.txt"
        ).write_text(
            readme,
            encoding="utf-8",
        )

        checksum_lines = []

        for path in sorted(
            (
                item
                for item
                in temporary_root.rglob("*")
                if item.is_file()
            ),
            key=lambda item: (
                item.relative_to(
                    temporary_root
                ).as_posix()
            ),
        ):
            relative_path = path.relative_to(
                temporary_root
            )

            checksum_lines.append(
                f"{sha256_file(path)}  "
                f"{relative_path.as_posix()}"
            )

        (
            temporary_root
            / "SHA256SUMS.txt"
        ).write_text(
            "\n".join(
                checksum_lines
            )
            + "\n",
            encoding="utf-8",
        )

        os.rename(
            temporary_root,
            RELEASE_ROOT,
        )

        make_read_only(
            RELEASE_ROOT
        )

        pointer = {
            "version": (
                "phase4_25d_training_manifest_17_v1"
            ),
            "release_name": (
                "phase4_25d_training_manifest_17_v1_canonical"
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "lock_manifest": str(
                RELEASE_ROOT
                / "LOCK_MANIFEST.json"
            ),
            "lock_manifest_sha256": (
                sha256_file(
                    RELEASE_ROOT
                    / "LOCK_MANIFEST.json"
                )
            ),
            "primary_case_training_input": str(
                RELEASE_ROOT
                / "manifest"
                / "phase4_25d_case_manifest_17_v1.jsonl"
            ),
            "triplet_index": str(
                RELEASE_ROOT
                / "manifest"
                / "phase4_25d_valid_triplets_v1.csv"
            ),
            "target_policy": str(
                RELEASE_ROOT
                / "dependencies"
                / "training_supervision_v2"
                / "phase4_training_supervision_policy_v2.csv"
            ),
            "status": "CANONICAL",
            "locked_utc": locked_utc,
        }

        write_json(
            CURRENT_POINTER,
            pointer,
        )

    except Exception:
        if temporary_root.exists():
            shutil.rmtree(
                temporary_root,
                ignore_errors=True,
            )

        raise

    print()
    print("=" * 104)
    print(" Canonical 2.5D Manifest Summary")
    print("=" * 104)
    print(
        "Status                       : CANONICAL"
    )
    print(
        "Cases                        : 1992"
    )
    print(
        "Targets                      : 17"
    )
    print(
        "Official valid triplets      : 73756"
    )
    print(
        "Official invalid excluded    : 16"
    )
    print(
        f"Output checksum rows verified: "
        f"{output_checksum_rows}"
    )
    print(
        f"Artifacts copied             : "
        f"{len(artifact_records)}"
    )
    print(
        "Release permissions          : read-only"
    )
    print(
        f"Release root                 : "
        f"{RELEASE_ROOT}"
    )
    print(
        f"Pointer                      : "
        f"{CURRENT_POINTER}"
    )
    print("=" * 104)


if __name__ == "__main__":
    main()
