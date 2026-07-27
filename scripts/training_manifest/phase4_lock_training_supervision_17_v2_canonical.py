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

ROOT = (
    PHASE4
    / "04_training_manifest"
)

SUPERVISION_ROOT = (
    ROOT
    / "supervision_v2"
)

RELEASES_ROOT = (
    ROOT
    / "releases"
)

RELEASE_ROOT = (
    RELEASES_ROOT
    / "training_supervision_17_v2_canonical"
)

CURRENT_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_TRAINING_SUPERVISION.json"
)

SUPERVISION_VALIDATION = (
    SUPERVISION_ROOT
    / "phase4_training_supervision_validation_v2.json"
)

SUPERVISION_CHECKSUMS = (
    SUPERVISION_ROOT
    / "phase4_training_supervision_sha256_v2.csv"
)

POLICY_PATH = (
    SUPERVISION_ROOT
    / "phase4_training_supervision_policy_v2.csv"
)

EXPECTED_SPLITS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]


ARTIFACTS = [
    Path(
        "phase4_training_manifest_validation_v1.json"
    ),
    Path(
        "phase4_training_manifest_sha256_v1.csv"
    ),
    Path(
        "CURRENT_TRAINING_MANIFEST_17.json"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_17_v2.csv"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_17_v2.jsonl"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_adjustments_v2.csv"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_target_summary_v2.csv"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_policy_v2.csv"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_validation_v2.json"
    ),
    Path(
        "supervision_v2/"
        "phase4_training_supervision_sha256_v2.csv"
    ),
    Path(
        "supervision_v2/"
        "CURRENT_TRAINING_SUPERVISION_17.json"
    ),
    Path(
        "supervision_v2/scripts/"
        "phase4_build_training_supervision_17_v2.py"
    ),
]


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path):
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


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv_rows(path: Path):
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


def write_json(path: Path, value):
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


def verify_supervision_checksums():
    rows = read_csv_rows(
        SUPERVISION_CHECKSUMS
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

        if actual != row[
            "sha256"
        ]:
            issues.append(
                f"checksum:{path}"
            )

    if issues:
        raise RuntimeError(
            "Supervision checksum validation failed: "
            + " | ".join(
                issues
            )
        )

    return len(rows)


def validate_policy():
    rows = read_csv_rows(
        POLICY_PATH
    )

    if len(rows) != 17:
        raise RuntimeError(
            f"Expected 17 policy rows; found "
            f"{len(rows)}"
        )

    targets = [
        row["target"]
        for row in rows
    ]

    if len(set(targets)) != 17:
        raise RuntimeError(
            "Policy target duplication detected."
        )

    allowed_modes = {
        "masked_bce",
        "positive_unlabeled",
        "inactive",
    }

    for row in rows:
        target = row[
            "target"
        ]

        train_positive = int(
            row[
                "train_positive"
            ]
        )

        train_negative = int(
            row[
                "train_negative"
            ]
        )

        val_positive = int(
            row[
                "val_positive"
            ]
        )

        val_negative = int(
            row[
                "val_negative"
            ]
        )

        test_positive = int(
            row[
                "test_positive"
            ]
        )

        test_negative = int(
            row[
                "test_negative"
            ]
        )

        mode = row[
            "loss_mode"
        ]

        calibration = int(
            row[
                "validation_calibration_allowed"
            ]
        )

        test_metric = int(
            row[
                "test_metric_allowed"
            ]
        )

        if mode not in allowed_modes:
            raise RuntimeError(
                f"Unexpected loss mode for "
                f"{target}: {mode}"
            )

        expected_mode = (
            "masked_bce"
            if (
                train_positive > 0
                and train_negative > 0
            )
            else (
                "positive_unlabeled"
                if train_positive > 0
                else "inactive"
            )
        )

        if mode != expected_mode:
            raise RuntimeError(
                f"Incorrect train policy for {target}"
            )

        expected_calibration = int(
            mode == "masked_bce"
            and val_positive > 0
            and val_negative > 0
        )

        if calibration != expected_calibration:
            raise RuntimeError(
                f"Incorrect validation policy for "
                f"{target}"
            )

        expected_test_metric = int(
            test_positive > 0
            and test_negative > 0
        )

        if test_metric != expected_test_metric:
            raise RuntimeError(
                f"Incorrect test policy for {target}"
            )

    lookup = {
        row["target"]: row
        for row in rows
    }

    for target in PRIMARY_TARGETS:
        row = lookup[
            target
        ]

        if row[
            "loss_mode"
        ] != "masked_bce":
            raise RuntimeError(
                f"Primary target not trainable: "
                f"{target}"
            )

        if int(
            row[
                "validation_calibration_allowed"
            ]
        ) != 1:
            raise RuntimeError(
                f"Primary target not calibratable: "
                f"{target}"
            )

        if int(
            row[
                "test_metric_allowed"
            ]
        ) != 1:
            raise RuntimeError(
                f"Primary target not test-evaluable: "
                f"{target}"
            )

    return rows


def make_read_only(path: Path):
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
        key=lambda value: len(
            value.parts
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
    print("=" * 100)
    print(
        " Phase 4 Canonical Training Supervision v2 Lock"
    )
    print("=" * 100)

    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Canonical supervision release already "
            f"exists: {RELEASE_ROOT}"
        )

    validation = read_json(
        SUPERVISION_VALIDATION
    )

    if validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Supervision validation is not PASSED."
        )

    if validation.get(
        "issues"
    ):
        raise RuntimeError(
            "Supervision validation contains issues."
        )

    if validation.get(
        "canonical_manifest_modified"
    ):
        raise RuntimeError(
            "Canonical training manifest was modified."
        )

    counts = validation[
        "counts"
    ]

    expected_counts = {
        "cases": 1992,
        "targets": 17,
        "adjustments": 3869,
        "contradictions": 0,
        "ggo_positive": 1020,
        "ggo_negative": 774,
        "reticulation_or_fibrosis_negative": 775,
    }

    for key, expected in (
        expected_counts.items()
    ):
        actual = counts.get(
            key
        )

        if actual != expected:
            raise RuntimeError(
                f"Unexpected {key}: "
                f"expected={expected}, actual={actual}"
            )

    if counts.get(
        "split_counts"
    ) != {
        "train": 1393,
        "test": 301,
        "val": 298,
    }:
        raise RuntimeError(
            "Fixed split counts changed."
        )

    checksum_rows = (
        verify_supervision_checksums()
    )

    policy_rows = validate_policy()

    RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=(
                ".training_supervision_17_v2_"
            ),
            dir=str(
                RELEASES_ROOT
            ),
        )
    )

    try:
        artifact_records = []

        for relative_path in ARTIFACTS:
            source = (
                ROOT
                / relative_path
            )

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
                    "Checksum mismatch after copy: "
                    f"{relative_path}"
                )

            artifact_records.append(
                {
                    "relative_path": (
                        relative_path.as_posix()
                    ),
                    "size_bytes": int(
                        destination.stat().st_size
                    ),
                    "sha256": destination_hash,
                    "source_path": str(
                        source
                    ),
                }
            )

        locked_utc = utc_now()

        policy_lookup = {
            row["target"]: row
            for row in policy_rows
        }

        masked_bce_targets = [
            row["target"]
            for row in policy_rows
            if row[
                "loss_mode"
            ] == "masked_bce"
        ]

        positive_unlabeled_targets = [
            row["target"]
            for row in policy_rows
            if row[
                "loss_mode"
            ] == "positive_unlabeled"
        ]

        canonical_inputs = {
            "version": (
                "phase4_training_supervision_17_v2"
            ),
            "release_status": "CANONICAL",
            "release_root": str(
                RELEASE_ROOT
            ),
            "primary_training_input": (
                "supervision_v2/"
                "phase4_training_supervision_17_v2.jsonl"
            ),
            "tabular_training_input": (
                "supervision_v2/"
                "phase4_training_supervision_17_v2.csv"
            ),
            "target_policy": (
                "supervision_v2/"
                "phase4_training_supervision_policy_v2.csv"
            ),
            "target_summary": (
                "supervision_v2/"
                "phase4_training_supervision_target_summary_v2.csv"
            ),
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "masked_bce_targets": (
                masked_bce_targets
            ),
            "positive_unlabeled_targets": (
                positive_unlabeled_targets
            ),
            "data_usage_policy": {
                "train": (
                    "model fitting only"
                ),
                "validation": (
                    "threshold calibration and "
                    "model selection only"
                ),
                "test": (
                    "final frozen evaluation only"
                ),
                "report_text_used_as_model_input": (
                    False
                ),
                "image_input_only": True,
            },
            "primary_target_policy": {
                target: {
                    "train_positive": int(
                        policy_lookup[
                            target
                        ][
                            "train_positive"
                        ]
                    ),
                    "train_negative": int(
                        policy_lookup[
                            target
                        ][
                            "train_negative"
                        ]
                    ),
                    "val_positive": int(
                        policy_lookup[
                            target
                        ][
                            "val_positive"
                        ]
                    ),
                    "val_negative": int(
                        policy_lookup[
                            target
                        ][
                            "val_negative"
                        ]
                    ),
                    "test_positive": int(
                        policy_lookup[
                            target
                        ][
                            "test_positive"
                        ]
                    ),
                    "test_negative": int(
                        policy_lookup[
                            target
                        ][
                            "test_negative"
                        ]
                    ),
                    "loss_mode": (
                        policy_lookup[
                            target
                        ][
                            "loss_mode"
                        ]
                    ),
                }
                for target in PRIMARY_TARGETS
            },
        }

        write_json(
            temporary_root
            / "CANONICAL_TRAINING_INPUTS.json",
            canonical_inputs,
        )

        lock_manifest = {
            "release_name": (
                "training_supervision_17_v2_canonical"
            ),
            "version": (
                "phase4_training_supervision_17_v2"
            ),
            "release_status": "CANONICAL",
            "locked_utc": locked_utc,
            "source_root": str(
                ROOT
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "read_only_release": True,
            "overwrite_policy": "forbidden",
            "validation_status": (
                validation["status"]
            ),
            "counts": counts,
            "safe_parent_absence_rules": (
                validation[
                    "safe_parent_absence_rules"
                ]
            ),
            "target_order": (
                validation[
                    "target_order"
                ]
            ),
            "training_policy": (
                validation[
                    "training_policy"
                ]
            ),
            "supervision_checksum_rows_verified": (
                checksum_rows
            ),
            "artifact_count": int(
                len(artifact_records)
            ),
            "artifacts": (
                artifact_records
            ),
        }

        write_json(
            temporary_root
            / "LOCK_MANIFEST.json",
            lock_manifest,
        )

        readme = f"""================================================================================
CANONICAL TRAINING SUPERVISION RELEASE
================================================================================

Release: training_supervision_17_v2_canonical
Version: phase4_training_supervision_17_v2
Locked UTC: {locked_utc}

Cases: 1992
Targets: 17
Safe derived-negative adjustments: 3869
Parent/child contradictions: 0

Primary targets:
- ground_glass_opacity
- reticulation_or_fibrosis

Training:
- Loss mode is determined from train labels only.
- Threshold calibration is permitted only when validation has both classes.
- Final metric reporting is permitted only when test has both classes.
- Test data must not be used for model selection or threshold calibration.

Input:
- HRCT image only.
- No report text or report path is a model input.

This directory is checksum-verified and read-only.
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
            key=lambda value: (
                value.relative_to(
                    temporary_root
                ).as_posix()
            ),
        ):
            relative = path.relative_to(
                temporary_root
            )

            checksum_lines.append(
                f"{sha256_file(path)}  "
                f"{relative.as_posix()}"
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
                "phase4_training_supervision_17_v2"
            ),
            "release_name": (
                "training_supervision_17_v2_canonical"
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
            "primary_training_input": str(
                RELEASE_ROOT
                / "supervision_v2"
                / "phase4_training_supervision_17_v2.jsonl"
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
    print("=" * 100)
    print(
        " Canonical Training Supervision Summary"
    )
    print("=" * 100)
    print(
        "Status                         : CANONICAL"
    )
    print(
        "Cases                          : 1992"
    )
    print(
        "Targets                        : 17"
    )
    print(
        "Derived-negative adjustments   : 3869"
    )
    print(
        "Contradictions                 : 0"
    )
    print(
        f"Artifacts copied               : "
        f"{len(artifact_records)}"
    )
    print(
        f"Checksum rows verified         : "
        f"{checksum_rows}"
    )
    print(
        "Release permissions            : read-only"
    )
    print(
        f"Release root                   : "
        f"{RELEASE_ROOT}"
    )
    print(
        f"Pointer                        : "
        f"{CURRENT_POINTER}"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
