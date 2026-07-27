#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

MANIFEST_DIR = (
    PHASE4
    / "02_trainready_dataset"
    / "manifests"
)

SCHEMA_DIR = (
    PHASE4
    / "02_trainready_dataset"
    / "schema"
)

AUDIT_DIR = (
    PHASE4
    / "02_trainready_dataset"
    / "audits"
)

CASE_CSV = (
    MANIFEST_DIR
    / "phase4_case_manifest_v1.csv"
)

SLICE_CSV = (
    MANIFEST_DIR
    / "phase4_slice_manifest_v1.csv"
)

TRIPLET_CSV = (
    MANIFEST_DIR
    / "phase4_triplet_manifest_v1.csv"
)

SPLIT_CSV = (
    MANIFEST_DIR
    / "phase4_split_summary_v1.csv"
)

TARGET_JSON = (
    SCHEMA_DIR
    / "phase4_targets_17.json"
)

INVALID_TRIPLET_OUTPUT = (
    AUDIT_DIR
    / "invalid_triplets_v1.csv"
)

CASE_ISSUE_OUTPUT = (
    AUDIT_DIR
    / "case_manifest_issues_v1.csv"
)

VALIDATION_OUTPUT = (
    AUDIT_DIR
    / "phase4_manifest_validation_v1.json"
)


EXPECTED_CASES = 1992
EXPECTED_SLICES = 77756

EXPECTED_SPLIT_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def bool_value(
    value: Any,
) -> bool:
    if isinstance(value, bool):
        return value

    return (
        str(value)
        .strip()
        .lower()
        in {
            "true",
            "1",
            "yes",
        }
    )


def read_csv(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required manifest missing: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={
            "case_id": str,
            "sop_uid": str,
        },
        low_memory=False,
    )


def main() -> None:
    print()
    print("=" * 72)
    print(
        " Phase 4 Triplet Manifest Validation v1"
    )
    print("=" * 72)

    case_df = read_csv(
        CASE_CSV
    )

    slice_df = read_csv(
        SLICE_CSV
    )

    triplet_df = read_csv(
        TRIPLET_CSV
    )

    split_df = read_csv(
        SPLIT_CSV
    )

    target_schema = json.loads(
        TARGET_JSON.read_text(
            encoding="utf-8",
        )
    )

    issues = []
    case_issue_rows = []

    # -------------------------------------------------------------------------
    # Global counts
    # -------------------------------------------------------------------------

    unique_cases = set(
        case_df["case_id"]
        .astype(str)
    )

    slice_cases = set(
        slice_df["case_id"]
        .astype(str)
    )

    triplet_cases = set(
        triplet_df["case_id"]
        .astype(str)
    )

    if len(case_df) != EXPECTED_CASES:
        issues.append(
            f"case_count={len(case_df)} "
            f"expected={EXPECTED_CASES}"
        )

    if len(unique_cases) != EXPECTED_CASES:
        issues.append(
            "Case IDs are duplicated or missing "
            "in the case manifest."
        )

    if len(slice_df) != EXPECTED_SLICES:
        issues.append(
            f"slice_count={len(slice_df)} "
            f"expected={EXPECTED_SLICES}"
        )

    if unique_cases != slice_cases:
        issues.append(
            "Case IDs differ between case and slice manifests."
        )

    if unique_cases != triplet_cases:
        issues.append(
            "Case IDs differ between case and triplet manifests."
        )

    # -------------------------------------------------------------------------
    # Split counts
    # -------------------------------------------------------------------------

    actual_split_counts = (
        case_df["split"]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    for split, expected_count in (
        EXPECTED_SPLIT_COUNTS.items()
    ):
        actual_count = int(
            actual_split_counts.get(
                split,
                0,
            )
        )

        if actual_count != expected_count:
            issues.append(
                f"split={split}: "
                f"actual={actual_count}, "
                f"expected={expected_count}"
            )

    # -------------------------------------------------------------------------
    # Path and duplication checks
    # -------------------------------------------------------------------------

    missing_path_count = int(
        (
            ~slice_df[
                "dicom_exists"
            ].map(bool_value)
        ).sum()
    )

    if missing_path_count > 0:
        issues.append(
            f"{missing_path_count} DICOM paths do not exist."
        )

    duplicated_slice_paths = int(
        slice_df[
            "dicom_path"
        ].duplicated().sum()
    )

    if duplicated_slice_paths > 0:
        issues.append(
            f"{duplicated_slice_paths} duplicated "
            "DICOM paths were found."
        )

    external_path_count = 0

    for path_text in slice_df[
        "absolute_dicom_path"
    ].astype(str):
        try:
            Path(path_text).resolve().relative_to(
                PHASE4.resolve()
            )
        except Exception:
            external_path_count += 1

    if external_path_count > 0:
        issues.append(
            f"{external_path_count} paths point "
            "outside Phase 4."
        )

    # -------------------------------------------------------------------------
    # Per-case checks
    # -------------------------------------------------------------------------

    for _, case_row in case_df.iterrows():
        case_id = str(
            case_row["case_id"]
        )

        case_slices = (
            slice_df[
                slice_df["case_id"]
                .astype(str)
                == case_id
            ]
            .sort_values(
                "slice_index"
            )
        )

        case_triplets = (
            triplet_df[
                triplet_df["case_id"]
                .astype(str)
                == case_id
            ]
            .sort_values(
                "triplet_index"
            )
        )

        case_issues = []

        expected_slice_count = int(
            case_row[
                "slice_count"
            ]
        )

        expected_triplet_count = max(
            expected_slice_count - 2,
            0,
        )

        if len(case_slices) != expected_slice_count:
            case_issues.append(
                "slice_count_mismatch"
            )

        if len(case_triplets) != expected_triplet_count:
            case_issues.append(
                "triplet_count_mismatch"
            )

        expected_indices = list(
            range(
                len(case_slices)
            )
        )

        actual_indices = (
            case_slices[
                "slice_index"
            ]
            .astype(int)
            .tolist()
        )

        if actual_indices != expected_indices:
            case_issues.append(
                "non_contiguous_slice_indices"
            )

        z_positions = (
            pd.to_numeric(
                case_slices[
                    "z_position_mm"
                ],
                errors="coerce",
            )
            .tolist()
        )

        if any(
            pd.isna(value)
            for value in z_positions
        ):
            case_issues.append(
                "missing_z_position"
            )
        else:
            strictly_increasing = all(
                z_positions[index + 1]
                > z_positions[index]
                for index in range(
                    len(z_positions) - 1
                )
            )

            if not strictly_increasing:
                case_issues.append(
                    "z_positions_not_strictly_increasing"
                )

        for _, triplet_row in (
            case_triplets.iterrows()
        ):
            paths = [
                str(
                    triplet_row[
                        "previous_dicom_path"
                    ]
                ),
                str(
                    triplet_row[
                        "center_dicom_path"
                    ]
                ),
                str(
                    triplet_row[
                        "next_dicom_path"
                    ]
                ),
            ]

            if len(set(paths)) != 3:
                case_issues.append(
                    "repeated_path_inside_triplet"
                )
                break

        if case_issues:
            case_issue_rows.append(
                {
                    "case_id": case_id,
                    "split": (
                        case_row["split"]
                    ),
                    "geometry_qc": (
                        case_row[
                            "geometry_qc"
                        ]
                    ),
                    "issues": "|".join(
                        sorted(
                            set(
                                case_issues
                            )
                        )
                    ),
                }
            )

    if case_issue_rows:
        issues.append(
            f"{len(case_issue_rows)} cases failed "
            "structural manifest validation."
        )

    pd.DataFrame(
        case_issue_rows,
        columns=[
            "case_id",
            "split",
            "geometry_qc",
            "issues",
        ],
    ).to_csv(
        CASE_ISSUE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Invalid triplets
    # -------------------------------------------------------------------------

    valid_triplet_mask = (
        triplet_df[
            "valid_triplet"
        ].map(bool_value)
    )

    invalid_triplet_df = (
        triplet_df[
            ~valid_triplet_mask
        ].copy()
    )

    invalid_triplet_df.to_csv(
        INVALID_TRIPLET_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    repeated_triplets = int(
        (
            ~triplet_df[
                "unique_slice_paths"
            ].map(bool_value)
        ).sum()
    )

    if repeated_triplets > 0:
        issues.append(
            f"{repeated_triplets} triplets contain "
            "repeated slices."
        )

    # -------------------------------------------------------------------------
    # Target schema
    # -------------------------------------------------------------------------

    active_target_count = int(
        target_schema[
            "active_target_count"
        ]
    )

    if active_target_count != 17:
        issues.append(
            f"active_target_count={active_target_count}, "
            "expected=17"
        )

    active_targets = (
        target_schema[
            "active_targets"
        ]
    )

    targets_with_too_few_positives = [
        target["name"]
        for target in active_targets
        if int(
            target[
                "total_positive"
            ]
        ) <= 2
    ]

    if targets_with_too_few_positives:
        issues.append(
            "Active targets with <=2 positives: "
            f"{targets_with_too_few_positives}"
        )

    excluded_targets = (
        target_schema[
            "excluded_targets"
        ]
    )

    excluded_names = {
        target["name"]
        for target in excluded_targets
    }

    if excluded_names != {
        "traction_bronchiectasis",
        "tree_in_bud",
    }:
        issues.append(
            "Excluded target list is incorrect."
        )

    # -------------------------------------------------------------------------
    # Final result
    # -------------------------------------------------------------------------

    status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    validation = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": status,
        "counts": {
            "cases": int(
                len(case_df)
            ),
            "slices": int(
                len(slice_df)
            ),
            "triplets": int(
                len(triplet_df)
            ),
            "valid_triplets": int(
                valid_triplet_mask.sum()
            ),
            "invalid_triplets": int(
                len(
                    invalid_triplet_df
                )
            ),
            "case_structure_issues": int(
                len(case_issue_rows)
            ),
            "missing_dicom_paths": (
                missing_path_count
            ),
            "duplicated_dicom_paths": (
                duplicated_slice_paths
            ),
            "external_paths": (
                external_path_count
            ),
            "repeated_slice_triplets": (
                repeated_triplets
            ),
            "active_targets": (
                active_target_count
            ),
        },
        "split_counts": {
            key: int(value)
            for key, value
            in actual_split_counts.items()
        },
        "issues": issues,
        "outputs": {
            "invalid_triplets": str(
                INVALID_TRIPLET_OUTPUT
            ),
            "case_issues": str(
                CASE_ISSUE_OUTPUT
            ),
        },
    }

    VALIDATION_OUTPUT.write_text(
        json.dumps(
            validation,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print(
        " Phase 4 Manifest Validation Summary"
    )
    print("=" * 72)
    print(
        f"Validation status          : "
        f"{status}"
    )
    print(
        f"Cases                     : "
        f"{len(case_df)}"
    )
    print(
        f"Real DICOM slices         : "
        f"{len(slice_df)}"
    )
    print(
        f"Total triplets            : "
        f"{len(triplet_df)}"
    )
    print(
        f"Valid triplets            : "
        f"{int(valid_triplet_mask.sum())}"
    )
    print(
        f"Invalid triplets          : "
        f"{len(invalid_triplet_df)}"
    )
    print(
        f"Repeated-slice triplets   : "
        f"{repeated_triplets}"
    )
    print(
        f"Missing DICOM paths       : "
        f"{missing_path_count}"
    )
    print(
        f"Duplicated DICOM paths    : "
        f"{duplicated_slice_paths}"
    )
    print(
        f"Paths outside Phase 4     : "
        f"{external_path_count}"
    )
    print(
        f"Case structure issues     : "
        f"{len(case_issue_rows)}"
    )
    print(
        f"Active targets            : "
        f"{active_target_count}"
    )
    print(
        f"Split counts              : "
        f"{actual_split_counts}"
    )

    if issues:
        print()
        print("Validation issues:")

        for issue in issues:
            print(f"  - {issue}")

    print()
    print(
        f"Validation report: "
        f"{VALIDATION_OUTPUT}"
    )
    print("=" * 72)

    if status != "PASSED":
        raise RuntimeError(
            "Phase 4 manifest validation failed. "
            "Review the reported issues."
        )

    print()
    print(
        "Phase 4 manifest validation completed successfully."
    )


if __name__ == "__main__":
    main()
