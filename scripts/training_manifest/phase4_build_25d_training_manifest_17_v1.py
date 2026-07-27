#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import tempfile

import numpy as np
import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

TRAINREADY_ROOT = (
    PHASE4
    / "02_trainready_dataset"
)

SOURCE_VALID_TRIPLETS = (
    TRAINREADY_ROOT
    / "manifests"
    / "phase4_image_valid_triplets_v1.csv"
)

SOURCE_FULL_TRIPLETS = (
    TRAINREADY_ROOT
    / "manifests"
    / "phase4_triplet_manifest_v1.csv"
)

SOURCE_TRIPLET_AUDIT = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "audits"
    / "official_triplet_manifest_v1"
    / "official_triplet_manifest_audit_summary_v1.json"
)

CANONICAL_RELEASE_ROOT = (
    PHASE4
    / "04_training_manifest"
    / "releases"
    / "training_supervision_17_v2_canonical"
)

CANONICAL_POINTER = (
    PHASE4
    / "04_training_manifest"
    / "releases"
    / "CURRENT_CANONICAL_TRAINING_SUPERVISION.json"
)

CANONICAL_SHA256SUMS = (
    CANONICAL_RELEASE_ROOT
    / "SHA256SUMS.txt"
)

CANONICAL_SUPERVISION_CSV = (
    CANONICAL_RELEASE_ROOT
    / "supervision_v2"
    / "phase4_training_supervision_17_v2.csv"
)

CANONICAL_SUPERVISION_JSONL = (
    CANONICAL_RELEASE_ROOT
    / "supervision_v2"
    / "phase4_training_supervision_17_v2.jsonl"
)

CANONICAL_POLICY_CSV = (
    CANONICAL_RELEASE_ROOT
    / "supervision_v2"
    / "phase4_training_supervision_policy_v2.csv"
)

CANONICAL_VALIDATION_JSON = (
    CANONICAL_RELEASE_ROOT
    / "supervision_v2"
    / "phase4_training_supervision_validation_v2.json"
)

OUTPUT_ROOT = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_TRIPLETS_CSV = (
    OUTPUT_ROOT
    / "phase4_25d_valid_triplets_v1.csv"
)

OUTPUT_CASE_CSV = (
    OUTPUT_ROOT
    / "phase4_25d_case_manifest_17_v1.csv"
)

OUTPUT_CASE_JSONL = (
    OUTPUT_ROOT
    / "phase4_25d_case_manifest_17_v1.jsonl"
)

OUTPUT_CASE_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "phase4_25d_case_triplet_summary_v1.csv"
)

OUTPUT_SPLIT_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "phase4_25d_split_summary_v1.csv"
)

OUTPUT_GEOMETRY_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "phase4_25d_geometry_qc_summary_v1.csv"
)

OUTPUT_VALIDATION_JSON = (
    OUTPUT_ROOT
    / "phase4_25d_training_manifest_validation_v1.json"
)

OUTPUT_CHECKSUMS_CSV = (
    OUTPUT_ROOT
    / "phase4_25d_training_manifest_sha256_v1.csv"
)

OUTPUT_POINTER = (
    OUTPUT_ROOT
    / "CURRENT_25D_TRAINING_MANIFEST_17.json"
)


VERSION = "phase4_25d_training_manifest_17_v1"

EXPECTED_CASES = 1992
EXPECTED_VALID_TRIPLETS = 73756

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

EXPECTED_PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]

FORBIDDEN_COLUMN_FRAGMENTS = [
    "report_text",
    "report_path",
    "report_filename",
    "report_file",
    "evidence_text",
    "evidence_summary",
    "mention_text",
    "sentence_text",
    "segment_text",
    "dicom_path",
    "sop_uid",
    "series_uid",
    "patient",
    "physician",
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
        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def atomic_write_text(
    path: Path,
    text: str,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )

        temporary_file.write(
            text
        )

    os.replace(
        temporary_path,
        path,
    )


def atomic_write_json(
    path: Path,
    value,
):
    atomic_write_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )


def verify_release_checksums():
    if not CANONICAL_SHA256SUMS.exists():
        raise FileNotFoundError(
            CANONICAL_SHA256SUMS
        )

    issues = []
    checked = 0

    for line in CANONICAL_SHA256SUMS.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        expected, relative_path = line.split(
            "  ",
            1,
        )

        path = (
            CANONICAL_RELEASE_ROOT
            / relative_path
        )

        if not path.exists():
            issues.append(
                f"missing:{relative_path}"
            )
            continue

        actual = sha256_file(
            path
        )

        if actual != expected:
            issues.append(
                f"checksum:{relative_path}"
            )

        checked += 1

    if issues:
        raise RuntimeError(
            "Canonical release checksum failure: "
            + " | ".join(
                issues
            )
        )

    return checked


def parse_int_series(
    data,
    column,
):
    return pd.to_numeric(
        data[column],
        errors="raise",
    ).astype(
        int
    )


def parse_float_series(
    data,
    column,
):
    return pd.to_numeric(
        data[column],
        errors="raise",
    ).astype(
        float
    )


def load_canonical_jsonl():
    records = {}
    order = []

    with CANONICAL_SUPERVISION_JSONL.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line in file_object:
            if not line.strip():
                continue

            record = json.loads(
                line
            )

            case_key = record[
                "case_key"
            ]

            if case_key in records:
                raise RuntimeError(
                    f"Duplicate canonical JSONL case: "
                    f"{case_key}"
                )

            if "training_supervision" not in record:
                raise RuntimeError(
                    f"Missing training supervision: "
                    f"{case_key}"
                )

            records[
                case_key
            ] = record

            order.append(
                case_key
            )

    return records, order


def validate_no_forbidden_columns(
    columns,
    context,
):
    forbidden = []

    for column in columns:
        lowered = column.lower()

        if any(
            fragment in lowered
            for fragment in (
                FORBIDDEN_COLUMN_FRAGMENTS
            )
        ):
            forbidden.append(
                column
            )

    if forbidden:
        raise RuntimeError(
            f"Forbidden columns in {context}: "
            f"{forbidden}"
        )


def main():
    print()
    print("=" * 108)
    print(
        " Phase 4 Official 2.5D Training Manifest "
        "17-Target Builder v1"
    )
    print("=" * 108)

    generated_utc = utc_now()
    issues = []

    # --------------------------------------------------------
    # Verify canonical release and prerequisite audit.
    # --------------------------------------------------------

    release_pointer = read_json(
        CANONICAL_POINTER
    )

    if release_pointer.get(
        "status"
    ) != "CANONICAL":
        raise RuntimeError(
            "Training supervision pointer is not "
            "CANONICAL."
        )

    if Path(
        release_pointer[
            "release_root"
        ]
    ) != CANONICAL_RELEASE_ROOT:
        raise RuntimeError(
            "Canonical release pointer root mismatch."
        )

    release_checksum_files = (
        verify_release_checksums()
    )

    supervision_validation = read_json(
        CANONICAL_VALIDATION_JSON
    )

    if supervision_validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Canonical supervision validation "
            "is not PASSED."
        )

    if supervision_validation.get(
        "canonical_manifest_modified"
    ):
        raise RuntimeError(
            "Canonical training manifest was modified."
        )

    triplet_audit = read_json(
        SOURCE_TRIPLET_AUDIT
    )

    if triplet_audit.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Official triplet audit is not PASSED."
        )

    audit_counts = triplet_audit[
        "counts"
    ]

    expected_audit_counts = {
        "cases": 1992,
        "slices": 77756,
        "all_triplets": 73772,
        "valid_triplets": 73756,
        "invalid_triplets": 16,
        "valid_manifest_mismatches": 0,
        "missing_cache_paths": 0,
        "repeated_slice_triplets": 0,
        "index_order_issues": 0,
        "case_consistency_issues": 0,
    }

    for key, expected in (
        expected_audit_counts.items()
    ):
        actual = audit_counts.get(
            key
        )

        if actual != expected:
            raise RuntimeError(
                f"Official triplet audit count "
                f"changed: {key}={actual}, "
                f"expected={expected}"
            )

    # --------------------------------------------------------
    # Read canonical supervision and official valid triplets.
    # --------------------------------------------------------

    supervision = read_csv(
        CANONICAL_SUPERVISION_CSV
    )

    valid_triplets = read_csv(
        SOURCE_VALID_TRIPLETS
    )

    policy = read_csv(
        CANONICAL_POLICY_CSV
    )

    canonical_jsonl, canonical_order = (
        load_canonical_jsonl()
    )

    if len(supervision) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} supervision "
            f"cases; found {len(supervision)}"
        )

    if len(canonical_jsonl) != EXPECTED_CASES:
        raise RuntimeError(
            "Canonical supervision JSONL case "
            "count mismatch."
        )

    if len(valid_triplets) != (
        EXPECTED_VALID_TRIPLETS
    ):
        raise RuntimeError(
            f"Expected {EXPECTED_VALID_TRIPLETS} "
            f"valid triplets; found "
            f"{len(valid_triplets)}"
        )

    if len(policy) != 17:
        raise RuntimeError(
            f"Expected 17 policy rows; "
            f"found {len(policy)}"
        )

    if policy[
        "target"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate targets in canonical policy."
        )

    target_order = (
        supervision_validation[
            "target_order"
        ]
    )

    if len(target_order) != 17:
        raise RuntimeError(
            "Canonical target order is not 17."
        )

    policy_targets = policy[
        "target"
    ].tolist()

    if policy_targets != target_order:
        raise RuntimeError(
            "Canonical policy target order mismatch."
        )

    for target in (
        EXPECTED_PRIMARY_TARGETS
    ):
        row = policy[
            policy["target"]
            == target
        ]

        if len(row) != 1:
            raise RuntimeError(
                f"Primary target policy missing: "
                f"{target}"
            )

        if row.iloc[0][
            "loss_mode"
        ] != "masked_bce":
            raise RuntimeError(
                f"Primary target is not masked_bce: "
                f"{target}"
            )

        if int(
            row.iloc[0][
                "validation_calibration_allowed"
            ]
        ) != 1:
            raise RuntimeError(
                f"Primary target cannot be "
                f"calibrated: {target}"
            )

        if int(
            row.iloc[0][
                "test_metric_allowed"
            ]
        ) != 1:
            raise RuntimeError(
                f"Primary target cannot be "
                f"test-evaluated: {target}"
            )

    # --------------------------------------------------------
    # Validate source columns and standardize triplet table.
    # --------------------------------------------------------

    required_triplet_columns = [
        "case_id",
        "split",
        "triplet_index",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
        "previous_z_mm",
        "center_z_mm",
        "next_z_mm",
        "previous_gap_mm",
        "next_gap_mm",
        "reference_spacing_mm",
        "hu384_npy_path",
        "cache_slice_count",
        "cache_geometry_qc",
    ]

    missing_triplet_columns = [
        column
        for column in required_triplet_columns
        if column not in valid_triplets.columns
    ]

    if missing_triplet_columns:
        raise RuntimeError(
            "Official valid triplet manifest "
            f"missing columns: "
            f"{missing_triplet_columns}"
        )

    valid_triplets = valid_triplets[
        required_triplet_columns
    ].copy()

    valid_triplets = valid_triplets.rename(
        columns={
            "case_id": "case_key",
            "hu384_npy_path": (
                "image_volume_path"
            ),
        }
    )

    integer_columns = [
        "triplet_index",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
        "cache_slice_count",
    ]

    for column in integer_columns:
        valid_triplets[
            column
        ] = parse_int_series(
            valid_triplets,
            column,
        )

    float_columns = [
        "previous_z_mm",
        "center_z_mm",
        "next_z_mm",
        "previous_gap_mm",
        "next_gap_mm",
        "reference_spacing_mm",
    ]

    for column in float_columns:
        valid_triplets[
            column
        ] = parse_float_series(
            valid_triplets,
            column,
        )

    valid_triplets[
        "triplet_source"
    ] = (
        "phase4_image_valid_triplets_v1"
    )

    valid_triplets[
        "triplet_qc"
    ] = "official_valid"

    split_rank = {
        "train": 0,
        "val": 1,
        "test": 2,
    }

    valid_triplets[
        "_split_rank"
    ] = valid_triplets[
        "split"
    ].map(
        split_rank
    )

    if valid_triplets[
        "_split_rank"
    ].isna().any():
        raise RuntimeError(
            "Unexpected split in triplet manifest."
        )

    valid_triplets = (
        valid_triplets.sort_values(
            [
                "_split_rank",
                "case_key",
                "triplet_index",
            ],
            kind="stable",
        )
        .drop(
            columns=[
                "_split_rank",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Triplet structural and path validation.
    # --------------------------------------------------------

    duplicate_key_columns = [
        "case_key",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    ]

    duplicate_triplets = int(
        valid_triplets.duplicated(
            duplicate_key_columns
        ).sum()
    )

    if duplicate_triplets:
        raise RuntimeError(
            f"Duplicate valid triplets: "
            f"{duplicate_triplets}"
        )

    index_order_valid = (
        (
            valid_triplets[
                "center_slice_index"
            ]
            == valid_triplets[
                "previous_slice_index"
            ]
            + 1
        )
        & (
            valid_triplets[
                "next_slice_index"
            ]
            == valid_triplets[
                "center_slice_index"
            ]
            + 1
        )
    )

    index_order_issues = int(
        (
            ~index_order_valid
        ).sum()
    )

    if index_order_issues:
        raise RuntimeError(
            f"Triplet index-order issues: "
            f"{index_order_issues}"
        )

    unique_paths = sorted(
        valid_triplets[
            "image_volume_path"
        ].unique()
    )

    if len(unique_paths) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} unique "
            f"volume paths; found "
            f"{len(unique_paths)}"
        )

    missing_volume_paths = [
        path
        for path in unique_paths
        if not Path(
            path
        ).exists()
    ]

    if missing_volume_paths:
        raise RuntimeError(
            "Missing HU-384 volume paths: "
            f"{len(missing_volume_paths)}"
        )

    # --------------------------------------------------------
    # Standardize canonical supervision.
    # --------------------------------------------------------

    if "case_key" not in supervision.columns:
        raise RuntimeError(
            "Canonical supervision has no case_key."
        )

    if supervision[
        "case_key"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate canonical supervision cases."
        )

    supervision_cases = set(
        supervision[
            "case_key"
        ]
    )

    triplet_cases = set(
        valid_triplets[
            "case_key"
        ]
    )

    if supervision_cases != triplet_cases:
        missing_triplets = sorted(
            supervision_cases
            - triplet_cases
        )

        extra_triplets = sorted(
            triplet_cases
            - supervision_cases
        )

        raise RuntimeError(
            "Supervision/triplet case mismatch: "
            f"missing={len(missing_triplets)}, "
            f"extra={len(extra_triplets)}"
        )

    if canonical_order != supervision[
        "case_key"
    ].tolist():
        raise RuntimeError(
            "Canonical CSV/JSONL case order mismatch."
        )

    required_supervision_columns = [
        "case_key",
        "split",
        "image_storage_mode",
        "image_volume_path",
        "slice_count",
        "image_depth",
        "image_height",
        "image_width",
        "image_dtype",
        "metadata_path",
    ]

    for target in target_order:
        required_supervision_columns.extend(
            [
                f"train_label__{target}",
                f"train_mask__{target}",
                f"train_status__{target}",
                f"train_source__{target}",
            ]
        )

    missing_supervision_columns = [
        column
        for column in (
            required_supervision_columns
        )
        if column not in supervision.columns
    ]

    if missing_supervision_columns:
        raise RuntimeError(
            "Canonical supervision missing columns: "
            f"{missing_supervision_columns}"
        )

    case_manifest = supervision[
        required_supervision_columns
    ].copy()

    case_manifest[
        "slice_count"
    ] = parse_int_series(
        case_manifest,
        "slice_count",
    )

    case_manifest[
        "image_depth"
    ] = parse_int_series(
        case_manifest,
        "image_depth",
    )

    case_manifest[
        "image_height"
    ] = parse_int_series(
        case_manifest,
        "image_height",
    )

    case_manifest[
        "image_width"
    ] = parse_int_series(
        case_manifest,
        "image_width",
    )

    # --------------------------------------------------------
    # Case-level triplet summary.
    # --------------------------------------------------------

    grouped = (
        valid_triplets.groupby(
            [
                "case_key",
                "split",
                "image_volume_path",
                "cache_slice_count",
                "cache_geometry_qc",
            ],
            as_index=False,
            sort=False,
        )
        .agg(
            valid_triplet_count=(
                "triplet_index",
                "size",
            ),
            first_triplet_index=(
                "triplet_index",
                "min",
            ),
            last_triplet_index=(
                "triplet_index",
                "max",
            ),
            first_center_slice_index=(
                "center_slice_index",
                "min",
            ),
            last_center_slice_index=(
                "center_slice_index",
                "max",
            ),
            min_previous_gap_mm=(
                "previous_gap_mm",
                "min",
            ),
            max_previous_gap_mm=(
                "previous_gap_mm",
                "max",
            ),
            min_next_gap_mm=(
                "next_gap_mm",
                "min",
            ),
            max_next_gap_mm=(
                "next_gap_mm",
                "max",
            ),
        )
    )

    grouped[
        "cache_slice_count"
    ] = pd.to_numeric(
        grouped[
            "cache_slice_count"
        ],
        errors="raise",
    ).astype(
        int
    )

    case_manifest = case_manifest.merge(
        grouped,
        on=[
            "case_key",
            "split",
            "image_volume_path",
        ],
        how="left",
        validate="one_to_one",
    )

    if case_manifest[
        "valid_triplet_count"
    ].isna().any():
        raise RuntimeError(
            "Cases without valid triplets detected."
        )

    case_manifest[
        "valid_triplet_count"
    ] = pd.to_numeric(
        case_manifest[
            "valid_triplet_count"
        ],
        errors="raise",
    ).astype(
        int
    )

    case_manifest[
        "cache_slice_count"
    ] = pd.to_numeric(
        case_manifest[
            "cache_slice_count"
        ],
        errors="raise",
    ).astype(
        int
    )

    depth_mismatch = int(
        (
            (
                case_manifest[
                    "slice_count"
                ]
                != case_manifest[
                    "image_depth"
                ]
            )
            | (
                case_manifest[
                    "slice_count"
                ]
                != case_manifest[
                    "cache_slice_count"
                ]
            )
        ).sum()
    )

    if depth_mismatch:
        raise RuntimeError(
            f"Case depth/cache count mismatch: "
            f"{depth_mismatch}"
        )

    # --------------------------------------------------------
    # Validate each triplet against actual NPY header.
    # --------------------------------------------------------

    volume_header_issues = []
    triplet_bounds_issues = []

    triplet_groups = {
        case_key: subset
        for case_key, subset in (
            valid_triplets.groupby(
                "case_key",
                sort=False,
            )
        )
    }

    for index, row in case_manifest.iterrows():
        case_key = row[
            "case_key"
        ]

        volume_path = Path(
            row[
                "image_volume_path"
            ]
        )

        array = np.load(
            volume_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        shape = tuple(
            int(value)
            for value in array.shape
        )

        dtype = str(
            array.dtype
        )

        expected_shape = (
            int(
                row[
                    "image_depth"
                ]
            ),
            int(
                row[
                    "image_height"
                ]
            ),
            int(
                row[
                    "image_width"
                ]
            ),
        )

        if (
            shape != expected_shape
            or dtype != row[
                "image_dtype"
            ]
        ):
            volume_header_issues.append(
                {
                    "case_key": case_key,
                    "actual_shape": shape,
                    "expected_shape": (
                        expected_shape
                    ),
                    "actual_dtype": dtype,
                    "expected_dtype": row[
                        "image_dtype"
                    ],
                }
            )

        triplets = triplet_groups[
            case_key
        ]

        depth = shape[0]

        out_of_bounds = triplets[
            (
                triplets[
                    "previous_slice_index"
                ]
                < 0
            )
            | (
                triplets[
                    "next_slice_index"
                ]
                >= depth
            )
        ]

        if len(out_of_bounds):
            triplet_bounds_issues.append(
                {
                    "case_key": case_key,
                    "count": int(
                        len(out_of_bounds)
                    ),
                }
            )

        if (
            index + 1
        ) % 250 == 0:
            print(
                f"Volume/triplet headers checked: "
                f"{index + 1}/{EXPECTED_CASES}"
            )

    if volume_header_issues:
        raise RuntimeError(
            "Volume header mismatches: "
            f"{len(volume_header_issues)}"
        )

    if triplet_bounds_issues:
        raise RuntimeError(
            "Out-of-bounds triplets: "
            f"{len(triplet_bounds_issues)} cases"
        )

    # --------------------------------------------------------
    # Final column privacy validation.
    # --------------------------------------------------------

    triplet_output_columns = [
        "case_key",
        "split",
        "triplet_index",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
        "previous_z_mm",
        "center_z_mm",
        "next_z_mm",
        "previous_gap_mm",
        "next_gap_mm",
        "reference_spacing_mm",
        "image_volume_path",
        "cache_slice_count",
        "cache_geometry_qc",
        "triplet_source",
        "triplet_qc",
    ]

    triplet_output = valid_triplets[
        triplet_output_columns
    ].copy()

    validate_no_forbidden_columns(
        triplet_output.columns,
        "2.5D triplet output",
    )

    validate_no_forbidden_columns(
        case_manifest.columns,
        "2.5D case output",
    )

    # --------------------------------------------------------
    # Split validation.
    # --------------------------------------------------------

    split_rows = []

    for split in [
        "train",
        "val",
        "test",
    ]:
        case_subset = case_manifest[
            case_manifest[
                "split"
            ]
            == split
        ]

        triplet_subset = (
            triplet_output[
                triplet_output[
                    "split"
                ]
                == split
            ]
        )

        expected = EXPECTED_SPLITS[
            split
        ]

        actual_cases = int(
            len(case_subset)
        )

        actual_triplets = int(
            len(triplet_subset)
        )

        if actual_cases != expected[
            "cases"
        ]:
            issues.append(
                f"{split}:cases={actual_cases}"
            )

        if actual_triplets != expected[
            "valid_triplets"
        ]:
            issues.append(
                f"{split}:triplets="
                f"{actual_triplets}"
            )

        split_rows.append(
            {
                "split": split,
                "cases": actual_cases,
                "valid_triplets": (
                    actual_triplets
                ),
                "min_valid_triplets_per_case": int(
                    case_subset[
                        "valid_triplet_count"
                    ].min()
                ),
                "median_valid_triplets_per_case": (
                    float(
                        case_subset[
                            "valid_triplet_count"
                        ].median()
                    )
                ),
                "mean_valid_triplets_per_case": (
                    float(
                        case_subset[
                            "valid_triplet_count"
                        ].mean()
                    )
                ),
                "max_valid_triplets_per_case": int(
                    case_subset[
                        "valid_triplet_count"
                    ].max()
                ),
            }
        )

    split_summary = pd.DataFrame(
        split_rows
    )

    all_split_row = {
        "split": "all",
        "cases": int(
            len(case_manifest)
        ),
        "valid_triplets": int(
            len(triplet_output)
        ),
        "min_valid_triplets_per_case": int(
            case_manifest[
                "valid_triplet_count"
            ].min()
        ),
        "median_valid_triplets_per_case": (
            float(
                case_manifest[
                    "valid_triplet_count"
                ].median()
            )
        ),
        "mean_valid_triplets_per_case": (
            float(
                case_manifest[
                    "valid_triplet_count"
                ].mean()
            )
        ),
        "max_valid_triplets_per_case": int(
            case_manifest[
                "valid_triplet_count"
            ].max()
        ),
    }

    split_summary = pd.concat(
        [
            split_summary,
            pd.DataFrame(
                [
                    all_split_row,
                ]
            ),
        ],
        ignore_index=True,
    )

    geometry_summary = (
        case_manifest.groupby(
            [
                "split",
                "cache_geometry_qc",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            cases=(
                "case_key",
                "size",
            ),
            valid_triplets=(
                "valid_triplet_count",
                "sum",
            ),
        )
    )

    # --------------------------------------------------------
    # Build clean case-level JSONL.
    # --------------------------------------------------------

    triplet_lookup = {
        case_key: subset
        for case_key, subset in (
            triplet_output.groupby(
                "case_key",
                sort=False,
            )
        )
    }

    case_row_lookup = case_manifest.set_index(
        "case_key"
    )

    jsonl_lines = []

    for case_key in canonical_order:
        canonical_record = canonical_jsonl[
            case_key
        ]

        row = case_row_lookup.loc[
            case_key
        ]

        triplets = triplet_lookup[
            case_key
        ]

        triplet_records = []

        for triplet in triplets.itertuples(
            index=False
        ):
            triplet_records.append(
                {
                    "triplet_index": int(
                        triplet.triplet_index
                    ),
                    "previous_slice_index": int(
                        triplet.previous_slice_index
                    ),
                    "center_slice_index": int(
                        triplet.center_slice_index
                    ),
                    "next_slice_index": int(
                        triplet.next_slice_index
                    ),
                    "previous_z_mm": float(
                        triplet.previous_z_mm
                    ),
                    "center_z_mm": float(
                        triplet.center_z_mm
                    ),
                    "next_z_mm": float(
                        triplet.next_z_mm
                    ),
                    "previous_gap_mm": float(
                        triplet.previous_gap_mm
                    ),
                    "next_gap_mm": float(
                        triplet.next_gap_mm
                    ),
                    "reference_spacing_mm": float(
                        triplet.reference_spacing_mm
                    ),
                }
            )

        output_record = {
            "manifest_version": VERSION,
            "case_key": case_key,
            "split": row[
                "split"
            ],
            "image": {
                "storage_mode": (
                    "volume_npy"
                ),
                "volume_path": row[
                    "image_volume_path"
                ],
                "metadata_path": row[
                    "metadata_path"
                ],
                "shape": [
                    int(
                        row[
                            "image_depth"
                        ]
                    ),
                    int(
                        row[
                            "image_height"
                        ]
                    ),
                    int(
                        row[
                            "image_width"
                        ]
                    ),
                ],
                "dtype": row[
                    "image_dtype"
                ],
            },
            "triplets_25d": {
                "source": (
                    "phase4_image_valid_triplets_v1"
                ),
                "qc_policy": (
                    "official_geometry_valid_only"
                ),
                "valid_triplet_count": int(
                    row[
                        "valid_triplet_count"
                    ]
                ),
                "sampling_policy": {
                    "candidate_pool": (
                        "all_official_valid_triplets"
                    ),
                    "duplication_allowed": False,
                    "configured_windows_rule": (
                        "k=min(requested_windows,"
                        "valid_triplet_count)"
                    ),
                    "even_selection_rule": (
                        "linspace_over_sorted_"
                        "valid_triplet_ordinal"
                    ),
                },
                "items": triplet_records,
            },
            "training_supervision": (
                canonical_record[
                    "training_supervision"
                ]
            ),
        }

        jsonl_lines.append(
            json.dumps(
                output_record,
                ensure_ascii=False,
                separators=(
                    ",",
                    ":",
                ),
            )
        )

    if len(jsonl_lines) != EXPECTED_CASES:
        raise RuntimeError(
            "2.5D case JSONL row count mismatch."
        )

    # --------------------------------------------------------
    # Write outputs.
    # --------------------------------------------------------

    triplet_output.to_csv(
        OUTPUT_TRIPLETS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    case_manifest.to_csv(
        OUTPUT_CASE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    grouped.to_csv(
        OUTPUT_CASE_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    split_summary.to_csv(
        OUTPUT_SPLIT_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    geometry_summary.to_csv(
        OUTPUT_GEOMETRY_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    atomic_write_text(
        OUTPUT_CASE_JSONL,
        "\n".join(
            jsonl_lines
        )
        + "\n",
    )

    # --------------------------------------------------------
    # Re-read outputs for final consistency.
    # --------------------------------------------------------

    triplet_reloaded = pd.read_csv(
        OUTPUT_TRIPLETS_CSV,
        encoding="utf-8-sig",
        low_memory=False,
    )

    case_reloaded = pd.read_csv(
        OUTPUT_CASE_CSV,
        encoding="utf-8-sig",
        low_memory=False,
    )

    jsonl_case_order = []

    with OUTPUT_CASE_JSONL.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line in file_object:
            if not line.strip():
                continue

            record = json.loads(
                line
            )

            jsonl_case_order.append(
                record[
                    "case_key"
                ]
            )

    if len(triplet_reloaded) != (
        EXPECTED_VALID_TRIPLETS
    ):
        issues.append(
            "reloaded_triplet_count"
        )

    if len(case_reloaded) != (
        EXPECTED_CASES
    ):
        issues.append(
            "reloaded_case_count"
        )

    if jsonl_case_order != canonical_order:
        issues.append(
            "jsonl_case_order_mismatch"
        )

    primary_counts = {}

    for target in (
        EXPECTED_PRIMARY_TARGETS
    ):
        policy_row = policy[
            policy[
                "target"
            ]
            == target
        ].iloc[0]

        primary_counts[
            target
        ] = {
            "train_positive": int(
                policy_row[
                    "train_positive"
                ]
            ),
            "train_negative": int(
                policy_row[
                    "train_negative"
                ]
            ),
            "val_positive": int(
                policy_row[
                    "val_positive"
                ]
            ),
            "val_negative": int(
                policy_row[
                    "val_negative"
                ]
            ),
            "test_positive": int(
                policy_row[
                    "test_positive"
                ]
            ),
            "test_negative": int(
                policy_row[
                    "test_negative"
                ]
            ),
            "loss_mode": policy_row[
                "loss_mode"
            ],
        }

    status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    output_files_before_validation = [
        OUTPUT_TRIPLETS_CSV,
        OUTPUT_CASE_CSV,
        OUTPUT_CASE_JSONL,
        OUTPUT_CASE_SUMMARY_CSV,
        OUTPUT_SPLIT_SUMMARY_CSV,
        OUTPUT_GEOMETRY_SUMMARY_CSV,
    ]

    output_hashes = {
        path.name: sha256_file(
            path
        )
        for path in (
            output_files_before_validation
        )
    }

    validation = {
        "version": VERSION,
        "generated_utc": generated_utc,
        "status": status,
        "issues": issues,
        "inputs": {
            "canonical_training_supervision_release": (
                str(
                    CANONICAL_RELEASE_ROOT
                )
            ),
            "canonical_training_supervision_pointer": (
                str(
                    CANONICAL_POINTER
                )
            ),
            "official_valid_triplet_manifest": (
                str(
                    SOURCE_VALID_TRIPLETS
                )
            ),
            "official_full_triplet_manifest": (
                str(
                    SOURCE_FULL_TRIPLETS
                )
            ),
            "official_triplet_audit": (
                str(
                    SOURCE_TRIPLET_AUDIT
                )
            ),
        },
        "counts": {
            "cases": int(
                len(case_manifest)
            ),
            "targets": int(
                len(target_order)
            ),
            "valid_triplets": int(
                len(triplet_output)
            ),
            "invalid_triplets_excluded": 16,
            "canonical_release_files_verified": (
                int(
                    release_checksum_files
                )
            ),
            "duplicate_triplets": (
                duplicate_triplets
            ),
            "index_order_issues": (
                index_order_issues
            ),
            "missing_volume_paths": int(
                len(missing_volume_paths)
            ),
            "volume_header_issues": int(
                len(volume_header_issues)
            ),
            "triplet_bounds_issues": int(
                len(triplet_bounds_issues)
            ),
            "depth_mismatches": (
                depth_mismatch
            ),
        },
        "split_summary": (
            split_summary.to_dict(
                orient="records"
            )
        ),
        "target_order": target_order,
        "primary_targets": (
            EXPECTED_PRIMARY_TARGETS
        ),
        "primary_target_counts": (
            primary_counts
        ),
        "sampling_policy": {
            "candidate_pool": (
                "all_official_valid_triplets"
            ),
            "invalid_triplets_used": False,
            "triplet_duplication_allowed": False,
            "requested_windows_rule": (
                "k=min(requested_windows,"
                "valid_triplet_count)"
            ),
            "selection_rule": (
                "deterministic_even_selection_"
                "over_sorted_valid_triplets"
            ),
        },
        "privacy_and_input_policy": {
            "image_input_only": True,
            "report_text_used_as_model_input": (
                False
            ),
            "report_path_in_outputs": False,
            "dicom_path_in_outputs": False,
            "labels_from_canonical_weak_label_release": (
                True
            ),
        },
        "outputs": {
            "triplet_csv": str(
                OUTPUT_TRIPLETS_CSV
            ),
            "case_csv": str(
                OUTPUT_CASE_CSV
            ),
            "case_jsonl": str(
                OUTPUT_CASE_JSONL
            ),
            "case_triplet_summary": str(
                OUTPUT_CASE_SUMMARY_CSV
            ),
            "split_summary": str(
                OUTPUT_SPLIT_SUMMARY_CSV
            ),
            "geometry_summary": str(
                OUTPUT_GEOMETRY_SUMMARY_CSV
            ),
        },
        "sha256": output_hashes,
    }

    atomic_write_json(
        OUTPUT_VALIDATION_JSON,
        validation,
    )

    checksum_paths = [
        *output_files_before_validation,
        OUTPUT_VALIDATION_JSON,
    ]

    checksum_rows = []

    for path in checksum_paths:
        checksum_rows.append(
            {
                "filename": path.name,
                "absolute_path": str(
                    path
                ),
                "size_bytes": int(
                    path.stat().st_size
                ),
                "sha256": sha256_file(
                    path
                ),
            }
        )

    pd.DataFrame(
        checksum_rows
    ).to_csv(
        OUTPUT_CHECKSUMS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    pointer = {
        "version": VERSION,
        "status": status,
        "generated_utc": generated_utc,
        "primary_case_training_input": str(
            OUTPUT_CASE_JSONL
        ),
        "triplet_index": str(
            OUTPUT_TRIPLETS_CSV
        ),
        "case_manifest": str(
            OUTPUT_CASE_CSV
        ),
        "validation": str(
            OUTPUT_VALIDATION_JSON
        ),
        "checksums": str(
            OUTPUT_CHECKSUMS_CSV
        ),
        "canonical_supervision_release": str(
            CANONICAL_RELEASE_ROOT
        ),
    }

    atomic_write_json(
        OUTPUT_POINTER,
        pointer,
    )

    print()
    print("=" * 108)
    print(
        " Phase 4 Official 2.5D Training "
        "Manifest Summary"
    )
    print("=" * 108)
    print(
        f"Validation status             : "
        f"{status}"
    )
    print(
        f"Cases                         : "
        f"{len(case_manifest)}"
    )
    print(
        f"Targets                       : "
        f"{len(target_order)}"
    )
    print(
        f"Official valid triplets       : "
        f"{len(triplet_output)}"
    )
    print(
        "Official invalid excluded     : 16"
    )
    print(
        f"Duplicate triplets            : "
        f"{duplicate_triplets}"
    )
    print(
        f"Index-order issues            : "
        f"{index_order_issues}"
    )
    print(
        f"Missing volume paths          : "
        f"{len(missing_volume_paths)}"
    )
    print(
        f"Volume-header issues          : "
        f"{len(volume_header_issues)}"
    )
    print(
        f"Triplet-bounds issues         : "
        f"{len(triplet_bounds_issues)}"
    )
    print(
        f"Depth mismatches              : "
        f"{depth_mismatch}"
    )
    print(
        "Triplet duplication allowed  : false"
    )
    print(
        "Report/DICOM paths in output : 0"
    )
    print()
    print(
        f"Triplets  : {OUTPUT_TRIPLETS_CSV}"
    )
    print(
        f"Cases CSV : {OUTPUT_CASE_CSV}"
    )
    print(
        f"Cases JSON: {OUTPUT_CASE_JSONL}"
    )
    print(
        f"Validation: {OUTPUT_VALIDATION_JSON}"
    )
    print(
        f"Checksums : {OUTPUT_CHECKSUMS_CSV}"
    )
    print(
        f"Pointer   : {OUTPUT_POINTER}"
    )
    print("=" * 108)

    if status != "PASSED":
        raise RuntimeError(
            "2.5D training manifest validation "
            "failed: "
            + " | ".join(
                issues
            )
        )


if __name__ == "__main__":
    main()
