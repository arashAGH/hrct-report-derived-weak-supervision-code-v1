#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

MANIFEST_ROOT = (
    PHASE4
    / "02_trainready_dataset"
    / "manifests"
)

AUDIT_SOURCE_ROOT = (
    PHASE4
    / "02_trainready_dataset"
    / "audits"
)

OUTPUT_ROOT = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "audits"
    / "official_triplet_manifest_v1"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

FULL_TRIPLET_MANIFEST = (
    MANIFEST_ROOT
    / "phase4_triplet_manifest_v1.csv"
)

VALID_TRIPLET_MANIFEST = (
    MANIFEST_ROOT
    / "phase4_image_valid_triplets_v1.csv"
)

CASE_MANIFEST = (
    MANIFEST_ROOT
    / "phase4_case_manifest_v1.csv"
)

BUILD_SUMMARY = (
    AUDIT_SOURCE_ROOT
    / "triplet_manifest_build_summary_v1.json"
)

INVALID_ROWS_CSV = (
    OUTPUT_ROOT
    / "official_invalid_triplets_v1.csv"
)

INVALID_CASE_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "official_invalid_triplet_case_summary_v1.csv"
)

QC_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "official_triplet_qc_summary_v1.csv"
)

SPLIT_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "official_triplet_split_summary_v1.csv"
)

CASE_CONSISTENCY_CSV = (
    OUTPUT_ROOT
    / "official_triplet_case_consistency_v1.csv"
)

VALID_MANIFEST_MISMATCHES_CSV = (
    OUTPUT_ROOT
    / "official_valid_manifest_mismatches_v1.csv"
)

SUMMARY_JSON = (
    OUTPUT_ROOT
    / "official_triplet_manifest_audit_summary_v1.json"
)

REPORT_TXT = (
    OUTPUT_ROOT
    / "official_triplet_manifest_audit_report_v1.txt"
)


EXPECTED_CASES = 1992
EXPECTED_SLICES = 77756
EXPECTED_ALL_TRIPLETS = 73772
EXPECTED_VALID_TRIPLETS = 73756
EXPECTED_INVALID_TRIPLETS = 16

EXPECTED_SPLIT_CASES = {
    "train": 1393,
    "val": 298,
    "test": 301,
}


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_csv(path):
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


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def normalize_bool(value):
    text = str(
        value
    ).strip().lower()

    if text in {
        "true",
        "1",
        "yes",
        "y",
        "valid",
    }:
        return True

    if text in {
        "false",
        "0",
        "no",
        "n",
        "invalid",
    }:
        return False

    raise ValueError(
        f"Unrecognized boolean value: {value!r}"
    )


def to_int_series(data, column):
    return pd.to_numeric(
        data[column],
        errors="raise",
    ).astype(
        int
    )


def canonical_key_frame(data):
    key_columns = [
        "case_id",
        "split",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    ]

    missing = [
        column
        for column in key_columns
        if column not in data.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing triplet key columns: {missing}"
        )

    output = data[
        key_columns
    ].copy()

    for column in [
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    ]:
        output[column] = pd.to_numeric(
            output[column],
            errors="raise",
        ).astype(
            int
        )

    return output


def records_to_set(data):
    return {
        tuple(row)
        for row in data.itertuples(
            index=False,
            name=None,
        )
    }


def main():
    print()
    print("=" * 104)
    print(
        " Phase 4 Official 2.5D Triplet Manifest Audit v1"
    )
    print("=" * 104)

    issues = []

    build_summary = read_json(
        BUILD_SUMMARY
    )

    full = read_csv(
        FULL_TRIPLET_MANIFEST
    )

    valid_file = read_csv(
        VALID_TRIPLET_MANIFEST
    )

    cases = read_csv(
        CASE_MANIFEST
    )

    required_full_columns = [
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
        "spacing_tolerance_mm",
        "unique_slice_paths",
        "local_spacing_valid",
        "valid_triplet",
        "triplet_qc",
    ]

    missing_full = [
        column
        for column in required_full_columns
        if column not in full.columns
    ]

    if missing_full:
        raise RuntimeError(
            "Full triplet manifest missing columns: "
            f"{missing_full}"
        )

    required_valid_columns = [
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

    missing_valid = [
        column
        for column in required_valid_columns
        if column not in valid_file.columns
    ]

    if missing_valid:
        raise RuntimeError(
            "Valid image triplet manifest missing columns: "
            f"{missing_valid}"
        )

    full["valid_triplet_bool"] = [
        normalize_bool(
            value
        )
        for value in full[
            "valid_triplet"
        ]
    ]

    full["local_spacing_valid_bool"] = [
        normalize_bool(
            value
        )
        for value in full[
            "local_spacing_valid"
        ]
    ]

    full["unique_slice_paths_bool"] = [
        normalize_bool(
            value
        )
        for value in full[
            "unique_slice_paths"
        ]
    ]

    for column in [
        "triplet_index",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    ]:
        full[
            f"{column}_int"
        ] = to_int_series(
            full,
            column,
        )

    valid_rows = full[
        full["valid_triplet_bool"]
    ].copy()

    invalid_rows = full[
        ~full["valid_triplet_bool"]
    ].copy()

    # --------------------------------------------------------
    # Structural index checks.
    # --------------------------------------------------------

    invalid_index_order = full[
        ~(
            (
                full[
                    "center_slice_index_int"
                ]
                == full[
                    "previous_slice_index_int"
                ]
                + 1
            )
            & (
                full[
                    "next_slice_index_int"
                ]
                == full[
                    "center_slice_index_int"
                ]
                + 1
            )
        )
    ]

    repeated_slice_rows = full[
        ~full[
            "unique_slice_paths_bool"
        ]
    ]

    # --------------------------------------------------------
    # Compare official valid-only file with valid rows in full
    # manifest using stable triplet identity.
    # --------------------------------------------------------

    valid_keys_from_full = canonical_key_frame(
        valid_rows
    )

    valid_keys_from_file = canonical_key_frame(
        valid_file
    )

    set_from_full = records_to_set(
        valid_keys_from_full
    )

    set_from_file = records_to_set(
        valid_keys_from_file
    )

    missing_from_valid_file = (
        set_from_full
        - set_from_file
    )

    unexpected_in_valid_file = (
        set_from_file
        - set_from_full
    )

    mismatch_rows = []

    for row in sorted(
        missing_from_valid_file
    ):
        mismatch_rows.append(
            {
                "mismatch_type": (
                    "missing_from_image_valid_manifest"
                ),
                "case_id": row[0],
                "split": row[1],
                "previous_slice_index": row[2],
                "center_slice_index": row[3],
                "next_slice_index": row[4],
            }
        )

    for row in sorted(
        unexpected_in_valid_file
    ):
        mismatch_rows.append(
            {
                "mismatch_type": (
                    "unexpected_in_image_valid_manifest"
                ),
                "case_id": row[0],
                "split": row[1],
                "previous_slice_index": row[2],
                "center_slice_index": row[3],
                "next_slice_index": row[4],
            }
        )

    pd.DataFrame(
        mismatch_rows,
        columns=[
            "mismatch_type",
            "case_id",
            "split",
            "previous_slice_index",
            "center_slice_index",
            "next_slice_index",
        ],
    ).to_csv(
        VALID_MANIFEST_MISMATCHES_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Verify actual NPY cache paths in valid manifest.
    # --------------------------------------------------------

    unique_cache_paths = sorted(
        {
            value
            for value in valid_file[
                "hu384_npy_path"
            ]
            if str(value).strip()
        }
    )

    missing_cache_paths = [
        path
        for path in unique_cache_paths
        if not Path(
            path
        ).exists()
    ]

    # --------------------------------------------------------
    # Case-level counts.
    # --------------------------------------------------------

    required_case_columns = [
        "case_id",
        "split",
        "slice_count",
        "triplet_count",
        "valid_triplet_count",
        "invalid_triplet_count",
    ]

    missing_case_columns = [
        column
        for column in required_case_columns
        if column not in cases.columns
    ]

    if missing_case_columns:
        raise RuntimeError(
            "Case manifest missing columns: "
            f"{missing_case_columns}"
        )

    for column in [
        "slice_count",
        "triplet_count",
        "valid_triplet_count",
        "invalid_triplet_count",
    ]:
        cases[
            f"{column}_int"
        ] = to_int_series(
            cases,
            column,
        )

    grouped = (
        full.groupby(
            [
                "case_id",
                "split",
            ],
            as_index=False,
        )
        .agg(
            actual_triplet_count=(
                "triplet_index",
                "size",
            ),
            actual_valid_triplet_count=(
                "valid_triplet_bool",
                "sum",
            ),
        )
    )

    grouped[
        "actual_invalid_triplet_count"
    ] = (
        grouped[
            "actual_triplet_count"
        ]
        - grouped[
            "actual_valid_triplet_count"
        ]
    )

    case_check = cases.merge(
        grouped,
        on=[
            "case_id",
            "split",
        ],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    case_check[
        "expected_d_minus_2"
    ] = (
        case_check[
            "slice_count_int"
        ]
        - 2
    )

    case_check[
        "manifest_counts_match"
    ] = (
        (
            case_check["_merge"]
            == "both"
        )
        & (
            case_check[
                "triplet_count_int"
            ]
            == case_check[
                "expected_d_minus_2"
            ]
        )
        & (
            case_check[
                "triplet_count_int"
            ]
            == case_check[
                "actual_triplet_count"
            ]
        )
        & (
            case_check[
                "valid_triplet_count_int"
            ]
            == case_check[
                "actual_valid_triplet_count"
            ]
        )
        & (
            case_check[
                "invalid_triplet_count_int"
            ]
            == case_check[
                "actual_invalid_triplet_count"
            ]
        )
    )

    case_check.to_csv(
        CASE_CONSISTENCY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    inconsistent_cases = case_check[
        ~case_check[
            "manifest_counts_match"
        ]
    ].copy()

    # --------------------------------------------------------
    # Invalid triplet outputs.
    # --------------------------------------------------------

    invalid_output_columns = [
        column
        for column in required_full_columns
        if column in invalid_rows.columns
    ]

    invalid_rows[
        invalid_output_columns
    ].sort_values(
        [
            "split",
            "case_id",
            "triplet_index",
        ]
    ).to_csv(
        INVALID_ROWS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    invalid_case_summary = (
        invalid_rows.groupby(
            [
                "case_id",
                "split",
                "triplet_qc",
            ],
            as_index=False,
        )
        .agg(
            invalid_triplets=(
                "triplet_index",
                "size",
            ),
            first_center_slice_index=(
                "center_slice_index_int",
                "min",
            ),
            last_center_slice_index=(
                "center_slice_index_int",
                "max",
            ),
        )
        .sort_values(
            [
                "split",
                "case_id",
                "triplet_qc",
            ]
        )
    )

    invalid_case_summary.to_csv(
        INVALID_CASE_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    qc_summary = (
        full.groupby(
            [
                "valid_triplet_bool",
                "triplet_qc",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            triplets=(
                "triplet_index",
                "size",
            ),
            cases=(
                "case_id",
                "nunique",
            ),
        )
        .sort_values(
            [
                "valid_triplet_bool",
                "triplets",
            ],
            ascending=[
                True,
                False,
            ],
        )
    )

    qc_summary.to_csv(
        QC_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    split_rows = []

    for split in [
        "train",
        "val",
        "test",
    ]:
        subset = full[
            full["split"]
            == split
        ]

        valid_subset = subset[
            subset[
                "valid_triplet_bool"
            ]
        ]

        invalid_subset = subset[
            ~subset[
                "valid_triplet_bool"
            ]
        ]

        split_rows.append(
            {
                "split": split,
                "cases": int(
                    subset[
                        "case_id"
                    ].nunique()
                ),
                "all_triplets": int(
                    len(subset)
                ),
                "valid_triplets": int(
                    len(valid_subset)
                ),
                "invalid_triplets": int(
                    len(invalid_subset)
                ),
                "cases_with_invalid_triplets": int(
                    invalid_subset[
                        "case_id"
                    ].nunique()
                ),
            }
        )

    split_summary = pd.DataFrame(
        split_rows
    )

    split_summary.to_csv(
        SPLIT_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Final validation.
    # --------------------------------------------------------

    if len(cases) != EXPECTED_CASES:
        issues.append(
            f"case_count={len(cases)}"
        )

    total_slices = int(
        cases[
            "slice_count_int"
        ].sum()
    )

    if total_slices != EXPECTED_SLICES:
        issues.append(
            f"slice_count={total_slices}"
        )

    if len(full) != EXPECTED_ALL_TRIPLETS:
        issues.append(
            f"all_triplets={len(full)}"
        )

    if len(valid_rows) != EXPECTED_VALID_TRIPLETS:
        issues.append(
            f"valid_triplets={len(valid_rows)}"
        )

    if len(invalid_rows) != EXPECTED_INVALID_TRIPLETS:
        issues.append(
            f"invalid_triplets={len(invalid_rows)}"
        )

    if len(valid_file) != EXPECTED_VALID_TRIPLETS:
        issues.append(
            f"image_valid_triplets={len(valid_file)}"
        )

    if mismatch_rows:
        issues.append(
            f"valid_manifest_mismatches="
            f"{len(mismatch_rows)}"
        )

    if missing_cache_paths:
        issues.append(
            f"missing_cache_paths="
            f"{len(missing_cache_paths)}"
        )

    if len(inconsistent_cases):
        issues.append(
            f"inconsistent_cases="
            f"{len(inconsistent_cases)}"
        )

    if len(invalid_index_order):
        issues.append(
            f"index_order_issues="
            f"{len(invalid_index_order)}"
        )

    split_case_counts = {
        row["split"]: int(
            row["cases"]
        )
        for _, row in (
            split_summary.iterrows()
        )
    }

    if split_case_counts != (
        EXPECTED_SPLIT_CASES
    ):
        issues.append(
            "split_case_counts_changed"
        )

    status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    invalid_reason_counts = {
        str(key): int(value)
        for key, value in (
            invalid_rows[
                "triplet_qc"
            ]
            .value_counts(
                dropna=False
            )
            .items()
        )
    }

    summary = {
        "version": (
            "phase4_official_triplet_manifest_audit_v1"
        ),
        "generated_utc": utc_now(),
        "status": status,
        "issues": issues,
        "inputs": {
            "full_triplet_manifest": str(
                FULL_TRIPLET_MANIFEST
            ),
            "valid_image_triplet_manifest": str(
                VALID_TRIPLET_MANIFEST
            ),
            "case_manifest": str(
                CASE_MANIFEST
            ),
            "build_summary": str(
                BUILD_SUMMARY
            ),
        },
        "counts": {
            "cases": int(
                len(cases)
            ),
            "slices": total_slices,
            "all_triplets": int(
                len(full)
            ),
            "valid_triplets": int(
                len(valid_rows)
            ),
            "invalid_triplets": int(
                len(invalid_rows)
            ),
            "valid_image_manifest_rows": int(
                len(valid_file)
            ),
            "valid_manifest_mismatches": int(
                len(mismatch_rows)
            ),
            "unique_cache_paths": int(
                len(unique_cache_paths)
            ),
            "missing_cache_paths": int(
                len(missing_cache_paths)
            ),
            "cases_with_invalid_triplets": int(
                invalid_rows[
                    "case_id"
                ].nunique()
            ),
            "repeated_slice_triplets": int(
                len(repeated_slice_rows)
            ),
            "index_order_issues": int(
                len(invalid_index_order)
            ),
            "case_consistency_issues": int(
                len(inconsistent_cases)
            ),
        },
        "invalid_reason_counts": (
            invalid_reason_counts
        ),
        "split_summary": (
            split_summary.to_dict(
                orient="records"
            )
        ),
        "build_summary_content": (
            build_summary
        ),
        "outputs": {
            "invalid_rows": str(
                INVALID_ROWS_CSV
            ),
            "invalid_case_summary": str(
                INVALID_CASE_SUMMARY_CSV
            ),
            "qc_summary": str(
                QC_SUMMARY_CSV
            ),
            "split_summary": str(
                SPLIT_SUMMARY_CSV
            ),
            "case_consistency": str(
                CASE_CONSISTENCY_CSV
            ),
            "valid_manifest_mismatches": str(
                VALID_MANIFEST_MISMATCHES_CSV
            ),
            "report": str(
                REPORT_TXT
            ),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "=" * 104,
        "OFFICIAL 2.5D TRIPLET MANIFEST AUDIT",
        "=" * 104,
        "",
        f"Status: {status}",
        f"Cases: {len(cases)}",
        f"Slices: {total_slices}",
        f"All theoretical triplets: {len(full)}",
        f"Valid triplets: {len(valid_rows)}",
        f"Invalid triplets: {len(invalid_rows)}",
        (
            "Cases containing invalid triplets: "
            f"{invalid_rows['case_id'].nunique()}"
        ),
        (
            "Valid-manifest mismatches: "
            f"{len(mismatch_rows)}"
        ),
        (
            "Missing HU-384 cache paths: "
            f"{len(missing_cache_paths)}"
        ),
        (
            "Case-level consistency issues: "
            f"{len(inconsistent_cases)}"
        ),
        "",
        "Invalid reason counts:",
    ]

    for reason, count in (
        invalid_reason_counts.items()
    ):
        report_lines.append(
            f"- {reason}: {count}"
        )

    report_lines.extend(
        [
            "",
            "Split summary:",
        ]
    )

    for row in split_rows:
        report_lines.append(
            f"- {row['split']}: "
            f"cases={row['cases']}, "
            f"all={row['all_triplets']}, "
            f"valid={row['valid_triplets']}, "
            f"invalid={row['invalid_triplets']}, "
            f"cases_with_invalid="
            f"{row['cases_with_invalid_triplets']}"
        )

    report_lines.extend(
        [
            "",
            "Invalid triplets:",
        ]
    )

    for _, row in invalid_rows.sort_values(
        [
            "split",
            "case_id",
            "triplet_index_int",
        ]
    ).iterrows():
        report_lines.append(
            f"- {row['case_id']} | "
            f"split={row['split']} | "
            f"triplet_index={row['triplet_index']} | "
            f"indices="
            f"[{row['previous_slice_index']},"
            f"{row['center_slice_index']},"
            f"{row['next_slice_index']}] | "
            f"gaps="
            f"[{row['previous_gap_mm']},"
            f"{row['next_gap_mm']}] | "
            f"reference_spacing="
            f"{row['reference_spacing_mm']} | "
            f"qc={row['triplet_qc']}"
        )

    report_lines.extend(
        [
            "",
            "Issues:",
        ]
    )

    if issues:
        for issue in issues:
            report_lines.append(
                f"- {issue}"
            )
    else:
        report_lines.append(
            "- none"
        )

    REPORT_TXT.write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"Status                       : {status}"
    )
    print(
        f"Cases                        : {len(cases)}"
    )
    print(
        f"Slices                       : {total_slices}"
    )
    print(
        f"All triplets                 : {len(full)}"
    )
    print(
        f"Valid triplets               : {len(valid_rows)}"
    )
    print(
        f"Invalid triplets             : {len(invalid_rows)}"
    )
    print(
        "Cases with invalid triplets  : "
        f"{invalid_rows['case_id'].nunique()}"
    )
    print(
        f"Valid-manifest mismatches    : "
        f"{len(mismatch_rows)}"
    )
    print(
        f"Missing cache paths          : "
        f"{len(missing_cache_paths)}"
    )
    print(
        f"Case consistency issues      : "
        f"{len(inconsistent_cases)}"
    )
    print(
        f"Repeated-slice triplets      : "
        f"{len(repeated_slice_rows)}"
    )
    print(
        f"Index-order issues           : "
        f"{len(invalid_index_order)}"
    )
    print()
    print(
        "Invalid reasons:"
    )

    for reason, count in (
        invalid_reason_counts.items()
    ):
        print(
            f"  {reason}: {count}"
        )

    print()
    print(f"Summary: {SUMMARY_JSON}")
    print(f"Invalid: {INVALID_ROWS_CSV}")
    print(f"Cases  : {INVALID_CASE_SUMMARY_CSV}")
    print(f"QC     : {QC_SUMMARY_CSV}")
    print(f"Splits : {SPLIT_SUMMARY_CSV}")
    print(f"Report : {REPORT_TXT}")
    print("=" * 104)

    if status != "PASSED":
        raise RuntimeError(
            "Official triplet manifest audit failed: "
            + " | ".join(
                issues
            )
        )


if __name__ == "__main__":
    main()
