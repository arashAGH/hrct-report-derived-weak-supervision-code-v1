#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

TRAINREADY = (
    PHASE4
    / "02_trainready_dataset"
)

MANIFEST_DIR = (
    TRAINREADY
    / "manifests"
)

AUDIT_DIR = (
    TRAINREADY
    / "audits"
    / "hu384_pilot_v1"
)

CASE_MANIFEST = (
    MANIFEST_DIR
    / "phase4_case_manifest_v1.csv"
)

TRIPLET_MANIFEST = (
    MANIFEST_DIR
    / "phase4_triplet_manifest_v1.csv"
)

SELECTION_CSV = (
    AUDIT_DIR
    / "pilot_case_selection_v1.csv"
)

RESULTS_CSV = (
    AUDIT_DIR
    / "hu384_pilot_case_results_v1.csv"
)

ERRORS_CSV = (
    AUDIT_DIR
    / "hu384_pilot_errors_v1.csv"
)

BUILD_SUMMARY_JSON = (
    AUDIT_DIR
    / "hu384_pilot_build_summary_v1.json"
)

CASE_VALIDATION_CSV = (
    AUDIT_DIR
    / "hu384_pilot_validation_cases_v1.csv"
)

VALIDATION_JSON = (
    AUDIT_DIR
    / "hu384_pilot_validation_v1.json"
)


EXPECTED_TOTAL_CASES = 60
EXPECTED_CASES_PER_SPLIT = 20
EXPECTED_SHAPE = (384, 384)
EXPECTED_DTYPE = np.dtype("int16")

EXPECTED_SPLITS = {
    "train": 20,
    "val": 20,
    "test": 20,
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
            f"Required file is missing: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def main() -> None:
    print()
    print("=" * 72)
    print(
        " Phase 4 HU 384 Pilot Validation v1"
    )
    print("=" * 72)

    required_files = [
        CASE_MANIFEST,
        TRIPLET_MANIFEST,
        SELECTION_CSV,
        RESULTS_CSV,
        ERRORS_CSV,
        BUILD_SUMMARY_JSON,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required pilot output is missing: {path}"
            )

    case_manifest_df = read_csv(
        CASE_MANIFEST
    )

    triplet_df = read_csv(
        TRIPLET_MANIFEST
    )

    selection_df = read_csv(
        SELECTION_CSV
    )

    results_df = read_csv(
        RESULTS_CSV
    )

    errors_df = read_csv(
        ERRORS_CSV
    )

    build_summary = json.loads(
        BUILD_SUMMARY_JSON.read_text(
            encoding="utf-8"
        )
    )

    issues = []
    global_warnings = []
    case_rows = []

    # -------------------------------------------------------------------------
    # Selection and split validation
    # -------------------------------------------------------------------------

    if len(selection_df) != EXPECTED_TOTAL_CASES:
        issues.append(
            f"Selected cases = {len(selection_df)}, "
            f"expected = {EXPECTED_TOTAL_CASES}"
        )

    if selection_df["case_id"].duplicated().any():
        issues.append(
            "Duplicate case IDs exist in the pilot selection."
        )

    split_counts = (
        selection_df["split"]
        .astype(str)
        .str.lower()
        .value_counts()
        .to_dict()
    )

    for split, expected_count in EXPECTED_SPLITS.items():
        actual_count = int(
            split_counts.get(
                split,
                0,
            )
        )

        if actual_count != expected_count:
            issues.append(
                f"{split} cases = {actual_count}, "
                f"expected = {expected_count}"
            )

    # -------------------------------------------------------------------------
    # Build errors and result status
    # -------------------------------------------------------------------------

    if len(errors_df) > 0:
        issues.append(
            f"{len(errors_df)} preprocessing errors "
            "were recorded."
        )

    successful_df = results_df[
        results_df["status"]
        .astype(str)
        .str.lower()
        == "ok"
    ].copy()

    if len(successful_df) != EXPECTED_TOTAL_CASES:
        issues.append(
            f"Successful cached cases = {len(successful_df)}, "
            f"expected = {EXPECTED_TOTAL_CASES}"
        )

    case_lookup = {
        str(row["case_id"]): row
        for _, row in case_manifest_df.iterrows()
    }

    total_bytes = 0
    total_slices = 0

    global_hu_min = None
    global_hu_max = None

    full_frame_fallback_cases = 0
    warning_cases = 0

    # -------------------------------------------------------------------------
    # Validate every cached case
    # -------------------------------------------------------------------------

    for _, result_row in successful_df.iterrows():
        case_id = str(
            result_row["case_id"]
        )

        split = str(
            result_row["split"]
        ).lower()

        npy_path = Path(
            str(
                result_row["npy_path"]
            )
        )

        metadata_path = Path(
            str(
                result_row["metadata_path"]
            )
        )

        preview_path = Path(
            str(
                result_row["preview_path"]
            )
        )

        case_issues = []
        case_warnings = []

        if case_id not in case_lookup:
            case_issues.append(
                "case_missing_from_case_manifest"
            )

        if not npy_path.exists():
            case_issues.append(
                "missing_npy"
            )

            case_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "status": "failed",
                    "issues": "|".join(
                        case_issues
                    ),
                    "warnings": "",
                }
            )

            continue

        if not metadata_path.exists():
            case_issues.append(
                "missing_metadata_json"
            )

        if not preview_path.exists():
            case_issues.append(
                "missing_preview_png"
            )

        try:
            volume = np.load(
                npy_path,
                mmap_mode="r",
                allow_pickle=False,
            )
        except Exception as exc:
            case_issues.append(
                f"npy_load_error:{exc}"
            )

            case_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "status": "failed",
                    "issues": "|".join(
                        case_issues
                    ),
                    "warnings": "",
                }
            )

            continue

        expected_slice_count = None

        if case_id in case_lookup:
            expected_slice_count = int(
                float(
                    case_lookup[
                        case_id
                    ]["slice_count"]
                )
            )

        if volume.ndim != 3:
            case_issues.append(
                "cached_array_not_3d"
            )

        if (
            volume.ndim == 3
            and tuple(
                volume.shape[1:]
            )
            != EXPECTED_SHAPE
        ):
            case_issues.append(
                "incorrect_spatial_shape"
            )

        if (
            expected_slice_count is not None
            and int(volume.shape[0])
            != expected_slice_count
        ):
            case_issues.append(
                "incorrect_slice_count"
            )

        if volume.dtype != EXPECTED_DTYPE:
            case_issues.append(
                "incorrect_dtype"
            )

        case_min = int(
            volume.min()
        )

        case_max = int(
            volume.max()
        )

        if case_min < -5000:
            case_warnings.append(
                "very_low_hu_value"
            )

        if case_max > 20000:
            case_warnings.append(
                "very_high_hu_value"
            )

        global_hu_min = (
            case_min
            if global_hu_min is None
            else min(
                global_hu_min,
                case_min,
            )
        )

        global_hu_max = (
            case_max
            if global_hu_max is None
            else max(
                global_hu_max,
                case_max,
            )
        )

        case_triplets = triplet_df[
            triplet_df["case_id"]
            .astype(str)
            == case_id
        ].copy()

        if len(case_triplets) == 0:
            case_issues.append(
                "case_has_no_triplets"
            )
        else:
            valid_triplets = case_triplets[
                case_triplets[
                    "valid_triplet"
                ].map(bool_value)
            ].copy()

            index_columns = [
                "previous_slice_index",
                "center_slice_index",
                "next_slice_index",
            ]

            all_indices = pd.to_numeric(
                valid_triplets[
                    index_columns
                ].stack(),
                errors="coerce",
            ).dropna()

            if len(all_indices) > 0:
                minimum_index = int(
                    all_indices.min()
                )

                maximum_index = int(
                    all_indices.max()
                )

                if minimum_index < 0:
                    case_issues.append(
                        "negative_triplet_index"
                    )

                if maximum_index >= volume.shape[0]:
                    case_issues.append(
                        "triplet_index_out_of_range"
                    )

        crop_fraction = float(
            result_row.get(
                "crop_area_fraction",
                1.0,
            )
        )

        if crop_fraction < 0.45:
            case_warnings.append(
                "potentially_aggressive_crop"
            )

        if crop_fraction > 1.0:
            case_issues.append(
                "invalid_crop_fraction"
            )

        fallback_full_frame = bool_value(
            result_row.get(
                "fallback_full_frame",
                False,
            )
        )

        if fallback_full_frame:
            full_frame_fallback_cases += 1
            case_warnings.append(
                "full_frame_crop_fallback"
            )

        if case_warnings:
            warning_cases += 1

        npy_bytes = int(
            npy_path.stat().st_size
        )

        total_bytes += npy_bytes
        total_slices += int(
            volume.shape[0]
        )

        case_rows.append(
            {
                "case_id": case_id,
                "split": split,
                "status": (
                    "passed"
                    if not case_issues
                    else "failed"
                ),
                "shape": "x".join(
                    str(value)
                    for value in volume.shape
                ),
                "dtype": str(
                    volume.dtype
                ),
                "slice_count": int(
                    volume.shape[0]
                ),
                "hu_min": case_min,
                "hu_max": case_max,
                "crop_area_fraction": (
                    crop_fraction
                ),
                "fallback_full_frame": (
                    fallback_full_frame
                ),
                "npy_bytes": npy_bytes,
                "issues": "|".join(
                    case_issues
                ),
                "warnings": "|".join(
                    case_warnings
                ),
            }
        )

    case_validation_df = pd.DataFrame(
        case_rows
    )

    case_validation_df.to_csv(
        CASE_VALIDATION_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    failed_case_count = int(
        (
            case_validation_df["status"]
            == "failed"
        ).sum()
    )

    if failed_case_count > 0:
        issues.append(
            f"{failed_case_count} cached cases "
            "failed validation."
        )

    estimated_full_cache_gib = None

    if total_slices > 0:
        bytes_per_slice = (
            total_bytes
            / total_slices
        )

        estimated_full_cache_gib = (
            bytes_per_slice
            * 77756
            / (
                1024 ** 3
            )
        )

    selected_special_cases = int(
        selection_df[
            "is_special"
        ].map(bool_value).sum()
    )

    selected_irregular_cases = int(
        selection_df[
            "irregular_spacing"
        ].map(bool_value).sum()
    )

    rows_numeric = pd.to_numeric(
        selection_df["rows"],
        errors="coerce",
    )

    columns_numeric = pd.to_numeric(
        selection_df["columns"],
        errors="coerce",
    )

    selected_non512_cases = int(
        (
            (rows_numeric != 512)
            | (columns_numeric != 512)
        ).sum()
    )

    if warning_cases > 0:
        global_warnings.append(
            f"{warning_cases} cases have "
            "non-fatal QC warnings."
        )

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
            "selected_cases": int(
                len(selection_df)
            ),
            "successful_cached_cases": int(
                len(successful_df)
            ),
            "validated_cases": int(
                len(case_validation_df)
            ),
            "failed_validation_cases": (
                failed_case_count
            ),
            "warning_cases": (
                warning_cases
            ),
            "selected_special_cases": (
                selected_special_cases
            ),
            "selected_irregular_cases": (
                selected_irregular_cases
            ),
            "selected_non512_cases": (
                selected_non512_cases
            ),
            "cached_real_slices": (
                total_slices
            ),
            "full_frame_fallback_cases": (
                full_frame_fallback_cases
            ),
        },
        "split_counts": {
            str(key): int(value)
            for key, value
            in split_counts.items()
        },
        "cache": {
            "total_pilot_bytes": (
                total_bytes
            ),
            "estimated_full_cache_gib": (
                estimated_full_cache_gib
            ),
            "output_resolution": [
                384,
                384,
            ],
            "output_dtype": "int16",
            "global_hu_min": (
                global_hu_min
            ),
            "global_hu_max": (
                global_hu_max
            ),
        },
        "issues": issues,
        "warnings": global_warnings,
        "build_summary": build_summary,
        "outputs": {
            "case_validation_csv": str(
                CASE_VALIDATION_CSV
            ),
        },
    }

    VALIDATION_JSON.write_text(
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
        " Phase 4 HU 384 Pilot Validation Summary"
    )
    print("=" * 72)
    print(
        f"Validation status          : "
        f"{status}"
    )
    print(
        f"Selected cases             : "
        f"{len(selection_df)}"
    )
    print(
        f"Successful cached cases    : "
        f"{len(successful_df)}"
    )
    print(
        f"Failed validation cases    : "
        f"{failed_case_count}"
    )
    print(
        f"Cases with warnings        : "
        f"{warning_cases}"
    )
    print(
        f"Selected special cases     : "
        f"{selected_special_cases}"
    )
    print(
        f"Selected irregular cases   : "
        f"{selected_irregular_cases}"
    )
    print(
        f"Selected non-512 cases     : "
        f"{selected_non512_cases}"
    )
    print(
        f"Cached real slices         : "
        f"{total_slices}"
    )
    print(
        f"Full-frame fallback cases  : "
        f"{full_frame_fallback_cases}"
    )
    print(
        f"Global cached HU range     : "
        f"{global_hu_min} to {global_hu_max}"
    )
    print(
        f"Split counts               : "
        f"{split_counts}"
    )

    if estimated_full_cache_gib is not None:
        print(
            f"Estimated full cache GiB   : "
            f"{estimated_full_cache_gib:.3f}"
        )

    if issues:
        print()
        print("Validation issues:")

        for issue in issues:
            print(
                f"  - {issue}"
            )

    if global_warnings:
        print()
        print("Validation warnings:")

        for warning in global_warnings:
            print(
                f"  - {warning}"
            )

    print()
    print(
        f"Validation report: "
        f"{VALIDATION_JSON}"
    )
    print("=" * 72)

    if status != "PASSED":
        raise RuntimeError(
            "HU 384 pilot validation failed."
        )

    print()
    print(
        "Phase 4 HU 384 pilot validation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
