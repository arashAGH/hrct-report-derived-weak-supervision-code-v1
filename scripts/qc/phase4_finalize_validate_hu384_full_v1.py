#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
import os
import re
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

CASE_MANIFEST = (
    MANIFEST_DIR
    / "phase4_case_manifest_v1.csv"
)

FULL_ROOT = (
    TRAINREADY
    / "hu_slices_384"
)

CACHE_DIR = (
    FULL_ROOT
    / "cases"
)

METADATA_DIR = (
    FULL_ROOT
    / "metadata"
)

PREVIEW_DIR = (
    FULL_ROOT
    / "previews_qc"
)

AUDIT_DIR = (
    TRAINREADY
    / "audits"
    / "hu384_full_v1"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CACHE_MANIFEST_OUTPUT = (
    MANIFEST_DIR
    / "phase4_hu384_cache_manifest_v1.csv"
)

CASE_VALIDATION_OUTPUT = (
    AUDIT_DIR
    / "hu384_full_final_validation_cases_v1.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "hu384_full_final_validation_v1.json"
)


EXPECTED_CASES = 1992
EXPECTED_SLICES = 77756

EXPECTED_SPLITS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_HEIGHT = 384
EXPECTED_WIDTH = 384
EXPECTED_DTYPE = np.dtype("int16")


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_name(
    value: str,
) -> str:
    return re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value),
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


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temporary_path = Path(
        str(path) + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(
        temporary_path,
        path,
    )


def main() -> None:
    print()
    print("=" * 76)
    print(
        " Phase 4 Full HU 384 Finalization and Validation v1"
    )
    print("=" * 76)

    case_df = read_csv(
        CASE_MANIFEST
    )

    if len(case_df) != EXPECTED_CASES:
        raise RuntimeError(
            f"Case manifest has {len(case_df)} cases; "
            f"expected {EXPECTED_CASES}."
        )

    if case_df["case_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate case IDs exist in the case manifest."
        )

    case_df["slice_count_numeric"] = pd.to_numeric(
        case_df["slice_count"],
        errors="raise",
    ).astype(int)

    case_df = case_df.sort_values(
        [
            "split",
            "case_id",
        ]
    ).reset_index(
        drop=True
    )

    expected_npy_paths = set()
    expected_metadata_paths = set()

    validation_rows = []
    manifest_rows = []

    metadata_repaired = 0
    valid_cases = 0
    total_slices = 0
    total_npy_bytes = 0
    failed_cases = 0

    global_issues = []

    for index, (_, case_row) in enumerate(
        case_df.iterrows(),
        start=1,
    ):
        case_id = str(
            case_row["case_id"]
        )

        split = str(
            case_row["split"]
        ).strip().lower()

        expected_slice_count = int(
            case_row[
                "slice_count_numeric"
            ]
        )

        filename = (
            safe_name(case_id)
            + ".npy"
        )

        metadata_filename = (
            safe_name(case_id)
            + ".json"
        )

        npy_path = (
            CACHE_DIR
            / split
            / filename
        )

        metadata_path = (
            METADATA_DIR
            / split
            / metadata_filename
        )

        preview_path = (
            PREVIEW_DIR
            / split
            / (
                safe_name(case_id)
                + ".png"
            )
        )

        expected_npy_paths.add(
            npy_path.resolve()
        )

        expected_metadata_paths.add(
            metadata_path.resolve()
        )

        case_issues = []
        metadata_changed = False
        array_shape = ""
        array_dtype = ""
        npy_bytes = 0

        if not npy_path.exists():
            case_issues.append(
                "missing_npy"
            )
        else:
            try:
                array = np.load(
                    npy_path,
                    mmap_mode="r",
                    allow_pickle=False,
                )

                array_shape = "x".join(
                    str(value)
                    for value in array.shape
                )

                array_dtype = str(
                    array.dtype
                )

                expected_shape = (
                    expected_slice_count,
                    EXPECTED_HEIGHT,
                    EXPECTED_WIDTH,
                )

                if array.shape != expected_shape:
                    case_issues.append(
                        "incorrect_shape"
                    )

                if array.dtype != EXPECTED_DTYPE:
                    case_issues.append(
                        "incorrect_dtype"
                    )

                npy_bytes = int(
                    npy_path.stat().st_size
                )

            except Exception as exc:
                case_issues.append(
                    f"npy_load_error:{exc}"
                )

        if not metadata_path.exists():
            case_issues.append(
                "missing_metadata"
            )

        else:
            try:
                metadata = json.loads(
                    metadata_path.read_text(
                        encoding="utf-8"
                    )
                )

                desired_values = {
                    "case_id": case_id,
                    "split": split,
                    "source_slice_count": (
                        expected_slice_count
                    ),
                    "output_shape": [
                        expected_slice_count,
                        EXPECTED_HEIGHT,
                        EXPECTED_WIDTH,
                    ],
                    "output_dtype": "int16",
                    "output_npy": str(
                        npy_path
                    ),
                    "output_preview": (
                        str(preview_path)
                        if preview_path.exists()
                        else None
                    ),
                    "final_cache_version": (
                        "hu384_full_v1"
                    ),
                }

                for key, value in (
                    desired_values.items()
                ):
                    if metadata.get(key) != value:
                        metadata[key] = value
                        metadata_changed = True

                if metadata_changed:
                    metadata[
                        "metadata_finalized_utc"
                    ] = utc_now()

                    atomic_write_json(
                        metadata_path,
                        metadata,
                    )

                    metadata_repaired += 1

            except Exception as exc:
                case_issues.append(
                    f"metadata_error:{exc}"
                )

        status = (
            "passed"
            if not case_issues
            else "failed"
        )

        if status == "passed":
            valid_cases += 1
            total_slices += (
                expected_slice_count
            )
            total_npy_bytes += (
                npy_bytes
            )
        else:
            failed_cases += 1

        validation_rows.append(
            {
                "case_id": case_id,
                "split": split,
                "status": status,
                "expected_slice_count": (
                    expected_slice_count
                ),
                "array_shape": (
                    array_shape
                ),
                "array_dtype": (
                    array_dtype
                ),
                "npy_bytes": (
                    npy_bytes
                ),
                "metadata_repaired": (
                    metadata_changed
                ),
                "preview_exists": (
                    preview_path.exists()
                ),
                "issues": "|".join(
                    case_issues
                ),
            }
        )

        manifest_rows.append(
            {
                "case_id": case_id,
                "split": split,
                "slice_count": (
                    expected_slice_count
                ),
                "valid_triplet_count": (
                    case_row.get(
                        "valid_triplet_count",
                        "",
                    )
                ),
                "rows": (
                    case_row.get(
                        "rows",
                        "",
                    )
                ),
                "columns": (
                    case_row.get(
                        "columns",
                        "",
                    )
                ),
                "slice_thickness_mm": (
                    case_row.get(
                        "slice_thickness_mm",
                        "",
                    )
                ),
                "median_z_spacing_mm": (
                    case_row.get(
                        "audited_median_z_spacing_mm",
                        "",
                    )
                ),
                "geometry_qc": (
                    case_row.get(
                        "geometry_qc",
                        "",
                    )
                ),
                "hu384_npy_path": str(
                    npy_path
                ),
                "hu384_metadata_path": str(
                    metadata_path
                ),
                "hu384_preview_path": (
                    str(preview_path)
                    if preview_path.exists()
                    else ""
                ),
                "hu384_shape": (
                    array_shape
                ),
                "hu384_dtype": (
                    array_dtype
                ),
                "hu384_npy_bytes": (
                    npy_bytes
                ),
                "hu384_status": status,
            }
        )

        if (
            index % 250 == 0
            or index == len(case_df)
        ):
            print(
                f"Validated {index}/"
                f"{len(case_df)} | "
                f"passed={valid_cases} | "
                f"failed={failed_cases} | "
                f"metadata_repaired="
                f"{metadata_repaired}"
            )

    validation_df = pd.DataFrame(
        validation_rows
    )

    validation_df.to_csv(
        CASE_VALIDATION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    cache_manifest_df = pd.DataFrame(
        manifest_rows
    )

    cache_manifest_df.to_csv(
        CACHE_MANIFEST_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    actual_npy_paths = {
        path.resolve()
        for path in CACHE_DIR.rglob(
            "*.npy"
        )
    }

    actual_metadata_paths = {
        path.resolve()
        for path in METADATA_DIR.rglob(
            "*.json"
        )
    }

    missing_npy_paths = sorted(
        str(path)
        for path in (
            expected_npy_paths
            - actual_npy_paths
        )
    )

    extra_npy_paths = sorted(
        str(path)
        for path in (
            actual_npy_paths
            - expected_npy_paths
        )
    )

    missing_metadata_paths = sorted(
        str(path)
        for path in (
            expected_metadata_paths
            - actual_metadata_paths
        )
    )

    extra_metadata_paths = sorted(
        str(path)
        for path in (
            actual_metadata_paths
            - expected_metadata_paths
        )
    )

    temporary_files = sorted(
        str(path)
        for path in FULL_ROOT.rglob(
            "*.tmp"
        )
    )

    actual_split_counts = (
        cache_manifest_df[
            cache_manifest_df[
                "hu384_status"
            ]
            == "passed"
        ]["split"]
        .value_counts()
        .to_dict()
    )

    if valid_cases != EXPECTED_CASES:
        global_issues.append(
            f"valid_cases={valid_cases}, "
            f"expected={EXPECTED_CASES}"
        )

    if total_slices != EXPECTED_SLICES:
        global_issues.append(
            f"valid_slices={total_slices}, "
            f"expected={EXPECTED_SLICES}"
        )

    if len(actual_npy_paths) != EXPECTED_CASES:
        global_issues.append(
            f"npy_files={len(actual_npy_paths)}, "
            f"expected={EXPECTED_CASES}"
        )

    if len(actual_metadata_paths) != EXPECTED_CASES:
        global_issues.append(
            f"metadata_files="
            f"{len(actual_metadata_paths)}, "
            f"expected={EXPECTED_CASES}"
        )

    if missing_npy_paths:
        global_issues.append(
            f"missing_npy_paths="
            f"{len(missing_npy_paths)}"
        )

    if extra_npy_paths:
        global_issues.append(
            f"extra_npy_paths="
            f"{len(extra_npy_paths)}"
        )

    if missing_metadata_paths:
        global_issues.append(
            f"missing_metadata_paths="
            f"{len(missing_metadata_paths)}"
        )

    if extra_metadata_paths:
        global_issues.append(
            f"extra_metadata_paths="
            f"{len(extra_metadata_paths)}"
        )

    if temporary_files:
        global_issues.append(
            f"temporary_files="
            f"{len(temporary_files)}"
        )

    for split, expected_count in (
        EXPECTED_SPLITS.items()
    ):
        actual_count = int(
            actual_split_counts.get(
                split,
                0,
            )
        )

        if actual_count != expected_count:
            global_issues.append(
                f"{split}_cases={actual_count}, "
                f"expected={expected_count}"
            )

    status = (
        "PASSED"
        if not global_issues
        else "FAILED"
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": status,
        "counts": {
            "expected_cases": (
                EXPECTED_CASES
            ),
            "valid_cases": (
                valid_cases
            ),
            "failed_cases": (
                failed_cases
            ),
            "expected_slices": (
                EXPECTED_SLICES
            ),
            "valid_slices": (
                total_slices
            ),
            "npy_files": int(
                len(actual_npy_paths)
            ),
            "metadata_files": int(
                len(actual_metadata_paths)
            ),
            "metadata_repaired": (
                metadata_repaired
            ),
            "temporary_files": int(
                len(temporary_files)
            ),
        },
        "split_counts": {
            str(key): int(value)
            for key, value
            in actual_split_counts.items()
        },
        "cache": {
            "resolution": [
                EXPECTED_HEIGHT,
                EXPECTED_WIDTH,
            ],
            "dtype": "int16",
            "total_npy_bytes": (
                total_npy_bytes
            ),
            "total_npy_gib": (
                total_npy_bytes
                / (
                    1024 ** 3
                )
            ),
            "cache_root": str(
                CACHE_DIR
            ),
        },
        "path_audit": {
            "missing_npy_paths": (
                missing_npy_paths
            ),
            "extra_npy_paths": (
                extra_npy_paths
            ),
            "missing_metadata_paths": (
                missing_metadata_paths
            ),
            "extra_metadata_paths": (
                extra_metadata_paths
            ),
        },
        "issues": global_issues,
        "notes": [
            (
                "hu384_full_progress_v1.jsonl "
                "is an append-only historical log and "
                "may contain old errors or repeated cases."
            ),
            (
                "phase4_hu384_cache_manifest_v1.csv "
                "is the canonical train-time HU cache manifest."
            ),
        ],
        "outputs": {
            "cache_manifest": str(
                CACHE_MANIFEST_OUTPUT
            ),
            "case_validation": str(
                CASE_VALIDATION_OUTPUT
            ),
        },
    }

    atomic_write_json(
        SUMMARY_OUTPUT,
        summary,
    )

    print()
    print("=" * 76)
    print(
        " Phase 4 Full HU 384 Final Validation Summary"
    )
    print("=" * 76)
    print(
        f"Validation status       : "
        f"{status}"
    )
    print(
        f"Valid cases             : "
        f"{valid_cases}/{EXPECTED_CASES}"
    )
    print(
        f"Valid real slices       : "
        f"{total_slices}/{EXPECTED_SLICES}"
    )
    print(
        f"NPY files               : "
        f"{len(actual_npy_paths)}"
    )
    print(
        f"Metadata files          : "
        f"{len(actual_metadata_paths)}"
    )
    print(
        f"Metadata repaired       : "
        f"{metadata_repaired}"
    )
    print(
        f"Temporary files         : "
        f"{len(temporary_files)}"
    )
    print(
        f"Split counts            : "
        f"{actual_split_counts}"
    )
    print(
        f"Cache size GiB          : "
        f"{total_npy_bytes / (1024 ** 3):.3f}"
    )

    if global_issues:
        print()
        print("Validation issues:")

        for issue in global_issues:
            print(
                f"  - {issue}"
            )

    print()
    print(
        f"Canonical cache manifest: "
        f"{CACHE_MANIFEST_OUTPUT}"
    )
    print(
        f"Validation report       : "
        f"{SUMMARY_OUTPUT}"
    )
    print("=" * 76)

    if status != "PASSED":
        raise RuntimeError(
            "Final HU 384 cache validation failed."
        )

    print()
    print(
        "Phase 4 full HU 384 cache was "
        "finalized and validated successfully."
    )


if __name__ == "__main__":
    main()
