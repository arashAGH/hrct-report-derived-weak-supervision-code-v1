#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import importlib.util
import json
import os
import shutil
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
)


# =============================================================================
# Paths
# =============================================================================

PHASE4 = Path(
    str(phase4_root())
)

BUILDER_SCRIPT = (
    PHASE4
    / "phase4_build_hu384_pilot_v1.py"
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

SLICE_MANIFEST = (
    MANIFEST_DIR
    / "phase4_slice_manifest_v1.csv"
)

PILOT_ROOT = (
    TRAINREADY
    / "hu_slices_384_pilot"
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

for directory in [
    CACHE_DIR,
    METADATA_DIR,
    PREVIEW_DIR,
    AUDIT_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


RESULTS_OUTPUT = (
    AUDIT_DIR
    / "hu384_full_case_results_v1.csv"
)

ERRORS_OUTPUT = (
    AUDIT_DIR
    / "hu384_full_errors_v1.csv"
)

PROGRESS_OUTPUT = (
    AUDIT_DIR
    / "hu384_full_progress_v1.jsonl"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "hu384_full_build_summary_v1.json"
)


# =============================================================================
# Configuration
# =============================================================================

TARGET_HEIGHT = 384
TARGET_WIDTH = 384
OUTPUT_DTYPE = np.dtype(
    np.int16
)

EXPECTED_CASES = 1992
EXPECTED_SLICES = 77756

PREVIEW_INTERVAL = 50
FREE_SPACE_MARGIN_GIB = 2.0


# =============================================================================
# Helpers
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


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


def load_builder_module():
    if not BUILDER_SCRIPT.exists():
        raise FileNotFoundError(
            f"Pilot builder is missing: {BUILDER_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "phase4_hu384_builder",
        BUILDER_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load the HU builder module."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def append_progress(
    payload: dict[str, Any],
) -> None:
    with PROGRESS_OUTPUT.open(
        "a",
        encoding="utf-8",
    ) as handle:
        handle.write(
            json.dumps(
                payload,
                ensure_ascii=False,
            )
            + "\n"
        )

        handle.flush()


def validate_cached_array(
    path: Path,
    expected_slice_count: int,
) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"

    try:
        array = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )
    except Exception as exc:
        return (
            False,
            f"load_error:{exc}",
        )

    expected_shape = (
        expected_slice_count,
        TARGET_HEIGHT,
        TARGET_WIDTH,
    )

    if array.shape != expected_shape:
        return (
            False,
            f"shape={array.shape}",
        )

    if array.dtype != OUTPUT_DTYPE:
        return (
            False,
            f"dtype={array.dtype}",
        )

    return True, "ok"


def atomic_save_npy(
    path: Path,
    array: np.ndarray,
) -> None:
    temporary_path = Path(
        str(path)
        + ".tmp"
    )

    if temporary_path.exists():
        temporary_path.unlink()

    with temporary_path.open(
        "wb"
    ) as handle:
        np.save(
            handle,
            array,
            allow_pickle=False,
        )

        handle.flush()
        os.fsync(
            handle.fileno()
        )

    os.replace(
        temporary_path,
        path,
    )


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temporary_path = Path(
        str(path)
        + ".tmp"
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


def hardlink_or_copy(
    source: Path,
    destination: Path,
) -> str:
    if destination.exists():
        destination.unlink()

    try:
        os.link(
            source,
            destination,
        )

        return "hardlink"

    except OSError:
        shutil.copy2(
            source,
            destination,
        )

        return "copy"


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print()
    print("=" * 74)
    print(
        " Phase 4 Full HU 384 Cache Builder v1"
    )
    print("=" * 74)

    builder = load_builder_module()

    case_df = read_csv(
        CASE_MANIFEST
    )

    slice_df = read_csv(
        SLICE_MANIFEST
    )

    if len(case_df) != EXPECTED_CASES:
        raise RuntimeError(
            f"Case manifest contains {len(case_df)} cases; "
            f"expected {EXPECTED_CASES}."
        )

    if len(slice_df) != EXPECTED_SLICES:
        raise RuntimeError(
            f"Slice manifest contains {len(slice_df)} rows; "
            f"expected {EXPECTED_SLICES}."
        )

    case_df["slice_count_numeric"] = (
        pd.to_numeric(
            case_df["slice_count"],
            errors="raise",
        ).astype(int)
    )

    case_df = case_df.sort_values(
        [
            "split",
            "case_id",
        ]
    ).reset_index(
        drop=True
    )

    # -------------------------------------------------------------------------
    # Preflight: determine remaining storage requirement
    # -------------------------------------------------------------------------

    cases_to_build = 0
    slices_to_build = 0
    reusable_pilot_cases = 0
    existing_valid_cases = 0

    for _, case_row in case_df.iterrows():
        case_id = str(
            case_row["case_id"]
        )

        split = str(
            case_row["split"]
        ).strip().lower()

        expected_slices = int(
            case_row[
                "slice_count_numeric"
            ]
        )

        safe_case_id = (
            builder.safe_name(
                case_id
            )
        )

        output_npy = (
            CACHE_DIR
            / split
            / f"{safe_case_id}.npy"
        )

        valid_existing, _ = (
            validate_cached_array(
                output_npy,
                expected_slices,
            )
        )

        if valid_existing:
            existing_valid_cases += 1
            continue

        pilot_npy = (
            PILOT_ROOT
            / "cases"
            / split
            / f"{safe_case_id}.npy"
        )

        valid_pilot, _ = (
            validate_cached_array(
                pilot_npy,
                expected_slices,
            )
        )

        if valid_pilot:
            reusable_pilot_cases += 1
            continue

        cases_to_build += 1
        slices_to_build += (
            expected_slices
        )

    estimated_build_bytes = (
        slices_to_build
        * TARGET_HEIGHT
        * TARGET_WIDTH
        * OUTPUT_DTYPE.itemsize
    )

    estimated_build_gib = (
        estimated_build_bytes
        / (
            1024 ** 3
        )
    )

    free_bytes = shutil.disk_usage(
        FULL_ROOT
    ).free

    free_gib = (
        free_bytes
        / (
            1024 ** 3
        )
    )

    required_gib = (
        estimated_build_gib
        + FREE_SPACE_MARGIN_GIB
    )

    print(
        f"Total cases                 : "
        f"{len(case_df)}"
    )
    print(
        f"Already valid full cases    : "
        f"{existing_valid_cases}"
    )
    print(
        f"Reusable Pilot cases        : "
        f"{reusable_pilot_cases}"
    )
    print(
        f"Cases requiring processing  : "
        f"{cases_to_build}"
    )
    print(
        f"Slices requiring processing : "
        f"{slices_to_build}"
    )
    print(
        f"Estimated new cache GiB     : "
        f"{estimated_build_gib:.3f}"
    )
    print(
        f"Current free disk GiB       : "
        f"{free_gib:.3f}"
    )
    print(
        f"Required with margin GiB    : "
        f"{required_gib:.3f}"
    )
    print()

    if free_gib < required_gib:
        raise RuntimeError(
            "Insufficient free disk space. "
            f"Free={free_gib:.3f} GiB, "
            f"required={required_gib:.3f} GiB."
        )

    # -------------------------------------------------------------------------
    # Build full cache
    # -------------------------------------------------------------------------

    result_rows = []
    error_rows = []

    built_cases = 0
    reused_pilot_cases = 0
    skipped_existing_cases = 0
    processed_slices = 0
    preview_count = 0

    for global_index, (_, case_row) in enumerate(
        case_df.iterrows(),
        start=1,
    ):
        case_id = str(
            case_row["case_id"]
        )

        split = str(
            case_row["split"]
        ).strip().lower()

        expected_slices = int(
            case_row[
                "slice_count_numeric"
            ]
        )

        geometry_qc = str(
            case_row.get(
                "geometry_qc",
                "",
            )
        ).strip()

        safe_case_id = (
            builder.safe_name(
                case_id
            )
        )

        split_cache_dir = (
            CACHE_DIR
            / split
        )

        split_metadata_dir = (
            METADATA_DIR
            / split
        )

        split_preview_dir = (
            PREVIEW_DIR
            / split
        )

        for directory in [
            split_cache_dir,
            split_metadata_dir,
            split_preview_dir,
        ]:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        output_npy = (
            split_cache_dir
            / f"{safe_case_id}.npy"
        )

        output_metadata = (
            split_metadata_dir
            / f"{safe_case_id}.json"
        )

        output_preview = (
            split_preview_dir
            / f"{safe_case_id}.png"
        )

        start_utc = utc_now()

        try:
            valid_existing, existing_reason = (
                validate_cached_array(
                    output_npy,
                    expected_slices,
                )
            )

            if (
                valid_existing
                and output_metadata.exists()
            ):
                array = np.load(
                    output_npy,
                    mmap_mode="r",
                    allow_pickle=False,
                )

                status = "existing_valid"
                transfer_method = ""
                skipped_existing_cases += 1

                hu_min = int(
                    array.min()
                )

                hu_max = int(
                    array.max()
                )

                crop = {}

            else:
                if output_npy.exists():
                    output_npy.unlink()

                if output_metadata.exists():
                    output_metadata.unlink()

                pilot_npy = (
                    PILOT_ROOT
                    / "cases"
                    / split
                    / f"{safe_case_id}.npy"
                )

                pilot_metadata = (
                    PILOT_ROOT
                    / "metadata"
                    / split
                    / f"{safe_case_id}.json"
                )

                pilot_preview = (
                    PILOT_ROOT
                    / "previews"
                    / split
                    / f"{safe_case_id}.png"
                )

                valid_pilot, _ = (
                    validate_cached_array(
                        pilot_npy,
                        expected_slices,
                    )
                )

                if valid_pilot:
                    transfer_method = (
                        hardlink_or_copy(
                            pilot_npy,
                            output_npy,
                        )
                    )

                    if pilot_metadata.exists():
                        shutil.copy2(
                            pilot_metadata,
                            output_metadata,
                        )
                    else:
                        atomic_write_json(
                            output_metadata,
                            {
                                "version": (
                                    "hu384_full_v1"
                                ),
                                "generated_utc": (
                                    utc_now()
                                ),
                                "case_id": case_id,
                                "split": split,
                                "source": (
                                    "reused_pilot_cache"
                                ),
                                "output_shape": [
                                    expected_slices,
                                    TARGET_HEIGHT,
                                    TARGET_WIDTH,
                                ],
                                "output_dtype": (
                                    "int16"
                                ),
                                "output_npy": str(
                                    output_npy
                                ),
                            },
                        )

                    if (
                        pilot_preview.exists()
                        and not output_preview.exists()
                    ):
                        shutil.copy2(
                            pilot_preview,
                            output_preview,
                        )

                    array = np.load(
                        output_npy,
                        mmap_mode="r",
                        allow_pickle=False,
                    )

                    hu_min = int(
                        array.min()
                    )

                    hu_max = int(
                        array.max()
                    )

                    crop = {}
                    status = "reused_pilot"
                    reused_pilot_cases += 1

                else:
                    case_slice_df = (
                        slice_df[
                            slice_df[
                                "case_id"
                            ].astype(str)
                            == case_id
                        ]
                        .copy()
                    )

                    case_slice_df[
                        "slice_index_numeric"
                    ] = pd.to_numeric(
                        case_slice_df[
                            "slice_index"
                        ],
                        errors="raise",
                    ).astype(int)

                    case_slice_df = (
                        case_slice_df.sort_values(
                            "slice_index_numeric"
                        )
                    )

                    if (
                        len(case_slice_df)
                        != expected_slices
                    ):
                        raise RuntimeError(
                            f"Slice count mismatch: "
                            f"manifest={expected_slices}, "
                            f"rows={len(case_slice_df)}"
                        )

                    (
                        hu_volume,
                        dicom_metadata,
                    ) = builder.read_case_hu(
                        case_slice_df
                    )

                    crop = (
                        builder.determine_case_crop(
                            hu_volume
                        )
                    )

                    cached_volume = np.stack(
                        [
                            builder.crop_pad_resize(
                                hu_volume[index],
                                crop,
                            )
                            for index in range(
                                hu_volume.shape[0]
                            )
                        ],
                        axis=0,
                    )

                    expected_shape = (
                        expected_slices,
                        TARGET_HEIGHT,
                        TARGET_WIDTH,
                    )

                    if (
                        cached_volume.shape
                        != expected_shape
                    ):
                        raise RuntimeError(
                            "Unexpected output shape: "
                            f"{cached_volume.shape}"
                        )

                    if (
                        cached_volume.dtype
                        != OUTPUT_DTYPE
                    ):
                        raise RuntimeError(
                            "Unexpected output dtype: "
                            f"{cached_volume.dtype}"
                        )

                    atomic_save_npy(
                        output_npy,
                        cached_volume,
                    )

                    preview_required = bool(
                        geometry_qc != "ok"
                        or global_index
                        % PREVIEW_INTERVAL
                        == 0
                    )

                    if preview_required:
                        middle_index = (
                            expected_slices
                            // 2
                        )

                        builder.save_preview(
                            original_hu=(
                                hu_volume[
                                    middle_index
                                ]
                            ),
                            cached_hu=(
                                cached_volume[
                                    middle_index
                                ]
                            ),
                            crop=crop,
                            output_path=(
                                output_preview
                            ),
                        )

                        preview_count += 1

                    metadata_payload = {
                        "version": (
                            "hu384_full_v1"
                        ),
                        "generated_utc": (
                            utc_now()
                        ),
                        "case_id": case_id,
                        "split": split,
                        "geometry_qc": (
                            geometry_qc
                        ),
                        "source_slice_count": (
                            expected_slices
                        ),
                        "output_shape": list(
                            cached_volume.shape
                        ),
                        "output_dtype": str(
                            cached_volume.dtype
                        ),
                        "crop": crop,
                        "hu_statistics": {
                            "source_min": float(
                                hu_volume.min()
                            ),
                            "source_max": float(
                                hu_volume.max()
                            ),
                            "cached_min": int(
                                cached_volume.min()
                            ),
                            "cached_max": int(
                                cached_volume.max()
                            ),
                        },
                        "source_slices": (
                            dicom_metadata
                        ),
                        "output_npy": str(
                            output_npy
                        ),
                        "output_preview": (
                            str(output_preview)
                            if output_preview.exists()
                            else None
                        ),
                    }

                    atomic_write_json(
                        output_metadata,
                        metadata_payload,
                    )

                    hu_min = int(
                        cached_volume.min()
                    )

                    hu_max = int(
                        cached_volume.max()
                    )

                    status = "built"
                    transfer_method = ""
                    built_cases += 1
                    processed_slices += (
                        expected_slices
                    )

            output_bytes = int(
                output_npy.stat().st_size
            )

            result = {
                "case_id": case_id,
                "split": split,
                "status": status,
                "transfer_method": (
                    transfer_method
                ),
                "slice_count": (
                    expected_slices
                ),
                "shape": (
                    f"{expected_slices}"
                    f"x{TARGET_HEIGHT}"
                    f"x{TARGET_WIDTH}"
                ),
                "dtype": "int16",
                "hu_min": hu_min,
                "hu_max": hu_max,
                "geometry_qc": (
                    geometry_qc
                ),
                "crop_fallback": (
                    crop.get(
                        "fallback_full_frame",
                        "",
                    )
                    if isinstance(
                        crop,
                        dict,
                    )
                    else ""
                ),
                "npy_bytes": (
                    output_bytes
                ),
                "npy_path": str(
                    output_npy
                ),
                "metadata_path": str(
                    output_metadata
                ),
                "started_utc": (
                    start_utc
                ),
                "completed_utc": (
                    utc_now()
                ),
            }

            result_rows.append(
                result
            )

            append_progress(
                result
            )

        except Exception as exc:
            error = {
                "case_id": case_id,
                "split": split,
                "status": "error",
                "error": str(exc),
                "traceback": (
                    traceback.format_exc()
                ),
                "started_utc": (
                    start_utc
                ),
                "completed_utc": (
                    utc_now()
                ),
            }

            error_rows.append(
                error
            )

            result_rows.append(
                error
            )

            append_progress(
                error
            )

        if (
            global_index % 25 == 0
            or global_index
            == len(case_df)
        ):
            print(
                f"Cases {global_index}/"
                f"{len(case_df)} | "
                f"built={built_cases} | "
                f"pilot={reused_pilot_cases} | "
                f"existing={skipped_existing_cases} | "
                f"errors={len(error_rows)}"
            )

    # -------------------------------------------------------------------------
    # Save final audit files
    # -------------------------------------------------------------------------

    result_df = pd.DataFrame(
        result_rows
    )

    result_df.to_csv(
        RESULTS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        error_rows,
        columns=[
            "case_id",
            "split",
            "status",
            "error",
            "traceback",
            "started_utc",
            "completed_utc",
        ],
    ).to_csv(
        ERRORS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    successful_rows = result_df[
        result_df["status"]
        .isin(
            [
                "built",
                "reused_pilot",
                "existing_valid",
            ]
        )
    ].copy()

    successful_cases = int(
        len(successful_rows)
    )

    successful_slices = int(
        pd.to_numeric(
            successful_rows[
                "slice_count"
            ],
            errors="coerce",
        ).fillna(0).sum()
    )

    total_cache_bytes = int(
        pd.to_numeric(
            successful_rows[
                "npy_bytes"
            ],
            errors="coerce",
        ).fillna(0).sum()
    )

    total_cache_gib = (
        total_cache_bytes
        / (
            1024 ** 3
        )
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": (
            "PASSED"
            if not error_rows
            and successful_cases
            == EXPECTED_CASES
            and successful_slices
            == EXPECTED_SLICES
            else "FAILED"
        ),
        "counts": {
            "expected_cases": (
                EXPECTED_CASES
            ),
            "successful_cases": (
                successful_cases
            ),
            "built_cases": (
                built_cases
            ),
            "reused_pilot_cases": (
                reused_pilot_cases
            ),
            "existing_valid_cases": (
                skipped_existing_cases
            ),
            "failed_cases": int(
                len(error_rows)
            ),
            "expected_slices": (
                EXPECTED_SLICES
            ),
            "successful_slices": (
                successful_slices
            ),
            "newly_processed_slices": (
                processed_slices
            ),
            "qc_previews_created": (
                preview_count
            ),
        },
        "cache": {
            "resolution": [
                TARGET_HEIGHT,
                TARGET_WIDTH,
            ],
            "dtype": "int16",
            "total_npy_bytes": (
                total_cache_bytes
            ),
            "total_npy_gib": (
                total_cache_gib
            ),
            "cache_root": str(
                CACHE_DIR
            ),
        },
        "outputs": {
            "results": str(
                RESULTS_OUTPUT
            ),
            "errors": str(
                ERRORS_OUTPUT
            ),
            "progress": str(
                PROGRESS_OUTPUT
            ),
            "metadata_root": str(
                METADATA_DIR
            ),
            "preview_root": str(
                PREVIEW_DIR
            ),
        },
    }

    SUMMARY_OUTPUT.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 74)
    print(
        " Phase 4 Full HU 384 Build Summary"
    )
    print("=" * 74)
    print(
        f"Build status              : "
        f"{summary['status']}"
    )
    print(
        f"Expected cases            : "
        f"{EXPECTED_CASES}"
    )
    print(
        f"Successful cases          : "
        f"{successful_cases}"
    )
    print(
        f"Newly built cases         : "
        f"{built_cases}"
    )
    print(
        f"Reused Pilot cases        : "
        f"{reused_pilot_cases}"
    )
    print(
        f"Existing valid cases      : "
        f"{skipped_existing_cases}"
    )
    print(
        f"Failed cases              : "
        f"{len(error_rows)}"
    )
    print(
        f"Expected real slices      : "
        f"{EXPECTED_SLICES}"
    )
    print(
        f"Successful real slices    : "
        f"{successful_slices}"
    )
    print(
        f"Cache size GiB            : "
        f"{total_cache_gib:.3f}"
    )
    print(
        f"QC previews created       : "
        f"{preview_count}"
    )
    print()
    print(
        f"Cache root : {CACHE_DIR}"
    )
    print(
        f"Summary    : {SUMMARY_OUTPUT}"
    )
    print("=" * 74)

    if summary[
        "status"
    ] != "PASSED":
        raise RuntimeError(
            "Full HU 384 cache build did not pass. "
            "Review the error CSV."
        )

    print()
    print(
        "Phase 4 full HU 384 cache "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
