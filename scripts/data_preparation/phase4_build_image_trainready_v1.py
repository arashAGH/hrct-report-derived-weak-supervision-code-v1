#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# Paths
# =============================================================================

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

SCHEMA_DIR = (
    TRAINREADY
    / "schema"
)

AUDIT_DIR = (
    TRAINREADY
    / "audits"
    / "image_trainready_v1"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


CACHE_MANIFEST = (
    MANIFEST_DIR
    / "phase4_hu384_cache_manifest_v1.csv"
)

TRIPLET_MANIFEST = (
    MANIFEST_DIR
    / "phase4_triplet_manifest_v1.csv"
)

PREPROCESSING_CONFIG = (
    SCHEMA_DIR
    / "preprocessing_v4_config.json"
)


CASE_INDEX_OUTPUT = (
    MANIFEST_DIR
    / "phase4_image_case_index_v1.csv"
)

VALID_TRIPLET_OUTPUT = (
    MANIFEST_DIR
    / "phase4_image_valid_triplets_v1.csv"
)

NORMALIZATION_OUTPUT = (
    SCHEMA_DIR
    / "hu384_train_normalization_v1.json"
)

HISTOGRAM_OUTPUT = (
    AUDIT_DIR
    / "hu384_train_sampled_histogram_v1.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "image_trainready_build_summary_v1.json"
)


# =============================================================================
# Configuration
# =============================================================================

EXPECTED_CASES = 1992
EXPECTED_VALID_TRIPLETS = 73756

EXPECTED_SPLITS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

WINDOW_LOW_HU = -1024
WINDOW_HIGH_HU = 400

SLICES_PER_TRAIN_CASE = 8
SPATIAL_STRIDE = 8

RANDOM_SEED = 20260715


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

    temporary_path.replace(
        path
    )


def histogram_quantile(
    histogram: np.ndarray,
    quantile: float,
    minimum_value: int,
) -> float:
    total = int(
        histogram.sum()
    )

    if total <= 0:
        raise RuntimeError(
            "Histogram is empty."
        )

    target = quantile * (
        total - 1
    )

    cumulative = np.cumsum(
        histogram
    )

    index = int(
        np.searchsorted(
            cumulative,
            target,
            side="right",
        )
    )

    index = min(
        max(index, 0),
        len(histogram) - 1,
    )

    return float(
        minimum_value + index
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print()
    print("=" * 76)
    print(
        " Phase 4 Image Train-ready Builder v1"
    )
    print("=" * 76)

    cache_df = read_csv(
        CACHE_MANIFEST
    )

    triplet_df = read_csv(
        TRIPLET_MANIFEST
    )

    if len(cache_df) != EXPECTED_CASES:
        raise RuntimeError(
            f"Cache manifest contains {len(cache_df)} cases; "
            f"expected {EXPECTED_CASES}."
        )

    if cache_df["case_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate case IDs exist in the cache manifest."
        )

    cache_df["slice_count_numeric"] = pd.to_numeric(
        cache_df["slice_count"],
        errors="raise",
    ).astype(int)

    cache_df["hu384_npy_bytes_numeric"] = pd.to_numeric(
        cache_df["hu384_npy_bytes"],
        errors="raise",
    ).astype(np.int64)

    cache_df["hu384_status"] = (
        cache_df["hu384_status"]
        .astype(str)
        .str.lower()
    )

    invalid_cache_cases = cache_df[
        cache_df["hu384_status"]
        != "passed"
    ]

    if len(invalid_cache_cases) > 0:
        raise RuntimeError(
            f"{len(invalid_cache_cases)} cache cases "
            "are not marked as passed."
        )

    # -------------------------------------------------------------------------
    # Validate cache paths and construct case index
    # -------------------------------------------------------------------------

    case_index_rows = []

    for _, row in cache_df.iterrows():
        case_id = str(
            row["case_id"]
        )

        split = str(
            row["split"]
        ).strip().lower()

        npy_path = Path(
            str(
                row["hu384_npy_path"]
            )
        )

        metadata_path = Path(
            str(
                row["hu384_metadata_path"]
            )
        )

        if not npy_path.exists():
            raise FileNotFoundError(
                f"Cache NPY missing for {case_id}: {npy_path}"
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Cache metadata missing for {case_id}: "
                f"{metadata_path}"
            )

        try:
            npy_path.resolve().relative_to(
                PHASE4.resolve()
            )
        except Exception:
            raise RuntimeError(
                f"Cache path outside Phase 4: {npy_path}"
            )

        case_index_rows.append(
            {
                "case_id": case_id,
                "split": split,
                "slice_count": int(
                    row[
                        "slice_count_numeric"
                    ]
                ),
                "valid_triplet_count": int(
                    float(
                        row[
                            "valid_triplet_count"
                        ]
                    )
                ),
                "geometry_qc": str(
                    row[
                        "geometry_qc"
                    ]
                ),
                "slice_thickness_mm": str(
                    row[
                        "slice_thickness_mm"
                    ]
                ),
                "median_z_spacing_mm": str(
                    row[
                        "median_z_spacing_mm"
                    ]
                ),
                "hu384_npy_path": str(
                    npy_path
                ),
                "hu384_metadata_path": str(
                    metadata_path
                ),
                "hu384_shape": str(
                    row["hu384_shape"]
                ),
                "hu384_dtype": str(
                    row["hu384_dtype"]
                ),
                "hu384_npy_bytes": int(
                    row[
                        "hu384_npy_bytes_numeric"
                    ]
                ),
            }
        )

    case_index_df = pd.DataFrame(
        case_index_rows
    )

    case_index_df.to_csv(
        CASE_INDEX_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    split_counts = (
        case_index_df["split"]
        .value_counts()
        .to_dict()
    )

    for split, expected_count in (
        EXPECTED_SPLITS.items()
    ):
        actual_count = int(
            split_counts.get(
                split,
                0,
            )
        )

        if actual_count != expected_count:
            raise RuntimeError(
                f"{split} case count is {actual_count}; "
                f"expected {expected_count}."
            )

    # -------------------------------------------------------------------------
    # Construct valid triplet manifest
    # -------------------------------------------------------------------------

    triplet_df["valid_triplet_bool"] = (
        triplet_df[
            "valid_triplet"
        ].map(bool_value)
    )

    valid_triplet_df = triplet_df[
        triplet_df[
            "valid_triplet_bool"
        ]
    ].copy()

    if (
        len(valid_triplet_df)
        != EXPECTED_VALID_TRIPLETS
    ):
        raise RuntimeError(
            f"Valid triplets = {len(valid_triplet_df)}; "
            f"expected {EXPECTED_VALID_TRIPLETS}."
        )

    case_join_columns = [
        "case_id",
        "split",
        "slice_count",
        "geometry_qc",
        "hu384_npy_path",
    ]

    case_join_df = (
        case_index_df[
            case_join_columns
        ]
        .rename(
            columns={
                "split": "cache_split",
                "slice_count": (
                    "cache_slice_count"
                ),
                "geometry_qc": (
                    "cache_geometry_qc"
                ),
            }
        )
    )

    valid_triplet_df = (
        valid_triplet_df.merge(
            case_join_df,
            how="left",
            on="case_id",
            validate="many_to_one",
        )
    )

    if (
        valid_triplet_df[
            "hu384_npy_path"
        ].isna().any()
    ):
        raise RuntimeError(
            "At least one triplet could not be joined "
            "to the HU cache."
        )

    split_mismatch = valid_triplet_df[
        valid_triplet_df["split"]
        .astype(str)
        .str.lower()
        != valid_triplet_df[
            "cache_split"
        ].astype(str)
        .str.lower()
    ]

    if len(split_mismatch) > 0:
        raise RuntimeError(
            f"{len(split_mismatch)} triplets have "
            "a split mismatch."
        )

    index_columns = [
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    ]

    for column in index_columns:
        valid_triplet_df[column] = (
            pd.to_numeric(
                valid_triplet_df[column],
                errors="raise",
            ).astype(int)
        )

    valid_triplet_df[
        "cache_slice_count"
    ] = pd.to_numeric(
        valid_triplet_df[
            "cache_slice_count"
        ],
        errors="raise",
    ).astype(int)

    invalid_index_mask = (
        (
            valid_triplet_df[
                index_columns
            ]
            .min(
                axis=1
            )
            < 0
        )
        | (
            valid_triplet_df[
                index_columns
            ]
            .max(
                axis=1
            )
            >= valid_triplet_df[
                "cache_slice_count"
            ]
        )
    )

    if invalid_index_mask.any():
        raise RuntimeError(
            f"{int(invalid_index_mask.sum())} triplets "
            "have out-of-range slice indices."
        )

    repeated_index_mask = (
        valid_triplet_df[
            index_columns
        ].nunique(
            axis=1
        )
        != 3
    )

    if repeated_index_mask.any():
        raise RuntimeError(
            f"{int(repeated_index_mask.sum())} valid "
            "triplets contain repeated slice indices."
        )

    output_columns = [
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

    valid_triplet_df[
        output_columns
    ].to_csv(
        VALID_TRIPLET_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    valid_triplet_split_counts = (
        valid_triplet_df["split"]
        .astype(str)
        .str.lower()
        .value_counts()
        .to_dict()
    )

    # -------------------------------------------------------------------------
    # Compute sampled train-only intensity statistics
    # -------------------------------------------------------------------------

    value_count = (
        WINDOW_HIGH_HU
        - WINDOW_LOW_HU
        + 1
    )

    histogram = np.zeros(
        value_count,
        dtype=np.int64,
    )

    train_case_df = (
        case_index_df[
            case_index_df["split"]
            == "train"
        ]
        .sort_values(
            "case_id"
        )
        .reset_index(
            drop=True
        )
    )

    sampled_case_count = 0
    sampled_slice_count = 0
    sampled_pixel_count = 0

    for case_number, (_, row) in enumerate(
        train_case_df.iterrows(),
        start=1,
    ):
        case_id = str(
            row["case_id"]
        )

        npy_path = Path(
            str(
                row["hu384_npy_path"]
            )
        )

        volume = np.load(
            npy_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        slice_count = int(
            volume.shape[0]
        )

        selected_slice_count = min(
            SLICES_PER_TRAIN_CASE,
            slice_count,
        )

        selected_indices = np.unique(
            np.linspace(
                0,
                slice_count - 1,
                selected_slice_count,
                dtype=int,
            )
        )

        for slice_index in selected_indices:
            sampled = np.asarray(
                volume[
                    int(slice_index),
                    ::SPATIAL_STRIDE,
                    ::SPATIAL_STRIDE,
                ],
                dtype=np.int32,
            )

            clipped = np.clip(
                sampled,
                WINDOW_LOW_HU,
                WINDOW_HIGH_HU,
            )

            shifted = (
                clipped
                - WINDOW_LOW_HU
            ).ravel()

            histogram += np.bincount(
                shifted,
                minlength=value_count,
            ).astype(
                np.int64
            )

            sampled_slice_count += 1
            sampled_pixel_count += int(
                shifted.size
            )

        sampled_case_count += 1

        if (
            case_number % 200 == 0
            or case_number
            == len(train_case_df)
        ):
            print(
                f"Normalization sampling: "
                f"{case_number}/"
                f"{len(train_case_df)} train cases | "
                f"sampled pixels="
                f"{sampled_pixel_count:,}"
            )

    hu_values = np.arange(
        WINDOW_LOW_HU,
        WINDOW_HIGH_HU + 1,
        dtype=np.float64,
    )

    total_count = int(
        histogram.sum()
    )

    if total_count != sampled_pixel_count:
        raise RuntimeError(
            "Histogram count does not equal sampled "
            "pixel count."
        )

    clipped_mean_hu = float(
        np.sum(
            histogram
            * hu_values
        )
        / total_count
    )

    clipped_second_moment = float(
        np.sum(
            histogram
            * (
                hu_values ** 2
            )
        )
        / total_count
    )

    clipped_variance_hu = max(
        clipped_second_moment
        - clipped_mean_hu ** 2,
        0.0,
    )

    clipped_std_hu = float(
        math.sqrt(
            clipped_variance_hu
        )
    )

    scale_denominator = float(
        WINDOW_HIGH_HU
        - WINDOW_LOW_HU
    )

    scaled_mean = float(
        (
            clipped_mean_hu
            - WINDOW_LOW_HU
        )
        / scale_denominator
    )

    scaled_std = float(
        clipped_std_hu
        / scale_denominator
    )

    quantile_levels = [
        0.001,
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
        0.999,
    ]

    quantiles_hu = {
        str(level): histogram_quantile(
            histogram,
            level,
            WINDOW_LOW_HU,
        )
        for level in quantile_levels
    }

    histogram_df = pd.DataFrame(
        {
            "hu_value": np.arange(
                WINDOW_LOW_HU,
                WINDOW_HIGH_HU + 1,
                dtype=int,
            ),
            "sampled_pixel_count": (
                histogram
            ),
        }
    )

    histogram_df.to_csv(
        HISTOGRAM_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    normalization = {
        "version": (
            "hu384_train_normalization_v1"
        ),
        "generated_utc": utc_now(),
        "source_split": "train",
        "leakage_policy": (
            "No validation or test cases were used."
        ),
        "input_representation": {
            "channels": [
                "previous_acquired_slice",
                "center_acquired_slice",
                "next_acquired_slice",
            ],
            "channel_transform": (
                "identical_for_all_three_channels"
            ),
            "cache_dtype": "int16",
            "cache_resolution": [
                384,
                384,
            ],
        },
        "windowing": {
            "low_hu": WINDOW_LOW_HU,
            "high_hu": WINDOW_HIGH_HU,
            "clip": True,
            "scale_to_zero_one": True,
            "formula": (
                "clip(HU, low, high) - low, "
                "then divide by high - low"
            ),
        },
        "normalization": {
            "type": (
                "train_sampled_scalar_zscore"
            ),
            "mean_after_zero_one_scaling": (
                scaled_mean
            ),
            "std_after_zero_one_scaling": (
                scaled_std
            ),
            "apply_same_mean_to_channels": [
                scaled_mean,
                scaled_mean,
                scaled_mean,
            ],
            "apply_same_std_to_channels": [
                scaled_std,
                scaled_std,
                scaled_std,
            ],
            "clipped_mean_hu": (
                clipped_mean_hu
            ),
            "clipped_std_hu": (
                clipped_std_hu
            ),
        },
        "sampling_policy": {
            "random_seed": (
                RANDOM_SEED
            ),
            "train_cases_sampled": (
                sampled_case_count
            ),
            "slices_per_case_maximum": (
                SLICES_PER_TRAIN_CASE
            ),
            "slice_selection": (
                "deterministic_evenly_spaced"
            ),
            "spatial_stride": (
                SPATIAL_STRIDE
            ),
            "sampled_slices": (
                sampled_slice_count
            ),
            "sampled_pixels": (
                sampled_pixel_count
            ),
        },
        "sampled_clipped_quantiles_hu": (
            quantiles_hu
        ),
        "histogram_csv": str(
            HISTOGRAM_OUTPUT
        ),
    }

    atomic_write_json(
        NORMALIZATION_OUTPUT,
        normalization,
    )

    # -------------------------------------------------------------------------
    # Update preprocessing configuration
    # -------------------------------------------------------------------------

    if PREPROCESSING_CONFIG.exists():
        preprocessing_config = json.loads(
            PREPROCESSING_CONFIG.read_text(
                encoding="utf-8"
            )
        )
    else:
        preprocessing_config = {}

    preprocessing_config[
        "locked_intensity_transform"
    ] = {
        "version": (
            "hu384_train_normalization_v1"
        ),
        "window_low_hu": (
            WINDOW_LOW_HU
        ),
        "window_high_hu": (
            WINDOW_HIGH_HU
        ),
        "scale_to_zero_one": True,
        "train_mean": scaled_mean,
        "train_std": scaled_std,
        "statistics_source_split": (
            "train_only"
        ),
        "normalization_file": str(
            NORMALIZATION_OUTPUT
        ),
    }

    preprocessing_config[
        "canonical_image_manifests"
    ] = {
        "case_index": str(
            CASE_INDEX_OUTPUT
        ),
        "valid_triplets": str(
            VALID_TRIPLET_OUTPUT
        ),
    }

    atomic_write_json(
        PREPROCESSING_CONFIG,
        preprocessing_config,
    )

    # -------------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------------

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": "PASSED",
        "counts": {
            "cases": int(
                len(case_index_df)
            ),
            "valid_triplets": int(
                len(valid_triplet_df)
            ),
            "case_split_counts": {
                str(key): int(value)
                for key, value
                in split_counts.items()
            },
            "valid_triplet_split_counts": {
                str(key): int(value)
                for key, value
                in valid_triplet_split_counts.items()
            },
            "train_cases_used_for_statistics": (
                sampled_case_count
            ),
            "sampled_train_slices": (
                sampled_slice_count
            ),
            "sampled_train_pixels": (
                sampled_pixel_count
            ),
        },
        "intensity_transform": {
            "window_low_hu": (
                WINDOW_LOW_HU
            ),
            "window_high_hu": (
                WINDOW_HIGH_HU
            ),
            "scaled_train_mean": (
                scaled_mean
            ),
            "scaled_train_std": (
                scaled_std
            ),
        },
        "outputs": {
            "case_index": str(
                CASE_INDEX_OUTPUT
            ),
            "valid_triplets": str(
                VALID_TRIPLET_OUTPUT
            ),
            "normalization": str(
                NORMALIZATION_OUTPUT
            ),
            "histogram": str(
                HISTOGRAM_OUTPUT
            ),
            "preprocessing_config": str(
                PREPROCESSING_CONFIG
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
        " Phase 4 Image Train-ready Build Summary"
    )
    print("=" * 76)
    print(
        f"Build status               : PASSED"
    )
    print(
        f"Image cases               : "
        f"{len(case_index_df)}"
    )
    print(
        f"Valid triplets            : "
        f"{len(valid_triplet_df)}"
    )
    print(
        f"Case split counts         : "
        f"{split_counts}"
    )
    print(
        f"Triplet split counts      : "
        f"{valid_triplet_split_counts}"
    )
    print(
        f"Train cases sampled       : "
        f"{sampled_case_count}"
    )
    print(
        f"Train slices sampled      : "
        f"{sampled_slice_count}"
    )
    print(
        f"Train pixels sampled      : "
        f"{sampled_pixel_count:,}"
    )
    print(
        f"Locked HU window          : "
        f"[{WINDOW_LOW_HU}, {WINDOW_HIGH_HU}]"
    )
    print(
        f"Scaled train mean         : "
        f"{scaled_mean:.8f}"
    )
    print(
        f"Scaled train std          : "
        f"{scaled_std:.8f}"
    )
    print()
    print(
        f"Case index       : {CASE_INDEX_OUTPUT}"
    )
    print(
        f"Valid triplets   : {VALID_TRIPLET_OUTPUT}"
    )
    print(
        f"Normalization    : {NORMALIZATION_OUTPUT}"
    )
    print(
        f"Summary          : {SUMMARY_OUTPUT}"
    )
    print("=" * 76)
    print()
    print(
        "Phase 4 image train-ready manifests "
        "were built successfully."
    )


if __name__ == "__main__":
    main()
