#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


# =============================================================================
# Fixed Phase 4 paths
# =============================================================================

PHASE4 = Path(
    str(phase4_root())
)

CANONICAL = (
    PHASE4
    / "01_canonical_dataset"
)

METADATA_DIR = (
    CANONICAL
    / "metadata"
)

AUDIT_DIR = (
    CANONICAL
    / "audits"
    / "dicom_geometry_v1"
)

HEADER_FILE = (
    AUDIT_DIR
    / "dicom_headers.csv"
)

LABEL_FILE = (
    METADATA_DIR
    / "labels_structured.csv"
)

SERIES_OUTPUT = (
    AUDIT_DIR
    / "dicom_series_inventory.csv"
)

CASE_OUTPUT = (
    AUDIT_DIR
    / "dicom_case_geometry.csv"
)

SELECTED_FILES_OUTPUT = (
    AUDIT_DIR
    / "selected_series_file_manifest.csv"
)

REVIEW_OUTPUT = (
    AUDIT_DIR
    / "cases_requiring_geometry_review.csv"
)

MATRIX_OUTPUT = (
    AUDIT_DIR
    / "matrix_size_distribution.csv"
)

SLICE_COUNT_OUTPUT = (
    AUDIT_DIR
    / "slice_count_distribution.csv"
)

Z_SPACING_OUTPUT = (
    AUDIT_DIR
    / "z_spacing_distribution.csv"
)

ISSUE_OUTPUT = (
    AUDIT_DIR
    / "geometry_issue_distribution.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "dicom_geometry_audit_summary.json"
)


DUPLICATE_POSITION_TOLERANCE_MM = 0.01
AXIAL_NORMAL_Z_THRESHOLD = 0.90

IRREGULAR_ABSOLUTE_TOLERANCE_MM = 0.20
IRREGULAR_RELATIVE_TOLERANCE = 0.10

CASE_ID_CANDIDATES = [
    "case_id",
    "case_key",
    "study_id",
    "report_id",
    "accession",
    "accession_number",
    "patient_id",
    "id",
]


# =============================================================================
# Utility functions
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_read_text_csv(
    path: Path,
) -> pd.DataFrame:
    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1256",
        "latin1",
    ]

    last_error: Optional[
        Exception
    ] = None

    for encoding in encodings:
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
                low_memory=False,
            )
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Could not read CSV: {path}. "
        f"Last error: {last_error}"
    )


def normalize_case_id(
    value: Any,
) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {
        "",
        "nan",
        "none",
        "null",
    }:
        return ""

    return text


def find_column(
    columns: list[str],
    candidates: list[str],
) -> Optional[str]:
    mapping = {
        str(column)
        .strip()
        .lower(): str(column)
        for column in columns
    }

    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[
                candidate.lower()
            ]

    return None


def parse_json_list(
    value: Any,
    expected_length: Optional[int] = None,
) -> Optional[list[float]]:
    if value is None:
        return None

    text = str(value).strip()

    if text in {
        "",
        "None",
        "null",
        "nan",
    }:
        return None

    try:
        parsed = json.loads(text)
    except Exception:
        return None

    if parsed is None:
        return None

    try:
        result = [
            float(item)
            for item in parsed
        ]
    except Exception:
        return None

    if (
        expected_length is not None
        and len(result)
        != expected_length
    ):
        return None

    return result


def numeric_series(
    series: pd.Series,
) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def numeric_values(
    series: pd.Series,
) -> list[float]:
    converted = (
        numeric_series(series)
        .dropna()
    )

    return [
        float(value)
        for value in converted
    ]


def median_or_none(
    values: list[float],
) -> Optional[float]:
    if not values:
        return None

    return float(
        statistics.median(
            values
        )
    )


def minimum_or_none(
    values: list[float],
) -> Optional[float]:
    return min(values) if values else None


def maximum_or_none(
    values: list[float],
) -> Optional[float]:
    return max(values) if values else None


def unique_text(
    series: pd.Series,
) -> list[str]:
    values = set()

    for value in series:
        text = str(value).strip()

        if text and text.lower() not in {
            "nan",
            "none",
            "null",
        }:
            values.add(text)

    return sorted(values)


def orientation_normal(
    orientation: Optional[
        list[float]
    ],
) -> Optional[np.ndarray]:
    if (
        orientation is None
        or len(orientation) != 6
    ):
        return None

    row_vector = np.asarray(
        orientation[:3],
        dtype=np.float64,
    )

    column_vector = np.asarray(
        orientation[3:],
        dtype=np.float64,
    )

    normal = np.cross(
        row_vector,
        column_vector,
    )

    magnitude = float(
        np.linalg.norm(normal)
    )

    if magnitude <= 0:
        return None

    return normal / magnitude


def unique_positions(
    positions: list[float],
    tolerance: float,
) -> list[float]:
    if not positions:
        return []

    sorted_positions = sorted(
        float(position)
        for position in positions
    )

    result = [
        sorted_positions[0]
    ]

    for position in sorted_positions[
        1:
    ]:
        if (
            abs(
                position
                - result[-1]
            )
            > tolerance
        ):
            result.append(position)

    return result


def is_localizer(
    descriptions: list[str],
    protocols: list[str],
    image_types: list[str],
) -> bool:
    combined = " ".join(
        descriptions
        + protocols
        + image_types
    ).lower()

    terms = [
        "localizer",
        "scout",
        "topogram",
        "survey",
        "locator",
    ]

    return any(
        term in combined
        for term in terms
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


def quantile_summary(
    series: pd.Series,
) -> dict[str, Any]:
    values = (
        numeric_series(series)
        .dropna()
        .to_numpy(
            dtype=np.float64
        )
    )

    if values.size == 0:
        return {
            "count": 0,
            "minimum": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "maximum": None,
            "mean": None,
        }

    return {
        "count": int(
            values.size
        ),
        "minimum": float(
            np.min(values)
        ),
        "p05": float(
            np.quantile(
                values,
                0.05,
            )
        ),
        "p25": float(
            np.quantile(
                values,
                0.25,
            )
        ),
        "median": float(
            np.quantile(
                values,
                0.50,
            )
        ),
        "p75": float(
            np.quantile(
                values,
                0.75,
            )
        ),
        "p95": float(
            np.quantile(
                values,
                0.95,
            )
        ),
        "maximum": float(
            np.max(values)
        ),
        "mean": float(
            np.mean(values)
        ),
    }


# =============================================================================
# Series analysis
# =============================================================================

def analyze_series(
    case_id: str,
    series_uid: str,
    series_df: pd.DataFrame,
) -> dict[str, Any]:
    orientation_values = [
        parse_json_list(
            value,
            expected_length=6,
        )
        for value in series_df[
            "image_orientation_json"
        ]
    ]

    normals = [
        orientation_normal(
            orientation
        )
        for orientation
        in orientation_values
    ]

    normals = [
        normal
        for normal in normals
        if normal is not None
    ]

    reference_normal = (
        normals[0]
        if normals
        else None
    )

    axial_scores = [
        abs(float(normal[2]))
        for normal in normals
    ]

    median_axial_score = (
        median_or_none(
            axial_scores
        )
    )

    is_axial_value = bool(
        median_axial_score
        is not None
        and median_axial_score
        >= AXIAL_NORMAL_Z_THRESHOLD
    )

    minimum_alignment = None

    if (
        reference_normal is not None
        and normals
    ):
        alignments = [
            abs(
                float(
                    np.dot(
                        reference_normal,
                        normal,
                    )
                )
            )
            for normal in normals
        ]

        minimum_alignment = min(
            alignments
        )

    orientation_consistent = bool(
        minimum_alignment is None
        or minimum_alignment >= 0.999
    )

    positions: list[float] = []

    for _, row in series_df.iterrows():
        image_position = parse_json_list(
            row[
                "image_position_json"
            ],
            expected_length=3,
        )

        coordinate = None

        if image_position is not None:
            position_array = np.asarray(
                image_position,
                dtype=np.float64,
            )

            if reference_normal is not None:
                coordinate = float(
                    np.dot(
                        position_array,
                        reference_normal,
                    )
                )
            else:
                coordinate = float(
                    position_array[2]
                )

        else:
            slice_location = (
                pd.to_numeric(
                    pd.Series(
                        [
                            row.get(
                                "slice_location",
                                "",
                            )
                        ]
                    ),
                    errors="coerce",
                ).iloc[0]
            )

            if pd.notna(
                slice_location
            ):
                coordinate = float(
                    slice_location
                )

        if coordinate is not None:
            positions.append(
                coordinate
            )

    unique_z_positions = (
        unique_positions(
            positions,
            DUPLICATE_POSITION_TOLERANCE_MM,
        )
    )

    duplicate_z_count = max(
        0,
        len(positions)
        - len(unique_z_positions),
    )

    z_differences: list[float] = []

    if len(unique_z_positions) >= 2:
        z_differences = [
            abs(
                unique_z_positions[
                    index + 1
                ]
                - unique_z_positions[
                    index
                ]
            )
            for index in range(
                len(
                    unique_z_positions
                )
                - 1
            )
        ]

        z_differences = [
            difference
            for difference
            in z_differences
            if difference
            > DUPLICATE_POSITION_TOLERANCE_MM
        ]

    median_z_spacing = (
        median_or_none(
            z_differences
        )
    )

    minimum_z_spacing = (
        minimum_or_none(
            z_differences
        )
    )

    maximum_z_spacing = (
        maximum_or_none(
            z_differences
        )
    )

    spacing_max_deviation = None
    irregular_spacing = False

    if (
        median_z_spacing is not None
        and z_differences
    ):
        spacing_max_deviation = max(
            abs(
                value
                - median_z_spacing
            )
            for value in z_differences
        )

        allowed_deviation = max(
            IRREGULAR_ABSOLUTE_TOLERANCE_MM,
            IRREGULAR_RELATIVE_TOLERANCE
            * median_z_spacing,
        )

        irregular_spacing = bool(
            spacing_max_deviation
            > allowed_deviation
        )

    physical_z_coverage = None

    if len(unique_z_positions) >= 2:
        physical_z_coverage = float(
            max(unique_z_positions)
            - min(unique_z_positions)
        )

    descriptions = unique_text(
        series_df[
            "series_description"
        ]
    )

    protocols = unique_text(
        series_df[
            "protocol_name"
        ]
    )

    image_types = unique_text(
        series_df[
            "image_type"
        ]
    )

    localizer = is_localizer(
        descriptions,
        protocols,
        image_types,
    )

    modality_values = unique_text(
        series_df["modality"]
    )

    is_ct = (
        "CT" in modality_values
    )

    rows_values = numeric_values(
        series_df["rows"]
    )

    columns_values = numeric_values(
        series_df["columns"]
    )

    rows = median_or_none(
        rows_values
    )

    columns = median_or_none(
        columns_values
    )

    matrix_pairs: set[
        tuple[int, int]
    ] = set()

    rows_numeric = numeric_series(
        series_df["rows"]
    )

    columns_numeric = numeric_series(
        series_df["columns"]
    )

    for row_value, column_value in zip(
        rows_numeric,
        columns_numeric,
    ):
        if (
            pd.notna(row_value)
            and pd.notna(column_value)
        ):
            matrix_pairs.add(
                (
                    int(row_value),
                    int(column_value),
                )
            )

    pixel_spacing_rows: list[
        float
    ] = []

    pixel_spacing_columns: list[
        float
    ] = []

    for value in series_df[
        "pixel_spacing_json"
    ]:
        spacing = parse_json_list(
            value,
            expected_length=2,
        )

        if spacing is not None:
            pixel_spacing_rows.append(
                spacing[0]
            )
            pixel_spacing_columns.append(
                spacing[1]
            )

    slopes = unique_text(
        series_df[
            "rescale_slope"
        ]
    )

    intercepts = unique_text(
        series_df[
            "rescale_intercept"
        ]
    )

    sop_uids = [
        str(value).strip()
        for value in series_df[
            "sop_uid"
        ]
        if str(value).strip()
    ]

    duplicate_sop_count = (
        len(sop_uids)
        - len(set(sop_uids))
    )

    effective_slice_count = (
        len(unique_z_positions)
        if unique_z_positions
        else len(series_df)
    )

    number_of_frames_values = (
        numeric_series(
            series_df[
                "number_of_frames"
            ]
        )
        .fillna(1)
    )

    maximum_number_of_frames = int(
        number_of_frames_values.max()
    )

    # -------------------------------------------------------------------------
    # Primary-series selection score
    # -------------------------------------------------------------------------

    selection_score = 0.0

    if is_ct:
        selection_score += 100000.0

    if is_axial_value:
        selection_score += 50000.0

    if localizer:
        selection_score -= 200000.0

    selection_score += (
        effective_slice_count
        * 100.0
    )

    if physical_z_coverage is not None:
        selection_score += (
            physical_z_coverage
        )

    if median_z_spacing is not None:
        if median_z_spacing <= 2.0:
            selection_score += 1500.0
        elif median_z_spacing <= 3.0:
            selection_score += 750.0

    if (
        rows is not None
        and columns is not None
        and rows >= 512
        and columns >= 512
    ):
        selection_score += 500.0

    selection_score -= (
        duplicate_z_count
        * 10.0
    )

    if irregular_spacing:
        selection_score -= 250.0

    if not orientation_consistent:
        selection_score -= 1000.0

    split_value = str(
        series_df["split"].iloc[0]
    ).strip()

    return {
        "case_id": case_id,
        "split": split_value,
        "series_uid": series_uid,
        "dicom_file_count": int(
            len(series_df)
        ),
        "effective_slice_count": int(
            effective_slice_count
        ),
        "positioned_slice_count": int(
            len(positions)
        ),
        "unique_z_position_count": int(
            len(unique_z_positions)
        ),
        "duplicate_z_position_count": int(
            duplicate_z_count
        ),
        "duplicate_sop_uid_count": int(
            duplicate_sop_count
        ),
        "modality": "|".join(
            modality_values
        ),
        "is_ct": bool(is_ct),
        "is_axial": bool(
            is_axial_value
        ),
        "median_axial_score": (
            median_axial_score
        ),
        "orientation_consistent": bool(
            orientation_consistent
        ),
        "minimum_normal_alignment": (
            minimum_alignment
        ),
        "rows": (
            int(round(rows))
            if rows is not None
            else None
        ),
        "columns": (
            int(round(columns))
            if columns is not None
            else None
        ),
        "matrix_variant_count": int(
            len(matrix_pairs)
        ),
        "matrix_variants": "|".join(
            f"{row}x{column}"
            for row, column
            in sorted(matrix_pairs)
        ),
        "pixel_spacing_row": (
            median_or_none(
                pixel_spacing_rows
            )
        ),
        "pixel_spacing_column": (
            median_or_none(
                pixel_spacing_columns
            )
        ),
        "median_z_spacing": (
            median_z_spacing
        ),
        "minimum_z_spacing": (
            minimum_z_spacing
        ),
        "maximum_z_spacing": (
            maximum_z_spacing
        ),
        "spacing_max_deviation": (
            spacing_max_deviation
        ),
        "irregular_spacing": bool(
            irregular_spacing
        ),
        "slice_thickness": (
            median_or_none(
                numeric_values(
                    series_df[
                        "slice_thickness"
                    ]
                )
            )
        ),
        "spacing_between_slices": (
            median_or_none(
                numeric_values(
                    series_df[
                        "spacing_between_slices"
                    ]
                )
            )
        ),
        "physical_z_coverage": (
            physical_z_coverage
        ),
        "series_description": "|".join(
            descriptions
        ),
        "protocol_name": "|".join(
            protocols
        ),
        "image_type": "|".join(
            image_types
        ),
        "is_localizer": bool(
            localizer
        ),
        "convolution_kernel": "|".join(
            unique_text(
                series_df[
                    "convolution_kernel"
                ]
            )
        ),
        "manufacturer": "|".join(
            unique_text(
                series_df[
                    "manufacturer"
                ]
            )
        ),
        "manufacturer_model": "|".join(
            unique_text(
                series_df[
                    "manufacturer_model"
                ]
            )
        ),
        "rescale_slope_values": "|".join(
            slopes
        ),
        "rescale_intercept_values": "|".join(
            intercepts
        ),
        "rescale_slope_variant_count": int(
            len(slopes)
        ),
        "rescale_intercept_variant_count": int(
            len(intercepts)
        ),
        "maximum_number_of_frames": (
            maximum_number_of_frames
        ),
        "selection_score": float(
            selection_score
        ),
    }


def create_issue_flags(
    selected: dict[str, Any],
    series_count: int,
    competitive_second: bool,
) -> list[str]:
    flags: list[str] = []

    if not bool_value(
        selected["is_ct"]
    ):
        flags.append(
            "selected_series_not_ct"
        )

    if not bool_value(
        selected["is_axial"]
    ):
        flags.append(
            "selected_series_not_axial"
        )

    if bool_value(
        selected["is_localizer"]
    ):
        flags.append(
            "selected_series_is_localizer"
        )

    if series_count > 1:
        flags.append(
            "multiple_series"
        )

    if competitive_second:
        flags.append(
            "competitive_second_series"
        )

    if pd.isna(
        selected[
            "pixel_spacing_row"
        ]
    ):
        flags.append(
            "missing_pixel_spacing"
        )

    if pd.isna(
        selected[
            "median_z_spacing"
        ]
    ):
        flags.append(
            "missing_z_spacing"
        )

    if bool_value(
        selected[
            "irregular_spacing"
        ]
    ):
        flags.append(
            "irregular_z_spacing"
        )

    if not bool_value(
        selected[
            "orientation_consistent"
        ]
    ):
        flags.append(
            "orientation_inconsistent"
        )

    if int(
        selected[
            "duplicate_z_position_count"
        ]
    ) > 0:
        flags.append(
            "duplicate_z_positions"
        )

    if int(
        selected[
            "duplicate_sop_uid_count"
        ]
    ) > 0:
        flags.append(
            "duplicate_sop_uids"
        )

    if int(
        selected[
            "matrix_variant_count"
        ]
    ) > 1:
        flags.append(
            "mixed_matrix_dimensions"
        )

    if int(
        selected[
            "rescale_slope_variant_count"
        ]
    ) > 1:
        flags.append(
            "mixed_rescale_slope"
        )

    if int(
        selected[
            "rescale_intercept_variant_count"
        ]
    ) > 1:
        flags.append(
            "mixed_rescale_intercept"
        )

    if int(
        selected[
            "maximum_number_of_frames"
        ]
    ) > 1:
        flags.append(
            "multi_frame_dicom"
        )

    if int(
        selected[
            "effective_slice_count"
        ]
    ) < 16:
        flags.append(
            "very_low_slice_count"
        )

    return flags


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print()
    print(
        "=" * 70
    )
    print(
        " Phase 4 DICOM Geometry Analysis v2"
    )
    print(
        "=" * 70
    )
    print(
        f"Header file: {HEADER_FILE}"
    )
    print()

    if not HEADER_FILE.exists():
        raise FileNotFoundError(
            "dicom_headers.csv was not found. "
            "Run phase4_dicom_header_extract_v2.py first."
        )

    headers_df = safe_read_text_csv(
        HEADER_FILE
    )

    labels_df = safe_read_text_csv(
        LABEL_FILE
    )

    case_column = find_column(
        list(labels_df.columns),
        CASE_ID_CANDIDATES,
    )

    if case_column is None:
        raise RuntimeError(
            "No case ID column was found "
            "in labels_structured.csv."
        )

    expected_cases = {
        normalize_case_id(value)
        for value in labels_df[
            case_column
        ]
    }

    expected_cases.discard("")

    headers_df["case_id"] = (
        headers_df["case_id"]
        .map(normalize_case_id)
    )

    headers_df["series_uid"] = (
        headers_df["series_uid"]
        .astype(str)
        .str.strip()
    )

    print(
        f"Header records : "
        f"{len(headers_df)}"
    )
    print(
        f"Expected cases : "
        f"{len(expected_cases)}"
    )
    print()

    # -------------------------------------------------------------------------
    # Analyze every DICOM series
    # -------------------------------------------------------------------------

    series_rows: list[
        dict[str, Any]
    ] = []

    grouped_series = headers_df.groupby(
        [
            "case_id",
            "series_uid",
        ],
        dropna=False,
        sort=True,
    )

    total_groups = grouped_series.ngroups

    for index, (
        (
            case_id,
            series_uid,
        ),
        group_dataframe,
    ) in enumerate(
        grouped_series,
        start=1,
    ):
        series_rows.append(
            analyze_series(
                case_id=str(case_id),
                series_uid=str(
                    series_uid
                ),
                series_df=(
                    group_dataframe
                ),
            )
        )

        if (
            index % 250 == 0
            or index == total_groups
        ):
            print(
                f"Series analyzed: "
                f"{index}/{total_groups}"
            )

    series_inventory_df = (
        pd.DataFrame(
            series_rows
        )
    )

    series_inventory_df.to_csv(
        SERIES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Select one primary series per case
    # -------------------------------------------------------------------------

    case_rows: list[
        dict[str, Any]
    ] = []

    review_rows: list[
        dict[str, Any]
    ] = []

    selected_file_rows: list[
        dict[str, Any]
    ] = []

    for case_index, case_id in enumerate(
        sorted(expected_cases),
        start=1,
    ):
        case_series = (
            series_inventory_df[
                series_inventory_df[
                    "case_id"
                ].astype(str)
                == str(case_id)
            ]
            .copy()
        )

        if case_series.empty:
            missing_row = {
                "case_id": case_id,
                "split": "",
                "total_dicom_files": 0,
                "series_count": 0,
                "selected_series_uid": "",
                "selected_series_found": False,
                "issue_flags": (
                    "no_readable_dicom"
                ),
                "requires_review": True,
            }

            case_rows.append(
                missing_row
            )

            review_rows.append(
                missing_row
            )

            continue

        case_series[
            "selection_score"
        ] = numeric_series(
            case_series[
                "selection_score"
            ]
        )

        case_series[
            "effective_slice_count"
        ] = numeric_series(
            case_series[
                "effective_slice_count"
            ]
        )

        case_series[
            "physical_z_coverage"
        ] = numeric_series(
            case_series[
                "physical_z_coverage"
            ]
        )

        case_series = (
            case_series.sort_values(
                [
                    "selection_score",
                    "effective_slice_count",
                    "physical_z_coverage",
                ],
                ascending=False,
                na_position="last",
            )
        )

        selected = (
            case_series
            .iloc[0]
            .to_dict()
        )

        competitive_second = False

        if len(case_series) > 1:
            first_score = float(
                case_series
                .iloc[0][
                    "selection_score"
                ]
            )

            second_score = float(
                case_series
                .iloc[1][
                    "selection_score"
                ]
            )

            ratio = (
                second_score
                / first_score
                if first_score != 0
                else 0.0
            )

            competitive_second = bool(
                ratio >= 0.95
                and bool_value(
                    case_series
                    .iloc[1][
                        "is_ct"
                    ]
                )
                and not bool_value(
                    case_series
                    .iloc[1][
                        "is_localizer"
                    ]
                )
            )

        flags = create_issue_flags(
            selected=selected,
            series_count=len(
                case_series
            ),
            competitive_second=(
                competitive_second
            ),
        )

        selected_uid = str(
            selected[
                "series_uid"
            ]
        )

        total_dicom_files = int(
            numeric_series(
                case_series[
                    "dicom_file_count"
                ]
            )
            .fillna(0)
            .sum()
        )

        case_row = {
            **selected,
            "total_dicom_files": (
                total_dicom_files
            ),
            "series_count": int(
                len(case_series)
            ),
            "selected_series_uid": (
                selected_uid
            ),
            "selected_series_found": True,
            "competitive_second_series": (
                competitive_second
            ),
            "issue_flags": "|".join(
                flags
            ),
            "requires_review": bool(
                flags
            ),
        }

        case_rows.append(
            case_row
        )

        if flags:
            review_rows.append(
                case_row
            )

        selected_headers = (
            headers_df[
                (
                    headers_df[
                        "case_id"
                    ].astype(str)
                    == str(case_id)
                )
                & (
                    headers_df[
                        "series_uid"
                    ].astype(str)
                    == selected_uid
                )
            ]
        )

        for _, header_row in (
            selected_headers.iterrows()
        ):
            selected_file_rows.append(
                {
                    "case_id": case_id,
                    "split": header_row.get(
                        "split",
                        "",
                    ),
                    "selected_series_uid": (
                        selected_uid
                    ),
                    "relative_dicom_path": (
                        header_row[
                            "relative_path"
                        ]
                    ),
                    "instance_number": (
                        header_row[
                            "instance_number"
                        ]
                    ),
                    "sop_uid": (
                        header_row[
                            "sop_uid"
                        ]
                    ),
                    "image_position_json": (
                        header_row[
                            "image_position_json"
                        ]
                    ),
                    "image_orientation_json": (
                        header_row[
                            "image_orientation_json"
                        ]
                    ),
                }
            )

        if (
            case_index % 250 == 0
            or case_index
            == len(expected_cases)
        ):
            print(
                f"Cases selected: "
                f"{case_index}/"
                f"{len(expected_cases)}"
            )

    case_df = pd.DataFrame(
        case_rows
    )

    review_df = pd.DataFrame(
        review_rows
    )

    selected_files_df = (
        pd.DataFrame(
            selected_file_rows
        )
    )

    case_df.to_csv(
        CASE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    review_df.to_csv(
        REVIEW_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    selected_files_df.to_csv(
        SELECTED_FILES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    selected_df = case_df[
        case_df[
            "selected_series_found"
        ].map(bool_value)
    ].copy()

    # Convert important columns to numeric.
    numeric_columns = [
        "rows",
        "columns",
        "effective_slice_count",
        "median_z_spacing",
        "pixel_spacing_row",
        "pixel_spacing_column",
        "slice_thickness",
        "physical_z_coverage",
        "duplicate_z_position_count",
        "series_count",
    ]

    for column in numeric_columns:
        if column in selected_df.columns:
            selected_df[
                column
            ] = numeric_series(
                selected_df[column]
            )

    # -------------------------------------------------------------------------
    # Distribution outputs
    # -------------------------------------------------------------------------

    matrix_distribution = (
        selected_df.groupby(
            [
                "rows",
                "columns",
            ],
            dropna=False,
        )
        .size()
        .reset_index(
            name="case_count"
        )
        .sort_values(
            "case_count",
            ascending=False,
        )
    )

    matrix_distribution.to_csv(
        MATRIX_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    slice_count = selected_df[
        "effective_slice_count"
    ]

    slice_groups = [
        {
            "group": "less_than_32",
            "case_count": int(
                (
                    slice_count < 32
                ).sum()
            ),
        },
        {
            "group": "32_to_63",
            "case_count": int(
                (
                    (slice_count >= 32)
                    & (slice_count < 64)
                ).sum()
            ),
        },
        {
            "group": "64_to_127",
            "case_count": int(
                (
                    (slice_count >= 64)
                    & (slice_count < 128)
                ).sum()
            ),
        },
        {
            "group": "128_to_255",
            "case_count": int(
                (
                    (slice_count >= 128)
                    & (slice_count < 256)
                ).sum()
            ),
        },
        {
            "group": "256_or_more",
            "case_count": int(
                (
                    slice_count >= 256
                ).sum()
            ),
        },
    ]

    pd.DataFrame(
        slice_groups
    ).to_csv(
        SLICE_COUNT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    z_spacing = selected_df[
        "median_z_spacing"
    ]

    z_groups = [
        {
            "group": "up_to_1_0_mm",
            "case_count": int(
                (
                    z_spacing <= 1.0
                ).sum()
            ),
        },
        {
            "group": "above_1_0_to_1_5_mm",
            "case_count": int(
                (
                    (z_spacing > 1.0)
                    & (z_spacing <= 1.5)
                ).sum()
            ),
        },
        {
            "group": "above_1_5_to_2_0_mm",
            "case_count": int(
                (
                    (z_spacing > 1.5)
                    & (z_spacing <= 2.0)
                ).sum()
            ),
        },
        {
            "group": "above_2_0_to_3_0_mm",
            "case_count": int(
                (
                    (z_spacing > 2.0)
                    & (z_spacing <= 3.0)
                ).sum()
            ),
        },
        {
            "group": "above_3_0_mm",
            "case_count": int(
                (
                    z_spacing > 3.0
                ).sum()
            ),
        },
        {
            "group": "missing",
            "case_count": int(
                z_spacing.isna().sum()
            ),
        },
    ]

    pd.DataFrame(
        z_groups
    ).to_csv(
        Z_SPACING_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    issue_counter: Counter[str] = (
        Counter()
    )

    for value in case_df[
        "issue_flags"
    ].fillna(""):
        for issue in str(
            value
        ).split("|"):
            issue = issue.strip()

            if issue:
                issue_counter[
                    issue
                ] += 1

    pd.DataFrame(
        [
            {
                "issue": issue,
                "case_count": count,
            }
            for issue, count
            in issue_counter.most_common()
        ]
    ).to_csv(
        ISSUE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    native_512 = int(
        (
            (selected_df["rows"] == 512)
            & (
                selected_df[
                    "columns"
                ]
                == 512
            )
        ).sum()
    )

    thin_up_to_2 = int(
        (
            z_spacing <= 2.0
        ).sum()
    )

    thick_above_3 = int(
        (
            z_spacing > 3.0
        ).sum()
    )

    fewer_than_64 = int(
        (
            slice_count < 64
        ).sum()
    )

    duplicate_z_cases = int(
        (
            selected_df[
                "duplicate_z_position_count"
            ]
            > 0
        ).sum()
    )

    irregular_cases = int(
        selected_df[
            "irregular_spacing"
        ]
        .map(bool_value)
        .sum()
    )

    multiple_series_cases = int(
        (
            selected_df[
                "series_count"
            ]
            > 1
        ).sum()
    )

    summary = {
        "version": "v2",
        "generated_utc": utc_now(),
        "expected_cases": len(
            expected_cases
        ),
        "selected_series_cases": int(
            len(selected_df)
        ),
        "total_header_records": int(
            len(headers_df)
        ),
        "total_series": int(
            len(series_inventory_df)
        ),
        "multiple_series_cases": (
            multiple_series_cases
        ),
        "native_512x512_cases": (
            native_512
        ),
        "z_spacing_up_to_2mm_cases": (
            thin_up_to_2
        ),
        "z_spacing_above_3mm_cases": (
            thick_above_3
        ),
        "cases_with_fewer_than_64_slices": (
            fewer_than_64
        ),
        "cases_with_duplicate_z_positions": (
            duplicate_z_cases
        ),
        "cases_with_irregular_z_spacing": (
            irregular_cases
        ),
        "cases_requiring_review": int(
            len(review_df)
        ),
        "distributions": {
            "effective_slice_count": (
                quantile_summary(
                    selected_df[
                        "effective_slice_count"
                    ]
                )
            ),
            "pixel_spacing_row": (
                quantile_summary(
                    selected_df[
                        "pixel_spacing_row"
                    ]
                )
            ),
            "pixel_spacing_column": (
                quantile_summary(
                    selected_df[
                        "pixel_spacing_column"
                    ]
                )
            ),
            "median_z_spacing": (
                quantile_summary(
                    selected_df[
                        "median_z_spacing"
                    ]
                )
            ),
            "slice_thickness": (
                quantile_summary(
                    selected_df[
                        "slice_thickness"
                    ]
                )
            ),
            "physical_z_coverage": (
                quantile_summary(
                    selected_df[
                        "physical_z_coverage"
                    ]
                )
            ),
        },
        "issue_counts": dict(
            issue_counter
        ),
        "outputs": {
            "series_inventory": str(
                SERIES_OUTPUT
            ),
            "case_geometry": str(
                CASE_OUTPUT
            ),
            "selected_series_manifest": str(
                SELECTED_FILES_OUTPUT
            ),
            "review_cases": str(
                REVIEW_OUTPUT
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
    print(
        "=" * 70
    )
    print(
        " Phase 4 DICOM Geometry Summary"
    )
    print(
        "=" * 70
    )
    print(
        f"Expected cases                  : "
        f"{len(expected_cases)}"
    )
    print(
        f"Selected-series cases           : "
        f"{len(selected_df)}"
    )
    print(
        f"Header records                  : "
        f"{len(headers_df)}"
    )
    print(
        f"Total DICOM series              : "
        f"{len(series_inventory_df)}"
    )
    print(
        f"Cases with multiple series      : "
        f"{multiple_series_cases}"
    )
    print(
        f"Native 512x512 cases            : "
        f"{native_512}"
    )
    print(
        f"Cases with z-spacing <= 2 mm    : "
        f"{thin_up_to_2}"
    )
    print(
        f"Cases with z-spacing > 3 mm     : "
        f"{thick_above_3}"
    )
    print(
        f"Cases with fewer than 64 slices : "
        f"{fewer_than_64}"
    )
    print(
        f"Cases with duplicate z position : "
        f"{duplicate_z_cases}"
    )
    print(
        f"Cases with irregular z spacing  : "
        f"{irregular_cases}"
    )
    print(
        f"Cases requiring review          : "
        f"{len(review_df)}"
    )
    print()
    print(
        "Effective slice-count distribution:"
    )
    print(
        json.dumps(
            summary[
                "distributions"
            ][
                "effective_slice_count"
            ],
            ensure_ascii=False,
            indent=2,
        )
    )
    print()
    print(
        "Median z-spacing distribution:"
    )
    print(
        json.dumps(
            summary[
                "distributions"
            ][
                "median_z_spacing"
            ],
            ensure_ascii=False,
            indent=2,
        )
    )
    print()
    print(
        f"Summary: {SUMMARY_OUTPUT}"
    )
    print(
        "=" * 70
    )
    print()
    print(
        "Phase 4 DICOM geometry analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
