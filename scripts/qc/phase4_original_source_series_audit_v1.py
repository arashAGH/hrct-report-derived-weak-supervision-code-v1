#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import hashlib
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pydicom


# =============================================================================
# Fixed paths
# =============================================================================

SOURCE_ROOT = Path(
    str(require_env_path("HRCT_ORIGINAL_SOURCE_ROOT"))
)

PHASE4 = Path(
    str(phase4_root())
)

GEOMETRY_DIR = (
    PHASE4
    / "01_canonical_dataset"
    / "audits"
    / "dicom_geometry_v1"
)

PHASE4_HEADERS = (
    GEOMETRY_DIR
    / "dicom_headers.csv"
)

PHASE4_CASE_GEOMETRY = (
    GEOMETRY_DIR
    / "dicom_case_geometry.csv"
)

OUTPUT_DIR = (
    PHASE4
    / "01_canonical_dataset"
    / "audits"
    / "original_source_series_v1"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SOURCE_SERIES_OUTPUT = (
    OUTPUT_DIR
    / "original_source_series_inventory.csv"
)

CASE_MATCH_OUTPUT = (
    OUTPUT_DIR
    / "phase4_to_original_series_match.csv"
)

PHASE4_THICKNESS_OUTPUT = (
    OUTPUT_DIR
    / "phase4_selected_thickness_by_case.csv"
)

CASE_SERIES_OPTIONS_OUTPUT = (
    OUTPUT_DIR
    / "original_axial_series_options_by_case.csv"
)

EXTENSION_OUTPUT = (
    OUTPUT_DIR
    / "original_source_file_extension_inventory.csv"
)

ERROR_OUTPUT = (
    OUTPUT_DIR
    / "original_source_dicom_read_errors.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "source_phase4_1p5mm_verification.json"
)


# =============================================================================
# Configuration
# =============================================================================

TARGET_THICKNESS_MM = 1.5

# Exact-like tolerance is useful for values stored as 1.499 or 1.50.
EXACT_TOLERANCE_MM = 0.05

# Compatible tolerance allows small scanner/header variation.
COMPATIBLE_TOLERANCE_MM = 0.15

DUPLICATE_POSITION_TOLERANCE_MM = 0.01
AXIAL_NORMAL_Z_THRESHOLD = 0.90

SKIP_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".csv",
    ".json",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".xml",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".zip",
    ".rar",
    ".7z",
    ".py",
    ".md",
    ".rtf",
}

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

SPECIFIC_TAGS = [
    "SOPInstanceUID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "Modality",
    "SeriesNumber",
    "InstanceNumber",
    "SeriesDescription",
    "ProtocolName",
    "ImageType",
    "Rows",
    "Columns",
    "PixelSpacing",
    "SliceThickness",
    "SpacingBetweenSlices",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "SliceLocation",
    "RescaleSlope",
    "RescaleIntercept",
    "ConvolutionKernel",
    "Manufacturer",
    "ManufacturerModelName",
]


# =============================================================================
# Generic helpers
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_case_id(value: Any) -> str:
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

    for suffix in [
        ".nii.gz",
        ".npz",
        ".npy",
        ".dcm",
        ".dicom",
        ".txt",
        ".json",
        ".csv",
        ".pdf",
    ]:
        if text.lower().endswith(suffix):
            text = text[:-len(suffix)]
            break

    return text.strip()


def safe_read_csv_text(path: Path) -> pd.DataFrame:
    last_error: Optional[Exception] = None

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "cp1256",
        "latin1",
    ]:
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


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    try:
        result = float(value)
    except Exception:
        return None

    if not math.isfinite(result):
        return None

    return result


def safe_int(value: Any) -> Optional[int]:
    numeric = safe_float(value)

    if numeric is None:
        return None

    return int(round(numeric))


def numeric_list(
    value: Any,
    expected_length: Optional[int] = None,
) -> Optional[list[float]]:
    if value is None:
        return None

    try:
        result = [
            float(item)
            for item in value
        ]
    except Exception:
        return None

    if (
        expected_length is not None
        and len(result) != expected_length
    ):
        return None

    return result


def parse_json_list(
    value: Any,
    expected_length: Optional[int] = None,
) -> Optional[list[float]]:
    text = str(value).strip()

    if text.lower() in {
        "",
        "none",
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
        and len(result) != expected_length
    ):
        return None

    return result


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    try:
        if hasattr(value, "__iter__"):
            return "|".join(
                str(item)
                for item in value
            )
    except Exception:
        pass

    return str(value).strip()


def median_or_none(
    values: list[float],
) -> Optional[float]:
    if not values:
        return None

    return float(
        statistics.median(values)
    )


def quantile_summary(
    values: list[float],
) -> dict[str, Any]:
    cleaned = np.asarray(
        [
            float(value)
            for value in values
            if value is not None
            and math.isfinite(float(value))
        ],
        dtype=np.float64,
    )

    if cleaned.size == 0:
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
        "count": int(cleaned.size),
        "minimum": float(np.min(cleaned)),
        "p05": float(np.quantile(cleaned, 0.05)),
        "p25": float(np.quantile(cleaned, 0.25)),
        "median": float(np.quantile(cleaned, 0.50)),
        "p75": float(np.quantile(cleaned, 0.75)),
        "p95": float(np.quantile(cleaned, 0.95)),
        "maximum": float(np.max(cleaned)),
        "mean": float(np.mean(cleaned)),
    }


def is_near_target(
    value: Optional[float],
    tolerance: float,
) -> bool:
    if value is None:
        return False

    return abs(
        value - TARGET_THICKNESS_MM
    ) <= tolerance


def orientation_normal(
    orientation: Optional[list[float]],
) -> Optional[np.ndarray]:
    if orientation is None or len(orientation) != 6:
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

    for position in sorted_positions[1:]:
        if (
            abs(position - result[-1])
            > DUPLICATE_POSITION_TOLERANCE_MM
        ):
            result.append(position)

    return result


def hash_text(value: str) -> str:
    return hashlib.sha256(
        value.encode(
            "utf-8",
            errors="ignore",
        )
    ).hexdigest()[:16]


# =============================================================================
# Load Phase 4 reference
# =============================================================================

def load_phase4_reference() -> tuple[
    pd.DataFrame,
    dict[str, str],
    dict[str, dict[str, Any]],
    set[str],
]:
    if not PHASE4_HEADERS.exists():
        raise FileNotFoundError(
            f"Phase 4 headers not found: {PHASE4_HEADERS}"
        )

    headers_df = safe_read_csv_text(
        PHASE4_HEADERS
    )

    required_columns = {
        "case_id",
        "series_uid",
        "sop_uid",
        "slice_thickness",
        "image_position_json",
        "image_orientation_json",
        "rows",
        "columns",
    }

    missing_columns = (
        required_columns
        - set(headers_df.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Phase 4 header CSV is missing columns: "
            f"{sorted(missing_columns)}"
        )

    headers_df["case_id"] = (
        headers_df["case_id"]
        .map(normalize_case_id)
    )

    expected_case_ids = {
        case_id
        for case_id in headers_df["case_id"]
        if case_id
    }

    sop_to_case: dict[str, str] = {}

    for _, row in headers_df.iterrows():
        sop_uid = str(
            row["sop_uid"]
        ).strip()

        case_id = normalize_case_id(
            row["case_id"]
        )

        if sop_uid and case_id:
            sop_to_case[sop_uid] = case_id

    phase4_case_stats: dict[
        str,
        dict[str, Any]
    ] = {}

    phase4_rows = []

    for case_id, case_df in headers_df.groupby(
        "case_id",
        sort=True,
    ):
        thickness_values = [
            value
            for value in (
                safe_float(item)
                for item in case_df[
                    "slice_thickness"
                ]
            )
            if value is not None
        ]

        rows_values = [
            value
            for value in (
                safe_int(item)
                for item in case_df["rows"]
            )
            if value is not None
        ]

        columns_values = [
            value
            for value in (
                safe_int(item)
                for item in case_df["columns"]
            )
            if value is not None
        ]

        series_uids = sorted(
            {
                str(value).strip()
                for value in case_df[
                    "series_uid"
                ]
                if str(value).strip()
            }
        )

        median_thickness = median_or_none(
            thickness_values
        )

        stat = {
            "case_id": case_id,
            "phase4_slice_count": int(
                len(case_df)
            ),
            "phase4_series_uid": (
                series_uids[0]
                if len(series_uids) == 1
                else "|".join(series_uids)
            ),
            "phase4_slice_thickness": (
                median_thickness
            ),
            "phase4_rows": (
                int(statistics.median(rows_values))
                if rows_values
                else None
            ),
            "phase4_columns": (
                int(statistics.median(columns_values))
                if columns_values
                else None
            ),
            "phase4_is_exact_1p5mm": (
                is_near_target(
                    median_thickness,
                    EXACT_TOLERANCE_MM,
                )
            ),
            "phase4_is_compatible_1p5mm": (
                is_near_target(
                    median_thickness,
                    COMPATIBLE_TOLERANCE_MM,
                )
            ),
        }

        phase4_case_stats[
            case_id
        ] = stat

        phase4_rows.append(stat)

    pd.DataFrame(
        phase4_rows
    ).to_csv(
        PHASE4_THICKNESS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        headers_df,
        sop_to_case,
        phase4_case_stats,
        expected_case_ids,
    )


# =============================================================================
# Source discovery
# =============================================================================

def candidate_tokens(value: str) -> list[str]:
    normalized = normalize_case_id(
        value
    )

    result = [normalized]

    for token in re.split(
        r"[^A-Za-z0-9]+",
        normalized,
    ):
        token = normalize_case_id(token)

        if token:
            result.append(token)

    prefixes = [
        "case_",
        "case-",
        "study_",
        "study-",
        "patient_",
        "patient-",
    ]

    for prefix in prefixes:
        if normalized.lower().startswith(
            prefix
        ):
            result.append(
                normalized[len(prefix):]
            )

    return list(
        dict.fromkeys(
            token
            for token in result
            if token
        )
    )


def identify_phase4_case_id(
    path: Path,
    expected_case_ids: set[str],
) -> str:
    try:
        relative_parts = (
            path.relative_to(
                SOURCE_ROOT
            ).parts
        )
    except ValueError:
        relative_parts = path.parts

    candidates = [
        path.stem,
        path.parent.name,
        *reversed(relative_parts),
    ]

    for raw_value in candidates:
        for token in candidate_tokens(
            str(raw_value)
        ):
            if token in expected_case_ids:
                return token

    return ""


def source_group_hash(path: Path) -> str:
    try:
        relative = path.relative_to(
            SOURCE_ROOT
        )

        first_component = (
            relative.parts[0]
            if relative.parts
            else path.parent.name
        )
    except ValueError:
        first_component = (
            path.parent.name
        )

    return hash_text(
        first_component
    )


def should_try_as_dicom(path: Path) -> bool:
    suffix = path.suffix.lower()

    if suffix in SKIP_EXTENSIONS:
        return False

    return True


def read_source_dicom(
    path: Path,
    resolved_case_id: str,
    group_hash: str,
) -> Optional[dict[str, Any]]:
    dataset = pydicom.dcmread(
        str(path),
        stop_before_pixels=True,
        force=True,
        specific_tags=SPECIFIC_TAGS,
    )

    sop_uid = clean_text(
        getattr(
            dataset,
            "SOPInstanceUID",
            "",
        )
    )

    series_uid = clean_text(
        getattr(
            dataset,
            "SeriesInstanceUID",
            "",
        )
    )

    study_uid = clean_text(
        getattr(
            dataset,
            "StudyInstanceUID",
            "",
        )
    )

    modality = clean_text(
        getattr(
            dataset,
            "Modality",
            "",
        )
    ).upper()

    rows = safe_int(
        getattr(
            dataset,
            "Rows",
            None,
        )
    )

    columns = safe_int(
        getattr(
            dataset,
            "Columns",
            None,
        )
    )

    # force=True may parse a non-DICOM file as an empty Dataset.
    if not (
        sop_uid
        and series_uid
        and (
            modality
            or rows is not None
            or columns is not None
        )
    ):
        return None

    return {
        "resolved_case_id": (
            resolved_case_id
        ),
        "source_group_hash": (
            group_hash
        ),
        "study_uid": study_uid,
        "series_uid": series_uid,
        "sop_uid": sop_uid,
        "modality": modality,
        "series_number": safe_int(
            getattr(
                dataset,
                "SeriesNumber",
                None,
            )
        ),
        "instance_number": safe_int(
            getattr(
                dataset,
                "InstanceNumber",
                None,
            )
        ),
        "series_description": clean_text(
            getattr(
                dataset,
                "SeriesDescription",
                "",
            )
        ),
        "protocol_name": clean_text(
            getattr(
                dataset,
                "ProtocolName",
                "",
            )
        ),
        "image_type": clean_text(
            getattr(
                dataset,
                "ImageType",
                "",
            )
        ),
        "rows": rows,
        "columns": columns,
        "pixel_spacing": numeric_list(
            getattr(
                dataset,
                "PixelSpacing",
                None,
            ),
            expected_length=2,
        ),
        "slice_thickness": safe_float(
            getattr(
                dataset,
                "SliceThickness",
                None,
            )
        ),
        "spacing_between_slices": safe_float(
            getattr(
                dataset,
                "SpacingBetweenSlices",
                None,
            )
        ),
        "image_position": numeric_list(
            getattr(
                dataset,
                "ImagePositionPatient",
                None,
            ),
            expected_length=3,
        ),
        "image_orientation": numeric_list(
            getattr(
                dataset,
                "ImageOrientationPatient",
                None,
            ),
            expected_length=6,
        ),
        "slice_location": safe_float(
            getattr(
                dataset,
                "SliceLocation",
                None,
            )
        ),
        "rescale_slope": safe_float(
            getattr(
                dataset,
                "RescaleSlope",
                None,
            )
        ),
        "rescale_intercept": safe_float(
            getattr(
                dataset,
                "RescaleIntercept",
                None,
            )
        ),
        "convolution_kernel": clean_text(
            getattr(
                dataset,
                "ConvolutionKernel",
                "",
            )
        ),
        "manufacturer": clean_text(
            getattr(
                dataset,
                "Manufacturer",
                "",
            )
        ),
        "manufacturer_model": clean_text(
            getattr(
                dataset,
                "ManufacturerModelName",
                "",
            )
        ),
    }


# =============================================================================
# Series geometry
# =============================================================================

def analyze_source_series(
    records: list[dict[str, Any]],
    selected_sop_uids: set[str],
    sop_to_case: dict[str, str],
) -> dict[str, Any]:
    first = records[0]

    normals = []

    for record in records:
        normal = orientation_normal(
            record[
                "image_orientation"
            ]
        )

        if normal is not None:
            normals.append(normal)

    reference_normal = (
        normals[0]
        if normals
        else None
    )

    axial_scores = [
        abs(float(normal[2]))
        for normal in normals
    ]

    median_axial_score = median_or_none(
        axial_scores
    )

    is_axial = bool(
        median_axial_score is not None
        and median_axial_score
        >= AXIAL_NORMAL_Z_THRESHOLD
    )

    positions = []

    for record in records:
        position = record[
            "image_position"
        ]

        coordinate = None

        if position is not None:
            position_array = np.asarray(
                position,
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

        elif record[
            "slice_location"
        ] is not None:
            coordinate = float(
                record[
                    "slice_location"
                ]
            )

        if coordinate is not None:
            positions.append(coordinate)

    unique_z = unique_positions(
        positions
    )

    z_differences = []

    if len(unique_z) >= 2:
        z_differences = [
            abs(
                unique_z[index + 1]
                - unique_z[index]
            )
            for index in range(
                len(unique_z) - 1
            )
        ]

        z_differences = [
            value
            for value in z_differences
            if value
            > DUPLICATE_POSITION_TOLERANCE_MM
        ]

    thickness_values = [
        record["slice_thickness"]
        for record in records
        if record[
            "slice_thickness"
        ] is not None
    ]

    spacing_between_values = [
        record[
            "spacing_between_slices"
        ]
        for record in records
        if record[
            "spacing_between_slices"
        ] is not None
    ]

    pixel_spacing_rows = [
        record["pixel_spacing"][0]
        for record in records
        if record[
            "pixel_spacing"
        ] is not None
    ]

    pixel_spacing_columns = [
        record["pixel_spacing"][1]
        for record in records
        if record[
            "pixel_spacing"
        ] is not None
    ]

    rows_values = [
        record["rows"]
        for record in records
        if record["rows"] is not None
    ]

    columns_values = [
        record["columns"]
        for record in records
        if record["columns"] is not None
    ]

    matched_sops = [
        record["sop_uid"]
        for record in records
        if record["sop_uid"]
        in selected_sop_uids
    ]

    matched_phase4_cases = sorted(
        {
            sop_to_case[sop_uid]
            for sop_uid in matched_sops
            if sop_uid in sop_to_case
        }
    )

    median_thickness = median_or_none(
        thickness_values
    )

    median_z_spacing = median_or_none(
        z_differences
    )

    description_values = sorted(
        {
            record[
                "series_description"
            ]
            for record in records
            if record[
                "series_description"
            ]
        }
    )

    protocol_values = sorted(
        {
            record[
                "protocol_name"
            ]
            for record in records
            if record[
                "protocol_name"
            ]
        }
    )

    kernel_values = sorted(
        {
            record[
                "convolution_kernel"
            ]
            for record in records
            if record[
                "convolution_kernel"
            ]
        }
    )

    modality_values = sorted(
        {
            record["modality"]
            for record in records
            if record["modality"]
        }
    )

    return {
        "resolved_case_id": (
            first[
                "resolved_case_id"
            ]
        ),
        "source_group_hash": (
            first[
                "source_group_hash"
            ]
        ),
        "study_uid": (
            first["study_uid"]
        ),
        "series_uid": (
            first["series_uid"]
        ),
        "modality": "|".join(
            modality_values
        ),
        "series_number": (
            median_or_none(
                [
                    float(
                        record[
                            "series_number"
                        ]
                    )
                    for record in records
                    if record[
                        "series_number"
                    ] is not None
                ]
            )
        ),
        "series_description": "|".join(
            description_values
        ),
        "protocol_name": "|".join(
            protocol_values
        ),
        "convolution_kernel": "|".join(
            kernel_values
        ),
        "dicom_file_count": int(
            len(records)
        ),
        "effective_slice_count": int(
            len(unique_z)
            if unique_z
            else len(records)
        ),
        "rows": (
            int(statistics.median(rows_values))
            if rows_values
            else None
        ),
        "columns": (
            int(statistics.median(columns_values))
            if columns_values
            else None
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
        "slice_thickness": (
            median_thickness
        ),
        "median_z_spacing": (
            median_z_spacing
        ),
        "spacing_between_slices": (
            median_or_none(
                spacing_between_values
            )
        ),
        "is_axial": is_axial,
        "median_axial_score": (
            median_axial_score
        ),
        "matched_phase4_sop_count": int(
            len(matched_sops)
        ),
        "matched_phase4_case_ids": "|".join(
            matched_phase4_cases
        ),
        "is_exact_1p5mm": (
            is_near_target(
                median_thickness,
                EXACT_TOLERANCE_MM,
            )
        ),
        "is_compatible_1p5mm": (
            is_near_target(
                median_thickness,
                COMPATIBLE_TOLERANCE_MM,
            )
        ),
        "is_thicker_than_1p5mm": bool(
            median_thickness is not None
            and median_thickness
            > (
                TARGET_THICKNESS_MM
                + COMPATIBLE_TOLERANCE_MM
            )
        ),
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print()
    print("=" * 72)
    print(
        " Phase 4 Original Source Series Audit v1"
    )
    print("=" * 72)
    print(f"Source root : {SOURCE_ROOT}")
    print(f"Phase 4     : {PHASE4}")
    print()

    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Original source path not found: {SOURCE_ROOT}"
        )

    (
        phase4_headers,
        sop_to_case,
        phase4_case_stats,
        expected_case_ids,
    ) = load_phase4_reference()

    selected_sop_uids = set(
        sop_to_case.keys()
    )

    print(
        f"Phase 4 cases          : "
        f"{len(expected_case_ids)}"
    )
    print(
        f"Phase 4 selected SOPs  : "
        f"{len(selected_sop_uids)}"
    )
    print()

    extension_counter: Counter[str] = Counter()
    total_source_files = 0
    attempted_files = 0
    successful_dicom_files = 0
    non_dicom_attempts = 0
    read_errors = []

    source_records: list[
        dict[str, Any]
    ] = []

    for current_root, _, filenames in os.walk(
        SOURCE_ROOT
    ):
        current_path = Path(
            current_root
        )

        for filename in filenames:
            path = (
                current_path
                / filename
            )

            total_source_files += 1

            extension = (
                path.suffix.lower()
                if path.suffix
                else "[no_extension]"
            )

            extension_counter[
                extension
            ] += 1

            if not should_try_as_dicom(
                path
            ):
                continue

            attempted_files += 1

            resolved_case_id = (
                identify_phase4_case_id(
                    path,
                    expected_case_ids,
                )
            )

            group_hash = source_group_hash(
                path
            )

            try:
                record = read_source_dicom(
                    path=path,
                    resolved_case_id=(
                        resolved_case_id
                    ),
                    group_hash=group_hash,
                )

                if record is None:
                    non_dicom_attempts += 1
                    continue

                source_records.append(
                    record
                )

                successful_dicom_files += 1

            except Exception as exc:
                read_errors.append(
                    {
                        "source_group_hash": (
                            group_hash
                        ),
                        "file_extension": (
                            extension
                        ),
                        "error": str(exc),
                    }
                )

            if (
                total_source_files % 5000 == 0
            ):
                print(
                    f"Scanned {total_source_files} files | "
                    f"DICOM={successful_dicom_files} | "
                    f"errors={len(read_errors)}"
                )

    pd.DataFrame(
        [
            {
                "extension": extension,
                "file_count": count,
            }
            for extension, count
            in extension_counter.most_common()
        ]
    ).to_csv(
        EXTENSION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        read_errors
    ).to_csv(
        ERROR_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print(
        "Grouping original DICOMs by Series..."
    )

    grouped_records: dict[
        tuple[str, str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for record in source_records:
        source_case_key = (
            record[
                "resolved_case_id"
            ]
            or record[
                "source_group_hash"
            ]
        )

        key = (
            source_case_key,
            record["study_uid"],
            record["series_uid"],
        )

        grouped_records[key].append(
            record
        )

    series_rows = []

    for index, records in enumerate(
        grouped_records.values(),
        start=1,
    ):
        series_rows.append(
            analyze_source_series(
                records=records,
                selected_sop_uids=(
                    selected_sop_uids
                ),
                sop_to_case=sop_to_case,
            )
        )

        if (
            index % 500 == 0
            or index
            == len(grouped_records)
        ):
            print(
                f"Series analyzed: "
                f"{index}/{len(grouped_records)}"
            )

    series_df = pd.DataFrame(
        series_rows
    )

    if series_df.empty:
        raise RuntimeError(
            "No valid DICOM series were found "
            "inside the original source."
        )

    series_df = series_df.sort_values(
        [
            "resolved_case_id",
            "source_group_hash",
            "study_uid",
            "series_uid",
        ]
    )

    series_df.to_csv(
        SOURCE_SERIES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Original axial options for each resolved Phase 4 case
    # -------------------------------------------------------------------------

    option_rows = []

    resolved_series_df = series_df[
        series_df[
            "resolved_case_id"
        ].astype(str).str.len() > 0
    ].copy()

    for case_id, case_series in (
        resolved_series_df.groupby(
            "resolved_case_id",
            sort=True,
        )
    ):
        axial_series = case_series[
            case_series[
                "is_axial"
            ].astype(str).str.lower()
            .isin(
                [
                    "true",
                    "1",
                ]
            )
        ].copy()

        thickness_values = sorted(
            {
                round(
                    float(value),
                    4,
                )
                for value in pd.to_numeric(
                    axial_series[
                        "slice_thickness"
                    ],
                    errors="coerce",
                ).dropna()
            }
        )

        has_1p5 = any(
            is_near_target(
                value,
                COMPATIBLE_TOLERANCE_MM,
            )
            for value in thickness_values
        )

        has_thicker = any(
            value
            > (
                TARGET_THICKNESS_MM
                + COMPATIBLE_TOLERANCE_MM
            )
            for value in thickness_values
        )

        option_rows.append(
            {
                "case_id": case_id,
                "total_original_series": int(
                    len(case_series)
                ),
                "axial_series_count": int(
                    len(axial_series)
                ),
                "axial_thickness_values_mm": "|".join(
                    str(value)
                    for value in thickness_values
                ),
                "has_1p5mm_axial_series": (
                    has_1p5
                ),
                "has_thicker_axial_series": (
                    has_thicker
                ),
                "has_both_1p5_and_thicker": bool(
                    has_1p5
                    and has_thicker
                ),
            }
        )

    options_df = pd.DataFrame(
        option_rows
    )

    options_df.to_csv(
        CASE_SERIES_OPTIONS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Match each Phase 4 case to original source series
    # -------------------------------------------------------------------------

    match_rows = []

    for case_id in sorted(
        expected_case_ids
    ):
        phase4_stat = (
            phase4_case_stats[
                case_id
            ]
        )

        direct_candidates = series_df[
            series_df[
                "resolved_case_id"
            ].astype(str)
            == str(case_id)
        ].copy()

        sop_candidates = series_df[
            series_df[
                "matched_phase4_case_ids"
            ]
            .astype(str)
            .str.split("|")
            .apply(
                lambda values: (
                    case_id in values
                    if isinstance(
                        values,
                        list,
                    )
                    else False
                )
            )
        ].copy()

        candidate_df = pd.concat(
            [
                direct_candidates,
                sop_candidates,
            ],
            ignore_index=True,
        ).drop_duplicates(
            subset=[
                "study_uid",
                "series_uid",
            ]
        )

        if candidate_df.empty:
            match_rows.append(
                {
                    **phase4_stat,
                    "match_method": (
                        "unmatched"
                    ),
                    "original_series_uid": "",
                    "original_series_description": "",
                    "original_protocol_name": "",
                    "original_convolution_kernel": "",
                    "original_slice_count": None,
                    "original_slice_thickness": None,
                    "original_median_z_spacing": None,
                    "original_matched_sop_count": 0,
                    "original_is_compatible_1p5mm": False,
                    "selected_series_confirmed_1p5mm": False,
                }
            )
            continue

        candidate_df[
            "matched_phase4_sop_count"
        ] = pd.to_numeric(
            candidate_df[
                "matched_phase4_sop_count"
            ],
            errors="coerce",
        ).fillna(0)

        candidate_df[
            "effective_slice_count"
        ] = pd.to_numeric(
            candidate_df[
                "effective_slice_count"
            ],
            errors="coerce",
        )

        candidate_df[
            "slice_thickness"
        ] = pd.to_numeric(
            candidate_df[
                "slice_thickness"
            ],
            errors="coerce",
        )

        phase4_slice_count = int(
            phase4_stat[
                "phase4_slice_count"
            ]
        )

        candidate_df[
            "__slice_count_difference"
        ] = (
            candidate_df[
                "effective_slice_count"
            ]
            - phase4_slice_count
        ).abs()

        phase4_thickness = (
            phase4_stat[
                "phase4_slice_thickness"
            ]
        )

        if phase4_thickness is not None:
            candidate_df[
                "__thickness_difference"
            ] = (
                candidate_df[
                    "slice_thickness"
                ]
                - float(
                    phase4_thickness
                )
            ).abs()
        else:
            candidate_df[
                "__thickness_difference"
            ] = np.inf

        candidate_df = (
            candidate_df.sort_values(
                [
                    "matched_phase4_sop_count",
                    "__slice_count_difference",
                    "__thickness_difference",
                ],
                ascending=[
                    False,
                    True,
                    True,
                ],
                na_position="last",
            )
        )

        selected = (
            candidate_df
            .iloc[0]
            .to_dict()
        )

        matched_sop_count = int(
            selected[
                "matched_phase4_sop_count"
            ]
        )

        if matched_sop_count > 0:
            match_method = (
                "exact_sop_uid_match"
            )
        elif str(
            selected[
                "resolved_case_id"
            ]
        ) == str(case_id):
            match_method = (
                "case_id_geometry_match"
            )
        else:
            match_method = (
                "geometry_only_candidate"
            )

        original_thickness = (
            safe_float(
                selected[
                    "slice_thickness"
                ]
            )
        )

        original_is_1p5 = (
            is_near_target(
                original_thickness,
                COMPATIBLE_TOLERANCE_MM,
            )
        )

        phase4_is_1p5 = bool(
            phase4_stat[
                "phase4_is_compatible_1p5mm"
            ]
        )

        match_rows.append(
            {
                **phase4_stat,
                "match_method": (
                    match_method
                ),
                "original_series_uid": (
                    selected[
                        "series_uid"
                    ]
                ),
                "original_series_description": (
                    selected[
                        "series_description"
                    ]
                ),
                "original_protocol_name": (
                    selected[
                        "protocol_name"
                    ]
                ),
                "original_convolution_kernel": (
                    selected[
                        "convolution_kernel"
                    ]
                ),
                "original_slice_count": (
                    safe_int(
                        selected[
                            "effective_slice_count"
                        ]
                    )
                ),
                "original_slice_thickness": (
                    original_thickness
                ),
                "original_median_z_spacing": (
                    safe_float(
                        selected[
                            "median_z_spacing"
                        ]
                    )
                ),
                "original_matched_sop_count": (
                    matched_sop_count
                ),
                "original_is_compatible_1p5mm": (
                    original_is_1p5
                ),
                "selected_series_confirmed_1p5mm": bool(
                    phase4_is_1p5
                    and original_is_1p5
                ),
            }
        )

    match_df = pd.DataFrame(
        match_rows
    )

    match_df.to_csv(
        CASE_MATCH_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Final verification
    # -------------------------------------------------------------------------

    phase4_thickness_values = [
        stat[
            "phase4_slice_thickness"
        ]
        for stat in phase4_case_stats.values()
        if stat[
            "phase4_slice_thickness"
        ] is not None
    ]

    phase4_1p5_cases = int(
        match_df[
            "phase4_is_compatible_1p5mm"
        ].astype(bool).sum()
    )

    exact_sop_match_cases = int(
        (
            match_df[
                "match_method"
            ]
            == "exact_sop_uid_match"
        ).sum()
    )

    case_geometry_match_cases = int(
        (
            match_df[
                "match_method"
            ]
            == "case_id_geometry_match"
        ).sum()
    )

    unmatched_cases = int(
        (
            match_df[
                "match_method"
            ]
            == "unmatched"
        ).sum()
    )

    matched_original_df = match_df[
        match_df[
            "match_method"
        ]
        != "unmatched"
    ].copy()

    matched_original_1p5_cases = int(
        matched_original_df[
            "original_is_compatible_1p5mm"
        ].astype(bool).sum()
    )

    confirmed_1p5_cases = int(
        match_df[
            "selected_series_confirmed_1p5mm"
        ].astype(bool).sum()
    )

    total_cases = len(
        expected_case_ids
    )

    matched_original_cases = len(
        matched_original_df
    )

    phase4_1p5_fraction = (
        phase4_1p5_cases
        / total_cases
        if total_cases
        else 0.0
    )

    original_match_fraction = (
        matched_original_cases
        / total_cases
        if total_cases
        else 0.0
    )

    original_1p5_fraction = (
        matched_original_1p5_cases
        / matched_original_cases
        if matched_original_cases
        else 0.0
    )

    if (
        phase4_1p5_fraction >= 0.95
        and original_match_fraction >= 0.90
        and original_1p5_fraction >= 0.95
    ):
        final_decision = (
            "CONFIRMED_SELECTED_SERIES_IS_APPROX_1P5MM"
        )
    elif (
        phase4_1p5_fraction >= 0.95
        and original_match_fraction < 0.90
    ):
        final_decision = (
            "PHASE4_HEADERS_SUPPORT_1P5MM_"
            "BUT_ORIGINAL_LINKAGE_IS_INCOMPLETE"
        )
    else:
        final_decision = (
            "SELECTED_SERIES_NOT_CONFIRMED_AS_1P5MM"
        )

    original_axial_df = series_df[
        series_df[
            "is_axial"
        ].astype(str).str.lower()
        .isin(
            [
                "true",
                "1",
            ]
        )
    ].copy()

    original_axial_thickness = [
        float(value)
        for value in pd.to_numeric(
            original_axial_df[
                "slice_thickness"
            ],
            errors="coerce",
        ).dropna()
    ]

    cases_with_both = 0

    if not options_df.empty:
        cases_with_both = int(
            options_df[
                "has_both_1p5_and_thicker"
            ].astype(bool).sum()
        )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "read_only": True,
        "pixel_data_loaded": False,
        "source_root": str(
            SOURCE_ROOT
        ),
        "phase4_root": str(
            PHASE4
        ),
        "source_inventory": {
            "total_files": (
                total_source_files
            ),
            "files_attempted_as_dicom": (
                attempted_files
            ),
            "successful_dicom_files": (
                successful_dicom_files
            ),
            "non_dicom_attempts": (
                non_dicom_attempts
            ),
            "dicom_read_errors": (
                len(read_errors)
            ),
            "total_dicom_series": (
                len(series_df)
            ),
            "axial_dicom_series": (
                len(original_axial_df)
            ),
            "resolved_phase4_case_ids": int(
                series_df[
                    "resolved_case_id"
                ].astype(str).str.len()
                .gt(0)
                .sum()
            ),
        },
        "original_series": {
            "axial_slice_thickness_distribution": (
                quantile_summary(
                    original_axial_thickness
                )
            ),
            "cases_with_both_1p5mm_and_thicker_axial_series": (
                cases_with_both
            ),
        },
        "phase4_selected_series": {
            "total_cases": (
                total_cases
            ),
            "slice_thickness_distribution": (
                quantile_summary(
                    phase4_thickness_values
                )
            ),
            "cases_compatible_with_1p5mm": (
                phase4_1p5_cases
            ),
            "fraction_compatible_with_1p5mm": (
                phase4_1p5_fraction
            ),
        },
        "source_phase4_matching": {
            "exact_sop_uid_match_cases": (
                exact_sop_match_cases
            ),
            "case_id_geometry_match_cases": (
                case_geometry_match_cases
            ),
            "matched_original_cases": (
                matched_original_cases
            ),
            "unmatched_cases": (
                unmatched_cases
            ),
            "original_match_fraction": (
                original_match_fraction
            ),
            "matched_original_1p5mm_cases": (
                matched_original_1p5_cases
            ),
            "matched_original_1p5mm_fraction": (
                original_1p5_fraction
            ),
            "fully_confirmed_1p5mm_cases": (
                confirmed_1p5_cases
            ),
        },
        "final_decision": (
            final_decision
        ),
        "interpretation": {
            "slice_thickness": (
                "Physical reconstructed thickness "
                "of each acquired image."
            ),
            "median_z_spacing": (
                "Physical distance between neighboring "
                "image positions."
            ),
            "thin_gapped_hrct_condition": (
                "SliceThickness approximately 1.5 mm "
                "with z-spacing approximately 8 mm."
            ),
        },
        "outputs": {
            "source_series_inventory": str(
                SOURCE_SERIES_OUTPUT
            ),
            "phase4_case_match": str(
                CASE_MATCH_OUTPUT
            ),
            "phase4_thickness": str(
                PHASE4_THICKNESS_OUTPUT
            ),
            "case_series_options": str(
                CASE_SERIES_OPTIONS_OUTPUT
            ),
            "extension_inventory": str(
                EXTENSION_OUTPUT
            ),
            "errors": str(
                ERROR_OUTPUT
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
    print("=" * 72)
    print(
        " Original Source and Phase 4 Verification Summary"
    )
    print("=" * 72)
    print(
        f"Total source files                  : "
        f"{total_source_files}"
    )
    print(
        f"Original DICOM files                : "
        f"{successful_dicom_files}"
    )
    print(
        f"Original DICOM series               : "
        f"{len(series_df)}"
    )
    print(
        f"Original axial series               : "
        f"{len(original_axial_df)}"
    )
    print(
        f"Cases with 1.5 mm + thicker axial   : "
        f"{cases_with_both}"
    )
    print(
        f"Phase 4 cases                       : "
        f"{total_cases}"
    )
    print(
        f"Phase 4 cases near 1.5 mm           : "
        f"{phase4_1p5_cases}"
    )
    print(
        f"Exact SOP UID matched cases         : "
        f"{exact_sop_match_cases}"
    )
    print(
        f"Case/geometry matched cases         : "
        f"{case_geometry_match_cases}"
    )
    print(
        f"Unmatched cases                     : "
        f"{unmatched_cases}"
    )
    print(
        f"Matched original series near 1.5 mm : "
        f"{matched_original_1p5_cases}"
    )
    print(
        f"Fully confirmed 1.5 mm cases        : "
        f"{confirmed_1p5_cases}"
    )
    print()
    print(
        "Phase 4 selected thickness distribution:"
    )
    print(
        json.dumps(
            summary[
                "phase4_selected_series"
            ][
                "slice_thickness_distribution"
            ],
            ensure_ascii=False,
            indent=2,
        )
    )
    print()
    print(
        f"FINAL DECISION: {final_decision}"
    )
    print()
    print(
        f"Summary: {SUMMARY_OUTPUT}"
    )
    print("=" * 72)
    print()
    print(
        "Original source series audit "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
