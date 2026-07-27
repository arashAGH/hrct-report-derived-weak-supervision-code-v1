#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


# =============================================================================
# Fixed paths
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

GEOMETRY_DIR = (
    CANONICAL
    / "audits"
    / "dicom_geometry_v1"
)

SELECTED_FILES_CSV = (
    GEOMETRY_DIR
    / "selected_series_file_manifest.csv"
)

CASE_GEOMETRY_CSV = (
    GEOMETRY_DIR
    / "dicom_case_geometry.csv"
)

LABELS_CSV = (
    METADATA_DIR
    / "labels_structured.csv"
)

DATASET_MANIFEST_CSV = (
    METADATA_DIR
    / "dataset_manifest.csv"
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
)

for directory in [
    MANIFEST_DIR,
    SCHEMA_DIR,
    AUDIT_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


CASE_OUTPUT = (
    MANIFEST_DIR
    / "phase4_case_manifest_v1.csv"
)

SLICE_OUTPUT = (
    MANIFEST_DIR
    / "phase4_slice_manifest_v1.csv"
)

TRIPLET_OUTPUT = (
    MANIFEST_DIR
    / "phase4_triplet_manifest_v1.csv"
)

SPLIT_OUTPUT = (
    MANIFEST_DIR
    / "phase4_split_summary_v1.csv"
)

CONFIG_OUTPUT = (
    SCHEMA_DIR
    / "preprocessing_v4_config.json"
)

TARGET_OUTPUT = (
    SCHEMA_DIR
    / "phase4_targets_17.json"
)

IRREGULAR_OUTPUT = (
    AUDIT_DIR
    / "irregular_spacing_cases_v1.csv"
)

NON512_OUTPUT = (
    AUDIT_DIR
    / "non_512_matrix_cases_v1.csv"
)

BUILD_SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "triplet_manifest_build_summary_v1.json"
)


# =============================================================================
# Configuration
# =============================================================================

LOCAL_SPACING_ABSOLUTE_TOLERANCE_MM = 0.20
LOCAL_SPACING_RELATIVE_TOLERANCE = 0.10

EXPECTED_SPLITS = [
    "train",
    "val",
    "test",
]

ALL_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "honeycombing",
    "consolidation",
    "bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "lymphadenopathy",
    "atelectasis",
    "mosaic_attenuation",
    "traction_bronchiectasis",
    "tree_in_bud",
]

EXCLUDED_TARGETS = {
    "traction_bronchiectasis": (
        "Excluded from primary modeling because "
        "the full dataset contains at most two positives."
    ),
    "tree_in_bud": (
        "Excluded from primary modeling because "
        "the full dataset contains at most two positives."
    ),
}

ACTIVE_TARGETS = [
    target
    for target in ALL_TARGETS
    if target not in EXCLUDED_TARGETS
]


# =============================================================================
# Helpers
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_read_csv_text(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required CSV was not found: {path}"
        )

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
    normalized = {
        str(column).strip().lower(): str(column)
        for column in columns
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[
                candidate.lower()
            ]

    return None


def safe_float(
    value: Any,
) -> Optional[float]:
    if value is None:
        return None

    try:
        number = float(value)
    except Exception:
        return None

    if not math.isfinite(number):
        return None

    return number


def safe_int(
    value: Any,
) -> Optional[int]:
    number = safe_float(value)

    if number is None:
        return None

    return int(round(number))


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


def parse_json_list(
    value: Any,
    expected_length: int,
) -> Optional[list[float]]:
    text = str(value).strip()

    if text.lower() in {
        "",
        "nan",
        "none",
        "null",
    }:
        return None

    try:
        parsed = json.loads(text)
        result = [
            float(item)
            for item in parsed
        ]
    except Exception:
        return None

    if len(result) != expected_length:
        return None

    return result


def orientation_normal_positive_z(
    orientation: Optional[list[float]],
) -> Optional[np.ndarray]:
    if orientation is None:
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

    normal = normal / magnitude

    # Standardize orientation so positive coordinate
    # always points toward positive patient-z.
    if normal[2] < 0:
        normal = -normal

    return normal


def physical_coordinate(
    image_position: Optional[list[float]],
    image_orientation: Optional[list[float]],
    instance_number: Optional[int],
) -> tuple[Optional[float], str]:
    if image_position is not None:
        position = np.asarray(
            image_position,
            dtype=np.float64,
        )

        normal = orientation_normal_positive_z(
            image_orientation
        )

        if normal is not None:
            return (
                float(
                    np.dot(
                        position,
                        normal,
                    )
                ),
                "image_position_projection",
            )

        return (
            float(image_position[2]),
            "image_position_z",
        )

    if instance_number is not None:
        return (
            float(instance_number),
            "instance_number_fallback",
        )

    return None, "missing"


def round_or_none(
    value: Optional[float],
    digits: int = 6,
) -> Optional[float]:
    if value is None:
        return None

    return round(
        float(value),
        digits,
    )


def json_write(
    path: Path,
    payload: Any,
) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# =============================================================================
# Load split information
# =============================================================================

def load_split_map() -> dict[str, str]:
    manifest_df = safe_read_csv_text(
        DATASET_MANIFEST_CSV
    )

    case_column = find_column(
        list(manifest_df.columns),
        [
            "case_id",
            "case_key",
            "study_id",
            "report_id",
            "accession",
            "accession_number",
            "patient_id",
            "id",
        ],
    )

    split_column = find_column(
        list(manifest_df.columns),
        [
            "split",
            "dataset_split",
            "set",
            "partition",
            "fold",
        ],
    )

    if case_column is None:
        raise RuntimeError(
            "No case ID column was found "
            "in dataset_manifest.csv."
        )

    if split_column is None:
        raise RuntimeError(
            "No split column was found "
            "in dataset_manifest.csv."
        )

    split_map: dict[str, str] = {}

    for _, row in manifest_df.iterrows():
        case_id = normalize_case_id(
            row[case_column]
        )

        split = (
            str(row[split_column])
            .strip()
            .lower()
        )

        if case_id and split:
            split_map[case_id] = split

    return split_map


# =============================================================================
# Target schema
# =============================================================================

def build_target_schema(
    split_map: dict[str, str],
) -> dict[str, Any]:
    labels_df = safe_read_csv_text(
        LABELS_CSV
    )

    case_column = find_column(
        list(labels_df.columns),
        [
            "case_id",
            "case_key",
            "study_id",
            "report_id",
            "accession",
            "accession_number",
            "patient_id",
            "id",
        ],
    )

    if case_column is None:
        raise RuntimeError(
            "No case ID column was found "
            "in labels_structured.csv."
        )

    missing_targets = [
        target
        for target in ALL_TARGETS
        if target not in labels_df.columns
    ]

    if missing_targets:
        raise RuntimeError(
            "Target columns missing from labels CSV: "
            f"{missing_targets}"
        )

    labels_df["__case_id"] = (
        labels_df[case_column]
        .map(normalize_case_id)
    )

    labels_df["__split"] = (
        labels_df["__case_id"]
        .map(split_map)
        .fillna("")
    )

    target_items = []

    for target in ACTIVE_TARGETS:
        values = pd.to_numeric(
            labels_df[target],
            errors="coerce",
        ).fillna(0.0)

        positive_mask = values > 0.0

        split_counts = {}

        for split in EXPECTED_SPLITS:
            split_counts[split] = int(
                (
                    positive_mask
                    & (
                        labels_df["__split"]
                        == split
                    )
                ).sum()
            )

        target_items.append(
            {
                "name": target,
                "active": True,
                "total_positive": int(
                    positive_mask.sum()
                ),
                "positive_by_split": (
                    split_counts
                ),
            }
        )

    excluded_items = []

    for target, reason in EXCLUDED_TARGETS.items():
        values = pd.to_numeric(
            labels_df[target],
            errors="coerce",
        ).fillna(0.0)

        excluded_items.append(
            {
                "name": target,
                "active": False,
                "total_positive": int(
                    (values > 0.0).sum()
                ),
                "reason": reason,
            }
        )

    return {
        "version": "phase4_targets_17_v1",
        "generated_utc": utc_now(),
        "source": str(LABELS_CSV),
        "active_target_count": len(
            ACTIVE_TARGETS
        ),
        "active_targets": target_items,
        "excluded_targets": excluded_items,
        "target_order": ACTIVE_TARGETS,
        "notes": [
            (
                "These are the Phase 4 image-model "
                "output targets."
            ),
            (
                "Weak-label probabilities and masks "
                "will be created later in "
                "03_weak_label_v2."
            ),
        ],
    }


# =============================================================================
# Main manifest construction
# =============================================================================

def main() -> None:
    print()
    print("=" * 72)
    print(
        " Phase 4 Case, Slice and Triplet Manifest Builder v1"
    )
    print("=" * 72)

    selected_df = safe_read_csv_text(
        SELECTED_FILES_CSV
    )

    geometry_df = safe_read_csv_text(
        CASE_GEOMETRY_CSV
    )

    split_map = load_split_map()

    required_selected_columns = {
        "case_id",
        "selected_series_uid",
        "relative_dicom_path",
        "instance_number",
        "sop_uid",
        "image_position_json",
        "image_orientation_json",
    }

    missing_selected_columns = (
        required_selected_columns
        - set(selected_df.columns)
    )

    if missing_selected_columns:
        raise RuntimeError(
            "Selected-series manifest is missing: "
            f"{sorted(missing_selected_columns)}"
        )

    if "case_id" not in geometry_df.columns:
        raise RuntimeError(
            "dicom_case_geometry.csv has no case_id column."
        )

    selected_df["case_id"] = (
        selected_df["case_id"]
        .map(normalize_case_id)
    )

    geometry_df["case_id"] = (
        geometry_df["case_id"]
        .map(normalize_case_id)
    )

    geometry_lookup = {
        str(row["case_id"]): row
        for _, row in geometry_df.iterrows()
    }

    selected_case_ids = sorted(
        {
            case_id
            for case_id in selected_df["case_id"]
            if case_id
        }
    )

    print(
        f"Cases in selected-series manifest: "
        f"{len(selected_case_ids)}"
    )
    print(
        f"DICOM rows in selected manifest  : "
        f"{len(selected_df)}"
    )
    print()

    case_rows = []
    slice_rows = []
    triplet_rows = []

    for case_index, case_id in enumerate(
        selected_case_ids,
        start=1,
    ):
        case_slices = selected_df[
            selected_df["case_id"]
            == case_id
        ].copy()

        geometry = geometry_lookup.get(
            case_id
        )

        if geometry is None:
            raise RuntimeError(
                f"Geometry row missing for case: {case_id}"
            )

        split = split_map.get(
            case_id,
            "",
        )

        if split not in EXPECTED_SPLITS:
            raise RuntimeError(
                f"Invalid or missing split for {case_id}: "
                f"{split!r}"
            )

        prepared_slices = []

        for _, row in case_slices.iterrows():
            image_position = parse_json_list(
                row["image_position_json"],
                expected_length=3,
            )

            image_orientation = parse_json_list(
                row["image_orientation_json"],
                expected_length=6,
            )

            instance_number = safe_int(
                row["instance_number"]
            )

            z_position, position_source = (
                physical_coordinate(
                    image_position=image_position,
                    image_orientation=image_orientation,
                    instance_number=instance_number,
                )
            )

            relative_path = str(
                row["relative_dicom_path"]
            ).strip()

            full_path = (
                PHASE4
                / relative_path
            )

            prepared_slices.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "series_uid": str(
                        row[
                            "selected_series_uid"
                        ]
                    ).strip(),
                    "relative_dicom_path": (
                        relative_path
                    ),
                    "absolute_dicom_path": str(
                        full_path
                    ),
                    "dicom_exists": (
                        full_path.exists()
                    ),
                    "instance_number": (
                        instance_number
                    ),
                    "sop_uid": str(
                        row["sop_uid"]
                    ).strip(),
                    "z_position_mm": (
                        z_position
                    ),
                    "position_source": (
                        position_source
                    ),
                }
            )

        if any(
            item["z_position_mm"] is None
            for item in prepared_slices
        ):
            raise RuntimeError(
                f"At least one slice has no sortable "
                f"physical position in case {case_id}."
            )

        prepared_slices.sort(
            key=lambda item: (
                float(
                    item["z_position_mm"]
                ),
                (
                    item["instance_number"]
                    if item["instance_number"]
                    is not None
                    else 10**12
                ),
                item[
                    "relative_dicom_path"
                ],
            )
        )

        z_positions = [
            float(
                item["z_position_mm"]
            )
            for item in prepared_slices
        ]

        local_gaps = [
            abs(
                z_positions[index + 1]
                - z_positions[index]
            )
            for index in range(
                len(z_positions) - 1
            )
        ]

        calculated_median_spacing = (
            float(
                statistics.median(
                    local_gaps
                )
            )
            if local_gaps
            else None
        )

        audited_median_spacing = safe_float(
            geometry.get(
                "median_z_spacing",
                "",
            )
        )

        reference_spacing = (
            audited_median_spacing
            if audited_median_spacing
            is not None
            else calculated_median_spacing
        )

        spacing_tolerance = (
            max(
                LOCAL_SPACING_ABSOLUTE_TOLERANCE_MM,
                LOCAL_SPACING_RELATIVE_TOLERANCE
                * reference_spacing,
            )
            if reference_spacing
            is not None
            else None
        )

        for slice_index, item in enumerate(
            prepared_slices
        ):
            previous_gap = (
                abs(
                    z_positions[slice_index]
                    - z_positions[
                        slice_index - 1
                    ]
                )
                if slice_index > 0
                else None
            )

            next_gap = (
                abs(
                    z_positions[
                        slice_index + 1
                    ]
                    - z_positions[
                        slice_index
                    ]
                )
                if slice_index
                < len(prepared_slices) - 1
                else None
            )

            slice_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "slice_index": (
                        slice_index
                    ),
                    "series_uid": (
                        item["series_uid"]
                    ),
                    "dicom_path": (
                        item[
                            "relative_dicom_path"
                        ]
                    ),
                    "absolute_dicom_path": (
                        item[
                            "absolute_dicom_path"
                        ]
                    ),
                    "dicom_exists": (
                        item["dicom_exists"]
                    ),
                    "z_position_mm": (
                        round_or_none(
                            item[
                                "z_position_mm"
                            ]
                        )
                    ),
                    "previous_gap_mm": (
                        round_or_none(
                            previous_gap
                        )
                    ),
                    "next_gap_mm": (
                        round_or_none(
                            next_gap
                        )
                    ),
                    "instance_number": (
                        item[
                            "instance_number"
                        ]
                    ),
                    "sop_uid": (
                        item["sop_uid"]
                    ),
                    "position_source": (
                        item[
                            "position_source"
                        ]
                    ),
                }
            )

        valid_triplet_count = 0
        invalid_triplet_count = 0

        for center_index in range(
            1,
            len(prepared_slices) - 1,
        ):
            previous_item = (
                prepared_slices[
                    center_index - 1
                ]
            )

            center_item = (
                prepared_slices[
                    center_index
                ]
            )

            next_item = (
                prepared_slices[
                    center_index + 1
                ]
            )

            previous_gap = abs(
                float(
                    center_item[
                        "z_position_mm"
                    ]
                )
                - float(
                    previous_item[
                        "z_position_mm"
                    ]
                )
            )

            next_gap = abs(
                float(
                    next_item[
                        "z_position_mm"
                    ]
                )
                - float(
                    center_item[
                        "z_position_mm"
                    ]
                )
            )

            paths = [
                previous_item[
                    "relative_dicom_path"
                ],
                center_item[
                    "relative_dicom_path"
                ],
                next_item[
                    "relative_dicom_path"
                ],
            ]

            unique_paths = (
                len(set(paths)) == 3
            )

            positive_gaps = (
                previous_gap > 0
                and next_gap > 0
            )

            previous_gap_valid = (
                reference_spacing is not None
                and spacing_tolerance is not None
                and abs(
                    previous_gap
                    - reference_spacing
                )
                <= spacing_tolerance
            )

            next_gap_valid = (
                reference_spacing is not None
                and spacing_tolerance is not None
                and abs(
                    next_gap
                    - reference_spacing
                )
                <= spacing_tolerance
            )

            local_spacing_valid = (
                previous_gap_valid
                and next_gap_valid
            )

            valid_triplet = bool(
                unique_paths
                and positive_gaps
                and local_spacing_valid
            )

            qc_flags = []

            if not unique_paths:
                qc_flags.append(
                    "repeated_slice_path"
                )

            if not positive_gaps:
                qc_flags.append(
                    "non_positive_z_gap"
                )

            if not previous_gap_valid:
                qc_flags.append(
                    "previous_gap_deviation"
                )

            if not next_gap_valid:
                qc_flags.append(
                    "next_gap_deviation"
                )

            if valid_triplet:
                qc_status = "ok"
                valid_triplet_count += 1
            else:
                qc_status = "|".join(
                    qc_flags
                )
                invalid_triplet_count += 1

            triplet_rows.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "triplet_index": (
                        center_index - 1
                    ),
                    "previous_slice_index": (
                        center_index - 1
                    ),
                    "center_slice_index": (
                        center_index
                    ),
                    "next_slice_index": (
                        center_index + 1
                    ),
                    "previous_dicom_path": (
                        previous_item[
                            "relative_dicom_path"
                        ]
                    ),
                    "center_dicom_path": (
                        center_item[
                            "relative_dicom_path"
                        ]
                    ),
                    "next_dicom_path": (
                        next_item[
                            "relative_dicom_path"
                        ]
                    ),
                    "previous_z_mm": (
                        round_or_none(
                            previous_item[
                                "z_position_mm"
                            ]
                        )
                    ),
                    "center_z_mm": (
                        round_or_none(
                            center_item[
                                "z_position_mm"
                            ]
                        )
                    ),
                    "next_z_mm": (
                        round_or_none(
                            next_item[
                                "z_position_mm"
                            ]
                        )
                    ),
                    "previous_gap_mm": (
                        round_or_none(
                            previous_gap
                        )
                    ),
                    "next_gap_mm": (
                        round_or_none(
                            next_gap
                        )
                    ),
                    "reference_spacing_mm": (
                        round_or_none(
                            reference_spacing
                        )
                    ),
                    "spacing_tolerance_mm": (
                        round_or_none(
                            spacing_tolerance
                        )
                    ),
                    "unique_slice_paths": (
                        unique_paths
                    ),
                    "local_spacing_valid": (
                        local_spacing_valid
                    ),
                    "valid_triplet": (
                        valid_triplet
                    ),
                    "triplet_qc": (
                        qc_status
                    ),
                }
            )

        rows_value = safe_int(
            geometry.get(
                "rows",
                "",
            )
        )

        columns_value = safe_int(
            geometry.get(
                "columns",
                "",
            )
        )

        slice_thickness = safe_float(
            geometry.get(
                "slice_thickness",
                "",
            )
        )

        audited_irregular = bool_value(
            geometry.get(
                "irregular_spacing",
                False,
            )
        )

        geometry_flags = []

        if audited_irregular:
            geometry_flags.append(
                "irregular_spacing"
            )

        if not (
            rows_value == 512
            and columns_value == 512
        ):
            geometry_flags.append(
                "non_512_matrix"
            )

        if (
            slice_thickness is None
            or not (
                abs(
                    slice_thickness - 1.0
                )
                <= 0.05
                or abs(
                    slice_thickness - 1.5
                )
                <= 0.05
            )
        ):
            geometry_flags.append(
                "unexpected_slice_thickness"
            )

        if not all(
            item["dicom_exists"]
            for item in prepared_slices
        ):
            geometry_flags.append(
                "missing_dicom_file"
            )

        if invalid_triplet_count > 0:
            geometry_flags.append(
                "contains_invalid_triplets"
            )

        geometry_qc = (
            "ok"
            if not geometry_flags
            else "|".join(
                geometry_flags
            )
        )

        case_rows.append(
            {
                "case_id": case_id,
                "split": split,
                "selected_series_uid": str(
                    geometry.get(
                        "selected_series_uid",
                        geometry.get(
                            "series_uid",
                            "",
                        ),
                    )
                ),
                "slice_count": int(
                    len(prepared_slices)
                ),
                "triplet_count": int(
                    max(
                        len(
                            prepared_slices
                        ) - 2,
                        0,
                    )
                ),
                "valid_triplet_count": int(
                    valid_triplet_count
                ),
                "invalid_triplet_count": int(
                    invalid_triplet_count
                ),
                "rows": rows_value,
                "columns": columns_value,
                "slice_thickness_mm": (
                    slice_thickness
                ),
                "audited_median_z_spacing_mm": (
                    audited_median_spacing
                ),
                "calculated_median_z_spacing_mm": (
                    calculated_median_spacing
                ),
                "physical_z_coverage_mm": (
                    safe_float(
                        geometry.get(
                            "physical_z_coverage",
                            "",
                        )
                    )
                ),
                "irregular_spacing": (
                    audited_irregular
                ),
                "geometry_qc": (
                    geometry_qc
                ),
            }
        )

        if (
            case_index % 250 == 0
            or case_index
            == len(selected_case_ids)
        ):
            print(
                f"Cases processed: "
                f"{case_index}/"
                f"{len(selected_case_ids)}"
            )

    case_df = pd.DataFrame(
        case_rows
    )

    slice_df = pd.DataFrame(
        slice_rows
    )

    triplet_df = pd.DataFrame(
        triplet_rows
    )

    case_df.to_csv(
        CASE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    slice_df.to_csv(
        SLICE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    triplet_df.to_csv(
        TRIPLET_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    irregular_df = case_df[
        case_df[
            "irregular_spacing"
        ].astype(bool)
    ].copy()

    irregular_df.to_csv(
        IRREGULAR_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    non512_df = case_df[
        ~(
            (case_df["rows"] == 512)
            & (
                case_df["columns"]
                == 512
            )
        )
    ].copy()

    non512_df.to_csv(
        NON512_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    split_rows = []

    for split in EXPECTED_SPLITS:
        split_cases = case_df[
            case_df["split"] == split
        ]

        slice_counts = (
            split_cases[
                "slice_count"
            ]
            .astype(int)
        )

        split_rows.append(
            {
                "split": split,
                "case_count": int(
                    len(split_cases)
                ),
                "slice_count": int(
                    split_cases[
                        "slice_count"
                    ].astype(int).sum()
                ),
                "triplet_count": int(
                    split_cases[
                        "triplet_count"
                    ].astype(int).sum()
                ),
                "valid_triplet_count": int(
                    split_cases[
                        "valid_triplet_count"
                    ].astype(int).sum()
                ),
                "invalid_triplet_count": int(
                    split_cases[
                        "invalid_triplet_count"
                    ].astype(int).sum()
                ),
                "minimum_slices_per_case": (
                    int(slice_counts.min())
                    if len(slice_counts)
                    else None
                ),
                "median_slices_per_case": (
                    float(
                        slice_counts.median()
                    )
                    if len(slice_counts)
                    else None
                ),
                "maximum_slices_per_case": (
                    int(slice_counts.max())
                    if len(slice_counts)
                    else None
                ),
            }
        )

    split_df = pd.DataFrame(
        split_rows
    )

    split_df.to_csv(
        SPLIT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    target_schema = build_target_schema(
        split_map
    )

    json_write(
        TARGET_OUTPUT,
        target_schema,
    )

    preprocessing_config = {
        "version": "preprocessing_v4_v1",
        "generated_utc": utc_now(),
        "source_dataset": str(
            CANONICAL
        ),
        "input_strategy": {
            "primary_model": (
                "variable_length_2p5d"
            ),
            "slice_context": (
                "three_adjacent_acquired_slices"
            ),
            "channels": [
                "previous_acquired_slice",
                "center_acquired_slice",
                "next_acquired_slice",
            ],
            "slice_order": (
                "physical_patient_z_position"
            ),
            "validation_and_test_policy": (
                "use_all_valid_triplets"
            ),
            "training_policy": (
                "sample_valid_triplets_without_replacement"
            ),
        },
        "z_axis_policy": {
            "native_z_positions_preserved": True,
            "z_resampling": False,
            "z_interpolation": False,
            "slice_duplication": False,
            "edge_slice_duplication": False,
            "expected_native_spacing_mm": (
                "predominantly_8_mm"
            ),
            "spacing_qc_absolute_tolerance_mm": (
                LOCAL_SPACING_ABSOLUTE_TOLERANCE_MM
            ),
            "spacing_qc_relative_tolerance": (
                LOCAL_SPACING_RELATIVE_TOLERANCE
            ),
        },
        "in_plane_policy": {
            "primary_output_size": [
                384,
                384,
            ],
            "baseline_output_size": [
                256,
                256,
            ],
            "high_resolution_ablation_size": [
                512,
                512,
            ],
            "crop_type": (
                "thoracic_body_crop_with_safe_margin"
            ),
            "tight_lung_only_crop": False,
        },
        "intensity_policy": {
            "hu_conversion": (
                "pixel_value_times_rescale_slope_"
                "plus_rescale_intercept"
            ),
            "storage_dtype": "int16",
            "permanent_8bit_conversion": False,
            "primary_input_window": (
                "to_be_locked_after_HU_cache_QC"
            ),
            "multi_window_input": (
                "planned_ablation"
            ),
        },
        "geometry_summary": {
            "case_count": int(
                len(case_df)
            ),
            "slice_count": int(
                len(slice_df)
            ),
            "triplet_count": int(
                len(triplet_df)
            ),
            "valid_triplet_count": int(
                triplet_df[
                    "valid_triplet"
                ].astype(bool).sum()
            ),
            "invalid_triplet_count": int(
                (
                    ~triplet_df[
                        "valid_triplet"
                    ].astype(bool)
                ).sum()
            ),
            "irregular_spacing_case_count": int(
                len(irregular_df)
            ),
            "non_512_matrix_case_count": int(
                len(non512_df)
            ),
        },
        "active_target_count": len(
            ACTIVE_TARGETS
        ),
        "active_targets": ACTIVE_TARGETS,
    }

    json_write(
        CONFIG_OUTPUT,
        preprocessing_config,
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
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
            triplet_df[
                "valid_triplet"
            ].astype(bool).sum()
        ),
        "invalid_triplets": int(
            (
                ~triplet_df[
                    "valid_triplet"
                ].astype(bool)
            ).sum()
        ),
        "irregular_spacing_cases": int(
            len(irregular_df)
        ),
        "non_512_matrix_cases": int(
            len(non512_df)
        ),
        "active_targets": int(
            len(ACTIVE_TARGETS)
        ),
        "outputs": {
            "case_manifest": str(
                CASE_OUTPUT
            ),
            "slice_manifest": str(
                SLICE_OUTPUT
            ),
            "triplet_manifest": str(
                TRIPLET_OUTPUT
            ),
            "split_summary": str(
                SPLIT_OUTPUT
            ),
            "preprocessing_config": str(
                CONFIG_OUTPUT
            ),
            "target_schema": str(
                TARGET_OUTPUT
            ),
            "irregular_cases": str(
                IRREGULAR_OUTPUT
            ),
            "non_512_cases": str(
                NON512_OUTPUT
            ),
        },
    }

    json_write(
        BUILD_SUMMARY_OUTPUT,
        summary,
    )

    print()
    print("=" * 72)
    print(
        " Phase 4 Triplet Manifest Build Summary"
    )
    print("=" * 72)
    print(
        f"Cases                    : "
        f"{summary['cases']}"
    )
    print(
        f"Real DICOM slices        : "
        f"{summary['slices']}"
    )
    print(
        f"Total triplets           : "
        f"{summary['triplets']}"
    )
    print(
        f"Valid triplets           : "
        f"{summary['valid_triplets']}"
    )
    print(
        f"Invalid triplets         : "
        f"{summary['invalid_triplets']}"
    )
    print(
        f"Irregular-spacing cases  : "
        f"{summary['irregular_spacing_cases']}"
    )
    print(
        f"Non-512 matrix cases     : "
        f"{summary['non_512_matrix_cases']}"
    )
    print(
        f"Active model targets     : "
        f"{summary['active_targets']}"
    )
    print()
    print(
        f"Case manifest    : {CASE_OUTPUT}"
    )
    print(
        f"Slice manifest   : {SLICE_OUTPUT}"
    )
    print(
        f"Triplet manifest : {TRIPLET_OUTPUT}"
    )
    print("=" * 72)
    print()
    print(
        "Phase 4 triplet manifests built successfully."
    )


if __name__ == "__main__":
    main()
