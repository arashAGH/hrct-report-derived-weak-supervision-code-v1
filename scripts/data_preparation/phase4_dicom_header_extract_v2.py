#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import csv
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pydicom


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

LABEL_FILE = (
    METADATA_DIR
    / "labels_structured.csv"
)

MANIFEST_FILE = (
    METADATA_DIR
    / "dataset_manifest.csv"
)

HEADER_OUTPUT = (
    AUDIT_DIR
    / "dicom_headers.csv"
)

ERROR_OUTPUT = (
    AUDIT_DIR
    / "dicom_header_errors.csv"
)

UNMAPPED_OUTPUT = (
    AUDIT_DIR
    / "unmapped_dicom_files.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "dicom_header_extract_summary.json"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


DICOM_SUFFIXES = {
    ".dcm",
    ".dicom",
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

SPLIT_CANDIDATES = [
    "split",
    "dataset_split",
    "set",
    "partition",
    "fold",
]

HEADER_FIELDS = [
    "case_id",
    "split",
    "relative_path",
    "series_uid",
    "study_uid",
    "sop_uid",
    "sop_class_uid",
    "modality",
    "series_number",
    "instance_number",
    "series_description",
    "protocol_name",
    "image_type",
    "rows",
    "columns",
    "pixel_spacing_json",
    "slice_thickness",
    "spacing_between_slices",
    "image_position_json",
    "image_orientation_json",
    "slice_location",
    "rescale_slope",
    "rescale_intercept",
    "convolution_kernel",
    "manufacturer",
    "manufacturer_model",
    "photometric_interpretation",
    "bits_stored",
    "number_of_frames",
    "reconstruction_diameter",
    "kvp",
    "xray_tube_current",
]

# Reading only these tags makes header extraction faster.
SPECIFIC_TAGS = [
    "SOPClassUID",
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
    "PhotometricInterpretation",
    "BitsStored",
    "NumberOfFrames",
    "ReconstructionDiameter",
    "KVP",
    "XRayTubeCurrent",
]


# =============================================================================
# Utility functions
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def normalize_case_id(
    value: Any,
) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if (
        not text
        or text.lower()
        in {
            "nan",
            "none",
            "null",
        }
    ):
        return ""

    suffixes = [
        ".nii.gz",
        ".npz",
        ".npy",
        ".dcm",
        ".dicom",
        ".txt",
        ".json",
        ".csv",
        ".pdf",
    ]

    for suffix in suffixes:
        if text.lower().endswith(
            suffix
        ):
            text = text[
                :-len(suffix)
            ]
            break

    return text.strip()


def safe_read_csv_as_text(
    path: Path,
) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1256",
        "latin1",
    ]

    for encoding in encodings:
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
                low_memory=False,
            )
        except Exception:
            continue

    return None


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
        key = candidate.lower()

        if key in mapping:
            return mapping[key]

    return None


def load_expected_cases(
) -> tuple[set[str], dict[str, str]]:
    case_ids: set[str] = set()
    split_map: dict[str, str] = {}

    for path in [
        LABEL_FILE,
        MANIFEST_FILE,
    ]:
        dataframe = (
            safe_read_csv_as_text(path)
        )

        if (
            dataframe is None
            or dataframe.empty
        ):
            continue

        case_column = find_column(
            list(dataframe.columns),
            CASE_ID_CANDIDATES,
        )

        if case_column is None:
            continue

        split_column = find_column(
            list(dataframe.columns),
            SPLIT_CANDIDATES,
        )

        for _, row in dataframe.iterrows():
            case_id = normalize_case_id(
                row[case_column]
            )

            if not case_id:
                continue

            case_ids.add(case_id)

            if split_column is not None:
                split_value = str(
                    row[split_column]
                ).strip().lower()

                if split_value not in {
                    "",
                    "nan",
                    "none",
                    "null",
                }:
                    split_map[
                        case_id
                    ] = split_value

    if not case_ids:
        raise RuntimeError(
            "No case IDs were found "
            "in Phase 4 metadata."
        )

    return case_ids, split_map


def discover_dicom_files(
) -> list[Path]:
    paths: list[Path] = []

    for (
        current_root,
        directory_names,
        filenames,
    ) in os.walk(CANONICAL):
        current_path = Path(
            current_root
        )

        # Do not scan files created
        # by the audit itself.
        directory_names[:] = [
            name
            for name in directory_names
            if name != "audits"
        ]

        if "audits" in current_path.parts:
            continue

        for filename in filenames:
            path = (
                current_path
                / filename
            )

            if (
                path.suffix.lower()
                in DICOM_SUFFIXES
            ):
                paths.append(path)

    return sorted(paths)


def candidate_tokens(
    value: str,
) -> list[str]:
    normalized = normalize_case_id(
        value
    )

    result = [normalized]

    for token in re.split(
        r"[^A-Za-z0-9]+",
        normalized,
    ):
        token = normalize_case_id(
            token
        )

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
                normalized[
                    len(prefix):
                ]
            )

    return list(
        dict.fromkeys(
            token
            for token in result
            if token
        )
    )


def identify_case_id(
    path: Path,
    expected_case_ids: set[str],
) -> str:
    raw_candidates = [
        path.stem,
        path.parent.name,
        *reversed(path.parts),
    ]

    for raw_value in raw_candidates:
        for candidate in candidate_tokens(
            str(raw_value)
        ):
            if candidate in expected_case_ids:
                return candidate

    return ""


def safe_float(
    value: Any,
) -> Optional[float]:
    if value is None:
        return None

    try:
        result = float(value)
    except Exception:
        return None

    return result


def safe_int(
    value: Any,
) -> Optional[int]:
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
        and len(result)
        != expected_length
    ):
        return None

    return result


def clean_text(
    value: Any,
) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    try:
        if hasattr(
            value,
            "__iter__",
        ):
            return "|".join(
                str(item)
                for item in value
            )
    except Exception:
        pass

    return str(value).strip()


def relative_path(
    path: Path,
) -> str:
    try:
        return str(
            path.relative_to(
                PHASE4
            )
        )
    except ValueError:
        return str(path)


def read_header(
    path: Path,
    case_id: str,
    split: str,
) -> dict[str, Any]:
    dataset = pydicom.dcmread(
        str(path),
        stop_before_pixels=True,
        force=True,
        specific_tags=SPECIFIC_TAGS,
    )

    pixel_spacing = numeric_list(
        getattr(
            dataset,
            "PixelSpacing",
            None,
        ),
        expected_length=2,
    )

    image_position = numeric_list(
        getattr(
            dataset,
            "ImagePositionPatient",
            None,
        ),
        expected_length=3,
    )

    image_orientation = numeric_list(
        getattr(
            dataset,
            "ImageOrientationPatient",
            None,
        ),
        expected_length=6,
    )

    series_uid = clean_text(
        getattr(
            dataset,
            "SeriesInstanceUID",
            "",
        )
    )

    if not series_uid:
        series_uid = (
            "NO_SERIES_UID::"
            + str(path.parent)
        )

    return {
        "case_id": case_id,
        "split": split,
        "relative_path": relative_path(
            path
        ),
        "series_uid": series_uid,
        "study_uid": clean_text(
            getattr(
                dataset,
                "StudyInstanceUID",
                "",
            )
        ),
        "sop_uid": clean_text(
            getattr(
                dataset,
                "SOPInstanceUID",
                "",
            )
        ),
        "sop_class_uid": clean_text(
            getattr(
                dataset,
                "SOPClassUID",
                "",
            )
        ),
        "modality": clean_text(
            getattr(
                dataset,
                "Modality",
                "",
            )
        ).upper(),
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
        "rows": safe_int(
            getattr(
                dataset,
                "Rows",
                None,
            )
        ),
        "columns": safe_int(
            getattr(
                dataset,
                "Columns",
                None,
            )
        ),
        "pixel_spacing_json": json.dumps(
            pixel_spacing,
            ensure_ascii=False,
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
        "image_position_json": json.dumps(
            image_position,
            ensure_ascii=False,
        ),
        "image_orientation_json": json.dumps(
            image_orientation,
            ensure_ascii=False,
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
        "photometric_interpretation": clean_text(
            getattr(
                dataset,
                "PhotometricInterpretation",
                "",
            )
        ),
        "bits_stored": safe_int(
            getattr(
                dataset,
                "BitsStored",
                None,
            )
        ),
        "number_of_frames": (
            safe_int(
                getattr(
                    dataset,
                    "NumberOfFrames",
                    None,
                )
            )
            or 1
        ),
        "reconstruction_diameter": safe_float(
            getattr(
                dataset,
                "ReconstructionDiameter",
                None,
            )
        ),
        "kvp": safe_float(
            getattr(
                dataset,
                "KVP",
                None,
            )
        ),
        "xray_tube_current": safe_float(
            getattr(
                dataset,
                "XRayTubeCurrent",
                None,
            )
        ),
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print()
    print(
        "=" * 70
    )
    print(
        " Phase 4 DICOM Header Extraction v2"
    )
    print(
        "=" * 70
    )
    print(
        f"Canonical dataset: {CANONICAL}"
    )
    print()

    (
        expected_case_ids,
        split_map,
    ) = load_expected_cases()

    dicom_files = (
        discover_dicom_files()
    )

    print(
        f"Expected cases         : "
        f"{len(expected_case_ids)}"
    )
    print(
        f"DICOM files discovered : "
        f"{len(dicom_files)}"
    )
    print()

    if not dicom_files:
        raise RuntimeError(
            "No DICOM files were found "
            "inside Phase 4."
        )

    case_counter: Counter[str] = (
        Counter()
    )

    successful_headers = 0
    header_errors = 0
    unmapped_files = 0

    with (
        HEADER_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as header_handle,
        ERROR_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as error_handle,
        UNMAPPED_OUTPUT.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as unmapped_handle,
    ):
        header_writer = csv.DictWriter(
            header_handle,
            fieldnames=HEADER_FIELDS,
        )

        error_writer = csv.DictWriter(
            error_handle,
            fieldnames=[
                "case_id",
                "relative_path",
                "error",
            ],
        )

        unmapped_writer = csv.DictWriter(
            unmapped_handle,
            fieldnames=[
                "relative_path",
                "reason",
            ],
        )

        header_writer.writeheader()
        error_writer.writeheader()
        unmapped_writer.writeheader()

        for index, path in enumerate(
            dicom_files,
            start=1,
        ):
            case_id = identify_case_id(
                path,
                expected_case_ids,
            )

            if not case_id:
                unmapped_writer.writerow(
                    {
                        "relative_path": relative_path(
                            path
                        ),
                        "reason": (
                            "case_id_not_resolved"
                        ),
                    }
                )

                unmapped_files += 1
                continue

            try:
                record = read_header(
                    path=path,
                    case_id=case_id,
                    split=split_map.get(
                        case_id,
                        "",
                    ),
                )

                header_writer.writerow(
                    record
                )

                successful_headers += 1
                case_counter[case_id] += 1

            except Exception as exc:
                error_writer.writerow(
                    {
                        "case_id": case_id,
                        "relative_path": relative_path(
                            path
                        ),
                        "error": str(exc),
                    }
                )

                header_errors += 1

            if (
                index % 5000 == 0
                or index
                == len(dicom_files)
            ):
                print(
                    f"Processed "
                    f"{index}/{len(dicom_files)} | "
                    f"headers={successful_headers} | "
                    f"errors={header_errors} | "
                    f"unmapped={unmapped_files}"
                )

    mapped_case_ids = set(
        case_counter.keys()
    )

    missing_cases = sorted(
        expected_case_ids
        - mapped_case_ids
    )

    summary = {
        "version": "v2",
        "generated_utc": utc_now(),
        "phase4_root": str(PHASE4),
        "expected_cases": len(
            expected_case_ids
        ),
        "mapped_cases": len(
            mapped_case_ids
        ),
        "discovered_dicom_files": len(
            dicom_files
        ),
        "successful_headers": (
            successful_headers
        ),
        "header_errors": header_errors,
        "unmapped_files": unmapped_files,
        "missing_case_count": len(
            missing_cases
        ),
        "missing_cases": missing_cases,
        "outputs": {
            "headers": str(
                HEADER_OUTPUT
            ),
            "errors": str(
                ERROR_OUTPUT
            ),
            "unmapped": str(
                UNMAPPED_OUTPUT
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
        " DICOM Header Extraction Summary"
    )
    print(
        "=" * 70
    )
    print(
        f"Expected cases       : "
        f"{len(expected_case_ids)}"
    )
    print(
        f"Mapped cases         : "
        f"{len(mapped_case_ids)}"
    )
    print(
        f"Successful headers   : "
        f"{successful_headers}"
    )
    print(
        f"Header errors        : "
        f"{header_errors}"
    )
    print(
        f"Unmapped DICOM files : "
        f"{unmapped_files}"
    )
    print(
        f"Missing cases        : "
        f"{len(missing_cases)}"
    )
    print(
        f"Header CSV           : "
        f"{HEADER_OUTPUT}"
    )
    print(
        f"Summary              : "
        f"{SUMMARY_OUTPUT}"
    )
    print(
        "=" * 70
    )
    print()
    print(
        "Phase 4 DICOM header extraction "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
