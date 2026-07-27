#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import csv
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

PHASE4 = phase4_root()

SNAPSHOT = PHASE4 / "00_source_snapshot"
INVENTORY_DIR = SNAPSHOT / "source_inventory"

CANONICAL = PHASE4 / "01_canonical_dataset"
TRAINREADY = PHASE4 / "02_trainready_dataset"

VOLUME_DIR = TRAINREADY / "volumes_hu"
VOLUME_AUDIT_DIR = TRAINREADY / "audits"

LABEL_AUDIT_DIR = PHASE4 / "03_weak_label_v2" / "audits"

INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
VOLUME_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
LABEL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)


KNOWN_TARGETS_19 = [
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

SPLIT_COLUMN_CANDIDATES = [
    "split",
    "dataset_split",
    "set",
    "partition",
    "fold",
]

INDEX_KEYWORDS = {
    "sampled_indices",
    "selected_indices",
    "source_indices",
    "slice_indices",
    "sample_indices",
    "indices",
}

ORIGINAL_COUNT_KEYS = {
    "original_slice_count",
    "n_original_slices",
    "source_slice_count",
    "num_source_slices",
    "input_slice_count",
    "n_slices_original",
}

TEXT_DEPENDENCY_EXTENSIONS = {
    ".py",
    ".sh",
    ".json",
    ".csv",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
}

EXTERNAL_PATH_PATTERN = re.compile(
    str(project_root()) + "/"
    r"(?:phaze1|phaze2|phaze3|output_reports)(?:/[^\s\"'`,;]*)?"
)


# =============================================================================
# Generic helpers
# =============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_case_id(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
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
            text = text[: -len(suffix)]
            break

    return text.strip()


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    encodings = ["utf-8-sig", "utf-8", "cp1256", "latin1"]

    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except Exception:
            continue

    return None


def find_column(
    columns: Iterable[Any],
    candidates: list[str],
) -> Optional[str]:
    mapping = {
        str(column).strip().lower(): str(column)
        for column in columns
    }

    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[candidate.lower()]

    return None


def is_binary_series(series: pd.Series) -> bool:
    values = (
        series.dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if values.empty:
        return False

    allowed = {
        "0",
        "1",
        "0.0",
        "1.0",
        "false",
        "true",
    }

    return set(values.unique()).issubset(allowed)


def to_binary_numeric(series: pd.Series) -> pd.Series:
    mapping = {
        "0": 0,
        "0.0": 0,
        "false": 0,
        "1": 1,
        "1.0": 1,
        "true": 1,
    }

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    normalized[series.isna()] = np.nan
    return normalized


def relative_or_absolute(path: Path, root: Path = PHASE4) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


# =============================================================================
# 1. Review the optional missing sources
# =============================================================================

def audit_missing_optional_sources() -> dict[str, Any]:
    source = INVENTORY_DIR / "missing_sources.csv"
    output = INVENTORY_DIR / "optional_missing_sources_review.csv"

    rows: list[dict[str, Any]] = []

    if source.exists():
        df = safe_read_csv(source)

        if df is not None:
            for _, row in df.iterrows():
                category = str(row.get("category", "")).strip()
                reason = str(row.get("reason", "")).strip()

                category_lower = category.lower()

                required = any(
                    token in category_lower
                    for token in [
                        "canonical_release_candidate",
                        "hu_preserving_volumes",
                        "phase2_trainable_manifest",
                        "phase3_core2_manifest",
                    ]
                )

                rows.append(
                    {
                        "source": row.get("source", ""),
                        "expected_destination": row.get(
                            "expected_destination",
                            "",
                        ),
                        "category": category,
                        "reason": reason,
                        "required_for_phase4_bootstrap": required,
                        "assessment": (
                            "required_missing"
                            if required
                            else "optional_legacy_reference_missing"
                        ),
                    }
                )

    pd.DataFrame(rows).to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "source_file": str(source),
        "output_file": str(output),
        "missing_count": len(rows),
        "required_missing_count": sum(
            bool(row["required_for_phase4_bootstrap"])
            for row in rows
        ),
    }


# =============================================================================
# 2. Directory structure
# =============================================================================

def directory_stats(path: Path) -> tuple[int, int]:
    file_count = 0
    size_bytes = 0

    if not path.exists():
        return 0, 0

    for current_root, _, filenames in os.walk(path):
        for filename in filenames:
            file_path = Path(current_root) / filename

            try:
                stat = file_path.stat()
            except OSError:
                continue

            file_count += 1
            size_bytes += stat.st_size

    return file_count, size_bytes


def create_directory_structure_report() -> dict[str, Any]:
    output = INVENTORY_DIR / "phase4_directory_structure.txt"

    lines = [
        "Phase 4 Directory Structure",
        f"Generated UTC: {utc_now()}",
        "",
    ]

    rows = []

    for child in sorted(PHASE4.iterdir(), key=lambda path: path.name):
        if not child.is_dir():
            continue

        files, size_bytes = directory_stats(child)

        rows.append(
            {
                "directory": child.name,
                "files": files,
                "size_bytes": size_bytes,
                "size_gib": size_bytes / 1024**3,
            }
        )

        lines.append(
            f"{child.name}/ | "
            f"files={files} | "
            f"size={size_bytes / 1024**3:.3f} GiB"
        )

        for grandchild in sorted(
            child.iterdir(),
            key=lambda path: path.name,
        ):
            if not grandchild.is_dir():
                continue

            child_files, child_bytes = directory_stats(grandchild)

            lines.append(
                f"  {grandchild.name}/ | "
                f"files={child_files} | "
                f"size={child_bytes / 1024**3:.3f} GiB"
            )

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "output_file": str(output),
        "top_level_directories": rows,
    }


# =============================================================================
# 3. Search for dependencies on earlier phases
# =============================================================================

def audit_absolute_path_dependencies() -> dict[str, Any]:
    output_csv = INVENTORY_DIR / "absolute_path_dependencies.csv"

    rows: list[dict[str, Any]] = []
    scanned_files = 0
    skipped_large_files = 0

    excluded_roots = {
        (INVENTORY_DIR / "checksums_sha256.csv").resolve(),
        output_csv.resolve(),
    }

    for path in PHASE4.rglob("*"):
        if not path.is_file():
            continue

        if path.resolve() in excluded_roots:
            continue

        if path.suffix.lower() not in TEXT_DEPENDENCY_EXTENSIONS:
            continue

        try:
            size = path.stat().st_size
        except OSError:
            continue

        # Avoid reading giant evidence files.
        if size > 10 * 1024 * 1024:
            skipped_large_files += 1
            continue

        scanned_files += 1

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except Exception:
            continue

        for line_number, line in enumerate(text.splitlines(), start=1):
            matches = EXTERNAL_PATH_PATTERN.findall(line)

            if not matches:
                continue

            full_matches = [
                match.group(0)
                for match in EXTERNAL_PATH_PATTERN.finditer(line)
            ]

            for matched_path in full_matches:
                rows.append(
                    {
                        "file": relative_or_absolute(path),
                        "line_number": line_number,
                        "external_path": matched_path,
                        "line_excerpt": line.strip()[:500],
                    }
                )

    pd.DataFrame(rows).to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "output_file": str(output_csv),
        "files_scanned": scanned_files,
        "large_files_skipped": skipped_large_files,
        "external_dependency_occurrences": len(rows),
        "files_with_external_dependencies": len(
            {row["file"] for row in rows}
        ),
    }

    write_json(
        INVENTORY_DIR / "phase4_internal_dependency_audit.json",
        summary,
    )

    return summary


# =============================================================================
# 4. Discover label and split files
# =============================================================================

def csv_candidate_score(path: Path, target: str) -> tuple[int, int]:
    name = path.name.lower()
    score = 0

    if target == "labels":
        if name == "labels_structured.csv":
            score += 100
        if "label" in name:
            score += 30
        if "structured" in name:
            score += 20
        if "weak" in name:
            score += 5

    elif target == "split":
        if name == "dataset_manifest.csv":
            score += 100
        if name == "split.csv":
            score += 90
        if "manifest" in name:
            score += 30
        if "split" in name:
            score += 30

    try:
        size = path.stat().st_size
    except OSError:
        size = 0

    return score, size


def discover_csv_file(target: str) -> Optional[Path]:
    candidates = [
        path
        for path in CANONICAL.rglob("*.csv")
        if path.is_file()
    ]

    candidates.sort(
        key=lambda path: csv_candidate_score(path, target),
        reverse=True,
    )

    for path in candidates:
        score, _ = csv_candidate_score(path, target)

        if score <= 0:
            continue

        df = safe_read_csv(path)

        if df is None or df.empty:
            continue

        case_column = find_column(df.columns, CASE_ID_CANDIDATES)

        if case_column is None:
            continue

        if target == "labels":
            exact_known = [
                column
                for column in KNOWN_TARGETS_19
                if column in df.columns
            ]

            binary_columns = [
                str(column)
                for column in df.columns
                if is_binary_series(df[column])
            ]

            if len(exact_known) >= 5 or len(binary_columns) >= 5:
                return path

        if target == "split":
            split_column = find_column(
                df.columns,
                SPLIT_COLUMN_CANDIDATES,
            )

            if split_column is not None:
                return path

    return None


def determine_label_columns(df: pd.DataFrame) -> list[str]:
    exact = [
        target
        for target in KNOWN_TARGETS_19
        if target in df.columns
    ]

    if exact:
        return exact

    excluded_tokens = {
        "age",
        "sex",
        "gender",
        "split",
        "fold",
        "qc",
        "valid",
        "trainable",
        "missing",
        "count",
        "index",
    }

    columns = []

    for column in df.columns:
        name = str(column).strip()
        lower = name.lower()

        if any(token in lower for token in excluded_tokens):
            continue

        if find_column([name], CASE_ID_CANDIDATES) is not None:
            continue

        if is_binary_series(df[column]):
            columns.append(name)

    return columns


# =============================================================================
# 5. Label distribution and split audit
# =============================================================================

def audit_labels_and_splits() -> dict[str, Any]:
    label_path = discover_csv_file("labels")
    split_path = discover_csv_file("split")

    summary: dict[str, Any] = {
        "label_file": str(label_path) if label_path else None,
        "split_file": str(split_path) if split_path else None,
        "status": "not_started",
    }

    if label_path is None:
        summary["status"] = "label_file_not_found"
        write_json(
            LABEL_AUDIT_DIR / "dataset_audit_summary.json",
            summary,
        )
        return summary

    labels_df = safe_read_csv(label_path)

    if labels_df is None or labels_df.empty:
        summary["status"] = "label_file_unreadable"
        write_json(
            LABEL_AUDIT_DIR / "dataset_audit_summary.json",
            summary,
        )
        return summary

    label_case_column = find_column(
        labels_df.columns,
        CASE_ID_CANDIDATES,
    )

    if label_case_column is None:
        summary["status"] = "label_case_id_column_not_found"
        write_json(
            LABEL_AUDIT_DIR / "dataset_audit_summary.json",
            summary,
        )
        return summary

    labels_df = labels_df.copy()
    labels_df["__case_id"] = labels_df[label_case_column].map(
        normalize_case_id
    )

    label_columns = determine_label_columns(labels_df)

    split_mapping: dict[str, str] = {}
    split_case_column = None
    split_column = None

    # First prefer split already stored in the label table.
    label_split_column = find_column(
        labels_df.columns,
        SPLIT_COLUMN_CANDIDATES,
    )

    if label_split_column is not None:
        for _, row in labels_df.iterrows():
            case_id = normalize_case_id(row[label_case_column])
            split_value = str(row[label_split_column]).strip().lower()

            if case_id and split_value:
                split_mapping[case_id] = split_value

        split_path_used = label_path
        split_case_column = label_case_column
        split_column = label_split_column

    elif split_path is not None:
        split_df = safe_read_csv(split_path)

        if split_df is not None and not split_df.empty:
            split_case_column = find_column(
                split_df.columns,
                CASE_ID_CANDIDATES,
            )
            split_column = find_column(
                split_df.columns,
                SPLIT_COLUMN_CANDIDATES,
            )

            if split_case_column and split_column:
                for _, row in split_df.iterrows():
                    case_id = normalize_case_id(
                        row[split_case_column]
                    )
                    split_value = str(row[split_column]).strip().lower()

                    if case_id and split_value:
                        split_mapping[case_id] = split_value

        split_path_used = split_path

    else:
        split_path_used = None

    labels_df["__split"] = labels_df["__case_id"].map(split_mapping)

    # -------------------------------------------------------------------------
    # Label distributions
    # -------------------------------------------------------------------------

    distribution_all_rows = []
    missing_rows = []

    normalized_labels: dict[str, pd.Series] = {}

    for label in label_columns:
        numeric = to_binary_numeric(labels_df[label])
        normalized_labels[label] = numeric

        positive = int((numeric == 1).sum())
        negative = int((numeric == 0).sum())
        missing = int(numeric.isna().sum())
        total = len(numeric)

        distribution_all_rows.append(
            {
                "label": label,
                "total_cases": total,
                "positive": positive,
                "negative": negative,
                "missing": missing,
                "positive_prevalence": (
                    positive / (positive + negative)
                    if positive + negative > 0
                    else np.nan
                ),
                "phase4_candidate_status": (
                    "exclude_zero_or_very_low"
                    if positive <= 2
                    else "candidate_for_training"
                ),
            }
        )

        if missing > 0:
            missing_case_ids = labels_df.loc[
                numeric.isna(),
                "__case_id",
            ].tolist()

            missing_rows.append(
                {
                    "label": label,
                    "missing_count": missing,
                    "case_ids": "|".join(missing_case_ids[:100]),
                }
            )

    distribution_all_df = pd.DataFrame(distribution_all_rows)
    distribution_all_df.to_csv(
        LABEL_AUDIT_DIR / "label_distribution_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(missing_rows).to_csv(
        LABEL_AUDIT_DIR / "missing_label_values.csv",
        index=False,
        encoding="utf-8-sig",
    )

    distribution_by_split_rows = []

    available_splits = sorted(
        {
            str(value)
            for value in labels_df["__split"].dropna().unique()
            if str(value).strip()
        }
    )

    for split_name in available_splits:
        split_mask = labels_df["__split"] == split_name

        for label in label_columns:
            numeric = normalized_labels[label][split_mask]

            positive = int((numeric == 1).sum())
            negative = int((numeric == 0).sum())
            missing = int(numeric.isna().sum())

            distribution_by_split_rows.append(
                {
                    "split": split_name,
                    "label": label,
                    "total_cases": int(split_mask.sum()),
                    "positive": positive,
                    "negative": negative,
                    "missing": missing,
                    "positive_prevalence": (
                        positive / (positive + negative)
                        if positive + negative > 0
                        else np.nan
                    ),
                    "evaluation_possible": (
                        positive > 0 and negative > 0
                    ),
                }
            )

    pd.DataFrame(distribution_by_split_rows).to_csv(
        LABEL_AUDIT_DIR / "label_distribution_by_split.csv",
        index=False,
        encoding="utf-8-sig",
    )

    split_counts_df = (
        labels_df["__split"]
        .fillna("missing_split")
        .value_counts(dropna=False)
        .rename_axis("split")
        .reset_index(name="cases")
    )

    split_counts_df.to_csv(
        LABEL_AUDIT_DIR / "split_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Duplicate label vectors
    # -------------------------------------------------------------------------

    duplicate_rows = []

    if label_columns:
        vector_df = pd.DataFrame(
            {
                label: normalized_labels[label]
                for label in label_columns
            }
        )

        vector_strings = vector_df.apply(
            lambda row: "|".join(
                "NA" if pd.isna(value) else str(int(value))
                for value in row
            ),
            axis=1,
        )

        labels_df["__label_vector"] = vector_strings

        grouped = labels_df.groupby(
            "__label_vector",
            dropna=False,
        )

        duplicate_group_id = 0

        for vector, group in grouped:
            if len(group) <= 1:
                continue

            duplicate_group_id += 1

            duplicate_rows.append(
                {
                    "duplicate_group": duplicate_group_id,
                    "count": len(group),
                    "label_vector": vector,
                    "case_ids": "|".join(
                        group["__case_id"].tolist()
                    ),
                }
            )

    pd.DataFrame(duplicate_rows).to_csv(
        LABEL_AUDIT_DIR / "label_vector_duplicates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Detect identical label columns
    # -------------------------------------------------------------------------

    identical_label_pairs = []

    for index_a, label_a in enumerate(label_columns):
        series_a = normalized_labels[label_a]

        for label_b in label_columns[index_a + 1:]:
            series_b = normalized_labels[label_b]

            equal = series_a.fillna(-1).equals(
                series_b.fillna(-1)
            )

            if equal:
                identical_label_pairs.append(
                    {
                        "label_a": label_a,
                        "label_b": label_b,
                        "identical_across_all_cases": True,
                    }
                )

    pd.DataFrame(identical_label_pairs).to_csv(
        LABEL_AUDIT_DIR / "identical_label_columns.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.update(
        {
            "status": "completed",
            "label_file": str(label_path),
            "split_file_used": (
                str(split_path_used)
                if split_path_used is not None
                else None
            ),
            "label_case_id_column": label_case_column,
            "split_case_id_column": split_case_column,
            "split_column": split_column,
            "n_cases_in_label_file": len(labels_df),
            "n_unique_case_ids_in_label_file": int(
                labels_df["__case_id"].nunique()
            ),
            "duplicate_case_id_rows": int(
                labels_df["__case_id"].duplicated().sum()
            ),
            "n_detected_label_columns": len(label_columns),
            "detected_label_columns": label_columns,
            "available_splits": available_splits,
            "split_case_counts": {
                str(row["split"]): int(row["cases"])
                for _, row in split_counts_df.iterrows()
            },
            "labels_with_positive_count_le_2": (
                distribution_all_df.loc[
                    distribution_all_df["positive"] <= 2,
                    "label",
                ].tolist()
            ),
            "labels_with_positive_count_gt_2": (
                distribution_all_df.loc[
                    distribution_all_df["positive"] > 2,
                    "label",
                ].tolist()
            ),
            "identical_label_column_pairs": identical_label_pairs,
        }
    )

    write_json(
        LABEL_AUDIT_DIR / "dataset_audit_summary.json",
        summary,
    )

    # Save a compact case/split table for the alignment stage.
    labels_df[
        ["__case_id", "__split"]
    ].drop_duplicates().to_csv(
        LABEL_AUDIT_DIR / "_temporary_label_case_split.csv",
        index=False,
        encoding="utf-8",
    )

    return summary


# =============================================================================
# 6. Volume NPZ structure audit without loading full HU arrays
# =============================================================================

def read_npy_header_from_zip_member(
    zip_file: zipfile.ZipFile,
    member: str,
) -> tuple[tuple[int, ...], str, bool]:
    with zip_file.open(member, "r") as handle:
        version = np.lib.format.read_magic(handle)

        if version == (1, 0):
            shape, fortran_order, dtype = (
                np.lib.format.read_array_header_1_0(handle)
            )
        elif version in {(2, 0), (3, 0)}:
            shape, fortran_order, dtype = (
                np.lib.format.read_array_header_2_0(handle)
            )
        else:
            raise ValueError(
                f"Unsupported NPY version {version} in {member}"
            )

    return tuple(shape), str(dtype), bool(fortran_order)


def audit_npz_volumes() -> dict[str, Any]:
    structure_csv = VOLUME_AUDIT_DIR / "volume_npz_structure.csv"
    shape_csv = VOLUME_AUDIT_DIR / "volume_shape_distribution.csv"

    npz_files = sorted(VOLUME_DIR.rglob("*.npz"))

    rows: list[dict[str, Any]] = []
    shape_counter: Counter[tuple[str, str, str]] = Counter()
    error_count = 0

    duplication_rows: list[dict[str, Any]] = []

    for index, npz_path in enumerate(npz_files, start=1):
        case_id = normalize_case_id(npz_path.stem)

        try:
            with zipfile.ZipFile(npz_path, "r") as archive:
                members = [
                    member
                    for member in archive.namelist()
                    if member.endswith(".npy")
                ]

                array_info = []

                primary_shape = None
                primary_dtype = None
                primary_key = None

                for member in members:
                    key = Path(member).stem

                    try:
                        shape, dtype, fortran_order = (
                            read_npy_header_from_zip_member(
                                archive,
                                member,
                            )
                        )
                    except Exception as exc:
                        shape = ()
                        dtype = f"header_error:{exc}"
                        fortran_order = False

                    array_info.append(
                        {
                            "key": key,
                            "shape": list(shape),
                            "dtype": dtype,
                            "fortran_order": fortran_order,
                        }
                    )

                    if (
                        primary_shape is None
                        or key in {
                            "hu_volume",
                            "volume",
                            "image",
                            "arr_0",
                        }
                    ):
                        primary_shape = shape
                        primary_dtype = dtype
                        primary_key = key

                # Only load small index arrays if they exist.
                index_keys = [
                    Path(member).stem
                    for member in members
                    if Path(member).stem.lower() in INDEX_KEYWORDS
                ]

                if index_keys:
                    with np.load(
                        npz_path,
                        allow_pickle=False,
                    ) as loaded:
                        for key in index_keys:
                            values = np.asarray(loaded[key]).reshape(-1)

                            unique_count = len(np.unique(values))
                            duplicate_count = len(values) - unique_count

                            duplication_rows.append(
                                {
                                    "case_id": case_id,
                                    "source": relative_or_absolute(
                                        npz_path
                                    ),
                                    "index_key": key,
                                    "n_indices": len(values),
                                    "n_unique_indices": unique_count,
                                    "n_duplicate_positions": (
                                        duplicate_count
                                    ),
                                    "has_duplicate_indices": (
                                        duplicate_count > 0
                                    ),
                                    "minimum_index": (
                                        int(values.min())
                                        if len(values)
                                        else None
                                    ),
                                    "maximum_index": (
                                        int(values.max())
                                        if len(values)
                                        else None
                                    ),
                                }
                            )

                rows.append(
                    {
                        "case_id": case_id,
                        "relative_path": relative_or_absolute(npz_path),
                        "size_bytes": npz_path.stat().st_size,
                        "keys": "|".join(
                            info["key"] for info in array_info
                        ),
                        "array_info_json": json.dumps(
                            array_info,
                            ensure_ascii=False,
                        ),
                        "primary_key": primary_key,
                        "primary_shape": (
                            "x".join(map(str, primary_shape))
                            if primary_shape
                            else ""
                        ),
                        "primary_dtype": primary_dtype,
                        "status": "ok",
                        "error": "",
                    }
                )

                shape_counter[
                    (
                        "x".join(map(str, primary_shape))
                        if primary_shape
                        else "",
                        str(primary_dtype),
                        str(primary_key),
                    )
                ] += 1

        except Exception as exc:
            error_count += 1

            rows.append(
                {
                    "case_id": case_id,
                    "relative_path": relative_or_absolute(npz_path),
                    "size_bytes": (
                        npz_path.stat().st_size
                        if npz_path.exists()
                        else None
                    ),
                    "keys": "",
                    "array_info_json": "",
                    "primary_key": "",
                    "primary_shape": "",
                    "primary_dtype": "",
                    "status": "error",
                    "error": str(exc),
                }
            )

        if index % 250 == 0 or index == len(npz_files):
            print(
                f"  NPZ headers audited: {index}/{len(npz_files)}"
            )

    pd.DataFrame(rows).to_csv(
        structure_csv,
        index=False,
        encoding="utf-8-sig",
    )

    shape_rows = [
        {
            "primary_shape": shape,
            "primary_dtype": dtype,
            "primary_key": key,
            "file_count": count,
        }
        for (shape, dtype, key), count in shape_counter.most_common()
    ]

    pd.DataFrame(shape_rows).to_csv(
        shape_csv,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(duplication_rows).to_csv(
        VOLUME_AUDIT_DIR / "sampled_index_duplication_from_npz.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "volume_directory": str(VOLUME_DIR),
        "n_npz_files": len(npz_files),
        "n_npz_errors": error_count,
        "shape_distribution": shape_rows,
        "npz_files_with_index_arrays": len(
            {
                row["case_id"]
                for row in duplication_rows
            }
        ),
        "npz_files_with_duplicate_indices": sum(
            bool(row["has_duplicate_indices"])
            for row in duplication_rows
        ),
        "outputs": {
            "structure": str(structure_csv),
            "shape_distribution": str(shape_csv),
            "duplication_from_npz": str(
                VOLUME_AUDIT_DIR
                / "sampled_index_duplication_from_npz.csv"
            ),
        },
    }

    return summary


# =============================================================================
# 7. Search manifest JSON files for sampled indices
# =============================================================================

def iter_dict_nodes(
    obj: Any,
    inherited_case_id: str = "",
) -> Iterable[tuple[dict[str, Any], str]]:
    if isinstance(obj, dict):
        local_case_id = inherited_case_id

        for key in CASE_ID_CANDIDATES:
            if key in obj:
                candidate = normalize_case_id(obj[key])
                if candidate:
                    local_case_id = candidate
                    break

        yield obj, local_case_id

        for value in obj.values():
            yield from iter_dict_nodes(value, local_case_id)

    elif isinstance(obj, list):
        for value in obj:
            yield from iter_dict_nodes(value, inherited_case_id)


def find_original_slice_count(node: dict[str, Any]) -> Optional[int]:
    for key in ORIGINAL_COUNT_KEYS:
        if key in node:
            try:
                return int(node[key])
            except Exception:
                return None

    return None


def audit_manifest_sampled_indices() -> dict[str, Any]:
    output_csv = (
        VOLUME_AUDIT_DIR
        / "sampled_index_duplication_audit.csv"
    )

    manifest_roots = [
        SNAPSHOT / "manifests",
        TRAINREADY / "manifests",
        CANONICAL,
    ]

    json_files: list[Path] = []

    for root in manifest_roots:
        if not root.exists():
            continue

        for path in root.rglob("*.json"):
            if not path.is_file():
                continue

            lower = path.name.lower()

            if any(
                token in lower
                for token in [
                    "manifest",
                    "dataset",
                    "trainable",
                    "preprocess",
                    "index",
                ]
            ):
                json_files.append(path)

    json_files = sorted(set(json_files))

    rows: list[dict[str, Any]] = []
    parse_errors = []

    for json_path in json_files:
        try:
            payload = json.loads(
                json_path.read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
            )
        except Exception as exc:
            parse_errors.append(
                {
                    "file": relative_or_absolute(json_path),
                    "error": str(exc),
                }
            )
            continue

        for node, inherited_case_id in iter_dict_nodes(payload):
            for key, value in node.items():
                if key.lower() not in INDEX_KEYWORDS:
                    continue

                if not isinstance(value, list):
                    continue

                try:
                    indices = np.asarray(value).reshape(-1)
                    indices = indices.astype(int)
                except Exception:
                    continue

                if len(indices) == 0:
                    continue

                case_id = inherited_case_id
                unique_count = len(np.unique(indices))
                duplicate_count = len(indices) - unique_count

                rows.append(
                    {
                        "case_id": case_id,
                        "manifest_file": relative_or_absolute(
                            json_path
                        ),
                        "index_key": key,
                        "n_sampled_indices": len(indices),
                        "n_unique_indices": unique_count,
                        "n_duplicate_positions": duplicate_count,
                        "has_duplicate_indices": (
                            duplicate_count > 0
                        ),
                        "duplicate_fraction": (
                            duplicate_count / len(indices)
                        ),
                        "minimum_index": int(indices.min()),
                        "maximum_index": int(indices.max()),
                        "original_slice_count": (
                            find_original_slice_count(node)
                        ),
                        "sampled_indices_preview": "|".join(
                            str(int(value))
                            for value in indices[:100]
                        ),
                    }
                )

    pd.DataFrame(rows).to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "manifest_files_examined": [
            relative_or_absolute(path)
            for path in json_files
        ],
        "manifest_parse_errors": parse_errors,
        "cases_or_records_with_sampled_indices": len(rows),
        "records_with_duplicate_indices": sum(
            bool(row["has_duplicate_indices"])
            for row in rows
        ),
        "output_file": str(output_csv),
    }


# =============================================================================
# 8. Case alignment across label, split, report, volume, and DICOM
# =============================================================================

def collect_report_case_ids() -> tuple[set[str], dict[str, int]]:
    case_ids: set[str] = set()
    report_count_by_case: Counter[str] = Counter()

    for path in CANONICAL.rglob("*"):
        if not path.is_file():
            continue

        path_lower = str(path).lower()

        if "report" not in path_lower:
            continue

        if path.suffix.lower() not in {
            ".txt",
            ".json",
            ".docx",
            ".pdf",
        }:
            continue

        case_id = normalize_case_id(path.stem)

        if case_id:
            case_ids.add(case_id)
            report_count_by_case[case_id] += 1

    return case_ids, dict(report_count_by_case)


def collect_volume_case_ids() -> set[str]:
    return {
        normalize_case_id(path.stem)
        for path in VOLUME_DIR.rglob("*.npz")
        if path.is_file()
    }


def collect_label_case_ids_and_splits(
) -> tuple[set[str], dict[str, str]]:
    temp_path = (
        LABEL_AUDIT_DIR
        / "_temporary_label_case_split.csv"
    )

    if not temp_path.exists():
        return set(), {}

    df = safe_read_csv(temp_path)

    if df is None:
        return set(), {}

    case_ids = {
        normalize_case_id(value)
        for value in df["__case_id"]
        if normalize_case_id(value)
    }

    split_map = {}

    for _, row in df.iterrows():
        case_id = normalize_case_id(row["__case_id"])
        split_value = str(row.get("__split", "")).strip()

        if case_id and split_value and split_value.lower() != "nan":
            split_map[case_id] = split_value

    return case_ids, split_map


def collect_dicom_counts(
    known_case_ids: set[str],
) -> tuple[set[str], dict[str, int], int]:
    dicom_case_ids: set[str] = set()
    dicom_count_by_case: Counter[str] = Counter()
    unassigned_dicom_files = 0

    dicom_suffixes = {".dcm", ".dicom"}

    processed = 0

    for path in CANONICAL.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in dicom_suffixes:
            continue

        processed += 1

        selected_case_id = ""

        for part in reversed(path.parts):
            normalized = normalize_case_id(part)

            if normalized in known_case_ids:
                selected_case_id = normalized
                break

        if not selected_case_id:
            parent_candidate = normalize_case_id(path.parent.name)

            if parent_candidate:
                selected_case_id = parent_candidate

        if selected_case_id:
            dicom_case_ids.add(selected_case_id)
            dicom_count_by_case[selected_case_id] += 1
        else:
            unassigned_dicom_files += 1

        if processed % 10000 == 0:
            print(f"  DICOM files mapped: {processed}")

    return (
        dicom_case_ids,
        dict(dicom_count_by_case),
        unassigned_dicom_files,
    )


def audit_case_alignment() -> dict[str, Any]:
    label_case_ids, split_map = collect_label_case_ids_and_splits()
    volume_case_ids = collect_volume_case_ids()
    report_case_ids, report_counts = collect_report_case_ids()

    known_case_ids = (
        label_case_ids
        | volume_case_ids
        | report_case_ids
    )

    (
        dicom_case_ids,
        dicom_counts,
        unassigned_dicom_files,
    ) = collect_dicom_counts(known_case_ids)

    all_case_ids = sorted(
        known_case_ids | dicom_case_ids
    )

    rows = []

    for case_id in all_case_ids:
        rows.append(
            {
                "case_id": case_id,
                "split": split_map.get(case_id, ""),
                "has_label": case_id in label_case_ids,
                "has_volume_npz": case_id in volume_case_ids,
                "has_report": case_id in report_case_ids,
                "has_dicom": case_id in dicom_case_ids,
                "report_file_count": report_counts.get(case_id, 0),
                "dicom_file_count": dicom_counts.get(case_id, 0),
                "complete_core_case": all(
                    [
                        case_id in label_case_ids,
                        case_id in volume_case_ids,
                        case_id in report_case_ids,
                        case_id in dicom_case_ids,
                    ]
                ),
            }
        )

    output_csv = LABEL_AUDIT_DIR / "case_alignment_audit.csv"

    alignment_df = pd.DataFrame(rows)
    alignment_df.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "all_unique_case_ids": len(all_case_ids),
        "label_case_ids": len(label_case_ids),
        "volume_case_ids": len(volume_case_ids),
        "report_case_ids": len(report_case_ids),
        "dicom_case_ids": len(dicom_case_ids),
        "complete_core_cases": int(
            alignment_df["complete_core_case"].sum()
        ) if not alignment_df.empty else 0,
        "missing_label_cases": int(
            (~alignment_df["has_label"]).sum()
        ) if not alignment_df.empty else 0,
        "missing_volume_cases": int(
            (~alignment_df["has_volume_npz"]).sum()
        ) if not alignment_df.empty else 0,
        "missing_report_cases": int(
            (~alignment_df["has_report"]).sum()
        ) if not alignment_df.empty else 0,
        "missing_dicom_cases": int(
            (~alignment_df["has_dicom"]).sum()
        ) if not alignment_df.empty else 0,
        "unassigned_dicom_files": unassigned_dicom_files,
        "output_file": str(output_csv),
    }

    return summary


# =============================================================================
# 9. Final summary
# =============================================================================

def main() -> None:
    print()
    print("======================================================================")
    print(" Phase 4 Dataset Audit v1")
    print("======================================================================")
    print(f"Phase 4 root: {PHASE4}")
    print()

    if not PHASE4.exists():
        raise FileNotFoundError(
            f"Phase 4 directory does not exist: {PHASE4}"
        )

    print("[1/8] Reviewing optional missing sources...")
    missing_summary = audit_missing_optional_sources()

    print("[2/8] Creating directory structure report...")
    directory_summary = create_directory_structure_report()

    print("[3/8] Searching for dependencies on earlier phases...")
    dependency_summary = audit_absolute_path_dependencies()

    print("[4/8] Discovering labels and fixed splits...")
    label_summary = audit_labels_and_splits()

    print("[5/8] Auditing NPZ structures without loading full HU arrays...")
    volume_summary = audit_npz_volumes()

    print("[6/8] Searching manifests for sampled slice indices...")
    duplication_summary = audit_manifest_sampled_indices()

    print("[7/8] Auditing case alignment...")
    alignment_summary = audit_case_alignment()

    print("[8/8] Writing final summaries...")

    final_summary = {
        "phase": "Phase 4",
        "audit_version": "v1",
        "generated_utc": utc_now(),
        "phase4_root": str(PHASE4),
        "read_only_audit": True,
        "missing_optional_sources": missing_summary,
        "directory_structure": directory_summary,
        "external_path_dependencies": dependency_summary,
        "labels_and_splits": label_summary,
        "npz_volumes": volume_summary,
        "sampled_indices": duplication_summary,
        "case_alignment": alignment_summary,
        "design_questions_for_next_step": [
            "Whether all 19 labels are aligned with the fixed split.",
            "Which labels have more than two positive cases.",
            "Whether any labels are exactly duplicated.",
            "Whether validation and test contain positive examples for each label.",
            "Whether sampled indices are available for duplication measurement.",
            "Whether the existing fixed64 volumes should remain baseline-only.",
            "Whether Phase 4 preprocessing should use variable-length 2.5D triplets and 3D slabs.",
        ],
    }

    write_json(
        LABEL_AUDIT_DIR / "phase4_audit_master_summary.json",
        final_summary,
    )

    write_json(
        VOLUME_AUDIT_DIR / "volume_audit_summary.json",
        {
            "generated_utc": utc_now(),
            "npz_volumes": volume_summary,
            "sampled_indices": duplication_summary,
        },
    )

    temporary_file = (
        LABEL_AUDIT_DIR
        / "_temporary_label_case_split.csv"
    )

    if temporary_file.exists():
        temporary_file.unlink()

    print()
    print("======================================================================")
    print(" Phase 4 Audit Summary")
    print("======================================================================")
    print(
        "Label file                : "
        f"{label_summary.get('label_file')}"
    )
    print(
        "Split file                : "
        f"{label_summary.get('split_file_used')}"
    )
    print(
        "Cases in label file       : "
        f"{label_summary.get('n_cases_in_label_file')}"
    )
    print(
        "Detected label columns    : "
        f"{label_summary.get('n_detected_label_columns')}"
    )
    print(
        "Labels with <=2 positives : "
        f"{label_summary.get('labels_with_positive_count_le_2')}"
    )
    print(
        "Labels with >2 positives  : "
        f"{len(label_summary.get('labels_with_positive_count_gt_2', []))}"
    )
    print(
        "NPZ volume files          : "
        f"{volume_summary.get('n_npz_files')}"
    )
    print(
        "NPZ errors                : "
        f"{volume_summary.get('n_npz_errors')}"
    )
    print(
        "Volume shape distribution : "
        f"{volume_summary.get('shape_distribution')}"
    )
    print(
        "Index records found       : "
        f"{duplication_summary.get('cases_or_records_with_sampled_indices')}"
    )
    print(
        "Records with duplication  : "
        f"{duplication_summary.get('records_with_duplicate_indices')}"
    )
    print(
        "Complete aligned cases    : "
        f"{alignment_summary.get('complete_core_cases')}"
    )
    print(
        "External dependency files : "
        f"{dependency_summary.get('files_with_external_dependencies')}"
    )
    print(
        "Required missing sources  : "
        f"{missing_summary.get('required_missing_count')}"
    )
    print()
    print(
        "Master summary:"
    )
    print(
        LABEL_AUDIT_DIR
        / "phase4_audit_master_summary.json"
    )
    print("======================================================================")
    print()
    print("Phase 4 dataset audit completed successfully.")


if __name__ == "__main__":
    main()
