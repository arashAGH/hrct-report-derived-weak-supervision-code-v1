#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Final paired 2.5D versus 3D Test comparison v1.

This CPU-only read-only analysis verifies the independently locked final Test
evaluations of:

1) Corrected canonical 2.5D HU-only model:
   fully trainable EfficientNet-B3 + gated Attention-MIL, selected epoch 11.

2) Canonical 3D MedicalNet model:
   MedicalNet-pretrained 3D ResNet-18 + five 16-slice overlapping subvolumes
   + label-wise attention, selected epoch 18.

The script then aligns the same 301 Test cases, proves that all target-wise
labels and masks are identical, extracts all 17-target results, and performs
paired comparisons for the four confirmatory targets using:
- locked Validation thresholds;
- paired case-level metric differences;
- deterministic paired bootstrap confidence intervals;
- exact McNemar tests for thresholded correctness.

No model is instantiated or run. No raw prediction, threshold, label, checkpoint
or previous locked artifact is modified. No report text or MPS is used.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import tempfile

import numpy as np


# =============================================================================
# Immutable project inputs
# =============================================================================

PROJECT_ROOT = project_root()
PHASE4_ROOT = PROJECT_ROOT / "phaze4"
MODELING_ROOT = PHASE4_ROOT / "05_modeling_17active_v2"

TARGET_ORDER = [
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
]

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]

CONFIRMATORY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17

# -------------------------------------------------------------------------
# Final corrected 2.5D evaluation
# -------------------------------------------------------------------------

ROOT_25D = MODELING_ROOT / "08_test_evaluation"
POINTER_25D = (
    ROOT_25D
    / "CURRENT_FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_17ACTIVE_V1_2.json"
)
FINAL_ROOT_25D = (
    ROOT_25D
    / "corrected_25d_hu_only_17active_test_v1_2"
    / "final_metrics_v1_2"
)
LOCK_25D = FINAL_ROOT_25D / "FINAL_TEST_EVALUATION_LOCK_MANIFEST_V1_2.json"
SUMMARY_25D = FINAL_ROOT_25D / "final_test_metrics_summary_v1_2.json"
METRICS_25D = FINAL_ROOT_25D / "test_metrics_all_17_targets_v1_2.csv"
CASE_LEVEL_25D = FINAL_ROOT_25D / "test_case_level_evaluation_v1_2.csv"

EXPECTED_CANONICAL_LOCK_25D = (
    "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
)
EXPECTED_CHECKPOINT_25D = (
    "9073421a481e1af5d32ec6fcb3589ddb50f6605505c0340c2430fc141d23f56d"
)

# -------------------------------------------------------------------------
# Final canonical 3D evaluation
# -------------------------------------------------------------------------

ROOT_3D = (
    MODELING_ROOT
    / "09_modeling_3d_subvolume_5x16_v1"
    / "08_test_evaluation"
)
POINTER_3D = (
    ROOT_3D
    / "CURRENT_FINAL_CANONICAL_3D_MEDICALNET_TEST_EVALUATION_17ACTIVE_V1_2.json"
)
FINAL_ROOT_3D = (
    ROOT_3D
    / "medicalnet_3d_5x16_17active_final_evaluation_v1_2"
)
LOCK_3D = FINAL_ROOT_3D / "FINAL_3D_TEST_EVALUATION_LOCK_MANIFEST_V1_2.json"
SUMMARY_3D = FINAL_ROOT_3D / "evaluation_summary.json"
METRICS_3D = FINAL_ROOT_3D / "final_metrics_17_targets.csv"
CASE_LEVEL_3D = FINAL_ROOT_3D / "case_level_evaluation.csv"

EXPECTED_FINAL_LOCK_3D = (
    "3d5ef7b251dfe45d8e47a40948756f3fee335741e03c944e7bcfbe84c3ae5236"
)
EXPECTED_CANONICAL_LOCK_3D = (
    "981174b50abd42b8980436478f96d5ea667c01f2a98169b84f0b9c5ab5772f23"
)
EXPECTED_CHECKPOINT_3D = (
    "95f1eb2de872ece892fa6accec1b8c72cd4fd7d4e0d6a1569f09ebc40762d982"
)
EXPECTED_RAW_LOCK_3D = (
    "5dedb19a1891fd9aee41aa1817b21b060b8e50668740a7e3dc396fb661d5416a"
)
EXPECTED_PREFLIGHT_LOCK_3D = (
    "3069f9a1ea037996600c73f8b9f21f13538a3ebcb621c5d4d022978b97562911"
)

# -------------------------------------------------------------------------
# Independent comparison output
# -------------------------------------------------------------------------

COMPARISON_PARENT = MODELING_ROOT / "10_final_model_comparison"
COMPARISON_ROOT = (
    COMPARISON_PARENT
    / "paired_corrected_25d_vs_medicalnet_3d_test_v1"
)
PREFLIGHT_JSON = COMPARISON_ROOT / "paired_comparison_preflight_v1.json"
ALL_TARGETS_CSV = COMPARISON_ROOT / "paired_all_17_targets_v1.csv"
CONFIRMATORY_CSV = COMPARISON_ROOT / "paired_confirmatory_metrics_v1.csv"
BOOTSTRAP_CSV = COMPARISON_ROOT / "paired_bootstrap_differences_v1.csv"
MACRO_BOOTSTRAP_CSV = COMPARISON_ROOT / "paired_macro_bootstrap_v1.csv"
MCNEMAR_CSV = COMPARISON_ROOT / "paired_mcnemar_exact_v1.csv"
DISAGREEMENT_SUMMARY_CSV = COMPARISON_ROOT / "paired_disagreement_summary_v1.csv"
DISAGREEMENT_CASES_CSV = COMPARISON_ROOT / "paired_disagreement_cases_v1.csv"
CASE_LEVEL_CSV = COMPARISON_ROOT / "paired_case_level_confirmatory_v1.csv"
SUMMARY_JSON = COMPARISON_ROOT / "final_paired_comparison_summary_v1.json"
INTERPRETATION_TXT = COMPARISON_ROOT / "scientific_interpretation_v1.txt"
SOURCE_COPY = COMPARISON_ROOT / "scripts" / Path(__file__).name
CHECKSUMS_CSV = COMPARISON_ROOT / "paired_comparison_sha256_v1.csv"
FINAL_LOCK = COMPARISON_ROOT / "PAIRED_25D_VS_3D_TEST_COMPARISON_LOCK_MANIFEST_V1.json"
FINAL_POINTER = (
    COMPARISON_PARENT
    / "CURRENT_FINAL_PAIRED_25D_VS_3D_TEST_COMPARISON.json"
)

VERSION = "phase4_final_paired_corrected_25d_vs_medicalnet_3d_test_comparison_v1"
FINAL_STATUS = "FINAL_PAIRED_25D_VS_3D_TEST_COMPARISON_LOCKED_V1"

BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 250318
CI_LEVEL = 0.95
TOLERANCE = 2.0e-6


# =============================================================================
# Generic utilities
# =============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    with path.open("rb") as file_object:
        for chunk in iter(lambda: file_object.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise RuntimeError(f"JSON object expected: {path}")

    return value


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as file_object:
        reader = csv.DictReader(file_object)
        headers = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]

    if not headers:
        raise RuntimeError(f"CSV header missing: {path}")

    return headers, rows


def finite_float(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid numeric value for {label}: {value!r}") from error

    if not math.isfinite(result):
        raise RuntimeError(f"Non-finite value for {label}: {result}")

    return result


def optional_float(value: Any) -> float | None:
    if value is None:
        return None

    text = str(value).strip()

    if text == "":
        return None

    result = float(text)

    if not math.isfinite(result):
        return None

    return result


def integer_value(value: Any, label: str) -> int:
    number = finite_float(value, label)
    integer = int(number)

    if abs(number - integer) > 1.0e-12:
        raise RuntimeError(f"Non-integer value for {label}: {value!r}")

    return integer


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None

    return float(numerator / denominator)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]

    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)

    try:
        temporary.write_text(
            json.dumps(
                json_ready(value),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Cannot write empty CSV: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)

    fieldnames = list(rows[0].keys())

    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as file_object:
            writer = csv.DictWriter(
                file_object,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(
                [
                    {
                        key: "" if value is None else value
                        for key, value in row.items()
                    }
                    for row in rows
                ]
            )

        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def make_read_only(root: Path) -> None:
    for path in sorted(
        root.rglob("*"),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        try:
            if path.is_file():
                path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            elif path.is_dir():
                path.chmod(
                    stat.S_IRUSR
                    | stat.S_IXUSR
                    | stat.S_IRGRP
                    | stat.S_IXGRP
                    | stat.S_IROTH
                    | stat.S_IXOTH
                )
        except OSError:
            pass

    root.chmod(
        stat.S_IRUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


# =============================================================================
# Lock and provenance verification
# =============================================================================

def verify_file_registry(
    root: Path,
    lock: dict[str, Any],
    lock_filename: str,
) -> list[dict[str, Any]]:
    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError(f"Locked file registry is missing: {root}")

    normalized: list[dict[str, Any]] = []
    registered_paths: list[str] = []

    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("Invalid locked-file record.")

        relative_path = str(record.get("relative_path", ""))
        expected_sha = str(record.get("sha256", ""))
        expected_bytes = record.get("bytes")

        relative = Path(relative_path)

        if (
            not relative_path
            or relative.is_absolute()
            or ".." in relative.parts
            or not expected_sha
        ):
            raise RuntimeError(f"Unsafe locked-file record: {record}")

        path = root / relative

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size

        if actual_sha != expected_sha:
            raise RuntimeError(f"Locked file changed: {relative_path}")

        if expected_bytes is not None and int(expected_bytes) != actual_bytes:
            raise RuntimeError(f"Locked file byte count changed: {relative_path}")

        registered_paths.append(relative_path)
        normalized.append(
            {
                "relative_path": relative_path,
                "sha256": actual_sha,
                "bytes": actual_bytes,
            }
        )

    if len(registered_paths) != len(set(registered_paths)):
        raise RuntimeError("Duplicate path in final lock registry.")

    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != lock_filename
    }

    if set(registered_paths) != actual_files:
        raise RuntimeError(
            "Locked registry differs from filesystem. "
            f"Missing={sorted(set(registered_paths) - actual_files)[:5]}; "
            f"unregistered={sorted(actual_files - set(registered_paths))[:5]}"
        )

    return normalized


def verify_25d() -> dict[str, Any]:
    pointer = read_json(POINTER_25D)

    if pointer.get("status") != "FINAL_LOCKED":
        raise RuntimeError("Corrected 2.5D final pointer is not FINAL_LOCKED.")

    if Path(str(pointer.get("root", ""))) != FINAL_ROOT_25D:
        raise RuntimeError("Corrected 2.5D final root pointer changed.")

    if Path(str(pointer.get("final_lock_manifest", ""))) != LOCK_25D:
        raise RuntimeError("Corrected 2.5D final lock path changed.")

    actual_lock_sha = sha256_file(LOCK_25D)

    if pointer.get("final_lock_manifest_sha256") != actual_lock_sha:
        raise RuntimeError("Corrected 2.5D final lock pointer mismatch.")

    lock = read_json(LOCK_25D)

    expected = {
        "status": "LOCKED_FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_V1_2",
        "root": str(FINAL_ROOT_25D),
        "checkpoint_sha256": EXPECTED_CHECKPOINT_25D,
        "test_cases": EXPECTED_CASES,
        "target_order": TARGET_ORDER,
        "threshold_search_on_test": False,
        "model_inference_during_evaluation": False,
        "corrected_hu_preprocessing_verified": True,
        "report_text_used": False,
    }

    for key, value in expected.items():
        if lock.get(key) != value:
            raise RuntimeError(f"Corrected 2.5D final lock changed: {key}")

    records = verify_file_registry(
        FINAL_ROOT_25D,
        lock,
        LOCK_25D.name,
    )

    summary = read_json(SUMMARY_25D)

    if summary.get("status") != "FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_LOCKED":
        raise RuntimeError("Corrected 2.5D final summary status changed.")

    if summary.get("model", {}).get("canonical_lock_sha256") != EXPECTED_CANONICAL_LOCK_25D:
        raise RuntimeError("Corrected 2.5D canonical model lock changed.")

    if summary.get("model", {}).get("checkpoint_sha256") != EXPECTED_CHECKPOINT_25D:
        raise RuntimeError("Corrected 2.5D checkpoint identity changed.")

    if summary.get("test", {}).get("cases") != EXPECTED_CASES:
        raise RuntimeError("Corrected 2.5D Test count changed.")

    protocol = summary.get("protocol_integrity", {})

    for key in [
        "raw_predictions_changed",
        "model_inference_during_evaluation",
        "threshold_search_on_test",
        "thresholds_changed",
        "model_parameters_changed",
        "report_text_used",
    ]:
        if protocol.get(key) is not False:
            raise RuntimeError(f"Corrected 2.5D protocol integrity changed: {key}")

    return {
        "pointer": pointer,
        "lock": lock,
        "summary": summary,
        "lock_sha256": actual_lock_sha,
        "verified_files": len(records),
    }


def verify_3d() -> dict[str, Any]:
    pointer = read_json(POINTER_3D)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError("Canonical 3D final pointer is not LOCKED.")

    if Path(str(pointer.get("final_root", ""))) != FINAL_ROOT_3D:
        raise RuntimeError("Canonical 3D final root pointer changed.")

    if Path(str(pointer.get("final_lock_manifest", ""))) != LOCK_3D:
        raise RuntimeError("Canonical 3D final lock path changed.")

    actual_lock_sha = sha256_file(LOCK_3D)

    if actual_lock_sha != EXPECTED_FINAL_LOCK_3D:
        raise RuntimeError("Canonical 3D final evaluation lock SHA256 changed.")

    if pointer.get("final_lock_manifest_sha256") != actual_lock_sha:
        raise RuntimeError("Canonical 3D final lock pointer mismatch.")

    lock = read_json(LOCK_3D)

    expected = {
        "status": "FINAL_CANONICAL_3D_MEDICALNET_TEST_EVALUATION_LOCKED_V1_2",
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_3D,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_3D,
        "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_3D,
        "evaluation_preflight_lock_sha256": EXPECTED_PREFLIGHT_LOCK_3D,
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "test_labels_read": True,
        "labels_read_stage": "evaluation-only",
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "thresholds_changed": False,
        "raw_predictions_changed": False,
        "model_parameters_changed": False,
        "training_run": False,
        "report_text_used": False,
        "mps_used": False,
    }

    for key, value in expected.items():
        if lock.get(key) != value:
            raise RuntimeError(f"Canonical 3D final lock changed: {key}")

    records = verify_file_registry(
        FINAL_ROOT_3D,
        lock,
        LOCK_3D.name,
    )

    summary = read_json(SUMMARY_3D)

    if summary.get("status") != "FINAL_CANONICAL_3D_MEDICALNET_TEST_EVALUATION_LOCKED_V1_2":
        raise RuntimeError("Canonical 3D final summary status changed.")

    if summary.get("test", {}).get("cases") != EXPECTED_CASES:
        raise RuntimeError("Canonical 3D Test count changed.")

    separation = summary.get("separation", {})

    for key in [
        "model_instantiated",
        "model_inference_during_evaluation",
        "threshold_search_on_test",
        "thresholds_changed",
        "raw_predictions_changed",
        "checkpoint_changed",
        "model_parameters_changed",
        "training_run",
        "report_text_used",
        "mps_used",
    ]:
        if separation.get(key) is not False:
            raise RuntimeError(f"Canonical 3D separation contract changed: {key}")

    return {
        "pointer": pointer,
        "lock": lock,
        "summary": summary,
        "lock_sha256": actual_lock_sha,
        "verified_files": len(records),
    }


def verify_output_destination() -> dict[str, Any]:
    if COMPARISON_ROOT.exists():
        if FINAL_LOCK.is_file() and SUMMARY_JSON.is_file():
            return {
                "status": "EXISTING_LOCKED_COMPARISON_WILL_BE_VERIFIED",
                "comparison_root": str(COMPARISON_ROOT),
                "write_probe_created": False,
                "write_probe_removed": False,
            }

        raise RuntimeError(
            "Incomplete comparison output exists and will not be overwritten: "
            f"{COMPARISON_ROOT}"
        )

    COMPARISON_PARENT.mkdir(parents=True, exist_ok=True)
    probe = COMPARISON_PARENT / f".paired_comparison_write_probe_{os.getpid()}"
    probe_file = probe / "probe.txt"

    if probe.exists():
        shutil.rmtree(probe)

    created = False
    removed = False

    try:
        probe.mkdir()
        created = True
        probe_file.write_text("paired-comparison-write-probe\n", encoding="utf-8")

        if probe_file.read_text(encoding="utf-8") != "paired-comparison-write-probe\n":
            raise RuntimeError("Comparison write probe read-back failed.")
    finally:
        if probe.exists():
            shutil.rmtree(probe)
            removed = True

    if not created or not removed:
        raise RuntimeError("Comparison output write probe failed.")

    return {
        "status": "PASSED_COMPARISON_OUTPUT_WRITE_PREFLIGHT",
        "comparison_root": str(COMPARISON_ROOT),
        "write_probe_created": True,
        "write_probe_removed": True,
    }


# =============================================================================
# Case-level and target-level normalization
# =============================================================================

def normalize_metrics_25d() -> dict[str, dict[str, Any]]:
    headers, rows = read_csv(METRICS_25D)

    if len(rows) != EXPECTED_OUTPUTS:
        raise RuntimeError("Corrected 2.5D metric row count changed.")

    if [row["target"] for row in rows] != TARGET_ORDER:
        raise RuntimeError("Corrected 2.5D target order changed.")

    return {
        row["target"]: {
            "target_index": integer_value(row["target_index"], "2.5D target index"),
            "target": row["target"],
            "evaluation_status": row["evaluation_status"],
            "support": integer_value(row["supervised"], "2.5D support"),
            "positive": integer_value(row["positive"], "2.5D positive"),
            "negative": integer_value(row["negative"], "2.5D negative"),
            "unlabeled": integer_value(row["unlabeled"], "2.5D unlabeled"),
            "threshold": optional_float(row.get("locked_threshold")),
            "balanced_accuracy": optional_float(row.get("balanced_accuracy")),
            "sensitivity": optional_float(row.get("sensitivity")),
            "specificity": optional_float(row.get("specificity")),
            "ppv": optional_float(row.get("ppv")),
            "npv": optional_float(row.get("npv")),
            "auroc": optional_float(row.get("auroc")),
            "auprc": optional_float(row.get("auprc")),
        }
        for row in rows
    }


def normalize_metrics_3d() -> dict[str, dict[str, Any]]:
    headers, rows = read_csv(METRICS_3D)

    if len(rows) != EXPECTED_OUTPUTS:
        raise RuntimeError("Canonical 3D metric row count changed.")

    if [row["target"] for row in rows] != TARGET_ORDER:
        raise RuntimeError("Canonical 3D target order changed.")

    return {
        row["target"]: {
            "target_index": integer_value(row["target_index"], "3D target index"),
            "target": row["target"],
            "evaluation_status": row["evaluation_mode"],
            "support": integer_value(row["support"], "3D support"),
            "positive": integer_value(row["positive"], "3D positive"),
            "negative": integer_value(row["negative"], "3D negative"),
            "unlabeled": integer_value(
                row["unlabeled_or_not_mentioned"],
                "3D unlabeled",
            ),
            "threshold": optional_float(row.get("threshold")),
            "balanced_accuracy": optional_float(row.get("balanced_accuracy")),
            "sensitivity": optional_float(row.get("sensitivity")),
            "specificity": optional_float(row.get("specificity")),
            "ppv": optional_float(row.get("ppv")),
            "npv": optional_float(row.get("npv")),
            "auroc": optional_float(row.get("auroc")),
            "auprc": optional_float(row.get("auprc")),
        }
        for row in rows
    }


def load_case_rows(path: Path, model_name: str) -> tuple[list[str], list[dict[str, str]]]:
    headers, rows = read_csv(path)

    required = {"row_index", "case_key", "split"}

    for target in TARGET_ORDER:
        required.update(
            {
                f"mask__{target}",
                f"label__{target}",
                f"logit__{target}",
                f"probability__{target}",
            }
        )

    for target in CONFIRMATORY_TARGETS:
        required.update(
            {
                f"prediction__{target}",
                f"error_class__{target}",
            }
        )

    missing = required - set(headers)

    if missing:
        raise RuntimeError(
            f"{model_name} case-level columns missing: {sorted(missing)}"
        )

    if len(rows) != EXPECTED_CASES:
        raise RuntimeError(
            f"{model_name} case-level row count changed: {len(rows)}"
        )

    for index, row in enumerate(rows):
        if integer_value(row["row_index"], f"{model_name} row index") != index:
            raise RuntimeError(f"{model_name} row index changed at {index}.")

        if row["split"] != "test":
            raise RuntimeError(f"{model_name} non-Test row: {row['case_key']}")

        if not row["case_key"].startswith("CASE_"):
            raise RuntimeError(f"{model_name} unsafe case key: {row['case_key']}")

    return headers, rows


def verify_pairing(
    rows_25d: list[dict[str, str]],
    rows_3d: list[dict[str, str]],
) -> dict[str, Any]:
    keys_25d = [row["case_key"] for row in rows_25d]
    keys_3d = [row["case_key"] for row in rows_3d]

    if len(keys_25d) != len(set(keys_25d)):
        raise RuntimeError("Duplicate case in corrected 2.5D final evaluation.")

    if len(keys_3d) != len(set(keys_3d)):
        raise RuntimeError("Duplicate case in canonical 3D final evaluation.")

    if keys_25d != keys_3d:
        raise RuntimeError(
            "2.5D and 3D case order is not exactly identical. "
            f"Set difference 25D-3D={sorted(set(keys_25d)-set(keys_3d))[:5]}, "
            f"3D-25D={sorted(set(keys_3d)-set(keys_25d))[:5]}"
        )

    labels_verified = 0
    masks_verified = 0

    for row_25d, row_3d in zip(rows_25d, rows_3d):
        case_key = row_25d["case_key"]

        for target in TARGET_ORDER:
            mask_25d = integer_value(
                row_25d[f"mask__{target}"],
                f"2.5D {case_key} {target} mask",
            )
            mask_3d = integer_value(
                row_3d[f"mask__{target}"],
                f"3D {case_key} {target} mask",
            )

            if mask_25d != mask_3d:
                raise RuntimeError(
                    f"Paired supervision mask mismatch: {case_key} {target}"
                )

            masks_verified += 1

            label_25d_text = str(row_25d[f"label__{target}"]).strip()
            label_3d_text = str(row_3d[f"label__{target}"]).strip()

            if mask_25d == 0:
                if label_25d_text != "" or label_3d_text != "":
                    raise RuntimeError(
                        f"Masked paired label is unexpectedly populated: "
                        f"{case_key} {target}"
                    )
            else:
                label_25d = integer_value(
                    label_25d_text,
                    f"2.5D {case_key} {target} label",
                )
                label_3d = integer_value(
                    label_3d_text,
                    f"3D {case_key} {target} label",
                )

                if label_25d != label_3d:
                    raise RuntimeError(
                        f"Paired supervision label mismatch: {case_key} {target}"
                    )

                labels_verified += 1

    return {
        "case_order_identical": True,
        "cases_verified": EXPECTED_CASES,
        "target_masks_verified": masks_verified,
        "supervised_labels_verified": labels_verified,
    }


# =============================================================================
# Metric functions
# =============================================================================

def rankdata_average(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0

    while start < values.size:
        end = start + 1

        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1

        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end

    return ranks


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))

    if positives == 0 or negatives == 0:
        return None

    ranks = rankdata_average(scores)
    rank_sum = float(ranks[labels == 1].sum())

    return float(
        (
            rank_sum
            - positives * (positives + 1) / 2.0
        )
        / (positives * negatives)
    )


def binary_auprc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.sum(labels == 1))

    if positives == 0:
        return None

    order = np.argsort(-scores, kind="mergesort")
    ordered = labels[order]
    cumulative = np.cumsum(ordered == 1)
    precision = cumulative / np.arange(1, ordered.size + 1, dtype=np.float64)

    return float(np.sum(precision[ordered == 1]) / positives)


def threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int8)
    predictions = (np.asarray(scores, dtype=np.float64) >= threshold).astype(np.int8)

    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))

    sensitivity = safe_ratio(tp, tp + fn)
    specificity = safe_ratio(tn, tn + fp)

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (
            None
            if sensitivity is None or specificity is None
            else float((sensitivity + specificity) / 2.0)
        ),
        "ppv": safe_ratio(tp, tp + fp),
        "npv": safe_ratio(tn, tn + fn),
    }


def percentile_interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None

    alpha = (1.0 - CI_LEVEL) / 2.0
    array = np.asarray(values, dtype=np.float64)

    return (
        float(np.quantile(array, alpha)),
        float(np.quantile(array, 1.0 - alpha)),
    )


def exact_mcnemar_pvalue(discordant_25d_correct: int, discordant_3d_correct: int) -> float:
    n = discordant_25d_correct + discordant_3d_correct

    if n == 0:
        return 1.0

    smaller = min(discordant_25d_correct, discordant_3d_correct)
    probability = sum(
        math.comb(n, k)
        for k in range(smaller + 1)
    ) / (2.0 ** n)

    return float(min(1.0, 2.0 * probability))


def distribution_summary(values: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return {
            "mean": None,
            "std": None,
            "minimum": None,
            "q1": None,
            "median": None,
            "q3": None,
            "maximum": None,
        }

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "minimum": float(np.min(values)),
        "q1": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "q3": float(np.quantile(values, 0.75)),
        "maximum": float(np.max(values)),
    }


def target_arrays(
    rows_25d: list[dict[str, str]],
    rows_3d: list[dict[str, str]],
    target: str,
) -> dict[str, np.ndarray]:
    masks = np.asarray(
        [integer_value(row[f"mask__{target}"], "paired mask") for row in rows_25d],
        dtype=np.int8,
    )
    active = masks == 1
    labels = np.asarray(
        [
            integer_value(rows_25d[index][f"label__{target}"], "paired label")
            for index in np.flatnonzero(active)
        ],
        dtype=np.int8,
    )
    probabilities_25d = np.asarray(
        [
            finite_float(row[f"probability__{target}"], "2.5D probability")
            for row in rows_25d
        ],
        dtype=np.float64,
    )[active]
    probabilities_3d = np.asarray(
        [
            finite_float(row[f"probability__{target}"], "3D probability")
            for row in rows_3d
        ],
        dtype=np.float64,
    )[active]

    return {
        "active_indices": np.flatnonzero(active),
        "labels": labels,
        "probabilities_25d": probabilities_25d,
        "probabilities_3d": probabilities_3d,
    }


def paired_target_bootstrap(
    labels: np.ndarray,
    probabilities_25d: np.ndarray,
    probabilities_3d: np.ndarray,
    threshold_25d: float,
    threshold_3d: float,
    seed: int,
) -> list[dict[str, Any]]:
    labels = np.asarray(labels, dtype=np.int8)
    probabilities_25d = np.asarray(probabilities_25d, dtype=np.float64)
    probabilities_3d = np.asarray(probabilities_3d, dtype=np.float64)

    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)

    if positive_indices.size == 0 or negative_indices.size == 0:
        return []

    random = np.random.default_rng(seed)

    metric_functions: dict[str, Callable[[np.ndarray, np.ndarray, float], float | None]] = {
        "balanced_accuracy": (
            lambda y, p, threshold:
            threshold_metrics(y, p, threshold)["balanced_accuracy"]
        ),
        "sensitivity": (
            lambda y, p, threshold:
            threshold_metrics(y, p, threshold)["sensitivity"]
        ),
        "specificity": (
            lambda y, p, threshold:
            threshold_metrics(y, p, threshold)["specificity"]
        ),
        "ppv": (
            lambda y, p, threshold:
            threshold_metrics(y, p, threshold)["ppv"]
        ),
        "npv": (
            lambda y, p, threshold:
            threshold_metrics(y, p, threshold)["npv"]
        ),
        "auroc": lambda y, p, threshold: binary_auroc(y, p),
        "auprc": lambda y, p, threshold: binary_auprc(y, p),
    }

    differences: dict[str, list[float]] = {
        name: []
        for name in metric_functions
    }

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_positive = random.choice(
            positive_indices,
            size=positive_indices.size,
            replace=True,
        )
        sampled_negative = random.choice(
            negative_indices,
            size=negative_indices.size,
            replace=True,
        )
        sampled = np.concatenate([sampled_positive, sampled_negative])
        random.shuffle(sampled)

        sampled_labels = labels[sampled]
        sampled_25d = probabilities_25d[sampled]
        sampled_3d = probabilities_3d[sampled]

        for name, function in metric_functions.items():
            metric_25d = function(sampled_labels, sampled_25d, threshold_25d)
            metric_3d = function(sampled_labels, sampled_3d, threshold_3d)

            if metric_25d is not None and metric_3d is not None:
                differences[name].append(float(metric_25d - metric_3d))

    rows: list[dict[str, Any]] = []

    for metric_name, values in differences.items():
        lower, upper = percentile_interval(values)

        rows.append(
            {
                "metric": metric_name,
                "difference_direction": "2.5D_minus_3D",
                "bootstrap_replicates_requested": BOOTSTRAP_REPLICATES,
                "bootstrap_replicates_valid": len(values),
                "ci_level": CI_LEVEL,
                "difference_mean_bootstrap": (
                    None if not values else float(np.mean(values))
                ),
                "difference_ci_low": lower,
                "difference_ci_high": upper,
                "probability_difference_gt_zero": (
                    None
                    if not values
                    else float(np.mean(np.asarray(values) > 0.0))
                ),
                "bootstrap_method": (
                    "paired_stratified_case_level_percentile"
                ),
                "bootstrap_seed": seed,
            }
        )

    return rows


def macro_case_bootstrap(
    rows_25d: list[dict[str, str]],
    rows_3d: list[dict[str, str]],
    metrics_25d: dict[str, dict[str, Any]],
    metrics_3d: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    random = np.random.default_rng(BOOTSTRAP_SEED + 90000)
    n = len(rows_25d)

    groups = {
        "primary_mean": PRIMARY_TARGETS,
        "macro4": CONFIRMATORY_TARGETS,
    }
    metric_names = ["balanced_accuracy", "auroc", "auprc"]
    differences: dict[tuple[str, str], list[float]] = {
        (group, metric): []
        for group in groups
        for metric in metric_names
    }

    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_indices = random.integers(0, n, size=n)

        for group_name, targets in groups.items():
            values_25d: dict[str, list[float]] = {
                metric: []
                for metric in metric_names
            }
            values_3d: dict[str, list[float]] = {
                metric: []
                for metric in metric_names
            }

            valid_group = True

            for target in targets:
                masks = np.asarray(
                    [
                        integer_value(
                            rows_25d[index][f"mask__{target}"],
                            "macro bootstrap mask",
                        )
                        for index in sampled_indices
                    ],
                    dtype=np.int8,
                )
                active = masks == 1

                labels = np.asarray(
                    [
                        integer_value(
                            rows_25d[index][f"label__{target}"],
                            "macro bootstrap label",
                        )
                        for index in sampled_indices[active]
                    ],
                    dtype=np.int8,
                )
                probs_25d = np.asarray(
                    [
                        finite_float(
                            rows_25d[index][f"probability__{target}"],
                            "macro 2.5D probability",
                        )
                        for index in sampled_indices[active]
                    ],
                    dtype=np.float64,
                )
                probs_3d = np.asarray(
                    [
                        finite_float(
                            rows_3d[index][f"probability__{target}"],
                            "macro 3D probability",
                        )
                        for index in sampled_indices[active]
                    ],
                    dtype=np.float64,
                )

                if (
                    labels.size == 0
                    or int(np.sum(labels == 1)) == 0
                    or int(np.sum(labels == 0)) == 0
                ):
                    valid_group = False
                    break

                threshold_25d = float(metrics_25d[target]["threshold"])
                threshold_3d = float(metrics_3d[target]["threshold"])

                thresholded_25d = threshold_metrics(
                    labels,
                    probs_25d,
                    threshold_25d,
                )
                thresholded_3d = threshold_metrics(
                    labels,
                    probs_3d,
                    threshold_3d,
                )

                values_25d["balanced_accuracy"].append(
                    float(thresholded_25d["balanced_accuracy"])
                )
                values_3d["balanced_accuracy"].append(
                    float(thresholded_3d["balanced_accuracy"])
                )
                values_25d["auroc"].append(float(binary_auroc(labels, probs_25d)))
                values_3d["auroc"].append(float(binary_auroc(labels, probs_3d)))
                values_25d["auprc"].append(float(binary_auprc(labels, probs_25d)))
                values_3d["auprc"].append(float(binary_auprc(labels, probs_3d)))

            if not valid_group:
                continue

            for metric_name in metric_names:
                difference = float(
                    np.mean(values_25d[metric_name])
                    - np.mean(values_3d[metric_name])
                )
                differences[(group_name, metric_name)].append(difference)

    rows: list[dict[str, Any]] = []

    for (group_name, metric_name), values in differences.items():
        lower, upper = percentile_interval(values)

        rows.append(
            {
                "group": group_name,
                "targets": "|".join(groups[group_name]),
                "metric": metric_name,
                "difference_direction": "2.5D_minus_3D",
                "bootstrap_replicates_requested": BOOTSTRAP_REPLICATES,
                "bootstrap_replicates_valid": len(values),
                "difference_mean_bootstrap": (
                    None if not values else float(np.mean(values))
                ),
                "difference_ci_low": lower,
                "difference_ci_high": upper,
                "probability_difference_gt_zero": (
                    None
                    if not values
                    else float(np.mean(np.asarray(values) > 0.0))
                ),
                "bootstrap_method": (
                    "paired_whole_case_percentile_preserving_cross_target_dependence"
                ),
                "bootstrap_seed": BOOTSTRAP_SEED + 90000,
            }
        )

    return rows


# =============================================================================
# Comparison table construction
# =============================================================================

def build_comparison_tables(
    metrics_25d: dict[str, dict[str, Any]],
    metrics_3d: dict[str, dict[str, Any]],
    rows_25d: list[dict[str, str]],
    rows_3d: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    all_target_rows: list[dict[str, Any]] = []
    confirmatory_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    mcnemar_rows: list[dict[str, Any]] = []
    disagreement_summary_rows: list[dict[str, Any]] = []
    disagreement_case_rows: list[dict[str, Any]] = []
    paired_case_rows: list[dict[str, Any]] = []

    for target_index, target in enumerate(TARGET_ORDER):
        metric_25d = metrics_25d[target]
        metric_3d = metrics_3d[target]

        for key in ["support", "positive", "negative", "unlabeled"]:
            if metric_25d[key] != metric_3d[key]:
                raise RuntimeError(
                    f"Target support differs between models: {target} {key}"
                )

        arrays = target_arrays(rows_25d, rows_3d, target)
        labels = arrays["labels"]
        probabilities_25d = arrays["probabilities_25d"]
        probabilities_3d = arrays["probabilities_3d"]

        positive_25d = distribution_summary(
            probabilities_25d[labels == 1]
        )
        positive_3d = distribution_summary(
            probabilities_3d[labels == 1]
        )
        negative_25d = distribution_summary(
            probabilities_25d[labels == 0]
        )
        negative_3d = distribution_summary(
            probabilities_3d[labels == 0]
        )

        all_target_rows.append(
            {
                "target_index": target_index,
                "target": target,
                "is_confirmatory_target": target in CONFIRMATORY_TARGETS,
                "support": metric_25d["support"],
                "positive": metric_25d["positive"],
                "negative": metric_25d["negative"],
                "unlabeled": metric_25d["unlabeled"],
                "evaluation_status_25d": metric_25d["evaluation_status"],
                "evaluation_status_3d": metric_3d["evaluation_status"],
                "threshold_25d": metric_25d["threshold"],
                "threshold_3d": metric_3d["threshold"],
                "balanced_accuracy_25d": metric_25d["balanced_accuracy"],
                "balanced_accuracy_3d": metric_3d["balanced_accuracy"],
                "balanced_accuracy_delta_25d_minus_3d": (
                    None
                    if metric_25d["balanced_accuracy"] is None
                    or metric_3d["balanced_accuracy"] is None
                    else float(
                        metric_25d["balanced_accuracy"]
                        - metric_3d["balanced_accuracy"]
                    )
                ),
                "auroc_25d": metric_25d["auroc"],
                "auroc_3d": metric_3d["auroc"],
                "auroc_delta_25d_minus_3d": (
                    None
                    if metric_25d["auroc"] is None
                    or metric_3d["auroc"] is None
                    else float(metric_25d["auroc"] - metric_3d["auroc"])
                ),
                "auprc_25d": metric_25d["auprc"],
                "auprc_3d": metric_3d["auprc"],
                "auprc_delta_25d_minus_3d": (
                    None
                    if metric_25d["auprc"] is None
                    or metric_3d["auprc"] is None
                    else float(metric_25d["auprc"] - metric_3d["auprc"])
                ),
                "positive_probability_median_25d": positive_25d["median"],
                "positive_probability_median_3d": positive_3d["median"],
                "positive_probability_median_delta_25d_minus_3d": (
                    None
                    if positive_25d["median"] is None
                    or positive_3d["median"] is None
                    else float(positive_25d["median"] - positive_3d["median"])
                ),
                "negative_probability_median_25d": negative_25d["median"],
                "negative_probability_median_3d": negative_3d["median"],
                "negative_probability_median_delta_25d_minus_3d": (
                    None
                    if negative_25d["median"] is None
                    or negative_3d["median"] is None
                    else float(negative_25d["median"] - negative_3d["median"])
                ),
                "interpretation_class": (
                    "confirmatory_paired"
                    if target in CONFIRMATORY_TARGETS
                    else (
                        "exploratory_two_class"
                        if metric_25d["positive"] > 0 and metric_25d["negative"] > 0
                        else (
                            "positive_only_score_distribution"
                            if metric_25d["positive"] > 0 and metric_25d["negative"] == 0
                            else (
                                "negative_only_score_distribution"
                                if metric_25d["positive"] == 0 and metric_25d["negative"] > 0
                                else "no_supervised_test_comparison"
                            )
                        )
                    )
                ),
            }
        )

        if target not in CONFIRMATORY_TARGETS:
            continue

        threshold_25d = metric_25d["threshold"]
        threshold_3d = metric_3d["threshold"]

        if threshold_25d is None or threshold_3d is None:
            raise RuntimeError(f"Confirmatory threshold missing: {target}")

        calculated_25d = threshold_metrics(
            labels,
            probabilities_25d,
            float(threshold_25d),
        )
        calculated_3d = threshold_metrics(
            labels,
            probabilities_3d,
            float(threshold_3d),
        )

        calculated_auroc_25d = binary_auroc(labels, probabilities_25d)
        calculated_auroc_3d = binary_auroc(labels, probabilities_3d)
        calculated_auprc_25d = binary_auprc(labels, probabilities_25d)
        calculated_auprc_3d = binary_auprc(labels, probabilities_3d)

        for field in [
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "ppv",
            "npv",
        ]:
            source_25d = metric_25d[field]
            source_3d = metric_3d[field]
            calculated_source_25d = calculated_25d[field]
            calculated_source_3d = calculated_3d[field]

            if (
                source_25d is None
                or source_3d is None
                or calculated_source_25d is None
                or calculated_source_3d is None
            ):
                raise RuntimeError(f"Confirmatory metric missing: {target} {field}")

            if abs(float(source_25d) - float(calculated_source_25d)) > TOLERANCE:
                raise RuntimeError(f"2.5D metric parity failed: {target} {field}")

            if abs(float(source_3d) - float(calculated_source_3d)) > TOLERANCE:
                raise RuntimeError(f"3D metric parity failed: {target} {field}")

        if abs(float(metric_25d["auroc"]) - float(calculated_auroc_25d)) > TOLERANCE:
            raise RuntimeError(f"2.5D AUROC parity failed: {target}")

        if abs(float(metric_3d["auroc"]) - float(calculated_auroc_3d)) > TOLERANCE:
            raise RuntimeError(f"3D AUROC parity failed: {target}")

        if abs(float(metric_25d["auprc"]) - float(calculated_auprc_25d)) > TOLERANCE:
            raise RuntimeError(f"2.5D AUPRC parity failed: {target}")

        if abs(float(metric_3d["auprc"]) - float(calculated_auprc_3d)) > TOLERANCE:
            raise RuntimeError(f"3D AUPRC parity failed: {target}")

        confirmatory_rows.append(
            {
                "target_index": target_index,
                "target": target,
                "support": labels.size,
                "positive": int(np.sum(labels == 1)),
                "negative": int(np.sum(labels == 0)),
                "threshold_25d": threshold_25d,
                "threshold_3d": threshold_3d,
                "balanced_accuracy_25d": calculated_25d["balanced_accuracy"],
                "balanced_accuracy_3d": calculated_3d["balanced_accuracy"],
                "balanced_accuracy_delta_25d_minus_3d": float(
                    calculated_25d["balanced_accuracy"]
                    - calculated_3d["balanced_accuracy"]
                ),
                "sensitivity_25d": calculated_25d["sensitivity"],
                "sensitivity_3d": calculated_3d["sensitivity"],
                "sensitivity_delta_25d_minus_3d": float(
                    calculated_25d["sensitivity"]
                    - calculated_3d["sensitivity"]
                ),
                "specificity_25d": calculated_25d["specificity"],
                "specificity_3d": calculated_3d["specificity"],
                "specificity_delta_25d_minus_3d": float(
                    calculated_25d["specificity"]
                    - calculated_3d["specificity"]
                ),
                "ppv_25d": calculated_25d["ppv"],
                "ppv_3d": calculated_3d["ppv"],
                "ppv_delta_25d_minus_3d": float(
                    calculated_25d["ppv"] - calculated_3d["ppv"]
                ),
                "npv_25d": calculated_25d["npv"],
                "npv_3d": calculated_3d["npv"],
                "npv_delta_25d_minus_3d": float(
                    calculated_25d["npv"] - calculated_3d["npv"]
                ),
                "auroc_25d": calculated_auroc_25d,
                "auroc_3d": calculated_auroc_3d,
                "auroc_delta_25d_minus_3d": float(
                    calculated_auroc_25d - calculated_auroc_3d
                ),
                "auprc_25d": calculated_auprc_25d,
                "auprc_3d": calculated_auprc_3d,
                "auprc_delta_25d_minus_3d": float(
                    calculated_auprc_25d - calculated_auprc_3d
                ),
                "tp_25d": calculated_25d["tp"],
                "tn_25d": calculated_25d["tn"],
                "fp_25d": calculated_25d["fp"],
                "fn_25d": calculated_25d["fn"],
                "tp_3d": calculated_3d["tp"],
                "tn_3d": calculated_3d["tn"],
                "fp_3d": calculated_3d["fp"],
                "fn_3d": calculated_3d["fn"],
            }
        )

        target_bootstrap = paired_target_bootstrap(
            labels,
            probabilities_25d,
            probabilities_3d,
            float(threshold_25d),
            float(threshold_3d),
            BOOTSTRAP_SEED + target_index * 10000,
        )

        for row in target_bootstrap:
            row["target_index"] = target_index
            row["target"] = target

        bootstrap_rows.extend(target_bootstrap)

        predictions_25d = (probabilities_25d >= float(threshold_25d)).astype(np.int8)
        predictions_3d = (probabilities_3d >= float(threshold_3d)).astype(np.int8)
        correct_25d = predictions_25d == labels
        correct_3d = predictions_3d == labels

        only_25d_correct = int(np.sum(correct_25d & ~correct_3d))
        only_3d_correct = int(np.sum(~correct_25d & correct_3d))
        both_correct = int(np.sum(correct_25d & correct_3d))
        both_wrong = int(np.sum(~correct_25d & ~correct_3d))

        mcnemar_rows.append(
            {
                "target_index": target_index,
                "target": target,
                "both_correct": both_correct,
                "only_25d_correct": only_25d_correct,
                "only_3d_correct": only_3d_correct,
                "both_wrong": both_wrong,
                "discordant_total": only_25d_correct + only_3d_correct,
                "exact_two_sided_p_value": exact_mcnemar_pvalue(
                    only_25d_correct,
                    only_3d_correct,
                ),
                "test": "exact_McNemar_binomial",
                "prediction_thresholds": "model_specific_locked_Validation_thresholds",
            }
        )

        disagreement_summary_rows.append(
            {
                "target_index": target_index,
                "target": target,
                "support": labels.size,
                "both_correct": both_correct,
                "only_25d_correct": only_25d_correct,
                "only_3d_correct": only_3d_correct,
                "both_wrong": both_wrong,
                "net_correctness_advantage_25d": only_25d_correct - only_3d_correct,
                "agreement_rate": safe_ratio(
                    both_correct + both_wrong,
                    labels.size,
                ),
            }
        )

        active_indices = arrays["active_indices"]

        for local_index, global_index in enumerate(active_indices):
            case_key = rows_25d[int(global_index)]["case_key"]

            if correct_25d[local_index] and correct_3d[local_index]:
                category = "both_correct"
            elif correct_25d[local_index] and not correct_3d[local_index]:
                category = "only_25d_correct"
            elif not correct_25d[local_index] and correct_3d[local_index]:
                category = "only_3d_correct"
            else:
                category = "both_wrong"

            if category != "both_correct":
                disagreement_case_rows.append(
                    {
                        "target_index": target_index,
                        "target": target,
                        "row_index": int(global_index),
                        "case_key": case_key,
                        "label": int(labels[local_index]),
                        "probability_25d": float(probabilities_25d[local_index]),
                        "prediction_25d": int(predictions_25d[local_index]),
                        "correct_25d": bool(correct_25d[local_index]),
                        "probability_3d": float(probabilities_3d[local_index]),
                        "prediction_3d": int(predictions_3d[local_index]),
                        "correct_3d": bool(correct_3d[local_index]),
                        "probability_delta_25d_minus_3d": float(
                            probabilities_25d[local_index]
                            - probabilities_3d[local_index]
                        ),
                        "comparison_category": category,
                    }
                )

    # One wide row per Test case for the four confirmatory targets.
    for row_index, (row_25d, row_3d) in enumerate(zip(rows_25d, rows_3d)):
        output: dict[str, Any] = {
            "row_index": row_index,
            "case_key": row_25d["case_key"],
            "split": "test",
        }

        for target in CONFIRMATORY_TARGETS:
            output[f"mask__{target}"] = integer_value(
                row_25d[f"mask__{target}"],
                "paired case mask",
            )
            output[f"label__{target}"] = row_25d[f"label__{target}"]
            output[f"probability_25d__{target}"] = finite_float(
                row_25d[f"probability__{target}"],
                "paired 2.5D probability",
            )
            output[f"prediction_25d__{target}"] = integer_value(
                row_25d[f"prediction__{target}"],
                "paired 2.5D prediction",
            )
            output[f"error_25d__{target}"] = row_25d[f"error_class__{target}"]
            output[f"probability_3d__{target}"] = finite_float(
                row_3d[f"probability__{target}"],
                "paired 3D probability",
            )
            output[f"prediction_3d__{target}"] = integer_value(
                row_3d[f"prediction__{target}"],
                "paired 3D prediction",
            )
            output[f"error_3d__{target}"] = row_3d[f"error_class__{target}"]
            output[f"probability_delta_25d_minus_3d__{target}"] = float(
                output[f"probability_25d__{target}"]
                - output[f"probability_3d__{target}"]
            )

        paired_case_rows.append(output)

    macro_bootstrap_rows = macro_case_bootstrap(
        rows_25d,
        rows_3d,
        metrics_25d,
        metrics_3d,
    )

    return {
        "all_targets": all_target_rows,
        "confirmatory": confirmatory_rows,
        "bootstrap": bootstrap_rows,
        "macro_bootstrap": macro_bootstrap_rows,
        "mcnemar": mcnemar_rows,
        "disagreement_summary": disagreement_summary_rows,
        "disagreement_cases": disagreement_case_rows,
        "case_level": paired_case_rows,
    }


def mean_field(
    rows: list[dict[str, Any]],
    targets: list[str],
    field: str,
) -> float:
    by_target = {row["target"]: row for row in rows}
    values = [float(by_target[target][field]) for target in targets]
    return float(np.mean(values))


# =============================================================================
# Output creation and locking
# =============================================================================

def build_manifest(root: Path) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != FINAL_LOCK
    ]


def verify_existing_output() -> dict[str, Any] | None:
    if not COMPARISON_ROOT.exists():
        return None

    if not FINAL_LOCK.is_file() or not SUMMARY_JSON.is_file():
        raise RuntimeError("Existing paired-comparison output is incomplete.")

    lock = read_json(FINAL_LOCK)

    if lock.get("status") != FINAL_STATUS:
        raise RuntimeError("Existing paired-comparison lock status changed.")

    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError("Existing paired-comparison file registry missing.")

    for record in records:
        path = COMPARISON_ROOT / record["relative_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(
                f"Existing paired-comparison file changed: {path}"
            )

    pointer = read_json(FINAL_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError("Existing paired-comparison pointer changed.")

    if pointer.get("comparison_lock_sha256") != sha256_file(FINAL_LOCK):
        raise RuntimeError("Existing paired-comparison pointer hash changed.")

    return read_json(SUMMARY_JSON)


def run_comparison() -> dict[str, Any]:
    existing = verify_existing_output()

    if existing is not None:
        print("Existing matching locked paired comparison verified and reused.")
        return existing

    source_25d = verify_25d()
    source_3d = verify_3d()
    destination = verify_output_destination()

    metrics_25d = normalize_metrics_25d()
    metrics_3d = normalize_metrics_3d()
    _, rows_25d = load_case_rows(CASE_LEVEL_25D, "corrected 2.5D")
    _, rows_3d = load_case_rows(CASE_LEVEL_3D, "canonical 3D")
    pairing = verify_pairing(rows_25d, rows_3d)

    preflight = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": "PASSED_AWAITING_PAIRED_25D_VS_3D_COMPARISON",
        "source_25d_final_lock_sha256": source_25d["lock_sha256"],
        "source_3d_final_lock_sha256": source_3d["lock_sha256"],
        "source_25d_locked_files_verified": source_25d["verified_files"],
        "source_3d_locked_files_verified": source_3d["verified_files"],
        "cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        **pairing,
        "output_destination": destination,
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "thresholds_changed": False,
        "predictions_changed": False,
        "labels_changed": False,
        "training_run": False,
        "report_text_used": False,
        "mps_used": False,
    }

    tables = build_comparison_tables(
        metrics_25d,
        metrics_3d,
        rows_25d,
        rows_3d,
    )

    confirmatory = tables["confirmatory"]

    primary = {
        "balanced_accuracy_25d": mean_field(
            confirmatory,
            PRIMARY_TARGETS,
            "balanced_accuracy_25d",
        ),
        "balanced_accuracy_3d": mean_field(
            confirmatory,
            PRIMARY_TARGETS,
            "balanced_accuracy_3d",
        ),
        "auroc_25d": mean_field(
            confirmatory,
            PRIMARY_TARGETS,
            "auroc_25d",
        ),
        "auroc_3d": mean_field(
            confirmatory,
            PRIMARY_TARGETS,
            "auroc_3d",
        ),
        "auprc_25d": mean_field(
            confirmatory,
            PRIMARY_TARGETS,
            "auprc_25d",
        ),
        "auprc_3d": mean_field(
            confirmatory,
            PRIMARY_TARGETS,
            "auprc_3d",
        ),
    }

    for metric in ["balanced_accuracy", "auroc", "auprc"]:
        primary[f"{metric}_delta_25d_minus_3d"] = float(
            primary[f"{metric}_25d"] - primary[f"{metric}_3d"]
        )

    macro4 = {
        "balanced_accuracy_25d": mean_field(
            confirmatory,
            CONFIRMATORY_TARGETS,
            "balanced_accuracy_25d",
        ),
        "balanced_accuracy_3d": mean_field(
            confirmatory,
            CONFIRMATORY_TARGETS,
            "balanced_accuracy_3d",
        ),
        "auroc_25d": mean_field(
            confirmatory,
            CONFIRMATORY_TARGETS,
            "auroc_25d",
        ),
        "auroc_3d": mean_field(
            confirmatory,
            CONFIRMATORY_TARGETS,
            "auroc_3d",
        ),
        "auprc_25d": mean_field(
            confirmatory,
            CONFIRMATORY_TARGETS,
            "auprc_25d",
        ),
        "auprc_3d": mean_field(
            confirmatory,
            CONFIRMATORY_TARGETS,
            "auprc_3d",
        ),
    }

    for metric in ["balanced_accuracy", "auroc", "auprc"]:
        macro4[f"{metric}_delta_25d_minus_3d"] = float(
            macro4[f"{metric}_25d"] - macro4[f"{metric}_3d"]
        )

    summary = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": FINAL_STATUS,
        "evaluation_scope": (
            "paired comparison on the same fixed internal 301-case post-hoc "
            "Test split; not an external untouched cohort"
        ),
        "source_models": {
            "corrected_25d": {
                "architecture": (
                    "HU-only 2.5D triplets, fully trainable EfficientNet-B3, "
                    "gated Attention-MIL, 17 active outputs"
                ),
                "selected_epoch": 11,
                "checkpoint_sha256": EXPECTED_CHECKPOINT_25D,
                "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_25D,
                "final_evaluation_lock_sha256": source_25d["lock_sha256"],
            },
            "medicalnet_3d": {
                "architecture": (
                    "MedicalNet-pretrained 3D ResNet-18, five overlapping "
                    "16-slice subvolumes, label-wise attention, 17 outputs"
                ),
                "selected_epoch": 18,
                "checkpoint_sha256": EXPECTED_CHECKPOINT_3D,
                "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_3D,
                "final_evaluation_lock_sha256": source_3d["lock_sha256"],
            },
        },
        "pairing": pairing,
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "confirmatory_targets": CONFIRMATORY_TARGETS,
        "primary_targets": PRIMARY_TARGETS,
        "primary_summary": primary,
        "macro4_summary": macro4,
        "per_target_confirmatory": {
            row["target"]: row
            for row in confirmatory
        },
        "paired_inference": {
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_ci_level": CI_LEVEL,
            "target_bootstrap_method": (
                "paired stratified case-level percentile"
            ),
            "macro_bootstrap_method": (
                "paired whole-case percentile preserving cross-target dependence"
            ),
            "thresholded_correctness_test": "exact McNemar binomial",
        },
        "interpretation": {
            "descriptive_conclusion": (
                "The corrected 2.5D model outperformed the evaluated "
                "MedicalNet 3D configuration on the paired internal Test split."
            ),
            "permitted_claim": (
                "Under the evaluated configurations and dataset, the 2.5D "
                "EfficientNet-B3 attention-MIL model achieved higher paired "
                "Test performance than the MedicalNet-pretrained 3D ResNet-18."
            ),
            "prohibited_overgeneralization": (
                "The result must not be stated as evidence that 2.5D models "
                "are inherently superior to all 3D models."
            ),
            "supervision_caveat": (
                "Metrics quantify agreement with report-derived weak "
                "supervision, not independent expert image annotations."
            ),
        },
        "integrity": {
            "source_final_locks_verified": True,
            "case_order_identical": True,
            "labels_and_masks_identical": True,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "thresholds_changed": False,
            "predictions_changed": False,
            "labels_changed": False,
            "training_run": False,
            "report_text_used": False,
            "mps_used": False,
        },
    }

    build_root = (
        COMPARISON_PARENT
        / f".{COMPARISON_ROOT.name}.build_{os.getpid()}"
    )

    if build_root.exists():
        shutil.rmtree(build_root)

    build_root.mkdir(parents=True)

    try:
        path_map = {
            "preflight": build_root / PREFLIGHT_JSON.name,
            "all_targets": build_root / ALL_TARGETS_CSV.name,
            "confirmatory": build_root / CONFIRMATORY_CSV.name,
            "bootstrap": build_root / BOOTSTRAP_CSV.name,
            "macro_bootstrap": build_root / MACRO_BOOTSTRAP_CSV.name,
            "mcnemar": build_root / MCNEMAR_CSV.name,
            "disagreement_summary": build_root / DISAGREEMENT_SUMMARY_CSV.name,
            "disagreement_cases": build_root / DISAGREEMENT_CASES_CSV.name,
            "case_level": build_root / CASE_LEVEL_CSV.name,
            "summary": build_root / SUMMARY_JSON.name,
            "interpretation": build_root / INTERPRETATION_TXT.name,
            "source": build_root / "scripts" / SOURCE_COPY.name,
            "checksums": build_root / CHECKSUMS_CSV.name,
            "lock": build_root / FINAL_LOCK.name,
        }

        path_map["source"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), path_map["source"])

        atomic_json(path_map["preflight"], preflight)
        atomic_csv(path_map["all_targets"], tables["all_targets"])
        atomic_csv(path_map["confirmatory"], tables["confirmatory"])
        atomic_csv(path_map["bootstrap"], tables["bootstrap"])
        atomic_csv(path_map["macro_bootstrap"], tables["macro_bootstrap"])
        atomic_csv(path_map["mcnemar"], tables["mcnemar"])
        atomic_csv(
            path_map["disagreement_summary"],
            tables["disagreement_summary"],
        )
        atomic_csv(
            path_map["disagreement_cases"],
            tables["disagreement_cases"],
        )
        atomic_csv(path_map["case_level"], tables["case_level"])
        atomic_json(path_map["summary"], summary)

        interpretation = f"""FINAL PAIRED 2.5D VERSUS 3D TEST COMPARISON

Scope
-----
Same fixed internal 301-case Test split, paired by case key and identical
target-wise report-derived supervision. This is not an external untouched cohort.

Models
------
2.5D:
HU-only triplets, fully trainable EfficientNet-B3, gated Attention-MIL,
17 active outputs, selected epoch 11.

3D:
MedicalNet-pretrained 3D ResNet-18, five overlapping 16-slice subvolumes,
label-wise attention, 17 outputs, selected epoch 18.

Primary paired results
----------------------
Balanced Accuracy:
  2.5D = {primary['balanced_accuracy_25d']:.6f}
  3D   = {primary['balanced_accuracy_3d']:.6f}
  Delta 2.5D-3D = {primary['balanced_accuracy_delta_25d_minus_3d']:.6f}

AUROC:
  2.5D = {primary['auroc_25d']:.6f}
  3D   = {primary['auroc_3d']:.6f}
  Delta 2.5D-3D = {primary['auroc_delta_25d_minus_3d']:.6f}

AUPRC:
  2.5D = {primary['auprc_25d']:.6f}
  3D   = {primary['auprc_3d']:.6f}
  Delta 2.5D-3D = {primary['auprc_delta_25d_minus_3d']:.6f}

Macro four-target paired results
--------------------------------
Balanced Accuracy:
  2.5D = {macro4['balanced_accuracy_25d']:.6f}
  3D   = {macro4['balanced_accuracy_3d']:.6f}
  Delta 2.5D-3D = {macro4['balanced_accuracy_delta_25d_minus_3d']:.6f}

AUROC:
  2.5D = {macro4['auroc_25d']:.6f}
  3D   = {macro4['auroc_3d']:.6f}
  Delta 2.5D-3D = {macro4['auroc_delta_25d_minus_3d']:.6f}

AUPRC:
  2.5D = {macro4['auprc_25d']:.6f}
  3D   = {macro4['auprc_3d']:.6f}
  Delta 2.5D-3D = {macro4['auprc_delta_25d_minus_3d']:.6f}

Permitted scientific statement
------------------------------
Under the evaluated configurations and dataset, the 2.5D EfficientNet-B3
attention-MIL model achieved higher paired Test performance than the
MedicalNet-pretrained 3D ResNet-18 model.

Required caveats
----------------
The comparison does not establish that 2.5D architectures are inherently
superior to all 3D architectures. The evaluated models differ in backbone,
input resolution, spatial sampling and pretraining. Metrics quantify agreement
with report-derived weak supervision rather than independent expert image-level
ground truth.

Integrity
---------
No model inference, Test threshold search, training, prediction modification,
label modification, report-text use, or MPS operation occurred in this stage.
"""
        path_map["interpretation"].write_text(
            interpretation,
            encoding="utf-8",
        )

        files_before_checksums = [
            path
            for path in sorted(build_root.rglob("*"))
            if path.is_file()
            and path not in {path_map["lock"], path_map["checksums"]}
        ]

        checksum_rows = [
            {
                "relative_path": path.relative_to(build_root).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in files_before_checksums
        ]
        atomic_csv(path_map["checksums"], checksum_rows)

        manifest = build_manifest(build_root)

        lock = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": FINAL_STATUS,
            "root": str(COMPARISON_ROOT),
            "source_25d_final_lock_sha256": source_25d["lock_sha256"],
            "source_3d_final_lock_sha256": source_3d["lock_sha256"],
            "source_25d_checkpoint_sha256": EXPECTED_CHECKPOINT_25D,
            "source_3d_checkpoint_sha256": EXPECTED_CHECKPOINT_3D,
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "case_order_identical": True,
            "labels_and_masks_identical": True,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "files": manifest,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "thresholds_changed": False,
            "predictions_changed": False,
            "labels_changed": False,
            "training_run": False,
            "report_text_used": False,
            "mps_used": False,
        }
        atomic_json(path_map["lock"], lock)

        os.replace(build_root, COMPARISON_ROOT)
        make_read_only(COMPARISON_ROOT)

        comparison_lock_sha = sha256_file(FINAL_LOCK)

        pointer = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": "LOCKED",
            "comparison_root": str(COMPARISON_ROOT),
            "comparison_summary": str(SUMMARY_JSON),
            "comparison_lock": str(FINAL_LOCK),
            "comparison_lock_sha256": comparison_lock_sha,
            "source_25d_final_lock_sha256": source_25d["lock_sha256"],
            "source_3d_final_lock_sha256": source_3d["lock_sha256"],
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "primary_balanced_accuracy_delta_25d_minus_3d": (
                primary["balanced_accuracy_delta_25d_minus_3d"]
            ),
            "macro4_balanced_accuracy_delta_25d_minus_3d": (
                macro4["balanced_accuracy_delta_25d_minus_3d"]
            ),
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "next_action": "USE_LOCKED_COMPARISON_FOR_RESULTS_TABLES_AND_MANUSCRIPT",
        }
        atomic_json(FINAL_POINTER, pointer)

        return {
            **summary,
            "comparison_lock_sha256": comparison_lock_sha,
            "comparison_root": str(COMPARISON_ROOT),
            "locked_files": len(read_json(FINAL_LOCK)["files"]),
        }

    finally:
        if build_root.exists():
            shutil.rmtree(build_root)


# =============================================================================
# Self-test and CLI
# =============================================================================

def self_test() -> None:
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    probabilities_25d = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    probabilities_3d = np.asarray([0.4, 0.7, 0.6, 0.55], dtype=np.float64)

    metrics_25d = threshold_metrics(labels, probabilities_25d, 0.5)
    metrics_3d = threshold_metrics(labels, probabilities_3d, 0.5)

    if metrics_25d["balanced_accuracy"] != 1.0:
        raise RuntimeError("Synthetic 2.5D threshold metric failed.")

    if not math.isclose(
        float(binary_auroc(labels, probabilities_25d)),
        1.0,
        abs_tol=1.0e-12,
    ):
        raise RuntimeError("Synthetic AUROC failed.")

    if not math.isclose(
        float(binary_auprc(labels, probabilities_25d)),
        1.0,
        abs_tol=1.0e-12,
    ):
        raise RuntimeError("Synthetic AUPRC failed.")

    if exact_mcnemar_pvalue(4, 0) <= 0.0:
        raise RuntimeError("Synthetic McNemar exact test failed.")

    bootstrap = paired_target_bootstrap(
        labels,
        probabilities_25d,
        probabilities_3d,
        0.5,
        0.5,
        77,
    )

    if len(bootstrap) != 7:
        raise RuntimeError("Synthetic paired bootstrap metric count failed.")

    bootstrap_by_metric = {
        row["metric"]: row
        for row in bootstrap
    }

    for metric_name in [
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "auroc",
        "auprc",
    ]:
        if (
            bootstrap_by_metric[metric_name]["bootstrap_replicates_valid"]
            != BOOTSTRAP_REPLICATES
        ):
            raise RuntimeError(
                f"Synthetic paired bootstrap replicate count failed: "
                f"{metric_name}"
            )

    for metric_name in ["ppv", "npv"]:
        valid = int(
            bootstrap_by_metric[metric_name]["bootstrap_replicates_valid"]
        )
        if valid <= 0 or valid > BOOTSTRAP_REPLICATES:
            raise RuntimeError(
                f"Synthetic paired bootstrap defined-replicate count failed: "
                f"{metric_name}={valid}"
            )

    if COMPARISON_ROOT.parent != COMPARISON_PARENT:
        raise RuntimeError("Comparison output parent contract failed.")

    try:
        COMPARISON_ROOT.relative_to(FINAL_ROOT_25D)
    except ValueError:
        pass
    else:
        raise RuntimeError("Comparison output is inside 2.5D source root.")

    try:
        COMPARISON_ROOT.relative_to(FINAL_ROOT_3D)
    except ValueError:
        pass
    else:
        raise RuntimeError("Comparison output is inside 3D source root.")

    print("FINAL_PAIRED_25D_VS_3D_TEST_COMPARISON_V1_SELF_TEST_PASSED")


def print_summary(summary: dict[str, Any]) -> None:
    primary = summary["primary_summary"]
    macro4 = summary["macro4_summary"]

    print("=" * 132)
    print("PHASE 4 — FINAL PAIRED 2.5D VERSUS 3D TEST COMPARISON v1")
    print("=" * 132)
    print("Status                         :", summary["status"])
    print("Paired Test cases / outputs    :", summary["test_cases"], "/", summary["outputs"])
    print(
        "Primary BAcc 2.5D / 3D / delta:",
        f"{primary['balanced_accuracy_25d']:.6f}",
        "/",
        f"{primary['balanced_accuracy_3d']:.6f}",
        "/",
        f"{primary['balanced_accuracy_delta_25d_minus_3d']:.6f}",
    )
    print(
        "Primary AUROC 2.5D/3D/delta   :",
        f"{primary['auroc_25d']:.6f}",
        "/",
        f"{primary['auroc_3d']:.6f}",
        "/",
        f"{primary['auroc_delta_25d_minus_3d']:.6f}",
    )
    print(
        "Primary AUPRC 2.5D/3D/delta   :",
        f"{primary['auprc_25d']:.6f}",
        "/",
        f"{primary['auprc_3d']:.6f}",
        "/",
        f"{primary['auprc_delta_25d_minus_3d']:.6f}",
    )
    print(
        "Macro-4 BAcc 2.5D/3D/delta    :",
        f"{macro4['balanced_accuracy_25d']:.6f}",
        "/",
        f"{macro4['balanced_accuracy_3d']:.6f}",
        "/",
        f"{macro4['balanced_accuracy_delta_25d_minus_3d']:.6f}",
    )
    print(
        "Macro-4 AUROC 2.5D/3D/delta   :",
        f"{macro4['auroc_25d']:.6f}",
        "/",
        f"{macro4['auroc_3d']:.6f}",
        "/",
        f"{macro4['auroc_delta_25d_minus_3d']:.6f}",
    )
    print(
        "Macro-4 AUPRC 2.5D/3D/delta   :",
        f"{macro4['auprc_25d']:.6f}",
        "/",
        f"{macro4['auprc_3d']:.6f}",
        "/",
        f"{macro4['auprc_delta_25d_minus_3d']:.6f}",
    )
    print("Case order identical           :", summary["pairing"]["case_order_identical"])
    print("Labels/masks identical         :", True)
    print("Model inference run            :", False)
    print("Threshold search on Test       :", False)
    print("Predictions/labels changed     :", False, "/", False)
    print("Training / report / MPS        :", False, "/", False, "/", False)
    print("Comparison lock SHA256         :", summary["comparison_lock_sha256"])
    print("Comparison root                :", summary["comparison_root"])
    print("=" * 132)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.run:
        parser.error("--run is required unless --self-test is used.")

    summary = run_comparison()
    print_summary(summary)


if __name__ == "__main__":
    main()
