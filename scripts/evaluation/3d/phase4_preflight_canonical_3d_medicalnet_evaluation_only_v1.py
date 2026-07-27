#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Canonical 3D MedicalNet Evaluation-only Preflight v1.

This is a CPU-only integrity and contract audit for the already locked raw
Test predictions produced by the canonical MedicalNet 3D model.

It verifies:
- the canonical 3D release and checkpoint identity;
- the immutable raw-prediction lock and all 610 registered files;
- all 301 per-case NPZ and JSON prediction artifacts;
- aggregate logits, probabilities and attention arrays;
- exact case order and exact 17-target order;
- four Validation-locked decision thresholds.

It does not read Test labels, calculate Test metrics, instantiate the model,
run inference, search thresholds, train, use reports, or use MPS.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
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
# Immutable project contract
# =============================================================================

ROOT = project_root()
PHASE4 = ROOT / "phaze4"
MODELING_ROOT = PHASE4 / "05_modeling_17active_v2"
SUBVOLUME_ROOT = MODELING_ROOT / "09_modeling_3d_subvolume_5x16_v1"

RELEASES_ROOT = SUBVOLUME_ROOT / "07_releases"
CANONICAL_RELEASE = (
    RELEASES_ROOT / "medicalnet_3d_5x16_17active_v1_canonical"
)
CANONICAL_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_3D_MEDICALNET_5X16_17ACTIVE.json"
)
CANONICAL_LOCK = CANONICAL_RELEASE / "LOCK_MANIFEST.json"
CANONICAL_MODEL_CARD = CANONICAL_RELEASE / "CANONICAL_3D_MODEL_CARD.json"
CHECKPOINT_TARGET_COMPARISON = (
    CANONICAL_RELEASE
    / "comparison"
    / "checkpoint_target_comparison_v1_1.csv"
)

EVALUATION_ROOT = SUBVOLUME_ROOT / "08_test_evaluation"
RAW_ROOT = (
    EVALUATION_ROOT / "medicalnet_3d_5x16_17active_test_v1_2"
)
RAW_LOCK = RAW_ROOT / "RAW_PREDICTIONS_LOCK_MANIFEST.json"
RAW_SUMMARY = RAW_ROOT / "inference_summary_v1_2.json"
RAW_RUN_PLAN = RAW_ROOT / "inference_only_run_plan_v1_2.json"
RAW_CASE_ORDER = RAW_ROOT / "test_prediction_case_order_v1_2.csv"
RAW_PREDICTIONS_CSV = RAW_ROOT / "test_predictions_17_v1_2.csv"
RAW_LOGITS = RAW_ROOT / "test_logits_17_v1_2.npy"
RAW_PROBABILITIES = RAW_ROOT / "test_probabilities_17_v1_2.npy"
RAW_ATTENTION = RAW_ROOT / "test_chunk_attention_17_v1_2.npy"
RAW_POINTER = (
    EVALUATION_ROOT
    / "CURRENT_LOCKED_CANONICAL_3D_MEDICALNET_"
      "RAW_TEST_PREDICTIONS_17ACTIVE_V1_2.json"
)

PREFLIGHT_ROOT = (
    EVALUATION_ROOT
    / "canonical_3d_medicalnet_evaluation_only_preflight_v1"
)
PREFLIGHT_SUMMARY = PREFLIGHT_ROOT / "preflight_summary_v1.json"
EVALUATION_CONTRACT = PREFLIGHT_ROOT / "evaluation_only_contract_v1.json"
VERIFIED_THRESHOLDS = PREFLIGHT_ROOT / "validation_thresholds_v1.csv"
VERIFIED_CASE_ORDER = PREFLIGHT_ROOT / "verified_prediction_case_order_v1.csv"
VERIFIED_TARGET_ORDER = PREFLIGHT_ROOT / "verified_target_order_v1.csv"
SOURCE_SNAPSHOT = (
    PREFLIGHT_ROOT
    / "source"
    / "phase4_preflight_canonical_3d_medicalnet_"
      "evaluation_only_v1.py"
)
PREFLIGHT_LOCK = PREFLIGHT_ROOT / "PREFLIGHT_LOCK_MANIFEST.json"
PREFLIGHT_POINTER = (
    EVALUATION_ROOT
    / "CURRENT_PASSED_CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT.json"
)

VERSION = (
    "phase4_canonical_3d_medicalnet_"
    "evaluation_only_preflight_v1"
)

EXPECTED_CANONICAL_LOCK_SHA256 = (
    "981174b50abd42b8980436478f96d5ea667c01f2a98169b84f0b9c5ab5772f23"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "95f1eb2de872ece892fa6accec1b8c72cd4fd7d4e0d6a1569f09ebc40762d982"
)
EXPECTED_RAW_LOCK_SHA256 = (
    "5dedb19a1891fd9aee41aa1817b21b060b8e50668740a7e3dc396fb661d5416a"
)
EXPECTED_SELECTED_EPOCH = 18
EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17
EXPECTED_RAW_LOCKED_FILES = 610
EXPECTED_CHUNK_RANGES = [
    [0, 16],
    [12, 28],
    [24, 40],
    [36, 52],
    [48, 64],
]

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

THRESHOLD_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

TOLERANCE = 2.0e-6
ATTENTION_TOLERANCE = 2.0e-5


# =============================================================================
# Utilities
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
        raise RuntimeError(f"CSV header is missing: {path}")

    return headers, rows


def finite_float(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid number for {label}: {value!r}") from error

    if not math.isfinite(result):
        raise RuntimeError(f"Non-finite number for {label}: {result}")

    return result


def integer_value(value: Any, label: str) -> int:
    numeric = finite_float(value, label)
    integer = int(numeric)

    if abs(numeric - integer) > 1.0e-12:
        raise RuntimeError(f"Non-integer value for {label}: {value!r}")

    return integer


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)

    try:
        temporary.write_text(
            json.dumps(
                value,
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

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)

    try:
        with temporary.open("w", encoding="utf-8", newline="") as file_object:
            writer = csv.DictWriter(
                file_object,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def make_read_only(root: Path) -> None:
    for path in sorted(
        root.rglob("*"),
        key=lambda value: len(value.parts),
        reverse=True,
    ):
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            continue

        if path.is_file():
            path.chmod(mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
        elif path.is_dir():
            path.chmod(
                (mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                & ~stat.S_IWUSR
                & ~stat.S_IWGRP
                & ~stat.S_IWOTH
            )

    mode = root.stat().st_mode
    root.chmod(
        (mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        & ~stat.S_IWUSR
        & ~stat.S_IWGRP
        & ~stat.S_IWOTH
    )


def verify_registry(
    root: Path,
    lock: dict[str, Any],
    expected_count: int,
) -> list[dict[str, Any]]:
    records = lock.get("files")

    if not isinstance(records, list):
        raise RuntimeError(f"Lock file registry is missing: {root}")

    if len(records) != expected_count:
        raise RuntimeError(
            f"Locked-file count changed: {len(records)} != {expected_count}"
        )

    relative_paths: list[str] = []
    normalized_records: list[dict[str, Any]] = []

    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("Invalid registry record.")

        relative_path = record.get("relative_path")
        expected_sha = record.get("sha256")
        expected_bytes = record.get("bytes")

        if (
            not isinstance(relative_path, str)
            or not isinstance(expected_sha, str)
        ):
            raise RuntimeError(f"Invalid registry record: {record}")

        path = root / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size

        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Locked-file SHA256 mismatch: {relative_path}"
            )

        if (
            expected_bytes is not None
            and int(expected_bytes) != actual_bytes
        ):
            raise RuntimeError(
                f"Locked-file byte count mismatch: {relative_path}"
            )

        relative_paths.append(relative_path)
        normalized_records.append(
            {
                "relative_path": relative_path,
                "sha256": actual_sha,
                "bytes": actual_bytes,
            }
        )

    if len(relative_paths) != len(set(relative_paths)):
        raise RuntimeError("Duplicate relative path in lock registry.")

    registered = set(relative_paths)
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path.name != "RAW_PREDICTIONS_LOCK_MANIFEST.json"
    }

    if registered != actual:
        missing = sorted(registered - actual)
        unregistered = sorted(actual - registered)
        raise RuntimeError(
            "Raw-prediction registry differs from filesystem. "
            f"Missing={missing[:5]}; unregistered={unregistered[:5]}"
        )

    return normalized_records


def verify_simple_release_lock(
    root: Path,
    lock_path: Path,
) -> dict[str, Any]:
    lock = read_json(lock_path)
    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError("Canonical release registry is missing.")

    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("Invalid canonical release record.")

        relative_path = record.get("relative_path")
        expected_sha = record.get("sha256")

        if (
            not isinstance(relative_path, str)
            or not isinstance(expected_sha, str)
        ):
            raise RuntimeError("Invalid canonical release record.")

        path = root / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != expected_sha:
            raise RuntimeError(
                f"Canonical release file changed: {relative_path}"
            )

    return lock


def sigmoid(values: np.ndarray) -> np.ndarray:
    values64 = values.astype(np.float64, copy=False)
    output = np.empty_like(values64)

    positive = values64 >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-values64[positive]))

    negative_values = values64[~positive]
    exponential = np.exp(negative_values)
    output[~positive] = exponential / (1.0 + exponential)

    return output.astype(np.float32)


# =============================================================================
# Immutable source verification
# =============================================================================

def verify_canonical_contract() -> dict[str, Any]:
    if sha256_file(CANONICAL_LOCK) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Canonical 3D lock SHA256 changed.")

    release_lock = verify_simple_release_lock(
        CANONICAL_RELEASE,
        CANONICAL_LOCK,
    )

    if release_lock.get("selected_epoch") != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError("Canonical selected epoch changed.")

    if (
        release_lock.get("selected_checkpoint_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise RuntimeError("Canonical selected checkpoint changed.")

    pointer = read_json(CANONICAL_POINTER)

    if pointer.get("status") != "CANONICAL":
        raise RuntimeError("Canonical 3D pointer status changed.")

    if (
        pointer.get("lock_manifest_sha256")
        != EXPECTED_CANONICAL_LOCK_SHA256
    ):
        raise RuntimeError("Canonical 3D pointer lock reference changed.")

    model_card = read_json(CANONICAL_MODEL_CARD)
    selection = model_card.get("selection")
    architecture = model_card.get("architecture")
    input_contract = model_card.get("input")

    if not isinstance(selection, dict):
        raise RuntimeError("Canonical model selection contract is missing.")

    if not isinstance(architecture, dict):
        raise RuntimeError("Canonical architecture contract is missing.")

    if not isinstance(input_contract, dict):
        raise RuntimeError("Canonical input contract is missing.")

    if selection.get("selected_epoch") != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError("Model-card selected epoch changed.")

    if (
        selection.get("checkpoint_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise RuntimeError("Model-card checkpoint SHA256 changed.")

    if architecture.get("outputs") != EXPECTED_OUTPUTS:
        raise RuntimeError("Canonical output count changed.")

    if (
        input_contract.get("subvolume_ranges")
        != EXPECTED_CHUNK_RANGES
    ):
        raise RuntimeError("Canonical 5x16 geometry changed.")

    return {
        "canonical_release": str(CANONICAL_RELEASE),
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "selected_epoch": EXPECTED_SELECTED_EPOCH,
        "outputs": EXPECTED_OUTPUTS,
        "chunk_ranges": EXPECTED_CHUNK_RANGES,
    }


def verify_raw_lock() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    actual_raw_lock_sha = sha256_file(RAW_LOCK)

    if actual_raw_lock_sha != EXPECTED_RAW_LOCK_SHA256:
        raise RuntimeError(
            "Canonical 3D raw-prediction lock SHA256 changed."
        )

    lock = read_json(RAW_LOCK)

    expected = {
        "status": (
            "LOCKED_CANONICAL_3D_MEDICALNET_"
            "RAW_TEST_PREDICTIONS_V1"
        ),
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "selected_epoch": EXPECTED_SELECTED_EPOCH,
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "chunk_ranges": EXPECTED_CHUNK_RANGES,
        "test_labels_read": False,
        "threshold_search_on_test": False,
        "training_run": False,
        "model_parameters_changed": False,
    }

    for key, value in expected.items():
        if lock.get(key) != value:
            raise RuntimeError(
                f"Raw-prediction lock contract changed: {key}"
            )

    records = verify_registry(
        RAW_ROOT,
        lock,
        EXPECTED_RAW_LOCKED_FILES,
    )

    pointer = read_json(RAW_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError("Raw-prediction pointer status changed.")

    if (
        pointer.get("raw_predictions_lock_sha256")
        != EXPECTED_RAW_LOCK_SHA256
    ):
        raise RuntimeError("Raw-prediction pointer SHA256 changed.")

    if (
        pointer.get("canonical_lock_sha256")
        != EXPECTED_CANONICAL_LOCK_SHA256
    ):
        raise RuntimeError(
            "Raw-prediction pointer canonical reference changed."
        )

    summary = read_json(RAW_SUMMARY)

    if (
        summary.get("status")
        != "RAW_PREDICTIONS_LOCKED_AWAITING_LABEL_EVALUATION"
    ):
        raise RuntimeError("Raw inference summary status changed.")

    if summary.get("test_cases") != EXPECTED_CASES:
        raise RuntimeError("Raw inference Test-case count changed.")

    if summary.get("outputs_per_case") != EXPECTED_OUTPUTS:
        raise RuntimeError("Raw inference output count changed.")

    if summary.get("target_order") != TARGET_ORDER:
        raise RuntimeError("Raw inference target order changed.")

    forbidden_true_flags = [
        "test_labels_read",
        "test_labels_used_for_tuning",
        "threshold_search_on_test",
        "thresholds_changed",
        "thresholds_used_for_raw_inference",
        "model_parameters_changed",
        "training_run",
        "report_text_used",
    ]

    for key in forbidden_true_flags:
        if summary.get(key) is not False:
            raise RuntimeError(
                f"Raw inference separation contract changed: {key}"
            )

    run_plan = read_json(RAW_RUN_PLAN)

    if run_plan.get("test_case_order") is None:
        raise RuntimeError("Raw inference run-plan case order is missing.")

    return (
        {
            "raw_root": str(RAW_ROOT),
            "raw_lock_sha256": actual_raw_lock_sha,
            "raw_locked_files": len(records),
            "summary": summary,
            "run_plan": run_plan,
        },
        records,
    )


# =============================================================================
# Prediction-level verification
# =============================================================================

def verify_aggregate_arrays() -> dict[str, np.ndarray]:
    logits = np.load(RAW_LOGITS, allow_pickle=False)
    probabilities = np.load(RAW_PROBABILITIES, allow_pickle=False)
    attention = np.load(RAW_ATTENTION, allow_pickle=False)

    if logits.shape != (EXPECTED_CASES, EXPECTED_OUTPUTS):
        raise RuntimeError(f"Aggregate logits shape changed: {logits.shape}")

    if probabilities.shape != (EXPECTED_CASES, EXPECTED_OUTPUTS):
        raise RuntimeError(
            f"Aggregate probabilities shape changed: {probabilities.shape}"
        )

    if attention.shape != (EXPECTED_CASES, 5, EXPECTED_OUTPUTS):
        raise RuntimeError(
            f"Aggregate attention shape changed: {attention.shape}"
        )

    if logits.dtype != np.float32:
        raise RuntimeError(f"Aggregate logits dtype changed: {logits.dtype}")

    if probabilities.dtype != np.float32:
        raise RuntimeError(
            f"Aggregate probabilities dtype changed: {probabilities.dtype}"
        )

    if attention.dtype != np.float32:
        raise RuntimeError(
            f"Aggregate attention dtype changed: {attention.dtype}"
        )

    for name, values in [
        ("logits", logits),
        ("probabilities", probabilities),
        ("attention", attention),
    ]:
        if not np.isfinite(values).all():
            raise RuntimeError(
                f"Aggregate {name} contains non-finite values."
            )

    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise RuntimeError("Aggregate probabilities are outside [0,1].")

    expected_probabilities = sigmoid(logits)
    maximum_probability_difference = float(
        np.max(np.abs(expected_probabilities - probabilities))
    )

    if maximum_probability_difference > TOLERANCE:
        raise RuntimeError(
            "Aggregate probability/logit parity failed: "
            f"{maximum_probability_difference}"
        )

    if np.any(attention < -ATTENTION_TOLERANCE):
        raise RuntimeError("Aggregate attention contains negative values.")

    attention_sums = attention.sum(axis=1)
    maximum_attention_sum_difference = float(
        np.max(np.abs(attention_sums - 1.0))
    )

    if maximum_attention_sum_difference > ATTENTION_TOLERANCE:
        raise RuntimeError(
            "Aggregate attention normalization failed: "
            f"{maximum_attention_sum_difference}"
        )

    return {
        "logits": logits,
        "probabilities": probabilities,
        "attention": attention,
        "maximum_probability_difference": np.asarray(
            maximum_probability_difference,
            dtype=np.float64,
        ),
        "maximum_attention_sum_difference": np.asarray(
            maximum_attention_sum_difference,
            dtype=np.float64,
        ),
    }


def verify_case_order_and_prediction_csv(
    arrays: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    order_headers, order_rows = read_csv(RAW_CASE_ORDER)
    prediction_headers, prediction_rows = read_csv(RAW_PREDICTIONS_CSV)

    if len(order_rows) != EXPECTED_CASES:
        raise RuntimeError(
            f"Case-order row count changed: {len(order_rows)}"
        )

    if len(prediction_rows) != EXPECTED_CASES:
        raise RuntimeError(
            f"Prediction CSV row count changed: {len(prediction_rows)}"
        )

    expected_prediction_headers = [
        "order_index",
        "case_key",
        "split",
    ]

    for target in TARGET_ORDER:
        expected_prediction_headers.extend(
            [
                f"logit__{target}",
                f"probability__{target}",
            ]
        )

    if prediction_headers != expected_prediction_headers:
        raise RuntimeError("Prediction CSV schema or target order changed.")

    case_keys: list[str] = []
    output_rows: list[dict[str, Any]] = []

    for index, (order_row, prediction_row) in enumerate(
        zip(order_rows, prediction_rows)
    ):
        order_index = integer_value(
            order_row.get("order_index"),
            f"case-order row {index}",
        )
        prediction_index = integer_value(
            prediction_row.get("order_index"),
            f"prediction row {index}",
        )

        if order_index != index or prediction_index != index:
            raise RuntimeError(
                f"Prediction order index changed at row {index}."
            )

        case_key = order_row.get("case_key")

        if (
            not isinstance(case_key, str)
            or not case_key.startswith("CASE_")
        ):
            raise RuntimeError(f"Invalid case key at row {index}: {case_key}")

        if prediction_row.get("case_key") != case_key:
            raise RuntimeError(
                f"Prediction/case-order key mismatch at row {index}."
            )

        if (
            order_row.get("source_shape") != "64x256x256"
            or order_row.get("source_dtype") != "int16"
        ):
            raise RuntimeError(
                f"Canonical 3D source contract changed: {case_key}"
            )

        if prediction_row.get("split") != "test":
            raise RuntimeError(f"Prediction split changed: {case_key}")

        for target_index, target in enumerate(TARGET_ORDER):
            csv_logit = finite_float(
                prediction_row[f"logit__{target}"],
                f"{case_key} {target} logit",
            )
            csv_probability = finite_float(
                prediction_row[f"probability__{target}"],
                f"{case_key} {target} probability",
            )

            if (
                abs(csv_logit - float(arrays["logits"][index, target_index]))
                > TOLERANCE
            ):
                raise RuntimeError(
                    f"Prediction CSV/logit-array mismatch: "
                    f"{case_key} {target}"
                )

            if (
                abs(
                    csv_probability
                    - float(arrays["probabilities"][index, target_index])
                )
                > TOLERANCE
            ):
                raise RuntimeError(
                    f"Prediction CSV/probability-array mismatch: "
                    f"{case_key} {target}"
                )

        case_keys.append(case_key)
        output_rows.append(
            {
                "order_index": index,
                "case_key": case_key,
                "split": "test",
                "prediction_npz_relative_path": (
                    order_row["prediction_npz_relative_path"]
                ),
                "metadata_json_relative_path": (
                    order_row["metadata_json_relative_path"]
                ),
                "prediction_npz_sha256": (
                    order_row["prediction_npz_sha256"]
                ),
                "source_hu_npz_path": order_row["source_hu_npz_path"],
                "source_container": order_row["source_container"],
                "source_resolution_method": (
                    order_row["source_resolution_method"]
                ),
                "source_shape": order_row["source_shape"],
                "source_dtype": order_row["source_dtype"],
            }
        )

    if len(case_keys) != len(set(case_keys)):
        raise RuntimeError("Duplicate Test case key in raw predictions.")

    run_plan_order = read_json(RAW_RUN_PLAN).get("test_case_order")

    if run_plan_order != case_keys:
        raise RuntimeError(
            "Raw run-plan case order differs from aggregate prediction order."
        )

    return output_rows


def verify_per_case_artifacts(
    case_rows: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    expected_starts = np.asarray([0, 12, 24, 36, 48], dtype=np.int16)
    expected_ends = np.asarray([16, 28, 40, 52, 64], dtype=np.int16)

    maximum_logit_difference = 0.0
    maximum_probability_difference = 0.0
    maximum_attention_difference = 0.0

    for index, row in enumerate(case_rows):
        case_key = row["case_key"]
        npz_path = RAW_ROOT / row["prediction_npz_relative_path"]
        metadata_path = RAW_ROOT / row["metadata_json_relative_path"]

        if sha256_file(npz_path) != row["prediction_npz_sha256"]:
            raise RuntimeError(
                f"Case NPZ SHA256 differs from order manifest: {case_key}"
            )

        metadata = read_json(metadata_path)

        expected_metadata = {
            "status": "COMPLETE_CANONICAL_3D_RAW_PREDICTION_V1_2",
            "case_key": case_key,
            "order_index": index,
            "split": "test",
            "source_shape": [64, 256, 256],
            "source_dtype": "int16",
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "selected_epoch": EXPECTED_SELECTED_EPOCH,
            "target_order": TARGET_ORDER,
            "chunk_ranges": EXPECTED_CHUNK_RANGES,
            "logits_shape": [17],
            "probabilities_shape": [17],
            "attention_shape": [5, 17],
            "npz_sha256": row["prediction_npz_sha256"],
            "test_labels_read": False,
            "test_labels_used_for_tuning": False,
            "threshold_search_on_test": False,
            "thresholds_used_for_raw_inference": False,
            "report_text_used": False,
            "training_run": False,
            "model_parameters_changed": False,
        }

        for key, value in expected_metadata.items():
            if metadata.get(key) != value:
                raise RuntimeError(
                    f"Case metadata contract changed: {case_key} {key}"
                )

        with np.load(npz_path, allow_pickle=False) as archive:
            expected_arrays = {
                "logits",
                "probabilities",
                "attention_weights",
                "chunk_starts",
                "chunk_ends",
            }

            if set(archive.files) != expected_arrays:
                raise RuntimeError(
                    f"Case NPZ schema changed: {case_key} {archive.files}"
                )

            case_logits = np.asarray(archive["logits"])
            case_probabilities = np.asarray(archive["probabilities"])
            case_attention = np.asarray(archive["attention_weights"])
            chunk_starts = np.asarray(archive["chunk_starts"])
            chunk_ends = np.asarray(archive["chunk_ends"])

        if (
            case_logits.shape != (17,)
            or case_probabilities.shape != (17,)
            or case_attention.shape != (5, 17)
        ):
            raise RuntimeError(f"Case prediction shape changed: {case_key}")

        if (
            case_logits.dtype != np.float32
            or case_probabilities.dtype != np.float32
            or case_attention.dtype != np.float32
        ):
            raise RuntimeError(f"Case prediction dtype changed: {case_key}")

        if not np.array_equal(chunk_starts, expected_starts):
            raise RuntimeError(f"Case chunk starts changed: {case_key}")

        if not np.array_equal(chunk_ends, expected_ends):
            raise RuntimeError(f"Case chunk ends changed: {case_key}")

        if (
            not np.isfinite(case_logits).all()
            or not np.isfinite(case_probabilities).all()
            or not np.isfinite(case_attention).all()
        ):
            raise RuntimeError(
                f"Case prediction contains non-finite values: {case_key}"
            )

        logit_difference = float(
            np.max(np.abs(case_logits - arrays["logits"][index]))
        )
        probability_difference = float(
            np.max(
                np.abs(
                    case_probabilities
                    - arrays["probabilities"][index]
                )
            )
        )
        attention_difference = float(
            np.max(
                np.abs(
                    case_attention
                    - arrays["attention"][index]
                )
            )
        )

        maximum_logit_difference = max(
            maximum_logit_difference,
            logit_difference,
        )
        maximum_probability_difference = max(
            maximum_probability_difference,
            probability_difference,
        )
        maximum_attention_difference = max(
            maximum_attention_difference,
            attention_difference,
        )

        if logit_difference > TOLERANCE:
            raise RuntimeError(
                f"Per-case/aggregate logit mismatch: {case_key}"
            )

        if probability_difference > TOLERANCE:
            raise RuntimeError(
                f"Per-case/aggregate probability mismatch: {case_key}"
            )

        if attention_difference > TOLERANCE:
            raise RuntimeError(
                f"Per-case/aggregate attention mismatch: {case_key}"
            )

    return {
        "verified_case_npz": EXPECTED_CASES,
        "verified_case_metadata": EXPECTED_CASES,
        "maximum_per_case_aggregate_logit_difference": (
            maximum_logit_difference
        ),
        "maximum_per_case_aggregate_probability_difference": (
            maximum_probability_difference
        ),
        "maximum_per_case_aggregate_attention_difference": (
            maximum_attention_difference
        ),
    }


# =============================================================================
# Threshold verification
# =============================================================================

def verify_validation_thresholds() -> list[dict[str, Any]]:
    headers, rows = read_csv(CHECKPOINT_TARGET_COMPARISON)

    required_columns = {
        "target",
        "3d_medicalnet_bacc",
        "3d_medicalnet_auroc",
        "3d_medicalnet_threshold",
        "validation_support",
        "validation_positive",
        "validation_negative",
    }

    if not required_columns.issubset(set(headers)):
        raise RuntimeError(
            "Canonical threshold source schema changed: "
            f"{sorted(required_columns - set(headers))}"
        )

    by_target = {
        row["target"]: row
        for row in rows
    }

    if set(by_target) != set(THRESHOLD_TARGETS):
        raise RuntimeError(
            "Canonical threshold-target set changed: "
            f"{sorted(by_target)}"
        )

    output: list[dict[str, Any]] = []

    for order_index, target in enumerate(THRESHOLD_TARGETS):
        row = by_target[target]
        threshold = finite_float(
            row["3d_medicalnet_threshold"],
            f"{target} threshold",
        )
        balanced_accuracy = finite_float(
            row["3d_medicalnet_bacc"],
            f"{target} Validation BAcc",
        )
        auroc = finite_float(
            row["3d_medicalnet_auroc"],
            f"{target} Validation AUROC",
        )
        support = integer_value(
            row["validation_support"],
            f"{target} Validation support",
        )
        positive = integer_value(
            row["validation_positive"],
            f"{target} Validation positive",
        )
        negative = integer_value(
            row["validation_negative"],
            f"{target} Validation negative",
        )

        if not 0.0 <= threshold <= 1.0:
            raise RuntimeError(
                f"Validation threshold outside [0,1]: {target}"
            )

        if not 0.0 <= balanced_accuracy <= 1.0:
            raise RuntimeError(
                f"Validation Balanced Accuracy outside [0,1]: {target}"
            )

        if not 0.0 <= auroc <= 1.0:
            raise RuntimeError(
                f"Validation AUROC outside [0,1]: {target}"
            )

        if support != positive + negative:
            raise RuntimeError(
                f"Validation support mismatch: {target}"
            )

        if positive <= 0 or negative <= 0:
            raise RuntimeError(
                f"Threshold target lacks both Validation classes: {target}"
            )

        output.append(
            {
                "order_index": order_index,
                "target": target,
                "validation_threshold": threshold,
                "validation_balanced_accuracy": balanced_accuracy,
                "validation_auroc": auroc,
                "validation_support": support,
                "validation_positive": positive,
                "validation_negative": negative,
                "threshold_source": (
                    "canonical_3d_epoch18_validation_artifact"
                ),
                "test_labels_used": False,
                "threshold_search_on_test": False,
            }
        )

    return output


# =============================================================================
# Preflight output and lock
# =============================================================================

def verify_existing_preflight() -> dict[str, Any] | None:
    if not PREFLIGHT_ROOT.exists():
        return None

    if not PREFLIGHT_LOCK.is_file():
        raise RuntimeError(
            "Existing Evaluation preflight is incomplete; "
            f"do not overwrite it automatically: {PREFLIGHT_ROOT}"
        )

    lock = read_json(PREFLIGHT_LOCK)

    if (
        lock.get("status")
        != "PASSED_CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT_V1"
    ):
        raise RuntimeError("Existing Evaluation preflight status changed.")

    if (
        lock.get("raw_predictions_lock_sha256")
        != EXPECTED_RAW_LOCK_SHA256
    ):
        raise RuntimeError("Existing Evaluation preflight raw lock changed.")

    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError("Existing Evaluation preflight registry is missing.")

    for record in records:
        path = PREFLIGHT_ROOT / record["relative_path"]

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(
                f"Existing Evaluation preflight file changed: {path}"
            )

    return read_json(PREFLIGHT_SUMMARY)


def build_preflight(
    canonical: dict[str, Any],
    raw: dict[str, Any],
    raw_registry: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    case_rows: list[dict[str, Any]],
    case_audit: dict[str, Any],
    thresholds: list[dict[str, Any]],
) -> dict[str, Any]:
    existing = verify_existing_preflight()

    if existing is not None:
        pointer = read_json(PREFLIGHT_POINTER)

        if (
            pointer.get("preflight_lock_sha256")
            != sha256_file(PREFLIGHT_LOCK)
        ):
            raise RuntimeError(
                "Existing Evaluation preflight pointer changed."
            )

        return existing

    build_root = (
        PREFLIGHT_ROOT.parent
        / f".{PREFLIGHT_ROOT.name}.build_{os.getpid()}"
    )

    if build_root.exists():
        shutil.rmtree(build_root)

    build_root.mkdir(parents=True)

    try:
        summary_path = build_root / PREFLIGHT_SUMMARY.name
        contract_path = build_root / EVALUATION_CONTRACT.name
        thresholds_path = build_root / VERIFIED_THRESHOLDS.name
        case_order_path = build_root / VERIFIED_CASE_ORDER.name
        target_order_path = build_root / VERIFIED_TARGET_ORDER.name
        source_snapshot_path = (
            build_root
            / "source"
            / SOURCE_SNAPSHOT.name
        )

        source_snapshot_path.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).resolve(), source_snapshot_path)

        atomic_csv(thresholds_path, thresholds)
        atomic_csv(case_order_path, case_rows)

        target_rows = [
            {
                "order_index": index,
                "target": target,
                "output_active": True,
                "raw_prediction_column_logit": f"logit__{target}",
                "raw_prediction_column_probability": (
                    f"probability__{target}"
                ),
                "validation_threshold_available": (
                    target in THRESHOLD_TARGETS
                ),
            }
            for index, target in enumerate(TARGET_ORDER)
        ]
        atomic_csv(target_order_path, target_rows)

        contract = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": (
                "LOCKED_CANONICAL_3D_EVALUATION_ONLY_CONTRACT_V1"
            ),
            "canonical_release": canonical["canonical_release"],
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "selected_epoch": EXPECTED_SELECTED_EPOCH,
            "raw_predictions_root": raw["raw_root"],
            "raw_predictions_lock": str(RAW_LOCK),
            "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
            "raw_locked_files": EXPECTED_RAW_LOCKED_FILES,
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "target_order": TARGET_ORDER,
            "chunk_ranges": EXPECTED_CHUNK_RANGES,
            "thresholds": {
                row["target"]: row["validation_threshold"]
                for row in thresholds
            },
            "threshold_source": str(CHECKPOINT_TARGET_COMPARISON),
            "threshold_targets": THRESHOLD_TARGETS,
            "threshold_search_on_test_permitted": False,
            "model_inference_during_evaluation_permitted": False,
            "raw_prediction_modification_permitted": False,
            "checkpoint_or_model_selection_permitted": False,
            "test_labels_first_read_stage": "evaluation_only_after_preflight",
            "test_labels_read_during_preflight": False,
            "test_metrics_calculated_during_preflight": False,
            "report_text_read": False,
            "training_run": False,
            "mps_used": False,
        }
        atomic_json(contract_path, contract)

        summary = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": (
                "PASSED_AWAITING_CANONICAL_3D_LABEL_EVALUATION"
            ),
            "passed": True,
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "selected_epoch": EXPECTED_SELECTED_EPOCH,
            "raw_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
            "raw_locked_files_verified": len(raw_registry),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "target_order_verified": True,
            "case_order_verified": True,
            "aggregate_logits_shape": list(arrays["logits"].shape),
            "aggregate_probabilities_shape": list(
                arrays["probabilities"].shape
            ),
            "aggregate_attention_shape": list(
                arrays["attention"].shape
            ),
            "per_case_npz_verified": (
                case_audit["verified_case_npz"]
            ),
            "per_case_metadata_verified": (
                case_audit["verified_case_metadata"]
            ),
            "maximum_probability_logit_difference": float(
                arrays["maximum_probability_difference"]
            ),
            "maximum_attention_sum_difference": float(
                arrays["maximum_attention_sum_difference"]
            ),
            **case_audit,
            "validation_thresholds_verified": len(thresholds),
            "threshold_targets": THRESHOLD_TARGETS,
            "test_labels_parsed": False,
            "test_metrics_calculated": False,
            "model_instantiated": False,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "thresholds_changed": False,
            "raw_predictions_changed": False,
            "checkpoint_changed": False,
            "training_run": False,
            "report_text_read": False,
            "mps_used": False,
            "next_action": (
                "BUILD_CANONICAL_3D_EVALUATION_ONLY_RUNNER_V1"
            ),
        }
        atomic_json(summary_path, summary)

        generated_files = sorted(
            path
            for path in build_root.rglob("*")
            if path.is_file()
        )

        records = [
            {
                "relative_path": str(path.relative_to(build_root)),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in generated_files
        ]

        lock = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": (
                "PASSED_CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT_V1"
            ),
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "threshold_targets": THRESHOLD_TARGETS,
            "files": records,
            "test_labels_read": False,
            "test_metrics_calculated": False,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "training_run": False,
            "mps_used": False,
        }
        lock_path = build_root / PREFLIGHT_LOCK.name
        atomic_json(lock_path, lock)

        os.replace(build_root, PREFLIGHT_ROOT)
        make_read_only(PREFLIGHT_ROOT)

        preflight_lock_sha = sha256_file(PREFLIGHT_LOCK)

        pointer = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": "PASSED",
            "preflight_root": str(PREFLIGHT_ROOT),
            "preflight_lock": str(PREFLIGHT_LOCK),
            "preflight_lock_sha256": preflight_lock_sha,
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "test_labels_read": False,
            "next_action": (
                "CANONICAL_3D_EVALUATION_ONLY_RUNNER_V1"
            ),
        }
        atomic_json(PREFLIGHT_POINTER, pointer)

        final_summary = read_json(PREFLIGHT_SUMMARY)
        final_summary["preflight_lock_sha256"] = preflight_lock_sha
        final_summary["preflight_root"] = str(PREFLIGHT_ROOT)

        return final_summary

    finally:
        if build_root.exists():
            shutil.rmtree(build_root)


# =============================================================================
# Main
# =============================================================================

def run() -> dict[str, Any]:
    canonical = verify_canonical_contract()
    raw, raw_registry = verify_raw_lock()
    arrays = verify_aggregate_arrays()
    case_rows = verify_case_order_and_prediction_csv(arrays)
    case_audit = verify_per_case_artifacts(case_rows, arrays)
    thresholds = verify_validation_thresholds()

    summary = build_preflight(
        canonical=canonical,
        raw=raw,
        raw_registry=raw_registry,
        arrays=arrays,
        case_rows=case_rows,
        case_audit=case_audit,
        thresholds=thresholds,
    )

    print("=" * 124)
    print(
        "PHASE 4 — CANONICAL 3D MEDICALNET "
        "EVALUATION-ONLY PREFLIGHT v1"
    )
    print("=" * 124)
    print("Status                    :", summary["status"])
    print(
        "Raw locked files verified:",
        summary["raw_locked_files_verified"],
        "/",
        EXPECTED_RAW_LOCKED_FILES,
    )
    print(
        "Test cases / outputs      :",
        summary["test_cases"],
        "/",
        summary["outputs"],
    )
    print(
        "Per-case NPZ / metadata   :",
        summary["per_case_npz_verified"],
        "/",
        summary["per_case_metadata_verified"],
    )
    print(
        "Aggregate logits shape    :",
        summary["aggregate_logits_shape"],
    )
    print(
        "Aggregate probabilities   :",
        summary["aggregate_probabilities_shape"],
    )
    print(
        "Aggregate attention       :",
        summary["aggregate_attention_shape"],
    )
    print(
        "Validation thresholds     :",
        summary["validation_thresholds_verified"],
    )
    print("Test labels parsed        :", summary["test_labels_parsed"])
    print("Test metrics calculated   :", summary["test_metrics_calculated"])
    print("Model inference run       :", summary["model_inference_run"])
    print("Threshold search on Test  :", summary["threshold_search_on_test"])
    print("Raw predictions changed   :", summary["raw_predictions_changed"])
    print("Training / MPS            :", summary["training_run"], "/", summary["mps_used"])
    print("Preflight lock SHA256     :", summary["preflight_lock_sha256"])
    print("Next action               :", summary["next_action"])
    print("=" * 124)

    return summary


def self_test() -> None:
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)

        logits = np.linspace(
            -3.0,
            3.0,
            51,
            dtype=np.float32,
        ).reshape(3, 17)
        probabilities = sigmoid(logits)

        attention = np.full(
            (3, 5, 17),
            0.2,
            dtype=np.float32,
        )

        if logits.shape != (3, 17):
            raise RuntimeError("Synthetic logits shape self-test failed.")

        maximum_probability_difference = float(
            np.max(np.abs(sigmoid(logits) - probabilities))
        )

        if maximum_probability_difference > TOLERANCE:
            raise RuntimeError(
                "Synthetic sigmoid parity self-test failed."
            )

        attention_difference = float(
            np.max(np.abs(attention.sum(axis=1) - 1.0))
        )

        if attention_difference > ATTENTION_TOLERANCE:
            raise RuntimeError(
                "Synthetic attention normalization self-test failed."
            )

        registry_root = root / "registry"
        registry_root.mkdir()

        first = registry_root / "first.txt"
        second = registry_root / "second.npy"

        first.write_text("locked\n", encoding="utf-8")
        with second.open("wb") as file_object:
            np.save(
                file_object,
                np.asarray([1.0, 2.0], dtype=np.float32),
                allow_pickle=False,
            )

        lock = {
            "files": [
                {
                    "relative_path": "first.txt",
                    "sha256": sha256_file(first),
                    "bytes": first.stat().st_size,
                },
                {
                    "relative_path": "second.npy",
                    "sha256": sha256_file(second),
                    "bytes": second.stat().st_size,
                },
            ]
        }

        records = verify_registry(
            registry_root,
            lock,
            expected_count=2,
        )

        if len(records) != 2:
            raise RuntimeError("Synthetic registry self-test failed.")

        threshold_rows = [
            {
                "target": target,
                "threshold": 0.5,
            }
            for target in THRESHOLD_TARGETS
        ]

        if [row["target"] for row in threshold_rows] != THRESHOLD_TARGETS:
            raise RuntimeError(
                "Threshold target-order self-test failed."
            )

    print(
        "CANONICAL_3D_MEDICALNET_"
        "EVALUATION_ONLY_PREFLIGHT_V1_SELF_TEST_PASSED"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        run()


if __name__ == "__main__":
    main()
