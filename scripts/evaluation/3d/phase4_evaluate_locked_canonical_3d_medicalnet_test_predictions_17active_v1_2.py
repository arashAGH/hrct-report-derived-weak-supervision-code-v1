#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Canonical 3D MedicalNet Evaluation-only Runner v1.2.

The canonical MedicalNet 3D raw Test predictions were generated and locked
before Test supervision was read. This CPU-only stage now:

- verifies the canonical model, raw-prediction and Evaluation-preflight locks;
- re-verifies the immutable raw prediction arrays and exact case/target order;
- reads the fixed Test supervision for the first time;
- excludes not-mentioned/unlabeled cases target-by-target;
- applies only the four Validation-locked thresholds;
- computes confirmatory and exploratory 17-target metrics;
- computes deterministic stratified-bootstrap 95% confidence intervals for
  the four threshold-eligible targets;
- locks all final Evaluation outputs and creates a final pointer.

It never instantiates or runs the model, never searches Test thresholds, never
changes raw predictions, checkpoint or model parameters, never trains, never
reads report text, and never uses MPS.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True


# =============================================================================
# Immutable project paths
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

EVALUATION_ROOT = SUBVOLUME_ROOT / "08_test_evaluation"
RAW_ROOT = (
    EVALUATION_ROOT / "medicalnet_3d_5x16_17active_test_v1_2"
)
RAW_LOCK = RAW_ROOT / "RAW_PREDICTIONS_LOCK_MANIFEST.json"
RAW_SUMMARY = RAW_ROOT / "inference_summary_v1_2.json"
RAW_RUN_PLAN = RAW_ROOT / "inference_only_run_plan_v1_2.json"
RAW_CASE_ORDER = RAW_ROOT / "test_prediction_case_order_v1_2.csv"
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
PREFLIGHT_CONTRACT = PREFLIGHT_ROOT / "evaluation_only_contract_v1.json"
PREFLIGHT_THRESHOLDS = PREFLIGHT_ROOT / "validation_thresholds_v1.csv"
PREFLIGHT_CASE_ORDER = PREFLIGHT_ROOT / "verified_prediction_case_order_v1.csv"
PREFLIGHT_TARGET_ORDER = PREFLIGHT_ROOT / "verified_target_order_v1.csv"
PREFLIGHT_LOCK = PREFLIGHT_ROOT / "PREFLIGHT_LOCK_MANIFEST.json"
PREFLIGHT_POINTER = (
    EVALUATION_ROOT
    / "CURRENT_PASSED_CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT.json"
)

# Shared canonical supervision source. It is model-independent: the same fixed
# 1,992-case manifest and 17-target supervision policy were used by 2.5D and 3D.
SUPERVISION_RELEASE = (
    MODELING_ROOT
    / "07_releases"
    / "corrected_25d_hu_only_17active_v1_canonical"
)
SUPERVISION_RELEASE_LOCK = SUPERVISION_RELEASE / "LOCK_MANIFEST.json"
SUPERVISION_PROTOCOL = (
    SUPERVISION_RELEASE
    / "dependencies"
    / "canonical_corrected_25d_paired_protocol"
)
SUPERVISION_LOADER = (
    SUPERVISION_PROTOCOL
    / "reference_code"
    / "phase4_smoke_hu_mask_6ch_loader_v3.py"
)
CASE_MANIFEST = (
    SUPERVISION_PROTOCOL
    / "dependencies"
    / "fixed_25d_data"
    / "phase4_25d_case_manifest_17_v1.jsonl"
)
POLICY_CSV = (
    SUPERVISION_RELEASE
    / "dependencies"
    / "canonical_17_active_training_policy"
    / "policy"
    / "canonical_training_policy_17_active_v1.csv"
)

FINAL_ROOT = (
    EVALUATION_ROOT
    / "medicalnet_3d_5x16_17active_final_evaluation_v1_2"
)
FINAL_METRICS = FINAL_ROOT / "final_metrics_17_targets.csv"
PRIMARY_METRICS = FINAL_ROOT / "primary_target_metrics.json"
EXPLORATORY_SUMMARY = FINAL_ROOT / "exploratory_target_summary.csv"
CONFUSION_MATRICES = FINAL_ROOT / "confusion_matrices.csv"
BOOTSTRAP_CIS = FINAL_ROOT / "bootstrap_confidence_intervals.csv"
EVALUATION_SUMMARY = FINAL_ROOT / "evaluation_summary.json"
SUPERVISION_INVENTORY = FINAL_ROOT / "test_supervision_inventory.csv"
CASE_LEVEL_EVALUATION = FINAL_ROOT / "case_level_evaluation.csv"
EVALUATION_CONTRACT = FINAL_ROOT / "evaluation_contract.json"
SOURCE_COPY = FINAL_ROOT / "scripts" / Path(__file__).name
FINAL_CHECKSUMS = FINAL_ROOT / "final_evaluation_sha256.csv"
FINAL_LOCK = FINAL_ROOT / "FINAL_3D_TEST_EVALUATION_LOCK_MANIFEST_V1_2.json"
FINAL_POINTER = (
    EVALUATION_ROOT
    / "CURRENT_FINAL_CANONICAL_3D_MEDICALNET_TEST_EVALUATION_17ACTIVE_V1_2.json"
)


# =============================================================================
# Locked constants
# =============================================================================

VERSION = (
    "phase4_canonical_3d_medicalnet_17active_"
    "final_test_evaluation_only_v1_2"
)
FINAL_STATUS = "FINAL_CANONICAL_3D_MEDICALNET_TEST_EVALUATION_LOCKED_V1_2"

EXPECTED_CANONICAL_LOCK_SHA256 = (
    "981174b50abd42b8980436478f96d5ea667c01f2a98169b84f0b9c5ab5772f23"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "95f1eb2de872ece892fa6accec1b8c72cd4fd7d4e0d6a1569f09ebc40762d982"
)
EXPECTED_RAW_LOCK_SHA256 = (
    "5dedb19a1891fd9aee41aa1817b21b060b8e50668740a7e3dc396fb661d5416a"
)
EXPECTED_PREFLIGHT_LOCK_SHA256 = (
    "3069f9a1ea037996600c73f8b9f21f13538a3ebcb621c5d4d022978b97562911"
)
EXPECTED_SUPERVISION_RELEASE_LOCK_SHA256 = (
    "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
)
EXPECTED_CASE_MANIFEST_SHA256 = (
    "b5fc879b2abdb85720ab33a61842e0b2db24de67e3607c258bb35314a8b65480"
)
EXPECTED_SUPERVISION_LOADER_SHA256 = (
    "6cf392e45e35acf0d57f6cc2f9a40bd42af8084b8ad4d9d89770850f0cedf27b"
)

EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17
EXPECTED_RAW_LOCKED_FILES = 610
EXPECTED_SELECTED_EPOCH = 18
EXPECTED_CHUNK_RANGES = [
    [0, 16],
    [12, 28],
    [24, 40],
    [36, 52],
    [48, 64],
]
EXPECTED_SPLIT_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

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

THRESHOLD_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

EXPECTED_SUPERVISION_COUNTS = {
    "ground_glass_opacity": (275, 157, 118),
    "reticulation_or_fibrosis": (291, 173, 118),
    "parenchymal_abnormality": (294, 176, 118),
    "airway_abnormality": (124, 124, 0),
    "attenuation_abnormality": (15, 15, 0),
    "nodular_abnormality": (6, 6, 0),
    "pleural_or_mediastinal_abnormality": (10, 10, 0),
    "extra_pulmonary_report_abnormality": (29, 29, 0),
    "honeycombing": (118, 0, 118),
    "consolidation": (122, 3, 119),
    "bronchiectasis": (136, 14, 122),
    "emphysema": (127, 3, 124),
    "nodule_or_mass": (128, 6, 122),
    "pleural_effusion": (127, 2, 125),
    "lymphadenopathy": (3, 3, 0),
    "atelectasis": (119, 1, 118),
    "mosaic_attenuation": (0, 0, 0),
}

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 73129
CI_LEVEL = 0.95
MIN_CONFIRMATORY_POSITIVES = 10
MIN_CONFIRMATORY_NEGATIVES = 20

FLOAT_TOLERANCE = 2.0e-6
ATTENTION_TOLERANCE = 2.0e-5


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


def load_module(path: Path, name: str):
    specification = importlib.util.spec_from_file_location(name, path)

    if specification is None or specification.loader is None:
        raise RuntimeError(f"Cannot import locked module: {path}")

    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)

    return module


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
        with temporary.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file_object:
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
                path.chmod(
                    stat.S_IRUSR
                    | stat.S_IRGRP
                    | stat.S_IROTH
                )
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


def verify_registered_files(
    root: Path,
    lock: dict[str, Any],
    expected_count: int,
    excluded_lock_name: str,
) -> list[dict[str, Any]]:
    records = lock.get("files")

    if not isinstance(records, list):
        raise RuntimeError(f"File registry missing: {root}")

    if len(records) != expected_count:
        raise RuntimeError(
            f"Registered file count changed: {len(records)} != {expected_count}"
        )

    normalized: list[dict[str, Any]] = []
    relative_paths: list[str] = []

    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("Invalid lock registry row.")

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
            raise RuntimeError(f"Unsafe lock record: {record}")

        path = root / relative

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size

        if actual_sha != expected_sha:
            raise RuntimeError(f"Locked SHA256 changed: {relative_path}")

        if (
            expected_bytes is not None
            and int(expected_bytes) != actual_bytes
        ):
            raise RuntimeError(f"Locked byte count changed: {relative_path}")

        relative_paths.append(relative_path)
        normalized.append(
            {
                "relative_path": relative_path,
                "sha256": actual_sha,
                "bytes": actual_bytes,
            }
        )

    if len(relative_paths) != len(set(relative_paths)):
        raise RuntimeError("Duplicate path in file registry.")

    registered = set(relative_paths)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != excluded_lock_name
    }

    if registered != actual:
        raise RuntimeError(
            "Registered files differ from filesystem: "
            f"missing={sorted(registered - actual)[:5]}, "
            f"unregistered={sorted(actual - registered)[:5]}"
        )

    return normalized


def verify_release_file(
    release_root: Path,
    lock: dict[str, Any],
    path: Path,
) -> str:
    relative = path.relative_to(release_root).as_posix()
    entries = {
        str(row.get("relative_path")): str(row.get("sha256"))
        for row in lock.get("files", [])
        if isinstance(row, dict)
    }

    expected = entries.get(relative)

    if expected is None:
        raise RuntimeError(
            f"Shared supervision release does not lock: {relative}"
        )

    actual = sha256_file(path)

    if actual != expected:
        raise RuntimeError(
            f"Shared supervision dependency changed: {relative}"
        )

    return actual


# =============================================================================
# Source and preflight verification
# =============================================================================

def verify_canonical_and_raw_contracts() -> dict[str, Any]:
    if sha256_file(CANONICAL_LOCK) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Canonical 3D model lock changed.")

    canonical_pointer = read_json(CANONICAL_POINTER)

    if canonical_pointer.get("status") != "CANONICAL":
        raise RuntimeError("Canonical 3D pointer is not CANONICAL.")

    if (
        canonical_pointer.get("lock_manifest_sha256")
        != EXPECTED_CANONICAL_LOCK_SHA256
    ):
        raise RuntimeError("Canonical pointer lock reference changed.")

    model_card = read_json(CANONICAL_MODEL_CARD)

    if (
        model_card.get("selection", {}).get("selected_epoch")
        != EXPECTED_SELECTED_EPOCH
    ):
        raise RuntimeError("Canonical selected epoch changed.")

    if (
        model_card.get("selection", {}).get("checkpoint_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise RuntimeError("Canonical checkpoint identity changed.")

    if (
        model_card.get("architecture", {}).get("outputs")
        != EXPECTED_OUTPUTS
    ):
        raise RuntimeError("Canonical model output count changed.")

    if (
        model_card.get("input", {}).get("subvolume_ranges")
        != EXPECTED_CHUNK_RANGES
    ):
        raise RuntimeError("Canonical 5x16 geometry changed.")

    if sha256_file(RAW_LOCK) != EXPECTED_RAW_LOCK_SHA256:
        raise RuntimeError("Raw prediction lock changed.")

    raw_lock = read_json(RAW_LOCK)

    expected_raw_contract = {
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

    for key, value in expected_raw_contract.items():
        if raw_lock.get(key) != value:
            raise RuntimeError(f"Raw lock contract changed: {key}")

    raw_files = verify_registered_files(
        RAW_ROOT,
        raw_lock,
        EXPECTED_RAW_LOCKED_FILES,
        "RAW_PREDICTIONS_LOCK_MANIFEST.json",
    )

    raw_pointer = read_json(RAW_POINTER)

    if raw_pointer.get("status") != "LOCKED":
        raise RuntimeError("Raw prediction pointer is not LOCKED.")

    if (
        raw_pointer.get("raw_predictions_lock_sha256")
        != EXPECTED_RAW_LOCK_SHA256
    ):
        raise RuntimeError("Raw pointer lock reference changed.")

    raw_summary = read_json(RAW_SUMMARY)

    if (
        raw_summary.get("status")
        != "RAW_PREDICTIONS_LOCKED_AWAITING_LABEL_EVALUATION"
    ):
        raise RuntimeError("Raw prediction summary status changed.")

    forbidden_true_fields = [
        "test_labels_read",
        "test_labels_used_for_tuning",
        "threshold_search_on_test",
        "thresholds_changed",
        "thresholds_used_for_raw_inference",
        "model_parameters_changed",
        "training_run",
        "report_text_used",
    ]

    for field in forbidden_true_fields:
        if raw_summary.get(field) is not False:
            raise RuntimeError(
                f"Raw prediction separation contract changed: {field}"
            )

    return {
        "raw_lock": raw_lock,
        "raw_files": raw_files,
        "raw_summary": raw_summary,
    }


def verify_evaluation_preflight() -> dict[str, Any]:
    if sha256_file(PREFLIGHT_LOCK) != EXPECTED_PREFLIGHT_LOCK_SHA256:
        raise RuntimeError("Evaluation-only preflight lock changed.")

    preflight_lock = read_json(PREFLIGHT_LOCK)

    if (
        preflight_lock.get("status")
        != "PASSED_CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT_V1"
    ):
        raise RuntimeError("Evaluation-only preflight is not PASSED.")

    expected = {
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "test_labels_read": False,
        "test_metrics_calculated": False,
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "training_run": False,
        "mps_used": False,
    }

    for key, value in expected.items():
        if preflight_lock.get(key) != value:
            raise RuntimeError(f"Evaluation preflight contract changed: {key}")

    records = preflight_lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError("Evaluation preflight file registry missing.")

    for record in records:
        path = PREFLIGHT_ROOT / str(record["relative_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(
                f"Evaluation preflight file changed: {path}"
            )

    pointer = read_json(PREFLIGHT_POINTER)

    if pointer.get("status") != "PASSED":
        raise RuntimeError("Evaluation preflight pointer is not PASSED.")

    if (
        pointer.get("preflight_lock_sha256")
        != EXPECTED_PREFLIGHT_LOCK_SHA256
    ):
        raise RuntimeError("Evaluation preflight pointer changed.")

    summary = read_json(PREFLIGHT_SUMMARY)

    if (
        summary.get("status")
        != "PASSED_AWAITING_CANONICAL_3D_LABEL_EVALUATION"
    ):
        raise RuntimeError("Evaluation preflight summary status changed.")

    if summary.get("test_labels_parsed") is not False:
        raise RuntimeError("Preflight unexpectedly parsed Test labels.")

    if summary.get("model_inference_run") is not False:
        raise RuntimeError("Preflight unexpectedly ran model inference.")

    return {
        "lock": preflight_lock,
        "summary": summary,
        "contract": read_json(PREFLIGHT_CONTRACT),
    }


def verify_shared_supervision_source() -> dict[str, Any]:
    if (
        sha256_file(SUPERVISION_RELEASE_LOCK)
        != EXPECTED_SUPERVISION_RELEASE_LOCK_SHA256
    ):
        raise RuntimeError("Shared canonical supervision release lock changed.")

    release_lock = read_json(SUPERVISION_RELEASE_LOCK)

    loader_sha = verify_release_file(
        SUPERVISION_RELEASE,
        release_lock,
        SUPERVISION_LOADER,
    )
    manifest_sha = verify_release_file(
        SUPERVISION_RELEASE,
        release_lock,
        CASE_MANIFEST,
    )
    verify_release_file(
        SUPERVISION_RELEASE,
        release_lock,
        POLICY_CSV,
    )

    if loader_sha != EXPECTED_SUPERVISION_LOADER_SHA256:
        raise RuntimeError("Shared supervision loader SHA256 changed.")

    if manifest_sha != EXPECTED_CASE_MANIFEST_SHA256:
        raise RuntimeError("Shared supervision manifest SHA256 changed.")

    return {
        "release": str(SUPERVISION_RELEASE),
        "release_lock_sha256": (
            EXPECTED_SUPERVISION_RELEASE_LOCK_SHA256
        ),
        "loader": str(SUPERVISION_LOADER),
        "loader_sha256": loader_sha,
        "manifest": str(CASE_MANIFEST),
        "manifest_sha256": manifest_sha,
        "policy": str(POLICY_CSV),
    }


# =============================================================================
# Prediction and supervision loading
# =============================================================================


def verify_locked_test_case_identity(
    raw_headers: list[str],
    raw_rows: list[dict[str, str]],
    preflight_headers: list[str],
    preflight_rows: list[dict[str, str]],
    run_plan_order: list[str],
    raw_root: Path,
) -> dict[str, Any]:
    expected_raw_headers = [
        "order_index",
        "case_key",
        "prediction_npz_relative_path",
        "metadata_json_relative_path",
        "prediction_npz_sha256",
        "source_hu_npz_path",
        "source_container",
        "source_resolution_method",
        "source_bytes",
        "source_shape",
        "source_dtype",
    ]
    if raw_headers != expected_raw_headers:
        raise RuntimeError(
            f"Raw case-order schema changed: {raw_headers}"
        )
    if "split" in raw_headers:
        raise RuntimeError(
            "The locked raw case-order schema must not contain split."
        )

    required_preflight = {
        "order_index", "case_key", "split",
        "prediction_npz_relative_path",
        "metadata_json_relative_path",
        "prediction_npz_sha256",
        "source_hu_npz_path", "source_container",
        "source_resolution_method", "source_shape", "source_dtype",
    }
    if not required_preflight.issubset(set(preflight_headers)):
        raise RuntimeError(
            "Preflight case-order schema changed: "
            f"{sorted(required_preflight - set(preflight_headers))}"
        )

    if len(raw_rows) != EXPECTED_CASES:
        raise RuntimeError(
            f"Raw case-order count changed: {len(raw_rows)}"
        )
    if len(preflight_rows) != EXPECTED_CASES:
        raise RuntimeError(
            f"Preflight case-order count changed: {len(preflight_rows)}"
        )
    if not isinstance(run_plan_order, list) or len(run_plan_order) != EXPECTED_CASES:
        raise RuntimeError("Locked run-plan Test case order changed.")

    case_keys: list[str] = []
    metadata_count = 0
    compare_fields = [
        "prediction_npz_relative_path",
        "metadata_json_relative_path",
        "prediction_npz_sha256",
        "source_hu_npz_path",
        "source_container",
        "source_resolution_method",
        "source_shape",
        "source_dtype",
    ]

    for index, (raw_row, preflight_row) in enumerate(zip(raw_rows, preflight_rows)):
        if integer_value(raw_row.get("order_index"), "raw order") != index:
            raise RuntimeError(f"Raw order index changed at {index}.")
        if integer_value(preflight_row.get("order_index"), "preflight order") != index:
            raise RuntimeError(f"Preflight order index changed at {index}.")

        case_key = str(raw_row.get("case_key", ""))
        if not case_key.startswith("CASE_"):
            raise RuntimeError(f"Unsafe Test case key: {case_key}")
        if preflight_row.get("case_key") != case_key:
            raise RuntimeError(f"Raw/preflight case mismatch at {index}.")
        if str(preflight_row.get("split", "")).lower() != "test":
            raise RuntimeError(f"Preflight split changed: {case_key}")
        if run_plan_order[index] != case_key:
            raise RuntimeError(f"Run-plan order mismatch: {case_key}")

        for field in compare_fields:
            if raw_row.get(field) != preflight_row.get(field):
                raise RuntimeError(
                    f"Raw/preflight mismatch: {case_key} {field}"
                )

        if raw_row.get("source_shape") != "64x256x256":
            raise RuntimeError(f"3D source shape changed: {case_key}")
        if raw_row.get("source_dtype") != "int16":
            raise RuntimeError(f"3D source dtype changed: {case_key}")

        metadata = read_json(
            raw_root / str(raw_row["metadata_json_relative_path"])
        )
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
            "npz_sha256": raw_row["prediction_npz_sha256"],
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
                    f"Per-case metadata changed: {case_key} {key}"
                )

        metadata_count += 1
        case_keys.append(case_key)

    if len(case_keys) != len(set(case_keys)):
        raise RuntimeError("Duplicate Test case key.")
    if case_keys != run_plan_order:
        raise RuntimeError("Final case order differs from locked run plan.")

    return {
        "case_keys": case_keys,
        "raw_rows_verified": len(raw_rows),
        "preflight_split_test_verified": len(preflight_rows),
        "metadata_split_test_verified": metadata_count,
        "raw_split_column_present": False,
    }


def load_raw_prediction_state() -> dict[str, Any]:
    logits = np.load(RAW_LOGITS, allow_pickle=False)
    probabilities = np.load(RAW_PROBABILITIES, allow_pickle=False)
    attention = np.load(RAW_ATTENTION, allow_pickle=False)

    if logits.shape != (EXPECTED_CASES, EXPECTED_OUTPUTS):
        raise RuntimeError(f"Logits shape changed: {logits.shape}")

    if probabilities.shape != logits.shape:
        raise RuntimeError(
            f"Probability shape changed: {probabilities.shape}"
        )

    if attention.shape != (EXPECTED_CASES, 5, EXPECTED_OUTPUTS):
        raise RuntimeError(f"Attention shape changed: {attention.shape}")

    if (
        logits.dtype != np.float32
        or probabilities.dtype != np.float32
        or attention.dtype != np.float32
    ):
        raise RuntimeError("Raw prediction dtype changed.")

    if (
        not np.isfinite(logits).all()
        or not np.isfinite(probabilities).all()
        or not np.isfinite(attention).all()
    ):
        raise RuntimeError("Raw predictions contain non-finite values.")

    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise RuntimeError("Raw probabilities are outside [0,1].")

    if (
        float(np.max(np.abs(attention.sum(axis=1) - 1.0)))
        > ATTENTION_TOLERANCE
    ):
        raise RuntimeError("Raw attention is not normalized.")

    raw_headers, raw_rows = read_csv(RAW_CASE_ORDER)
    preflight_headers, preflight_rows = read_csv(PREFLIGHT_CASE_ORDER)
    run_plan_order = read_json(RAW_RUN_PLAN).get("test_case_order")

    case_order_audit = verify_locked_test_case_identity(
        raw_headers=raw_headers,
        raw_rows=raw_rows,
        preflight_headers=preflight_headers,
        preflight_rows=preflight_rows,
        run_plan_order=run_plan_order,
        raw_root=RAW_ROOT,
    )
    case_keys = case_order_audit["case_keys"]

    _, target_rows = read_csv(PREFLIGHT_TARGET_ORDER)

    if [row["target"] for row in target_rows] != TARGET_ORDER:
        raise RuntimeError("Preflight target order changed.")

    return {
        "case_keys": case_keys,
        "logits": logits,
        "probabilities": probabilities,
        "attention": attention,
        "case_order_audit": case_order_audit,
    }


def load_locked_thresholds() -> dict[str, float]:
    _, rows = read_csv(PREFLIGHT_THRESHOLDS)

    if [row["target"] for row in rows] != THRESHOLD_TARGETS:
        raise RuntimeError("Validation threshold target order changed.")

    thresholds: dict[str, float] = {}

    for row in rows:
        target = row["target"]
        threshold = finite_float(
            row["validation_threshold"],
            f"{target} Validation threshold",
        )

        if not 0.0 <= threshold <= 1.0:
            raise RuntimeError(
                f"Validation threshold outside [0,1]: {target}"
            )

        if str(row.get("test_labels_used", "")).lower() != "false":
            raise RuntimeError(
                f"Threshold unexpectedly used Test labels: {target}"
            )

        if (
            str(row.get("threshold_search_on_test", "")).lower()
            != "false"
        ):
            raise RuntimeError(
                f"Threshold search on Test was not disabled: {target}"
            )

        thresholds[target] = threshold

    return thresholds


def load_policy() -> dict[str, dict[str, Any]]:
    _, rows = read_csv(POLICY_CSV)

    if len(rows) != EXPECTED_OUTPUTS:
        raise RuntimeError("Canonical active policy target count changed.")

    if [row["target"] for row in rows] != TARGET_ORDER:
        raise RuntimeError("Canonical active policy target order changed.")

    modes = [str(row.get("loss_mode", "")) for row in rows]

    if modes.count("masked_bce") != 10 or modes.count("nnpu") != 7:
        raise RuntimeError("Canonical active loss-mode counts changed.")

    return {row["target"]: row for row in rows}



def verify_final_output_destination_writable() -> dict[str, Any]:
    """Verify the final output destination before Test labels are parsed."""
    evaluation_root_resolved = EVALUATION_ROOT.resolve()
    raw_root_resolved = RAW_ROOT.resolve()
    final_root_resolved = FINAL_ROOT.resolve()

    try:
        final_root_resolved.relative_to(raw_root_resolved)
    except ValueError:
        pass
    else:
        raise RuntimeError(
            "Final Evaluation output must not be inside the immutable "
            f"Raw Prediction root: {FINAL_ROOT}"
        )

    if FINAL_ROOT.parent.resolve() != evaluation_root_resolved:
        raise RuntimeError(
            "Final Evaluation output parent changed: "
            f"{FINAL_ROOT.parent.resolve()} != {evaluation_root_resolved}"
        )

    if FINAL_ROOT.exists():
        if FINAL_LOCK.is_file() and EVALUATION_SUMMARY.is_file():
            return {
                "status": "EXISTING_LOCKED_FINAL_OUTPUT_WILL_BE_VERIFIED",
                "final_root": str(FINAL_ROOT),
                "parent": str(FINAL_ROOT.parent),
                "inside_raw_root": False,
                "write_probe_created": False,
                "write_probe_removed": False,
                "test_labels_read": False,
            }

        raise RuntimeError(
            "An incomplete final Evaluation output already exists and "
            f"will not be overwritten automatically: {FINAL_ROOT}"
        )

    probe_root = EVALUATION_ROOT / (
        f".canonical_3d_evaluation_write_probe_v1_2_{os.getpid()}"
    )
    probe_file = probe_root / "write_probe.txt"

    if probe_root.exists():
        shutil.rmtree(probe_root)

    created = False
    removed = False

    try:
        probe_root.mkdir(parents=False, exist_ok=False)
        created = True

        probe_file.write_text(
            "canonical_3d_evaluation_write_probe_v1_2\n",
            encoding="utf-8",
        )

        if (
            not probe_file.is_file()
            or probe_file.read_text(encoding="utf-8")
            != "canonical_3d_evaluation_write_probe_v1_2\n"
        ):
            raise RuntimeError(
                "Final Evaluation destination write probe failed."
            )
    finally:
        if probe_root.exists():
            shutil.rmtree(probe_root)
            removed = True

    if not created or not removed or probe_root.exists():
        raise RuntimeError(
            "Final Evaluation destination cleanup probe failed."
        )

    return {
        "status": "PASSED_FINAL_OUTPUT_DESTINATION_WRITE_PREFLIGHT_V1_2",
        "final_root": str(FINAL_ROOT),
        "parent": str(FINAL_ROOT.parent),
        "inside_raw_root": False,
        "write_probe_created": created,
        "write_probe_removed": removed,
        "test_labels_read": False,
    }


def load_test_supervision() -> dict[str, dict[str, Any]]:
    loader = load_module(
        SUPERVISION_LOADER,
        "phase4_canonical_3d_shared_supervision_eval_v1",
    )

    if not hasattr(loader, "resolve_supervision"):
        raise RuntimeError(
            "resolve_supervision is missing from locked loader."
        )

    records: dict[str, dict[str, Any]] = {}
    split_counts = {"train": 0, "val": 0, "test": 0}

    with CASE_MANIFEST.open("r", encoding="utf-8") as file_object:
        for line_number, raw_line in enumerate(file_object, start=1):
            raw_line = raw_line.strip()

            if not raw_line:
                continue

            row = json.loads(raw_line)

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Manifest row is not an object at line {line_number}."
                )

            split = str(row.get("split", "")).strip().lower()

            if split not in split_counts:
                raise RuntimeError(
                    f"Unexpected split at line {line_number}: {split}"
                )

            split_counts[split] += 1

            if split != "test":
                continue

            case_key = str(row.get("case_key", ""))

            if (
                not case_key.startswith("CASE_")
                or case_key in records
            ):
                raise RuntimeError(
                    f"Unsafe or duplicate Test supervision: {case_key}"
                )

            labels, masks, null_labels = loader.resolve_supervision(row)

            labels_array = np.asarray(labels, dtype=np.int8)
            masks_array = np.asarray(masks, dtype=np.int8)

            if (
                labels_array.shape != (EXPECTED_OUTPUTS,)
                or masks_array.shape != (EXPECTED_OUTPUTS,)
            ):
                raise RuntimeError(
                    f"Supervision width changed: {case_key}"
                )

            if not set(np.unique(labels_array)).issubset({0, 1}):
                raise RuntimeError(
                    f"Non-binary supervision label: {case_key}"
                )

            if not set(np.unique(masks_array)).issubset({0, 1}):
                raise RuntimeError(
                    f"Non-binary supervision mask: {case_key}"
                )

            records[case_key] = {
                "labels": labels_array,
                "masks": masks_array,
                "null_labels": int(null_labels),
            }

    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(
            f"Supervision split counts changed: {split_counts}"
        )

    if len(records) != EXPECTED_CASES:
        raise RuntimeError(
            f"Test supervision count changed: {len(records)}"
        )

    return records


def verify_supervision_inventory(
    supervision: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []

    for target_index, target in enumerate(TARGET_ORDER):
        labels = np.asarray(
            [
                record["labels"][target_index]
                for record in supervision.values()
            ],
            dtype=np.int8,
        )
        masks = np.asarray(
            [
                record["masks"][target_index]
                for record in supervision.values()
            ],
            dtype=np.int8,
        )

        supervised_labels = labels[masks == 1]
        support = int(supervised_labels.size)
        positives = int(np.sum(supervised_labels == 1))
        negatives = int(np.sum(supervised_labels == 0))
        unlabeled = EXPECTED_CASES - support

        expected = EXPECTED_SUPERVISION_COUNTS[target]

        if (support, positives, negatives) != expected:
            raise RuntimeError(
                f"Test supervision inventory changed for {target}: "
                f"{(support, positives, negatives)} != {expected}"
            )

        inventory.append(
            {
                "target_index": target_index,
                "target": target,
                "test_cases": EXPECTED_CASES,
                "supervised": support,
                "positive": positives,
                "negative": negatives,
                "unlabeled_or_not_mentioned": unlabeled,
                "not_mentioned_treated_as_negative": False,
            }
        )

    return inventory


# =============================================================================
# Metrics
# =============================================================================

def rankdata_average(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)

    start = 0

    while start < values.size:
        end = start + 1

        while (
            end < values.size
            and values[order[end]] == values[order[start]]
        ):
            end += 1

        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end

    return ranks


def binary_auroc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float | None:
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


def binary_auprc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)

    positives = int(np.sum(labels == 1))

    if positives == 0:
        return None

    order = np.argsort(-scores, kind="mergesort")
    ordered_labels = labels[order]
    cumulative_positives = np.cumsum(ordered_labels == 1)
    ranks = np.arange(1, ordered_labels.size + 1, dtype=np.float64)
    precisions = cumulative_positives / ranks

    return float(
        np.sum(precisions[ordered_labels == 1]) / positives
    )


def confusion_counts(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, int]:
    labels = np.asarray(labels, dtype=np.int8)
    predictions = np.asarray(predictions, dtype=np.int8)

    return {
        "tp": int(np.sum((labels == 1) & (predictions == 1))),
        "tn": int(np.sum((labels == 0) & (predictions == 0))),
        "fp": int(np.sum((labels == 0) & (predictions == 1))),
        "fn": int(np.sum((labels == 1) & (predictions == 0))),
    }


def threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (
        np.asarray(scores, dtype=np.float64) >= float(threshold)
    ).astype(np.int8)

    counts = confusion_counts(labels, predictions)

    sensitivity = safe_ratio(
        counts["tp"],
        counts["tp"] + counts["fn"],
    )
    specificity = safe_ratio(
        counts["tn"],
        counts["tn"] + counts["fp"],
    )
    ppv = safe_ratio(
        counts["tp"],
        counts["tp"] + counts["fp"],
    )
    npv = safe_ratio(
        counts["tn"],
        counts["tn"] + counts["fn"],
    )

    balanced_accuracy = (
        None
        if sensitivity is None or specificity is None
        else float((sensitivity + specificity) / 2.0)
    )

    return {
        **counts,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "ppv": ppv,
        "npv": npv,
    }


def quantile_summary(values: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return {
            "minimum": None,
            "q1": None,
            "median": None,
            "q3": None,
            "maximum": None,
            "mean": None,
            "std": None,
        }

    return {
        "minimum": float(np.min(values)),
        "q1": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "q3": float(np.quantile(values, 0.75)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def classify_evaluation_mode(
    target: str,
    positives: int,
    negatives: int,
    threshold_available: bool,
) -> str:
    if positives == 0 and negatives == 0:
        return "no_supervised_test_cases"

    if positives > 0 and negatives == 0:
        return "positive_only_exploratory"

    if positives == 0 and negatives > 0:
        return "single_class_negative_only_exploratory"

    if (
        threshold_available
        and positives >= MIN_CONFIRMATORY_POSITIVES
        and negatives >= MIN_CONFIRMATORY_NEGATIVES
    ):
        return "confirmatory"

    return "exploratory_ranking_only"


def bootstrap_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    metric_function: Callable[[np.ndarray, np.ndarray], float | None],
    seed: int,
) -> tuple[float | None, float | None, int]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)

    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)

    if positive_indices.size == 0 or negative_indices.size == 0:
        return None, None, 0

    random = np.random.default_rng(seed)
    values: list[float] = []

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
        sampled = np.concatenate(
            [sampled_positive, sampled_negative]
        )
        random.shuffle(sampled)

        value = metric_function(labels[sampled], scores[sampled])

        if value is not None and math.isfinite(float(value)):
            values.append(float(value))

    if not values:
        return None, None, 0

    alpha = (1.0 - CI_LEVEL) / 2.0

    return (
        float(np.quantile(values, alpha)),
        float(np.quantile(values, 1.0 - alpha)),
        len(values),
    )


def evaluate_targets(
    case_keys: list[str],
    probabilities: np.ndarray,
    supervision: dict[str, dict[str, Any]],
    policy: dict[str, dict[str, Any]],
    thresholds: dict[str, float],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    metrics_rows: list[dict[str, Any]] = []
    exploratory_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []

    for target_index, target in enumerate(TARGET_ORDER):
        target_labels = np.asarray(
            [
                supervision[case_key]["labels"][target_index]
                for case_key in case_keys
            ],
            dtype=np.int8,
        )
        target_masks = np.asarray(
            [
                supervision[case_key]["masks"][target_index]
                for case_key in case_keys
            ],
            dtype=np.int8,
        )
        scores = probabilities[:, target_index].astype(
            np.float64,
            copy=False,
        )

        active = target_masks == 1
        supervised_labels = target_labels[active]
        supervised_scores = scores[active]

        support = int(supervised_labels.size)
        positives = int(np.sum(supervised_labels == 1))
        negatives = int(np.sum(supervised_labels == 0))
        unlabeled = EXPECTED_CASES - support

        threshold = thresholds.get(target)
        mode = classify_evaluation_mode(
            target,
            positives,
            negatives,
            threshold is not None,
        )

        auroc = binary_auroc(
            supervised_labels,
            supervised_scores,
        )
        auprc = binary_auprc(
            supervised_labels,
            supervised_scores,
        )

        threshold_result: dict[str, Any] = {
            "tp": None,
            "tn": None,
            "fp": None,
            "fn": None,
            "sensitivity": None,
            "specificity": None,
            "balanced_accuracy": None,
            "ppv": None,
            "npv": None,
        }

        if (
            threshold is not None
            and positives > 0
            and negatives > 0
        ):
            threshold_result = threshold_metrics(
                supervised_labels,
                supervised_scores,
                threshold,
            )

            confusion_rows.append(
                {
                    "target_index": target_index,
                    "target": target,
                    "threshold": threshold,
                    "support": support,
                    "positive": positives,
                    "negative": negatives,
                    **{
                        key: threshold_result[key]
                        for key in ["tp", "tn", "fp", "fn"]
                    },
                    "test_threshold_search": False,
                    "threshold_source": "Validation_locked",
                }
            )

        positive_scores = supervised_scores[
            supervised_labels == 1
        ]
        negative_scores = supervised_scores[
            supervised_labels == 0
        ]
        all_score_summary = quantile_summary(supervised_scores)
        positive_summary = quantile_summary(positive_scores)
        negative_summary = quantile_summary(negative_scores)

        metrics_rows.append(
            {
                "target_index": target_index,
                "target": target,
                "loss_mode": policy[target]["loss_mode"],
                "evaluation_mode": mode,
                "test_cases": EXPECTED_CASES,
                "support": support,
                "positive": positives,
                "negative": negatives,
                "unlabeled_or_not_mentioned": unlabeled,
                "threshold": threshold,
                "tp": threshold_result["tp"],
                "tn": threshold_result["tn"],
                "fp": threshold_result["fp"],
                "fn": threshold_result["fn"],
                "sensitivity": threshold_result["sensitivity"],
                "specificity": threshold_result["specificity"],
                "balanced_accuracy": (
                    threshold_result["balanced_accuracy"]
                ),
                "ppv": threshold_result["ppv"],
                "npv": threshold_result["npv"],
                "auroc": auroc,
                "auprc": auprc,
                "supervised_probability_min": (
                    all_score_summary["minimum"]
                ),
                "supervised_probability_q1": all_score_summary["q1"],
                "supervised_probability_median": (
                    all_score_summary["median"]
                ),
                "supervised_probability_q3": all_score_summary["q3"],
                "supervised_probability_max": (
                    all_score_summary["maximum"]
                ),
                "positive_probability_median": (
                    positive_summary["median"]
                ),
                "positive_probability_iqr": (
                    None
                    if positive_summary["q1"] is None
                    else float(
                        positive_summary["q3"]
                        - positive_summary["q1"]
                    )
                ),
                "negative_probability_median": (
                    negative_summary["median"]
                ),
                "negative_probability_iqr": (
                    None
                    if negative_summary["q1"] is None
                    else float(
                        negative_summary["q3"]
                        - negative_summary["q1"]
                    )
                ),
                "not_mentioned_treated_as_negative": False,
                "threshold_search_on_test": False,
            }
        )

        if mode != "confirmatory":
            exploratory_rows.append(
                {
                    "target_index": target_index,
                    "target": target,
                    "evaluation_mode": mode,
                    "support": support,
                    "positive": positives,
                    "negative": negatives,
                    "unlabeled_or_not_mentioned": unlabeled,
                    "auroc_ranking_only": auroc,
                    "auprc_ranking_only": auprc,
                    "positive_probability_min": (
                        positive_summary["minimum"]
                    ),
                    "positive_probability_q1": positive_summary["q1"],
                    "positive_probability_median": (
                        positive_summary["median"]
                    ),
                    "positive_probability_q3": positive_summary["q3"],
                    "positive_probability_max": (
                        positive_summary["maximum"]
                    ),
                    "negative_probability_min": (
                        negative_summary["minimum"]
                    ),
                    "negative_probability_q1": negative_summary["q1"],
                    "negative_probability_median": (
                        negative_summary["median"]
                    ),
                    "negative_probability_q3": negative_summary["q3"],
                    "negative_probability_max": (
                        negative_summary["maximum"]
                    ),
                    "interpretation": (
                        "ranking estimates are exploratory and unstable"
                        if mode == "exploratory_ranking_only"
                        else (
                            "only report-positive score distribution is available"
                            if mode == "positive_only_exploratory"
                            else (
                                "only report-negative score distribution is available"
                                if mode
                                == "single_class_negative_only_exploratory"
                                else "no supervised Test evaluation is possible"
                            )
                        )
                    ),
                }
            )

        if mode == "confirmatory":
            metric_functions: dict[
                str,
                Callable[[np.ndarray, np.ndarray], float | None],
            ] = {
                "balanced_accuracy": (
                    lambda labels, sampled_scores, fixed_threshold=threshold:
                    threshold_metrics(
                        labels,
                        sampled_scores,
                        float(fixed_threshold),
                    )["balanced_accuracy"]
                ),
                "sensitivity": (
                    lambda labels, sampled_scores, fixed_threshold=threshold:
                    threshold_metrics(
                        labels,
                        sampled_scores,
                        float(fixed_threshold),
                    )["sensitivity"]
                ),
                "specificity": (
                    lambda labels, sampled_scores, fixed_threshold=threshold:
                    threshold_metrics(
                        labels,
                        sampled_scores,
                        float(fixed_threshold),
                    )["specificity"]
                ),
                "ppv": (
                    lambda labels, sampled_scores, fixed_threshold=threshold:
                    threshold_metrics(
                        labels,
                        sampled_scores,
                        float(fixed_threshold),
                    )["ppv"]
                ),
                "npv": (
                    lambda labels, sampled_scores, fixed_threshold=threshold:
                    threshold_metrics(
                        labels,
                        sampled_scores,
                        float(fixed_threshold),
                    )["npv"]
                ),
                "auroc": binary_auroc,
                "auprc": binary_auprc,
            }

            point_values = {
                "balanced_accuracy": (
                    threshold_result["balanced_accuracy"]
                ),
                "sensitivity": threshold_result["sensitivity"],
                "specificity": threshold_result["specificity"],
                "ppv": threshold_result["ppv"],
                "npv": threshold_result["npv"],
                "auroc": auroc,
                "auprc": auprc,
            }

            for metric_index, (
                metric_name,
                metric_function,
            ) in enumerate(metric_functions.items()):
                lower, upper, successful = bootstrap_ci(
                    supervised_labels,
                    supervised_scores,
                    metric_function,
                    BOOTSTRAP_SEED
                    + target_index * 100
                    + metric_index,
                )

                ci_rows.append(
                    {
                        "target_index": target_index,
                        "target": target,
                        "metric": metric_name,
                        "point_estimate": point_values[metric_name],
                        "ci_level": CI_LEVEL,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "bootstrap_replicates_requested": (
                            BOOTSTRAP_REPLICATES
                        ),
                        "bootstrap_replicates_successful": successful,
                        "bootstrap_method": (
                            "deterministic_stratified_case_level_percentile"
                        ),
                        "bootstrap_seed": (
                            BOOTSTRAP_SEED
                            + target_index * 100
                            + metric_index
                        ),
                    }
                )

    return metrics_rows, exploratory_rows, confusion_rows, ci_rows


def build_case_level_rows(
    case_keys: list[str],
    logits: np.ndarray,
    probabilities: np.ndarray,
    supervision: dict[str, dict[str, Any]],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for row_index, case_key in enumerate(case_keys):
        row: dict[str, Any] = {
            "row_index": row_index,
            "case_key": case_key,
            "split": "test",
        }

        labels = supervision[case_key]["labels"]
        masks = supervision[case_key]["masks"]

        for target_index, target in enumerate(TARGET_ORDER):
            mask = int(masks[target_index])
            label = int(labels[target_index])
            probability = float(
                probabilities[row_index, target_index]
            )

            row[f"mask__{target}"] = mask
            row[f"label__{target}"] = label if mask == 1 else ""
            row[f"logit__{target}"] = float(
                logits[row_index, target_index]
            )
            row[f"probability__{target}"] = probability

            threshold = thresholds.get(target)

            if threshold is None:
                row[f"prediction__{target}"] = ""
                row[f"error_class__{target}"] = ""
                continue

            prediction = int(probability >= threshold)
            row[f"prediction__{target}"] = prediction

            if mask != 1:
                row[f"error_class__{target}"] = ""
            elif label == 1 and prediction == 1:
                row[f"error_class__{target}"] = "TP"
            elif label == 0 and prediction == 0:
                row[f"error_class__{target}"] = "TN"
            elif label == 0 and prediction == 1:
                row[f"error_class__{target}"] = "FP"
            else:
                row[f"error_class__{target}"] = "FN"

        rows.append(row)

    return rows


def mean_metric(
    metrics: list[dict[str, Any]],
    targets: list[str],
    key: str,
) -> float | None:
    by_target = {row["target"]: row for row in metrics}
    values: list[float] = []

    for target in targets:
        value = by_target[target].get(key)

        if value is None:
            return None

        values.append(float(value))

    return float(np.mean(values))


# =============================================================================
# Final output locking
# =============================================================================

def build_file_manifest(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for path in sorted(root.rglob("*")):
        if path.is_file() and path != FINAL_LOCK:
            records.append(
                {
                    "relative_path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )

    return records


def verify_existing_final() -> dict[str, Any] | None:
    if not FINAL_ROOT.exists():
        return None

    if not FINAL_LOCK.is_file() or not EVALUATION_SUMMARY.is_file():
        raise RuntimeError(
            "Existing final Evaluation root is incomplete and was not "
            f"overwritten: {FINAL_ROOT}"
        )

    lock = read_json(FINAL_LOCK)

    if lock.get("status") != FINAL_STATUS:
        raise RuntimeError("Existing final Evaluation status changed.")

    if (
        lock.get("raw_predictions_lock_sha256")
        != EXPECTED_RAW_LOCK_SHA256
    ):
        raise RuntimeError("Existing final Evaluation raw lock changed.")

    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError("Existing final Evaluation file registry missing.")

    for record in records:
        path = FINAL_ROOT / str(record["relative_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(
                f"Existing final Evaluation file changed: {path}"
            )

    pointer = read_json(FINAL_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError("Existing final Evaluation pointer changed.")

    if (
        pointer.get("final_lock_manifest_sha256")
        != sha256_file(FINAL_LOCK)
    ):
        raise RuntimeError(
            "Existing final Evaluation pointer lock mismatch."
        )

    return read_json(EVALUATION_SUMMARY)


def write_final_evaluation(
    prediction_state: dict[str, Any],
    supervision_source: dict[str, Any],
    supervision_inventory: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    exploratory: list[dict[str, Any]],
    confusion: list[dict[str, Any]],
    confidence_intervals: list[dict[str, Any]],
    case_rows: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    existing = verify_existing_final()

    if existing is not None:
        return {
            "summary": existing,
            "lock_sha256": sha256_file(FINAL_LOCK),
            "locked_files": len(read_json(FINAL_LOCK)["files"]),
            "reused": True,
        }

    build_root = FINAL_ROOT.parent / (
        f".{FINAL_ROOT.name}.build_{os.getpid()}"
    )

    if build_root.exists():
        shutil.rmtree(build_root)

    build_root.mkdir(parents=True)

    try:
        paths = {
            "metrics": build_root / FINAL_METRICS.name,
            "primary": build_root / PRIMARY_METRICS.name,
            "exploratory": build_root / EXPLORATORY_SUMMARY.name,
            "confusion": build_root / CONFUSION_MATRICES.name,
            "ci": build_root / BOOTSTRAP_CIS.name,
            "summary": build_root / EVALUATION_SUMMARY.name,
            "inventory": build_root / SUPERVISION_INVENTORY.name,
            "case_level": build_root / CASE_LEVEL_EVALUATION.name,
            "contract": build_root / EVALUATION_CONTRACT.name,
            "source": build_root / "scripts" / SOURCE_COPY.name,
            "checksums": build_root / FINAL_CHECKSUMS.name,
            "lock": build_root / FINAL_LOCK.name,
        }

        paths["source"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), paths["source"])

        atomic_csv(paths["metrics"], metrics)
        atomic_csv(paths["exploratory"], exploratory)
        atomic_csv(paths["confusion"], confusion)
        atomic_csv(paths["ci"], confidence_intervals)
        atomic_csv(paths["inventory"], supervision_inventory)
        atomic_csv(paths["case_level"], case_rows)

        primary_by_target = {
            row["target"]: row
            for row in metrics
            if row["target"] in PRIMARY_TARGETS
        }

        primary = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "targets": PRIMARY_TARGETS,
            "metrics": primary_by_target,
            "primary_mean_balanced_accuracy": mean_metric(
                metrics,
                PRIMARY_TARGETS,
                "balanced_accuracy",
            ),
            "primary_mean_auroc": mean_metric(
                metrics,
                PRIMARY_TARGETS,
                "auroc",
            ),
            "primary_mean_auprc": mean_metric(
                metrics,
                PRIMARY_TARGETS,
                "auprc",
            ),
            "thresholds": {
                target: thresholds[target]
                for target in PRIMARY_TARGETS
            },
            "threshold_source": "Validation_locked",
            "threshold_search_on_test": False,
        }
        atomic_json(paths["primary"], primary)

        macro4 = {
            "balanced_accuracy": mean_metric(
                metrics,
                THRESHOLD_TARGETS,
                "balanced_accuracy",
            ),
            "auroc": mean_metric(
                metrics,
                THRESHOLD_TARGETS,
                "auroc",
            ),
            "auprc": mean_metric(
                metrics,
                THRESHOLD_TARGETS,
                "auprc",
            ),
        }

        evaluation_contract = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": "LOCKED_FINAL_3D_EVALUATION_CONTRACT_V1",
            "canonical_model": {
                "architecture": (
                    "MedicalNet-pretrained 3D ResNet-18 "
                    "with label-wise gated attention"
                ),
                "geometry": EXPECTED_CHUNK_RANGES,
                "selected_epoch": EXPECTED_SELECTED_EPOCH,
                "outputs": EXPECTED_OUTPUTS,
                "canonical_lock_sha256": (
                    EXPECTED_CANONICAL_LOCK_SHA256
                ),
                "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            },
            "raw_predictions": {
                "root": str(RAW_ROOT),
                "lock_sha256": EXPECTED_RAW_LOCK_SHA256,
                "cases": EXPECTED_CASES,
                "outputs": EXPECTED_OUTPUTS,
                "immutable_read_only_source": True,
            },
            "final_output": {
                "root": str(FINAL_ROOT),
                "parent": str(EVALUATION_ROOT),
                "inside_raw_prediction_root": False,
                "destination_write_preflight": (
                    "PASSED_BEFORE_TEST_SUPERVISION"
                ),
            },
            "evaluation_preflight_lock_sha256": (
                EXPECTED_PREFLIGHT_LOCK_SHA256
            ),
            "shared_supervision": supervision_source,
            "thresholds": thresholds,
            "threshold_source": "canonical_epoch18_Validation",
            "not_mentioned_treated_as_negative": False,
            "test_label_first_read_stage": "evaluation_only",
            "test_threshold_search_permitted": False,
            "model_inference_during_evaluation_permitted": False,
            "raw_prediction_modification_permitted": False,
            "training_permitted": False,
            "report_text_read": False,
            "mps_used": False,
            "evaluation_scope": (
                "fixed internal 301-case post-hoc evaluation cohort; "
                "not an external untouched cohort"
            ),
        }
        atomic_json(paths["contract"], evaluation_contract)

        summary = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": FINAL_STATUS,
            "evaluation_scope": (
                "fixed internal 301-case post-hoc evaluation cohort; "
                "not an external untouched cohort"
            ),
            "canonical_model": {
                "selected_epoch": EXPECTED_SELECTED_EPOCH,
                "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "canonical_lock_sha256": (
                    EXPECTED_CANONICAL_LOCK_SHA256
                ),
                "architecture": (
                    "MedicalNet-pretrained 3D ResNet-18 "
                    "+ 5x16 overlapping subvolumes "
                    "+ label-wise gated attention"
                ),
                "outputs": EXPECTED_OUTPUTS,
            },
            "final_output": {
                "root": str(FINAL_ROOT),
                "inside_raw_prediction_root": False,
                "write_preflight_passed_before_test_labels": True,
            },
            "test": {
                "cases": EXPECTED_CASES,
                "raw_predictions_lock_sha256": (
                    EXPECTED_RAW_LOCK_SHA256
                ),
                "raw_locked_files_reverified": (
                    EXPECTED_RAW_LOCKED_FILES
                ),
                "case_order_verified": True,
                "raw_case_order_schema": "v1_2_without_split_column",
                "preflight_split_test_rows_verified": EXPECTED_CASES,
                "per_case_metadata_split_test_verified": EXPECTED_CASES,
                "target_order_verified": True,
                "supervision_inventory_verified": True,
            },
            "evaluation": {
                "threshold_targets": THRESHOLD_TARGETS,
                "locked_validation_thresholds": thresholds,
                "primary_targets": PRIMARY_TARGETS,
                "primary_mean_balanced_accuracy": (
                    primary["primary_mean_balanced_accuracy"]
                ),
                "primary_mean_auroc": primary["primary_mean_auroc"],
                "primary_mean_auprc": primary["primary_mean_auprc"],
                "macro4": macro4,
                "confirmatory_targets": [
                    row["target"]
                    for row in metrics
                    if row["evaluation_mode"] == "confirmatory"
                ],
                "exploratory_targets": [
                    row["target"]
                    for row in metrics
                    if row["evaluation_mode"] != "confirmatory"
                ],
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_ci_level": CI_LEVEL,
            },
            "target_metrics": {
                row["target"]: row
                for row in metrics
            },
            "separation": {
                "case_level_test_labels_read": True,
                "labels_first_read_stage": "evaluation-only",
                "model_instantiated": False,
                "model_inference_during_evaluation": False,
                "threshold_search_on_test": False,
                "thresholds_changed": False,
                "raw_predictions_changed": False,
                "checkpoint_changed": False,
                "model_parameters_changed": False,
                "training_run": False,
                "report_text_used": False,
                "mps_used": False,
            },
        }
        atomic_json(paths["summary"], summary)

        preliminary_files = [
            path
            for path in sorted(build_root.rglob("*"))
            if path.is_file()
            and path not in {paths["lock"], paths["checksums"]}
        ]

        checksum_rows = [
            {
                "relative_path": path.relative_to(build_root).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in preliminary_files
        ]
        atomic_csv(paths["checksums"], checksum_rows)

        file_manifest = build_file_manifest(build_root)

        lock = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": FINAL_STATUS,
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
            "evaluation_preflight_lock_sha256": (
                EXPECTED_PREFLIGHT_LOCK_SHA256
            ),
            "shared_supervision_manifest_sha256": (
                EXPECTED_CASE_MANIFEST_SHA256
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "threshold_targets": THRESHOLD_TARGETS,
            "files": file_manifest,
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
        atomic_json(paths["lock"], lock)

        os.replace(build_root, FINAL_ROOT)
        make_read_only(FINAL_ROOT)

        lock_sha = sha256_file(FINAL_LOCK)

        pointer = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": "LOCKED",
            "final_root": str(FINAL_ROOT),
            "final_summary": str(EVALUATION_SUMMARY),
            "final_lock_manifest": str(FINAL_LOCK),
            "final_lock_manifest_sha256": lock_sha,
            "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "raw_predictions_lock_sha256": EXPECTED_RAW_LOCK_SHA256,
            "evaluation_preflight_lock_sha256": (
                EXPECTED_PREFLIGHT_LOCK_SHA256
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "test_labels_read": True,
            "labels_read_stage": "evaluation-only",
            "model_inference_run": False,
            "threshold_search_on_test": False,
        }
        atomic_json(FINAL_POINTER, pointer)

        return {
            "summary": read_json(EVALUATION_SUMMARY),
            "lock_sha256": lock_sha,
            "locked_files": len(read_json(FINAL_LOCK)["files"]),
            "reused": False,
        }

    finally:
        if build_root.exists():
            shutil.rmtree(build_root)


# =============================================================================
# Main execution
# =============================================================================

def run_evaluation() -> dict[str, Any]:
    contracts = verify_canonical_and_raw_contracts()
    verify_evaluation_preflight()
    supervision_source = verify_shared_supervision_source()
    prediction_state = load_raw_prediction_state()
    audit = prediction_state["case_order_audit"]

    print("=" * 128)
    print("CANONICAL 3D RAW TEST CASE-ORDER AUDIT — PASSED")
    print("=" * 128)
    print("Raw rows verified           :", audit["raw_rows_verified"], "/", EXPECTED_CASES)
    print("Preflight split=test        :", audit["preflight_split_test_verified"], "/", EXPECTED_CASES)
    print("Per-case metadata split=test:", audit["metadata_split_test_verified"], "/", EXPECTED_CASES)
    print("Raw split column expected   : False")
    print("Test labels read so far     : False")
    print("=" * 128)

    output_preflight = verify_final_output_destination_writable()

    print("=" * 128)
    print("FINAL EVALUATION OUTPUT WRITE PREFLIGHT — PASSED")
    print("=" * 128)
    print("Final root                 :", output_preflight["final_root"])
    print("Output is inside Raw root  :", output_preflight["inside_raw_root"])
    print("Write probe created        :", output_preflight["write_probe_created"])
    print("Write probe removed        :", output_preflight["write_probe_removed"])
    print("Test labels read so far    :", output_preflight["test_labels_read"])
    print("=" * 128)

    thresholds = load_locked_thresholds()
    policy = load_policy()

    # This is the first point in the canonical 3D Test pathway at which
    # case-level Test supervision is parsed.
    supervision = load_test_supervision()

    if set(prediction_state["case_keys"]) != set(supervision):
        raise RuntimeError("Prediction and Test-supervision case sets differ.")

    inventory = verify_supervision_inventory(supervision)

    metrics, exploratory, confusion, confidence_intervals = (
        evaluate_targets(
            prediction_state["case_keys"],
            prediction_state["probabilities"],
            supervision,
            policy,
            thresholds,
        )
    )

    case_rows = build_case_level_rows(
        prediction_state["case_keys"],
        prediction_state["logits"],
        prediction_state["probabilities"],
        supervision,
        thresholds,
    )

    result = write_final_evaluation(
        prediction_state=prediction_state,
        supervision_source=supervision_source,
        supervision_inventory=inventory,
        metrics=metrics,
        exploratory=exploratory,
        confusion=confusion,
        confidence_intervals=confidence_intervals,
        case_rows=case_rows,
        thresholds=thresholds,
    )

    summary = result["summary"]
    primary = summary["evaluation"]

    print("=" * 128)
    print(
        "PHASE 4 — FINAL LOCKED CANONICAL 3D MEDICALNET "
        "TEST EVALUATION v1.2"
    )
    print("=" * 128)
    print("Status                         :", summary["status"])
    print("Test cases / outputs           :", EXPECTED_CASES, "/", EXPECTED_OUTPUTS)
    print(
        "Primary mean BAcc / AUROC      :",
        f"{primary['primary_mean_balanced_accuracy']:.6f}",
        "/",
        f"{primary['primary_mean_auroc']:.6f}",
    )
    print(
        "Primary mean AUPRC             :",
        f"{primary['primary_mean_auprc']:.6f}",
    )
    print(
        "Macro-4 BAcc / AUROC / AUPRC   :",
        f"{primary['macro4']['balanced_accuracy']:.6f}",
        "/",
        f"{primary['macro4']['auroc']:.6f}",
        "/",
        f"{primary['macro4']['auprc']:.6f}",
    )
    print(
        "Confirmatory / exploratory     :",
        len(primary["confirmatory_targets"]),
        "/",
        len(primary["exploratory_targets"]),
    )
    print(
        "Raw locked files reverified    :",
        EXPECTED_RAW_LOCKED_FILES,
        "/",
        EXPECTED_RAW_LOCKED_FILES,
    )
    print(
        "Final metric files locked      :",
        result["locked_files"],
    )
    print("Final lock manifest SHA256     :", result["lock_sha256"])
    print("Case-level Test labels read    : True")
    print("Labels first read stage        : evaluation-only")
    print("Model inference during eval    : False")
    print("Threshold search on Test       : False")
    print("Thresholds changed             : False")
    print("Raw predictions changed        : False")
    print("Model parameters changed       : False")
    print("Training / report / MPS        : False / False / False")
    print("Final summary                  :", EVALUATION_SUMMARY)
    print("Final pointer                  :", FINAL_POINTER)
    print("=" * 128)

    return result


# =============================================================================
# Self-test
# =============================================================================

def self_test() -> None:
    if FINAL_ROOT.parent != EVALUATION_ROOT:
        raise RuntimeError(
            "Final output parent isolation self-test failed."
        )

    try:
        FINAL_ROOT.relative_to(RAW_ROOT)
    except ValueError:
        pass
    else:
        raise RuntimeError(
            "Final output is incorrectly nested under Raw Predictions."
        )

    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float64)

    auroc = binary_auroc(labels, scores)
    auprc = binary_auprc(labels, scores)

    if not math.isclose(float(auroc), 1.0, abs_tol=1.0e-12):
        raise RuntimeError("Synthetic AUROC self-test failed.")

    if not math.isclose(float(auprc), 1.0, abs_tol=1.0e-12):
        raise RuntimeError("Synthetic AUPRC self-test failed.")

    threshold = threshold_metrics(labels, scores, 0.5)

    if threshold != {
        "tp": 2,
        "tn": 2,
        "fp": 0,
        "fn": 0,
        "sensitivity": 1.0,
        "specificity": 1.0,
        "balanced_accuracy": 1.0,
        "ppv": 1.0,
        "npv": 1.0,
    }:
        raise RuntimeError("Synthetic threshold-metric self-test failed.")

    imperfect_scores = np.asarray(
        [0.1, 0.7, 0.6, 0.9],
        dtype=np.float64,
    )
    imperfect = threshold_metrics(labels, imperfect_scores, 0.5)

    if (
        imperfect["tp"] != 2
        or imperfect["tn"] != 1
        or imperfect["fp"] != 1
        or imperfect["fn"] != 0
    ):
        raise RuntimeError("Synthetic confusion self-test failed.")

    lower, upper, successful = bootstrap_ci(
        labels,
        scores,
        binary_auroc,
        seed=17,
    )

    if (
        lower is None
        or upper is None
        or successful != BOOTSTRAP_REPLICATES
        or not 0.0 <= lower <= upper <= 1.0
    ):
        raise RuntimeError("Synthetic bootstrap self-test failed.")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        raw_headers = [
            "order_index", "case_key",
            "prediction_npz_relative_path",
            "metadata_json_relative_path",
            "prediction_npz_sha256",
            "source_hu_npz_path", "source_container",
            "source_resolution_method", "source_bytes",
            "source_shape", "source_dtype",
        ]
        preflight_headers = [
            "order_index", "case_key", "split",
            "prediction_npz_relative_path",
            "metadata_json_relative_path",
            "prediction_npz_sha256",
            "source_hu_npz_path", "source_container",
            "source_resolution_method", "source_shape", "source_dtype",
        ]
        raw_rows = []
        preflight_rows = []
        order = []

        for index in range(EXPECTED_CASES):
            case_key = f"CASE_{index:012x}"
            pred_sha = hashlib.sha256(case_key.encode()).hexdigest()
            metadata_relative = f"metadata/{case_key}.json"
            raw_row = {
                "order_index": str(index),
                "case_key": case_key,
                "prediction_npz_relative_path": f"predictions/{case_key}.npz",
                "metadata_json_relative_path": metadata_relative,
                "prediction_npz_sha256": pred_sha,
                "source_hu_npz_path": f"/synthetic/{case_key}.npz",
                "source_container": "npz",
                "source_resolution_method": "locked_3d_filename_template",
                "source_bytes": "123",
                "source_shape": "64x256x256",
                "source_dtype": "int16",
            }
            raw_rows.append(raw_row)
            preflight_rows.append({
                key: value for key, value in raw_row.items()
                if key != "source_bytes"
            } | {"split": "test"})
            order.append(case_key)

            metadata_path = root / metadata_relative
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(metadata_path, {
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
                "npz_sha256": pred_sha,
                "test_labels_read": False,
                "test_labels_used_for_tuning": False,
                "threshold_search_on_test": False,
                "thresholds_used_for_raw_inference": False,
                "report_text_used": False,
                "training_run": False,
                "model_parameters_changed": False,
            })

        audit = verify_locked_test_case_identity(
            raw_headers, raw_rows,
            preflight_headers, preflight_rows,
            order, root,
        )
        if (
            audit["raw_rows_verified"] != EXPECTED_CASES
            or audit["preflight_split_test_verified"] != EXPECTED_CASES
            or audit["metadata_split_test_verified"] != EXPECTED_CASES
            or audit["raw_split_column_present"] is not False
        ):
            raise RuntimeError("Case-order schema self-test failed.")

    expected_modes = {
        (0, 0, False): "no_supervised_test_cases",
        (2, 0, False): "positive_only_exploratory",
        (0, 2, False): "single_class_negative_only_exploratory",
        (3, 20, False): "exploratory_ranking_only",
        (10, 20, True): "confirmatory",
    }

    for (positive, negative, threshold_available), expected in (
        expected_modes.items()
    ):
        observed = classify_evaluation_mode(
            "synthetic",
            positive,
            negative,
            threshold_available,
        )

        if observed != expected:
            raise RuntimeError("Evaluation-mode self-test failed.")

    print(
        "CANONICAL_3D_MEDICALNET_"
        "EVALUATION_ONLY_RUNNER_V1_2_SELF_TEST_PASSED"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        run_evaluation()


if __name__ == "__main__":
    main()
