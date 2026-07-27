#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Evaluation-only stage for locked corrected 2.5D HU-only Test predictions.

--preflight-only verifies the raw prediction lock and all prediction matrices without
opening case-level supervision. Full mode reuses the passed label-free preflight,
then reads Test supervision, excludes unlabeled/not-mentioned cases, applies only
four Validation-locked thresholds, computes all 17-target descriptive/ranking
results plus confirmatory four-target metrics and deterministic bootstrap CIs, and
locks the final evaluation. It never runs the model or searches Test thresholds.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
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

PHASE4 = phase4_root()
ROOT = PHASE4 / "05_modeling_17active_v2"
CANONICAL_RELEASE = ROOT / "07_releases" / "corrected_25d_hu_only_17active_v1_canonical"
CANONICAL_POINTER = ROOT / "07_releases" / "CURRENT_CANONICAL_CORRECTED_25D_HU_ONLY_17ACTIVE.json"
CANONICAL_LOCK = CANONICAL_RELEASE / "LOCK_MANIFEST.json"
CHECKPOINT = CANONICAL_RELEASE / "model" / "best_checkpoint.pt"
PROTOCOL_RELEASE = CANONICAL_RELEASE / "dependencies" / "canonical_corrected_25d_paired_protocol"
LOADER = PROTOCOL_RELEASE / "reference_code" / "phase4_smoke_hu_mask_6ch_loader_v3.py"
CASE_MANIFEST = PROTOCOL_RELEASE / "dependencies" / "fixed_25d_data" / "phase4_25d_case_manifest_17_v1.jsonl"
POLICY_CSV = CANONICAL_RELEASE / "dependencies" / "canonical_17_active_training_policy" / "policy" / "canonical_training_policy_17_active_v1.csv"

EVAL_PARENT = ROOT / "08_test_evaluation"
RAW_POINTER = EVAL_PARENT / "CURRENT_LOCKED_CORRECTED_25D_HU_ONLY_RAW_TEST_PREDICTIONS_17ACTIVE_V1_2.json"
EVAL_ROOT = EVAL_PARENT / "corrected_25d_hu_only_17active_test_v1_2"
RAW_LOCK = EVAL_ROOT / "RAW_PREDICTIONS_LOCK_MANIFEST_V1_2.json"
RAW_SUMMARY = EVAL_ROOT / "inference_only_summary_v1_2.json"
PREDICTIONS_CSV = EVAL_ROOT / "raw_predictions" / "aggregate" / "test_predictions_17active_v1_2.csv"
CASE_ORDER_CSV = EVAL_ROOT / "raw_predictions" / "aggregate" / "test_prediction_case_order_v1_2.csv"
LOGITS_NPY = EVAL_ROOT / "raw_predictions" / "aggregate" / "test_logits_17active_v1_2.npy"
PROBABILITIES_NPY = EVAL_ROOT / "raw_predictions" / "aggregate" / "test_probabilities_17active_v1_2.npy"

PREFLIGHT_ROOT = ROOT / "04_tests" / "corrected_25d_hu_only_test_evaluation_preflight_v1_2"
PREFLIGHT_SUMMARY = PREFLIGHT_ROOT / "corrected_25d_hu_only_test_evaluation_preflight_summary_v1_2.json"
PREFLIGHT_HASHES = PREFLIGHT_ROOT / "corrected_25d_hu_only_test_evaluation_preflight_sha256_v1_2.csv"

FINAL_ROOT = EVAL_ROOT / "final_metrics_v1_2"
ALL_METRICS_CSV = FINAL_ROOT / "test_metrics_all_17_targets_v1_2.csv"
CHECKPOINT_METRICS_CSV = FINAL_ROOT / "test_metrics_checkpoint_targets_v1_2.csv"
SUPERVISION_CSV = FINAL_ROOT / "test_supervision_inventory_v1_2.csv"
CASE_LEVEL_CSV = FINAL_ROOT / "test_case_level_evaluation_v1_2.csv"
PRIMARY_ERRORS_CSV = FINAL_ROOT / "test_primary_error_analysis_v1_2.csv"
FINAL_SUMMARY = FINAL_ROOT / "final_test_metrics_summary_v1_2.json"
FINAL_CHECKSUMS = FINAL_ROOT / "final_test_evaluation_sha256_v1_2.csv"
FINAL_LOCK = FINAL_ROOT / "FINAL_TEST_EVALUATION_LOCK_MANIFEST_V1_2.json"
SCRIPT_COPY = FINAL_ROOT / "scripts" / Path(__file__).name
FINAL_POINTER = EVAL_PARENT / "CURRENT_FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_17ACTIVE_V1_2.json"

REGISTRY_POINTER = EVAL_PARENT / "CURRENT_INVALID_CORRECTED_25D_TEST_ARTIFACTS_REGISTRY_V1_2.json"
REGISTRY_JSON = EVAL_PARENT / "invalid_artifacts_registry_v1_2" / "invalid_corrected_25d_test_artifacts_registry_v1_2.json"
PARITY_SMOKE_SUMMARY = ROOT / "04_tests" / "corrected_25d_hu_only_validation_parity_smoke_v1_2" / "corrected_25d_hu_only_validation_parity_smoke_summary_v1_2.json"

VERSION = "phase4_corrected_25d_hu_only_17active_final_test_evaluation_v1_2"
EXPECTED_CANONICAL_LOCK_SHA256 = "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
EXPECTED_CHECKPOINT_SHA256 = "9073421a481e1af5d32ec6fcb3589ddb50f6605505c0340c2430fc141d23f56d"
EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17
EXPECTED_SELECTED_WINDOWS_TOTAL = 9535
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42173
CI_LEVEL = 0.95
MIN_POSITIVES = 10
MIN_NEGATIVES = 20
MIN_PRIMARY_PROBABILITY_STD = 1e-6

TARGET_ORDER = [
    "ground_glass_opacity", "reticulation_or_fibrosis", "parenchymal_abnormality",
    "airway_abnormality", "attenuation_abnormality", "nodular_abnormality",
    "pleural_or_mediastinal_abnormality", "extra_pulmonary_report_abnormality",
    "honeycombing", "consolidation", "bronchiectasis", "emphysema",
    "nodule_or_mass", "pleural_effusion", "lymphadenopathy", "atelectasis",
    "mosaic_attenuation",
]
PRIMARY_TARGETS = ["ground_glass_opacity", "reticulation_or_fibrosis"]
CHECKPOINT_TARGETS = [
    "ground_glass_opacity", "reticulation_or_fibrosis",
    "parenchymal_abnormality", "bronchiectasis",
]
LOCKED_THRESHOLDS = {
    "ground_glass_opacity": 0.530285835266,
    "reticulation_or_fibrosis": 0.558169603348,
    "parenchymal_abnormality": 0.553962945938,
    "bronchiectasis": 0.043616846204,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_locked_release_file(path: Path, lock: dict[str, Any]) -> str:
    try:
        relative_path = path.relative_to(CANONICAL_RELEASE).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"Path is outside canonical release: {path}") from exc
    entries = {str(row["relative_path"]): str(row["sha256"]) for row in lock.get("files", [])}
    expected = entries.get(relative_path)
    if expected is None:
        raise RuntimeError(f"Canonical lock does not contain dependency: {relative_path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"Canonical locked dependency changed: {relative_path}")
    return actual


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def safe_ratio(a: float, b: float) -> float | None:
    return None if b == 0 else float(a / b)


def make_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        try:
            if path.is_file():
                path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            elif path.is_dir():
                path.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        except OSError:
            pass
    root.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def verify_recovery_prerequisites() -> dict[str, str]:
    registry_pointer = read_json(REGISTRY_POINTER)
    if registry_pointer.get("status") != "REGISTERED":
        raise RuntimeError("Invalid-artifact registry is not REGISTERED.")
    if registry_pointer.get("registry_sha256") != sha256_file(REGISTRY_JSON):
        raise RuntimeError("Invalid-artifact registry SHA256 mismatch.")
    registry = read_json(REGISTRY_JSON)
    if registry.get("status") != "INVALID_ARTIFACTS_REGISTERED":
        raise RuntimeError("Invalid-artifact registry status changed.")
    smoke = read_json(PARITY_SMOKE_SUMMARY)
    if smoke.get("status") != "PASSED":
        raise RuntimeError("Validation-parity smoke v1.2 is not PASSED.")
    if smoke.get("input_tensor_parity_passed") is not True:
        raise RuntimeError("Validation-parity smoke input parity failed.")
    if smoke.get("logit_parity_passed") is not True or smoke.get("attention_parity_passed") is not True:
        raise RuntimeError("Validation-parity smoke model-output parity failed.")
    if smoke.get("primary_non_degeneracy_passed") is not True:
        raise RuntimeError("Validation-parity smoke non-degeneracy failed.")
    return {
        "invalid_registry": sha256_file(REGISTRY_JSON),
        "validation_parity_smoke": sha256_file(PARITY_SMOKE_SUMMARY),
    }


def verify_canonical() -> dict[str, Any]:
    pointer = read_json(CANONICAL_POINTER)
    if pointer.get("status") != "CANONICAL":
        raise RuntimeError("Canonical model pointer is not CANONICAL.")
    if sha256_file(CANONICAL_LOCK) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Canonical lock hash changed.")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint hash changed.")
    lock = read_json(CANONICAL_LOCK)
    if int(lock.get("file_count", -1)) != 53:
        raise RuntimeError("Canonical locked-file count changed.")
    for row in lock.get("files", []):
        path = CANONICAL_RELEASE / row["relative_path"]
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"Canonical release file mismatch: {path}")
    dependency_hashes = {
        "loader": verify_locked_release_file(LOADER, lock),
        "case_manifest": verify_locked_release_file(CASE_MANIFEST, lock),
        "policy_csv": verify_locked_release_file(POLICY_CSV, lock),
    }
    if pointer.get("target_order") != TARGET_ORDER:
        raise RuntimeError("Target order changed.")
    if pointer.get("input_channels") != 3 or pointer.get("active_outputs") != 17:
        raise RuntimeError("Canonical model dimensions changed.")
    thresholds = pointer.get("locked_validation_thresholds", {})
    for target, expected in LOCKED_THRESHOLDS.items():
        if not math.isclose(float(thresholds.get(target, math.nan)), expected, abs_tol=5e-12, rel_tol=0.0):
            raise RuntimeError(f"Locked threshold changed: {target}")
    return {"pointer": pointer, "dependency_hashes": dependency_hashes}


def verify_raw_lock() -> tuple[dict[str, Any], str]:
    pointer = read_json(RAW_POINTER)
    if pointer.get("status") != "LOCKED" or Path(pointer.get("root", "")) != EVAL_ROOT:
        raise RuntimeError("Raw prediction pointer invalid.")
    raw_sha = sha256_file(RAW_LOCK)
    if pointer.get("raw_lock_manifest_sha256") != raw_sha:
        raise RuntimeError("Raw-lock hash mismatch.")
    lock = read_json(RAW_LOCK)
    if lock.get("status") != "LOCKED_RAW_CORRECTED_25D_HU_ONLY_TEST_PREDICTIONS_V1_2":
        raise RuntimeError("Raw lock status invalid.")
    if lock.get("hu_preprocessing_applied") is not True:
        raise RuntimeError("Raw lock does not confirm corrected HU preprocessing.")
    if lock.get("hu_scaled_range") != [0.0, 1.0]:
        raise RuntimeError("Raw lock HU scaled range changed.")
    if lock.get("primary_probability_non_degeneracy_passed") is not True:
        raise RuntimeError("Raw lock primary probability non-degeneracy gate failed.")
    if lock.get("validation_parity_smoke_sha256") != sha256_file(PARITY_SMOKE_SUMMARY):
        raise RuntimeError("Raw lock Validation-parity smoke provenance changed.")
    if lock.get("invalid_artifact_registry_sha256") != sha256_file(REGISTRY_JSON):
        raise RuntimeError("Raw lock invalid-artifact registry provenance changed.")
    if lock.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Raw lock checkpoint mismatch.")
    if int(lock.get("test_cases", -1)) != EXPECTED_CASES or int(lock.get("outputs", -1)) != EXPECTED_OUTPUTS:
        raise RuntimeError("Raw lock dimensions changed.")
    for row in lock.get("files", []):
        path = EVAL_ROOT / row["relative_path"]
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"Locked raw artifact changed: {path}")
    return lock, raw_sha


def load_raw_predictions() -> dict[str, Any]:
    logits = np.load(LOGITS_NPY, allow_pickle=False)
    probabilities = np.load(PROBABILITIES_NPY, allow_pickle=False)
    if logits.shape != (EXPECTED_CASES, EXPECTED_OUTPUTS) or probabilities.shape != logits.shape:
        raise RuntimeError("Raw prediction matrix shape changed.")
    if logits.dtype != np.float32 or probabilities.dtype != np.float32:
        raise RuntimeError("Raw prediction dtype changed.")
    if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite raw predictions.")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise RuntimeError("Probabilities outside [0,1].")
    case_keys = []
    selected_total = 0
    with CASE_ORDER_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != EXPECTED_CASES:
        raise RuntimeError("Case-order row count changed.")
    for expected_index, row in enumerate(rows):
        if int(row["row_index"]) != expected_index or row["split"] != "test":
            raise RuntimeError("Case-order index/split changed.")
        case_key = row["case_key"]
        if not case_key.startswith("CASE_") or case_key in case_keys:
            raise RuntimeError("Unsafe or duplicate case key.")
        case_keys.append(case_key)
        selected_total += int(row["selected_windows"])
    if selected_total != EXPECTED_SELECTED_WINDOWS_TOTAL:
        raise RuntimeError("Selected-window total changed.")
    primary_std = {
        target: float(probabilities[:, TARGET_ORDER.index(target)].astype(np.float64).std())
        for target in PRIMARY_TARGETS
    }
    primary_range = {
        target: float(np.ptp(probabilities[:, TARGET_ORDER.index(target)].astype(np.float64)))
        for target in PRIMARY_TARGETS
    }
    for target in PRIMARY_TARGETS:
        if primary_std[target] <= MIN_PRIMARY_PROBABILITY_STD:
            raise RuntimeError(f"Raw primary probabilities are degenerate for {target}: std={primary_std[target]}")
        if primary_range[target] <= MIN_PRIMARY_PROBABILITY_STD:
            raise RuntimeError(f"Raw primary probabilities have zero range for {target}: range={primary_range[target]}")
    raw_summary = read_json(RAW_SUMMARY)
    preprocessing = raw_summary.get("hu_preprocessing", {})
    if preprocessing.get("loader_normalize_hu_applied") is not True:
        raise RuntimeError("Raw inference summary does not confirm loader.normalize_hu.")
    if preprocessing.get("scaled_range") != [0.0, 1.0]:
        raise RuntimeError("Raw inference summary scaled range changed.")
    if raw_summary.get("primary_probability_non_degeneracy_passed") is not True:
        raise RuntimeError("Raw inference summary non-degeneracy gate failed.")
    return {
        "case_keys": case_keys,
        "logits": logits,
        "probabilities": probabilities,
        "selected_windows_total": selected_total,
        "primary_probability_std": primary_std,
        "primary_probability_range": primary_range,
        "raw_inference_summary": raw_summary,
    }


def build_preflight() -> dict[str, Any]:
    if FINAL_POINTER.exists() or FINAL_LOCK.exists() or FINAL_ROOT.exists():
        raise RuntimeError("Final evaluation output already exists; do not overwrite.")
    recovery_hashes = verify_recovery_prerequisites()
    canonical_info = verify_canonical()
    lock, raw_sha = verify_raw_lock()
    state = load_raw_predictions()
    raw_summary = read_json(RAW_SUMMARY)
    if raw_summary.get("case_level_test_labels_read") is not False:
        raise RuntimeError("Raw inference summary indicates Test-label read.")
    summary = {
        "version": VERSION, "generated_utc": utc_now(),
        "status": "PASSED_AWAITING_CORRECTED_25D_HU_ONLY_LABEL_EVALUATION",
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "raw_lock_sha256": raw_sha, "raw_locked_files": int(lock["file_count"]),
        "test_cases": len(state["case_keys"]), "outputs": EXPECTED_OUTPUTS,
        "selected_windows_total": state["selected_windows_total"],
        "primary_probability_std": state["primary_probability_std"],
        "primary_probability_range": state["primary_probability_range"],
        "hu_preprocessing_verified": True,
        "primary_probability_non_degeneracy_verified": True,
        "target_order": TARGET_ORDER, "locked_validation_thresholds": LOCKED_THRESHOLDS,
        "canonical_dependency_hashes": canonical_info["dependency_hashes"],
        "recovery_prerequisite_hashes": recovery_hashes,
        "case_manifest_path_reserved_for_full_evaluation": str(CASE_MANIFEST),
        "case_manifest_parsed": False, "case_level_test_labels_read": False,
        "model_inference_run": False, "threshold_search_on_test": False,
        "thresholds_changed": False, "model_parameters_changed": False,
        "report_text_used": False, "script_sha256": sha256_file(Path(__file__)),
    }
    return summary


def write_preflight(summary: dict[str, Any]) -> None:
    if PREFLIGHT_ROOT.exists():
        existing = read_json(PREFLIGHT_SUMMARY) if PREFLIGHT_SUMMARY.is_file() else None
        stable_keys = [
            "status", "canonical_lock_sha256", "checkpoint_sha256",
            "raw_lock_sha256", "raw_locked_files", "test_cases", "outputs",
            "selected_windows_total", "primary_probability_std",
            "primary_probability_range", "hu_preprocessing_verified",
            "primary_probability_non_degeneracy_verified", "target_order",
            "locked_validation_thresholds", "canonical_dependency_hashes",
            "recovery_prerequisite_hashes",
            "case_manifest_path_reserved_for_full_evaluation",
            "case_manifest_parsed", "case_level_test_labels_read",
            "model_inference_run", "threshold_search_on_test",
            "thresholds_changed", "model_parameters_changed",
            "report_text_used", "script_sha256",
        ]
        if isinstance(existing, dict) and all(existing.get(k) == summary.get(k) for k in stable_keys):
            print(f"Existing matching PASSED evaluation preflight reused: {PREFLIGHT_SUMMARY}")
            return
        raise RuntimeError(f"Evaluation preflight output already exists and differs: {PREFLIGHT_ROOT}")
    PREFLIGHT_ROOT.mkdir(parents=True, exist_ok=False)
    atomic_write_json(PREFLIGHT_SUMMARY, summary)
    rows = []
    for role, path in [
        ("canonical_pointer", CANONICAL_POINTER), ("canonical_lock", CANONICAL_LOCK),
        ("checkpoint", CHECKPOINT), ("loader", LOADER), ("case_manifest_reserved", CASE_MANIFEST),
        ("policy_csv_reserved", POLICY_CSV), ("raw_pointer", RAW_POINTER), ("raw_lock", RAW_LOCK),
        ("raw_summary", RAW_SUMMARY), ("logits", LOGITS_NPY), ("probabilities", PROBABILITIES_NPY),
        ("case_order", CASE_ORDER_CSV), ("invalid_registry", REGISTRY_JSON),
        ("validation_parity_smoke", PARITY_SMOKE_SUMMARY), ("script", Path(__file__)),
    ]:
        rows.append({"role": role, "absolute_path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    atomic_write_csv(PREFLIGHT_HASHES, rows, ["role", "absolute_path", "sha256", "bytes"])


def print_preflight(summary: dict[str, Any]) -> None:
    print("=" * 128)
    print(" Phase 4 — Corrected 2.5D HU-only Evaluation-only Preflight v1.2")
    print("=" * 128)
    print(f"Status                          : {summary['status']}")
    print(f"Canonical lock SHA256           : {summary['canonical_lock_sha256']}")
    print(f"Checkpoint SHA256               : {summary['checkpoint_sha256']}")
    print(f"Raw prediction lock SHA256      : {summary['raw_lock_sha256']}")
    print(f"Raw locked files                : {summary['raw_locked_files']}")
    print(f"Test cases / outputs            : {summary['test_cases']} / {summary['outputs']}")
    print(f"Selected windows total          : {summary['selected_windows_total']}")
    print("Case supervision parsed         : false")
    print("Case-level Test labels read     : false")
    print("Model inference run             : false")
    print("Threshold search on Test        : false")
    print("Thresholds changed              : false")
    print("Invalid artifacts registered    : true")
    print("Validation-parity smoke passed  : true")
    print("Corrected HU preprocessing      : verified")
    print(f"GGO probability std/range       : {summary['primary_probability_std']['ground_glass_opacity']:.12g} / {summary['primary_probability_range']['ground_glass_opacity']:.12g}")
    print(f"Retic probability std/range     : {summary['primary_probability_std']['reticulation_or_fibrosis']:.12g} / {summary['primary_probability_range']['reticulation_or_fibrosis']:.12g}")
    print(f"Preflight summary               : {PREFLIGHT_SUMMARY}")
    print("=" * 128)


def load_policy() -> dict[str, dict[str, Any]]:
    with POLICY_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 17 or [r["target"] for r in rows] != TARGET_ORDER:
        raise RuntimeError("Canonical policy target order/count changed.")
    by_target = {r["target"]: r for r in rows}
    modes = [r.get("loss_mode", "") for r in rows]
    if modes.count("masked_bce") != 10 or modes.count("nnpu") != 7:
        raise RuntimeError("Canonical policy loss-mode counts changed.")
    return by_target


def load_test_supervision() -> dict[str, dict[str, Any]]:
    loader = load_module(LOADER, "phase4_corrected_25d_loader_eval_v1")
    if not hasattr(loader, "resolve_supervision"):
        raise RuntimeError("Supervision resolver missing from locked loader.")
    records: dict[str, dict[str, Any]] = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    with CASE_MANIFEST.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            split = str(row.get("split", "")).lower()
            if split not in split_counts:
                raise RuntimeError(f"Unexpected split at line {line_number}: {split}")
            split_counts[split] += 1
            if split != "test":
                continue
            case_key = str(row.get("case_key", ""))
            if not case_key.startswith("CASE_") or case_key in records:
                raise RuntimeError(f"Unsafe/duplicate Test supervision: {case_key}")
            labels, masks, null_labels = loader.resolve_supervision(row)
            labels = np.asarray(labels, dtype=np.int8)
            masks = np.asarray(masks, dtype=np.int8)
            if labels.shape != (17,) or masks.shape != (17,):
                raise RuntimeError("Supervision width changed.")
            if not set(np.unique(masks)).issubset({0, 1}):
                raise RuntimeError("Invalid supervision mask.")
            records[case_key] = {"labels": labels, "masks": masks, "null_labels": int(null_labels)}
    if split_counts != {"train": 1393, "val": 298, "test": 301} or len(records) != 301:
        raise RuntimeError(f"Case-manifest split counts changed: {split_counts}")
    return records


def rankdata_average(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int64)
    positives = int(np.sum(labels == 1)); negatives = int(np.sum(labels == 0))
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata_average(np.asarray(scores, dtype=np.float64))
    rank_sum = float(ranks[labels == 1].sum())
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def binary_average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int64)
    positives = int(np.sum(labels == 1))
    if positives == 0 or int(np.sum(labels == 0)) == 0:
        return None
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    precision = tp / np.arange(1, len(sorted_labels) + 1)
    return float(np.sum(precision[sorted_labels == 1]) / positives)


def threshold_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = (np.asarray(probabilities, dtype=np.float64) >= threshold).astype(np.int64)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    sensitivity = safe_ratio(tp, tp + fn); specificity = safe_ratio(tn, tn + fp)
    bacc = None if sensitivity is None or specificity is None else float((sensitivity + specificity) / 2.0)
    ppv = safe_ratio(tp, tp + fp); npv = safe_ratio(tn, tn + fn)
    f1 = safe_ratio(2 * tp, 2 * tp + fp + fn)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "sensitivity": sensitivity,
            "specificity": specificity, "balanced_accuracy": bacc,
            "accuracy": safe_ratio(tp + tn, len(labels)), "ppv": ppv, "npv": npv, "f1": f1}


def percentile_interval(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    alpha = (1.0 - CI_LEVEL) / 2.0
    a = np.asarray(values, dtype=np.float64)
    return float(np.quantile(a, alpha)), float(np.quantile(a, 1.0 - alpha))


def bootstrap_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float, seed: int) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64); probabilities = np.asarray(probabilities, dtype=np.float64)
    pos = np.flatnonzero(labels == 1); neg = np.flatnonzero(labels == 0)
    if len(pos) == 0 or len(neg) == 0:
        return {"bootstrap_replicates_valid": 0}
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {k: [] for k in ["auroc", "auprc", "balanced_accuracy", "sensitivity", "specificity"]}
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        y = labels[sampled]; p = probabilities[sampled]
        auc = binary_auroc(y, p); ap = binary_average_precision(y, p); tm = threshold_metrics(y, p, threshold)
        if auc is not None: values["auroc"].append(auc)
        if ap is not None: values["auprc"].append(ap)
        for key in ["balanced_accuracy", "sensitivity", "specificity"]:
            if tm[key] is not None: values[key].append(float(tm[key]))
    result: dict[str, Any] = {"bootstrap_replicates_valid": len(values["auroc"])}
    for key, vals in values.items():
        low, high = percentile_interval(vals)
        result[f"{key}_ci_low"] = low; result[f"{key}_ci_high"] = high
    return result


def evaluate_targets(case_keys: list[str], probabilities: np.ndarray, supervision: dict[str, dict[str, Any]], policy: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows = []; inventory_rows = []
    for target_index, target in enumerate(TARGET_ORDER):
        masks = np.asarray([supervision[k]["masks"][target_index] for k in case_keys], dtype=np.int8)
        labels_all = np.asarray([supervision[k]["labels"][target_index] for k in case_keys], dtype=np.int8)
        indices = np.flatnonzero(masks == 1)
        labels = labels_all[indices]
        probs = probabilities[indices, target_index].astype(np.float64, copy=False)
        supervised = len(indices); positives = int(np.sum(labels == 1)); negatives = int(np.sum(labels == 0)); unlabeled = EXPECTED_CASES - supervised
        two_class = positives > 0 and negatives > 0
        auroc = binary_auroc(labels, probs) if two_class else None
        auprc = binary_average_precision(labels, probs) if two_class else None
        brier = float(np.mean((probs - labels) ** 2)) if supervised > 0 else None
        threshold = LOCKED_THRESHOLDS.get(target)
        tm = threshold_metrics(labels, probs, threshold) if threshold is not None and two_class else {}
        support_sufficient = positives >= MIN_POSITIVES and negatives >= MIN_NEGATIVES
        ci = bootstrap_metrics(labels, probs, threshold, BOOTSTRAP_SEED + target_index * 1009) if target in CHECKPOINT_TARGETS and support_sufficient and threshold is not None else {}
        loss_mode = policy[target].get("loss_mode", "")
        role = "primary" if target in PRIMARY_TARGETS else ("checkpoint_secondary" if target in CHECKPOINT_TARGETS else "exploratory")
        if target in CHECKPOINT_TARGETS and support_sufficient:
            status = "confirmatory_threshold_and_ranking"
        elif two_class:
            status = "exploratory_ranking_only"
        elif positives > 0 and negatives == 0:
            status = "positive_only_exploratory"
        elif supervised == 0:
            status = "no_supervised_test_cases"
        else:
            status = "single_class_exploratory"
        row = {
            "target_index": target_index, "target": target, "role": role, "loss_mode": loss_mode,
            "evaluation_status": status, "test_cases": EXPECTED_CASES, "supervised": supervised,
            "positive": positives, "negative": negatives, "unlabeled": unlabeled,
            "prevalence_among_supervised": safe_ratio(positives, supervised),
            "support_sufficient_for_confirmatory_metric": int(support_sufficient),
            "auroc": auroc, "auprc": auprc, "brier_score": brier,
            "locked_threshold": threshold, "threshold_source": "locked_validation_threshold" if threshold is not None else "not_available_pre_test",
            "tp": tm.get("tp"), "tn": tm.get("tn"), "fp": tm.get("fp"), "fn": tm.get("fn"),
            "sensitivity": tm.get("sensitivity"), "specificity": tm.get("specificity"),
            "balanced_accuracy": tm.get("balanced_accuracy"), "accuracy": tm.get("accuracy"),
            "ppv": tm.get("ppv"), "npv": tm.get("npv"), "f1": tm.get("f1"),
            "auroc_ci_low": ci.get("auroc_ci_low"), "auroc_ci_high": ci.get("auroc_ci_high"),
            "auprc_ci_low": ci.get("auprc_ci_low"), "auprc_ci_high": ci.get("auprc_ci_high"),
            "balanced_accuracy_ci_low": ci.get("balanced_accuracy_ci_low"), "balanced_accuracy_ci_high": ci.get("balanced_accuracy_ci_high"),
            "sensitivity_ci_low": ci.get("sensitivity_ci_low"), "sensitivity_ci_high": ci.get("sensitivity_ci_high"),
            "specificity_ci_low": ci.get("specificity_ci_low"), "specificity_ci_high": ci.get("specificity_ci_high"),
            "bootstrap_replicates_valid": ci.get("bootstrap_replicates_valid"),
            "not_mentioned_treated_as_negative": 0,
        }
        metric_rows.append(row)
        inventory_rows.append({k: row[k] for k in ["target_index", "target", "loss_mode", "test_cases", "supervised", "positive", "negative", "unlabeled", "evaluation_status"]})
    return metric_rows, inventory_rows


def build_case_outputs(case_keys: list[str], logits: np.ndarray, probabilities: np.ndarray, supervision: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []; errors = []
    for i, case_key in enumerate(case_keys):
        item = supervision[case_key]
        row: dict[str, Any] = {"row_index": i, "case_key": case_key, "split": "test", "null_label_count": item["null_labels"]}
        for t, target in enumerate(TARGET_ORDER):
            mask = int(item["masks"][t]); label = int(item["labels"][t]); probability = float(probabilities[i, t])
            row[f"mask__{target}"] = mask
            row[f"label__{target}"] = label if mask == 1 else ""
            row[f"logit__{target}"] = float(logits[i, t])
            row[f"probability__{target}"] = probability
            threshold = LOCKED_THRESHOLDS.get(target)
            if threshold is not None:
                prediction = int(probability >= threshold)
                row[f"prediction__{target}"] = prediction
                if mask == 1:
                    error_class = "TP" if label == 1 and prediction == 1 else "TN" if label == 0 and prediction == 0 else "FP" if label == 0 else "FN"
                    row[f"error_class__{target}"] = error_class
                    if target in PRIMARY_TARGETS and error_class in {"FP", "FN"}:
                        errors.append({"row_index": i, "case_key": case_key, "target": target, "label": label, "prediction": prediction, "probability": probability, "threshold": threshold, "error_class": error_class})
                else:
                    row[f"error_class__{target}"] = ""
        rows.append(row)
    return rows, errors


def mean_available(rows: list[dict[str, Any]], targets: list[str], key: str) -> float | None:
    values = [float(next(r[key] for r in rows if r["target"] == t)) for t in targets if next(r[key] for r in rows if r["target"] == t) is not None]
    return float(np.mean(values)) if len(values) == len(targets) else None


def build_file_manifest(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != FINAL_LOCK:
            rows.append({"relative_path": path.relative_to(root).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return rows


def run_evaluation() -> None:
    preflight = build_preflight()
    write_preflight(preflight)
    current = read_json(PREFLIGHT_SUMMARY)
    if current.get("raw_lock_sha256") != sha256_file(RAW_LOCK):
        raise RuntimeError("Raw lock changed after preflight.")
    prediction_state = load_raw_predictions()
    supervision = load_test_supervision()
    if set(prediction_state["case_keys"]) != set(supervision):
        raise RuntimeError("Prediction/supervision case sets differ.")
    policy = load_policy()
    metrics, inventory = evaluate_targets(prediction_state["case_keys"], prediction_state["probabilities"], supervision, policy)
    case_rows, error_rows = build_case_outputs(prediction_state["case_keys"], prediction_state["logits"], prediction_state["probabilities"], supervision)
    checkpoint_rows = [r for r in metrics if r["target"] in CHECKPOINT_TARGETS]

    primary_bacc = mean_available(metrics, PRIMARY_TARGETS, "balanced_accuracy")
    primary_auroc = mean_available(metrics, PRIMARY_TARGETS, "auroc")
    primary_auprc = mean_available(metrics, PRIMARY_TARGETS, "auprc")
    macro4_bacc = mean_available(metrics, CHECKPOINT_TARGETS, "balanced_accuracy")
    macro4_auroc = mean_available(metrics, CHECKPOINT_TARGETS, "auroc")
    macro4_auprc = mean_available(metrics, CHECKPOINT_TARGETS, "auprc")

    FINAL_ROOT.mkdir(parents=True, exist_ok=False)
    SCRIPT_COPY.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), SCRIPT_COPY)
    atomic_write_csv(ALL_METRICS_CSV, metrics, list(metrics[0]))
    atomic_write_csv(CHECKPOINT_METRICS_CSV, checkpoint_rows, list(checkpoint_rows[0]))
    atomic_write_csv(SUPERVISION_CSV, inventory, list(inventory[0]))
    atomic_write_csv(CASE_LEVEL_CSV, case_rows, list(case_rows[0]))
    atomic_write_csv(PRIMARY_ERRORS_CSV, error_rows, list(error_rows[0]) if error_rows else ["row_index", "case_key", "target", "label", "prediction", "probability", "threshold", "error_class"])

    summary = {
        "version": VERSION, "generated_utc": utc_now(), "status": "FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_LOCKED",
        "evaluation_scope": "fixed internal 301-case Test split; post-hoc project evaluation, not an external untouched cohort",
        "model": {"selected_model": "HU-only", "input_channels": 3, "outputs": 17, "selected_epoch": 11,
                  "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256},
        "target_policy": {"active_outputs": 17, "masked_bce": 10, "nnpu": 7, "disabled": 0,
                          "not_mentioned_treated_as_negative": False, "mosaic_attenuation_active_nnpu": True},
        "test": {
            "cases": EXPECTED_CASES,
            "selected_windows_total": prediction_state["selected_windows_total"],
            "raw_lock_sha256": preflight["raw_lock_sha256"],
            "primary_probability_std": prediction_state["primary_probability_std"],
            "primary_probability_range": prediction_state["primary_probability_range"],
            "corrected_hu_preprocessing_verified": True,
        },
        "locked_validation_thresholds": LOCKED_THRESHOLDS,
        "canonical_dependency_hashes": preflight["canonical_dependency_hashes"],
        "recovery_provenance": {
            "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
            "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
            "supersedes_invalid_raw_lock_sha256": "cef0f614d5a0d12d6e90230e45f33f1065d2e5be507f85c13c338c7e4fa3232b",
            "supersedes_invalid_final_lock_sha256": "61eb5d9c5fe3e030a7b96864356083865408c10ff92adf0205f4f6588939a072",
        },
        "primary_summary": {"targets": PRIMARY_TARGETS, "mean_balanced_accuracy": primary_bacc,
                            "mean_auroc": primary_auroc, "mean_auprc": primary_auprc},
        "checkpoint_macro_summary": {"targets": CHECKPOINT_TARGETS, "macro_balanced_accuracy": macro4_bacc,
                                     "macro_auroc": macro4_auroc, "macro_auprc": macro4_auprc},
        "per_target_metrics": {r["target"]: r for r in metrics},
        "protocol_integrity": {"raw_predictions_changed": False, "model_inference_during_evaluation": False,
                               "threshold_search_on_test": False, "thresholds_changed": False,
                               "model_parameters_changed": False, "report_text_used": False,
                               "case_level_test_labels_first_read_in_evaluation_only": True},
    }
    atomic_write_json(FINAL_SUMMARY, summary)
    checksum_rows = []
    for role, path in [
        ("all_metrics", ALL_METRICS_CSV), ("checkpoint_metrics", CHECKPOINT_METRICS_CSV),
        ("supervision_inventory", SUPERVISION_CSV), ("case_level", CASE_LEVEL_CSV),
        ("primary_errors", PRIMARY_ERRORS_CSV), ("summary", FINAL_SUMMARY), ("script", SCRIPT_COPY),
    ]:
        checksum_rows.append({"role": role, "relative_path": path.relative_to(FINAL_ROOT).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    atomic_write_csv(FINAL_CHECKSUMS, checksum_rows, ["role", "relative_path", "sha256", "bytes"])
    manifest_rows = build_file_manifest(FINAL_ROOT)
    lock = {"version": VERSION, "generated_utc": utc_now(), "status": "LOCKED_FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_V1_2",
            "root": str(FINAL_ROOT), "file_count": len(manifest_rows), "total_bytes": sum(int(r["bytes"]) for r in manifest_rows),
            "files": manifest_rows, "raw_lock_sha256": preflight["raw_lock_sha256"],
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "test_cases": EXPECTED_CASES,
            "target_order": TARGET_ORDER, "threshold_search_on_test": False, "model_inference_during_evaluation": False,
            "corrected_hu_preprocessing_verified": True,
            "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
            "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
            "report_text_used": False}
    atomic_write_json(FINAL_LOCK, lock)
    final_lock_sha = sha256_file(FINAL_LOCK)
    pointer = {"version": VERSION, "generated_utc": utc_now(), "status": "FINAL_LOCKED",
               "root": str(FINAL_ROOT), "final_lock_manifest": str(FINAL_LOCK), "final_lock_manifest_sha256": final_lock_sha,
               "summary": str(FINAL_SUMMARY), "all_metrics_csv": str(ALL_METRICS_CSV),
               "checkpoint_metrics_csv": str(CHECKPOINT_METRICS_CSV), "raw_lock_sha256": preflight["raw_lock_sha256"],
               "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "test_cases": EXPECTED_CASES,
               "primary_mean_balanced_accuracy": primary_bacc, "checkpoint_macro_balanced_accuracy_4": macro4_bacc,
               "corrected_hu_preprocessing_verified": True,
               "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
               "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
               "next_action": "BUILD_AND_PREFLIGHT_CORRECTED_3D_17ACTIVE_MODEL"}
    atomic_write_json(FINAL_POINTER, pointer)
    make_read_only(FINAL_ROOT)
    FINAL_POINTER.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    print("=" * 128)
    print(" Phase 4 — Final Corrected 2.5D HU-only 17-Active Test Evaluation Summary v1.2")
    print("=" * 128)
    print("Status                          : FINAL_CORRECTED_25D_HU_ONLY_TEST_EVALUATION_LOCKED")
    print(f"Test cases                      : {EXPECTED_CASES}")
    print(f"Primary mean BAcc / AUROC       : {primary_bacc:.12f} / {primary_auroc:.12f}")
    print(f"Checkpoint macro BAcc-4/AUROC-4 : {macro4_bacc:.12f} / {macro4_auroc:.12f}")
    print(f"Final locked files              : {len(manifest_rows)}")
    print(f"FINAL LOCK SHA256               : {final_lock_sha}")
    print("Threshold search on Test        : false")
    print("Model inference during eval     : false")
    print("Not-mentioned as negative       : false")
    print("Corrected HU preprocessing      : verified")
    print(f"Final pointer                   : {FINAL_POINTER}")
    print("-" * 128)
    print(" Target | Status | Sup | Pos | Neg | BAcc | AUROC | AUPRC")
    print("-" * 128)
    for row in metrics:
        bacc_text = "NA" if row["balanced_accuracy"] is None else f"{float(row['balanced_accuracy']):.6f}"
        auroc_text = "NA" if row["auroc"] is None else f"{float(row['auroc']):.6f}"
        auprc_text = "NA" if row["auprc"] is None else f"{float(row['auprc']):.6f}"
        print(
            f" {row['target']} | {row['evaluation_status']} | "
            f"{row['supervised']} | {row['positive']} | {row['negative']} | "
            f"{bacc_text} | {auroc_text} | {auprc_text}"
        )
    print("=" * 128)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        summary = build_preflight()
        write_preflight(summary)
        print_preflight(summary)
        return
    run_evaluation()


if __name__ == "__main__":
    main()
