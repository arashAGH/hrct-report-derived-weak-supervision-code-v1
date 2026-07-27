#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Inference-only and immutable raw-prediction lock for the corrected 2.5D HU-only model.

--preflight-only verifies the canonical 17-active model, reconstructs it strictly,
checks the 301-case Test image inventory, and does not read case-level Test labels.

Full mode runs one deterministic image-only pass over the fixed 301-case Test split,
saves 17 logits/probabilities and Attention-MIL outputs, and locks every raw artifact
before any label-aware evaluation.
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
import time

import numpy as np
import torch
from torchvision.models import efficientnet_b3

sys.dont_write_bytecode = True

PHASE4 = phase4_root()
ROOT = PHASE4 / "05_modeling_17active_v2"
CANONICAL_RELEASE = ROOT / "07_releases" / "corrected_25d_hu_only_17active_v1_canonical"
CANONICAL_POINTER = ROOT / "07_releases" / "CURRENT_CANONICAL_CORRECTED_25D_HU_ONLY_17ACTIVE.json"
CANONICAL_LOCK = CANONICAL_RELEASE / "LOCK_MANIFEST.json"
MODEL_CARD = CANONICAL_RELEASE / "CANONICAL_MODEL_CARD.json"
CHECKPOINT = CANONICAL_RELEASE / "model" / "best_checkpoint.pt"
TRAINER = CANONICAL_RELEASE / "code" / "phase4_train_corrected_paired_end_to_end_17active_v1.py"
PROTOCOL_RELEASE = CANONICAL_RELEASE / "dependencies" / "canonical_corrected_25d_paired_protocol"
LOADER = PROTOCOL_RELEASE / "reference_code" / "phase4_smoke_hu_mask_6ch_loader_v3.py"
VALID_TRIPLETS = PROTOCOL_RELEASE / "dependencies" / "fixed_25d_data" / "phase4_25d_valid_triplets_v1.csv"

PREFLIGHT_ROOT = ROOT / "04_tests" / "corrected_25d_hu_only_test_inference_preflight_v1_2"
PREFLIGHT_SUMMARY = PREFLIGHT_ROOT / "corrected_25d_hu_only_test_inference_preflight_summary_v1_2.json"
PREFLIGHT_HASHES = PREFLIGHT_ROOT / "corrected_25d_hu_only_test_inference_preflight_sha256_v1_2.csv"

EVAL_PARENT = ROOT / "08_test_evaluation"
EVAL_ROOT = EVAL_PARENT / "corrected_25d_hu_only_17active_test_v1_2"
RAW_CASE_ROOT = EVAL_ROOT / "raw_predictions" / "cases"
AGGREGATE_ROOT = EVAL_ROOT / "raw_predictions" / "aggregate"
PROVENANCE_ROOT = EVAL_ROOT / "provenance"
SCRIPT_COPY = EVAL_ROOT / "scripts" / Path(__file__).name
RUN_PLAN = PROVENANCE_ROOT / "inference_only_run_plan_v1_2.json"
SUMMARY = EVAL_ROOT / "inference_only_summary_v1_2.json"
RAW_LOCK = EVAL_ROOT / "RAW_PREDICTIONS_LOCK_MANIFEST_V1_2.json"
RAW_POINTER = EVAL_PARENT / "CURRENT_LOCKED_CORRECTED_25D_HU_ONLY_RAW_TEST_PREDICTIONS_17ACTIVE_V1_2.json"
PREDICTIONS_CSV = AGGREGATE_ROOT / "test_predictions_17active_v1_2.csv"
BINARY_CSV = AGGREGATE_ROOT / "test_locked_threshold_predictions_v1_2.csv"
CASE_ORDER_CSV = AGGREGATE_ROOT / "test_prediction_case_order_v1_2.csv"
LOGITS_NPY = AGGREGATE_ROOT / "test_logits_17active_v1_2.npy"
PROBABILITIES_NPY = AGGREGATE_ROOT / "test_probabilities_17active_v1_2.npy"

REGISTRY_POINTER = EVAL_PARENT / "CURRENT_INVALID_CORRECTED_25D_TEST_ARTIFACTS_REGISTRY_V1_2.json"
REGISTRY_JSON = EVAL_PARENT / "invalid_artifacts_registry_v1_2" / "invalid_corrected_25d_test_artifacts_registry_v1_2.json"
PARITY_SMOKE_SUMMARY = ROOT / "04_tests" / "corrected_25d_hu_only_validation_parity_smoke_v1_2" / "corrected_25d_hu_only_validation_parity_smoke_summary_v1_2.json"

VERSION = "phase4_corrected_25d_hu_only_17active_test_inference_only_v1_2"
EXPECTED_CANONICAL_LOCK_SHA256 = "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
EXPECTED_CHECKPOINT_SHA256 = "9073421a481e1af5d32ec6fcb3589ddb50f6605505c0340c2430fc141d23f56d"
EXPECTED_TRAINER_SHA256 = "c14c1fa972f7e6e911fd568073254af520c028be310ce141e063b2782905a465"
EXPECTED_CASES = 301
EXPECTED_TRIPLETS = 11079
EXPECTED_SELECTED_WINDOWS_TOTAL = 9535
EXPECTED_RAW_LOCKED_FILES = 610
EXPECTED_OUTPUTS = 17
EXPECTED_INPUT_CHANNELS = 3
EXPECTED_EPOCH = 11
REQUESTED_WINDOWS = 32
IMAGE_HEIGHT = 384
IMAGE_WIDTH = 384
PROGRESS_INTERVAL = 10
MIN_PRIMARY_PROBABILITY_STD = 1e-6
HU_LOW = -1000.0
HU_HIGH = 400.0

TARGET_ORDER = [
    "ground_glass_opacity", "reticulation_or_fibrosis", "parenchymal_abnormality",
    "airway_abnormality", "attenuation_abnormality", "nodular_abnormality",
    "pleural_or_mediastinal_abnormality", "extra_pulmonary_report_abnormality",
    "honeycombing", "consolidation", "bronchiectasis", "emphysema",
    "nodule_or_mass", "pleural_effusion", "lymphadenopathy", "atelectasis",
    "mosaic_attenuation",
]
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
REQUIRED_TRIPLET_COLUMNS = {
    "case_key", "split", "triplet_index", "previous_slice_index",
    "center_slice_index", "next_slice_index", "image_volume_path",
    "cache_slice_count",
}
FORBIDDEN_COLUMN_FRAGMENTS = {
    "label", "supervision", "report", "patient", "accession", "ground_truth",
    "weak_label",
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
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.save(f, array, allow_pickle=False)
    os.replace(tmp, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", suffix=".npz", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def choose_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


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


def verify_release() -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    pointer = read_json(CANONICAL_POINTER)
    if pointer.get("status") != "CANONICAL":
        raise RuntimeError("Canonical pointer is not CANONICAL.")
    if Path(pointer.get("release_root", "")) != CANONICAL_RELEASE:
        raise RuntimeError("Canonical release path changed.")
    if sha256_file(CANONICAL_LOCK) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Canonical lock SHA256 changed.")
    if pointer.get("lock_manifest_sha256") != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Pointer canonical-lock hash changed.")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Selected checkpoint hash changed.")
    if sha256_file(TRAINER) != EXPECTED_TRAINER_SHA256:
        raise RuntimeError("Corrected trainer hash changed.")
    lock = read_json(CANONICAL_LOCK)
    if int(lock.get("file_count", -1)) != 53:
        raise RuntimeError("Canonical locked-file count changed.")
    for row in lock.get("files", []):
        path = CANONICAL_RELEASE / row["relative_path"]
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"Canonical release file mismatch: {path}")
    dependency_hashes = {
        "loader": verify_locked_release_file(LOADER, lock),
        "valid_triplets": verify_locked_release_file(VALID_TRIPLETS, lock),
    }
    card = read_json(MODEL_CARD)
    architecture = card.get("architecture", {})
    policy = card.get("training_policy", {})
    selection = card.get("selection", {})
    if card.get("status") != "CANONICAL":
        raise RuntimeError("Model card is not CANONICAL.")
    if architecture.get("input_channels") != 3 or architecture.get("outputs") != 17:
        raise RuntimeError("Canonical model dimensions changed.")
    if architecture.get("target_order") != TARGET_ORDER:
        raise RuntimeError("Canonical target order changed.")
    if selection.get("selected_epoch") != EXPECTED_EPOCH or selection.get("selected_model") != "HU-only":
        raise RuntimeError("Canonical model selection changed.")
    if policy.get("masked_bce_targets") != 10 or policy.get("nnpu_targets") != 7 or policy.get("disabled_targets") != 0:
        raise RuntimeError("Canonical loss-mode counts changed.")
    thresholds = pointer.get("locked_validation_thresholds", {})
    for target, expected in LOCKED_THRESHOLDS.items():
        if not math.isclose(float(thresholds.get(target, math.nan)), expected, abs_tol=5e-12, rel_tol=0.0):
            raise RuntimeError(f"Locked threshold changed: {target}")
    return pointer, card, dependency_hashes


def load_test_triplets() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    row_count = 0
    with VALID_TRIPLETS.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_TRIPLET_COLUMNS - columns
        if missing:
            raise RuntimeError(f"Triplet columns missing: {sorted(missing)}")
        lowered = [c.lower() for c in columns]
        for fragment in FORBIDDEN_COLUMN_FRAGMENTS:
            if any(fragment in c for c in lowered):
                raise RuntimeError(f"Label-like column forbidden in inference input: {fragment}")
        for row in reader:
            if str(row["split"]).strip().lower() != "test":
                continue
            case_key = str(row["case_key"])
            if not case_key.startswith("CASE_"):
                raise RuntimeError(f"Unsafe case key: {case_key}")
            item = {
                "case_key": case_key,
                "triplet_index": int(row["triplet_index"]),
                "previous_slice_index": int(row["previous_slice_index"]),
                "center_slice_index": int(row["center_slice_index"]),
                "next_slice_index": int(row["next_slice_index"]),
                "image_volume_path": str(row["image_volume_path"]),
                "cache_slice_count": int(row["cache_slice_count"]),
            }
            groups.setdefault(case_key, []).append(item)
            row_count += 1
    if len(groups) != EXPECTED_CASES or row_count != EXPECTED_TRIPLETS:
        raise RuntimeError(f"Test inventory changed: cases={len(groups)}, triplets={row_count}")
    selected_total = 0
    for case_key, rows in groups.items():
        rows.sort(key=lambda x: x["triplet_index"])
        if len({r["triplet_index"] for r in rows}) != len(rows):
            raise RuntimeError(f"Duplicate Test triplet: {case_key}")
        volume_paths = {r["image_volume_path"] for r in rows}
        depths = {r["cache_slice_count"] for r in rows}
        if len(volume_paths) != 1 or len(depths) != 1:
            raise RuntimeError(f"Inconsistent case geometry: {case_key}")
        depth = next(iter(depths))
        for r in rows:
            idx = [r["previous_slice_index"], r["center_slice_index"], r["next_slice_index"]]
            if not (0 <= idx[0] < idx[1] < idx[2] < depth):
                raise RuntimeError(f"Invalid triplet bounds: {case_key}")
        selected_total += min(REQUESTED_WINDOWS, len(rows))
    if selected_total != EXPECTED_SELECTED_WINDOWS_TOTAL:
        raise RuntimeError(f"Selected-window total changed: {selected_total}")
    return groups, {
        "test_cases": len(groups), "test_triplets": row_count,
        "selected_windows_total": selected_total,
        "selected_windows_min": min(min(REQUESTED_WINDOWS, len(v)) for v in groups.values()),
        "selected_windows_max": max(min(REQUESTED_WINDOWS, len(v)) for v in groups.values()),
    }


def load_checkpoint() -> dict[str, Any]:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise RuntimeError("Checkpoint payload invalid.")
    epoch = int(payload.get("best_epoch", payload.get("epoch", -1)))
    if epoch != EXPECTED_EPOCH:
        raise RuntimeError(f"Selected epoch changed: {epoch}")
    if payload.get("test_used") is not False or payload.get("report_text_used") is not False:
        raise RuntimeError("Checkpoint metadata indicates forbidden Test/report use.")
    return payload


def reconstruct_model(loader, trainer, payload: dict[str, Any]) -> torch.nn.Module:
    for symbol in ["normalize_hu_tensor", "load_hu_volume", "deterministic_even_indices"]:
        if not hasattr(loader, symbol):
            raise RuntimeError(f"Loader symbol missing: {symbol}")
    for symbol in ["IndependentGatedAttentionMIL", "EndToEndEfficientNetMIL"]:
        if not hasattr(trainer, symbol):
            raise RuntimeError(f"Trainer symbol missing: {symbol}")
    backbone = efficientnet_b3(weights=None)
    mil = trainer.IndependentGatedAttentionMIL()
    model = trainer.EndToEndEfficientNetMIL(backbone=backbone, mil=mil, input_channels=3)
    incompatible = model.load_state_dict(payload["model_state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("Strict state-dict loading failed.")
    model.eval()
    if len(model.mil.heads) != EXPECTED_OUTPUTS or model.input_channels != EXPECTED_INPUT_CHANNELS:
        raise RuntimeError("Reconstructed model dimensions changed.")
    return model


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
        raise RuntimeError("Validation-parity smoke did not confirm input parity.")
    if smoke.get("logit_parity_passed") is not True or smoke.get("attention_parity_passed") is not True:
        raise RuntimeError("Validation-parity smoke did not confirm model-output parity.")
    if smoke.get("primary_non_degeneracy_passed") is not True:
        raise RuntimeError("Validation-parity smoke primary outputs are degenerate.")
    if smoke.get("test_images_read") is not False or smoke.get("case_level_test_labels_read") is not False:
        raise RuntimeError("Validation-parity smoke metadata indicates Test use.")
    return {
        "invalid_registry": sha256_file(REGISTRY_JSON),
        "validation_parity_smoke": sha256_file(PARITY_SMOKE_SUMMARY),
    }


def build_preflight(require_output_absent: bool) -> dict[str, Any]:
    if RAW_POINTER.exists():
        raise RuntimeError(f"Raw prediction pointer already exists: {RAW_POINTER}")
    if require_output_absent and EVAL_ROOT.exists():
        raise RuntimeError(f"Planned output already exists: {EVAL_ROOT}")
    recovery_hashes = verify_recovery_prerequisites()
    pointer, card, dependency_hashes = verify_release()
    groups, inventory = load_test_triplets()
    loader = load_module(LOADER, "phase4_corrected_25d_loader_test_v1")
    trainer = load_module(TRAINER, "phase4_corrected_25d_trainer_test_v1")
    payload = load_checkpoint()
    model = reconstruct_model(loader, trainer, payload)
    device = choose_device()
    if device.type != "mps":
        raise RuntimeError(f"MPS required for locked inference; found {device}")
    free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gib < 1.0:
        raise RuntimeError("Insufficient free disk.")
    summary = {
        "version": VERSION, "generated_utc": utc_now(),
        "status": "PASSED_AWAITING_CORRECTED_25D_HU_ONLY_TEST_INFERENCE",
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "selected_model": "HU-only", "input_channels": 3, "outputs": 17,
        "selected_epoch": EXPECTED_EPOCH, "target_order": TARGET_ORDER,
        "locked_validation_thresholds": LOCKED_THRESHOLDS,
        "canonical_dependency_hashes": dependency_hashes,
        "recovery_prerequisite_hashes": recovery_hashes,
        "hu_preprocessing_contract": {
            "raw_dtype": "int16", "clip_low_hu": HU_LOW, "clip_high_hu": HU_HIGH,
            "scaled_range": [0.0, 1.0], "loader_normalize_hu_required": True,
            "imagenet_normalization_inside_model": True,
        },
        "test_cases": inventory["test_cases"], "test_triplets": inventory["test_triplets"],
        "selected_windows_total": inventory["selected_windows_total"],
        "model_parameters": sum(int(p.numel()) for p in model.parameters()),
        "device": str(device), "free_disk_gib": free_gib,
        "training_run": False, "images_read": False, "report_text_read": False,
        "case_level_test_labels_read": False, "test_inference_run": False,
        "threshold_search_on_test": False, "model_parameters_changed": False,
        "planned_output": str(EVAL_ROOT),
        "script_sha256": sha256_file(Path(__file__)),
    }
    del model, payload, trainer, loader, groups, pointer, card
    return summary


def write_preflight(summary: dict[str, Any]) -> None:
    if PREFLIGHT_ROOT.exists():
        existing = read_json(PREFLIGHT_SUMMARY) if PREFLIGHT_SUMMARY.is_file() else None
        stable_keys = [
            "status", "canonical_lock_sha256", "checkpoint_sha256",
            "selected_model", "input_channels", "outputs", "selected_epoch",
            "target_order", "locked_validation_thresholds", "test_cases",
            "test_triplets", "selected_windows_total", "device",
            "training_run", "images_read", "report_text_read",
            "case_level_test_labels_read", "test_inference_run",
            "threshold_search_on_test", "model_parameters_changed",
            "planned_output", "script_sha256",
        ]
        if isinstance(existing, dict) and all(existing.get(k) == summary.get(k) for k in stable_keys):
            print(f"Existing matching PASSED inference preflight reused: {PREFLIGHT_SUMMARY}")
            return
        raise RuntimeError(f"Preflight output already exists and differs: {PREFLIGHT_ROOT}")
    PREFLIGHT_ROOT.mkdir(parents=True, exist_ok=False)
    atomic_write_json(PREFLIGHT_SUMMARY, summary)
    rows = []
    for role, path in [
        ("canonical_pointer", CANONICAL_POINTER), ("canonical_lock", CANONICAL_LOCK),
        ("model_card", MODEL_CARD), ("checkpoint", CHECKPOINT), ("trainer", TRAINER),
        ("loader", LOADER), ("valid_triplets", VALID_TRIPLETS), ("script", Path(__file__)),
    ]:
        rows.append({"role": role, "absolute_path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    atomic_write_csv(PREFLIGHT_HASHES, rows, ["role", "absolute_path", "sha256", "bytes"])


def print_preflight(summary: dict[str, Any]) -> None:
    print("=" * 128)
    print(" Phase 4 — Corrected 2.5D HU-only Test Inference-only Preflight v1.2")
    print("=" * 128)
    print(f"Status                          : {summary['status']}")
    print(f"Canonical lock SHA256           : {summary['canonical_lock_sha256']}")
    print(f"Checkpoint SHA256               : {summary['checkpoint_sha256']}")
    print(f"Locked triplet SHA256          : {summary['canonical_dependency_hashes']['valid_triplets']}")
    print("Selected model                  : HU-only, 3 channels, 17 outputs")
    print(f"Selected epoch                  : {summary['selected_epoch']}")
    print(f"Test cases / triplets           : {summary['test_cases']} / {summary['test_triplets']}")
    print(f"Selected windows total          : {summary['selected_windows_total']}")
    print(f"Device                          : {summary['device']}")
    print(f"Free disk                       : {summary['free_disk_gib']:.3f} GiB")
    print("Training run                    : false")
    print("Images read                     : false")
    print("Report text read                : false")
    print("Case-level Test labels read     : false")
    print("Test inference run              : false")
    print("Threshold search on Test        : false")
    print("Invalid artifacts registered    : true")
    print("Validation-parity smoke passed  : true")
    print("HU normalize_hu required        : true")
    print(f"Preflight summary               : {PREFLIGHT_SUMMARY}")
    print("=" * 128)


def selected_rows(loader, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positions = loader.deterministic_even_indices(len(rows), REQUESTED_WINDOWS)
    return [rows[i] for i in positions]


def case_paths(case_key: str) -> tuple[Path, Path]:
    return RAW_CASE_ROOT / f"{case_key}.npz", RAW_CASE_ROOT / f"{case_key}.json"


def validate_existing_case(case_key: str, expected_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    npz_path, meta_path = case_paths(case_key)
    if not npz_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = read_json(meta_path)
        if meta.get("case_key") != case_key or meta.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
            return None
        preprocessing = meta.get("hu_preprocessing", {})
        if preprocessing.get("loader_normalize_hu_applied") is not True:
            return None
        if preprocessing.get("scaled_range") != [0.0, 1.0]:
            return None
        if meta.get("target_order") != TARGET_ORDER or int(meta.get("selected_windows", -1)) != len(expected_rows):
            return None
        if meta.get("npz_sha256") != sha256_file(npz_path):
            return None
        with np.load(npz_path, allow_pickle=False) as data:
            required = {"logits", "probabilities", "attention_weights", "triplet_index", "previous_slice_index", "center_slice_index", "next_slice_index"}
            if set(data.files) != required:
                return None
            if data["logits"].shape != (17,) or data["probabilities"].shape != (17,):
                return None
            if data["attention_weights"].shape != (len(expected_rows),):
                return None
            if list(data["triplet_index"].astype(int)) != [r["triplet_index"] for r in expected_rows]:
                return None
        return meta
    except Exception:
        return None


def infer_case(
    model,
    loader,
    device: torch.device,
    case_key: str,
    rows: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
    volume_path = Path(rows[0]["image_volume_path"])
    volume = loader.load_hu_volume(volume_path)
    if tuple(volume.shape[1:]) != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise RuntimeError(f"Unexpected HU geometry: {case_key}, {volume.shape}")
    depth = int(rows[0]["cache_slice_count"])
    if int(volume.shape[0]) != depth:
        raise RuntimeError(f"HU depth changed: {case_key}")

    images = np.empty((len(rows), 3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
    raw_min = math.inf
    raw_max = -math.inf
    normalized_min = math.inf
    normalized_max = -math.inf

    for i, row in enumerate(rows):
        indices = [
            int(row["previous_slice_index"]),
            int(row["center_slice_index"]),
            int(row["next_slice_index"]),
        ]
        raw_triplet = np.asarray(volume[indices], dtype=np.int16)
        normalized_triplet = loader.normalize_hu(raw_triplet)
        normalized_triplet = np.asarray(normalized_triplet, dtype=np.float32)
        if normalized_triplet.shape != (3, IMAGE_HEIGHT, IMAGE_WIDTH):
            raise RuntimeError(f"Normalized triplet shape changed: {case_key}, {normalized_triplet.shape}")
        raw_min = min(raw_min, float(raw_triplet.min()))
        raw_max = max(raw_max, float(raw_triplet.max()))
        normalized_min = min(normalized_min, float(normalized_triplet.min()))
        normalized_max = max(normalized_max, float(normalized_triplet.max()))
        images[i] = normalized_triplet

    if normalized_min < -1e-7 or normalized_max > 1.0 + 1e-7:
        raise RuntimeError(
            f"HU normalization escaped [0,1] for {case_key}: "
            f"{normalized_min}, {normalized_max}"
        )
    if raw_min >= 0.0 and raw_max <= 1.0:
        raise RuntimeError(f"Raw HU inventory unexpectedly looks normalized: {case_key}")

    tensor = torch.from_numpy(images).unsqueeze(0).to(device=device, dtype=torch.float32)
    bag_mask = torch.ones((1, len(rows)), dtype=torch.bool, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        logits, attention = model(
            tensor, bag_mask, use_gradient_checkpointing=False, loader_module=loader
        )
        probabilities = torch.sigmoid(logits)
    sync(device)
    elapsed = time.perf_counter() - started
    logits_np = logits[0].detach().float().cpu().numpy().astype(np.float32)
    probs_np = probabilities[0].detach().float().cpu().numpy().astype(np.float32)
    attention_np = attention[0].detach().float().cpu().numpy().astype(np.float32)
    if not np.isfinite(logits_np).all() or not np.isfinite(probs_np).all() or not np.isfinite(attention_np).all():
        raise RuntimeError(f"Non-finite output: {case_key}")
    if abs(float(attention_np.sum()) - 1.0) > 2e-5:
        raise RuntimeError(f"Attention does not sum to one: {case_key}")
    arrays = {
        "logits": logits_np,
        "probabilities": probs_np,
        "attention_weights": attention_np,
        "triplet_index": np.asarray([r["triplet_index"] for r in rows], dtype=np.int32),
        "previous_slice_index": np.asarray([r["previous_slice_index"] for r in rows], dtype=np.int32),
        "center_slice_index": np.asarray([r["center_slice_index"] for r in rows], dtype=np.int32),
        "next_slice_index": np.asarray([r["next_slice_index"] for r in rows], dtype=np.int32),
    }
    preprocessing = {
        "raw_hu_min": raw_min,
        "raw_hu_max": raw_max,
        "normalized_min": normalized_min,
        "normalized_max": normalized_max,
    }
    return arrays, elapsed, preprocessing


def build_file_manifest(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == RAW_LOCK:
            continue
        rows.append({"relative_path": path.relative_to(root).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return rows


def run_inference() -> None:
    if RAW_POINTER.exists() or RAW_LOCK.exists():
        raise RuntimeError("Locked raw predictions already exist; do not rerun.")
    preflight = build_preflight(require_output_absent=not EVAL_ROOT.exists())
    write_preflight(preflight)
    groups, inventory = load_test_triplets()
    loader = load_module(LOADER, "phase4_corrected_25d_loader_infer_v1")
    trainer = load_module(TRAINER, "phase4_corrected_25d_trainer_infer_v1")
    payload = load_checkpoint()
    model = reconstruct_model(loader, trainer, payload)
    device = choose_device()
    model.to(device)
    model.eval()

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_CASE_ROOT.mkdir(parents=True, exist_ok=True)
    AGGREGATE_ROOT.mkdir(parents=True, exist_ok=True)
    PROVENANCE_ROOT.mkdir(parents=True, exist_ok=True)
    SCRIPT_COPY.parent.mkdir(parents=True, exist_ok=True)
    if SCRIPT_COPY.exists():
        if sha256_file(SCRIPT_COPY) != sha256_file(Path(__file__)):
            raise RuntimeError("Existing inference script copy differs from the running script.")
    else:
        shutil.copy2(Path(__file__), SCRIPT_COPY)

    run_plan = {
        "version": VERSION, "created_utc": utc_now(), "status": "INFERENCE_ONLY",
        "canonical_release": str(CANONICAL_RELEASE), "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "model": "HU-only EfficientNet-B3 + Gated Attention-MIL", "input_channels": 3,
        "outputs": 17, "test_cases": EXPECTED_CASES, "requested_windows": REQUESTED_WINDOWS,
        "target_order": TARGET_ORDER, "locked_validation_thresholds": LOCKED_THRESHOLDS,
        "hu_preprocessing": {
            "raw_dtype": "int16", "clip_low_hu": HU_LOW, "clip_high_hu": HU_HIGH,
            "scaled_range": [0.0, 1.0], "loader_normalize_hu_applied": True,
            "imagenet_normalization_applied_inside_model": True,
        },
        "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
        "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
        "case_level_test_labels_read": False, "threshold_search_on_test": False,
        "training_run": False, "report_text_used": False,
    }
    atomic_write_json(RUN_PLAN, run_plan)

    case_keys = sorted(groups)
    metadata_by_case: dict[str, dict[str, Any]] = {}
    resumed = 0
    new = 0
    total_seconds = 0.0
    aggregate_raw_min = math.inf
    aggregate_raw_max = -math.inf
    aggregate_normalized_min = math.inf
    aggregate_normalized_max = -math.inf
    for idx, case_key in enumerate(case_keys, start=1):
        rows = selected_rows(loader, groups[case_key])
        existing = validate_existing_case(case_key, rows)
        if existing is not None:
            metadata_by_case[case_key] = existing
            preprocessing = existing["hu_preprocessing"]
            aggregate_raw_min = min(aggregate_raw_min, float(preprocessing["raw_hu_min"]))
            aggregate_raw_max = max(aggregate_raw_max, float(preprocessing["raw_hu_max"]))
            aggregate_normalized_min = min(aggregate_normalized_min, float(preprocessing["normalized_min"]))
            aggregate_normalized_max = max(aggregate_normalized_max, float(preprocessing["normalized_max"]))
            resumed += 1
        else:
            npz_path, meta_path = case_paths(case_key)
            if npz_path.exists() or meta_path.exists():
                raise RuntimeError(f"Incomplete or invalid case artifact; preserve for audit: {case_key}")
            arrays, elapsed, preprocessing_stats = infer_case(model, loader, device, case_key, rows)
            atomic_save_npz(npz_path, **arrays)
            aggregate_raw_min = min(aggregate_raw_min, preprocessing_stats["raw_hu_min"])
            aggregate_raw_max = max(aggregate_raw_max, preprocessing_stats["raw_hu_max"])
            aggregate_normalized_min = min(aggregate_normalized_min, preprocessing_stats["normalized_min"])
            aggregate_normalized_max = max(aggregate_normalized_max, preprocessing_stats["normalized_max"])
            meta = {
                "version": VERSION, "generated_utc": utc_now(), "case_key": case_key,
                "split": "test", "selected_windows": len(rows), "target_order": TARGET_ORDER,
                "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
                "npz_relative_path": npz_path.relative_to(EVAL_ROOT).as_posix(),
                "npz_sha256": sha256_file(npz_path), "inference_seconds": elapsed,
                "hu_preprocessing": {
                    "raw_dtype": "int16", "clip_low_hu": HU_LOW, "clip_high_hu": HU_HIGH,
                    "scaled_range": [0.0, 1.0], "loader_normalize_hu_applied": True,
                    "imagenet_normalization_applied_inside_model": True,
                    **preprocessing_stats,
                },
                "image_input_only": True, "report_text_used": False,
                "case_level_test_labels_read": False, "threshold_search_on_test": False,
            }
            atomic_write_json(meta_path, meta)
            metadata_by_case[case_key] = meta
            new += 1
            total_seconds += elapsed
        if idx == 1 or idx % PROGRESS_INTERVAL == 0 or idx == len(case_keys):
            print(f"[{idx:03d}/{len(case_keys)}] {case_key} | new={new} resume={resumed}")

    logits = np.empty((EXPECTED_CASES, EXPECTED_OUTPUTS), dtype=np.float32)
    probabilities = np.empty_like(logits)
    prediction_rows: list[dict[str, Any]] = []
    binary_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    for row_index, case_key in enumerate(case_keys):
        npz_path, _ = case_paths(case_key)
        with np.load(npz_path, allow_pickle=False) as data:
            logits[row_index] = data["logits"]
            probabilities[row_index] = data["probabilities"]
            selected_count = int(data["attention_weights"].shape[0])
        order_rows.append({"row_index": row_index, "case_key": case_key, "split": "test", "selected_windows": selected_count})
        row = {"row_index": row_index, "case_key": case_key, "split": "test", "selected_windows": selected_count}
        for target_index, target in enumerate(TARGET_ORDER):
            row[f"logit__{target}"] = float(logits[row_index, target_index])
            row[f"probability__{target}"] = float(probabilities[row_index, target_index])
        prediction_rows.append(row)
        b = {"row_index": row_index, "case_key": case_key, "split": "test"}
        for target in CHECKPOINT_TARGETS:
            t = TARGET_ORDER.index(target)
            b[f"threshold__{target}"] = LOCKED_THRESHOLDS[target]
            b[f"prediction__{target}"] = int(probabilities[row_index, t] >= LOCKED_THRESHOLDS[target])
        binary_rows.append(b)

    probability_std_by_target = {
        target: float(probabilities[:, index].astype(np.float64).std())
        for index, target in enumerate(TARGET_ORDER)
    }
    probability_range_by_target = {
        target: float(np.ptp(probabilities[:, index].astype(np.float64)))
        for index, target in enumerate(TARGET_ORDER)
    }
    for target in ["ground_glass_opacity", "reticulation_or_fibrosis"]:
        if probability_std_by_target[target] <= MIN_PRIMARY_PROBABILITY_STD:
            raise RuntimeError(
                f"Primary Test probability output is degenerate for {target}: "
                f"std={probability_std_by_target[target]}"
            )
        if probability_range_by_target[target] <= MIN_PRIMARY_PROBABILITY_STD:
            raise RuntimeError(
                f"Primary Test probability range is degenerate for {target}: "
                f"range={probability_range_by_target[target]}"
            )
    if aggregate_normalized_min < -1e-7 or aggregate_normalized_max > 1.0 + 1e-7:
        raise RuntimeError("Aggregate normalized input range escaped [0,1].")

    atomic_save_npy(LOGITS_NPY, logits)
    atomic_save_npy(PROBABILITIES_NPY, probabilities)
    atomic_write_csv(CASE_ORDER_CSV, order_rows, list(order_rows[0]))
    atomic_write_csv(PREDICTIONS_CSV, prediction_rows, list(prediction_rows[0]))
    atomic_write_csv(BINARY_CSV, binary_rows, list(binary_rows[0]))

    summary = {
        "version": VERSION, "generated_utc": utc_now(),
        "status": "RAW_PREDICTIONS_LOCKED_AWAITING_LABEL_EVALUATION",
        "test_cases": EXPECTED_CASES, "test_triplets": EXPECTED_TRIPLETS,
        "selected_windows_total": inventory["selected_windows_total"],
        "outputs_per_case": 17, "new_inferences": new, "resumed_cases": resumed,
        "inference_seconds_new_cases": total_seconds, "target_order": TARGET_ORDER,
        "locked_validation_thresholds": LOCKED_THRESHOLDS,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "hu_preprocessing": {
            "raw_dtype": "int16", "clip_low_hu": HU_LOW, "clip_high_hu": HU_HIGH,
            "scaled_range": [0.0, 1.0], "loader_normalize_hu_applied": True,
            "imagenet_normalization_applied_inside_model": True,
            "aggregate_raw_hu_min": aggregate_raw_min, "aggregate_raw_hu_max": aggregate_raw_max,
            "aggregate_normalized_min": aggregate_normalized_min,
            "aggregate_normalized_max": aggregate_normalized_max,
        },
        "probability_std_by_target": probability_std_by_target,
        "probability_range_by_target": probability_range_by_target,
        "primary_probability_non_degeneracy_passed": True,
        "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
        "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
        "case_level_test_labels_read": False, "test_labels_used_for_tuning": False,
        "threshold_search_on_test": False, "thresholds_changed": False,
        "model_parameters_changed": False, "training_run": False, "report_text_used": False,
    }
    atomic_write_json(SUMMARY, summary)
    manifest_rows = build_file_manifest(EVAL_ROOT)
    if len(manifest_rows) != EXPECTED_RAW_LOCKED_FILES:
        raise RuntimeError(
            f"Unexpected raw locked-file count: {len(manifest_rows)} "
            f"(expected {EXPECTED_RAW_LOCKED_FILES})"
        )
    lock = {
        "version": VERSION, "generated_utc": utc_now(),
        "status": "LOCKED_RAW_CORRECTED_25D_HU_ONLY_TEST_PREDICTIONS_V1_2",
        "root": str(EVAL_ROOT), "file_count": len(manifest_rows),
        "total_bytes": sum(int(r["bytes"]) for r in manifest_rows), "files": manifest_rows,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS, "target_order": TARGET_ORDER,
        "hu_preprocessing_applied": True, "hu_scaled_range": [0.0, 1.0],
        "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
        "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
        "primary_probability_non_degeneracy_passed": True,
        "case_level_test_labels_read": False, "threshold_search_on_test": False,
        "report_text_used": False,
    }
    atomic_write_json(RAW_LOCK, lock)
    raw_lock_sha = sha256_file(RAW_LOCK)
    pointer = {
        "version": VERSION, "generated_utc": utc_now(), "status": "LOCKED",
        "root": str(EVAL_ROOT), "raw_lock_manifest": str(RAW_LOCK),
        "raw_lock_manifest_sha256": raw_lock_sha, "inference_summary": str(SUMMARY),
        "predictions_csv": str(PREDICTIONS_CSV), "case_order_csv": str(CASE_ORDER_CSV),
        "logits_npy": str(LOGITS_NPY), "probabilities_npy": str(PROBABILITIES_NPY),
        "test_cases": EXPECTED_CASES, "outputs": EXPECTED_OUTPUTS,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "hu_preprocessing_applied": True,
        "validation_parity_smoke_sha256": sha256_file(PARITY_SMOKE_SUMMARY),
        "invalid_artifact_registry_sha256": sha256_file(REGISTRY_JSON),
        "primary_probability_non_degeneracy_passed": True,
        "case_level_test_labels_read": False,
        "next_action": "RUN_CORRECTED_25D_HU_ONLY_EVALUATION_ONLY_PREFLIGHT_V1_2",
    }
    atomic_write_json(RAW_POINTER, pointer)
    for protected in [RAW_CASE_ROOT.parent, PROVENANCE_ROOT, SCRIPT_COPY.parent]:
        make_read_only(protected)
    for protected_file in [SUMMARY, RAW_LOCK]:
        protected_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    RAW_POINTER.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    print("=" * 128)
    print(" Phase 4 — Corrected 2.5D HU-only Raw Test Prediction Lock Summary v1.2")
    print("=" * 128)
    print("Status                          : RAW_PREDICTIONS_LOCKED_AWAITING_LABEL_EVALUATION")
    print(f"Test cases / outputs            : {EXPECTED_CASES} / {EXPECTED_OUTPUTS}")
    print(f"New / resumed                   : {new} / {resumed}")
    print(f"Selected windows total          : {inventory['selected_windows_total']}")
    print(f"Locked files                    : {len(manifest_rows)}")
    print(f"RAW LOCK SHA256                 : {raw_lock_sha}")
    print("Case-level Test labels read     : false")
    print("Threshold search on Test        : false")
    print("Model parameters changed        : false")
    print("HU normalize_hu applied         : true")
    print(f"Normalized input min / max      : {aggregate_normalized_min:.12g} / {aggregate_normalized_max:.12g}")
    print(f"GGO probability std / range     : {probability_std_by_target['ground_glass_opacity']:.12g} / {probability_range_by_target['ground_glass_opacity']:.12g}")
    print(f"Retic probability std / range   : {probability_std_by_target['reticulation_or_fibrosis']:.12g} / {probability_range_by_target['reticulation_or_fibrosis']:.12g}")
    print(f"Raw pointer                     : {RAW_POINTER}")
    print("=" * 128)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        summary = build_preflight(require_output_absent=True)
        write_preflight(summary)
        print_preflight(summary)
        return
    run_inference()


if __name__ == "__main__":
    main()
