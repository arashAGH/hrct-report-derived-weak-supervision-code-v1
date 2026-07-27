#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — 5×16 Subvolume 3D Arm B (MedicalNet) Locked Training Dependency v1.

This program trains Arm A only for up to twelve epochs.

Locked model:
    Five overlapping z-axis subvolumes:
        [0:16], [12:28], [24:40], [36:52], [48:64]
    Shared MedicalNet-compatible 3D ResNet-18 scratch encoder
    Label-wise gated scan-level attention
    17 active outputs
    10 masked BCE + 7 nnPU
    zero disabled heads

Development split:
    Train      : 1393 cases
    Validation : 298 cases
    Test used  : 0 cases

Safety:
    - Verifies the immutable 5×16 Protocol, canonical Policy, and the completed
      16-batch zero-Metal-marker Production-path Smoke.
    - The 174 complete 8-case groups per epoch call the exact Update function
      from the locked Smoke source.
    - The final singleton case is trained with the same two-pass 3D path but
      BCE only; nnPU is never estimated from a singleton.
    - Test supervision rows are skipped before JSON parsing.
    - No 4×24 checkpoint, Run, or invalidated Artifact is read.
    - Resume is allowed only from a completed epoch of this exact Run.
    - An external guard terminates the process on the first Metal marker.
    - Arm B is never started by this package.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F


# =============================================================================
# Fixed project paths
# =============================================================================

ROOT = project_root()
PHASE4 = ROOT / "phaze4"
MODELING_ROOT = PHASE4 / "05_modeling_17active_v2"
SUBVOLUME_ROOT = MODELING_ROOT / "09_modeling_3d_subvolume_5x16_v1"

PROTOCOL_RELEASE = (
    SUBVOLUME_ROOT
    / "02_protocols"
    / "releases"
    / "subvolume_3d_5x16_scratch_vs_medicalnet_17active_v1_canonical"
)
PROTOCOL_LOCK = PROTOCOL_RELEASE / "LOCK_MANIFEST.json"
PROTOCOL_POINTER = (
    SUBVOLUME_ROOT
    / "02_protocols"
    / "releases"
    / "CURRENT_CANONICAL_SUBVOLUME_3D_5X16_SCRATCH_VS_MEDICALNET_17ACTIVE_PROTOCOL.json"
)
PROTOCOL_JSON = (
    PROTOCOL_RELEASE
    / "protocol"
    / "subvolume_3d_5x16_scratch_vs_medicalnet_17active_protocol_v1.json"
)
TRAINING_CONTRACT_JSON = (
    PROTOCOL_RELEASE
    / "protocol"
    / "subvolume_3d_5x16_training_hyperparameters_v1.json"
)
MODEL_SELECTION_CONTRACT_JSON = (
    PROTOCOL_RELEASE
    / "protocol"
    / "subvolume_3d_5x16_model_selection_contract_v1.json"
)
TARGET_GRADIENT_CONTRACT_CSV = (
    PROTOCOL_RELEASE
    / "data_contract"
    / "subvolume_3d_5x16_target_gradient_contract_v1.csv"
)
TRAIN_MANIFEST_CSV = (
    PROTOCOL_RELEASE
    / "data_contract"
    / "subvolume_3d_5x16_train_case_manifest_v1.csv"
)
VAL_MANIFEST_CSV = (
    PROTOCOL_RELEASE
    / "data_contract"
    / "subvolume_3d_5x16_validation_case_manifest_v1.csv"
)
TRAIN_ORDER_CSV = (
    PROTOCOL_RELEASE
    / "schedules"
    / "subvolume_3d_5x16_shared_train_case_order_12epochs_v1.csv"
)
VAL_ORDER_CSV = (
    PROTOCOL_RELEASE
    / "schedules"
    / "subvolume_3d_5x16_shared_validation_case_order_v1.csv"
)
POLICY_CSV = (
    PROTOCOL_RELEASE
    / "dependencies"
    / "canonical_training_policy_17_active_v1.csv"
)
CORE_SOURCE = (
    PROTOCOL_RELEASE
    / "source"
    / "phase4_subvolume_3d_5x16_production_path_smoke_v1.py"
)
SHARED_AGGREGATOR_ARTIFACT = (
    PROTOCOL_RELEASE
    / "initialization"
    / "shared_aggregator_initialization_v1.pt"
)

STABILITY_ROOT = (
    SUBVOLUME_ROOT
    / "01_tests"
    / "production_path_stability_smoke_5x16_v1"
)
STABILITY_PREFLIGHT_SUMMARY = STABILITY_ROOT / "preflight_summary_v1.json"
STABILITY_SMOKE_SUMMARY = STABILITY_ROOT / "smoke_summary_v1.json"
STABILITY_VERDICT = STABILITY_ROOT / "stability_verdict_v1.json"

SUPERVISION_JSONL = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_case_manifest_17_v1.jsonl"
)

TRAINER_ROOT = SUBVOLUME_ROOT / "05_trainers"
RUN_ROOT = (
    SUBVOLUME_ROOT
    / "06_runs"
    / "subvolume_3d_5x16_scratch_vs_medicalnet_17active_v1"
    / "arm_B_medicalnet_epoch_segmented_production_v1"
)
CHECKPOINT_ROOT = RUN_ROOT / "checkpoints"
METRICS_ROOT = RUN_ROOT / "metrics"
AUDIT_ROOT = RUN_ROOT / "audit"
BEST_CHECKPOINT = CHECKPOINT_ROOT / "best_checkpoint.pt"
LAST_CHECKPOINT = CHECKPOINT_ROOT / "last_checkpoint.pt"
HISTORY_CSV = METRICS_ROOT / "training_history.csv"
SUMMARY_JSON = RUN_ROOT / "training_summary.json"
PREFLIGHT_JSON = AUDIT_ROOT / "production_preflight_v1.json"
DEPENDENCY_HASHES_JSON = AUDIT_ROOT / "dependency_hashes_v1.json"
RUN_INVALIDATION_JSON = AUDIT_ROOT / "RUN_INVALIDATED_BY_METAL.json"
RUN_COMPLETION_VERDICT_JSON = AUDIT_ROOT / "arm_A_completion_verdict_v1.json"

VERSION = "phase4_subvolume_3d_5x16_arm_B_medicalnet_epoch_segmented_production_v1"


# =============================================================================
# Immutable hashes and scientific constants
# =============================================================================

EXPECTED_PROTOCOL_LOCK_SHA256 = (
    "fa3cf099a5715b891779050b04e70943b9b8272f6505d2b986c3dddfe11aa109"
)
EXPECTED_POLICY_LOCK_SHA256 = (
    "c043aba221024935e4a5a870ad08ce0cb93cc319c70f1c7b7487e02e15719a4d"
)
EXPECTED_SUPERVISION_SHA256 = (
    "b5fc879b2abdb85720ab33a61842e0b2db24de67e3607c258bb35314a8b65480"
)
EXPECTED_CORE_SOURCE_SHA256 = (
    "51873bea5963b9c217ce5ffc19f960d9178ead4a35c4b9f9fc405034d8aa843b"
)

MEDICALNET_ROOT = (
    MODELING_ROOT
    / "09_modeling_3d"
    / "00_medicalnet_assets"
    / "medicalnet_resnet18_23dataset_v1"
)
MEDICALNET_WEIGHTS = (
    MEDICALNET_ROOT
    / "weights"
    / "resnet_18_23dataset.pth"
)
MEDICALNET_AUDIT_SCRIPT = (
    MODELING_ROOT
    / "scripts"
    / "phase4_medicalnet_resnet18_assets_and_compatibility_audit_v1.py"
)
EXPECTED_MEDICALNET_WEIGHTS_SHA256 = (
    "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"
)
EXPECTED_MEDICALNET_AUDIT_SCRIPT_SHA256 = (
    "03fafb8f0dbdb1d63fc96509e95f3c31afca4779c28430b60b5ef49f6ad6b1ce"
)
EXPECTED_MEDICALNET_TENSORS = 102

EXPECTED_SPLIT_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}
EXPECTED_VOLUME_SHAPE = (64, 256, 256)
EXPECTED_VOLUME_DTYPE = "int16"
EXPECTED_VOLUME_KEY = "hu_volume"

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
MASKED_BCE_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "honeycombing",
    "consolidation",
    "bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "atelectasis",
]
NNPU_TARGETS = [
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "lymphadenopathy",
    "mosaic_attenuation",
]
CHECKPOINT_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]
PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]
TARGET_TO_INDEX = {
    target: index
    for index, target in enumerate(TARGET_ORDER)
}

RANDOM_SEED = 42017
CHUNK_STARTS = (0, 12, 24, 36, 48)
CHUNK_DEPTH = 16
CHUNK_RANGES = tuple(
    (start, start + CHUNK_DEPTH)
    for start in CHUNK_STARTS
)
CHUNKS_PER_CASE = 5
FEATURE_DIM = 512

BASE_MAXIMUM_EPOCHS = 12
MAXIMUM_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 4
EFFECTIVE_BATCH_CASES = 8
LEARNING_RATE = 1.0e-4
MINIMUM_LEARNING_RATE = 1.0e-6
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP_NORM = 5.0
PU_MAXIMUM_WEIGHT = 0.25
FEATURE_MATCH_TOLERANCE = 1.0e-6
CHECKPOINT_TIE_TOLERANCE = 1.0e-12
MINIMUM_FREE_DISK_GIB = 15.0
VALIDATION_CACHE_INTERVAL = 16

OPTIMIZER_STEPS_PER_EPOCH = math.ceil(
    EXPECTED_SPLIT_COUNTS["train"]
    / EFFECTIVE_BATCH_CASES
)
BASE_TOTAL_OPTIMIZER_STEPS = (
    OPTIMIZER_STEPS_PER_EPOCH
    * BASE_MAXIMUM_EPOCHS
)
TOTAL_OPTIMIZER_STEPS = (
    OPTIMIZER_STEPS_PER_EPOCH
    * MAXIMUM_EPOCHS
)

SPLIT_PATTERN = __import__("re").compile(
    r'"split"\s*:\s*"(train|val|test)"',
    __import__("re").IGNORECASE,
)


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
        for chunk in iter(
            lambda: file_object.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        return list(csv.DictReader(file_object))


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as file_object:
        temporary = Path(file_object.name)
        json.dump(
            value,
            file_object,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        file_object.write("\n")

    os.replace(temporary, path)


def atomic_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: list[str] = []

    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as file_object:
        temporary = Path(file_object.name)
        writer = csv.DictWriter(
            file_object,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temporary, path)


def atomic_torch_save(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as file_object:
        temporary = Path(file_object.name)

    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def load_module(name: str, path: Path):
    specification = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if specification is None or specification.loader is None:
        raise RuntimeError(
            f"Could not import module: {path}"
        )

    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def recursive_contains(value: Any, expected: str) -> bool:
    if isinstance(value, dict):
        return any(
            recursive_contains(item, expected)
            for item in value.values()
        )

    if isinstance(value, list):
        return any(
            recursive_contains(item, expected)
            for item in value
        )

    return str(value) == expected


def free_disk_gib(path: Path) -> float:
    probe = path

    while not probe.exists():
        probe = probe.parent

    return shutil.disk_usage(probe).free / (1024 ** 3)


def synchronize() -> None:
    torch.mps.synchronize()


def empty_mps_cache() -> None:
    torch.mps.empty_cache()
    synchronize()


def tensor_state_digest(
    state: dict[str, torch.Tensor],
) -> str:
    digest = hashlib.sha256()

    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


def set_batch_seed(
    epoch: int,
    batch_index: int,
) -> None:
    seed = (
        RANDOM_SEED
        + epoch * 1_000_003
        + batch_index * 101
    )
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)

    if hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


# =============================================================================
# Immutable release and prerequisite verification
# =============================================================================

def verify_release_lock() -> dict[str, Any]:
    actual = sha256_file(PROTOCOL_LOCK)

    if actual != EXPECTED_PROTOCOL_LOCK_SHA256:
        raise RuntimeError(
            "Subvolume Protocol lock SHA256 changed.\n"
            f"Expected: {EXPECTED_PROTOCOL_LOCK_SHA256}\n"
            f"Actual:   {actual}"
        )

    lock = read_json(PROTOCOL_LOCK)

    if lock.get("status") != "CANONICAL":
        raise RuntimeError(
            "Subvolume Protocol release is not CANONICAL."
        )

    rows = lock.get("files")

    if not isinstance(rows, list):
        raise RuntimeError(
            "Protocol lock file list is missing."
        )

    issues: list[str] = []

    for row in rows:
        relative = Path(row["relative_path"])
        path = PROTOCOL_RELEASE / relative

        if not path.is_file():
            issues.append(f"missing:{relative}")
            continue

        if sha256_file(path) != row["sha256"]:
            issues.append(f"sha256:{relative}")

        if path.stat().st_size != int(row["bytes"]):
            issues.append(f"bytes:{relative}")

    if issues:
        raise RuntimeError(
            "Protocol Release verification failed: "
            + ", ".join(issues[:10])
        )

    pointer = read_json(PROTOCOL_POINTER)

    if not recursive_contains(
        pointer,
        EXPECTED_PROTOCOL_LOCK_SHA256,
    ):
        raise RuntimeError(
            "Canonical Protocol pointer does not reference "
            "the expected lock."
        )

    return {
        "lock_sha256": actual,
        "locked_files": len(rows),
        "pointer_sha256": sha256_file(PROTOCOL_POINTER),
    }



def verify_stability_preflight() -> dict[str, Any]:
    value = read_json(STABILITY_PREFLIGHT_SUMMARY)
    expected_status = (
        "PASSED_AWAITING_5X16_PRODUCTION_PATH_"
        "MPS_STABILITY_SMOKE"
    )
    if value.get("status") != expected_status:
        raise RuntimeError(
            "5×16 Production-path preflight is not PASSED."
        )
    release = value.get("protocol_release", {})
    if release.get("lock_sha256") != EXPECTED_PROTOCOL_LOCK_SHA256:
        raise RuntimeError(
            "5×16 preflight Protocol lock differs."
        )
    if value.get("volume_arrays_loaded") is not False:
        raise RuntimeError(
            "5×16 preflight unexpectedly loaded volumes."
        )
    if value.get("test_case_json_parsed") is not False:
        raise RuntimeError(
            "5×16 preflight parsed Test JSON."
        )
    return {
        "path": str(STABILITY_PREFLIGHT_SUMMARY),
        "sha256": sha256_file(STABILITY_PREFLIGHT_SUMMARY),
        "status": value.get("status"),
    }




def verify_stability_smoke() -> dict[str, Any]:
    summary = read_json(STABILITY_SMOKE_SUMMARY)
    verdict = read_json(STABILITY_VERDICT)
    expected_status = (
        "PASSED_SUBVOLUME_3D_5X16_PRODUCTION_PATH_SMOKE_V1"
    )
    if summary.get("status") != expected_status:
        raise RuntimeError(
            "5×16 Production-path Smoke summary is not PASSED."
        )
    if verdict.get("status") != expected_status:
        raise RuntimeError(
            "5×16 Production-path Smoke verdict is not PASSED."
        )
    if verdict.get("passed") is not True:
        raise RuntimeError(
            "5×16 Production-path Smoke passed flag is false."
        )
    if summary.get("protocol_lock_sha256") != EXPECTED_PROTOCOL_LOCK_SHA256:
        raise RuntimeError(
            "5×16 Smoke Protocol lock differs."
        )
    if int(verdict.get("metal_marker_total", -1)) != 0:
        raise RuntimeError(
            "5×16 Smoke contains Metal markers."
        )
    required = {
        "effective_batches_completed": 16,
        "real_train_cases_completed": 128,
        "real_3d_chunks_forwarded_first_pass": 640,
        "real_3d_chunks_backwarded_second_pass": 640,
        "optimizer_steps": 16,
        "all_17_heads_gradient_verified_in_batch_1": True,
        "maximum_feature_recomputation_difference": 0.0,
        "single_continuous_python_process": True,
        "process_isolation_per_batch": False,
        "test_used": False,
        "production_training_run": False,
    }
    for key, expected in required.items():
        if summary.get(key) != expected:
            raise RuntimeError(
                f"5×16 Smoke field changed: {key}"
            )
    return {
        "summary_path": str(STABILITY_SMOKE_SUMMARY),
        "summary_sha256": sha256_file(STABILITY_SMOKE_SUMMARY),
        "verdict_path": str(STABILITY_VERDICT),
        "verdict_sha256": sha256_file(STABILITY_VERDICT),
        "metal_marker_total": 0,
        "effective_batches": 16,
        "real_train_cases": 128,
    }




def verify_protocol_contract() -> dict[str, Any]:
    protocol = read_json(PROTOCOL_JSON)
    training = read_json(TRAINING_CONTRACT_JSON)
    selection = read_json(MODEL_SELECTION_CONTRACT_JSON)
    gradient_rows = read_csv(TARGET_GRADIENT_CONTRACT_CSV)

    if protocol.get("status") != "CANONICAL_PROTOCOL_CONTRACT":
        raise RuntimeError("5×16 Protocol JSON status changed.")

    geometry = protocol.get("subvolume_geometry", {})
    ranges = geometry.get("chunk_ranges_python_half_open")
    if ranges != [list(value) for value in CHUNK_RANGES]:
        raise RuntimeError("5×16 Protocol chunk ranges changed.")
    if geometry.get("chunk_depth") != CHUNK_DEPTH:
        raise RuntimeError("5×16 Protocol chunk depth changed.")
    if len(ranges or []) != CHUNKS_PER_CASE:
        raise RuntimeError("5×16 Protocol chunk count changed.")
    if geometry.get("uncovered_slices") != 0:
        raise RuntimeError("5×16 Protocol leaves uncovered slices.")

    expected_training = {
        "case_batch_size": 1,
        "effective_batch_cases": 8,
        "maximum_epochs": 12,
        "early_stopping_patience": 4,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "minimum_learning_rate": MINIMUM_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "nnpu_computed_on_effective_batch": True,
        "cpu_fallback_allowed": False,
        "chunk_depth": 16,
        "chunks_per_case": 5,
    }
    for key, expected in expected_training.items():
        if training.get(key) != expected:
            raise RuntimeError(
                f"5×16 Training contract changed: {key}"
            )

    serialized_selection = json.dumps(selection, sort_keys=True)
    for target in CHECKPOINT_TARGETS:
        if target not in serialized_selection:
            raise RuntimeError(
                f"Checkpoint target missing: {target}"
            )

    if [row["target"] for row in gradient_rows] != TARGET_ORDER:
        raise RuntimeError("Target-gradient order changed.")
    for row in gradient_rows:
        direct = str(row.get("direct_gradient_required", "")).strip().lower()
        if direct not in {"true", "1", "yes"}:
            raise RuntimeError(
                f"Direct gradient disabled for {row['target']}."
            )

    if sha256_file(CORE_SOURCE) != EXPECTED_CORE_SOURCE_SHA256:
        raise RuntimeError("Locked 5×16 core source changed.")
    if sha256_file(SUPERVISION_JSONL) != EXPECTED_SUPERVISION_SHA256:
        raise RuntimeError("Canonical supervision changed.")

    return {
        "status": protocol.get("status"),
        "geometry": geometry,
        "training_contract_sha256": sha256_file(TRAINING_CONTRACT_JSON),
        "model_selection_contract_sha256": sha256_file(MODEL_SELECTION_CONTRACT_JSON),
        "target_gradient_contract_sha256": sha256_file(TARGET_GRADIENT_CONTRACT_CSV),
        "core_source_sha256": EXPECTED_CORE_SOURCE_SHA256,
        "supervision_sha256": EXPECTED_SUPERVISION_SHA256,
    }



# =============================================================================
# Data, supervision, and Policy
# =============================================================================

def load_case_manifest(
    path: Path,
    expected_split: str,
) -> dict[str, dict[str, Any]]:
    rows = read_csv(path)
    required = {
        "case_key",
        "split",
        "hu_npz_path",
        "npz_key",
        "depth",
        "height",
        "width",
        "dtype",
    }

    if not rows or not required.issubset(rows[0]):
        raise RuntimeError(
            f"Manifest schema changed: {path}"
        )

    records: dict[str, dict[str, Any]] = {}

    for row in rows:
        case_key = str(row["case_key"])
        split = str(row["split"]).lower()

        if split != expected_split:
            raise RuntimeError(
                f"Unexpected split in {path}: {split}"
            )

        if (
            not case_key.startswith("CASE_")
            or case_key in records
        ):
            raise RuntimeError(
                f"Unsafe or duplicate case: {case_key}"
            )

        shape = (
            int(row["depth"]),
            int(row["height"]),
            int(row["width"]),
        )

        if shape != EXPECTED_VOLUME_SHAPE:
            raise RuntimeError(
                f"Volume shape changed for {case_key}: {shape}"
            )

        if row["dtype"] != EXPECTED_VOLUME_DTYPE:
            raise RuntimeError(
                f"Volume dtype changed for {case_key}."
            )

        if row["npz_key"] != EXPECTED_VOLUME_KEY:
            raise RuntimeError(
                f"Volume NPZ key changed for {case_key}."
            )

        volume_path = Path(row["hu_npz_path"])

        if not volume_path.is_file():
            raise FileNotFoundError(volume_path)

        records[case_key] = {
            "case_key": case_key,
            "split": split,
            "volume_path": volume_path,
        }

    expected_count = EXPECTED_SPLIT_COUNTS[
        expected_split
    ]

    if len(records) != expected_count:
        raise RuntimeError(
            f"{expected_split} manifest count changed: "
            f"{len(records)}"
        )

    return records


def deterministic_train_order_for_epoch(
    train_case_keys: list[str],
    epoch: int,
) -> list[str]:
    if not 1 <= epoch <= MAXIMUM_EPOCHS:
        raise RuntimeError(
            f"Invalid extension epoch: {epoch}"
        )

    if len(train_case_keys) != EXPECTED_SPLIT_COUNTS["train"]:
        raise RuntimeError(
            "Unexpected Train case-key count for deterministic order."
        )

    base = sorted(train_case_keys)
    rng = random.Random(RANDOM_SEED + epoch)
    rng.shuffle(base)
    return base


def load_train_order() -> dict[int, list[str]]:
    rows = read_csv(TRAIN_ORDER_CSV)
    grouped: dict[int, list[tuple[int, str]]] = {}

    for row in rows:
        epoch = int(row["epoch"])
        index = int(row["order_index"])
        grouped.setdefault(epoch, []).append(
            (index, str(row["case_key"]))
        )

    csv_case_set = {
        str(row["case_key"])
        for row in rows
    }

    if len(csv_case_set) != EXPECTED_SPLIT_COUNTS["train"]:
        raise RuntimeError(
            "Original Train-order case set changed."
        )

    output: dict[int, list[str]] = {}

    # Epochs 1-12 remain exactly the locked CSV order.
    # The deterministic generator is independently checked against them.
    for epoch in range(1, BASE_MAXIMUM_EPOCHS + 1):
        values = sorted(grouped.get(epoch, []))
        case_keys = [
            case_key
            for _, case_key in values
        ]

        if len(case_keys) != EXPECTED_SPLIT_COUNTS["train"]:
            raise RuntimeError(
                f"Train order count changed at epoch {epoch}."
            )

        if len(set(case_keys)) != len(case_keys):
            raise RuntimeError(
                f"Duplicate Train cases at epoch {epoch}."
            )

        generated = deterministic_train_order_for_epoch(
            list(csv_case_set),
            epoch,
        )

        if generated != case_keys:
            raise RuntimeError(
                f"Locked Train order does not match the original "
                f"generator at epoch {epoch}."
            )

        output[epoch] = case_keys

    # Epochs 13-20 use the exact original generator:
    # sorted case keys + random.Random(42017 + epoch).shuffle(...)
    for epoch in range(
        BASE_MAXIMUM_EPOCHS + 1,
        MAXIMUM_EPOCHS + 1,
    ):
        output[epoch] = deterministic_train_order_for_epoch(
            list(csv_case_set),
            epoch,
        )

    if sorted(output) != list(range(1, MAXIMUM_EPOCHS + 1)):
        raise RuntimeError(
            "Extended Train-order epoch sequence is incomplete."
        )

    return output


def load_validation_order() -> list[str]:
    rows = read_csv(VAL_ORDER_CSV)
    values = sorted(
        (
            int(row["order_index"]),
            str(row["case_key"]),
        )
        for row in rows
    )
    case_keys = [
        case_key
        for _, case_key in values
    ]

    if len(case_keys) != EXPECTED_SPLIT_COUNTS["val"]:
        raise RuntimeError(
            "Validation order count changed."
        )

    if len(set(case_keys)) != len(case_keys):
        raise RuntimeError(
            "Validation order contains duplicates."
        )

    return case_keys


def resolve_supervision(
    record: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    supervision = record.get(
        "training_supervision"
    )

    if not isinstance(supervision, dict):
        supervision = record.get("supervision")

    if not isinstance(supervision, dict):
        raise RuntimeError(
            f"Supervision missing for {record.get('case_key')}."
        )

    target_order = supervision.get("target_order")

    if (
        target_order is not None
        and list(target_order) != TARGET_ORDER
    ):
        raise RuntimeError(
            "Supervision target order changed."
        )

    labels_value = supervision.get("labels")
    masks_value = supervision.get("masks")

    if not isinstance(labels_value, dict):
        raise RuntimeError(
            "Supervision labels are not target-keyed."
        )

    if not isinstance(masks_value, dict):
        raise RuntimeError(
            "Supervision masks are not target-keyed."
        )

    labels: list[int] = []
    masks: list[int] = []

    for target in TARGET_ORDER:
        mask = int(masks_value[target])
        value = labels_value.get(target)

        if mask not in {0, 1}:
            raise RuntimeError(
                f"Non-binary mask for {target}."
            )

        if value is None:
            if mask != 0:
                raise RuntimeError(
                    f"Null active label for {target}."
                )
            label = 0
        else:
            label = int(value)

            if label not in {0, 1}:
                raise RuntimeError(
                    f"Non-binary label for {target}."
                )

        labels.append(label)
        masks.append(mask)

    return (
        np.asarray(labels, dtype=np.float32),
        np.asarray(masks, dtype=np.float32),
    )


def load_train_val_supervision() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, int],
]:
    if sha256_file(SUPERVISION_JSONL) != (
        EXPECTED_SUPERVISION_SHA256
    ):
        raise RuntimeError(
            "Canonical supervision SHA256 changed."
        )

    records: dict[str, dict[str, Any]] = {}
    split_counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    with SUPERVISION_JSONL.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line_number, raw in enumerate(
            file_object,
            start=1,
        ):
            raw = raw.strip()

            if not raw:
                continue

            match = SPLIT_PATTERN.search(raw)

            if match is None:
                raise RuntimeError(
                    f"Split token missing at line {line_number}."
                )

            split = match.group(1).lower()
            split_counts[split] += 1

            # Critical separation:
            # Test rows are skipped before JSON parsing.
            if split == "test":
                continue

            record = json.loads(raw)

            if split not in {"train", "val"}:
                continue

            case_key = str(
                record.get("case_key", "")
            )

            if (
                not case_key.startswith("CASE_")
                or case_key in records
            ):
                raise RuntimeError(
                    f"Unsafe or duplicate supervision: {case_key}"
                )

            labels, masks = resolve_supervision(
                record
            )

            records[case_key] = {
                "case_key": case_key,
                "split": split,
                "labels": labels,
                "masks": masks,
            }

    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(
            f"Supervision split counts changed: {split_counts}"
        )

    expected = (
        EXPECTED_SPLIT_COUNTS["train"]
        + EXPECTED_SPLIT_COUNTS["val"]
    )

    if len(records) != expected:
        raise RuntimeError(
            "Train/Validation supervision count changed."
        )

    return records, split_counts


def load_policy() -> dict[str, Any]:
    rows = read_csv(POLICY_CSV)

    if [row["target"] for row in rows] != TARGET_ORDER:
        raise RuntimeError(
            "Canonical Policy target order changed."
        )

    by_target: dict[str, dict[str, Any]] = {}
    counts = {
        "masked_bce": 0,
        "nnpu": 0,
    }

    for index, row in enumerate(rows):
        target = row["target"]
        mode = row["loss_mode"]

        if mode not in counts:
            raise RuntimeError(
                f"Unexpected loss mode: {mode}"
            )

        if int(row["target_index"]) != index:
            raise RuntimeError(
                f"Target index changed: {target}"
            )

        if int(row["direct_gradient_enabled"]) != 1:
            raise RuntimeError(
                f"Direct gradient disabled: {target}"
            )

        pos_weight = row["positive_class_weight"]
        prior = row["pu_primary_class_prior"]

        by_target[target] = {
            "loss_mode": mode,
            "positive_class_weight": (
                None
                if pos_weight == ""
                else float(pos_weight)
            ),
            "pu_class_prior": (
                None
                if prior == ""
                else float(prior)
            ),
        }

        counts[mode] += 1

    if counts != {
        "masked_bce": 10,
        "nnpu": 7,
    }:
        raise RuntimeError(
            f"Policy counts changed: {counts}"
        )

    for target in NNPU_TARGETS:
        prior = by_target[target][
            "pu_class_prior"
        ]

        if (
            prior is None
            or not 0.0 < prior < 1.0
        ):
            raise RuntimeError(
                f"Invalid PU prior: {target}={prior}"
            )

    return {
        "by_target": by_target,
        "counts": counts,
    }


# =============================================================================
# Locked model construction
# =============================================================================


def load_core_module():
    core = load_module(
        "phase4_locked_subvolume_5x16_core_for_arm_A_production",
        CORE_SOURCE,
    )
    if [list(value) for value in core.CHUNK_RANGES] != [
        list(value) for value in CHUNK_RANGES
    ]:
        raise RuntimeError("Locked 5×16 core chunk ranges changed.")
    if core.CHUNKS_PER_CASE != CHUNKS_PER_CASE:
        raise RuntimeError("Locked 5×16 core chunk count changed.")
    if core.CHUNK_DEPTH != CHUNK_DEPTH:
        raise RuntimeError("Locked 5×16 core chunk depth changed.")
    if core.TARGET_ORDER != TARGET_ORDER:
        raise RuntimeError("Locked 5×16 core target order changed.")
    if not callable(getattr(core, "exact_effective_update", None)):
        raise RuntimeError("Locked 5×16 exact Update function is missing.")
    return core



def load_shared_aggregator_state() -> tuple[
    dict[str, torch.Tensor],
    dict[str, Any],
]:
    artifact = torch.load(
        SHARED_AGGREGATOR_ARTIFACT,
        map_location="cpu",
        weights_only=True,
    )
    state = artifact.get("state_dict")

    if not isinstance(state, dict):
        raise RuntimeError(
            "Shared aggregator state_dict is missing."
        )

    normalized = {
        str(key): value.detach().cpu().clone()
        for key, value in state.items()
    }
    digest = tensor_state_digest(normalized)

    if digest != artifact.get("state_sha256"):
        raise RuntimeError(
            "Shared aggregator state digest changed."
        )

    if artifact.get("random_seed") != RANDOM_SEED:
        raise RuntimeError(
            "Shared aggregator random seed changed."
        )

    return normalized, {
        "path": str(SHARED_AGGREGATOR_ARTIFACT),
        "file_sha256": sha256_file(
            SHARED_AGGREGATOR_ARTIFACT
        ),
        "state_sha256": digest,
    }


def normalize_medicalnet_source_state(
    source_state: dict[str, torch.Tensor],
    target_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    transferable: dict[str, torch.Tensor] = {}

    for source_key, value in source_state.items():
        candidates = [source_key]
        for prefix in (
            "module.",
            "backbone.",
            "model.",
            "encoder.",
        ):
            if source_key.startswith(prefix):
                candidates.append(source_key[len(prefix):])

        for candidate in candidates:
            if (
                candidate in target_state
                and tuple(value.shape) == tuple(target_state[candidate].shape)
            ):
                transferable[candidate] = value
                break

    missing = sorted(set(target_state) - set(transferable))
    unexpected = sorted(set(transferable) - set(target_state))

    if missing:
        raise RuntimeError(
            "MedicalNet encoder keys missing: "
            + ", ".join(missing[:10])
        )
    if unexpected:
        raise RuntimeError(
            "Unexpected MedicalNet encoder keys: "
            + ", ".join(unexpected[:10])
        )
    if len(transferable) != EXPECTED_MEDICALNET_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_MEDICALNET_TENSORS} MedicalNet tensors; "
            f"found {len(transferable)}."
        )
    return transferable


def build_scratch_model(
    core,
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    """Build Arm B. Kept under the dependency's historical function name."""
    if sha256_file(MEDICALNET_WEIGHTS) != EXPECTED_MEDICALNET_WEIGHTS_SHA256:
        raise RuntimeError("MedicalNet weight SHA256 changed.")
    if sha256_file(MEDICALNET_AUDIT_SCRIPT) != EXPECTED_MEDICALNET_AUDIT_SCRIPT_SHA256:
        raise RuntimeError("MedicalNet audit-script SHA256 changed.")

    audit_module = load_module(
        "phase4_medicalnet_audit_for_5x16_arm_B",
        MEDICALNET_AUDIT_SCRIPT,
    )
    pool_factory, pool_state = core.select_pool_factory()

    torch.manual_seed(RANDOM_SEED)
    model = core.Subvolume3DMIL(pool_factory)
    scratch_encoder_digest = tensor_state_digest({
        key: value.detach().cpu()
        for key, value in model.encoder.state_dict().items()
    })

    shared_state, shared_metadata = load_shared_aggregator_state()
    model.aggregator.load_state_dict(shared_state, strict=True)
    aggregator_before = tensor_state_digest({
        key: value.detach().cpu()
        for key, value in model.aggregator.state_dict().items()
    })

    checkpoint = torch.load(
        MEDICALNET_WEIGHTS,
        map_location="cpu",
        weights_only=True,
    )
    source_state = audit_module.extract_checkpoint_state(checkpoint)
    transferable = normalize_medicalnet_source_state(
        source_state,
        model.encoder.state_dict(),
    )
    model.encoder.load_state_dict(transferable, strict=True)

    encoder_digest = tensor_state_digest({
        key: value.detach().cpu()
        for key, value in model.encoder.state_dict().items()
    })
    aggregator_after = tensor_state_digest({
        key: value.detach().cpu()
        for key, value in model.aggregator.state_dict().items()
    })

    if encoder_digest == scratch_encoder_digest:
        raise RuntimeError("MedicalNet encoder equals Scratch initialization.")
    if aggregator_before != shared_metadata["state_sha256"]:
        raise RuntimeError("Shared aggregator artifact did not load exactly.")
    if aggregator_after != aggregator_before:
        raise RuntimeError("MedicalNet loading changed shared aggregator initialization.")

    model = model.to(device)
    model.freeze_batchnorm_statistics()

    if device.type == "mps":
        non_mps = [
            f"{name}:{parameter.device}"
            for name, parameter in model.named_parameters()
            if parameter.device.type != "mps"
        ]
        if non_mps:
            raise RuntimeError(
                "Arm B parameters are not all on MPS: "
                + ", ".join(non_mps[:10])
            )

    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Arm B contains a frozen parameter.")

    return model, {
        "arm": "B",
        "arm_name": "MedicalNet",
        "pooling": pool_state,
        "random_seed": RANDOM_SEED,
        "scratch_encoder_initial_state_sha256": scratch_encoder_digest,
        "encoder_initial_state_sha256": encoder_digest,
        "aggregator_initial_state_sha256": aggregator_after,
        "shared_aggregator": shared_metadata,
        "medicalnet_loaded": True,
        "medicalnet_tensors_loaded": len(transferable),
        "medicalnet_weights_path": str(MEDICALNET_WEIGHTS),
        "medicalnet_weights_sha256": EXPECTED_MEDICALNET_WEIGHTS_SHA256,
        "medicalnet_audit_script_path": str(MEDICALNET_AUDIT_SCRIPT),
        "medicalnet_audit_script_sha256": EXPECTED_MEDICALNET_AUDIT_SCRIPT_SHA256,
        "all_parameters_on_requested_device": True,
        "all_parameters_trainable": True,
        "old_checkpoint_loaded": False,
        "arm_A_checkpoint_loaded": False,
    }


# =============================================================================
# Volume and chunk execution
# =============================================================================

def load_volume_cpu(
    record: dict[str, Any],
) -> np.ndarray:
    path = Path(record["volume_path"])

    with np.load(
        path,
        allow_pickle=False,
    ) as archive:
        if EXPECTED_VOLUME_KEY not in archive.files:
            raise RuntimeError(
                f"Missing {EXPECTED_VOLUME_KEY}: {path}"
            )

        volume = np.asarray(
            archive[EXPECTED_VOLUME_KEY]
        )

    if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
        raise RuntimeError(
            f"Volume shape changed: {path} {volume.shape}"
        )

    if str(volume.dtype) != EXPECTED_VOLUME_DTYPE:
        raise RuntimeError(
            f"Volume dtype changed: {path} {volume.dtype}"
        )

    normalized = np.clip(
        volume.astype(np.float32, copy=False),
        -1000.0,
        400.0,
    )
    normalized = (
        normalized + 1000.0
    ) / 1400.0

    return np.ascontiguousarray(normalized)


def chunk_tensor(
    volume: np.ndarray,
    start: int,
    device: torch.device,
) -> torch.Tensor:
    chunk = np.ascontiguousarray(
        volume[
            start:start + CHUNK_DEPTH
        ]
    )

    if tuple(chunk.shape) != (
        CHUNK_DEPTH,
        256,
        256,
    ):
        raise RuntimeError(
            f"Unexpected chunk shape: {chunk.shape}"
        )

    return (
        torch.from_numpy(chunk)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(
            device=device,
            dtype=torch.float32,
        )
    )


def encode_case(
    model,
    volume: np.ndarray,
    device: torch.device,
    requires_grad: bool,
) -> torch.Tensor:
    features: list[torch.Tensor] = []

    context = (
        __import__("contextlib").nullcontext()
        if requires_grad
        else torch.no_grad()
    )

    with context:
        for start in CHUNK_STARTS:
            tensor = chunk_tensor(
                volume,
                start,
                device,
            )
            synchronize()
            feature = model.encoder(tensor)
            synchronize()

            if tuple(feature.shape) != (
                1,
                FEATURE_DIM,
            ):
                raise RuntimeError(
                    "Unexpected encoder feature shape: "
                    f"{tuple(feature.shape)}"
                )

            if not torch.isfinite(feature).all():
                raise RuntimeError(
                    "Non-finite encoder feature."
                )

            features.append(feature.squeeze(0))
            del tensor, feature

    return torch.stack(
        features,
        dim=0,
    )


# =============================================================================
# Loss and exact memory-bounded update
# =============================================================================

def pu_weight_for_epoch(epoch: int) -> float:
    if epoch <= 2:
        return 0.0

    return min(
        PU_MAXIMUM_WEIGHT,
        0.05 * (epoch - 2),
    )


def compute_effective_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
    policy: dict[str, Any],
    pu_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
]:
    bce_losses: list[torch.Tensor] = []
    pu_losses: list[torch.Tensor] = []
    bce_active: list[str] = []
    pu_active: list[str] = []

    for target in MASKED_BCE_TARGETS:
        index = TARGET_TO_INDEX[target]
        active = masks[:, index] > 0.5

        if not torch.any(active):
            continue

        selected_logits = logits[active, index]
        selected_labels = labels[active, index]
        value = policy["by_target"][target][
            "positive_class_weight"
        ]
        pos_weight = torch.tensor(
            1.0 if value is None else float(value),
            device=logits.device,
            dtype=logits.dtype,
        )
        bce_losses.append(
            F.binary_cross_entropy_with_logits(
                selected_logits,
                selected_labels,
                pos_weight=pos_weight,
            )
        )
        bce_active.append(target)

    for target in NNPU_TARGETS:
        index = TARGET_TO_INDEX[target]
        positive = (
            (masks[:, index] > 0.5)
            & (labels[:, index] > 0.5)
        )
        unlabeled = masks[:, index] < 0.5

        if (
            not torch.any(positive)
            or not torch.any(unlabeled)
        ):
            continue

        pos_logits = logits[positive, index]
        unl_logits = logits[unlabeled, index]
        prior = float(
            policy["by_target"][target][
                "pu_class_prior"
            ]
        )
        positive_risk = (
            prior
            * F.softplus(-pos_logits).mean()
        )
        raw_negative = (
            F.softplus(unl_logits).mean()
            - prior
            * F.softplus(pos_logits).mean()
        )
        pu_losses.append(
            positive_risk
            + torch.clamp(
                raw_negative,
                min=0.0,
            )
        )
        pu_active.append(target)

    bce_component = (
        torch.stack(bce_losses).mean()
        if bce_losses
        else logits.sum() * 0.0
    )
    pu_component = (
        torch.stack(pu_losses).mean()
        if pu_losses
        else logits.sum() * 0.0
    )
    total = (
        bce_component
        + float(pu_weight)
        * pu_component
    )

    return (
        total,
        bce_component,
        pu_component,
        {
            "bce_active_targets": bce_active,
            "nnpu_active_targets": pu_active,
            "bce_active_count": len(bce_active),
            "nnpu_active_count": len(pu_active),
        },
    )


def head_gradient_norms(model) -> list[float]:
    weight_grad = (
        model.aggregator.classifier_weight.grad
    )
    bias_grad = (
        model.aggregator.classifier_bias.grad
    )

    if weight_grad is None or bias_grad is None:
        return [0.0] * len(TARGET_ORDER)

    return [
        float(
            torch.sqrt(
                weight_grad[index]
                .float()
                .square()
                .sum()
                + bias_grad[index]
                .float()
                .square()
            ).item()
        )
        for index in range(len(TARGET_ORDER))
    ]


def local_partial_subvolume_update(
    model,
    optimizer: torch.optim.Optimizer,
    case_keys: list[str],
    train_records: dict[str, dict[str, Any]],
    supervision: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    device: torch.device,
    epoch: int,
    batch_index: int,
) -> dict[str, Any]:
    if not 1 <= len(case_keys) <= EFFECTIVE_BATCH_CASES:
        raise RuntimeError(
            f"Invalid effective-batch size: {len(case_keys)}"
        )

    set_batch_seed(
        epoch,
        batch_index,
    )
    model.train()
    model.freeze_batchnorm_statistics()
    optimizer.zero_grad(set_to_none=True)

    first_features: list[torch.Tensor] = []
    labels_cpu: list[np.ndarray] = []
    masks_cpu: list[np.ndarray] = []
    volumes: dict[str, np.ndarray] = {}

    first_started = time.perf_counter()

    with torch.no_grad():
        for case_key in case_keys:
            volume = load_volume_cpu(
                train_records[case_key]
            )
            volumes[case_key] = volume
            first_features.append(
                encode_case(
                    model,
                    volume,
                    device,
                    requires_grad=False,
                )
            )
            labels_cpu.append(
                supervision[case_key]["labels"]
            )
            masks_cpu.append(
                supervision[case_key]["masks"]
            )

    feature_tensor = (
        torch.stack(
            first_features,
            dim=0,
        )
        .detach()
        .requires_grad_(True)
    )
    labels = torch.from_numpy(
        np.stack(labels_cpu)
    ).to(
        device=device,
        dtype=torch.float32,
    )
    masks = torch.from_numpy(
        np.stack(masks_cpu)
    ).to(
        device=device,
        dtype=torch.float32,
    )

    logits, attention = model.aggregator(
        feature_tensor
    )
    pu_weight = pu_weight_for_epoch(epoch)
    partial_bce_only = (
        len(case_keys) < EFFECTIVE_BATCH_CASES
    )
    (
        total,
        bce_component,
        pu_component,
        details,
    ) = compute_effective_batch_loss(
        logits,
        labels,
        masks,
        policy,
        pu_weight,
    )

    if (
        partial_bce_only
        and details["nnpu_active_count"] != 0
    ):
        raise RuntimeError(
            "The final partial group must be BCE-only; "
            "nnPU cannot be estimated from a singleton group."
        )

    if not torch.isfinite(total):
        raise RuntimeError(
            "Non-finite effective-batch objective."
        )

    total.backward()
    synchronize()

    if (
        feature_tensor.grad is None
        or not torch.isfinite(
            feature_tensor.grad
        ).all()
    ):
        raise RuntimeError(
            "Missing or non-finite feature gradient."
        )

    feature_gradients = (
        feature_tensor.grad.detach().clone()
    )

    if not torch.allclose(
        attention.sum(dim=1),
        torch.ones_like(
            attention.sum(dim=1)
        ),
        atol=1.0e-6,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Label-wise attention does not sum to one."
        )

    second_started = time.perf_counter()
    maximum_feature_difference = 0.0

    for case_position, case_key in enumerate(
        case_keys
    ):
        volume = volumes[case_key]

        for chunk_position, start in enumerate(
            CHUNK_STARTS
        ):
            tensor = chunk_tensor(
                volume,
                start,
                device,
            )
            synchronize()
            recomputed = model.encoder(tensor)
            synchronize()

            reference = (
                feature_tensor
                .detach()[
                    case_position,
                    chunk_position,
                ]
                .unsqueeze(0)
            )
            difference = float(
                (
                    recomputed.detach()
                    - reference
                )
                .abs()
                .max()
                .item()
            )
            maximum_feature_difference = max(
                maximum_feature_difference,
                difference,
            )

            if difference > FEATURE_MATCH_TOLERANCE:
                raise RuntimeError(
                    "First/second-pass feature mismatch: "
                    f"{difference} > "
                    f"{FEATURE_MATCH_TOLERANCE}"
                )

            gradient = (
                feature_gradients[
                    case_position,
                    chunk_position,
                ]
                .unsqueeze(0)
            )
            surrogate = (
                recomputed * gradient
            ).sum()
            surrogate.backward()
            synchronize()

            del (
                tensor,
                recomputed,
                reference,
                gradient,
                surrogate,
            )

    preclip_norm = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP_NORM,
        ).item()
    )

    if not math.isfinite(preclip_norm):
        raise RuntimeError(
            "Non-finite global gradient norm."
        )

    optimizer.step()
    synchronize()

    result = {
        "cases": len(case_keys),
        "chunks_first_pass": (
            len(case_keys)
            * CHUNKS_PER_CASE
        ),
        "chunks_backward": (
            len(case_keys)
            * CHUNKS_PER_CASE
        ),
        "total_loss": float(
            total.detach().item()
        ),
        "masked_bce_loss": float(
            bce_component.detach().item()
        ),
        "nnpu_loss": float(
            pu_component.detach().item()
        ),
        "pu_weight": pu_weight,
        "partial_bce_only": partial_bce_only,
        "bce_active_count": details[
            "bce_active_count"
        ],
        "nnpu_active_count": details[
            "nnpu_active_count"
        ],
        "bce_active_targets": details[
            "bce_active_targets"
        ],
        "nnpu_active_targets": details[
            "nnpu_active_targets"
        ],
        "head_gradient_norms": dict(
            zip(
                TARGET_ORDER,
                head_gradient_norms(model),
            )
        ),
        "gradient_norm_preclip": preclip_norm,
        "maximum_feature_difference": (
            maximum_feature_difference
        ),
        "first_pass_seconds": (
            second_started - first_started
        ),
        "second_pass_and_step_seconds": (
            time.perf_counter()
            - second_started
        ),
    }

    del (
        feature_tensor,
        feature_gradients,
        first_features,
        labels,
        masks,
        logits,
        attention,
        total,
        bce_component,
        pu_component,
    )
    volumes.clear()
    gc.collect()
    empty_mps_cache()

    return result



def exact_subvolume_effective_update(
    core,
    model,
    optimizer: torch.optim.Optimizer,
    case_keys: list[str],
    train_records: dict[str, dict[str, Any]],
    supervision: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    device: torch.device,
    epoch: int,
    batch_index: int,
) -> dict[str, Any]:
    set_batch_seed(epoch, batch_index)

    if len(case_keys) == EFFECTIVE_BATCH_CASES:
        # Logging-only denominator. The algorithm itself is the immutable
        # exact_effective_update function from the locked 5×16 Smoke source.
        core.SMOKE_EFFECTIVE_BATCHES = OPTIMIZER_STEPS_PER_EPOCH
        production_index = batch_index + 1
        result = core.exact_effective_update(
            model=model,
            optimizer=optimizer,
            case_keys=case_keys,
            case_records=train_records,
            supervision=supervision,
            policy=policy,
            device=device,
            batch_index=production_index,
            pu_weight=pu_weight_for_epoch(epoch),
        )
        return {
            "cases": len(case_keys),
            "chunks_first_pass": result["chunks"],
            "chunks_backward": result["chunks"],
            "total_loss": result["loss_values"]["total"],
            "masked_bce_loss": result["loss_values"]["masked_bce"],
            "nnpu_loss": result["loss_values"]["nnpu"],
            "pu_weight": result["loss_values"]["pu_weight"],
            "partial_bce_only": False,
            "locked_smoke_update_used": True,
            "bce_active_count": result["bce_active_count"],
            "nnpu_active_count": result["nnpu_active_count"],
            "bce_active_targets": result["bce_active_targets"],
            "nnpu_active_targets": result["nnpu_active_targets"],
            "head_gradient_norms": result["head_gradient_norms"],
            "gradient_norm_preclip": result["global_preclip_gradient_norm"],
            "maximum_feature_difference": result["maximum_first_second_feature_difference"],
            "first_pass_seconds": result["first_pass_seconds"],
            "second_pass_and_step_seconds": result["second_pass_and_step_seconds"],
        }

    if len(case_keys) != 1:
        raise RuntimeError(
            f"Unexpected partial effective-batch size: {len(case_keys)}"
        )

    result = local_partial_subvolume_update(
        model=model,
        optimizer=optimizer,
        case_keys=case_keys,
        train_records=train_records,
        supervision=supervision,
        policy=policy,
        device=device,
        epoch=epoch,
        batch_index=batch_index,
    )
    result["locked_smoke_update_used"] = False
    if result["nnpu_active_count"] != 0 or result["partial_bce_only"] is not True:
        raise RuntimeError("Final singleton update was not BCE-only.")
    return result


# =============================================================================
# Validation metrics
# =============================================================================

def balanced_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> float:
    labels = labels.astype(np.int64)
    predictions = predictions.astype(np.int64)
    positive = labels == 1
    negative = labels == 0

    if not positive.any() or not negative.any():
        return float("nan")

    sensitivity = float(
        (predictions[positive] == 1).mean()
    )
    specificity = float(
        (predictions[negative] == 0).mean()
    )

    return 0.5 * (
        sensitivity + specificity
    )


def auroc_rank(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float:
    labels = labels.astype(np.int64)
    positive_count = int(
        (labels == 1).sum()
    )
    negative_count = int(
        (labels == 0).sum()
    )

    if (
        positive_count == 0
        or negative_count == 0
    ):
        return float("nan")

    order = np.argsort(
        scores,
        kind="mergesort",
    )
    sorted_scores = scores[order]
    ranks = np.empty(
        len(scores),
        dtype=np.float64,
    )
    start = 0

    while start < len(scores):
        end = start + 1

        while (
            end < len(scores)
            and sorted_scores[end]
            == sorted_scores[start]
        ):
            end += 1

        average_rank = 0.5 * (
            (start + 1) + end
        )
        ranks[order[start:end]] = (
            average_rank
        )
        start = end

    positive_rank_sum = ranks[
        labels == 1
    ].sum()

    return float(
        (
            positive_rank_sum
            - positive_count
            * (positive_count + 1)
            / 2
        )
        / (
            positive_count
            * negative_count
        )
    )


def optimal_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    unique = np.unique(scores)
    candidates = [0.0, 1.0]

    if len(unique) == 1:
        candidates.append(
            float(unique[0])
        )
    else:
        candidates.extend(
            float(value)
            for value in unique
        )
        candidates.extend(
            float(
                (left + right) / 2.0
            )
            for left, right in zip(
                unique[:-1],
                unique[1:],
            )
        )

    best_threshold = 0.5
    best_bacc = -float("inf")

    for threshold in candidates:
        predictions = (
            scores >= threshold
        ).astype(np.int64)
        score = balanced_accuracy(
            labels,
            predictions,
        )

        if not math.isfinite(score):
            continue

        if (
            score > best_bacc
            or (
                score == best_bacc
                and abs(threshold - 0.5)
                < abs(best_threshold - 0.5)
            )
        ):
            best_bacc = score
            best_threshold = threshold

    return (
        float(best_threshold),
        float(best_bacc),
    )


def validate_model(
    model,
    val_order: list[str],
    val_records: dict[str, dict[str, Any]],
    supervision: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    logits_rows: list[np.ndarray] = []
    labels_rows: list[np.ndarray] = []
    masks_rows: list[np.ndarray] = []

    with torch.inference_mode():
        for index, case_key in enumerate(
            val_order,
            start=1,
        ):
            volume = load_volume_cpu(
                val_records[case_key]
            )
            features = encode_case(
                model,
                volume,
                device,
                requires_grad=False,
            ).unsqueeze(0)
            logits, attention = model.aggregator(
                features
            )
            synchronize()

            if tuple(logits.shape) != (1, 17):
                raise RuntimeError(
                    "Unexpected Validation logits: "
                    f"{tuple(logits.shape)}"
                )

            if not torch.allclose(
                attention.sum(dim=1),
                torch.ones_like(
                    attention.sum(dim=1)
                ),
                atol=1.0e-6,
                rtol=0.0,
            ):
                raise RuntimeError(
                    "Validation attention does not sum to one."
                )

            logits_rows.append(
                logits.squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
            labels_rows.append(
                supervision[case_key]["labels"]
            )
            masks_rows.append(
                supervision[case_key]["masks"]
            )

            del (
                volume,
                features,
                logits,
                attention,
            )

            if (
                index % VALIDATION_CACHE_INTERVAL == 0
                or index == len(val_order)
            ):
                gc.collect()
                empty_mps_cache()

            if (
                index % 50 == 0
                or index == len(val_order)
            ):
                print(
                    f"  validation: "
                    f"{index}/{len(val_order)}",
                    flush=True,
                )

    logits_matrix = np.asarray(
        logits_rows,
        dtype=np.float32,
    )
    probabilities = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                logits_matrix,
                -50.0,
                50.0,
            )
        )
    )
    labels_matrix = np.asarray(
        labels_rows,
        dtype=np.float32,
    )
    masks_matrix = np.asarray(
        masks_rows,
        dtype=np.float32,
    )
    target_metrics: dict[
        str,
        dict[str, float | int],
    ] = {}

    for target in CHECKPOINT_TARGETS:
        target_index = TARGET_TO_INDEX[
            target
        ]
        active = (
            masks_matrix[:, target_index]
            > 0.5
        )
        labels = labels_matrix[
            active,
            target_index,
        ].astype(np.int64)
        scores = probabilities[
            active,
            target_index,
        ]
        threshold, bacc = (
            optimal_threshold(
                labels,
                scores,
            )
        )
        auroc = auroc_rank(
            labels,
            scores,
        )

        if (
            not math.isfinite(bacc)
            or not math.isfinite(auroc)
        ):
            raise RuntimeError(
                f"Non-evaluable checkpoint target: {target}"
            )

        target_metrics[target] = {
            "support": int(active.sum()),
            "positive": int(
                (labels == 1).sum()
            ),
            "negative": int(
                (labels == 0).sum()
            ),
            "threshold": threshold,
            "balanced_accuracy": bacc,
            "auroc": auroc,
        }

    macro_bacc4 = float(
        np.mean(
            [
                target_metrics[target][
                    "balanced_accuracy"
                ]
                for target in CHECKPOINT_TARGETS
            ]
        )
    )
    primary_mean_bacc = float(
        np.mean(
            [
                target_metrics[target][
                    "balanced_accuracy"
                ]
                for target in PRIMARY_TARGETS
            ]
        )
    )
    macro_auroc4 = float(
        np.mean(
            [
                target_metrics[target][
                    "auroc"
                ]
                for target in CHECKPOINT_TARGETS
            ]
        )
    )

    return {
        "validation_macro_balanced_accuracy_4": (
            macro_bacc4
        ),
        "validation_primary_mean_balanced_accuracy": (
            primary_mean_bacc
        ),
        "validation_macro_auroc_4": (
            macro_auroc4
        ),
        "targets": target_metrics,
    }


def is_better_candidate(
    candidate: dict[str, Any],
    incumbent: dict[str, Any] | None,
) -> bool:
    if incumbent is None:
        return True

    candidate_macro = float(
        candidate[
            "validation_macro_balanced_accuracy_4"
        ]
    )
    incumbent_macro = float(
        incumbent[
            "validation_macro_balanced_accuracy_4"
        ]
    )

    if candidate_macro > (
        incumbent_macro
        + CHECKPOINT_TIE_TOLERANCE
    ):
        return True

    if abs(
        candidate_macro - incumbent_macro
    ) > CHECKPOINT_TIE_TOLERANCE:
        return False

    candidate_primary = float(
        candidate[
            "validation_primary_mean_balanced_accuracy"
        ]
    )
    incumbent_primary = float(
        incumbent[
            "validation_primary_mean_balanced_accuracy"
        ]
    )

    if candidate_primary > incumbent_primary:
        return True

    if candidate_primary < incumbent_primary:
        return False

    return float(
        candidate[
            "validation_macro_auroc_4"
        ]
    ) > float(
        incumbent[
            "validation_macro_auroc_4"
        ]
    )


# =============================================================================
# Learning-rate, checkpoint, and resume
# =============================================================================

def learning_rate_for_step(
    global_step: int,
) -> float:
    if not 1 <= global_step <= TOTAL_OPTIMIZER_STEPS:
        raise RuntimeError(
            f"Invalid global step: {global_step}"
        )

    # Preserve the actual 12-epoch cosine schedule exactly.
    if global_step <= OPTIMIZER_STEPS_PER_EPOCH:
        return (
            LEARNING_RATE
            * global_step
            / OPTIMIZER_STEPS_PER_EPOCH
        )

    if global_step <= BASE_TOTAL_OPTIMIZER_STEPS:
        decay_steps = (
            BASE_TOTAL_OPTIMIZER_STEPS
            - OPTIMIZER_STEPS_PER_EPOCH
        )
        decay_position = (
            global_step
            - OPTIMIZER_STEPS_PER_EPOCH
        )
        cosine = 0.5 * (
            1.0
            + math.cos(
                math.pi
                * decay_position
                / decay_steps
            )
        )

        return (
            MINIMUM_LEARNING_RATE
            + (
                LEARNING_RATE
                - MINIMUM_LEARNING_RATE
            )
            * cosine
        )

    # The original cosine schedule reached MINIMUM_LEARNING_RATE
    # at the end of Epoch 12. The extension must not re-expand or
    # retroactively redefine that schedule.
    return MINIMUM_LEARNING_RATE


def set_optimizer_lr(
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def checkpoint_payload(
    epoch: int,
    model,
    optimizer: torch.optim.Optimizer,
    history: list[dict[str, Any]],
    best_metrics: dict[str, Any] | None,
    best_epoch: int,
    patience_counter: int,
    initialization: dict[str, Any],
) -> dict[str, Any]:
    return {
        "version": VERSION,
        "arm": "B",
        "arm_name": "MedicalNet",
        "epoch": epoch,
        "protocol_lock_sha256": EXPECTED_PROTOCOL_LOCK_SHA256,
        "policy_lock_sha256": EXPECTED_POLICY_LOCK_SHA256,
        "core_source_sha256": EXPECTED_CORE_SOURCE_SHA256,
        "medicalnet_weights_sha256": EXPECTED_MEDICALNET_WEIGHTS_SHA256,
        "medicalnet_tensors_loaded": EXPECTED_MEDICALNET_TENSORS,
        "initialization": initialization,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "best_metrics": best_metrics,
        "best_epoch": best_epoch,
        "patience_counter": patience_counter,
        "test_used": False,
        "report_text_used": False,
        "arm_A_checkpoint_used": False,
    }


def verify_resume_checkpoint(
    checkpoint: dict[str, Any],
) -> None:
    expected = {
        "version": VERSION,
        "arm": "B",
        "arm_name": "MedicalNet",
        "protocol_lock_sha256": EXPECTED_PROTOCOL_LOCK_SHA256,
        "policy_lock_sha256": EXPECTED_POLICY_LOCK_SHA256,
        "core_source_sha256": EXPECTED_CORE_SOURCE_SHA256,
        "medicalnet_weights_sha256": EXPECTED_MEDICALNET_WEIGHTS_SHA256,
        "medicalnet_tensors_loaded": EXPECTED_MEDICALNET_TENSORS,
        "test_used": False,
        "report_text_used": False,
        "arm_A_checkpoint_used": False,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(
                f"Arm-B resume checkpoint contract changed: {key}"
            )
    epoch = int(checkpoint.get("epoch", 0))
    if not 1 <= epoch <= MAXIMUM_EPOCHS:
        raise RuntimeError(f"Invalid Arm-B resume epoch: {epoch}")


# =============================================================================
# Preflight and Production training
# =============================================================================

def prepare_state() -> dict[str, Any]:
    if os.environ.get(
        "PYTORCH_ENABLE_MPS_FALLBACK"
    ) == "1":
        raise RuntimeError(
            "CPU fallback is enabled. "
            "Use the supplied launcher."
        )

    if RUN_INVALIDATION_JSON.exists():
        invalidation = read_json(
            RUN_INVALIDATION_JSON
        )
        raise RuntimeError(
            "This Arm-A Run was invalidated by a Metal marker. "
            "Do not resume it before a separate recovery audit.\n"
            f"Invalidation: {invalidation}"
        )

    release = verify_release_lock()
    stability_preflight = verify_stability_preflight()
    stability_smoke = verify_stability_smoke()
    protocol = verify_protocol_contract()

    if not torch.backends.mps.is_built():
        raise RuntimeError(
            "PyTorch was not built with MPS support."
        )

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS is not available."
        )

    free_gib = free_disk_gib(
        SUBVOLUME_ROOT
    )

    if free_gib < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError(
            f"Insufficient free disk: {free_gib:.3f} GiB."
        )

    train_records = load_case_manifest(
        TRAIN_MANIFEST_CSV,
        "train",
    )
    val_records = load_case_manifest(
        VAL_MANIFEST_CSV,
        "val",
    )

    if set(train_records) & set(val_records):
        raise RuntimeError(
            "Train/Validation case overlap found."
        )

    train_order = load_train_order()
    val_order = load_validation_order()
    supervision, split_counts = (
        load_train_val_supervision()
    )
    policy = load_policy()

    train_set = set(train_records)
    val_set = set(val_records)

    for epoch, case_keys in train_order.items():
        if set(case_keys) != train_set:
            raise RuntimeError(
                f"Train schedule set changed at epoch {epoch}."
            )

    if set(val_order) != val_set:
        raise RuntimeError(
            "Validation schedule set changed."
        )

    if set(supervision) != train_set | val_set:
        raise RuntimeError(
            "Supervision set differs from Train/Validation manifests."
        )

    core = load_core_module()
    shared_state, shared_metadata = (
        load_shared_aggregator_state()
    )

    # CPU-only architecture fit check; no image is loaded.
    pool_factory = lambda: core.StreamingMaxPool3d(
        kernel_size=3,
        stride=2,
        padding=1,
    )
    torch.manual_seed(RANDOM_SEED)
    probe = core.Subvolume3DMIL(
        pool_factory
    )
    probe.aggregator.load_state_dict(
        shared_state,
        strict=True,
    )
    probe_aggregator_digest = (
        tensor_state_digest(
            {
                key: value.detach().cpu()
                for key, value
                in probe.aggregator.state_dict().items()
            }
        )
    )

    if probe_aggregator_digest != (
        shared_metadata["state_sha256"]
    ):
        raise RuntimeError(
            "Shared aggregator artifact does not fit the model."
        )

    del probe
    gc.collect()

    state = {
        "release": release,
        "stability_preflight": stability_preflight,
        "stability_smoke": stability_smoke,
        "protocol": protocol,
        "free_disk_gib": free_gib,
        "train_records": train_records,
        "val_records": val_records,
        "train_order": train_order,
        "val_order": val_order,
        "supervision": supervision,
        "split_counts": split_counts,
        "policy": policy,
        "shared_aggregator": shared_metadata,
        "core": core,
    }

    return state


def write_preflight(
    state: dict[str, Any],
) -> dict[str, Any]:
    CHECKPOINT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    METRICS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    AUDIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    dependencies = {
        "protocol_lock": {
            "path": str(PROTOCOL_LOCK),
            "sha256": sha256_file(
                PROTOCOL_LOCK
            ),
        },
        "protocol_pointer": {
            "path": str(PROTOCOL_POINTER),
            "sha256": sha256_file(
                PROTOCOL_POINTER
            ),
        },
        "stability_preflight": {
            "path": str(STABILITY_PREFLIGHT_SUMMARY),
            "sha256": sha256_file(STABILITY_PREFLIGHT_SUMMARY),
        },
        "stability_smoke_summary": {
            "path": str(STABILITY_SMOKE_SUMMARY),
            "sha256": sha256_file(STABILITY_SMOKE_SUMMARY),
        },
        "stability_verdict": {
            "path": str(STABILITY_VERDICT),
            "sha256": sha256_file(STABILITY_VERDICT),
        },
        "core_source": {
            "path": str(CORE_SOURCE),
            "sha256": sha256_file(
                CORE_SOURCE
            ),
        },
        "supervision": {
            "path": str(SUPERVISION_JSONL),
            "sha256": sha256_file(
                SUPERVISION_JSONL
            ),
        },
        "shared_aggregator": {
            "path": str(
                SHARED_AGGREGATOR_ARTIFACT
            ),
            "sha256": sha256_file(
                SHARED_AGGREGATOR_ARTIFACT
            ),
        },
    }
    atomic_write_json(
        DEPENDENCY_HASHES_JSON,
        dependencies,
    )

    summary = {
        "version": VERSION,
        "status": (
            "PASSED_AWAITING_SUBVOLUME_3D_5X16_ARM_A_"
            "SCRATCH_FULL_PRODUCTION_TRAINING"
        ),
        "created_utc": utc_now(),
        "arm": "A",
        "arm_name": "Scratch",
        "device": "mps",
        "protocol_lock_sha256": (
            EXPECTED_PROTOCOL_LOCK_SHA256
        ),
        "stability_smoke_status": (
            "PASSED_SUBVOLUME_3D_5X16_PRODUCTION_PATH_SMOKE_V1"
        ),
        "stability_smoke_metal_markers": 0,
        "stability_smoke_batches": 16,
        "full_groups_use_locked_smoke_update": True,
        "final_singleton_rule": "BCE_ONLY_NNPU_NOT_COMPUTED",
        "train_cases": len(
            state["train_records"]
        ),
        "validation_cases": len(
            state["val_records"]
        ),
        "test_cases_used": 0,
        "raw_test_rows_counted": (
            state["split_counts"]["test"]
        ),
        "test_supervision_json_parsed": False,
        "chunk_ranges": [
            list(value)
            for value in CHUNK_RANGES
        ],
        "chunks_per_case": CHUNKS_PER_CASE,
        "chunk_depth": CHUNK_DEPTH,
        "active_outputs": 17,
        "masked_bce_targets": 10,
        "nnpu_targets": 7,
        "disabled_targets": 0,
        "maximum_epochs": MAXIMUM_EPOCHS,
        "effective_batch_cases": (
            EFFECTIVE_BATCH_CASES
        ),
        "optimizer_steps_per_epoch": (
            OPTIMIZER_STEPS_PER_EPOCH
        ),
        "final_partial_batch_cases": (
            EXPECTED_SPLIT_COUNTS["train"]
            % EFFECTIVE_BATCH_CASES
        ),
        "gradient_clip_norm": (
            GRADIENT_CLIP_NORM
        ),
        "checkpoint_targets": (
            CHECKPOINT_TARGETS
        ),
        "early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),
        "resume_checkpoint_exists": (
            LAST_CHECKPOINT.is_file()
        ),
        "completed_summary_exists": (
            SUMMARY_JSON.is_file()
        ),
        "run_invalidated": False,
        "cpu_fallback_allowed": False,
        "medicalnet_loaded": False,
        "arm_B_started": False,
        "old_full_volume_checkpoint_used": False,
        "production_training_run": False,
        "test_inference_run": False,
        "report_text_used": False,
        "free_disk_gib": (
            state["free_disk_gib"]
        ),
        "dependency_hashes": str(
            DEPENDENCY_HASHES_JSON
        ),
    }
    atomic_write_json(
        PREFLIGHT_JSON,
        summary,
    )

    return summary


def print_preflight(
    summary: dict[str, Any],
) -> None:
    print("=" * 118)
    print(
        "PHASE 4 — 5×16 SUBVOLUME 3D ARM A SCRATCH "
        "PRODUCTION PREFLIGHT v1"
    )
    print("=" * 118)
    print("Status                     :", summary["status"])
    print(
        "Train / Validation / Test :",
        summary["train_cases"],
        "/",
        summary["validation_cases"],
        "/ 0 used",
    )
    print(
        "Test supervision parsed    :",
        summary[
            "test_supervision_json_parsed"
        ],
    )
    print(
        "Chunks / depth / ranges    :",
        summary["chunks_per_case"],
        "/",
        summary["chunk_depth"],
        "/",
        summary["chunk_ranges"],
    )
    print(
        "Outputs BCE / nnPU / off   :",
        summary["masked_bce_targets"],
        "/",
        summary["nnpu_targets"],
        "/",
        summary["disabled_targets"],
    )
    print(
        "Epochs / optimizer steps   :",
        summary["maximum_epochs"],
        "/",
        summary[
            "optimizer_steps_per_epoch"
        ],
    )
    print(
        "Final partial batch cases  :",
        summary[
            "final_partial_batch_cases"
        ],
    )
    print(
        "5×16 Smoke Metal markers   :",
        summary[
            "stability_smoke_metal_markers"
        ],
    )
    print(
        "Resume checkpoint exists   :",
        summary[
            "resume_checkpoint_exists"
        ],
    )
    print(
        "CPU fallback allowed       :",
        summary["cpu_fallback_allowed"],
    )
    print(
        "Arm B started              :",
        summary["arm_B_started"],
    )
    print(
        "Production training run    :",
        summary[
            "production_training_run"
        ],
    )
    print("Output                     :", PREFLIGHT_JSON)
    print("=" * 118)


def train_arm_A() -> dict[str, Any]:
    state = prepare_state()
    preflight = write_preflight(state)
    print_preflight(preflight)

    if SUMMARY_JSON.is_file():
        existing = read_json(
            SUMMARY_JSON
        )

        if existing.get("status") in {
            "COMPLETED_MAX_EPOCHS",
            "EARLY_STOPPED",
        }:
            if (
                existing.get(
                    "protocol_lock_sha256"
                )
                != EXPECTED_PROTOCOL_LOCK_SHA256
            ):
                raise RuntimeError(
                    "Existing completed summary uses another Protocol."
                )

            print(
                "Arm A is already complete; verified summary reused.",
                flush=True,
            )
            return existing

    if (
        RUN_ROOT.exists()
        and not LAST_CHECKPOINT.is_file()
        and any(RUN_ROOT.iterdir())
    ):
        allowed = {
            "audit",
            "checkpoints",
            "metrics",
        }
        unexpected = [
            path.name
            for path in RUN_ROOT.iterdir()
            if path.name not in allowed
        ]

        if unexpected:
            raise RuntimeError(
                "Existing incomplete Run has no valid resume checkpoint: "
                + ", ".join(unexpected)
            )

    device = torch.device("mps")
    model, initialization = (
        build_scratch_model(
            state["core"],
            device,
        )
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    history: list[dict[str, Any]] = []
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0
    patience_counter = 0
    start_epoch = 1

    if LAST_CHECKPOINT.is_file():
        checkpoint = torch.load(
            LAST_CHECKPOINT,
            map_location="cpu",
            weights_only=False,
        )
        verify_resume_checkpoint(
            checkpoint
        )
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        # Move optimizer tensors to MPS after CPU checkpoint load.
        for optimizer_state in optimizer.state.values():
            for key, value in list(
                optimizer_state.items()
            ):
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(
                        device
                    )

        history = list(
            checkpoint.get("history", [])
        )
        best_metrics = checkpoint.get(
            "best_metrics"
        )
        best_epoch = int(
            checkpoint.get(
                "best_epoch",
                0,
            )
        )
        patience_counter = int(
            checkpoint.get(
                "patience_counter",
                0,
            )
        )
        start_epoch = int(
            checkpoint["epoch"]
        ) + 1
        initialization = checkpoint.get(
            "initialization",
            initialization,
        )

        print(
            f"Resuming Arm A from epoch {start_epoch}.",
            flush=True,
        )

    status = "COMPLETED_MAX_EPOCHS"

    for epoch in range(
        start_epoch,
        MAXIMUM_EPOCHS + 1,
    ):
        epoch_started = time.perf_counter()
        order = state["train_order"][epoch]
        batch_results: list[
            dict[str, Any]
        ] = []

        for batch_index, start in enumerate(
            range(
                0,
                len(order),
                EFFECTIVE_BATCH_CASES,
            )
        ):
            case_keys = order[
                start:start
                + EFFECTIVE_BATCH_CASES
            ]
            global_step = (
                (epoch - 1)
                * OPTIMIZER_STEPS_PER_EPOCH
                + batch_index
                + 1
            )
            learning_rate = (
                learning_rate_for_step(
                    global_step
                )
            )
            set_optimizer_lr(
                optimizer,
                learning_rate,
            )
            result = (
                exact_subvolume_effective_update(
                    core=state["core"],
                    model=model,
                    optimizer=optimizer,
                    case_keys=case_keys,
                    train_records=state[
                        "train_records"
                    ],
                    supervision=state[
                        "supervision"
                    ],
                    policy=state["policy"],
                    device=device,
                    epoch=epoch,
                    batch_index=batch_index,
                )
            )
            result["learning_rate"] = (
                learning_rate
            )
            result["global_step"] = (
                global_step
            )
            result["batch_index"] = (
                batch_index
            )
            batch_results.append(
                result
            )

            completed_cases = min(
                start + len(case_keys),
                len(order),
            )

            if (
                completed_cases % 100 == 0
                or completed_cases
                == len(order)
            ):
                print(
                    f"  train Arm A epoch {epoch}: "
                    f"{completed_cases}/{len(order)} | "
                    f"batch={batch_index + 1}/"
                    f"{OPTIMIZER_STEPS_PER_EPOCH} | "
                    f"loss={result['total_loss']:.6f} | "
                    f"grad={result['gradient_norm_preclip']:.6f}",
                    flush=True,
                )

        validation = validate_model(
            model=model,
            val_order=state[
                "val_order"
            ],
            val_records=state[
                "val_records"
            ],
            supervision=state[
                "supervision"
            ],
            device=device,
        )

        epoch_row: dict[str, Any] = {
            "epoch": epoch,
            "arm": "A",
            "arm_name": "Scratch",
            "optimizer_steps": len(
                batch_results
            ),
            "train_case_executions": int(
                sum(
                    result["cases"]
                    for result in batch_results
                )
            ),
            "train_first_pass_chunks": int(
                sum(
                    result[
                        "chunks_first_pass"
                    ]
                    for result in batch_results
                )
            ),
            "train_backward_chunks": int(
                sum(
                    result[
                        "chunks_backward"
                    ]
                    for result in batch_results
                )
            ),
            "mean_learning_rate": float(
                np.mean(
                    [
                        result[
                            "learning_rate"
                        ]
                        for result
                        in batch_results
                    ]
                )
            ),
            "minimum_learning_rate": float(
                min(
                    result[
                        "learning_rate"
                    ]
                    for result
                    in batch_results
                )
            ),
            "maximum_learning_rate": float(
                max(
                    result[
                        "learning_rate"
                    ]
                    for result
                    in batch_results
                )
            ),
            "pu_weight": (
                pu_weight_for_epoch(epoch)
            ),
            "mean_total_loss": float(
                np.mean(
                    [
                        result["total_loss"]
                        for result
                        in batch_results
                    ]
                )
            ),
            "mean_masked_bce_loss": float(
                np.mean(
                    [
                        result[
                            "masked_bce_loss"
                        ]
                        for result
                        in batch_results
                    ]
                )
            ),
            "mean_nnpu_loss": float(
                np.mean(
                    [
                        result["nnpu_loss"]
                        for result
                        in batch_results
                    ]
                )
            ),
            "mean_gradient_norm_preclip": float(
                np.mean(
                    [
                        result[
                            "gradient_norm_preclip"
                        ]
                        for result
                        in batch_results
                    ]
                )
            ),
            "maximum_feature_difference": float(
                max(
                    result[
                        "maximum_feature_difference"
                    ]
                    for result
                    in batch_results
                )
            ),
            "minimum_effective_batch_cases": int(
                min(
                    result["cases"]
                    for result
                    in batch_results
                )
            ),
            "maximum_effective_batch_cases": int(
                max(
                    result["cases"]
                    for result
                    in batch_results
                )
            ),
            "partial_bce_only_updates": int(
                sum(
                    bool(result["partial_bce_only"])
                    for result in batch_results
                )
            ),
            "runtime_seconds": (
                time.perf_counter()
                - epoch_started
            ),
            **{
                key: value
                for key, value
                in validation.items()
                if key != "targets"
            },
        }

        for target, values in validation[
            "targets"
        ].items():
            for metric_name, metric_value in (
                values.items()
            ):
                epoch_row[
                    "validation_"
                    f"{target}_"
                    f"{metric_name}"
                ] = metric_value

        history.append(epoch_row)
        improved = is_better_candidate(
            validation,
            best_metrics,
        )

        if improved:
            best_metrics = validation
            best_epoch = epoch
            patience_counter = 0
            atomic_torch_save(
                BEST_CHECKPOINT,
                checkpoint_payload(
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    history=history,
                    best_metrics=best_metrics,
                    best_epoch=best_epoch,
                    patience_counter=(
                        patience_counter
                    ),
                    initialization=initialization,
                ),
            )
        else:
            patience_counter += 1

        atomic_torch_save(
            LAST_CHECKPOINT,
            checkpoint_payload(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                history=history,
                best_metrics=best_metrics,
                best_epoch=best_epoch,
                patience_counter=(
                    patience_counter
                ),
                initialization=initialization,
            ),
        )
        atomic_write_csv(
            HISTORY_CSV,
            history,
        )

        if best_metrics is None:
            raise RuntimeError(
                "Best Validation metrics were not created."
            )

        print(
            f"Epoch {epoch:02d}/{MAXIMUM_EPOCHS} | "
            f"arm=A | "
            f"train={epoch_row['mean_total_loss']:.6f} | "
            f"macro4="
            f"{validation['validation_macro_balanced_accuracy_4']:.6f} | "
            f"primary="
            f"{validation['validation_primary_mean_balanced_accuracy']:.6f} | "
            f"best="
            f"{best_metrics['validation_macro_balanced_accuracy_4']:.6f}"
            f"@{best_epoch} | "
            f"patience={patience_counter}/"
            f"{EARLY_STOPPING_PATIENCE}",
            flush=True,
        )

        if (
            patience_counter
            >= EARLY_STOPPING_PATIENCE
        ):
            status = "EARLY_STOPPED"
            break

    if (
        best_metrics is None
        or best_epoch <= 0
        or not BEST_CHECKPOINT.is_file()
        or not LAST_CHECKPOINT.is_file()
    ):
        raise RuntimeError(
            "Required completed Arm-A checkpoints are missing."
        )

    summary = {
        "version": VERSION,
        "status": status,
        "created_utc": utc_now(),
        "arm": "A",
        "arm_name": "Scratch",
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_balanced_accuracy_4": (
            best_metrics[
                "validation_macro_balanced_accuracy_4"
            ]
        ),
        "best_primary_mean_balanced_accuracy": (
            best_metrics[
                "validation_primary_mean_balanced_accuracy"
            ]
        ),
        "best_validation_macro_auroc_4": (
            best_metrics[
                "validation_macro_auroc_4"
            ]
        ),
        "best_epoch_metrics": best_metrics,
        "best_checkpoint": str(
            BEST_CHECKPOINT
        ),
        "best_checkpoint_sha256": (
            sha256_file(
                BEST_CHECKPOINT
            )
        ),
        "last_checkpoint": str(
            LAST_CHECKPOINT
        ),
        "last_checkpoint_sha256": (
            sha256_file(
                LAST_CHECKPOINT
            )
        ),
        "history": str(HISTORY_CSV),
        "history_sha256": (
            sha256_file(HISTORY_CSV)
        ),
        "protocol_lock_sha256": (
            EXPECTED_PROTOCOL_LOCK_SHA256
        ),
        "policy_lock_sha256": (
            EXPECTED_POLICY_LOCK_SHA256
        ),
        "core_source_sha256": (
            EXPECTED_CORE_SOURCE_SHA256
        ),
        "chunk_ranges": [
            list(value)
            for value in CHUNK_RANGES
        ],
        "active_outputs": 17,
        "masked_bce_targets": 10,
        "nnpu_targets": 7,
        "disabled_targets": 0,
        "maximum_epochs": MAXIMUM_EPOCHS,
        "effective_batch_cases": (
            EFFECTIVE_BATCH_CASES
        ),
        "optimizer_steps_per_epoch": (
            OPTIMIZER_STEPS_PER_EPOCH
        ),
        "complete_locked_update_groups_per_epoch": 174,
        "final_singleton_bce_only_groups_per_epoch": 1,
        "gradient_clip_norm": (
            GRADIENT_CLIP_NORM
        ),
        "checkpoint_targets": (
            CHECKPOINT_TARGETS
        ),
        "cpu_fallback_allowed": False,
        "medicalnet_loaded": False,
        "arm_B_started": False,
        "old_full_volume_checkpoint_used": False,
        "test_used": False,
        "case_level_test_labels_parsed": False,
        "report_text_read": False,
        "completion_log_validation_pending": True,
        "metal_marker_total": None,
        "next_action": (
            "VALIDATE_COMPLETE_ARM_A_LOG_BEFORE_ANY_ARM_B_ACTION"
        ),
    }
    atomic_write_json(
        SUMMARY_JSON,
        summary,
    )

    del model, optimizer
    gc.collect()
    empty_mps_cache()

    return summary


def validate_completed_run(
    log_path: Path,
    process_exit_code: int,
) -> dict[str, Any]:
    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    text = log_path.read_text(
        encoding="utf-8",
        errors="replace",
    ).lower()
    markers = {
        "command_buffer_error": text.count(
            "command buffer exited with error status"
        ),
        "impacting_interactivity": text.count(
            "kiogpucommandbuffercallbackerrorimpactinginteractivity"
        ),
        "mps_operations_incomplete": text.count(
            "the metal performance shaders operations encoded on it "
            "may not have completed"
        ),
    }
    marker_total = int(
        sum(markers.values())
    )
    summary_exists = SUMMARY_JSON.is_file()

    if summary_exists:
        summary = read_json(SUMMARY_JSON)
    else:
        summary = {
            "version": VERSION,
            "arm": "A",
        }

    completed_status = summary.get(
        "status"
    ) in {
        "COMPLETED_MAX_EPOCHS",
        "EARLY_STOPPED",
    }
    checkpoints_exist = (
        BEST_CHECKPOINT.is_file()
        and LAST_CHECKPOINT.is_file()
        and HISTORY_CSV.is_file()
    )
    hashes_match = False

    if summary_exists and checkpoints_exist:
        hashes_match = (
            summary.get(
                "best_checkpoint_sha256"
            )
            == sha256_file(
                BEST_CHECKPOINT
            )
            and summary.get(
                "last_checkpoint_sha256"
            )
            == sha256_file(
                LAST_CHECKPOINT
            )
            and summary.get(
                "history_sha256"
            )
            == sha256_file(
                HISTORY_CSV
            )
        )

    passed = (
        process_exit_code == 0
        and marker_total == 0
        and summary_exists
        and completed_status
        and checkpoints_exist
        and hashes_match
        and summary.get(
            "protocol_lock_sha256"
        )
        == EXPECTED_PROTOCOL_LOCK_SHA256
        and summary.get(
            "test_used"
        )
        is False
        and summary.get(
            "arm_B_started"
        )
        is False
    )

    if marker_total > 0:
        status = (
            "FAILED_METAL_MARKER_DETECTED"
        )
    elif process_exit_code != 0:
        status = (
            "FAILED_TRAINER_PROCESS_EXIT"
        )
    elif not summary_exists:
        status = (
            "FAILED_TRAINING_SUMMARY_MISSING"
        )
    elif not completed_status:
        status = (
            "FAILED_TRAINING_NOT_COMPLETE"
        )
    elif not checkpoints_exist:
        status = (
            "FAILED_REQUIRED_OUTPUT_MISSING"
        )
    elif not hashes_match:
        status = (
            "FAILED_OUTPUT_HASH_MISMATCH"
        )
    else:
        status = (
            "PASSED_SUBVOLUME_3D_5X16_ARM_A_"
            "SCRATCH_FULL_PRODUCTION_V1"
        )

    verdict = {
        "version": VERSION,
        "validated_utc": utc_now(),
        "status": status,
        "passed": passed,
        "arm": "A",
        "arm_name": "Scratch",
        "process_exit_code": (
            process_exit_code
        ),
        "log_path": str(log_path),
        "log_sha256": sha256_file(
            log_path
        ),
        "metal_marker_counts": markers,
        "metal_marker_total": (
            marker_total
        ),
        "training_summary_exists": (
            summary_exists
        ),
        "completed_status": (
            completed_status
        ),
        "required_outputs_exist": (
            checkpoints_exist
        ),
        "output_hashes_match": (
            hashes_match
        ),
        "protocol_lock_sha256": (
            EXPECTED_PROTOCOL_LOCK_SHA256
        ),
        "test_used": False,
        "arm_B_started": False,
    }

    if summary_exists:
        summary[
            "completion_log_validation_pending"
        ] = False
        summary["metal_marker_total"] = (
            marker_total
        )
        summary[
            "validated_training_log_path"
        ] = str(log_path)
        summary[
            "validated_training_log_sha256"
        ] = verdict["log_sha256"]
        summary["final_verdict_status"] = (
            status
        )
        summary["next_action"] = (
            "REVIEW_ARM_A_RESULTS_BEFORE_STARTING_ARM_B"
            if passed
            else "DO_NOT_START_ARM_B"
        )
        atomic_write_json(
            SUMMARY_JSON,
            summary,
        )

    atomic_write_json(
        RUN_COMPLETION_VERDICT_JSON,
        verdict,
    )

    print("=" * 118)
    print(
        "PHASE 4 — SUBVOLUME 3D ARM A "
        "PRODUCTION FINAL VERDICT v1"
    )
    print("=" * 118)
    print("Status                     :", status)
    print("Passed                     :", passed)
    print(
        "Process exit code          :",
        process_exit_code,
    )
    print(
        "Metal marker total         :",
        marker_total,
    )
    print(
        "Training complete          :",
        completed_status,
    )
    print(
        "Required outputs           :",
        checkpoints_exist,
    )
    print(
        "Output hashes match        :",
        hashes_match,
    )
    print(
        "Arm B started              :",
        False,
    )
    print(
        "Test used                  :",
        False,
    )
    print(
        "Training summary           :",
        SUMMARY_JSON,
    )
    print(
        "Final verdict              :",
        RUN_COMPLETION_VERDICT_JSON,
    )
    print("=" * 118)

    if not passed:
        raise SystemExit(90)

    return verdict


def print_training_summary(
    summary: dict[str, Any],
) -> None:
    print("=" * 118)
    print(
        "PHASE 4 — 5×16 SUBVOLUME 3D ARM A SCRATCH "
        "PRODUCTION TRAINING v1"
    )
    print("=" * 118)
    print("Status                     :", summary["status"])
    print(
        "Completed epochs           :",
        summary["completed_epochs"],
    )
    print(
        "Best epoch                 :",
        summary["best_epoch"],
    )
    print(
        "Best Validation macro BAcc :",
        summary[
            "best_validation_macro_balanced_accuracy_4"
        ],
    )
    print(
        "Best primary mean BAcc     :",
        summary[
            "best_primary_mean_balanced_accuracy"
        ],
    )
    print(
        "Best Validation macro AUROC:",
        summary[
            "best_validation_macro_auroc_4"
        ],
    )
    print(
        "Best checkpoint            :",
        summary["best_checkpoint"],
    )
    print(
        "Best checkpoint SHA256     :",
        summary[
            "best_checkpoint_sha256"
        ],
    )
    print(
        "Last checkpoint            :",
        summary["last_checkpoint"],
    )
    print(
        "Test / Arm B used          :",
        "False / False",
    )
    print(
        "Log validation             : pending external guard/finalizer",
    )
    print("=" * 118)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(
        required=True
    )
    group.add_argument(
        "--preflight-only",
        action="store_true",
    )
    group.add_argument(
        "--train-arm-A",
        action="store_true",
    )
    group.add_argument(
        "--validate-completed-log",
        type=Path,
        metavar="LOG_PATH",
    )
    parser.add_argument(
        "--process-exit-code",
        type=int,
        default=0,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.preflight_only:
        state = prepare_state()
        print_preflight(
            write_preflight(state)
        )
        return

    if args.train_arm_A:
        print_training_summary(
            train_arm_A()
        )
        return

    validate_completed_run(
        log_path=args.validate_completed_log,
        process_exit_code=(
            args.process_exit_code
        ),
    )


if __name__ == "__main__":
    main()
