#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HRCT Phase 5 — A5AF controlled-ablation production trainer v1.4.0

Arms
----
B1   : 3-slice standard EfficientNet-B3 + gated Attention-MIL
B2   : naive 5-channel EfficientNet-B3 + gated Attention-MIL
B3   : shared five-slice shallow stem + mean fusion + trunk + MIL
P256 : A5AF adaptive five-slice fusion + trunk + MIL

Locked development contract
---------------------------
- Train / Validation / Test used for development: 1393 / 298 / 0
- 17 active outputs = 10 masked BCE + 7 nnPU
- HU-only, 256x256, clip [-1000,400] -> [0,1]
- shared Phase-3 centers and schedules
- 8 Train windows per case per epoch
- Validation uses 32 deterministic centers per case
- target effective batch: 8 cases; because 1393 is not divisible by 8,
  each epoch has 174 full 8-case updates plus one deterministic final
  partial update containing the final case. This matches the established
  project production-trainer convention and is identical across arms.
- exact two-pass effective-batch logit-gradient nnPU implementation
- AdamW, backbone LR 1e-5, fusion/MIL/head LR 1e-4, wd 1e-4
- gradient clip 5.0
- ReduceLROnPlateau factor .5, patience 2, min LR 1e-7
- maximum 12 epochs, early-stop min epoch 4 / patience 4 / delta 1e-4
- BatchNorm running statistics frozen; affine weights trainable
- stochastic depth disabled by deterministic eval behavior during optimization
- gradient checkpointing enabled on the second pass
- no augmentation
- no Test supervision values, no Test HU, no report text
- legacy checkpoints and 384 feature caches prohibited

Modes
-----
--preflight-only
--smoke-only
--train-arm {B1,B2,B3,P256}
--finalize-primary

Resume
------
A completed epoch is committed atomically to last_checkpoint.pt.
If interrupted during an epoch, rerunning the same arm resumes from the last
completed epoch and deterministically repeats only the interrupted epoch.
No partially completed epoch is ever treated as committed.

This script must be launched by the Phase-5 monitored launcher, which scans
combined stdout/stderr live and aborts on Metal/MPS/fallback markers.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3

sys.dont_write_bytecode = True

VERSION = "1.4.0"

PHASE4_ROOT = os.environ.get("HRCT_PHASE4_ROOT")
if not PHASE4_ROOT:
    raise RuntimeError(
        "Set HRCT_PHASE4_ROOT to the local phase-4 workspace before running this trainer."
    )
PHASE4 = Path(PHASE4_ROOT).expanduser().resolve()
WORKSPACE = PHASE4 / "06_modeling_a5af_fair_comparison_v1"
PROTOCOL_ROOT = WORKSPACE / "00_protocol"
DATA256 = WORKSPACE / "01_data_256/hu256_v1"
MANIFEST_ROOT = WORKSPACE / "02_manifests/phase3_centers_v1"
MODELS_ROOT = WORKSPACE / "03_models"
TEST_ROOT = WORKSPACE / "04_tests"
RUNS_ROOT = WORKSPACE / "05_runs"
LOG_ROOT = WORKSPACE / "logs"

MODEL_FILE = MODELS_ROOT / "a5af_models_v1_2.py"
PHASE4_POINTER = MODELS_ROOT / "CURRENT_A5AF_MODEL_IMPLEMENTATION_LOCK_V1_2.json"
HU_POINTER = TEST_ROOT / "CURRENT_HU256_BUILD.json"
CENTERS_POINTER = TEST_ROOT / "CURRENT_SHARED_CENTERS_BUILD.json"
PHASE3R_SUMMARY = TEST_ROOT / "phase3r_reconciliation_v1_20260812_212301/phase3r_reconciliation_summary.json"

ARCH_PATH = PROTOCOL_ROOT / "A5AF_ARCHITECTURE_CONTRACT.json"
TRAIN_PROTOCOL_PATH = PROTOCOL_ROOT / "A5AF_ABLATION_TRAINING_PROTOCOL.json"
PHASE1R2_PATH = PROTOCOL_ROOT / "PHASE1R2_RESOLUTION_LOCK.json"

CASE_MANIFEST = MANIFEST_ROOT / "case_manifest_256.jsonl"
SHARED_SCHEDULE = MANIFEST_ROOT / "shared_center_schedule.csv"
PHASE3_LOCK = MANIFEST_ROOT / "PHASE3_CENTER_SCHEDULE_LOCK.json"

POLICY_ROOT = (
    PHASE4
    / "05_modeling_17active_v2/01_training_policy/releases/"
      "training_policy_17_active_v1_canonical"
)
POLICY_LOCK = POLICY_ROOT / "LOCK_MANIFEST.json"
POLICY_CSV = POLICY_ROOT / "policy/canonical_training_policy_17_active_v1.csv"
PU_CSV = POLICY_ROOT / "policy/pu_prior_scenarios_7_targets_v1.csv"

DATASET_ROOT = (
    PHASE4
    / "final Dataset/hrct_structured_weak_labels_v1_advisor_review_rc1/dataset"
)
CANONICAL_SUPERVISION_POINTER = (
    PHASE4
    / "04_training_manifest/releases/CURRENT_CANONICAL_TRAINING_SUPERVISION.json"
)
EXPECTED_CANONICAL_SUPERVISION_LOCK_SHA256 = (
    "8b1add0fcee44c183ff32415607c1103434f9c8a0711ce5503cecf9b670eaf19"
)
EXPECTED_CANONICAL_SUPERVISION_JSONL_SHA256 = (
    "ecb32db7b4f7c52a81cfee059f79ab393b3d42a626f57589b21ca4d50d7b2ed6"
)

CURRENT_PREFLIGHT = TEST_ROOT / "CURRENT_PHASE5_PRODUCTION_PREFLIGHT_V1_4.json"
CURRENT_SMOKE = TEST_ROOT / "CURRENT_PHASE5_PRODUCTION_SMOKE_V1_4.json"
CURRENT_PRIMARY = TEST_ROOT / "CURRENT_PHASE5_PRIMARY_TRAINING_V1_4.json"

EXPECTED_MODEL_SHA256 = "5c433500d3991289b1e52c4874c37cdd29ffd6c0ea972b0c1bc5c0575b827783"
EXPECTED_PHASE4_LOCK_SHA256 = "d56b92deb002f9403d12037701832e0b25603e9516c32a486cb294a672bfcb63"
EXPECTED_PHASE4_SUMMARY_SHA256 = "edfe0dd8f69f86a01fe050226fbac3d70ce5ebcc577f5d711a8f6269a8de9d89"
EXPECTED_HU_LOCK_SHA256 = "ba546e0df0f50cc4c7022fb8d5855d80e87dd3c038e20004a4b6973e58d14ec8"
EXPECTED_HU_MANIFEST_SHA256 = "a94a31d566dd01d2de09a8a85ab38cecc5aa583647ad0698f0308a817e91f818"
EXPECTED_PHASE3_LOCK_SHA256 = "716d6f654a95ceb63979c2c4420ce248e4823a90d20b58a506c38095f6f01ad2"
EXPECTED_POLICY_LOCK_SHA256 = "c043aba221024935e4a5a870ad08ce0cb93cc319c70f1c7b7487e02e15719a4d"
EXPECTED_POLICY_CSV_SHA256 = "214ae7dbd274c8b7f79738fe2c5e2699b2694feb8c308b52b1269e38e63bb009"
EXPECTED_PU_CSV_SHA256 = "dabd937986762798f4dde95147aee1fa92a8f3378e4706ad00f55ffc87a42dce"
EXPECTED_ARCH_SHA256 = "71b59004829c6635dd629b6e2dd9d386b4f5d68b5c1119d408233b24961fb2d5"
EXPECTED_TRAIN_PROTOCOL_SHA256 = "5631bfd9ea0a3cf0055bb320d38fc0df71d7533f8d212bf3127cbaa376d40e63"
EXPECTED_PHASE3R_SUMMARY_SHA256 = "e1c33903abcdad3629779832f29de91fcced9aa312ef2bcd2adc9e49814d4de6"

EXPECTED_CASES = 1992
EXPECTED_SPLITS = {"train": 1393, "val": 298, "test": 301}
PRIMARY_SEED = 42017
SECONDARY_SEEDS = [42018, 42019]
SUPPORTED_SEEDS = [PRIMARY_SEED] + SECONDARY_SEEDS

MAX_EPOCHS = 12
TRAIN_WINDOWS = 8
VAL_WINDOWS = 32
TARGET_EFFECTIVE_CASES = 8
FULL_UPDATES_PER_EPOCH = 174
FINAL_PARTIAL_CASES = 1
OPTIMIZER_STEPS_PER_EPOCH = 175

BACKBONE_LR = 1e-5
FAST_LR = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 5.0
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
SCHEDULER_MIN_LR = 1e-7
EARLY_MIN_EPOCH = 4
EARLY_PATIENCE = 4
EARLY_MIN_DELTA = 1e-4

TWO_PASS_TOLERANCE = 5e-5
INITIAL_EQUIVALENCE_TOLERANCE = 5e-5

ARM_INSTANCE_CHUNK = {
    "B1": 4,
    "B2": 4,
    "B3": 2,
    "P256": 2,
}

ARM_RUN_SUBDIR = {
    "B1": "B1_3slice_256",
    "B2": "B2_5channel_256",
    "B3": "B3_5slice_meanfusion_256",
    "P256": "P256_a5af",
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
TARGET_INDEX = {target: index for index, target in enumerate(TARGET_ORDER)}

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
NNPU_TARGETS = [
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "lymphadenopathy",
    "mosaic_attenuation",
]
BCE_TARGETS = [target for target in TARGET_ORDER if target not in set(NNPU_TARGETS)]

PU_WEIGHT_SCHEDULE = {
    1: 0.00,
    2: 0.00,
    3: 0.05,
    4: 0.10,
    5: 0.15,
    6: 0.20,
    7: 0.25,
    8: 0.25,
    9: 0.25,
    10: 0.25,
    11: 0.25,
    12: 0.25,
}


# =============================================================================
# Generic utilities
# =============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_object:
        for chunk in iter(lambda: file_object.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tensor_state_sha256(state: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(text.rstrip() + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
    )


def atomic_csv(path: Path, rows: List[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file_object:
        writer = csv.DictWriter(file_object, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(path.parent),
        prefix="." + path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(path.parent),
        prefix="." + path.name + ".",
        suffix=".npz",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(str(temporary), **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file_object:
        reader = csv.DictReader(file_object)
        return list(reader.fieldnames or []), list(reader)


def import_module(path: Path):
    spec = importlib.util.spec_from_file_location("a5af_phase5_models_v12", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import model module: %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def choose_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("Phase 5 production protocol requires Apple MPS.")


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()


def mps_memory_snapshot() -> Dict[str, Optional[int]]:
    out = {
        "current_allocated_bytes": None,
        "driver_allocated_bytes": None,
    }
    try:
        out["current_allocated_bytes"] = int(torch.mps.current_allocated_memory())
    except Exception:
        pass
    try:
        out["driver_allocated_bytes"] = int(torch.mps.driver_allocated_memory())
    except Exception:
        pass
    return out


def set_forward_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)
    if device.type == "mps" and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def normalize_split(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"validation", "valid"}:
        return "val"
    if text == "training":
        return "train"
    if text == "testing":
        return "test"
    return text


def parse_float(text: Any, default: float = 0.0) -> float:
    value = str(text).strip()
    return default if value == "" else float(value)


def safe_float(value: float) -> Optional[float]:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


# =============================================================================
# Immutable dependency verification
# =============================================================================

def verify_exact_file(path: Path, expected_sha256: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError("%s SHA256 changed: %s != %s" % (label, actual, expected_sha256))


def verify_phase4_lock() -> Dict[str, Any]:
    if not PHASE4_POINTER.is_file():
        raise FileNotFoundError(PHASE4_POINTER)
    pointer = read_json(PHASE4_POINTER)
    if pointer.get("status") != "PASSED_PHASE4_A5AF_MODEL_IMPLEMENTATION_AND_MANDATORY_SMOKE_V1_2":
        raise RuntimeError("Phase-4 implementation pointer is not PASS.")
    if pointer.get("model_file_sha256") != EXPECTED_MODEL_SHA256:
        raise RuntimeError("Phase-4 pointer model SHA changed.")
    if pointer.get("summary_sha256") != EXPECTED_PHASE4_SUMMARY_SHA256:
        raise RuntimeError("Phase-4 summary SHA changed.")
    lock_path = Path(pointer["implementation_lock"]).resolve()
    if sha256_file(lock_path) != EXPECTED_PHASE4_LOCK_SHA256:
        raise RuntimeError("Phase-4 implementation lock SHA changed.")
    if lock_path.name != "A5AF_MODEL_IMPLEMENTATION_LOCK_V1_2.json":
        raise RuntimeError("Phase-4 pointer is not reconciled to the v1.2 lock name.")
    return pointer


def validate_architecture_contract(arch: Dict[str, Any]) -> None:
    if arch.get("version") != "phase1r2_a5af_architecture_contract_v1":
        raise RuntimeError("A5AF architecture-contract version changed.")
    if arch.get("status") != "LOCKED_FOR_CONTROLLED_EXPERIMENTAL_VALIDATION":
        raise RuntimeError("A5AF architecture-contract status changed.")
    if arch.get("candidate_name") != "A5AF-MIL":
        raise RuntimeError("A5AF candidate name changed.")

    input_contract = arch.get("input", {})
    if input_contract.get("five_slice_offsets") != [-2, -1, 0, 1, 2]:
        raise RuntimeError("Five-slice offsets changed.")
    if input_contract.get("three_slice_offsets") != [-1, 0, 1]:
        raise RuntimeError("Three-slice offsets changed.")
    if input_contract.get("image_size") != [256, 256]:
        raise RuntimeError("A5AF image size changed.")
    if input_contract.get("hu_clip") != [-1000, 400]:
        raise RuntimeError("A5AF HU clip changed.")
    if input_contract.get("physical_delta_z_embedding") is not False:
        raise RuntimeError("Unexpected physical delta-z embedding.")

    stem = arch.get("shared_slice_stem", {})
    expected_stem = {
        "backbone": "torchvision EfficientNet-B3 IMAGENET1K_V1",
        "slice_to_rgb": "repeat single HU slice to 3 channels",
        "stem_cut": "features[0:3]",
        "remaining_trunk": "features[3:]",
        "shared_weights": True,
        "local_topology_preflight_required": True,
    }
    for key, expected in expected_stem.items():
        if stem.get(key) != expected:
            raise RuntimeError("A5AF shared-stem contract changed: %s" % key)

    fusion = arch.get("p256_fusion", {})
    expected_fusion = {
        "relation": "concat(F0,Fi,Fi-F0,abs(Fi-F0))",
        "near_pair": [-1, 1],
        "far_pair": [-2, 2],
        "within_pair_softmax": True,
        "scale_gate": "softmax center/near/far",
        "fusion": "F0 + alpha_near*(N-F0) + alpha_far*(R-F0)",
        "center_residual": True,
        "initial_neighbor_weights": [0.5, 0.5],
        "initial_scale_weights": [0.2, 0.4, 0.4],
        "initial_equivalence": "P256 must equal B3 mean fusion before optimization",
    }
    for key, expected in expected_fusion.items():
        if fusion.get(key) != expected:
            raise RuntimeError("A5AF P256 fusion contract changed: %s" % key)

    study = arch.get("study_model", {})
    expected_study = {
        "feature_dim": 1536,
        "projection_dim": 512,
        "attention_dim": 128,
        "mil": "Gated Attention-MIL",
        "outputs": 17,
    }
    for key, expected in expected_study.items():
        if study.get(key) != expected:
            raise RuntimeError("A5AF study-model contract changed: %s" % key)


def validate_training_protocol(protocol: Dict[str, Any]) -> None:
    if protocol.get("version") != "phase1r2_a5af_ablation_training_protocol_v1":
        raise RuntimeError("A5AF training-protocol version changed.")
    if protocol.get("status") != "LOCKED_BEFORE_TRAINING":
        raise RuntimeError("A5AF training-protocol status changed.")
    if protocol.get("development") != {"train": 1393, "val": 298, "test": 0}:
        raise RuntimeError("Development split contract changed.")
    if protocol.get("target_order") != TARGET_ORDER:
        raise RuntimeError("Training-protocol target order changed.")
    if protocol.get("loss") != {"masked_bce": 10, "nnpu": 7, "disabled": 0}:
        raise RuntimeError("Training-protocol loss partition changed.")

    data = protocol.get("data", {})
    expected_data = {
        "image_size": [256, 256],
        "five_slice_offsets": [-2, -1, 0, 1, 2],
        "train_windows_per_case_per_epoch": 8,
        "validation_windows_per_case_max": 32,
        "same_shared_center_schedule": True,
        "B1_uses_only_5slice_valid_centers": True,
        "no_window_duplication": True,
        "augmentation": "disabled_for_primary_controlled_ablation",
    }
    for key, expected in expected_data.items():
        if data.get(key) != expected:
            raise RuntimeError("A5AF data contract changed: %s" % key)

    optimization = protocol.get("optimization", {})
    expected_optimization = {
        "optimizer": "AdamW",
        "microbatch_cases": 1,
        "gradient_accumulation_cases": 8,
        "backbone_lr": 1e-5,
        "fusion_mil_head_lr": 1e-4,
        "weight_decay": 1e-4,
        "gradient_clip_norm": 5.0,
        "gradient_checkpointing": True,
        "mixed_precision": False,
        "dataloader_workers": 0,
    }
    for key, expected in expected_optimization.items():
        if optimization.get(key) != expected:
            raise RuntimeError("A5AF optimization contract changed: %s" % key)

    scheduler = optimization.get("scheduler", {})
    if scheduler != {
        "name": "ReduceLROnPlateau",
        "factor": 0.5,
        "patience": 2,
        "min_lr": 1e-7,
    }:
        raise RuntimeError("A5AF scheduler contract changed.")

    epochs = protocol.get("epochs", {})
    if int(epochs.get("max", -1)) != 12:
        raise RuntimeError("Maximum epoch budget changed.")
    if int(epochs.get("min_before_early_stop", -1)) != 4:
        raise RuntimeError("Minimum early-stop epoch changed.")
    if int(epochs.get("early_stop_patience", -1)) != 4:
        raise RuntimeError("Early-stop patience changed.")
    if abs(float(epochs.get("min_delta", -1.0)) - 1e-4) > 1e-15:
        raise RuntimeError("Early-stop min-delta changed.")
    if list(epochs.get("pu_weights", [])) != [
        0.0, 0.0, 0.05, 0.10, 0.15, 0.20,
        0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
    ]:
        raise RuntimeError("PU-weight schedule changed.")

    selection = protocol.get("selection", {})
    if selection.get("checkpoint_targets") != CHECKPOINT_TARGETS:
        raise RuntimeError("Checkpoint targets changed.")
    if selection.get("primary") != "macro BAcc-4":
        raise RuntimeError("Primary checkpoint metric changed.")
    if selection.get("tie1") != "mean BAcc GGO + reticulation/fibrosis":
        raise RuntimeError("Checkpoint tie1 changed.")
    if selection.get("tie2") != "macro AUROC-4":
        raise RuntimeError("Checkpoint tie2 changed.")
    if selection.get("tie3") != "earlier epoch":
        raise RuntimeError("Checkpoint tie3 changed.")
    if selection.get("thresholds") != "validation-only Youden J / maximum balanced accuracy":
        raise RuntimeError("Threshold policy changed.")

    seeds = protocol.get("seeds", {})
    if seeds != {"primary": 42017, "secondary": [42018, 42019]}:
        raise RuntimeError("Prespecified seeds changed.")

    promotion = protocol.get("promotion", {})
    expected_promotion = {
        "P256_minus_B2_macro_BAcc4_min": 0.005,
        "P256_minus_B1_macro_BAcc4_min": 0.005,
        "max_per_confirmatory_drop_vs_B2": 0.01,
        "P256_macro_AUROC4_not_lower_than_B2": True,
        "secondary_seed_strong_reverse_prohibited": True,
        "test_rescue_prohibited": True,
    }
    if promotion != expected_promotion:
        raise RuntimeError("Prespecified P256 promotion rule changed.")


def validate_phase1r2_resolution_lock(value: Dict[str, Any]) -> None:
    if value.get("version") != "phase1r2_resolution_lock_v1":
        raise RuntimeError("Phase1R2 resolution-lock version changed.")
    if value.get("status") != "PASS_PHASE1R2_A5AF_CANDIDATE_AND_PROTOCOL_LOCKED":
        raise RuntimeError("Phase1R2 resolution lock is not PASS.")
    z = value.get("zspacing_adjudication", {})
    if float(z.get("global_median_spacing_mm", -1)) != 8.0:
        raise RuntimeError("Phase1R2 median spacing changed.")
    if int(z.get("dominant_8mm_studies", -1)) != 1991:
        raise RuntimeError("Phase1R2 dominant 8-mm study count changed.")
    if int(z.get("nonuniform_studies", -1)) != 3:
        raise RuntimeError("Phase1R2 nonuniform study count changed.")
    if z.get("decision") != "fixed index offsets [-2,-1,0,1,2]":
        raise RuntimeError("Phase1R2 sampling decision changed.")
    if z.get("delta_z_model_input") is not False:
        raise RuntimeError("Unexpected delta-z model input.")
    if value.get("test_used") is not False:
        raise RuntimeError("Phase1R2 metadata indicates Test use.")


def verify_upstream() -> Dict[str, Any]:
    verify_exact_file(MODEL_FILE, EXPECTED_MODEL_SHA256, "A5AF model")
    verify_exact_file(POLICY_LOCK, EXPECTED_POLICY_LOCK_SHA256, "training policy lock")
    verify_exact_file(POLICY_CSV, EXPECTED_POLICY_CSV_SHA256, "training policy CSV")
    verify_exact_file(PU_CSV, EXPECTED_PU_CSV_SHA256, "PU scenarios CSV")
    if not CANONICAL_SUPERVISION_POINTER.is_file():
        raise FileNotFoundError(CANONICAL_SUPERVISION_POINTER)
    verify_exact_file(ARCH_PATH, EXPECTED_ARCH_SHA256, "A5AF architecture contract")
    verify_exact_file(
        TRAIN_PROTOCOL_PATH,
        EXPECTED_TRAIN_PROTOCOL_SHA256,
        "A5AF training protocol",
    )

    arch = read_json(ARCH_PATH)
    validate_architecture_contract(arch)

    protocol = read_json(TRAIN_PROTOCOL_PATH)
    validate_training_protocol(protocol)

    if not PHASE1R2_PATH.is_file():
        raise FileNotFoundError(PHASE1R2_PATH)
    phase1r2 = read_json(PHASE1R2_PATH)
    validate_phase1r2_resolution_lock(phase1r2)

    phase4_pointer = verify_phase4_lock()

    hu = read_json(HU_POINTER)
    if hu.get("status") != "PASSED_HU256_V1_BUILT_VALIDATED_LOCKED":
        raise RuntimeError("HU256 pointer is not PASS.")
    if hu.get("canonical_lock_sha256") != EXPECTED_HU_LOCK_SHA256:
        raise RuntimeError("HU256 lock SHA changed.")
    if hu.get("manifest_sha256") != EXPECTED_HU_MANIFEST_SHA256:
        raise RuntimeError("HU256 manifest SHA changed.")
    verify_exact_file(
        Path(hu["canonical_lock"]),
        EXPECTED_HU_LOCK_SHA256,
        "HU256 canonical lock",
    )
    verify_exact_file(
        Path(hu["manifest"]),
        EXPECTED_HU_MANIFEST_SHA256,
        "HU256 manifest",
    )

    centers = read_json(CENTERS_POINTER)
    if centers.get("status") != "PASSED_PHASE3_SHARED_CENTERS_AND_MATCHED_SCHEDULES_LOCKED":
        raise RuntimeError("Phase-3 shared-center pointer is not PASS.")
    if centers.get("lock_sha256") != EXPECTED_PHASE3_LOCK_SHA256:
        raise RuntimeError("Phase-3 schedule lock SHA changed.")
    verify_exact_file(
        Path(centers["lock"]),
        EXPECTED_PHASE3_LOCK_SHA256,
        "Phase-3 schedule lock",
    )

    verify_exact_file(
        PHASE3R_SUMMARY,
        EXPECTED_PHASE3R_SUMMARY_SHA256,
        "Phase-3R reconciliation summary",
    )
    phase3r = read_json(PHASE3R_SUMMARY)
    if phase3r.get("status") != "PASSED_PHASE3R_DICOM_COUNT_AND_PATIENT_SPLIT_RECONCILED":
        raise RuntimeError("Phase-3R summary is not PASS.")
    if phase3r.get("phase3_final_closed") is not True:
        raise RuntimeError("Phase-3R is not final-closed.")
    if int(phase3r.get("patient_count", -1)) != 1992:
        raise RuntimeError("Phase-3R patient count changed.")
    if int(phase3r.get("unique_patient_count", -1)) != 1992:
        raise RuntimeError("Phase-3R unique patient count changed.")
    if int(phase3r.get("cross_partition_patient_overlap", -1)) != 0:
        raise RuntimeError("Phase-3R patient overlap is nonzero.")
    if int(phase3r.get("dicom_files_recounted", -1)) != 77756:
        raise RuntimeError("DICOM release count changed.")
    if phase3r.get("test_supervision_read") is not False:
        raise RuntimeError("Phase-3R metadata indicates Test-supervision read.")

    return {
        "phase4_pointer": phase4_pointer,
        "hu_pointer": hu,
        "centers_pointer": centers,
        "phase3r_summary": phase3r,
        "architecture_contract": arch,
        "protocol": protocol,
        "phase1r2_resolution_lock": phase1r2,
    }


# =============================================================================
# Policy and supervision
# =============================================================================

def parse_policy() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    headers, rows = read_csv(POLICY_CSV)
    required = {
        "target_index",
        "target",
        "loss_mode",
        "direct_gradient_enabled",
        "positive_class_weight",
        "pu_primary_scenario",
        "pu_primary_class_prior",
        "train_positive",
        "train_negative",
        "train_unlabeled",
        "val_positive",
        "val_negative",
        "val_unlabeled",
        "checkpoint_metric_eligible",
        "threshold_eligible",
    }
    missing = required - set(headers)
    if missing:
        raise RuntimeError("Canonical policy fields missing: %r" % sorted(missing))
    if len(rows) != 17:
        raise RuntimeError("Canonical policy row count changed.")

    by_target = {}
    counts = Counter()

    for index, row in enumerate(rows):
        target = row["target"]
        if index != int(row["target_index"]) or target != TARGET_ORDER[index]:
            raise RuntimeError("Target order/index changed in canonical policy.")
        if int(row["direct_gradient_enabled"]) != 1:
            raise RuntimeError("Active target direct gradient disabled: %s" % target)
        mode = row["loss_mode"]
        counts[mode] += 1
        positive_weight = None if row["positive_class_weight"] == "" else float(row["positive_class_weight"])
        prior = None if row["pu_primary_class_prior"] == "" else float(row["pu_primary_class_prior"])

        if mode == "masked_bce":
            if target not in BCE_TARGETS or positive_weight is None:
                raise RuntimeError("Masked-BCE policy invalid: %s" % target)
        elif mode == "nnpu":
            if target not in NNPU_TARGETS or prior is None or not (0.0 < prior < 1.0):
                raise RuntimeError("nnPU policy invalid: %s" % target)
            if row["pu_primary_scenario"] != "central":
                raise RuntimeError("Primary PU scenario is not central: %s" % target)
        else:
            raise RuntimeError("Unsupported active loss mode: %s" % mode)

        by_target[target] = {
            "target_index": index,
            "loss_mode": mode,
            "positive_class_weight": positive_weight,
            "pu_class_prior": prior,
            "train_positive": int(row["train_positive"]),
            "train_negative": int(row["train_negative"]),
            "train_unlabeled": int(row["train_unlabeled"]),
            "val_positive": int(row["val_positive"]),
            "val_negative": int(row["val_negative"]),
            "val_unlabeled": int(row["val_unlabeled"]),
            "checkpoint_metric_eligible": int(row["checkpoint_metric_eligible"]),
            "threshold_eligible": int(row["threshold_eligible"]),
        }

    if counts != {"masked_bce": 10, "nnpu": 7}:
        raise RuntimeError("Canonical loss counts changed: %r" % counts)

    pu_headers, pu_rows = read_csv(PU_CSV)
    pu_required = {"target", "scenario", "selected_for_primary_training", "class_prior"}
    if pu_required - set(pu_headers):
        raise RuntimeError("PU-scenario columns changed.")
    if len(pu_rows) != 21:
        raise RuntimeError("PU-scenario row count changed.")

    grouped = defaultdict(list)
    for row in pu_rows:
        grouped[row["target"]].append(row)

    crosscheck = {}
    for target in NNPU_TARGETS:
        target_rows = grouped[target]
        if len(target_rows) != 3 or {r["scenario"] for r in target_rows} != {"lower", "central", "upper"}:
            raise RuntimeError("PU scenario set changed: %s" % target)
        selected = [r for r in target_rows if int(r["selected_for_primary_training"]) == 1]
        if len(selected) != 1 or selected[0]["scenario"] != "central":
            raise RuntimeError("PU selected scenario changed: %s" % target)
        central = float(selected[0]["class_prior"])
        canonical = float(by_target[target]["pu_class_prior"])
        difference = abs(central - canonical)
        if difference > 1e-12:
            raise RuntimeError("PU prior cross-check failed: %s" % target)
        crosscheck[target] = {
            "policy_prior": canonical,
            "central_scenario_prior": central,
            "abs_difference": difference,
        }

    return by_target, {
        "counts": dict(counts),
        "pu_crosscheck": crosscheck,
    }


def canonical_lock_artifact_sha256(
    lock_manifest: Dict[str, Any],
    relative_suffix: str,
) -> str:
    artifacts = lock_manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise RuntimeError("Canonical supervision lock artifacts are missing.")

    matches = []
    for item in artifacts:
        if not isinstance(item, dict):
            continue
        relative_path = str(item.get("relative_path", "")).replace("\\", "/")
        if relative_path.endswith(relative_suffix):
            matches.append(item)

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one canonical lock artifact ending with %s; found %d"
            % (relative_suffix, len(matches))
        )

    expected_sha = str(matches[0].get("sha256", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise RuntimeError(
            "Canonical lock artifact SHA256 is invalid for %s"
            % relative_suffix
        )
    return expected_sha


def resolve_supervision_record(record: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    supervision = record.get("training_supervision")
    supervision_schema = "training_supervision"

    if not isinstance(supervision, dict):
        supervision = record.get("supervision")
        supervision_schema = "supervision_fallback"

    if not isinstance(supervision, dict):
        raise RuntimeError(
            "Canonical training supervision object missing for %s"
            % record.get("case_key")
        )

    target_order = supervision.get("target_order")
    if target_order is not None and list(target_order) != TARGET_ORDER:
        raise RuntimeError("Canonical %s target order changed." % supervision_schema)

    labels_value = supervision.get("labels")
    masks_value = supervision.get("masks")
    if not isinstance(labels_value, dict):
        raise RuntimeError("Canonical supervision labels are not target-keyed.")
    if not isinstance(masks_value, dict):
        raise RuntimeError("Canonical supervision masks are not target-keyed.")

    labels = []
    masks = []
    for target in TARGET_ORDER:
        mask = int(masks_value[target])
        if mask not in {0, 1}:
            raise RuntimeError("Non-binary canonical mask: %s" % target)

        label_value = labels_value.get(target)
        if label_value is None:
            if mask != 0:
                raise RuntimeError(
                    "Null canonical label has active mask: %s" % target
                )
            label = 0
        else:
            label = int(label_value)
            if label not in {0, 1}:
                raise RuntimeError("Non-binary canonical label: %s" % target)

        labels.append(label)
        masks.append(mask)

    return (
        np.asarray(labels, dtype=np.float32),
        np.asarray(masks, dtype=np.float32),
    )


def load_canonical_train_val_supervision() -> Tuple[
    Dict[str, Dict[str, np.ndarray]],
    Dict[str, Any],
]:
    if not CANONICAL_SUPERVISION_POINTER.is_file():
        raise FileNotFoundError(CANONICAL_SUPERVISION_POINTER)

    pointer = read_json(CANONICAL_SUPERVISION_POINTER)
    if pointer.get("version") != "phase4_training_supervision_17_v2":
        raise RuntimeError("Canonical supervision pointer version changed.")
    if pointer.get("status") != "CANONICAL":
        raise RuntimeError("Canonical supervision pointer is not CANONICAL.")
    if pointer.get("lock_manifest_sha256") != EXPECTED_CANONICAL_SUPERVISION_LOCK_SHA256:
        raise RuntimeError("Canonical supervision lock SHA changed.")

    lock_path = Path(pointer["lock_manifest"]).resolve()
    verify_exact_file(
        lock_path,
        EXPECTED_CANONICAL_SUPERVISION_LOCK_SHA256,
        "canonical training supervision lock",
    )

    lock_manifest = read_json(lock_path)
    if lock_manifest.get("release_status") != "CANONICAL":
        raise RuntimeError("Canonical supervision lock release_status changed.")
    if int(lock_manifest.get("artifact_count", -1)) != 12:
        raise RuntimeError("Canonical supervision artifact count changed.")

    lock_jsonl_sha = canonical_lock_artifact_sha256(
        lock_manifest,
        "supervision_v2/phase4_training_supervision_17_v2.jsonl",
    )

    # Independent historical validation record for this canonical release.
    if lock_jsonl_sha != EXPECTED_CANONICAL_SUPERVISION_JSONL_SHA256:
        raise RuntimeError(
            "Canonical lock JSONL SHA does not match the validated canonical "
            "supervision checksum: %s != %s"
            % (
                lock_jsonl_sha,
                EXPECTED_CANONICAL_SUPERVISION_JSONL_SHA256,
            )
        )

    jsonl_path = Path(pointer["primary_training_input"]).resolve()
    verify_exact_file(
        jsonl_path,
        lock_jsonl_sha,
        "canonical training supervision JSONL",
    )

    split_pattern = re.compile(
        r'"split"\s*:\s*"(train|val|test)"',
        flags=re.IGNORECASE,
    )

    records = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    case_level_test_rows_parsed = 0

    with jsonl_path.open("r", encoding="utf-8") as file_object:
        for line_number, raw_line in enumerate(file_object, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue

            match = split_pattern.search(raw_line)
            if match is None:
                raise RuntimeError(
                    "Split token missing from canonical supervision line %d"
                    % line_number
                )
            split = match.group(1).lower()
            split_counts[split] += 1

            # Critical development isolation:
            # Test rows are counted only from the raw split token and skipped
            # before JSON parsing, exactly as in the validated canonical 3D trainer.
            if split == "test":
                continue

            record = json.loads(raw_line)
            if not isinstance(record, dict):
                raise RuntimeError(
                    "Canonical supervision line %d is not a JSON object."
                    % line_number
                )

            case_key = str(record.get("case_key", ""))
            if not case_key.startswith("CASE_"):
                raise RuntimeError("Unsafe canonical supervision case key.")
            if case_key in records:
                raise RuntimeError(
                    "Duplicate canonical supervision case: %s" % case_key
                )

            labels, masks = resolve_supervision_record(record)
            records[case_key] = {
                "labels": labels,
                "masks": masks,
                "split": split,
            }

    if split_counts != EXPECTED_SPLITS:
        raise RuntimeError(
            "Canonical supervision split counts changed: %r"
            % split_counts
        )
    if len(records) != 1393 + 298:
        raise RuntimeError("Canonical development supervision count changed.")
    if case_level_test_rows_parsed != 0:
        raise RuntimeError("Case-level Test supervision was parsed.")

    return records, {
        "pointer": str(CANONICAL_SUPERVISION_POINTER),
        "lock_manifest": str(lock_path),
        "lock_manifest_sha256": sha256_file(lock_path),
        "jsonl": str(jsonl_path),
        "jsonl_sha256": sha256_file(jsonl_path),
        "jsonl_sha256_from_canonical_lock": lock_jsonl_sha,
        "supervision_schema": "training_supervision_first_with_supervision_fallback",
        "split_counts": split_counts,
        "development_records_parsed": len(records),
        "case_level_test_rows_parsed": 0,
    }


def validate_supervision_support_against_policy(
    supervision: Dict[str, Dict[str, Any]],
    cases: Dict[str, Dict[str, Any]],
    policy: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    support = {}

    for target_index, target in enumerate(TARGET_ORDER):
        row = {}
        for split in ["train", "val"]:
            selected = [
                supervision[case_key]
                for case_key, case in cases.items()
                if case["split"] == split
            ]
            masks = np.asarray(
                [record["masks"][target_index] for record in selected],
                dtype=np.float32,
            )
            labels = np.asarray(
                [record["labels"][target_index] for record in selected],
                dtype=np.float32,
            )
            active = masks > 0.5
            positive = int(np.sum(active & (labels > 0.5)))
            negative = int(np.sum(active & (labels <= 0.5)))
            unlabeled = int(len(selected) - positive - negative)

            expected_positive = int(policy[target][split + "_positive"])
            expected_negative = int(policy[target][split + "_negative"])
            expected_unlabeled = int(policy[target][split + "_unlabeled"])

            if (positive, negative, unlabeled) != (
                expected_positive,
                expected_negative,
                expected_unlabeled,
            ):
                raise RuntimeError(
                    "Canonical supervision/policy support mismatch for %s %s: "
                    "observed=%r expected=%r"
                    % (
                        target,
                        split,
                        (positive, negative, unlabeled),
                        (
                            expected_positive,
                            expected_negative,
                            expected_unlabeled,
                        ),
                    )
                )

            row[split] = {
                "positive": positive,
                "negative": negative,
                "unlabeled": unlabeled,
            }
        support[target] = row

    expected_checkpoint_validation = {
        "ground_glass_opacity": (147, 114),
        "reticulation_or_fibrosis": (171, 114),
        "parenchymal_abnormality": (174, 114),
        "bronchiectasis": (14, 120),
    }
    for target, expected in expected_checkpoint_validation.items():
        observed = (
            support[target]["val"]["positive"],
            support[target]["val"]["negative"],
        )
        if observed != expected:
            raise RuntimeError(
                "Checkpoint-target validation support changed for %s: %r != %r"
                % (target, observed, expected)
            )

    return {
        "all_17_targets_match_policy": True,
        "checkpoint_validation_support": {
            target: {
                "positive": support[target]["val"]["positive"],
                "negative": support[target]["val"]["negative"],
                "support": (
                    support[target]["val"]["positive"]
                    + support[target]["val"]["negative"]
                ),
            }
            for target in CHECKPOINT_TARGETS
        },
        "all_support": support,
    }


# =============================================================================
# Case and schedule manifests
# =============================================================================

def load_case_manifest() -> Dict[str, Dict[str, Any]]:
    if not CASE_MANIFEST.is_file():
        raise FileNotFoundError(CASE_MANIFEST)
    cases = {}
    split_counts = Counter()
    with CASE_MANIFEST.open("r", encoding="utf-8") as file_object:
        for raw in file_object:
            row = json.loads(raw)
            case_key = row["case_key"]
            split = normalize_split(row["split"])
            if case_key in cases:
                raise RuntimeError("Duplicate case in Phase-3 case manifest: %s" % case_key)
            row["split"] = split
            path = Path(row["hu256_path"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if tuple([int(row["depth"]), int(row["height"]), int(row["width"])]) != (64, 256, 256):
                raise RuntimeError("HU256 case shape metadata changed: %s" % case_key)
            if row["dtype"] != "int16":
                raise RuntimeError("HU256 dtype metadata changed: %s" % case_key)
            cases[case_key] = row
            split_counts[split] += 1

    if len(cases) != EXPECTED_CASES or dict(split_counts) != EXPECTED_SPLITS:
        raise RuntimeError("Phase-3 case manifest counts changed: %r" % dict(split_counts))
    return cases


def schedule_for_seed(seed: int) -> Tuple[Dict[Tuple[int, str], List[int]], Dict[str, List[int]]]:
    if seed not in SUPPORTED_SEEDS:
        raise RuntimeError("Unsupported prespecified seed: %s" % seed)

    train = defaultdict(list)
    validation = defaultdict(list)

    with SHARED_SCHEDULE.open("r", encoding="utf-8-sig", newline="") as file_object:
        reader = csv.DictReader(file_object)
        required = {
            "schedule_scope", "seed", "epoch", "case_key", "split",
            "window_rank", "center_index", "development_access",
        }
        if required - set(reader.fieldnames or []):
            raise RuntimeError("Phase-3 shared schedule columns changed.")

        for row in reader:
            scope = row["schedule_scope"]
            if scope == "train_epoch":
                if int(row["seed"]) != seed:
                    continue
                if row["split"] != "train" or row["development_access"] != "ALLOWED":
                    raise RuntimeError("Invalid development Train schedule row.")
                key = (int(row["epoch"]), row["case_key"])
                train[key].append((int(row["window_rank"]), int(row["center_index"])))
            elif scope == "validation_fixed":
                if row["split"] != "val" or row["development_access"] != "ALLOWED":
                    raise RuntimeError("Invalid development Validation schedule row.")
                validation[row["case_key"]].append((int(row["window_rank"]), int(row["center_index"])))
            elif scope == "test_locked":
                # Structural Test rows are present in the Phase-3 schedule but are never
                # loaded into the development context beyond this scope discriminator.
                continue
            else:
                raise RuntimeError("Unexpected schedule scope: %s" % scope)

    expected_train_keys = 1393 * MAX_EPOCHS
    if len(train) != expected_train_keys:
        raise RuntimeError("Primary Train schedule case-epoch count changed: %d" % len(train))
    if len(validation) != 298:
        raise RuntimeError("Validation schedule case count changed: %d" % len(validation))

    resolved_train = {}
    for key, rows in train.items():
        rows = sorted(rows)
        if len(rows) != TRAIN_WINDOWS or [rank for rank, _ in rows] != list(range(TRAIN_WINDOWS)):
            raise RuntimeError("Train schedule ranks changed: %r" % (key,))
        centers = [center for _, center in rows]
        if len(set(centers)) != TRAIN_WINDOWS:
            raise RuntimeError("Duplicate Train centers: %r" % (key,))
        if not all(2 <= center <= 61 for center in centers):
            raise RuntimeError("Out-of-range Train center: %r" % (key,))
        resolved_train[key] = centers

    resolved_val = {}
    for case_key, rows in validation.items():
        rows = sorted(rows)
        if len(rows) != VAL_WINDOWS or [rank for rank, _ in rows] != list(range(VAL_WINDOWS)):
            raise RuntimeError("Validation schedule ranks changed: %s" % case_key)
        centers = [center for _, center in rows]
        if len(set(centers)) != VAL_WINDOWS:
            raise RuntimeError("Duplicate Validation centers: %s" % case_key)
        resolved_val[case_key] = centers

    return resolved_train, resolved_val


def case_order_seed_int(seed: int, epoch: int) -> int:
    text = "PHASE5_A5AF_CASE_ORDER_V1_4|%d|%d" % (seed, epoch)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def generate_case_order(seed: int, train_keys: Sequence[str]) -> Dict[int, List[str]]:
    result = {}
    canonical = sorted(train_keys)
    for epoch in range(1, MAX_EPOCHS + 1):
        values = list(canonical)
        random.Random(case_order_seed_int(seed, epoch)).shuffle(values)
        if len(values) != 1393 or len(set(values)) != 1393:
            raise RuntimeError("Generated case order is invalid.")
        result[epoch] = values
    return result


def ensure_case_order_lock(seed: int, train_keys: Sequence[str]) -> Tuple[Dict[int, List[str]], Dict[str, Any]]:
    case_order = generate_case_order(seed, train_keys)
    csv_path = MANIFEST_ROOT / ("phase5_case_order_seed_%d_v1_4.csv" % seed)
    lock_path = MANIFEST_ROOT / ("PHASE5_CASE_ORDER_SEED_%d_V1_4_LOCK.json" % seed)

    rows = []
    for epoch in range(1, MAX_EPOCHS + 1):
        for rank, case_key in enumerate(case_order[epoch]):
            rows.append({
                "seed": seed,
                "epoch": epoch,
                "case_rank": rank,
                "case_key": case_key,
            })

    fields = ["seed", "epoch", "case_rank", "case_key"]
    content_lines = [",".join(fields)]
    for row in rows:
        content_lines.append("%d,%d,%d,%s" % (row["seed"], row["epoch"], row["case_rank"], row["case_key"]))
    canonical_content = "\n".join(content_lines) + "\n"
    expected_csv_sha = sha256_text(canonical_content)

    if csv_path.exists():
        if sha256_file(csv_path) != expected_csv_sha:
            raise RuntimeError("Existing Phase-5 case-order manifest differs: %s" % csv_path)
    else:
        atomic_text(csv_path, canonical_content)

    lock = {
        "version": "PHASE5_CASE_ORDER_V1_4",
        "status": "LOCKED_BEFORE_PRIMARY_TRAINING",
        "generated_utc": utc_now(),
        "seed": seed,
        "train_cases": 1393,
        "epochs": 12,
        "rows": len(rows),
        "algorithm": "SHA256-derived integer seed -> Python random.Random shuffle of sorted Train case keys",
        "csv": str(csv_path),
        "csv_sha256": expected_csv_sha,
        "test_cases_in_order": 0,
    }
    canonical_lock_text = json.dumps(lock, ensure_ascii=False, indent=2, allow_nan=False)
    if lock_path.exists():
        existing = read_json(lock_path)
        for key in ["version", "status", "seed", "train_cases", "epochs", "rows", "algorithm", "csv", "csv_sha256", "test_cases_in_order"]:
            if existing.get(key) != lock.get(key):
                raise RuntimeError("Existing Phase-5 case-order lock differs: %s" % key)
        lock = existing
    else:
        atomic_json(lock_path, lock)

    return case_order, {
        "csv": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "lock": str(lock_path),
        "lock_sha256": sha256_file(lock_path),
    }


# =============================================================================
# Initialization, model construction and optimizer
# =============================================================================

def imagenet_base_state() -> Dict[str, torch.Tensor]:
    model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    del model
    return state


def common_initialization(M, seed: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, str]]:
    base_state = imagenet_base_state()
    mil_state = M.make_common_mil_state(seed)
    return base_state, mil_state, {
        "imagenet_backbone_state_sha256": tensor_state_sha256(base_state),
        "common_mil_state_sha256": tensor_state_sha256(mil_state),
    }


def make_arm(M, arm: str, base_state, mil_state):
    if arm == "B1":
        left, right = M.make_b1_b2_pair(base_state, mil_state)
        del right
        return left
    if arm == "B2":
        left, right = M.make_b1_b2_pair(base_state, mil_state)
        del left
        return right
    if arm == "B3":
        left, right = M.make_b3_p256_pair(base_state, mil_state)
        del right
        return left
    if arm == "P256":
        left, right = M.make_b3_p256_pair(base_state, mil_state)
        del left
        return right
    raise RuntimeError("Unknown arm: %s" % arm)


def build_optimizer(model) -> torch.optim.Optimizer:
    backbone = []
    fast = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("mil.") or ".fusion." in name:
            fast.append(parameter)
        else:
            backbone.append(parameter)
    if not backbone or not fast:
        raise RuntimeError("Optimizer parameter grouping failed.")
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": BACKBONE_LR},
            {"params": fast, "lr": FAST_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )


def build_scheduler(optimizer) -> Any:
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=SCHEDULER_MIN_LR,
    )


# =============================================================================
# HU bags and memory-controlled forward
# =============================================================================

def load_bag_cpu(case: Dict[str, Any], centers: Sequence[int]) -> torch.Tensor:
    path = Path(case["hu256_path"])
    with np.load(str(path), allow_pickle=False) as archive:
        if archive.files != ["hu"]:
            raise RuntimeError("Unexpected HU256 NPZ keys: %s -> %r" % (path, archive.files))
        volume = archive["hu"]
        if tuple(volume.shape) != (64, 256, 256) or str(volume.dtype) != "int16":
            raise RuntimeError("HU256 array contract changed: %s" % path)
        windows = []
        for center in centers:
            indices = [center - 2, center - 1, center, center + 1, center + 2]
            if min(indices) < 0 or max(indices) >= 64 or len(set(indices)) != 5:
                raise RuntimeError("Invalid center: %s" % center)
            windows.append(torch.from_numpy(np.asarray(volume[indices], dtype=np.float32)))
    bag = torch.stack(windows, dim=0)
    return torch.clamp(bag, -1000.0, 400.0).add(1000.0).div(1400.0)


def encode_chunk(model, chunk: torch.Tensor, use_gradient_checkpointing: bool):
    encoded = model.encoder(
        chunk,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    if isinstance(encoded, tuple):
        encoded = encoded[0]
    return encoded


def forward_case(
    model,
    bag_cpu: torch.Tensor,
    arm: str,
    device: torch.device,
    use_gradient_checkpointing: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if bag_cpu.ndim != 4 or bag_cpu.shape[1:] != (5, 256, 256):
        raise RuntimeError("Expected case bag [K,5,256,256], got %r" % (tuple(bag_cpu.shape),))

    features = []
    chunk_size = ARM_INSTANCE_CHUNK[arm]
    for start in range(0, int(bag_cpu.shape[0]), chunk_size):
        stop = min(int(bag_cpu.shape[0]), start + chunk_size)
        chunk = bag_cpu[start:stop].to(device, non_blocking=False)
        feature = encode_chunk(model, chunk, use_gradient_checkpointing)
        features.append(feature)
        del chunk

    feature_matrix = torch.cat(features, dim=0)
    logits, attention = model.mil(feature_matrix.unsqueeze(0))
    return logits, attention


# =============================================================================
# Exact effective-batch update
# =============================================================================

def exact_two_pass_update(
    M,
    model,
    optimizer,
    arm: str,
    case_keys: Sequence[str],
    epoch: int,
    update_index: int,
    schedule: Dict[Tuple[int, str], List[int]],
    cases: Dict[str, Dict[str, Any]],
    supervision: Dict[str, Dict[str, np.ndarray]],
    policy: Dict[str, Dict[str, Any]],
    pu_weight: float,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    if not case_keys or len(case_keys) > TARGET_EFFECTIVE_CASES:
        raise RuntimeError("Invalid effective batch size: %d" % len(case_keys))

    model.set_deterministic_train_mode()

    first_logits = []
    label_rows = []
    mask_rows = []

    for position, case_key in enumerate(case_keys):
        forward_seed = seed + epoch * 1000003 + update_index * 101 + position
        set_forward_seed(forward_seed, device)
        bag = load_bag_cpu(cases[case_key], schedule[(epoch, case_key)])
        with torch.no_grad():
            logits, _ = forward_case(
                model=model,
                bag_cpu=bag,
                arm=arm,
                device=device,
                use_gradient_checkpointing=False,
            )
        synchronize(device)
        first_logits.append(logits.squeeze(0).detach().float().cpu().clone())
        label_rows.append(torch.from_numpy(supervision[case_key]["labels"]).float())
        mask_rows.append(torch.from_numpy(supervision[case_key]["masks"]).float())
        del bag, logits
        empty_cache(device)

    effective_logits = torch.stack(first_logits, dim=0).detach().requires_grad_(True)
    labels = torch.stack(label_rows, dim=0)
    masks = torch.stack(mask_rows, dim=0)

    total, details = M.compute_effective_batch_loss(
        effective_logits,
        labels,
        masks,
        policy,
        pu_weight,
    )
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite effective-batch objective.")

    total.backward()
    if effective_logits.grad is None:
        raise RuntimeError("Effective-logit gradients missing.")
    logit_gradients = effective_logits.grad.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    two_pass_max = 0.0
    head_gradient_seen = [False] * 17
    fusion_gradient_seen = False

    for position, case_key in enumerate(case_keys):
        forward_seed = seed + epoch * 1000003 + update_index * 101 + position
        set_forward_seed(forward_seed, device)
        bag = load_bag_cpu(cases[case_key], schedule[(epoch, case_key)])
        logits, _ = forward_case(
            model=model,
            bag_cpu=bag,
            arm=arm,
            device=device,
            use_gradient_checkpointing=True,
        )
        synchronize(device)

        difference = float(
            torch.max(
                torch.abs(logits.squeeze(0).detach().float().cpu() - first_logits[position])
            ).item()
        )
        two_pass_max = max(two_pass_max, difference)
        if difference > TWO_PASS_TOLERANCE:
            raise RuntimeError(
                "%s two-pass recomputation mismatch %s: %.10f > %.10f"
                % (arm, case_key, difference, TWO_PASS_TOLERANCE)
            )

        logits.squeeze(0).backward(gradient=logit_gradients[position].to(device))
        synchronize(device)
        del bag, logits
        empty_cache(device)

    for index, head in enumerate(model.mil.heads):
        head_gradient_seen[index] = any(
            parameter.grad is not None and float(parameter.grad.detach().abs().sum().cpu()) > 0.0
            for parameter in head.parameters()
        )

    if arm == "P256":
        fusion_gradient_seen = any(
            parameter.grad is not None and float(parameter.grad.detach().abs().sum().cpu()) > 0.0
            for name, parameter in model.named_parameters()
            if ".fusion." in name
        )

    gradient_norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        .detach().float().cpu().item()
    )
    optimizer.step()
    synchronize(device)

    return {
        "cases": len(case_keys),
        "total_loss": float(total.detach().cpu().item()),
        "bce_loss": float(details["bce_loss"]),
        "nnpu_loss": float(details["nnpu_loss"]),
        "bce_active_count": int(details["bce_active_count"]),
        "nnpu_active_count": int(details["nnpu_active_count"]),
        "pu_weight": float(pu_weight),
        "gradient_norm_preclip": gradient_norm,
        "two_pass_logit_max_abs_diff": two_pass_max,
        "head_gradient_seen": head_gradient_seen,
        "fusion_gradient_seen": fusion_gradient_seen,
        "mps_memory": mps_memory_snapshot(),
    }


# =============================================================================
# Validation metrics and checkpoint selection
# =============================================================================

def balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    predictions = predictions.astype(np.int64)
    positive = labels == 1
    negative = labels == 0
    if not positive.any() or not negative.any():
        return float("nan")
    sensitivity = float((predictions[positive] == 1).mean())
    specificity = float((predictions[negative] == 0).mean())
    return 0.5 * (sensitivity + specificity)


def auroc_rank(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = float(ranks[labels == 1].sum())
    return (
        positive_rank_sum
        - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positive_count = int((labels == 1).sum())
    if positive_count == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    cumulative_positive = np.cumsum(sorted_labels == 1)
    ranks = np.arange(1, len(sorted_labels) + 1, dtype=np.float64)
    precision = cumulative_positive / ranks
    return float(precision[sorted_labels == 1].sum() / positive_count)


def select_threshold(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    labels = labels.astype(np.int64)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    candidates = np.unique(np.concatenate([
        np.asarray([0.0, 0.5, 1.0], dtype=np.float64),
        scores.astype(np.float64),
    ]))
    best_threshold = None
    best_bacc = -float("inf")
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int64)
        bacc = balanced_accuracy(labels, predictions)
        if (
            bacc > best_bacc + 1e-12
            or (
                abs(bacc - best_bacc) <= 1e-12
                and best_threshold is not None
                and (
                    abs(float(threshold) - 0.5) < abs(float(best_threshold) - 0.5) - 1e-12
                    or (
                        abs(abs(float(threshold) - 0.5) - abs(float(best_threshold) - 0.5)) <= 1e-12
                        and float(threshold) < float(best_threshold)
                    )
                )
            )
            or best_threshold is None
        ):
            best_bacc = float(bacc)
            best_threshold = float(threshold)
    return float(best_threshold), float(best_bacc)


def validate_arm(
    model,
    arm: str,
    val_keys: Sequence[str],
    val_schedule: Dict[str, List[int]],
    cases: Dict[str, Dict[str, Any]],
    supervision: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    logits_rows = []
    labels_rows = []
    masks_rows = []
    started = time.perf_counter()

    with torch.no_grad():
        for index, case_key in enumerate(val_keys, start=1):
            bag = load_bag_cpu(cases[case_key], val_schedule[case_key])
            logits, _ = forward_case(
                model=model,
                bag_cpu=bag,
                arm=arm,
                device=device,
                use_gradient_checkpointing=False,
            )
            synchronize(device)
            logits_rows.append(logits.squeeze(0).detach().float().cpu().numpy())
            labels_rows.append(supervision[case_key]["labels"])
            masks_rows.append(supervision[case_key]["masks"])
            del bag, logits
            if index % 20 == 0 or index == len(val_keys):
                empty_cache(device)
                gc.collect()
            if index % 50 == 0 or index == len(val_keys):
                print("  validation %s: %d/%d" % (arm, index, len(val_keys)), flush=True)

    logits_matrix = np.asarray(logits_rows, dtype=np.float32)
    probabilities = 1.0 / (1.0 + np.exp(-logits_matrix.astype(np.float64)))
    labels_matrix = np.asarray(labels_rows, dtype=np.float32)
    masks_matrix = np.asarray(masks_rows, dtype=np.float32)

    per_target = {}
    thresholds = {}
    for target_index, target in enumerate(TARGET_ORDER):
        eligible = masks_matrix[:, target_index] > 0.5
        labels = labels_matrix[eligible, target_index].astype(np.int64)
        scores = probabilities[eligible, target_index].astype(np.float64)

        positives = int((labels == 1).sum())
        negatives = int((labels == 0).sum())
        threshold, bacc = select_threshold(labels, scores)
        auroc = auroc_rank(labels, scores)
        auprc = average_precision(labels, scores)

        thresholds[target] = safe_float(threshold)
        per_target[target] = {
            "support": int(len(labels)),
            "positive": positives,
            "negative": negatives,
            "threshold": safe_float(threshold),
            "balanced_accuracy": safe_float(bacc),
            "auroc": safe_float(auroc),
            "auprc": safe_float(auprc),
        }

    def mean_metric(targets: Sequence[str], key: str) -> float:
        values = [per_target[target][key] for target in targets]
        if any(value is None for value in values):
            raise RuntimeError("Required validation metric undefined: %s %s" % (targets, key))
        return float(np.mean([float(value) for value in values]))

    macro_bacc4 = mean_metric(CHECKPOINT_TARGETS, "balanced_accuracy")
    primary_mean_bacc = mean_metric(PRIMARY_TARGETS, "balanced_accuracy")
    macro_auroc4 = mean_metric(CHECKPOINT_TARGETS, "auroc")
    macro_auprc4 = mean_metric(CHECKPOINT_TARGETS, "auprc")
    elapsed = time.perf_counter() - started

    return {
        "case_count": len(val_keys),
        "logits": logits_matrix,
        "probabilities": probabilities.astype(np.float32),
        "labels": labels_matrix,
        "masks": masks_matrix,
        "thresholds": thresholds,
        "per_target": per_target,
        "macro_bacc4": macro_bacc4,
        "primary_mean_bacc": primary_mean_bacc,
        "macro_auroc4": macro_auroc4,
        "macro_auprc4": macro_auprc4,
        "elapsed_seconds": elapsed,
        "seconds_per_study": elapsed / len(val_keys),
    }


def selection_better(candidate: Dict[str, Any], best: Optional[Dict[str, Any]]) -> bool:
    if best is None:
        return True
    comparisons = [
        ("macro_bacc4", 1.0),
        ("primary_mean_bacc", 1.0),
        ("macro_auroc4", 1.0),
    ]
    for key, _ in comparisons:
        left = float(candidate[key])
        right = float(best[key])
        if left > right + 1e-12:
            return True
        if left < right - 1e-12:
            return False
    return int(candidate["epoch"]) < int(best["epoch"])


# =============================================================================
# Context and preflight
# =============================================================================

def build_context(seed: int) -> Dict[str, Any]:
    upstream = verify_upstream()
    policy, policy_meta = parse_policy()
    cases = load_case_manifest()

    train_keys = sorted([key for key, value in cases.items() if value["split"] == "train"])
    val_keys = sorted([key for key, value in cases.items() if value["split"] == "val"])
    test_keys = sorted([key for key, value in cases.items() if value["split"] == "test"])
    if (len(train_keys), len(val_keys), len(test_keys)) != (1393, 298, 301):
        raise RuntimeError("Split counts changed.")

    supervision, supervision_source = load_canonical_train_val_supervision()
    if set(supervision) != (set(train_keys) | set(val_keys)):
        raise RuntimeError(
            "Canonical supervision development case set does not match Phase-3 cases."
        )
    for case_key in train_keys:
        if supervision[case_key]["split"] != "train":
            raise RuntimeError("Canonical supervision Train split mismatch.")
    for case_key in val_keys:
        if supervision[case_key]["split"] != "val":
            raise RuntimeError("Canonical supervision Validation split mismatch.")

    support_validation = validate_supervision_support_against_policy(
        supervision=supervision,
        cases=cases,
        policy=policy,
    )

    train_schedule, val_schedule = schedule_for_seed(seed)
    if set(case_key for _, case_key in train_schedule) != set(train_keys):
        raise RuntimeError("Train schedule case set changed.")
    if set(val_schedule) != set(val_keys):
        raise RuntimeError("Validation schedule case set changed.")

    case_order, case_order_lock = ensure_case_order_lock(seed, train_keys)

    device = choose_device()
    M = import_module(MODEL_FILE)
    if M.TARGET_ORDER != TARGET_ORDER:
        raise RuntimeError("Model target order changed.")
    if len(M.IndependentGatedAttentionMIL().heads) != 17:
        raise RuntimeError("Model no longer has 17 independent heads.")

    return {
        "seed": seed,
        "upstream": upstream,
        "policy": policy,
        "policy_meta": policy_meta,
        "cases": cases,
        "train_keys": train_keys,
        "val_keys": val_keys,
        "supervision": supervision,
        "supervision_source": supervision_source,
        "supervision_support_validation": support_validation,
        "train_schedule": train_schedule,
        "val_schedule": val_schedule,
        "case_order": case_order,
        "case_order_lock": case_order_lock,
        "device": device,
        "M": M,
    }


def epoch_gradient_policy_selftest(M, policy: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Verify the prespecified epoch-1/2 versus epoch-3+ head-gradient contract.

    Epochs 1-2 have PU weight 0 by design. Therefore the 10 masked-BCE output
    columns must receive nonzero effective-logit gradients while all 7 nnPU
    output columns must have exactly zero gradient. Once the PU weight is
    positive, all 17 output columns must receive nonzero gradient.
    """
    labels = torch.zeros((8, 17), dtype=torch.float32)
    masks = torch.zeros((8, 17), dtype=torch.float32)

    for index, target in enumerate(TARGET_ORDER):
        if target in BCE_TARGETS:
            masks[:, index] = 1.0
            labels[0, index] = 1.0
        else:
            # case 0 = positive, cases 1..7 = unlabeled
            masks[0, index] = 1.0
            labels[0, index] = 1.0

    results = {}

    for name, pu_weight in [("epoch1_2", 0.0), ("epoch3_plus", 0.25)]:
        logits = torch.randn((8, 17), dtype=torch.float32, requires_grad=True)
        total, details = M.compute_effective_batch_loss(
            logits,
            labels,
            masks,
            policy,
            pu_weight,
        )
        total.backward()

        if logits.grad is None:
            raise RuntimeError("Epoch-gradient policy self-test produced no logit gradients.")

        gradient_l1 = [
            float(logits.grad[:, index].abs().sum().item())
            for index in range(17)
        ]

        bce_nonzero = all(
            gradient_l1[TARGET_INDEX[target]] > 0.0
            for target in BCE_TARGETS
        )
        nnpu_nonzero_count = sum(
            gradient_l1[TARGET_INDEX[target]] > 0.0
            for target in NNPU_TARGETS
        )

        if not bce_nonzero:
            raise RuntimeError(
                "Epoch-gradient policy self-test failed: at least one BCE output has zero gradient."
            )

        if pu_weight == 0.0:
            if nnpu_nonzero_count != 0:
                raise RuntimeError(
                    "Epoch-gradient policy self-test failed: nnPU outputs have nonzero gradient at PU weight 0."
                )
        else:
            if nnpu_nonzero_count != 7:
                raise RuntimeError(
                    "Epoch-gradient policy self-test failed: not all 7 nnPU outputs receive gradient after PU activation."
                )

        results[name] = {
            "pu_weight": pu_weight,
            "bce_nonzero_gradient_heads": 10,
            "nnpu_nonzero_gradient_heads": nnpu_nonzero_count,
            "loss_bce_active_count": int(details["bce_active_count"]),
            "loss_nnpu_active_count": int(details["nnpu_active_count"]),
        }

    return results


def preflight(seed: int) -> Dict[str, Any]:
    started = time.time()
    context = build_context(seed)
    M = context["M"]
    base_state, mil_state, fingerprints = common_initialization(M, seed)
    epoch_gradient_policy = epoch_gradient_policy_selftest(
        M,
        context["policy"],
    )

    # Mandatory paired equivalence is rechecked at production resolution using
    # one real Train case and all 8 scheduled windows, through the same
    # memory-controlled chunked forward used in production.
    first_case = context["case_order"][1][0]
    bag = load_bag_cpu(
        context["cases"][first_case],
        context["train_schedule"][(1, first_case)],
    )

    b1, b2 = M.make_b1_b2_pair(base_state, mil_state)
    b1.to(context["device"]).eval()
    b2.to(context["device"]).eval()
    with torch.no_grad():
        l1, a1 = forward_case(
            b1, bag, "B1", context["device"], False
        )
        l2, a2 = forward_case(
            b2, bag, "B2", context["device"], False
        )
    b1_b2_logit = M.max_abs_tensor(l1, l2)
    b1_b2_attn = M.max_abs_tensor(a1, a2)
    if max(b1_b2_logit, b1_b2_attn) > INITIAL_EQUIVALENCE_TOLERANCE:
        raise RuntimeError("Production preflight B1/B2 equivalence failed.")
    del b1, b2, l1, l2, a1, a2
    empty_cache(context["device"])

    b3, p256 = M.make_b3_p256_pair(base_state, mil_state)
    b3.to(context["device"]).eval()
    p256.to(context["device"]).eval()
    with torch.no_grad():
        l3, a3 = forward_case(
            b3, bag, "B3", context["device"], False
        )
        lp, ap = forward_case(
            p256, bag, "P256", context["device"], False
        )
    b3_p_logit = M.max_abs_tensor(l3, lp)
    b3_p_attn = M.max_abs_tensor(a3, ap)
    if max(b3_p_logit, b3_p_attn) > INITIAL_EQUIVALENCE_TOLERANCE:
        raise RuntimeError("Production preflight B3/P256 equivalence failed.")
    del b3, p256, l3, lp, a3, ap, bag
    empty_cache(context["device"])

    report = TEST_ROOT / ("phase5_production_preflight_v1_4_%s" % stamp())
    report.mkdir(parents=False, exist_ok=False)

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED_PHASE5_A5AF_PRODUCTION_TRAINER_PREFLIGHT_V1_4",
        "seed": seed,
        "device": str(context["device"]),
        "train_validation_test_development": [1393, 298, 0],
        "test_supervision_values_parsed": False,
        "test_HU_loaded": False,
        "report_text_used": False,
        "training_run": False,
        "arms": ["B1", "B2", "B3", "P256"],
        "loss": {"masked_bce": 10, "nnpu": 7, "disabled": 0},
        "canonical_training_supervision": context["supervision_source"],
        "supervision_support_validation": context["supervision_support_validation"],
        "train_windows_per_case_per_epoch": 8,
        "validation_windows_per_case": 32,
        "target_effective_cases": 8,
        "full_effective_updates_per_epoch": FULL_UPDATES_PER_EPOCH,
        "final_partial_cases_per_epoch": FINAL_PARTIAL_CASES,
        "optimizer_steps_per_epoch": OPTIMIZER_STEPS_PER_EPOCH,
        "initialization_fingerprints": fingerprints,
        "epoch_gradient_policy_selftest": epoch_gradient_policy,
        "initial_equivalence": {
            "B1_B2_logit_max_abs_diff": b1_b2_logit,
            "B1_B2_attention_max_abs_diff": b1_b2_attn,
            "B3_P256_logit_max_abs_diff": b3_p_logit,
            "B3_P256_attention_max_abs_diff": b3_p_attn,
            "tolerance": INITIAL_EQUIVALENCE_TOLERANCE,
        },
        "case_order_lock": context["case_order_lock"],
        "model_sha256": EXPECTED_MODEL_SHA256,
        "phase4_implementation_lock_sha256": EXPECTED_PHASE4_LOCK_SHA256,
        "phase3_schedule_lock_sha256": EXPECTED_PHASE3_LOCK_SHA256,
        "training_policy_lock_sha256": EXPECTED_POLICY_LOCK_SHA256,
        "trainer_sha256": sha256_file(Path(__file__).resolve()),
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(report / "phase5_production_preflight_summary_v1_4.json", summary)
    atomic_text(report / "phase5_production_preflight_verdict_v1_4.txt", summary["status"])

    pointer = {
        "version": VERSION,
        "status": summary["status"],
        "report_directory": str(report),
        "summary": str(report / "phase5_production_preflight_summary_v1_4.json"),
        "summary_sha256": sha256_file(report / "phase5_production_preflight_summary_v1_4.json"),
        "trainer_sha256": summary["trainer_sha256"],
        "model_sha256": EXPECTED_MODEL_SHA256,
        "seed": seed,
    }
    atomic_json(CURRENT_PREFLIGHT, pointer)

    print("=" * 112)
    print("PHASE 5 — A5AF PRODUCTION TRAINER PREFLIGHT")
    print("=" * 112)
    print("Status                         :", summary["status"])
    print("Device                         :", context["device"])
    print("Train / Validation / Test used : 1393 / 298 / 0")
    print("Canonical supervision SHA      :", context["supervision_source"]["jsonl_sha256"])
    print("SHA from canonical lock        :", context["supervision_source"]["jsonl_sha256_from_canonical_lock"])
    print("Supervision schema             :", context["supervision_source"]["supervision_schema"])
    checkpoint_support = context["supervision_support_validation"]["checkpoint_validation_support"]
    print("Validation GGO pos/neg          :", checkpoint_support["ground_glass_opacity"]["positive"], "/", checkpoint_support["ground_glass_opacity"]["negative"])
    print("Validation Retic pos/neg        :", checkpoint_support["reticulation_or_fibrosis"]["positive"], "/", checkpoint_support["reticulation_or_fibrosis"]["negative"])
    print("Validation Parenchymal pos/neg  :", checkpoint_support["parenchymal_abnormality"]["positive"], "/", checkpoint_support["parenchymal_abnormality"]["negative"])
    print("Validation Bronchiectasis p/n   :", checkpoint_support["bronchiectasis"]["positive"], "/", checkpoint_support["bronchiectasis"]["negative"])
    print("Train windows/case/epoch       : 8")
    print("Validation windows/case        : 32")
    print("Optimizer steps/epoch          : 175 = 174x8-case + final 1-case partial")
    print("Epoch 1-2 head gradient rule   : 10 BCE nonzero / 7 nnPU zero")
    print("Epoch 3+ head gradient rule    : 17/17 nonzero")
    print("B1/B2 initial diff             :", b1_b2_logit)
    print("B3/P256 initial diff           :", b3_p_logit)
    print("Test supervision parsed        : False")
    print("Test HU loaded                 : False")
    print("Training run                   : False")
    print("Report                         :", report)
    print("=" * 112)
    return summary


# =============================================================================
# Production smoke at actual K=8
# =============================================================================

def smoke(seed: int) -> Dict[str, Any]:
    context = build_context(seed)
    M = context["M"]
    device = context["device"]
    phase4_summary = read_json(Path(context["upstream"]["phase4_pointer"]["summary"]))
    smoke_cases = list(phase4_summary["selected_train_cases"])
    if len(smoke_cases) != 8 or any(context["cases"][key]["split"] != "train" for key in smoke_cases):
        raise RuntimeError("Phase-4 set-cover smoke cases changed.")

    val_key = context["val_keys"][0]
    base_state, mil_state, fingerprints = common_initialization(M, seed)
    results = {}

    for arm in ["B1", "B2", "B3", "P256"]:
        print("Production K=8 exact smoke:", arm, flush=True)
        model = make_arm(M, arm, base_state, mil_state)
        model.to(device)
        model.set_deterministic_train_mode()
        optimizer = build_optimizer(model)

        before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
        }

        details = exact_two_pass_update(
            M=M,
            model=model,
            optimizer=optimizer,
            arm=arm,
            case_keys=smoke_cases,
            epoch=1,
            update_index=0,
            schedule=context["train_schedule"],
            cases=context["cases"],
            supervision=context["supervision"],
            policy=context["policy"],
            pu_weight=0.25,
            device=device,
            seed=seed,
        )
        if details["bce_active_count"] != 10 or details["nnpu_active_count"] != 7:
            raise RuntimeError("%s production smoke did not activate 10 BCE + 7 nnPU." % arm)
        if not all(details["head_gradient_seen"]):
            raise RuntimeError("%s production smoke did not reach all 17 heads." % arm)
        if arm == "P256" and not details["fusion_gradient_seen"]:
            raise RuntimeError("P256 production smoke fusion gradient is zero.")

        max_change = 0.0
        for name, parameter in model.named_parameters():
            max_change = max(
                max_change,
                float(torch.max(torch.abs(parameter.detach().cpu() - before[name])).item()),
            )
        if max_change <= 0.0:
            raise RuntimeError("%s production smoke optimizer did not update parameters." % arm)

        model.eval()
        with torch.no_grad():
            val_bag = load_bag_cpu(context["cases"][val_key], context["val_schedule"][val_key])
            val_logits, val_attention = forward_case(
                model=model,
                bag_cpu=val_bag,
                arm=arm,
                device=device,
                use_gradient_checkpointing=False,
            )
        synchronize(device)
        if tuple(val_logits.shape) != (1, 17) or tuple(val_attention.shape) != (1, 32):
            raise RuntimeError("%s K=32 validation smoke shape mismatch." % arm)

        results[arm] = {
            "effective_cases": 8,
            "windows_per_train_case": 8,
            "validation_windows": 32,
            "bce_active_count": details["bce_active_count"],
            "nnpu_active_count": details["nnpu_active_count"],
            "gradient_norm_preclip": details["gradient_norm_preclip"],
            "two_pass_logit_max_abs_diff": details["two_pass_logit_max_abs_diff"],
            "head_gradients_nonzero": sum(details["head_gradient_seen"]),
            "fusion_gradient_nonzero": details["fusion_gradient_seen"],
            "max_parameter_change": max_change,
            "validation_logits_shape": list(val_logits.shape),
            "validation_attention_shape": list(val_attention.shape),
        }

        del model, optimizer, val_bag, val_logits, val_attention
        empty_cache(device)
        gc.collect()

    report = TEST_ROOT / ("phase5_production_smoke_v1_4_%s" % stamp())
    report.mkdir(parents=False, exist_ok=False)
    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED_PHASE5_A5AF_PRODUCTION_K8_SMOKE_V1_4",
        "seed": seed,
        "device": str(device),
        "smoke_train_cases": smoke_cases,
        "validation_case": val_key,
        "arms": results,
        "all_four_arms_passed": set(results) == {"B1", "B2", "B3", "P256"},
        "all_17_heads_gradient_verified": True,
        "p256_fusion_gradient_verified": True,
        "initialization_fingerprints": fingerprints,
        "test_supervision_values_parsed": False,
        "test_HU_loaded": False,
        "full_training_run": False,
        "trainer_sha256": sha256_file(Path(__file__).resolve()),
        "model_sha256": EXPECTED_MODEL_SHA256,
    }
    atomic_json(report / "phase5_production_smoke_summary_v1_4.json", summary)
    atomic_text(report / "phase5_production_smoke_verdict_v1_4.txt", summary["status"])
    pointer = {
        "version": VERSION,
        "status": summary["status"],
        "report_directory": str(report),
        "summary": str(report / "phase5_production_smoke_summary_v1_4.json"),
        "summary_sha256": sha256_file(report / "phase5_production_smoke_summary_v1_4.json"),
        "trainer_sha256": summary["trainer_sha256"],
        "model_sha256": EXPECTED_MODEL_SHA256,
        "seed": seed,
    }
    atomic_json(CURRENT_SMOKE, pointer)

    print("=" * 112)
    print("PHASE 5 — PRODUCTION K=8 SMOKE")
    print("=" * 112)
    print("Status :", summary["status"])
    for arm in ["B1", "B2", "B3", "P256"]:
        row = results[arm]
        print(
            "%s | two-pass=%.10f | heads=%d/17 | grad=%.6f | update=%.10f"
            % (
                arm,
                row["two_pass_logit_max_abs_diff"],
                row["head_gradients_nonzero"],
                row["gradient_norm_preclip"],
                row["max_parameter_change"],
            )
        )
    print("Test supervision parsed : False")
    print("Test HU loaded          : False")
    print("Full training           : False")
    print("Report                  :", report)
    print("=" * 112)
    return summary


# =============================================================================
# Production training and resume
# =============================================================================

def arm_run_root(arm: str, seed: int) -> Path:
    return RUNS_ROOT / ARM_RUN_SUBDIR[arm] / ("seed_%d_primary_v1_4" % seed)


def contract_for_arm(
    arm: str,
    seed: int,
    context: Dict[str, Any],
    fingerprints: Dict[str, str],
) -> Dict[str, Any]:
    return {
        "version": "PHASE5_A5AF_ARM_RUN_CONTRACT_V1_4",
        "arm": arm,
        "seed": seed,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "phase4_implementation_lock_sha256": EXPECTED_PHASE4_LOCK_SHA256,
        "phase3_schedule_lock_sha256": EXPECTED_PHASE3_LOCK_SHA256,
        "training_policy_lock_sha256": EXPECTED_POLICY_LOCK_SHA256,
        "canonical_training_supervision_lock_sha256": EXPECTED_CANONICAL_SUPERVISION_LOCK_SHA256,
        "canonical_training_supervision_jsonl_sha256": EXPECTED_CANONICAL_SUPERVISION_JSONL_SHA256,
        "a5af_training_protocol_sha256": EXPECTED_TRAIN_PROTOCOL_SHA256,
        "case_order_lock": context["case_order_lock"],
        "initialization_fingerprints": fingerprints,
        "train_cases": 1393,
        "validation_cases": 298,
        "test_cases": 0,
        "train_windows_per_case_per_epoch": 8,
        "validation_windows_per_case": 32,
        "target_effective_cases": 8,
        "optimizer_steps_per_epoch": 175,
        "final_partial_cases_per_epoch": 1,
        "optimizer": {
            "name": "AdamW",
            "backbone_lr": BACKBONE_LR,
            "fusion_mil_head_lr": FAST_LR,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
        },
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "factor": SCHEDULER_FACTOR,
            "patience": SCHEDULER_PATIENCE,
            "min_lr": SCHEDULER_MIN_LR,
        },
        "max_epochs": 12,
        "early_stopping": {
            "minimum_epoch": 4,
            "patience": 4,
            "minimum_delta": EARLY_MIN_DELTA,
        },
        "checkpoint_targets": CHECKPOINT_TARGETS,
        "checkpoint_tie_break": [
            "macro_bacc4",
            "primary_mean_bacc",
            "macro_auroc4",
            "earlier_epoch",
        ],
        "test_access_during_development": False,
        "augmentation": False,
        "gradient_checkpointing_second_pass": True,
        "batchnorm_running_stats": "frozen",
        "stochastic_depth": "disabled_during_optimization",
    }


def ensure_run_contract(
    run_root: Path,
    contract: Dict[str, Any],
) -> Tuple[Path, str]:
    contract_path = run_root / "run_contract.json"
    contract_text = json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False)
    contract_sha = sha256_text(contract_text + "\n")
    if contract_path.exists():
        if sha256_file(contract_path) != contract_sha:
            raise RuntimeError("Existing run contract differs: %s" % contract_path)
    else:
        atomic_text(contract_path, contract_text)
    return contract_path, contract_sha


def checkpoint_payload(
    arm: str,
    seed: int,
    epoch: int,
    model,
    optimizer,
    scheduler,
    history: List[Dict[str, Any]],
    best_selection: Optional[Dict[str, Any]],
    early_best: float,
    patience_counter: int,
    contract_sha256: str,
) -> Dict[str, Any]:
    return {
        "version": VERSION,
        "arm": arm,
        "seed": seed,
        "completed_epoch": epoch,
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history,
        "best_selection": best_selection,
        "early_best": early_best,
        "patience_counter": patience_counter,
        "run_contract_sha256": contract_sha256,
    }


def load_resume(
    last_checkpoint: Path,
    model,
    optimizer,
    scheduler,
    contract_sha256: str,
    device: torch.device,
) -> Tuple[int, List[Dict[str, Any]], Optional[Dict[str, Any]], float, int]:
    if not last_checkpoint.is_file():
        return 1, [], None, -float("inf"), 0

    payload = torch.load(last_checkpoint, map_location="cpu")
    if payload.get("run_contract_sha256") != contract_sha256:
        raise RuntimeError("Resume checkpoint run contract mismatch.")
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])

    # AdamW state tensors must follow the model to MPS.
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)

    completed_epoch = int(payload["completed_epoch"])
    history = list(payload.get("history", []))
    best = payload.get("best_selection")
    early_best = float(payload.get("early_best", -float("inf")))
    patience = int(payload.get("patience_counter", 0))
    print("Resume: completed epoch %d; restarting at epoch %d" % (completed_epoch, completed_epoch + 1), flush=True)
    return completed_epoch + 1, history, best, early_best, patience


def write_history(path: Path, history: List[Dict[str, Any]]) -> None:
    fields = [
        "epoch", "pu_weight", "train_mean_total_loss", "train_mean_bce_loss",
        "train_mean_nnpu_loss", "train_gradient_norm_mean", "train_two_pass_max",
        "macro_bacc4", "primary_mean_bacc", "macro_auroc4", "macro_auprc4",
        "ggo_bacc", "retic_bacc", "parenchymal_bacc", "bronchiectasis_bacc",
        "validation_seconds", "validation_seconds_per_study", "epoch_seconds",
        "lr_backbone", "lr_fast", "patience_counter",
    ]
    atomic_csv(path, history, fields)


def train_arm(arm: str, seed: int) -> Dict[str, Any]:
    if arm not in ARM_RUN_SUBDIR:
        raise RuntimeError("Unknown arm: %s" % arm)

    context = build_context(seed)
    M = context["M"]
    device = context["device"]
    base_state, mil_state, fingerprints = common_initialization(M, seed)
    model = make_arm(M, arm, base_state, mil_state)
    model.to(device)
    model.set_deterministic_train_mode()
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)

    run_root = arm_run_root(arm, seed)
    run_root.mkdir(parents=True, exist_ok=True)
    checkpoints = run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    final_summary_path = run_root / "training_summary.json"
    final_verdict_path = run_root / "training_verdict.txt"
    if final_summary_path.is_file():
        existing = read_json(final_summary_path)
        if existing.get("status") in {"COMPLETED_MAX_EPOCHS", "EARLY_STOPPED"}:
            print("%s already completed; reusing final run." % arm)
            print(json.dumps(existing, ensure_ascii=False, indent=2))
            return existing

    contract = contract_for_arm(arm, seed, context, fingerprints)
    contract_path, contract_sha = ensure_run_contract(run_root, contract)

    last_checkpoint = checkpoints / "last_checkpoint.pt"
    best_checkpoint = checkpoints / "best_checkpoint.pt"

    start_epoch, history, best_selection, early_best, patience_counter = load_resume(
        last_checkpoint,
        model,
        optimizer,
        scheduler,
        contract_sha,
        device,
    )

    val_keys = context["val_keys"]
    maximum_current_allocated = 0
    maximum_driver_allocated = 0
    total_training_started = time.perf_counter()
    status = "COMPLETED_MAX_EPOCHS"

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_started = time.perf_counter()
        pu_weight = PU_WEIGHT_SCHEDULE[epoch]
        order = context["case_order"][epoch]
        if set(order) != set(context["train_keys"]):
            raise RuntimeError("Epoch case order does not cover exact Train split.")

        loss_weighted_total = 0.0
        bce_weighted_total = 0.0
        nnpu_weighted_total = 0.0
        gradient_norms = []
        two_pass_values = []
        seen_cases = 0
        update_count = 0
        epoch_head_seen = [False] * 17
        epoch_fusion_seen = False

        for start in range(0, len(order), TARGET_EFFECTIVE_CASES):
            case_keys = order[start:start + TARGET_EFFECTIVE_CASES]
            details = exact_two_pass_update(
                M=M,
                model=model,
                optimizer=optimizer,
                arm=arm,
                case_keys=case_keys,
                epoch=epoch,
                update_index=update_count,
                schedule=context["train_schedule"],
                cases=context["cases"],
                supervision=context["supervision"],
                policy=context["policy"],
                pu_weight=pu_weight,
                device=device,
                seed=seed,
            )
            update_count += 1
            seen_cases += len(case_keys)
            loss_weighted_total += details["total_loss"] * len(case_keys)
            bce_weighted_total += details["bce_loss"] * len(case_keys)
            nnpu_weighted_total += details["nnpu_loss"] * len(case_keys)
            gradient_norms.append(details["gradient_norm_preclip"])
            two_pass_values.append(details["two_pass_logit_max_abs_diff"])
            epoch_head_seen = [
                left or right
                for left, right in zip(epoch_head_seen, details["head_gradient_seen"])
            ]
            epoch_fusion_seen = epoch_fusion_seen or details["fusion_gradient_seen"]

            memory = details["mps_memory"]
            if memory["current_allocated_bytes"] is not None:
                maximum_current_allocated = max(maximum_current_allocated, int(memory["current_allocated_bytes"]))
            if memory["driver_allocated_bytes"] is not None:
                maximum_driver_allocated = max(maximum_driver_allocated, int(memory["driver_allocated_bytes"]))

            if seen_cases % 80 < len(case_keys) or seen_cases == len(order):
                print(
                    "  train %s epoch %d: %d/%d cases | updates=%d/%d"
                    % (arm, epoch, seen_cases, len(order), update_count, OPTIMIZER_STEPS_PER_EPOCH),
                    flush=True,
                )

        if seen_cases != 1393 or update_count != OPTIMIZER_STEPS_PER_EPOCH:
            raise RuntimeError("Epoch case/update accounting changed.")
        bce_indices = [TARGET_INDEX[target] for target in BCE_TARGETS]
        nnpu_indices = [TARGET_INDEX[target] for target in NNPU_TARGETS]

        missing_bce_head_gradients = [
            TARGET_ORDER[index]
            for index in bce_indices
            if not epoch_head_seen[index]
        ]
        if missing_bce_head_gradients:
            raise RuntimeError(
                "%s epoch %d did not deliver gradient to all 10 masked-BCE heads: %r"
                % (arm, epoch, missing_bce_head_gradients)
            )

        if pu_weight <= 0.0:
            unexpected_nnpu_head_gradients = [
                TARGET_ORDER[index]
                for index in nnpu_indices
                if epoch_head_seen[index]
            ]
            if unexpected_nnpu_head_gradients:
                raise RuntimeError(
                    "%s epoch %d produced unexpected nnPU-head gradient while PU weight is zero: %r"
                    % (arm, epoch, unexpected_nnpu_head_gradients)
                )
        else:
            missing_nnpu_head_gradients = [
                TARGET_ORDER[index]
                for index in nnpu_indices
                if not epoch_head_seen[index]
            ]
            if missing_nnpu_head_gradients:
                raise RuntimeError(
                    "%s epoch %d did not deliver gradient to all 7 nnPU heads after PU activation: %r"
                    % (arm, epoch, missing_nnpu_head_gradients)
                )

        if arm == "P256" and pu_weight > 0.0 and not epoch_fusion_seen:
            raise RuntimeError("P256 fusion received no gradient in epoch %d." % epoch)

        validation = validate_arm(
            model=model,
            arm=arm,
            val_keys=val_keys,
            val_schedule=context["val_schedule"],
            cases=context["cases"],
            supervision=context["supervision"],
            device=device,
        )

        candidate = {
            "epoch": epoch,
            "macro_bacc4": validation["macro_bacc4"],
            "primary_mean_bacc": validation["primary_mean_bacc"],
            "macro_auroc4": validation["macro_auroc4"],
            "macro_auprc4": validation["macro_auprc4"],
        }
        improved_best = selection_better(candidate, best_selection)
        if improved_best:
            best_selection = dict(candidate)
            best_payload = checkpoint_payload(
                arm=arm,
                seed=seed,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                best_selection=best_selection,
                early_best=early_best,
                patience_counter=patience_counter,
                contract_sha256=contract_sha,
            )
            best_payload["validation_thresholds"] = validation["thresholds"]
            best_payload["validation_per_target"] = validation["per_target"]
            atomic_torch_save(best_checkpoint, best_payload)
            atomic_npz(
                run_root / "best_validation_predictions.npz",
                case_keys=np.asarray(val_keys, dtype=str),
                logits=validation["logits"],
                probabilities=validation["probabilities"],
                labels=validation["labels"],
                masks=validation["masks"],
            )
            atomic_json(
                run_root / "best_validation_metrics.json",
                {
                    "version": VERSION,
                    "arm": arm,
                    "seed": seed,
                    "best_selection": best_selection,
                    "thresholds": validation["thresholds"],
                    "per_target": validation["per_target"],
                    "validation_seconds": validation["elapsed_seconds"],
                    "validation_seconds_per_study": validation["seconds_per_study"],
                },
            )

        scheduler.step(validation["macro_bacc4"])

        if validation["macro_bacc4"] > early_best + EARLY_MIN_DELTA:
            early_best = validation["macro_bacc4"]
            patience_counter = 0
        else:
            patience_counter += 1

        epoch_seconds = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch,
            "pu_weight": pu_weight,
            "train_mean_total_loss": loss_weighted_total / seen_cases,
            "train_mean_bce_loss": bce_weighted_total / seen_cases,
            "train_mean_nnpu_loss": nnpu_weighted_total / seen_cases,
            "train_gradient_norm_mean": float(np.mean(gradient_norms)),
            "train_two_pass_max": float(max(two_pass_values)),
            "macro_bacc4": validation["macro_bacc4"],
            "primary_mean_bacc": validation["primary_mean_bacc"],
            "macro_auroc4": validation["macro_auroc4"],
            "macro_auprc4": validation["macro_auprc4"],
            "ggo_bacc": validation["per_target"]["ground_glass_opacity"]["balanced_accuracy"],
            "retic_bacc": validation["per_target"]["reticulation_or_fibrosis"]["balanced_accuracy"],
            "parenchymal_bacc": validation["per_target"]["parenchymal_abnormality"]["balanced_accuracy"],
            "bronchiectasis_bacc": validation["per_target"]["bronchiectasis"]["balanced_accuracy"],
            "validation_seconds": validation["elapsed_seconds"],
            "validation_seconds_per_study": validation["seconds_per_study"],
            "epoch_seconds": epoch_seconds,
            "lr_backbone": float(optimizer.param_groups[0]["lr"]),
            "lr_fast": float(optimizer.param_groups[1]["lr"]),
            "patience_counter": patience_counter,
        }
        history.append(row)
        write_history(run_root / "history.csv", history)

        last_payload = checkpoint_payload(
            arm=arm,
            seed=seed,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            history=history,
            best_selection=best_selection,
            early_best=early_best,
            patience_counter=patience_counter,
            contract_sha256=contract_sha,
        )
        atomic_torch_save(last_checkpoint, last_payload)

        print(
            "Epoch %02d/%02d | %s | PU=%.2f | macro4=%.6f | primary=%.6f | AUROC4=%.6f | best=%.6f@%s | patience=%d/%d"
            % (
                epoch,
                MAX_EPOCHS,
                arm,
                pu_weight,
                validation["macro_bacc4"],
                validation["primary_mean_bacc"],
                validation["macro_auroc4"],
                float(best_selection["macro_bacc4"]),
                str(best_selection["epoch"]),
                patience_counter,
                EARLY_PATIENCE,
            ),
            flush=True,
        )

        if epoch >= EARLY_MIN_EPOCH and patience_counter >= EARLY_PATIENCE:
            status = "EARLY_STOPPED"
            break

    if best_selection is None or not best_checkpoint.is_file():
        raise RuntimeError("Training finished without a best checkpoint.")

    total_seconds = time.perf_counter() - total_training_started
    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": status,
        "arm": arm,
        "seed": seed,
        "completed_epochs": len(history),
        "best_epoch": int(best_selection["epoch"]),
        "best_macro_bacc4": float(best_selection["macro_bacc4"]),
        "best_primary_mean_bacc": float(best_selection["primary_mean_bacc"]),
        "best_macro_auroc4": float(best_selection["macro_auroc4"]),
        "best_macro_auprc4": float(best_selection["macro_auprc4"]),
        "best_checkpoint": str(best_checkpoint),
        "best_checkpoint_sha256": sha256_file(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "last_checkpoint_sha256": sha256_file(last_checkpoint),
        "history": str(run_root / "history.csv"),
        "history_sha256": sha256_file(run_root / "history.csv"),
        "run_contract": str(contract_path),
        "run_contract_sha256": contract_sha,
        "parameter_counts": M.parameter_count(model),
        "maximum_sampled_mps_current_allocated_bytes": maximum_current_allocated,
        "maximum_sampled_mps_driver_allocated_bytes": maximum_driver_allocated,
        "training_invocation_seconds": total_seconds,
        "best_validation_seconds_per_study": read_json(run_root / "best_validation_metrics.json")["validation_seconds_per_study"],
        "flops": None,
        "flops_status": "DEFERRED_TO_PHASE6_COMPLEXITY_AUDIT_BEFORE_PROMOTION_DECISION",
        "test_supervision_values_parsed": False,
        "test_HU_loaded": False,
        "test_inference_run": False,
        "report_text_used": False,
        "legacy_checkpoint_used": False,
        "feature_cache_384_used": False,
        "trainer_sha256": sha256_file(Path(__file__).resolve()),
        "model_sha256": EXPECTED_MODEL_SHA256,
    }
    atomic_json(final_summary_path, summary)
    atomic_text(final_verdict_path, status)

    print("=" * 112)
    print("PHASE 5 ARM COMPLETE")
    print("=" * 112)
    print("Arm                :", arm)
    print("Status             :", status)
    print("Completed epochs   :", len(history))
    print("Best epoch         :", summary["best_epoch"])
    print("Best Macro BAcc-4  :", summary["best_macro_bacc4"])
    print("Best Macro AUROC-4 :", summary["best_macro_auroc4"])
    print("Best checkpoint    :", best_checkpoint)
    print("Test used          : False")
    print("=" * 112)
    return summary


# =============================================================================
# Primary completion report
# =============================================================================

def finalize_primary(seed: int) -> Dict[str, Any]:
    if seed != PRIMARY_SEED:
        raise RuntimeError("Primary finalization requires seed 42017.")

    arms = {}
    for arm in ["B1", "B2", "B3", "P256"]:
        path = arm_run_root(arm, seed) / "training_summary.json"
        if not path.is_file():
            raise RuntimeError("Missing completed arm summary: %s" % arm)
        summary = read_json(path)
        if summary.get("status") not in {"COMPLETED_MAX_EPOCHS", "EARLY_STOPPED"}:
            raise RuntimeError("Arm is not scientifically completed: %s" % arm)
        if summary.get("test_supervision_values_parsed") is not False or summary.get("test_HU_loaded") is not False:
            raise RuntimeError("Test access flag changed: %s" % arm)
        arms[arm] = {
            "summary": str(path),
            "summary_sha256": sha256_file(path),
            "status": summary["status"],
            "best_epoch": summary["best_epoch"],
            "best_macro_bacc4": summary["best_macro_bacc4"],
            "best_primary_mean_bacc": summary["best_primary_mean_bacc"],
            "best_macro_auroc4": summary["best_macro_auroc4"],
            "best_macro_auprc4": summary["best_macro_auprc4"],
            "best_checkpoint": summary["best_checkpoint"],
            "best_checkpoint_sha256": summary["best_checkpoint_sha256"],
        }

    report = TEST_ROOT / ("phase5_primary_training_completion_v1_4_%s" % stamp())
    report.mkdir(parents=False, exist_ok=False)

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED_PHASE5_PRIMARY_B1_B2_B3_P256_TRAINING_COMPLETE_V1_4",
        "seed": seed,
        "arms": arms,
        "development_train_validation_test": [1393, 298, 0],
        "promotion_evaluated": False,
        "next_step": (
            "Phase 6 validation-only promotion and complexity audit: compute "
            "P256-vs-B2 and P256-vs-B1 prespecified gates, FLOPs/complexity, "
            "then decide whether P256 is promoted to P384 and matched C2D/C3D."
        ),
        "test_supervision_values_parsed": False,
        "test_HU_loaded": False,
        "test_inference_run": False,
        "trainer_sha256": sha256_file(Path(__file__).resolve()),
        "model_sha256": EXPECTED_MODEL_SHA256,
    }
    atomic_json(report / "phase5_primary_training_completion_summary_v1_4.json", summary)
    atomic_text(
        report / "phase5_primary_training_completion_verdict_v1_4.txt",
        summary["status"],
    )

    checksum_rows = []
    for path in sorted(report.iterdir()):
        if path.is_file():
            checksum_rows.append({
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "filename": path.name,
            })
    atomic_csv(report / "OUTPUT_SHA256SUMS.tsv", checksum_rows, ["sha256", "bytes", "filename"])

    pointer = {
        "version": VERSION,
        "status": summary["status"],
        "report_directory": str(report),
        "summary": str(report / "phase5_primary_training_completion_summary_v1_4.json"),
        "summary_sha256": sha256_file(report / "phase5_primary_training_completion_summary_v1_4.json"),
        "seed": seed,
        "trainer_sha256": summary["trainer_sha256"],
        "model_sha256": EXPECTED_MODEL_SHA256,
        "canonical_training_supervision_jsonl_sha256": EXPECTED_CANONICAL_SUPERVISION_JSONL_SHA256,
    }
    atomic_json(CURRENT_PRIMARY, pointer)

    zip_path = Path.home() / "Desktop" / (report.name + ".zip")
    if zip_path.exists():
        zip_path = Path.home() / "Desktop" / (report.name + "_" + stamp() + ".zip")
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(report.iterdir()):
            if path.is_file():
                archive.write(str(path), arcname=path.name)

    print("=" * 112)
    print("PHASE 5 PRIMARY TRAINING COMPLETE")
    print("=" * 112)
    print("Status :", summary["status"])
    for arm in ["B1", "B2", "B3", "P256"]:
        row = arms[arm]
        print(
            "%s | best_epoch=%s | macro4=%.6f | AUROC4=%.6f"
            % (arm, row["best_epoch"], row["best_macro_bacc4"], row["best_macro_auroc4"])
        )
    print("Promotion evaluated : False")
    print("Test used           : False")
    print("Report ZIP          :", zip_path)
    print("Report ZIP SHA256   :", sha256_file(zip_path))
    print("=" * 112)
    return summary


# =============================================================================
# CLI
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--smoke-only", action="store_true")
    mode.add_argument("--train-arm", choices=["B1", "B2", "B3", "P256"])
    mode.add_argument("--finalize-primary", action="store_true")
    parser.add_argument("--seed", type=int, default=PRIMARY_SEED)
    args = parser.parse_args()

    if args.seed not in SUPPORTED_SEEDS:
        raise RuntimeError("Seed is not prespecified: %s" % args.seed)

    if args.preflight_only:
        preflight(args.seed)
    elif args.smoke_only:
        smoke(args.seed)
    elif args.train_arm:
        train_arm(args.train_arm, args.seed)
    elif args.finalize_primary:
        finalize_primary(args.seed)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        raise SystemExit(1)
