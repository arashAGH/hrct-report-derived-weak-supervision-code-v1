#!/bin/bash
set -euo pipefail

# ==============================================================================
# PHASE 6B — B1-256 LOCKED INTERNAL-TEST INFERENCE v1
#
# Purpose:
#   Run ONE image-only inference pass for the already-trained B1 3-slice 256x256
#   checkpoint on the locked 301-case internal Test partition.
#
# Scientific separation:
#   - Test HU: READ
#   - Test supervision/labels: NOT READ
#   - Threshold-based evaluation: NOT RUN
#   - Statistics: NOT RUN
#   - Retraining / tuning: FALSE
#
# A successful run produces cryptographically locked predictions. Evaluation
# must occur in a separate later stage.
# ==============================================================================

PROJECT="${HRCT_FAIR_ROOT:?Set HRCT_FAIR_ROOT to the fair-comparison workspace}"

TRAINER="$PROJECT/03_models/phase5_training_v1_4/phase5_a5af_production_trainer_v1_4.py"
MODEL="$PROJECT/03_models/a5af_models_v1_2.py"

CASE_MANIFEST="$PROJECT/02_manifests/phase3_centers_v1/case_manifest_256.jsonl"
SHARED_SCHEDULE="$PROJECT/02_manifests/phase3_centers_v1/shared_center_schedule.csv"
PHASE3_LOCK="$PROJECT/02_manifests/phase3_centers_v1/PHASE3_CENTER_SCHEDULE_LOCK.json"

PRIMARY_POINTER="$PROJECT/04_tests/CURRENT_PHASE5_PRIMARY_TRAINING_V1_4.json"

B1_RUN="$PROJECT/05_runs/B1_3slice_256/seed_42017_primary_v1_4"
B1_SUMMARY="$B1_RUN/training_summary.json"
B1_BEST="$B1_RUN/checkpoints/best_checkpoint.pt"
B1_VAL_METRICS="$B1_RUN/best_validation_metrics.json"

EVAL_ROOT="$PROJECT/07_locked_evaluation"
FINAL_DIR="$EVAL_ROOT/B1_3slice_256_seed42017_internal_test_inference_v1"
CURRENT_POINTER="$EVAL_ROOT/CURRENT_B1_256_TEST_INFERENCE_V1.json"

EXPECTED_TRAINER_SHA="8e3dcab8bc803ced8ce5aa98899de345cb190f6bdd1c8cd18942e4f53676f15f"
EXPECTED_MODEL_SHA="5c433500d3991289b1e52c4874c37cdd29ffd6c0ea972b0c1bc5c0575b827783"
EXPECTED_PHASE3_LOCK_SHA="716d6f654a95ceb63979c2c4420ce248e4823a90d20b58a506c38095f6f01ad2"
EXPECTED_PHASE5_COMPLETION_SUMMARY_SHA="5e4e58139c70d77587cdb30597020d6851a0978f87803713d37c85577446e5a3"

EXPECTED_B1_BEST_EPOCH="8"
EXPECTED_B1_MACRO_BACC4="0.8926123421237824"
EXPECTED_B1_MACRO_AUROC4="0.9295374404073301"

STAMP="$(date '+%Y%m%d_%H%M%S')"
TMP_DIR="$EVAL_ROOT/.phase6b_b1_256_test_inference_tmp_${STAMP}"
LOG="$PROJECT/logs/phase6b_b1_256_locked_test_inference_v1_${STAMP}.log"
RESULT_ZIP="$HOME/Desktop/phase6b_b1_256_test_inference_lock_v1_${STAMP}.zip"

sha() {
    /usr/bin/shasum -a 256 "$1" | /usr/bin/awk '{print $1}'
}

fail() {
    echo
    echo "======================================================================"
    echo "PHASE 6B B1-256 TEST INFERENCE BLOCKED / FAILED"
    echo "======================================================================"
    echo "$1"
    echo
    echo "Retraining                  : FALSE"
    echo "Test supervision read       : FALSE"
    echo "Threshold evaluation        : FALSE"
    echo "Statistical analysis        : FALSE"
    echo "======================================================================"
    exit 1
}

verify_file() {
    local path="$1"
    local expected="$2"
    local label="$3"
    [ -f "$path" ] || fail "Missing $label: $path"
    local observed
    observed="$(sha "$path")"
    [ "$observed" = "$expected" ] || fail "$label SHA256 mismatch: $observed != $expected"
    printf '%-38s : PASSED\n' "$label SHA256"
}

echo "======================================================================"
echo "PHASE 6B — B1-256 LOCKED INTERNAL-TEST INFERENCE v1"
echo "======================================================================"
echo "Model                       : B1 / 3-slice EfficientNet-B3"
echo "In-plane resolution         : 256 x 256"
echo "Seed                        : 42017"
echo "Expected selected epoch     : 8"
echo "Internal Test cases         : 301"
echo
echo "Retraining                  : FALSE"
echo "Validation tuning           : FALSE"
echo "Test HU                     : READ DURING INFERENCE"
echo "Test supervision / labels   : NOT READ"
echo "Threshold evaluation        : FALSE"
echo "Statistics                  : FALSE"
echo "======================================================================"
echo

[ -d "$PROJECT" ] || fail "Project root not found."
mkdir -p "$EVAL_ROOT" "$PROJECT/logs"

[ ! -e "$FINAL_DIR" ] || fail "Final B1-256 Test inference already exists. Refusing to overwrite or rerun."
[ ! -e "$CURRENT_POINTER" ] || fail "Current B1-256 Test inference pointer already exists. Refusing duplicate Test inference."
[ ! -e "$TMP_DIR" ] || fail "Unexpected temporary inference directory collision."

verify_file "$TRAINER" "$EXPECTED_TRAINER_SHA" "Phase-5 trainer"
verify_file "$MODEL" "$EXPECTED_MODEL_SHA" "A5AF model"
verify_file "$PHASE3_LOCK" "$EXPECTED_PHASE3_LOCK_SHA" "Phase-3 schedule lock"

[ -f "$PRIMARY_POINTER" ] || fail "Phase-5 primary completion pointer is missing."
[ -f "$B1_SUMMARY" ] || fail "B1 training summary is missing."
[ -f "$B1_BEST" ] || fail "B1 best checkpoint is missing."
[ -f "$B1_VAL_METRICS" ] || fail "B1 best-validation metrics are missing."
[ -f "$CASE_MANIFEST" ] || fail "HU256 case manifest is missing."
[ -f "$SHARED_SCHEDULE" ] || fail "Shared-center schedule is missing."

source "${HRCT_VENV_PATH:?Set HRCT_VENV_PATH to the project virtualenv}/bin/activate" \
    || fail "Could not activate the project virtual environment."

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=0

export PROJECT TRAINER MODEL CASE_MANIFEST SHARED_SCHEDULE PHASE3_LOCK
export PRIMARY_POINTER B1_RUN B1_SUMMARY B1_BEST B1_VAL_METRICS
export EVAL_ROOT FINAL_DIR CURRENT_POINTER TMP_DIR
export EXPECTED_TRAINER_SHA EXPECTED_MODEL_SHA EXPECTED_PHASE3_LOCK_SHA
export EXPECTED_PHASE5_COMPLETION_SUMMARY_SHA
export EXPECTED_B1_BEST_EPOCH EXPECTED_B1_MACRO_BACC4 EXPECTED_B1_MACRO_AUROC4

set +e
/usr/bin/caffeinate -dimsu \
python3 -u - <<'PY' 2>&1 | tee "$LOG"
from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torchvision.models import efficientnet_b3

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def atomic_json(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)

def atomic_text(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def atomic_npz(path: Path, **arrays):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)

def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")

def normalize_split(value: str) -> str:
    x = str(value).strip().lower()
    if x in {"train", "training"}:
        return "train"
    if x in {"val", "validation", "valid"}:
        return "val"
    if x in {"test", "testing"}:
        return "test"
    raise RuntimeError(f"Unexpected split value: {value!r}")

def choose_device():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")
    return torch.device("mps")

# -----------------------------------------------------------------------------
# Locked paths
# -----------------------------------------------------------------------------

PROJECT = Path(os.environ["PROJECT"])
TRAINER = Path(os.environ["TRAINER"])
MODEL = Path(os.environ["MODEL"])
CASE_MANIFEST = Path(os.environ["CASE_MANIFEST"])
SHARED_SCHEDULE = Path(os.environ["SHARED_SCHEDULE"])
PHASE3_LOCK = Path(os.environ["PHASE3_LOCK"])

PRIMARY_POINTER = Path(os.environ["PRIMARY_POINTER"])
B1_RUN = Path(os.environ["B1_RUN"])
B1_SUMMARY = Path(os.environ["B1_SUMMARY"])
B1_BEST = Path(os.environ["B1_BEST"])
B1_VAL_METRICS = Path(os.environ["B1_VAL_METRICS"])

FINAL_DIR = Path(os.environ["FINAL_DIR"])
CURRENT_POINTER = Path(os.environ["CURRENT_POINTER"])
TMP_DIR = Path(os.environ["TMP_DIR"])

EXPECTED_TRAINER_SHA = os.environ["EXPECTED_TRAINER_SHA"]
EXPECTED_MODEL_SHA = os.environ["EXPECTED_MODEL_SHA"]
EXPECTED_PHASE3_LOCK_SHA = os.environ["EXPECTED_PHASE3_LOCK_SHA"]
EXPECTED_PHASE5_COMPLETION_SUMMARY_SHA = os.environ["EXPECTED_PHASE5_COMPLETION_SUMMARY_SHA"]

EXPECTED_B1_BEST_EPOCH = int(os.environ["EXPECTED_B1_BEST_EPOCH"])
EXPECTED_B1_MACRO_BACC4 = float(os.environ["EXPECTED_B1_MACRO_BACC4"])
EXPECTED_B1_MACRO_AUROC4 = float(os.environ["EXPECTED_B1_MACRO_AUROC4"])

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
CHECKPOINT_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

# -----------------------------------------------------------------------------
# Re-verify immutable upstream training lock.
# -----------------------------------------------------------------------------

if sha256_file(TRAINER) != EXPECTED_TRAINER_SHA:
    raise RuntimeError("Phase-5 trainer SHA changed.")
if sha256_file(MODEL) != EXPECTED_MODEL_SHA:
    raise RuntimeError("A5AF model SHA changed.")
if sha256_file(PHASE3_LOCK) != EXPECTED_PHASE3_LOCK_SHA:
    raise RuntimeError("Phase-3 schedule lock SHA changed.")

pointer = json.loads(PRIMARY_POINTER.read_text(encoding="utf-8"))
if pointer.get("status") != "PASSED_PHASE5_PRIMARY_B1_B2_B3_P256_TRAINING_COMPLETE_V1_4":
    raise RuntimeError("Phase-5 primary completion status is not PASS.")
if int(pointer.get("seed", -1)) != 42017:
    raise RuntimeError("Phase-5 primary seed changed.")
if pointer.get("trainer_sha256") != EXPECTED_TRAINER_SHA:
    raise RuntimeError("Phase-5 pointer trainer hash changed.")
if pointer.get("model_sha256") != EXPECTED_MODEL_SHA:
    raise RuntimeError("Phase-5 pointer model hash changed.")
if pointer.get("summary_sha256") != EXPECTED_PHASE5_COMPLETION_SUMMARY_SHA:
    raise RuntimeError(
        "Phase-5 completion summary pointer hash differs from the locked historical hash."
    )

completion_summary = Path(pointer["summary"])
if not completion_summary.is_file():
    raise FileNotFoundError(completion_summary)
if sha256_file(completion_summary) != EXPECTED_PHASE5_COMPLETION_SUMMARY_SHA:
    raise RuntimeError("Phase-5 completion summary file SHA changed.")

completion = json.loads(completion_summary.read_text(encoding="utf-8"))
if completion.get("test_supervision_values_parsed") is not False:
    raise RuntimeError("Phase-5 completion unexpectedly records Test supervision access.")
if completion.get("test_HU_loaded") is not False:
    raise RuntimeError("Phase-5 completion unexpectedly records Test HU access.")
if completion.get("test_inference_run") is not False:
    raise RuntimeError("Phase-5 completion unexpectedly records Test inference.")

b1_locked = completion["arms"]["B1"]
if int(b1_locked["best_epoch"]) != EXPECTED_B1_BEST_EPOCH:
    raise RuntimeError("Locked B1 best epoch changed.")
if abs(float(b1_locked["best_macro_bacc4"]) - EXPECTED_B1_MACRO_BACC4) > 1e-12:
    raise RuntimeError("Locked B1 Validation Macro BAcc-4 changed.")
if abs(float(b1_locked["best_macro_auroc4"]) - EXPECTED_B1_MACRO_AUROC4) > 1e-12:
    raise RuntimeError("Locked B1 Validation Macro AUROC-4 changed.")
if Path(b1_locked["best_checkpoint"]).resolve() != B1_BEST.resolve():
    raise RuntimeError("Locked B1 checkpoint path changed.")

summary = json.loads(B1_SUMMARY.read_text(encoding="utf-8"))
if sha256_file(B1_SUMMARY) != b1_locked["summary_sha256"]:
    raise RuntimeError("B1 training-summary hash does not match Phase-5 completion lock.")
if summary.get("status") not in {"EARLY_STOPPED", "COMPLETED_MAX_EPOCHS"}:
    raise RuntimeError("B1 training did not finish scientifically.")
if summary.get("arm") != "B1" or int(summary.get("seed", -1)) != 42017:
    raise RuntimeError("Unexpected B1 training identity.")
if int(summary.get("best_epoch", -1)) != EXPECTED_B1_BEST_EPOCH:
    raise RuntimeError("B1 training summary best epoch changed.")
if abs(float(summary.get("best_macro_bacc4")) - EXPECTED_B1_MACRO_BACC4) > 1e-12:
    raise RuntimeError("B1 training summary Macro BAcc-4 changed.")
if abs(float(summary.get("best_macro_auroc4")) - EXPECTED_B1_MACRO_AUROC4) > 1e-12:
    raise RuntimeError("B1 training summary Macro AUROC-4 changed.")
for flag in ["test_supervision_values_parsed", "test_HU_loaded", "test_inference_run"]:
    if summary.get(flag) is not False:
        raise RuntimeError(f"B1 development flag changed: {flag}")

checkpoint_sha = sha256_file(B1_BEST)
if checkpoint_sha != summary["best_checkpoint_sha256"]:
    raise RuntimeError("Live B1 best-checkpoint hash differs from training summary.")
if checkpoint_sha != b1_locked["best_checkpoint_sha256"]:
    raise RuntimeError("Live B1 best-checkpoint hash differs from Phase-5 completion lock.")

val_metrics_sha = sha256_file(B1_VAL_METRICS)
val_metrics = json.loads(B1_VAL_METRICS.read_text(encoding="utf-8"))
if val_metrics.get("arm") != "B1" or int(val_metrics.get("seed", -1)) != 42017:
    raise RuntimeError("B1 validation-metrics identity mismatch.")
if int(val_metrics["best_selection"]["epoch"]) != EXPECTED_B1_BEST_EPOCH:
    raise RuntimeError("B1 validation-metrics selected epoch changed.")
if abs(float(val_metrics["best_selection"]["macro_bacc4"]) - EXPECTED_B1_MACRO_BACC4) > 1e-12:
    raise RuntimeError("B1 validation-metrics Macro BAcc-4 changed.")

thresholds = val_metrics.get("thresholds", {})
if set(thresholds) != set(TARGET_ORDER):
    raise RuntimeError("B1 validation-threshold target set changed.")
for target in CHECKPOINT_TARGETS:
    value = thresholds[target]
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"Missing finite validation threshold for {target}.")

print("Locked Phase-5 B1 training identity: PASSED")
print("B1 selected epoch                  :", EXPECTED_B1_BEST_EPOCH)
print("B1 Validation Macro BAcc-4         :", EXPECTED_B1_MACRO_BACC4)
print("B1 Validation Macro AUROC-4        :", EXPECTED_B1_MACRO_AUROC4)
print("B1 checkpoint SHA256               :", checkpoint_sha)
print("B1 validation metrics SHA256       :", val_metrics_sha)

# -----------------------------------------------------------------------------
# Case manifest. This contains structural paths/splits but no Test supervision.
# -----------------------------------------------------------------------------

cases = {}
split_counts = Counter()

with CASE_MANIFEST.open("r", encoding="utf-8") as f:
    for raw in f:
        row = json.loads(raw)
        key = row["case_key"]
        if key in cases:
            raise RuntimeError(f"Duplicate case key: {key}")
        split = normalize_split(row["split"])
        row["split"] = split

        # Structural metadata only. Do not open the HU file here.
        if (int(row["depth"]), int(row["height"]), int(row["width"])) != (64, 256, 256):
            raise RuntimeError(f"Unexpected HU256 metadata shape: {key}")
        if row["dtype"] != "int16":
            raise RuntimeError(f"Unexpected HU256 metadata dtype: {key}")

        cases[key] = row
        split_counts[split] += 1

if dict(split_counts) != {"train": 1393, "val": 298, "test": 301}:
    raise RuntimeError(f"Split counts changed: {dict(split_counts)}")

test_keys = sorted(k for k, v in cases.items() if v["split"] == "test")
if len(test_keys) != 301 or len(set(test_keys)) != 301:
    raise RuntimeError("Locked Test case set is not exactly 301 unique cases.")

# -----------------------------------------------------------------------------
# Parse only the structurally locked Test center schedule.
# No label/supervision file is opened.
# -----------------------------------------------------------------------------

test_schedule_rows = defaultdict(list)

with SHARED_SCHEDULE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    required = {
        "schedule_scope", "seed", "epoch", "case_key", "split",
        "window_rank", "center_index", "development_access",
    }
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise RuntimeError(f"Shared schedule columns changed: missing {sorted(missing)}")

    for row in reader:
        if row["schedule_scope"] != "test_locked":
            continue
        if normalize_split(row["split"]) != "test":
            raise RuntimeError("A test_locked schedule row is not assigned to Test.")
        key = row["case_key"]
        if key not in cases or cases[key]["split"] != "test":
            raise RuntimeError(f"Unknown/non-Test key in locked Test schedule: {key}")
        test_schedule_rows[key].append(
            (int(row["window_rank"]), int(row["center_index"]))
        )

if set(test_schedule_rows) != set(test_keys):
    missing = sorted(set(test_keys) - set(test_schedule_rows))
    extra = sorted(set(test_schedule_rows) - set(test_keys))
    raise RuntimeError(
        f"Locked Test schedule case set mismatch. missing={missing[:3]} extra={extra[:3]}"
    )

test_schedule = {}
window_counts = Counter()

for key in test_keys:
    rows = sorted(test_schedule_rows[key])
    ranks = [r for r, _ in rows]
    centers = [c for _, c in rows]

    if ranks != list(range(len(rows))):
        raise RuntimeError(f"Non-contiguous Test window ranks for {key}.")
    if not (1 <= len(centers) <= 32):
        raise RuntimeError(f"Unexpected Test window count for {key}: {len(centers)}")
    if len(set(centers)) != len(centers):
        raise RuntimeError(f"Duplicate Test centers for {key}.")
    if not all(2 <= c <= 61 for c in centers):
        raise RuntimeError(f"Out-of-range Test center for {key}.")

    test_schedule[key] = centers
    window_counts[len(centers)] += 1

print("Locked Test case count               : 301")
print("Locked Test windows/case distribution:", dict(sorted(window_counts.items())))
print("Test supervision values parsed       : FALSE")

# -----------------------------------------------------------------------------
# Instantiate exact B1 architecture and load the already-trained checkpoint.
# No ImageNet download/warm-start is required here because the full trained
# state is loaded strictly from the locked B1 checkpoint.
# -----------------------------------------------------------------------------

T = import_module(TRAINER, "phase5_trainer_locked_for_phase6b")
M = import_module(MODEL, "a5af_models_locked_for_phase6b")

if list(M.TARGET_ORDER) != TARGET_ORDER:
    raise RuntimeError("Model target order changed.")

dummy_base = efficientnet_b3(weights=None)
dummy_base_state = {
    k: v.detach().cpu().clone()
    for k, v in dummy_base.state_dict().items()
}
del dummy_base

dummy_mil_state = M.make_common_mil_state(42017)
model, discard_b2 = M.make_b1_b2_pair(dummy_base_state, dummy_mil_state)
del discard_b2, dummy_base_state, dummy_mil_state

payload = load_torch(B1_BEST)
if payload.get("arm") != "B1":
    raise RuntimeError("Best checkpoint arm is not B1.")
if int(payload.get("seed", -1)) != 42017:
    raise RuntimeError("Best checkpoint seed is not 42017.")
if int(payload.get("completed_epoch", -1)) != EXPECTED_B1_BEST_EPOCH:
    raise RuntimeError("Best checkpoint epoch changed.")

ckpt_thresholds = payload.get("validation_thresholds")
if ckpt_thresholds is None:
    raise RuntimeError("Best checkpoint does not contain validation thresholds.")
for target in TARGET_ORDER:
    a = ckpt_thresholds.get(target)
    b = thresholds.get(target)
    if a is None and b is None:
        continue
    if a is None or b is None or abs(float(a) - float(b)) > 1e-12:
        raise RuntimeError(f"Validation threshold mismatch for {target}.")

model.load_state_dict(payload["model_state"], strict=True)
model.eval()

device = choose_device()
model.to(device)

print("Device                               :", device)
print("Checkpoint strict load               : PASSED")
print("Validation thresholds locked          : PASSED")
print("Starting image-only Test inference...")
print()

# -----------------------------------------------------------------------------
# Test inference.
# -----------------------------------------------------------------------------

TMP_DIR.mkdir(parents=False, exist_ok=False)
predictions_path = TMP_DIR / "b1_256_internal_test_predictions_locked.npz"
predictions_csv = TMP_DIR / "b1_256_internal_test_predictions_locked.csv"

logits_rows = []
prob_rows = []
attn_sum_rows = []
started = time.perf_counter()

with torch.no_grad():
    for i, key in enumerate(test_keys, start=1):
        # This is the first point at which the Test HU array is opened.
        bag = T.load_bag_cpu(cases[key], test_schedule[key])
        logits, attention = T.forward_case(
            model=model,
            bag_cpu=bag,
            arm="B1",
            device=device,
            use_gradient_checkpointing=False,
        )
        T.synchronize(device)

        logits_np = logits.squeeze(0).detach().float().cpu().numpy()
        probs_np = 1.0 / (1.0 + np.exp(-logits_np.astype(np.float64)))

        logits_rows.append(logits_np.astype(np.float32))
        prob_rows.append(probs_np.astype(np.float32))
        attn_sum_rows.append(float(attention.detach().float().cpu().sum().item()))

        del bag, logits, attention
        if i % 20 == 0 or i == len(test_keys):
            T.empty_cache(device)
            gc.collect()
        if i % 25 == 0 or i == len(test_keys):
            print(f"  B1-256 Test inference: {i}/301", flush=True)

elapsed = time.perf_counter() - started
logits_matrix = np.asarray(logits_rows, dtype=np.float32)
prob_matrix = np.asarray(prob_rows, dtype=np.float32)

if logits_matrix.shape != (301, 17):
    raise RuntimeError(f"Unexpected Test logits shape: {logits_matrix.shape}")
if prob_matrix.shape != (301, 17):
    raise RuntimeError(f"Unexpected Test probability shape: {prob_matrix.shape}")
if not np.isfinite(logits_matrix).all() or not np.isfinite(prob_matrix).all():
    raise RuntimeError("Non-finite Test predictions.")
if (prob_matrix < 0).any() or (prob_matrix > 1).any():
    raise RuntimeError("Test probabilities outside [0,1].")

# Attention should sum to ~1 per study. This is structural only.
max_attention_sum_error = max(abs(x - 1.0) for x in attn_sum_rows)
if max_attention_sum_error > 1e-4:
    raise RuntimeError(
        f"Attention normalization changed: max sum error={max_attention_sum_error}"
    )

atomic_npz(
    predictions_path,
    case_keys=np.asarray(test_keys, dtype=str),
    target_order=np.asarray(TARGET_ORDER, dtype=str),
    logits=logits_matrix,
    probabilities=prob_matrix,
)

with predictions_csv.open("w", encoding="utf-8", newline="") as f:
    fieldnames = ["case_key"] + [
        f"prob__{target}" for target in TARGET_ORDER
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row_i, key in enumerate(test_keys):
        row = {"case_key": key}
        for target_i, target in enumerate(TARGET_ORDER):
            row[f"prob__{target}"] = format(
                float(prob_matrix[row_i, target_i]), ".10g"
            )
        writer.writerow(row)

pred_sha = sha256_file(predictions_path)
pred_csv_sha = sha256_file(predictions_csv)

# -----------------------------------------------------------------------------
# Cryptographic prediction lock. This occurs BEFORE any Test supervision is read.
# -----------------------------------------------------------------------------

threshold_lock = {
    target: (
        None if thresholds[target] is None else float(thresholds[target])
    )
    for target in TARGET_ORDER
}

lock = {
    "version": "PHASE6B_B1_256_LOCKED_TEST_INFERENCE_V1",
    "generated_utc": utc_now(),
    "status": "PASSED_PHASE6B_B1_256_TEST_PREDICTIONS_LOCKED_V1",
    "scientific_role": (
        "Resolution-matched 2.5D 256x256 internal-Test prediction lock; "
        "evaluation and statistics are intentionally deferred to a separate stage."
    ),
    "model": {
        "arm": "B1",
        "description": "3-slice EfficientNet-B3 with gated attention MIL",
        "resolution": [256, 256],
        "seed": 42017,
        "selected_epoch": EXPECTED_B1_BEST_EPOCH,
        "validation_macro_bacc4": EXPECTED_B1_MACRO_BACC4,
        "validation_macro_auroc4": EXPECTED_B1_MACRO_AUROC4,
        "checkpoint": str(B1_BEST),
        "checkpoint_sha256": checkpoint_sha,
        "training_summary": str(B1_SUMMARY),
        "training_summary_sha256": sha256_file(B1_SUMMARY),
        "best_validation_metrics": str(B1_VAL_METRICS),
        "best_validation_metrics_sha256": val_metrics_sha,
        "validation_thresholds_locked_before_test_inference": threshold_lock,
    },
    "inputs": {
        "case_manifest": str(CASE_MANIFEST),
        "case_manifest_sha256": sha256_file(CASE_MANIFEST),
        "shared_center_schedule": str(SHARED_SCHEDULE),
        "shared_center_schedule_sha256": sha256_file(SHARED_SCHEDULE),
        "phase3_schedule_lock_sha256": sha256_file(PHASE3_LOCK),
        "test_cases": 301,
        "test_case_order": "lexicographically sorted locked Test case keys",
        "test_windows_per_case_distribution": {
            str(k): int(v) for k, v in sorted(window_counts.items())
        },
        "test_hu_loaded": True,
    },
    "predictions": {
        "npz": str(FINAL_DIR / predictions_path.name),
        "npz_sha256": pred_sha,
        "csv": str(FINAL_DIR / predictions_csv.name),
        "csv_sha256": pred_csv_sha,
        "shape": [301, 17],
        "target_order": TARGET_ORDER,
        "maximum_attention_sum_abs_error": float(max_attention_sum_error),
        "inference_seconds": float(elapsed),
        "seconds_per_study": float(elapsed / 301.0),
    },
    "separation_guards": {
        "test_supervision_values_parsed": False,
        "test_labels_loaded": False,
        "threshold_evaluation_run": False,
        "test_metric_computation_run": False,
        "paired_bootstrap_run": False,
        "mcnemar_run": False,
        "holm_adjustment_run": False,
        "model_selection_after_test": False,
        "threshold_selection_after_test": False,
        "retraining_run": False,
        "validation_tuning_run": False,
        "report_text_used": False,
    },
    "source_locks": {
        "phase5_trainer_sha256": sha256_file(TRAINER),
        "a5af_model_sha256": sha256_file(MODEL),
        "phase5_completion_summary_sha256": sha256_file(completion_summary),
    },
    "next_action": (
        "Upload this prediction-lock package. Only then run the separate "
        "label-based evaluation and paired B1-256 versus 3D-256 statistical analysis."
    ),
}

lock_path = TMP_DIR / "PHASE6B_B1_256_TEST_PREDICTION_LOCK_V1.json"
atomic_json(lock_path, lock)

# Independent read-back after lock creation.
locked = json.loads(lock_path.read_text(encoding="utf-8"))
if locked["status"] != "PASSED_PHASE6B_B1_256_TEST_PREDICTIONS_LOCKED_V1":
    raise RuntimeError("Prediction-lock status write/read mismatch.")
if sha256_file(predictions_path) != locked["predictions"]["npz_sha256"]:
    raise RuntimeError("Prediction NPZ changed after lock.")
if sha256_file(predictions_csv) != locked["predictions"]["csv_sha256"]:
    raise RuntimeError("Prediction CSV changed after lock.")
if any(
    bool(locked["separation_guards"][key])
    for key in [
        "test_supervision_values_parsed",
        "test_labels_loaded",
        "threshold_evaluation_run",
        "test_metric_computation_run",
        "paired_bootstrap_run",
        "mcnemar_run",
        "holm_adjustment_run",
        "model_selection_after_test",
        "threshold_selection_after_test",
        "retraining_run",
        "validation_tuning_run",
        "report_text_used",
    ]
):
    raise RuntimeError("A separation guard unexpectedly changed to true.")

atomic_text(
    TMP_DIR / "PHASE6B_B1_256_TEST_PREDICTION_LOCK_V1.txt",
    "PASSED_PHASE6B_B1_256_TEST_PREDICTIONS_LOCKED_V1\n",
)

# Manifest generated while still in the temporary directory.
manifest_rows = []
for p in sorted(TMP_DIR.iterdir()):
    if p.is_file():
        manifest_rows.append({
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
            "filename": p.name,
        })

manifest_path = TMP_DIR / "OUTPUT_SHA256SUMS.tsv"
with manifest_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["sha256", "bytes", "filename"], delimiter="\t"
    )
    writer.writeheader()
    writer.writerows(manifest_rows)

# Atomic publication of the locked prediction directory.
os.replace(TMP_DIR, FINAL_DIR)

final_lock = FINAL_DIR / lock_path.name
final_pred = FINAL_DIR / predictions_path.name
final_csv = FINAL_DIR / predictions_csv.name

if sha256_file(final_pred) != pred_sha or sha256_file(final_csv) != pred_csv_sha:
    raise RuntimeError("Prediction hashes changed during final-directory publication.")

pointer_value = {
    "version": "PHASE6B_B1_256_LOCKED_TEST_INFERENCE_V1",
    "status": "PASSED_PHASE6B_B1_256_TEST_PREDICTIONS_LOCKED_V1",
    "report_directory": str(FINAL_DIR),
    "prediction_lock": str(final_lock),
    "prediction_lock_sha256": sha256_file(final_lock),
    "predictions_npz": str(final_pred),
    "predictions_npz_sha256": pred_sha,
    "predictions_csv": str(final_csv),
    "predictions_csv_sha256": pred_csv_sha,
    "checkpoint_sha256": checkpoint_sha,
    "test_cases": 301,
    "test_HU_loaded": True,
    "test_supervision_values_parsed": False,
    "test_metric_computation_run": False,
    "statistics_run": False,
}
atomic_json(CURRENT_POINTER, pointer_value)

print()
print("=" * 112)
print("PHASE 6B — B1-256 INTERNAL-TEST PREDICTIONS LOCKED")
print("=" * 112)
print("Status                       :", pointer_value["status"])
print("B1 checkpoint SHA256         :", checkpoint_sha)
print("Test cases                   : 301")
print("Prediction shape             : 301 x 17")
print("Prediction NPZ SHA256        :", pred_sha)
print("Prediction CSV SHA256        :", pred_csv_sha)
print("Inference seconds            :", elapsed)
print("Seconds / study              :", elapsed / 301.0)
print("Test HU loaded               : TRUE")
print("Test supervision parsed      : FALSE")
print("Test metrics computed        : FALSE")
print("Paired statistics run        : FALSE")
print("Retraining / tuning          : FALSE / FALSE")
print("Locked directory             :", FINAL_DIR)
print("Current pointer              :", CURRENT_POINTER)
print("=" * 112)
PY
PY_RC=${PIPESTATUS[0]}
set -e

if [ "$PY_RC" -ne 0 ]; then
    fail "B1-256 locked Test inference returned non-zero status $PY_RC. No label-based evaluation was run."
fi

# ------------------------------------------------------------------------------
# Runtime log audit
# ------------------------------------------------------------------------------

MARKERS=(
  "command buffer exited with error status"
  "kIOGPUCommandBufferCallbackErrorImpactingInteractivity"
  "MPS operations may not have completed"
  "MPS backend out of memory"
  "will fall back to run on the cpu"
  "not currently supported on mps and will fall back"
  "Traceback (most recent call last)"
  "RuntimeError:"
)

MARKER_TOTAL=0
for pattern in "${MARKERS[@]}"; do
    n="$(/usr/bin/grep -Fic "$pattern" "$LOG" || true)"
    MARKER_TOTAL=$((MARKER_TOTAL + n))
done

if [ "$MARKER_TOTAL" -ne 0 ]; then
    fail "Runtime audit found $MARKER_TOTAL failure/fallback markers. Predictions must not be evaluated."
fi

[ -f "$CURRENT_POINTER" ] || fail "Prediction pointer missing after successful inference."
[ -d "$FINAL_DIR" ] || fail "Locked prediction directory missing after successful inference."

# Add runtime-audit metadata without modifying the already-locked prediction data.
AUDIT="$FINAL_DIR/PHASE6B_RUNTIME_AUDIT_V1.json"
export AUDIT LOG MARKER_TOTAL

python3 - <<'PY'
import hashlib, json, os
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

out = {
    "version": "PHASE6B_B1_256_RUNTIME_AUDIT_V1",
    "status": "PASSED_PHASE6B_B1_256_RUNTIME_AUDIT_V1",
    "runtime_marker_total": int(os.environ["MARKER_TOTAL"]),
    "training_run": False,
    "test_supervision_values_parsed": False,
    "test_metric_computation_run": False,
    "statistics_run": False,
    "log": os.environ["LOG"],
    "log_sha256": sha(os.environ["LOG"]),
}
Path(os.environ["AUDIT"]).write_text(
    json.dumps(out, indent=2, allow_nan=False) + "\n",
    encoding="utf-8",
)
PY

# Compact package for independent review before labels are opened.
RESULT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/phase6b_b1_result.XXXXXX")"
trap 'rm -rf "$RESULT_DIR"' EXIT

cp "$CURRENT_POINTER" "$RESULT_DIR/"
cp "$FINAL_DIR/PHASE6B_B1_256_TEST_PREDICTION_LOCK_V1.json" "$RESULT_DIR/"
cp "$FINAL_DIR/PHASE6B_B1_256_TEST_PREDICTION_LOCK_V1.txt" "$RESULT_DIR/"
cp "$FINAL_DIR/b1_256_internal_test_predictions_locked.npz" "$RESULT_DIR/"
cp "$FINAL_DIR/b1_256_internal_test_predictions_locked.csv" "$RESULT_DIR/"
cp "$FINAL_DIR/OUTPUT_SHA256SUMS.tsv" "$RESULT_DIR/"
cp "$AUDIT" "$RESULT_DIR/"
cp "$LOG" "$RESULT_DIR/phase6b_b1_256_test_inference.log"

(
    cd "$RESULT_DIR"
    /usr/bin/zip -qry "$RESULT_ZIP" .
)

RESULT_SHA="$(sha "$RESULT_ZIP")"

echo
echo "======================================================================"
echo "PHASE 6B — B1-256 TEST INFERENCE COMPLETE"
echo "======================================================================"
echo "Prediction lock              : PASSED"
echo "Runtime marker total         : 0"
echo "Retraining / tuning          : FALSE / FALSE"
echo "Test HU                      : READ"
echo "Test supervision / labels    : NOT READ"
echo "Test metrics                 : NOT COMPUTED"
echo "Paired statistics            : NOT RUN"
echo
echo "Result ZIP:"
echo "$RESULT_ZIP"
echo
echo "Result ZIP SHA256:"
echo "$RESULT_SHA"
echo
echo "ARCHIVE THIS ZIP BEFORE ANY LABEL-BASED TEST EVALUATION."
echo "======================================================================"
