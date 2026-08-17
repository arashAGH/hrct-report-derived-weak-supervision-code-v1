#!/bin/bash
set -euo pipefail

# ==============================================================================
# PHASE 6C — B1-256 vs 3D-256 LOCKED TEST COMPARISON v1.1
#
# CORRECTION FROM v1:
# - v1 incorrectly treated the public weak-label target_mask_17_v6.csv as the
#   final evaluation eligibility mask. That file is a training-validity view of
#   the report states and does not contain the canonical derived-negative
#   evaluation supervision used by the production modeling pipeline.
# - v1 stopped at the first support-count guard, before any metric/statistical
#   output directory was created.
# - v1.1 uses the immutable canonical training-supervision-v2 JSONL used by the
#   production B1/3D pipelines and verifies its lock/hash before Test parsing.
#
# No training. No inference. No threshold search. No checkpoint changes.
# ==============================================================================

FAZE1="${HRCT_FAZE1_ROOT:?Set HRCT_FAZE1_ROOT to the local project root}"
PHASE4="$FAZE1/phaze4"
FAIR="$PHASE4/06_modeling_a5af_fair_comparison_v1"

B1_EVAL_ROOT="$FAIR/07_locked_evaluation"
B1_POINTER="$B1_EVAL_ROOT/CURRENT_B1_256_TEST_INFERENCE_V1.json"
B1_PRED_DIR="$B1_EVAL_ROOT/B1_3slice_256_seed42017_internal_test_inference_v1"
B1_LOCK="$B1_PRED_DIR/PHASE6B_B1_256_TEST_PREDICTION_LOCK_V1.json"
B1_NPZ="$B1_PRED_DIR/b1_256_internal_test_predictions_locked.npz"
B1_CSV="$B1_PRED_DIR/b1_256_internal_test_predictions_locked.csv"

CANONICAL_SUPERVISION_POINTER="$PHASE4/04_training_manifest/releases/CURRENT_CANONICAL_TRAINING_SUPERVISION.json"

LEGACY_3D_ROOT="$PHASE4/05_modeling_17active_v2/09_modeling_3d_subvolume_5x16_v1"
THREED_EVAL_ROOT="$LEGACY_3D_ROOT/08_test_evaluation"
THREED_RAW_POINTER="$THREED_EVAL_ROOT/CURRENT_LOCKED_CANONICAL_3D_MEDICALNET_RAW_TEST_PREDICTIONS_17ACTIVE_V1_2.json"
FINAL_3D_EVAL_DIR="$THREED_EVAL_ROOT/medicalnet_3d_5x16_17active_final_evaluation_v1_2"

OUT_ROOT="$B1_EVAL_ROOT/B1_256_vs_3D_256_final_test_comparison_v1_1"
CURRENT="$B1_EVAL_ROOT/CURRENT_B1_256_VS_3D_256_TEST_COMPARISON_V1_1.json"

EXPECTED_B1_LOCK_SHA="07ca0e72044f03f5e9bd8bbf327fdf3b6f0b523842c56c0f34a583ccfb0a20c3"
EXPECTED_B1_NPZ_SHA="f195b9bfd71ac91f56b079f64573e34a6520b15005ebb38a63b4d71672f6ee19"
EXPECTED_B1_CSV_SHA="7c90eca2ef1654c0ee6bf55ffc9a6bc34b896897206a127b78938fb9b19143d8"

EXPECTED_SUPERVISION_LOCK_SHA="8b1add0fcee44c183ff32415607c1103434f9c8a0711ce5503cecf9b670eaf19"
EXPECTED_SUPERVISION_JSONL_SHA="ecb32db7b4f7c52a81cfee059f79ab393b3d42a626f57589b21ca4d50d7b2ed6"

EXPECTED_3D_RAW_LOCK_SHA="5dedb19a1891fd9aee41aa1817b21b060b8e50668740a7e3dc396fb661d5416a"
EXPECTED_3D_FINAL_LOCK_SHA="3d5ef7b251dfe45d8e47a40948756f3fee335741e03c944e7bcfbe84c3ae5236"

EXPECTED_3D_PRIMARY_BACC="0.606831"
EXPECTED_3D_PRIMARY_AUROC="0.653158"
EXPECTED_3D_PRIMARY_AUPRC="0.708288"
EXPECTED_3D_MACRO4_BACC="0.603439"
EXPECTED_3D_MACRO4_AUROC="0.647668"
EXPECTED_3D_MACRO4_AUPRC="0.576429"

STAMP="$(date '+%Y%m%d_%H%M%S')"
TMP="$B1_EVAL_ROOT/.phase6c_v1_1_tmp_${STAMP}"
LOG="$FAIR/logs/phase6c_b1_256_vs_3d_256_test_evaluation_v1_1_${STAMP}.log"
RESULT_ZIP="$HOME/Desktop/phase6c_b1_256_vs_3d_256_final_test_results_v1_1_${STAMP}.zip"

sha() {
  /usr/bin/shasum -a 256 "$1" | /usr/bin/awk '{print $1}'
}

fail() {
  echo
  echo "======================================================================"
  echo "PHASE 6C v1.1 BLOCKED / FAILED"
  echo "======================================================================"
  echo "$1"
  echo
  echo "Training / inference       : FALSE / FALSE"
  echo "Threshold search on Test   : FALSE"
  echo "Model / checkpoint changes : FALSE"
  echo "B1 predictions changed     : FALSE"
  echo "3D predictions changed     : FALSE"
  echo "======================================================================"
  exit 1
}

verify() {
  local path="$1"
  local expected="$2"
  local label="$3"
  [ -f "$path" ] || fail "Missing $label: $path"
  local observed
  observed="$(sha "$path")"
  [ "$observed" = "$expected" ] || fail "$label SHA256 mismatch: $observed != $expected"
  printf '%-42s : PASSED\n' "$label SHA256"
}

echo "======================================================================"
echo "PHASE 6C — B1-256 vs 3D-256 LOCKED TEST COMPARISON v1.1"
echo "======================================================================"
echo "B1                         : 3-slice EfficientNet-B3, 256 x 256"
echo "3D                         : MedicalNet ResNet-18, 256 x 256 in-plane"
echo "Internal Test              : same 301 cases"
echo "Bootstrap                  : 2000 paired examination-level replicates"
echo
echo "Training                   : FALSE"
echo "Inference                  : FALSE"
echo "Threshold search           : FALSE"
echo "Test supervision source    : canonical training-supervision-v2"
echo "Public target_mask_17_v6   : NOT USED FOR EVALUATION"
echo "======================================================================"
echo

[ -d "$FAIR" ] || fail "Fair-comparison project root not found."
[ -d "$B1_PRED_DIR" ] || fail "B1 locked-prediction directory not found."
[ -f "$THREED_RAW_POINTER" ] || fail "Canonical 3D raw-prediction pointer not found."
[ -d "$FINAL_3D_EVAL_DIR" ] || fail "Canonical 3D final evaluation directory not found."
[ -f "$CANONICAL_SUPERVISION_POINTER" ] || fail "Canonical training supervision pointer not found."

# v1 never reached its persistence point. If it somehow did, stop rather than
# overwrite or mix outputs.
OLD_V1_OUT="$B1_EVAL_ROOT/B1_256_vs_3D_256_final_test_comparison_v1"
OLD_V1_CURRENT="$B1_EVAL_ROOT/CURRENT_B1_256_VS_3D_256_TEST_COMPARISON_V1.json"
[ ! -e "$OLD_V1_OUT" ] || fail "Unexpected persisted Phase 6C v1 output exists: $OLD_V1_OUT"
[ ! -e "$OLD_V1_CURRENT" ] || fail "Unexpected persisted Phase 6C v1 pointer exists: $OLD_V1_CURRENT"

[ ! -e "$OUT_ROOT" ] || fail "Phase 6C v1.1 final output already exists; refusing overwrite."
[ ! -e "$CURRENT" ] || fail "Phase 6C v1.1 current pointer already exists; refusing duplicate evaluation."
[ ! -e "$TMP" ] || fail "Unexpected temporary-directory collision."

mkdir -p "$FAIR/logs"

verify "$B1_LOCK" "$EXPECTED_B1_LOCK_SHA" "B1 prediction lock"
verify "$B1_NPZ" "$EXPECTED_B1_NPZ_SHA" "B1 locked prediction NPZ"
verify "$B1_CSV" "$EXPECTED_B1_CSV_SHA" "B1 locked prediction CSV"

source "$FAZE1/.venv/bin/activate" || fail "Could not activate project virtual environment."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

export FAZE1 PHASE4 FAIR B1_EVAL_ROOT B1_POINTER B1_PRED_DIR B1_LOCK B1_NPZ B1_CSV
export CANONICAL_SUPERVISION_POINTER
export LEGACY_3D_ROOT THREED_EVAL_ROOT THREED_RAW_POINTER FINAL_3D_EVAL_DIR
export OUT_ROOT CURRENT TMP
export EXPECTED_B1_LOCK_SHA EXPECTED_B1_NPZ_SHA EXPECTED_B1_CSV_SHA
export EXPECTED_SUPERVISION_LOCK_SHA EXPECTED_SUPERVISION_JSONL_SHA
export EXPECTED_3D_RAW_LOCK_SHA EXPECTED_3D_FINAL_LOCK_SHA
export EXPECTED_3D_PRIMARY_BACC EXPECTED_3D_PRIMARY_AUROC EXPECTED_3D_PRIMARY_AUPRC
export EXPECTED_3D_MACRO4_BACC EXPECTED_3D_MACRO4_AUROC EXPECTED_3D_MACRO4_AUPRC

set +e
python3 -u - <<'PY' 2>&1 | tee "$LOG"
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score

# =============================================================================
# Utilities
# =============================================================================

def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path: Path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root is not an object: {path}")
    return value

def atomic_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)

def atomic_text(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def as_float(x):
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except Exception:
        return None

def bacc(y, pred):
    y = np.asarray(y, dtype=np.int8)
    pred = np.asarray(pred, dtype=np.int8)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    sens = float((pred[pos] == 1).mean())
    spec = float((pred[neg] == 0).mean())
    return 0.5 * (sens + spec)

def metrics_binary(y, p, threshold=None):
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(p, dtype=np.float64)
    out = {
        "support": int(len(y)),
        "positive": int((y == 1).sum()),
        "negative": int((y == 0).sum()),
        "bacc": None,
        "auroc": None,
        "auprc": None,
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        if threshold is not None:
            out["bacc"] = float(bacc(y, p >= float(threshold)))
    return out

def holm_adjust(pvals):
    names = list(pvals)
    ordered = sorted(names, key=lambda k: pvals[k])
    m = len(ordered)
    adjusted = {}
    running = 0.0
    for rank, name in enumerate(ordered, start=1):
        val = min(1.0, (m - rank + 1) * float(pvals[name]))
        running = max(running, val)
        adjusted[name] = min(1.0, running)
    return {name: adjusted[name] for name in names}

def recursively_collect_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from recursively_collect_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from recursively_collect_strings(v)
    elif isinstance(obj, str):
        yield obj

def recursive_threshold_maps(obj, source="root"):
    """Find mappings that contain all four confirmatory target thresholds."""
    found = []
    if isinstance(obj, dict):
        if all(t in obj for t in CONFIRM):
            vals = {}
            ok = True
            for t in CONFIRM:
                v = obj[t]
                if isinstance(v, dict):
                    v = v.get("threshold")
                v = as_float(v)
                if v is None:
                    ok = False
                    break
                vals[t] = float(v)
            if ok:
                found.append((source, vals))
        for k, v in obj.items():
            found.extend(recursive_threshold_maps(v, f"{source}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(recursive_threshold_maps(v, f"{source}[{i}]"))
    return found

def unique_threshold_maps(items):
    seen = {}
    for source, vals in items:
        key = tuple((t, round(float(vals[t]), 15)) for t in CONFIRM)
        entry = seen.setdefault(key, {"values": dict(vals), "sources": []})
        entry["sources"].append(source)
    return list(seen.values())

# =============================================================================
# Fixed paths and scientific constants
# =============================================================================

B1_POINTER = Path(os.environ["B1_POINTER"])
B1_LOCK = Path(os.environ["B1_LOCK"])
B1_NPZ = Path(os.environ["B1_NPZ"])
B1_CSV = Path(os.environ["B1_CSV"])

CANONICAL_SUPERVISION_POINTER = Path(os.environ["CANONICAL_SUPERVISION_POINTER"])

LEGACY_3D_ROOT = Path(os.environ["LEGACY_3D_ROOT"])
THREED_EVAL_ROOT = Path(os.environ["THREED_EVAL_ROOT"])
THREED_RAW_POINTER = Path(os.environ["THREED_RAW_POINTER"])
FINAL_3D_EVAL_DIR = Path(os.environ["FINAL_3D_EVAL_DIR"])

OUT_ROOT = Path(os.environ["OUT_ROOT"])
CURRENT = Path(os.environ["CURRENT"])
TMP = Path(os.environ["TMP"])

EXPECTED_SUPERVISION_LOCK_SHA = os.environ["EXPECTED_SUPERVISION_LOCK_SHA"]
EXPECTED_SUPERVISION_JSONL_SHA = os.environ["EXPECTED_SUPERVISION_JSONL_SHA"]
EXPECTED_3D_RAW_LOCK_SHA = os.environ["EXPECTED_3D_RAW_LOCK_SHA"]
EXPECTED_3D_FINAL_LOCK_SHA = os.environ["EXPECTED_3D_FINAL_LOCK_SHA"]

EXPECTED_3D = {
    "primary_bacc": float(os.environ["EXPECTED_3D_PRIMARY_BACC"]),
    "primary_auroc": float(os.environ["EXPECTED_3D_PRIMARY_AUROC"]),
    "primary_auprc": float(os.environ["EXPECTED_3D_PRIMARY_AUPRC"]),
    "macro4_bacc": float(os.environ["EXPECTED_3D_MACRO4_BACC"]),
    "macro4_auroc": float(os.environ["EXPECTED_3D_MACRO4_AUROC"]),
    "macro4_auprc": float(os.environ["EXPECTED_3D_MACRO4_AUPRC"]),
}

TARGETS = [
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
PRIMARY = ["ground_glass_opacity", "reticulation_or_fibrosis"]
CONFIRM = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]
TARGET_TO_INDEX = {t: i for i, t in enumerate(TARGETS)}

EXPECTED_TEST_SUPPORT = {
    "ground_glass_opacity": (275,157,118),
    "reticulation_or_fibrosis": (291,173,118),
    "parenchymal_abnormality": (294,176,118),
    "airway_abnormality": (124,124,0),
    "attenuation_abnormality": (15,15,0),
    "nodular_abnormality": (6,6,0),
    "pleural_or_mediastinal_abnormality": (10,10,0),
    "extra_pulmonary_report_abnormality": (29,29,0),
    "honeycombing": (118,0,118),
    "consolidation": (122,3,119),
    "bronchiectasis": (136,14,122),
    "emphysema": (127,3,124),
    "nodule_or_mass": (128,6,122),
    "pleural_effusion": (127,2,125),
    "lymphadenopathy": (3,3,0),
    "atelectasis": (119,1,118),
    "mosaic_attenuation": (0,0,0),
}

# =============================================================================
# Phase 6B B1 lock verification
# =============================================================================

b1_pointer = read_json(B1_POINTER)
b1_lock = read_json(B1_LOCK)

if b1_pointer.get("status") != "PASSED_PHASE6B_B1_256_TEST_PREDICTIONS_LOCKED_V1":
    raise RuntimeError("B1 current prediction pointer is not PASS.")
if b1_lock.get("status") != "PASSED_PHASE6B_B1_256_TEST_PREDICTIONS_LOCKED_V1":
    raise RuntimeError("B1 prediction lock is not PASS.")
if b1_pointer.get("test_supervision_values_parsed") is not False:
    raise RuntimeError("Phase 6B unexpectedly parsed Test supervision.")
if b1_pointer.get("test_metric_computation_run") is not False:
    raise RuntimeError("Phase 6B unexpectedly computed Test metrics.")
if b1_pointer.get("statistics_run") is not False:
    raise RuntimeError("Phase 6B unexpectedly ran statistics.")

if sha256_file(B1_LOCK) != os.environ["EXPECTED_B1_LOCK_SHA"]:
    raise RuntimeError("B1 prediction lock SHA changed.")
if sha256_file(B1_NPZ) != os.environ["EXPECTED_B1_NPZ_SHA"]:
    raise RuntimeError("B1 prediction NPZ SHA changed.")
if sha256_file(B1_CSV) != os.environ["EXPECTED_B1_CSV_SHA"]:
    raise RuntimeError("B1 prediction CSV SHA changed.")

b1_thresholds = b1_lock["model"]["validation_thresholds_locked_before_test_inference"]
for t in CONFIRM:
    if as_float(b1_thresholds.get(t)) is None:
        raise RuntimeError(f"Missing B1 validation-locked threshold: {t}")
b1_thresholds = {t: float(b1_thresholds[t]) for t in CONFIRM}

with np.load(B1_NPZ, allow_pickle=False) as z:
    b1_case_keys = [str(x) for x in z["case_keys"].tolist()]
    b1_target_order = [str(x) for x in z["target_order"].tolist()]
    b1_prob = np.asarray(z["probabilities"], dtype=np.float64)

if b1_prob.shape != (301, 17):
    raise RuntimeError(f"Unexpected B1 probability shape: {b1_prob.shape}")
if b1_target_order != TARGETS:
    raise RuntimeError("B1 target order changed.")
if len(b1_case_keys) != 301 or len(set(b1_case_keys)) != 301:
    raise RuntimeError("B1 Test case order is not 301 unique cases.")
if not np.isfinite(b1_prob).all():
    raise RuntimeError("B1 probabilities contain non-finite values.")

print("B1 locked prediction verification          : PASSED")
print("B1 Test metric state before v1.1           : UNEVALUATED / predictions already locked")

# =============================================================================
# Canonical training-supervision-v2 Test read
# =============================================================================

sup_pointer = read_json(CANONICAL_SUPERVISION_POINTER)

if sup_pointer.get("version") != "phase4_training_supervision_17_v2":
    raise RuntimeError("Canonical supervision pointer version changed.")
if sup_pointer.get("status") != "CANONICAL":
    raise RuntimeError("Canonical supervision pointer is not CANONICAL.")
if sup_pointer.get("lock_manifest_sha256") != EXPECTED_SUPERVISION_LOCK_SHA:
    raise RuntimeError("Canonical supervision pointer lock SHA changed.")

sup_lock_path = Path(sup_pointer["lock_manifest"]).resolve()
if sha256_file(sup_lock_path) != EXPECTED_SUPERVISION_LOCK_SHA:
    raise RuntimeError("Canonical supervision lock file SHA changed.")

sup_lock = read_json(sup_lock_path)
if sup_lock.get("release_status") != "CANONICAL":
    raise RuntimeError("Canonical supervision lock release_status changed.")
if int(sup_lock.get("artifact_count", -1)) != 12:
    raise RuntimeError("Canonical supervision lock artifact count changed.")

# Verify that the immutable lock itself names the JSONL with the expected hash.
jsonl_rows = [
    row for row in sup_lock.get("artifacts", [])
    if str(row.get("relative_path", "")).endswith(
        "supervision_v2/phase4_training_supervision_17_v2.jsonl"
    )
]
if len(jsonl_rows) != 1:
    # Some historical lock writers called this array "files".
    jsonl_rows = [
        row for row in sup_lock.get("files", [])
        if str(row.get("relative_path", "")).endswith(
            "supervision_v2/phase4_training_supervision_17_v2.jsonl"
        )
    ]
if len(jsonl_rows) != 1:
    raise RuntimeError("Canonical supervision lock does not uniquely identify its JSONL.")
if str(jsonl_rows[0].get("sha256", "")).lower() != EXPECTED_SUPERVISION_JSONL_SHA:
    raise RuntimeError("Canonical supervision lock JSONL SHA differs from historical lock.")

sup_jsonl = Path(sup_pointer["primary_training_input"]).resolve()
if sha256_file(sup_jsonl) != EXPECTED_SUPERVISION_JSONL_SHA:
    raise RuntimeError("Canonical training supervision JSONL SHA changed.")

split_pattern = re.compile(r'"split"\s*:\s*"(train|val|test)"', re.IGNORECASE)
split_counts = {"train": 0, "val": 0, "test": 0}
test_supervision = {}

def resolve_supervision_record(record):
    sup = record.get("training_supervision")
    if not isinstance(sup, dict):
        sup = record.get("supervision")
    if not isinstance(sup, dict):
        raise RuntimeError(f"Canonical supervision object missing for {record.get('case_key')}")

    order = sup.get("target_order")
    if order is not None and list(order) != TARGETS:
        raise RuntimeError("Canonical supervision target order changed.")

    labels = sup.get("labels")
    masks = sup.get("masks")
    if not isinstance(labels, dict) or not isinstance(masks, dict):
        raise RuntimeError("Canonical supervision labels/masks are not target-keyed.")

    y = np.zeros(17, dtype=np.int8)
    m = np.zeros(17, dtype=np.int8)
    for j, t in enumerate(TARGETS):
        mask = int(masks[t])
        if mask not in {0,1}:
            raise RuntimeError(f"Non-binary canonical mask: {t}")
        val = labels.get(t)
        if val is None:
            if mask != 0:
                raise RuntimeError(f"Null canonical label with active mask: {t}")
            label = 0
        else:
            label = int(val)
            if label not in {0,1}:
                raise RuntimeError(f"Non-binary canonical label: {t}")
        y[j] = label
        m[j] = mask
    return y, m

with sup_jsonl.open("r", encoding="utf-8") as f:
    for line_number, raw in enumerate(f, start=1):
        raw = raw.strip()
        if not raw:
            continue
        match = split_pattern.search(raw)
        if match is None:
            raise RuntimeError(f"Split token missing at canonical supervision line {line_number}")
        split = match.group(1).lower()
        split_counts[split] += 1

        # Evaluation-only stage: only Test rows are parsed into labels/masks.
        if split != "test":
            continue

        record = json.loads(raw)
        if not isinstance(record, dict):
            raise RuntimeError(f"Canonical Test supervision line {line_number} is not an object.")
        key = str(record.get("case_key", ""))
        if not key.startswith("CASE_"):
            raise RuntimeError(f"Unsafe Test case key: {key}")
        if key in test_supervision:
            raise RuntimeError(f"Duplicate Test supervision case: {key}")
        y, m = resolve_supervision_record(record)
        test_supervision[key] = {"labels": y, "masks": m}

if split_counts != {"train":1393, "val":298, "test":301}:
    raise RuntimeError(f"Canonical supervision split counts changed: {split_counts}")
if len(test_supervision) != 301:
    raise RuntimeError(f"Canonical Test supervision count changed: {len(test_supervision)}")
if set(test_supervision) != set(b1_case_keys):
    raise RuntimeError("B1 prediction cases and canonical Test supervision cases differ.")

# Align supervision directly to immutable B1 prediction order.
Y = np.stack([test_supervision[k]["labels"] for k in b1_case_keys]).astype(np.int8)
M = np.stack([test_supervision[k]["masks"] for k in b1_case_keys]).astype(np.int8)

for j, t in enumerate(TARGETS):
    eligible = M[:, j] == 1
    y = Y[eligible, j]
    got = (int(eligible.sum()), int((y == 1).sum()), int((y == 0).sum()))
    if got != EXPECTED_TEST_SUPPORT[t]:
        raise RuntimeError(
            f"Canonical Test support mismatch for {t}: {got} != {EXPECTED_TEST_SUPPORT[t]}"
        )

print("Canonical supervision pointer/lock/JSONL   : PASSED")
print("Canonical Test support counts (17/17)      : PASSED")
print("GGO support                                : 275 = 157 positive + 118 negative")
print("Reticulation support                       : 291 = 173 positive + 118 negative")
print("Public weak-label target_mask used         : FALSE")
print("Test supervision values parsed             : TRUE")
print("Threshold search on Test                   : FALSE")

# =============================================================================
# Canonical 3D raw prediction lock
# ==============================================================================

raw_pointer = read_json(THREED_RAW_POINTER)

# Resolve raw lock manifest from pointer strings first, then exact-hash fallback
# in the canonical 3D evaluation root. This avoids guessing a filename.
raw_lock_candidates = []

for s in recursively_collect_strings(raw_pointer):
    p = Path(s)
    if p.is_file() and p.suffix.lower() == ".json":
        try:
            if sha256_file(p) == EXPECTED_3D_RAW_LOCK_SHA:
                raw_lock_candidates.append(p.resolve())
        except OSError:
            pass

if not raw_lock_candidates:
    for p in THREED_EVAL_ROOT.rglob("*.json"):
        try:
            if sha256_file(p) == EXPECTED_3D_RAW_LOCK_SHA:
                raw_lock_candidates.append(p.resolve())
        except OSError:
            pass

raw_lock_candidates = sorted(set(raw_lock_candidates))
if len(raw_lock_candidates) != 1:
    raise RuntimeError(
        f"Expected exactly one 3D raw lock SHA {EXPECTED_3D_RAW_LOCK_SHA}; "
        f"found {len(raw_lock_candidates)}: {[str(x) for x in raw_lock_candidates]}"
    )

raw_lock_path = raw_lock_candidates[0]
raw_lock = read_json(raw_lock_path)

if sha256_file(raw_lock_path) != EXPECTED_3D_RAW_LOCK_SHA:
    raise RuntimeError("3D raw lock hash changed.")

raw_files = raw_lock.get("files")
if not isinstance(raw_files, list) or len(raw_files) != 610:
    raise RuntimeError(
        f"3D raw lock file manifest changed: "
        f"{None if not isinstance(raw_files,list) else len(raw_files)} != 610"
    )

raw_root_value = raw_lock.get("root")
raw_root = Path(raw_root_value).resolve() if isinstance(raw_root_value, str) else raw_lock_path.parent.resolve()
if not raw_root.is_dir():
    raise RuntimeError(f"3D raw prediction root missing: {raw_root}")

verified_raw_files = []
for row in raw_files:
    rel = str(row.get("relative_path", ""))
    expected = str(row.get("sha256", "")).lower()
    if not rel or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError("Invalid 3D raw lock file record.")
    path = raw_root / rel
    if sha256_file(path) != expected:
        raise RuntimeError(f"Locked 3D raw artifact changed: {rel}")
    verified_raw_files.append((path, row))

# Resolve aggregate probabilities from the lock itself.
prob_candidates = []
for path, row in verified_raw_files:
    rel = str(row["relative_path"]).lower()
    if path.suffix.lower() == ".npy" and "probab" in rel:
        try:
            arr = np.load(path, allow_pickle=False, mmap_mode="r")
            if arr.shape == (301,17):
                prob_candidates.append(path)
        except Exception:
            pass

if len(prob_candidates) != 1:
    raise RuntimeError(
        f"Could not uniquely resolve locked aggregate 3D probabilities; "
        f"candidates={[str(x) for x in prob_candidates]}"
    )

three_d_prob_path = prob_candidates[0]
three_d_prob_raw = np.asarray(np.load(three_d_prob_path, allow_pickle=False), dtype=np.float64)
if three_d_prob_raw.shape != (301,17) or not np.isfinite(three_d_prob_raw).all():
    raise RuntimeError("Locked 3D probability matrix is invalid.")

# Resolve case-order CSV from the same 610-file lock.
order_candidates = []
for path, row in verified_raw_files:
    rel = str(row["relative_path"]).lower()
    if path.suffix.lower() == ".csv" and "case" in rel and "order" in rel:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                rr = list(csv.DictReader(f))
            if len(rr) == 301 and rr and "case_key" in rr[0]:
                keys = [str(r["case_key"]) for r in rr]
                if len(set(keys)) == 301:
                    order_candidates.append((path, keys))
        except Exception:
            pass

if len(order_candidates) != 1:
    raise RuntimeError(
        f"Could not uniquely resolve locked 3D case order; "
        f"candidates={[str(x[0]) for x in order_candidates]}"
    )

three_d_order_path, three_d_case_keys = order_candidates[0]
if set(three_d_case_keys) != set(b1_case_keys):
    raise RuntimeError("B1 and 3D Test case sets differ.")

# Reorder 3D rows into immutable B1 order for all paired calculations.
three_d_row = {k:i for i,k in enumerate(three_d_case_keys)}
three_d_prob = np.stack(
    [three_d_prob_raw[three_d_row[k]] for k in b1_case_keys],
    axis=0,
)

# Target order must be exact if present in the raw lock.
raw_target_order = raw_lock.get("target_order")
if raw_target_order is not None and list(raw_target_order) != TARGETS:
    raise RuntimeError("3D raw-lock target order changed.")

print("Canonical 3D raw lock SHA256              : PASSED")
print("Canonical 3D raw files verified            : 610 / 610")
print("3D aggregate probability shape             : 301 x 17")
print("3D case alignment to B1                     : PASSED")

# =============================================================================
# Locked final 3D evaluation verification
# ==============================================================================

final_lock_candidates = []
for p in FINAL_3D_EVAL_DIR.rglob("*.json"):
    try:
        if sha256_file(p) == EXPECTED_3D_FINAL_LOCK_SHA:
            final_lock_candidates.append(p.resolve())
    except OSError:
        pass
final_lock_candidates = sorted(set(final_lock_candidates))

if len(final_lock_candidates) != 1:
    raise RuntimeError(
        f"Expected exactly one final 3D lock SHA {EXPECTED_3D_FINAL_LOCK_SHA}; "
        f"found {len(final_lock_candidates)}: {[str(x) for x in final_lock_candidates]}"
    )
final_3d_lock_path = final_lock_candidates[0]
final_3d_lock = read_json(final_3d_lock_path)

print("Final canonical 3D evaluation lock         : PASSED")

# =============================================================================
# Resolve exact 3D validation thresholds by artifact evidence + reproduction
# =============================================================================

threshold_items = []

# Highest-priority sources: raw lock, raw pointer, and JSON artifacts from the
# immutable raw prediction package and final evaluation package.
for source_name, obj in [
    (str(THREED_RAW_POINTER), raw_pointer),
    (str(raw_lock_path), raw_lock),
    (str(final_3d_lock_path), final_3d_lock),
]:
    threshold_items.extend(recursive_threshold_maps(obj, source_name))

for path, _ in verified_raw_files:
    if path.suffix.lower() != ".json":
        continue
    try:
        obj = read_json(path)
        threshold_items.extend(recursive_threshold_maps(obj, str(path)))
    except Exception:
        pass

for p in FINAL_3D_EVAL_DIR.rglob("*.json"):
    try:
        obj = read_json(p)
        threshold_items.extend(recursive_threshold_maps(obj, str(p)))
    except Exception:
        pass

# Historical threshold CSVs are allowed only as candidates; no candidate is
# accepted unless it reproduces the already-locked 3D Test metrics.
for p in LEGACY_3D_ROOT.rglob("*.csv"):
    if "threshold" not in p.name.lower():
        continue
    try:
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            rr = list(csv.DictReader(f))
        if not rr:
            continue
        cols = set(rr[0])
        target_col = next((c for c in ["target","finding","output"] if c in cols), None)
        thr_col = next((c for c in cols if "threshold" in c.lower()), None)
        if target_col and thr_col:
            d = {str(r[target_col]): as_float(r[thr_col]) for r in rr}
            if all(t in d and d[t] is not None for t in CONFIRM):
                threshold_items.append((str(p), {t:float(d[t]) for t in CONFIRM}))
    except Exception:
        pass

threshold_candidates = unique_threshold_maps(threshold_items)
if not threshold_candidates:
    raise RuntimeError("No candidate 3D validation-threshold mapping could be resolved.")

def aggregate_metrics(prob, thresholds):
    by_target = {}
    for t in CONFIRM:
        j = TARGET_TO_INDEX[t]
        elig = M[:,j] == 1
        y = Y[elig,j]
        p = prob[elig,j]
        by_target[t] = metrics_binary(y, p, thresholds[t])
    primary = {
        "bacc": float(np.mean([by_target[t]["bacc"] for t in PRIMARY])),
        "auroc": float(np.mean([by_target[t]["auroc"] for t in PRIMARY])),
        "auprc": float(np.mean([by_target[t]["auprc"] for t in PRIMARY])),
    }
    macro4 = {
        "bacc": float(np.mean([by_target[t]["bacc"] for t in CONFIRM])),
        "auroc": float(np.mean([by_target[t]["auroc"] for t in CONFIRM])),
        "auprc": float(np.mean([by_target[t]["auprc"] for t in CONFIRM])),
    }
    return by_target, primary, macro4

valid_threshold_candidates = []
for cand in threshold_candidates:
    vals = cand["values"]
    try:
        by_t, pri, mac = aggregate_metrics(three_d_prob, vals)
    except Exception:
        continue
    observed = {
        "primary_bacc": pri["bacc"],
        "primary_auroc": pri["auroc"],
        "primary_auprc": pri["auprc"],
        "macro4_bacc": mac["bacc"],
        "macro4_auroc": mac["auroc"],
        "macro4_auprc": mac["auprc"],
    }
    if all(abs(observed[k] - EXPECTED_3D[k]) <= 5e-6 for k in EXPECTED_3D):
        valid_threshold_candidates.append(
            {"values": vals, "sources": cand["sources"], "observed": observed}
        )

# Multiple copies of the SAME mapping are collapsed before this point, so one
# valid candidate means one numeric threshold definition.
if len(valid_threshold_candidates) != 1:
    raise RuntimeError(
        "Could not uniquely identify the locked 3D validation thresholds by "
        f"reproducing all six historical locked metrics. valid={valid_threshold_candidates}"
    )

three_d_thresholds = {
    t: float(valid_threshold_candidates[0]["values"][t]) for t in CONFIRM
}
three_d_threshold_sources = valid_threshold_candidates[0]["sources"]
three_d_by_target, three_d_primary, three_d_macro4 = aggregate_metrics(
    three_d_prob, three_d_thresholds
)

print("3D validation thresholds resolved          : PASSED")
print("3D historical locked metrics reproduced    : PASSED")
print(f"3D Macro-4 BAcc / AUROC / AUPRC            : "
      f"{three_d_macro4['bacc']:.6f} / {three_d_macro4['auroc']:.6f} / {three_d_macro4['auprc']:.6f}")

# =============================================================================
# First correct B1-256 label-based Test evaluation
# =============================================================================

b1_target_metrics = OrderedDict()

for t in TARGETS:
    j = TARGET_TO_INDEX[t]
    elig = M[:,j] == 1
    y = Y[elig,j]
    p = b1_prob[elig,j]
    threshold = b1_thresholds[t] if t in CONFIRM else None
    met = metrics_binary(y, p, threshold)

    if t in CONFIRM:
        role = "confirmatory"
    elif met["support"] == 0:
        role = "no supervised internal-test cases"
    elif met["positive"] > 0 and met["negative"] == 0:
        role = "positive-only exploratory"
    elif met["positive"] == 0 and met["negative"] > 0:
        role = "single-class exploratory"
    else:
        role = "ranking-only exploratory"

    met["evaluation_status"] = role
    met["locked_threshold"] = threshold
    b1_target_metrics[t] = met

b1_primary = {
    "bacc": float(np.mean([b1_target_metrics[t]["bacc"] for t in PRIMARY])),
    "auroc": float(np.mean([b1_target_metrics[t]["auroc"] for t in PRIMARY])),
    "auprc": float(np.mean([b1_target_metrics[t]["auprc"] for t in PRIMARY])),
}
b1_macro4 = {
    "bacc": float(np.mean([b1_target_metrics[t]["bacc"] for t in CONFIRM])),
    "auroc": float(np.mean([b1_target_metrics[t]["auroc"] for t in CONFIRM])),
    "auprc": float(np.mean([b1_target_metrics[t]["auprc"] for t in CONFIRM])),
}

print()
print("B1-256 locked internal-Test evaluation")
print(f"Primary mean BAcc                         : {b1_primary['bacc']:.9f}")
print(f"Primary mean AUROC                        : {b1_primary['auroc']:.9f}")
print(f"Primary mean AUPRC                        : {b1_primary['auprc']:.9f}")
print(f"Macro-4 BAcc                              : {b1_macro4['bacc']:.9f}")
print(f"Macro-4 AUROC                             : {b1_macro4['auroc']:.9f}")
print(f"Macro-4 AUPRC                             : {b1_macro4['auprc']:.9f}")

# =============================================================================
# Paired examination-level bootstrap
# =============================================================================

BOOT_N = 2000
BOOT_SEED = 42017
rng = np.random.default_rng(BOOT_SEED)

def aggregate_on_indices(prob, thresholds, sample_idx, targets, metric):
    vals = []
    for t in targets:
        j = TARGET_TO_INDEX[t]
        keep = M[sample_idx, j] == 1
        y = Y[sample_idx[keep], j]
        p = prob[sample_idx[keep], j]
        if len(np.unique(y)) < 2:
            return None
        if metric == "bacc":
            vals.append(bacc(y, p >= float(thresholds[t])))
        elif metric == "auroc":
            vals.append(float(roc_auc_score(y, p)))
        elif metric == "auprc":
            vals.append(float(average_precision_score(y, p)))
        else:
            raise RuntimeError(metric)
    return float(np.mean(vals))

bootstrap_records = []
attempts = 0

while len(bootstrap_records) < BOOT_N:
    attempts += 1
    if attempts > BOOT_N * 20:
        raise RuntimeError("Could not obtain 2000 valid paired bootstrap replicates.")
    idx = rng.integers(0, 301, size=301, dtype=np.int64)
    rec = {}
    valid = True
    for group_name, targets in [("primary", PRIMARY), ("macro4", CONFIRM)]:
        for metric in ["bacc", "auroc", "auprc"]:
            b = aggregate_on_indices(b1_prob, b1_thresholds, idx, targets, metric)
            d = aggregate_on_indices(three_d_prob, three_d_thresholds, idx, targets, metric)
            if b is None or d is None:
                valid = False
                break
            rec[f"{group_name}_{metric}_diff"] = b - d
        if not valid:
            break
    if valid:
        bootstrap_records.append(rec)

def ci(values):
    a = np.asarray(values, dtype=np.float64)
    return [
        float(np.quantile(a, 0.025)),
        float(np.quantile(a, 0.975)),
    ]

point_diffs = {
    "primary_bacc": b1_primary["bacc"] - three_d_primary["bacc"],
    "primary_auroc": b1_primary["auroc"] - three_d_primary["auroc"],
    "primary_auprc": b1_primary["auprc"] - three_d_primary["auprc"],
    "macro4_bacc": b1_macro4["bacc"] - three_d_macro4["bacc"],
    "macro4_auroc": b1_macro4["auroc"] - three_d_macro4["auroc"],
    "macro4_auprc": b1_macro4["auprc"] - three_d_macro4["auprc"],
}
bootstrap_ci = {
    key: ci([r[f"{key}_diff"] for r in bootstrap_records])
    for key in point_diffs
}

# =============================================================================
# McNemar exact + Holm
# =============================================================================

mcnemar = {}
raw_p = {}

for t in CONFIRM:
    j = TARGET_TO_INDEX[t]
    elig = M[:,j] == 1
    y = Y[elig,j]
    pred_b1 = b1_prob[elig,j] >= b1_thresholds[t]
    pred_3d = three_d_prob[elig,j] >= three_d_thresholds[t]

    corr_b1 = pred_b1 == y
    corr_3d = pred_3d == y

    b = int(np.sum(corr_b1 & ~corr_3d))
    c = int(np.sum(~corr_b1 & corr_3d))
    discord = b + c
    p = 1.0 if discord == 0 else float(
        binomtest(min(b,c), discord, p=0.5, alternative="two-sided").pvalue
    )
    raw_p[t] = p
    mcnemar[t] = {
        "b1_correct_3d_wrong": b,
        "b1_wrong_3d_correct": c,
        "discordant": discord,
        "raw_p": p,
    }

holm = holm_adjust(raw_p)
for t in CONFIRM:
    mcnemar[t]["holm_adjusted_p"] = float(holm[t])
    mcnemar[t]["holm_significant_0_05"] = bool(holm[t] < 0.05)

# =============================================================================
# Persist only after every upstream and statistical check passes
# =============================================================================

TMP.mkdir(parents=False, exist_ok=False)

metrics_csv = TMP / "b1_256_test_metrics_17_targets.csv"
with metrics_csv.open("w", encoding="utf-8", newline="") as f:
    fields = [
        "target","evaluation_status","support","positive","negative",
        "locked_threshold","bacc","auroc","auprc",
    ]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for t, m in b1_target_metrics.items():
        w.writerow({"target": t, **{k:m.get(k) for k in fields if k != "target"}})

comparison_csv = TMP / "b1_256_vs_3d_256_confirmatory_metrics.csv"
with comparison_csv.open("w", encoding="utf-8", newline="") as f:
    fields = [
        "target","support","positive","negative",
        "b1_threshold","3d_threshold",
        "b1_bacc","3d_bacc","bacc_difference",
        "b1_auroc","3d_auroc","auroc_difference",
        "b1_auprc","3d_auprc","auprc_difference",
    ]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for t in CONFIRM:
        bm = b1_target_metrics[t]
        dm = three_d_by_target[t]
        w.writerow({
            "target":t,
            "support":bm["support"],"positive":bm["positive"],"negative":bm["negative"],
            "b1_threshold":b1_thresholds[t],"3d_threshold":three_d_thresholds[t],
            "b1_bacc":bm["bacc"],"3d_bacc":dm["bacc"],
            "bacc_difference":bm["bacc"]-dm["bacc"],
            "b1_auroc":bm["auroc"],"3d_auroc":dm["auroc"],
            "auroc_difference":bm["auroc"]-dm["auroc"],
            "b1_auprc":bm["auprc"],"3d_auprc":dm["auprc"],
            "auprc_difference":bm["auprc"]-dm["auprc"],
        })

bootstrap_csv = TMP / "paired_bootstrap_2000_replicates.csv"
with bootstrap_csv.open("w", encoding="utf-8", newline="") as f:
    fields = list(bootstrap_records[0].keys())
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(bootstrap_records)

mcnemar_csv = TMP / "mcnemar_holm_confirmatory.csv"
with mcnemar_csv.open("w", encoding="utf-8", newline="") as f:
    fields = [
        "target","b1_correct_3d_wrong","b1_wrong_3d_correct",
        "discordant","raw_p","holm_adjusted_p","holm_significant_0_05",
    ]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for t in CONFIRM:
        w.writerow({"target":t, **mcnemar[t]})

superseded_note = (
    "Phase 6C v1 was superseded before metric computation. It incorrectly "
    "interpreted the public weak-label target_mask_17_v6 training-validity view "
    "as the final evaluation eligibility mask and stopped at the first GGO "
    "support-count guard (157/157/0 instead of 275/157/118). No v1 final "
    "comparison directory or current pointer was persisted; no training, "
    "inference, threshold search, checkpoint selection, model change, or "
    "prediction change occurred. v1.1 uses the immutable canonical "
    "training-supervision-v2 JSONL used by the production modeling pipeline."
)

summary = {
    "version":"PHASE6C_B1_256_VS_3D_256_FINAL_TEST_COMPARISON_V1_1",
    "status":"FINAL_B1_256_VS_3D_256_TEST_COMPARISON_LOCKED_V1_1",
    "scientific_role":(
        "Resolution-matched in-plane 256x256 comparison of complete B1 2.5D and "
        "MedicalNet 3D configurations on the same 301 locked internal-Test examinations. "
        "This controls in-plane resolution but does not equate backbone, pretraining, "
        "or volumetric representation."
    ),
    "superseded_v1_attempt": superseded_note,
    "guards":{
        "training_run":False,
        "model_inference_run":False,
        "threshold_search_on_test":False,
        "checkpoint_selection_after_test":False,
        "model_parameters_changed":False,
        "predictions_changed":False,
        "public_weak_label_target_mask_used_for_evaluation":False,
        "canonical_test_supervision_values_parsed":True,
    },
    "canonical_evaluation_supervision":{
        "pointer":str(CANONICAL_SUPERVISION_POINTER),
        "pointer_version":sup_pointer["version"],
        "lock_manifest":str(sup_lock_path),
        "lock_manifest_sha256":sha256_file(sup_lock_path),
        "jsonl":str(sup_jsonl),
        "jsonl_sha256":sha256_file(sup_jsonl),
        "split_counts":split_counts,
        "test_cases":301,
        "support_counts_verified":True,
        "support_counts":{
            t:{
                "supervised":EXPECTED_TEST_SUPPORT[t][0],
                "positive":EXPECTED_TEST_SUPPORT[t][1],
                "negative":EXPECTED_TEST_SUPPORT[t][2],
            }
            for t in TARGETS
        },
    },
    "b1_256":{
        "prediction_lock":str(B1_LOCK),
        "prediction_lock_sha256":sha256_file(B1_LOCK),
        "predictions":str(B1_NPZ),
        "predictions_sha256":sha256_file(B1_NPZ),
        "validation_thresholds":b1_thresholds,
        "primary":b1_primary,
        "macro4":b1_macro4,
        "target_metrics":b1_target_metrics,
    },
    "medicalnet_3d_256":{
        "raw_pointer":str(THREED_RAW_POINTER),
        "raw_lock":str(raw_lock_path),
        "raw_lock_sha256":sha256_file(raw_lock_path),
        "raw_locked_files_verified":len(verified_raw_files),
        "probabilities":str(three_d_prob_path),
        "probabilities_sha256":sha256_file(three_d_prob_path),
        "case_order":str(three_d_order_path),
        "case_order_sha256":sha256_file(three_d_order_path),
        "final_evaluation_lock":str(final_3d_lock_path),
        "final_evaluation_lock_sha256":sha256_file(final_3d_lock_path),
        "validation_thresholds":three_d_thresholds,
        "threshold_sources":three_d_threshold_sources,
        "primary":three_d_primary,
        "macro4":three_d_macro4,
        "historical_locked_metrics_reproduced":True,
    },
    "paired_difference_b1_minus_3d":{
        **point_diffs,
        "bootstrap_replicates":BOOT_N,
        "bootstrap_seed":BOOT_SEED,
        "bootstrap_ci_95":bootstrap_ci,
    },
    "mcnemar_holm":mcnemar,
}

summary_path = TMP / "phase6c_final_comparison_summary_v1_1.json"
atomic_json(summary_path, summary)
atomic_text(TMP / "SUPERSEDED_V1_NOTE.txt", superseded_note + "\n")

paper = (
    "B1-256 versus MedicalNet-3D-256 locked internal-test comparison\n"
    "================================================================\n"
    f"B1 primary mean BAcc: {b1_primary['bacc']:.6f}\n"
    f"3D primary mean BAcc: {three_d_primary['bacc']:.6f}\n"
    f"Difference (B1-3D): {point_diffs['primary_bacc']:+.6f}\n"
    f"95% paired bootstrap CI: {bootstrap_ci['primary_bacc'][0]:.6f} to {bootstrap_ci['primary_bacc'][1]:.6f}\n\n"
    f"B1 Macro-4 BAcc: {b1_macro4['bacc']:.6f}\n"
    f"3D Macro-4 BAcc: {three_d_macro4['bacc']:.6f}\n"
    f"Difference (B1-3D): {point_diffs['macro4_bacc']:+.6f}\n"
    f"95% paired bootstrap CI: {bootstrap_ci['macro4_bacc'][0]:.6f} to {bootstrap_ci['macro4_bacc'][1]:.6f}\n\n"
    f"B1 Macro-4 AUROC: {b1_macro4['auroc']:.6f}\n"
    f"3D Macro-4 AUROC: {three_d_macro4['auroc']:.6f}\n"
    f"B1 Macro-4 AUPRC: {b1_macro4['auprc']:.6f}\n"
    f"3D Macro-4 AUPRC: {three_d_macro4['auprc']:.6f}\n\n"
    "Holm-significant confirmatory targets: "
    f"{sum(1 for t in CONFIRM if mcnemar[t]['holm_significant_0_05'])}/4\n\n"
    "Interpretation boundary: this is an in-plane resolution-matched comparison "
    "of complete 2.5D and 3D configurations; backbone, pretraining, and volumetric "
    "representation remain different by design.\n"
)
atomic_text(TMP / "paper_ready_numeric_summary.txt", paper)

# File checksum manifest is generated before atomic publication.
manifest_rows = []
for p in sorted(TMP.iterdir()):
    if p.is_file():
        manifest_rows.append({
            "filename":p.name,
            "bytes":p.stat().st_size,
            "sha256":sha256_file(p),
        })

with (TMP / "OUTPUT_SHA256SUMS.tsv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sha256","bytes","filename"], delimiter="\t")
    w.writeheader()
    for row in manifest_rows:
        w.writerow(row)

# Atomic publication only after all calculations and locks have succeeded.
os.replace(TMP, OUT_ROOT)

final_summary = OUT_ROOT / "phase6c_final_comparison_summary_v1_1.json"
current = {
    "version":"PHASE6C_B1_256_VS_3D_256_FINAL_TEST_COMPARISON_V1_1",
    "status":"FINAL_B1_256_VS_3D_256_TEST_COMPARISON_LOCKED_V1_1",
    "report_directory":str(OUT_ROOT),
    "summary":str(final_summary),
    "summary_sha256":sha256_file(final_summary),
    "b1_primary_bacc":b1_primary["bacc"],
    "three_d_primary_bacc":three_d_primary["bacc"],
    "primary_bacc_difference":point_diffs["primary_bacc"],
    "primary_bacc_ci95":bootstrap_ci["primary_bacc"],
    "b1_macro4_bacc":b1_macro4["bacc"],
    "three_d_macro4_bacc":three_d_macro4["bacc"],
    "macro4_bacc_difference":point_diffs["macro4_bacc"],
    "macro4_bacc_ci95":bootstrap_ci["macro4_bacc"],
    "holm_significant_targets":sum(
        1 for t in CONFIRM if mcnemar[t]["holm_significant_0_05"]
    ),
    "training_run":False,
    "inference_run":False,
    "threshold_search_on_test":False,
    "public_weak_label_target_mask_used_for_evaluation":False,
    "canonical_training_supervision_v2_used":True,
}
atomic_json(CURRENT, current)

print()
print("="*122)
print("PHASE 6C v1.1 — FINAL RESOLUTION-MATCHED TEST COMPARISON LOCKED")
print("="*122)
print("Status                         :", current["status"])
print("Canonical supervision source   : training-supervision-v2")
print("Public target_mask used        : FALSE")
print("B1-256 primary mean BAcc       :", b1_primary["bacc"])
print("3D-256 primary mean BAcc       :", three_d_primary["bacc"])
print("Primary BAcc difference        :", point_diffs["primary_bacc"])
print("Primary BAcc 95% paired CI     :", bootstrap_ci["primary_bacc"])
print("B1-256 Macro-4 BAcc            :", b1_macro4["bacc"])
print("3D-256 Macro-4 BAcc            :", three_d_macro4["bacc"])
print("Macro-4 BAcc difference        :", point_diffs["macro4_bacc"])
print("Macro-4 BAcc 95% paired CI     :", bootstrap_ci["macro4_bacc"])
print("B1-256 Macro-4 AUROC           :", b1_macro4["auroc"])
print("3D-256 Macro-4 AUROC           :", three_d_macro4["auroc"])
print("B1-256 Macro-4 AUPRC           :", b1_macro4["auprc"])
print("3D-256 Macro-4 AUPRC           :", three_d_macro4["auprc"])
print("Holm-significant targets       :", current["holm_significant_targets"], "/ 4")
print("Training / inference           : FALSE / FALSE")
print("Threshold search on Test       : FALSE")
print("Predictions changed            : FALSE")
print("Output                         :", OUT_ROOT)
print("="*122)
PY
PY_RC=${PIPESTATUS[0]}
set -e

if [ "$PY_RC" -ne 0 ]; then
  fail "Phase 6C v1.1 evaluation returned non-zero status $PY_RC. No training or inference was run."
fi

[ -d "$OUT_ROOT" ] || fail "Final Phase 6C v1.1 output directory missing."
[ -f "$CURRENT" ] || fail "Final Phase 6C v1.1 current pointer missing."

RESULT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/phase6c_v1_1_result.XXXXXX")"
trap 'rm -rf "$RESULT_DIR"' EXIT

cp "$CURRENT" "$RESULT_DIR/"
cp "$OUT_ROOT/phase6c_final_comparison_summary_v1_1.json" "$RESULT_DIR/"
cp "$OUT_ROOT/b1_256_test_metrics_17_targets.csv" "$RESULT_DIR/"
cp "$OUT_ROOT/b1_256_vs_3d_256_confirmatory_metrics.csv" "$RESULT_DIR/"
cp "$OUT_ROOT/mcnemar_holm_confirmatory.csv" "$RESULT_DIR/"
cp "$OUT_ROOT/paired_bootstrap_2000_replicates.csv" "$RESULT_DIR/"
cp "$OUT_ROOT/paper_ready_numeric_summary.txt" "$RESULT_DIR/"
cp "$OUT_ROOT/SUPERSEDED_V1_NOTE.txt" "$RESULT_DIR/"
cp "$OUT_ROOT/OUTPUT_SHA256SUMS.tsv" "$RESULT_DIR/"
cp "$LOG" "$RESULT_DIR/phase6c_v1_1_evaluation.log"

(
  cd "$RESULT_DIR"
  /usr/bin/zip -qry "$RESULT_ZIP" .
)

RESULT_SHA="$(sha "$RESULT_ZIP")"

echo
echo "======================================================================"
echo "PHASE 6C v1.1 — COMPLETE"
echo "======================================================================"
echo "Training / inference         : FALSE / FALSE"
echo "Threshold search on Test     : FALSE"
echo "B1 predictions modified      : FALSE"
echo "3D predictions modified      : FALSE"
echo "Canonical Test supervision   : READ"
echo "Public target_mask eval use  : FALSE"
echo
echo "Result ZIP:"
echo "$RESULT_ZIP"
echo
echo "Result ZIP SHA256:"
echo "$RESULT_SHA"
echo
echo "ARCHIVE THIS ZIP AND TERMINAL OUTPUT WITH THE RUN RECORD."
echo "======================================================================"
