#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Validation-parity smoke for corrected 2.5D HU-only inference v1.2.

The smoke compares a candidate inference tensor path against the exact production
trainer validation path on three deterministic Validation cases. It verifies raw
HU ranges, HU clipping/scaling to [0,1], exact tensor parity, strict checkpoint
loading, logits/attention parity, and non-degenerate primary probabilities.
No Test image or Test supervision is read.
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
CHECKPOINT = CANONICAL_RELEASE / "model" / "best_checkpoint.pt"
TRAINER = CANONICAL_RELEASE / "code" / "phase4_train_corrected_paired_end_to_end_17active_v1.py"
PROTOCOL_RELEASE = CANONICAL_RELEASE / "dependencies" / "canonical_corrected_25d_paired_protocol"
LOADER = PROTOCOL_RELEASE / "reference_code" / "phase4_smoke_hu_mask_6ch_loader_v3.py"

REGISTRY_POINTER = ROOT / "08_test_evaluation" / "CURRENT_INVALID_CORRECTED_25D_TEST_ARTIFACTS_REGISTRY_V1_2.json"
REGISTRY_ROOT = ROOT / "08_test_evaluation" / "invalid_artifacts_registry_v1_2"
REGISTRY_JSON = REGISTRY_ROOT / "invalid_corrected_25d_test_artifacts_registry_v1_2.json"

PREFLIGHT_ROOT = ROOT / "04_tests" / "corrected_25d_hu_only_validation_parity_preflight_v1_2"
PREFLIGHT_SUMMARY = PREFLIGHT_ROOT / "corrected_25d_hu_only_validation_parity_preflight_summary_v1_2.json"
PREFLIGHT_HASHES = PREFLIGHT_ROOT / "corrected_25d_hu_only_validation_parity_preflight_sha256_v1_2.csv"

SMOKE_ROOT = ROOT / "04_tests" / "corrected_25d_hu_only_validation_parity_smoke_v1_2"
SMOKE_SUMMARY = SMOKE_ROOT / "corrected_25d_hu_only_validation_parity_smoke_summary_v1_2.json"
SMOKE_CASES_CSV = SMOKE_ROOT / "corrected_25d_hu_only_validation_parity_cases_v1_2.csv"
SMOKE_HASHES = SMOKE_ROOT / "corrected_25d_hu_only_validation_parity_sha256_v1_2.csv"
SCRIPT_COPY = SMOKE_ROOT / "scripts" / Path(__file__).name

VERSION = "phase4_corrected_25d_hu_only_validation_parity_smoke_v1_2"
EXPECTED_CANONICAL_LOCK_SHA256 = "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
EXPECTED_CHECKPOINT_SHA256 = "9073421a481e1af5d32ec6fcb3589ddb50f6605505c0340c2430fc141d23f56d"
EXPECTED_TRAINER_SHA256 = "c14c1fa972f7e6e911fd568073254af520c028be310ce141e063b2782905a465"
EXPECTED_INVALID_RAW_LOCK_SHA256 = "cef0f614d5a0d12d6e90230e45f33f1065d2e5be507f85c13c338c7e4fa3232b"
EXPECTED_INVALID_FINAL_LOCK_SHA256 = "61eb5d9c5fe3e030a7b96864356083865408c10ff92adf0205f4f6588939a072"
EXPECTED_EPOCH = 11
IMAGE_HEIGHT = 384
IMAGE_WIDTH = 384
PRIMARY_TARGETS = ["ground_glass_opacity", "reticulation_or_fibrosis"]
TARGET_ORDER = [
    "ground_glass_opacity", "reticulation_or_fibrosis", "parenchymal_abnormality",
    "airway_abnormality", "attenuation_abnormality", "nodular_abnormality",
    "pleural_or_mediastinal_abnormality", "extra_pulmonary_report_abnormality",
    "honeycombing", "consolidation", "bronchiectasis", "emphysema",
    "nodule_or_mass", "pleural_effusion", "lymphadenopathy", "atelectasis",
    "mosaic_attenuation",
]
MAX_IMAGE_TENSOR_DIFF = 1e-7
MAX_LOGIT_DIFF = 2e-6
MAX_ATTENTION_DIFF = 2e-6
MIN_PRIMARY_PROBABILITY_STD = 1e-7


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


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), delete=False
    ) as file_object:
        temporary_path = Path(file_object.name)
        json.dump(value, file_object, ensure_ascii=False, indent=2, allow_nan=False)
        file_object.write("\n")
    os.replace(temporary_path, path)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=str(path.parent), delete=False
    ) as file_object:
        temporary_path = Path(file_object.name)
        writer = csv.DictWriter(file_object, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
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


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def make_read_only(path: Path) -> None:
    try:
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def verify_registry() -> dict[str, Any]:
    pointer = read_json(REGISTRY_POINTER)
    if pointer.get("status") != "REGISTERED":
        raise RuntimeError("Invalid-artifact registry is not REGISTERED.")
    if pointer.get("invalid_raw_lock_sha256") != EXPECTED_INVALID_RAW_LOCK_SHA256:
        raise RuntimeError("Registered invalid raw lock changed.")
    if pointer.get("invalid_final_lock_sha256") != EXPECTED_INVALID_FINAL_LOCK_SHA256:
        raise RuntimeError("Registered invalid final lock changed.")
    registry = read_json(REGISTRY_JSON)
    if registry.get("status") != "INVALID_ARTIFACTS_REGISTERED":
        raise RuntimeError("Invalid-artifact registry JSON status changed.")
    if registry.get("root_cause", {}).get("type") != "INFERENCE_PREPROCESSING_MISMATCH":
        raise RuntimeError("Registered root cause changed.")
    if pointer.get("registry_sha256") != sha256_file(REGISTRY_JSON):
        raise RuntimeError("Invalid-artifact registry SHA256 mismatch.")
    return pointer


def verify_canonical() -> dict[str, Any]:
    pointer = read_json(CANONICAL_POINTER)
    if pointer.get("status") != "CANONICAL":
        raise RuntimeError("Canonical model pointer is not CANONICAL.")
    if sha256_file(CANONICAL_LOCK) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Canonical lock SHA256 changed.")
    if pointer.get("lock_manifest_sha256") != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError("Canonical pointer lock SHA256 changed.")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Canonical checkpoint SHA256 changed.")
    if sha256_file(TRAINER) != EXPECTED_TRAINER_SHA256:
        raise RuntimeError("Canonical trainer SHA256 changed.")
    lock = read_json(CANONICAL_LOCK)
    if int(lock.get("file_count", -1)) != 53:
        raise RuntimeError("Canonical locked-file count changed.")
    for row in lock.get("files", []):
        path = CANONICAL_RELEASE / row["relative_path"]
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"Canonical release file changed: {path}")
    return pointer


def load_checkpoint() -> dict[str, Any]:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise RuntimeError("Checkpoint payload is invalid.")
    epoch = int(payload.get("best_epoch", payload.get("epoch", -1)))
    if epoch != EXPECTED_EPOCH:
        raise RuntimeError(f"Selected epoch changed: {epoch}")
    if payload.get("test_used") is not False or payload.get("report_text_used") is not False:
        raise RuntimeError("Checkpoint metadata indicates forbidden Test/report use.")
    return payload


def reconstruct_model(trainer, payload: dict[str, Any]) -> torch.nn.Module:
    backbone = efficientnet_b3(weights=None)
    mil = trainer.IndependentGatedAttentionMIL()
    model = trainer.EndToEndEfficientNetMIL(backbone=backbone, mil=mil, input_channels=3)
    incompatible = model.load_state_dict(payload["model_state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("Strict checkpoint loading failed.")
    model.eval()
    if model.input_channels != 3 or len(model.mil.heads) != 17:
        raise RuntimeError("Reconstructed model dimensions changed.")
    return model


def select_validation_cases(context: dict[str, Any]) -> list[str]:
    counts = []
    for (epoch, split, case_key), windows in context["window_schedule"].items():
        if epoch == 0 and split == "val":
            counts.append((len(windows), case_key))
    counts.sort(key=lambda item: (item[0], item[1]))
    if len(counts) != 298:
        raise RuntimeError(f"Validation schedule case count changed: {len(counts)}")
    candidates = [counts[0], counts[len(counts) // 2], counts[-1]]
    selected = []
    for _, case_key in candidates:
        if case_key not in selected:
            selected.append(case_key)
    for _, case_key in counts:
        if len(selected) >= 3:
            break
        if case_key not in selected:
            selected.append(case_key)
    if len(selected) != 3:
        raise RuntimeError("Could not select three unique Validation cases.")
    return selected


def build_candidate_images(loader, volume: np.ndarray, windows: list[dict[str, int]]) -> tuple[torch.Tensor, dict[str, float]]:
    images = np.empty((len(windows), 3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
    raw_min = math.inf
    raw_max = -math.inf
    normalized_min = math.inf
    normalized_max = -math.inf
    for index, window in enumerate(windows):
        indices = [
            int(window["previous_slice_index"]),
            int(window["center_slice_index"]),
            int(window["next_slice_index"]),
        ]
        raw_triplet = np.asarray(volume[indices], dtype=np.int16)
        normalized = loader.normalize_hu(raw_triplet)
        if normalized.dtype != np.float32:
            normalized = normalized.astype(np.float32, copy=False)
        raw_min = min(raw_min, float(raw_triplet.min()))
        raw_max = max(raw_max, float(raw_triplet.max()))
        normalized_min = min(normalized_min, float(normalized.min()))
        normalized_max = max(normalized_max, float(normalized.max()))
        images[index] = normalized
    if normalized_min < -1e-7 or normalized_max > 1.0 + 1e-7:
        raise RuntimeError(f"Corrected HU normalization escaped [0,1]: {normalized_min}, {normalized_max}")
    if raw_min >= 0.0 and raw_max <= 1.0:
        raise RuntimeError("Raw HU audit unexpectedly looks pre-normalized.")
    return torch.from_numpy(images), {
        "raw_hu_min": raw_min,
        "raw_hu_max": raw_max,
        "normalized_min": normalized_min,
        "normalized_max": normalized_max,
    }


def build_preflight() -> dict[str, Any]:
    if SMOKE_ROOT.exists() or SMOKE_SUMMARY.exists():
        raise RuntimeError(f"Validation-parity smoke output already exists: {SMOKE_ROOT}")
    verify_registry()
    verify_canonical()
    loader = load_module(LOADER, "phase4_corrected_25d_parity_loader_preflight_v1_2")
    trainer = load_module(TRAINER, "phase4_corrected_25d_parity_trainer_preflight_v1_2")
    for symbol in ["normalize_hu", "normalize_hu_tensor", "load_hu_volume"]:
        if not hasattr(loader, symbol):
            raise RuntimeError(f"Loader symbol missing: {symbol}")
    for symbol in ["build_context", "build_case_tensor", "forward_case", "IndependentGatedAttentionMIL", "EndToEndEfficientNetMIL"]:
        if not hasattr(trainer, symbol):
            raise RuntimeError(f"Trainer symbol missing: {symbol}")
    payload = load_checkpoint()
    model = reconstruct_model(trainer, payload)
    device = choose_device()
    if device.type != "mps":
        raise RuntimeError(f"MPS required for locked parity smoke; found {device}")
    free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if free_gib < 1.0:
        raise RuntimeError("Insufficient free disk.")
    return {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED_AWAITING_CORRECTED_25D_VALIDATION_PARITY_SMOKE_V1_2",
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "trainer_sha256": EXPECTED_TRAINER_SHA256,
        "invalid_registry_sha256": sha256_file(REGISTRY_JSON),
        "selected_epoch": EXPECTED_EPOCH,
        "model_input_channels": 3,
        "model_outputs": 17,
        "planned_validation_cases": 3,
        "device": str(device),
        "free_disk_gib": free_gib,
        "images_read": False,
        "case_level_test_labels_read": False,
        "test_images_read": False,
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "script_sha256": sha256_file(Path(__file__)),
    }


def write_preflight(summary: dict[str, Any]) -> None:
    PREFLIGHT_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(PREFLIGHT_SUMMARY, summary)
    rows = [
        {"role": "parity_script", "path": str(Path(__file__)), "sha256": sha256_file(Path(__file__))},
        {"role": "canonical_lock", "path": str(CANONICAL_LOCK), "sha256": sha256_file(CANONICAL_LOCK)},
        {"role": "checkpoint", "path": str(CHECKPOINT), "sha256": sha256_file(CHECKPOINT)},
        {"role": "trainer", "path": str(TRAINER), "sha256": sha256_file(TRAINER)},
        {"role": "loader", "path": str(LOADER), "sha256": sha256_file(LOADER)},
        {"role": "invalid_registry", "path": str(REGISTRY_JSON), "sha256": sha256_file(REGISTRY_JSON)},
    ]
    atomic_write_csv(PREFLIGHT_HASHES, rows, ["role", "path", "sha256"])


def print_preflight(summary: dict[str, Any]) -> None:
    print("=" * 128)
    print(" Phase 4 — Corrected 2.5D HU-only Validation-Parity Preflight v1.2")
    print("=" * 128)
    print(f"Status                          : {summary['status']}")
    print(f"Canonical lock SHA256           : {summary['canonical_lock_sha256']}")
    print(f"Checkpoint SHA256               : {summary['checkpoint_sha256']}")
    print(f"Selected epoch                  : {summary['selected_epoch']}")
    print(f"Planned Validation cases        : {summary['planned_validation_cases']}")
    print(f"Device                          : {summary['device']}")
    print("Images read                     : false")
    print("Test images/labels read         : false / false")
    print("Model inference run             : false")
    print("Threshold search on Test        : false")
    print(f"Preflight summary               : {PREFLIGHT_SUMMARY}")
    print("=" * 128)


def run_smoke() -> None:
    if SMOKE_ROOT.exists() or SMOKE_SUMMARY.exists():
        raise RuntimeError("Validation-parity smoke v1.2 already exists; do not overwrite it.")
    preflight = build_preflight()
    write_preflight(preflight)
    verify_registry()
    verify_canonical()
    loader = load_module(LOADER, "phase4_corrected_25d_parity_loader_v1_2")
    trainer = load_module(TRAINER, "phase4_corrected_25d_parity_trainer_v1_2")
    context = trainer.build_context()
    if context["device"].type != "mps":
        raise RuntimeError(f"Production trainer context is not MPS: {context['device']}")
    selected_cases = select_validation_cases(context)
    payload = load_checkpoint()
    model = reconstruct_model(trainer, payload)
    device = context["device"]
    model.to(device)
    model.eval()

    case_rows: list[dict[str, Any]] = []
    probability_rows = []
    maximum_image_diff = 0.0
    maximum_logit_diff = 0.0
    maximum_attention_diff = 0.0
    started = time.perf_counter()

    with torch.inference_mode():
        for case_key in selected_cases:
            windows = context["window_schedule"][(0, "val", case_key)]
            reference_sample = trainer.build_case_tensor(
                arm="A",
                split="val",
                case_key=case_key,
                scheduled_windows=windows,
                case_records=context["case_records"],
                mask_rows=context["mask_rows"],
                loader_module=loader,
            )
            volume_path = Path(context["mask_rows"][("val", case_key)]["volume_path"])
            volume = loader.load_hu_volume(volume_path)
            candidate_images, stats = build_candidate_images(loader, volume, windows)
            reference_images = reference_sample["images"].detach().cpu()
            image_diff = float(torch.max(torch.abs(candidate_images - reference_images)).item())
            maximum_image_diff = max(maximum_image_diff, image_diff)
            if image_diff > MAX_IMAGE_TENSOR_DIFF:
                raise RuntimeError(f"Candidate/trainer input tensor mismatch for {case_key}: {image_diff}")

            reference_logits, reference_attention = trainer.forward_case(
                model=model,
                sample=reference_sample,
                device=device,
                loader_module=loader,
                use_gradient_checkpointing=False,
            )
            candidate_tensor = candidate_images.unsqueeze(0).to(device=device, dtype=torch.float32)
            candidate_mask = torch.ones((1, len(windows)), dtype=torch.bool, device=device)
            candidate_logits, candidate_attention = model(
                images=candidate_tensor,
                bag_mask=candidate_mask,
                use_gradient_checkpointing=False,
                loader_module=loader,
            )
            synchronize(device)
            logit_diff = float(torch.max(torch.abs(reference_logits - candidate_logits)).item())
            attention_diff = float(torch.max(torch.abs(reference_attention - candidate_attention)).item())
            maximum_logit_diff = max(maximum_logit_diff, logit_diff)
            maximum_attention_diff = max(maximum_attention_diff, attention_diff)
            if logit_diff > MAX_LOGIT_DIFF:
                raise RuntimeError(f"Candidate/trainer logits mismatch for {case_key}: {logit_diff}")
            if attention_diff > MAX_ATTENTION_DIFF:
                raise RuntimeError(f"Candidate/trainer attention mismatch for {case_key}: {attention_diff}")

            probabilities = torch.sigmoid(candidate_logits[0]).detach().float().cpu().numpy()
            probability_rows.append(probabilities)
            row = {
                "case_key": case_key,
                "split": "val",
                "selected_windows": len(windows),
                **stats,
                "input_tensor_max_abs_diff": image_diff,
                "logit_max_abs_diff": logit_diff,
                "attention_max_abs_diff": attention_diff,
                "ggo_probability": float(probabilities[0]),
                "reticulation_probability": float(probabilities[1]),
            }
            case_rows.append(row)

    probability_array = np.stack(probability_rows, axis=0).astype(np.float64)
    primary_std = {
        target: float(probability_array[:, TARGET_ORDER.index(target)].std())
        for target in PRIMARY_TARGETS
    }
    primary_range = {
        target: float(np.ptp(probability_array[:, TARGET_ORDER.index(target)]))
        for target in PRIMARY_TARGETS
    }
    for target in PRIMARY_TARGETS:
        if primary_std[target] <= MIN_PRIMARY_PROBABILITY_STD:
            raise RuntimeError(f"Primary Validation probabilities are degenerate for {target}: std={primary_std[target]}")
        if primary_range[target] <= MIN_PRIMARY_PROBABILITY_STD:
            raise RuntimeError(f"Primary Validation probabilities have zero range for {target}: range={primary_range[target]}")

    elapsed = time.perf_counter() - started
    SMOKE_ROOT.mkdir(parents=True, exist_ok=False)
    SCRIPT_COPY.parent.mkdir(parents=True, exist_ok=True)
    SCRIPT_COPY.write_bytes(Path(__file__).read_bytes())
    atomic_write_csv(SMOKE_CASES_CSV, case_rows, list(case_rows[0]))
    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED",
        "canonical_lock_sha256": EXPECTED_CANONICAL_LOCK_SHA256,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "selected_epoch": EXPECTED_EPOCH,
        "validation_cases": selected_cases,
        "validation_case_count": len(selected_cases),
        "input_preprocessing": {
            "raw_dtype": "int16",
            "clip_low_hu": -1000,
            "clip_high_hu": 400,
            "scaled_range": [0.0, 1.0],
            "loader_normalize_hu_applied": True,
            "imagenet_normalization_applied_inside_model": True,
        },
        "maximum_input_tensor_abs_diff": maximum_image_diff,
        "maximum_logit_abs_diff": maximum_logit_diff,
        "maximum_attention_abs_diff": maximum_attention_diff,
        "input_tensor_parity_passed": maximum_image_diff <= MAX_IMAGE_TENSOR_DIFF,
        "logit_parity_passed": maximum_logit_diff <= MAX_LOGIT_DIFF,
        "attention_parity_passed": maximum_attention_diff <= MAX_ATTENTION_DIFF,
        "primary_probability_std": primary_std,
        "primary_probability_range": primary_range,
        "primary_non_degeneracy_passed": True,
        "runtime_seconds": elapsed,
        "test_images_read": False,
        "case_level_test_labels_read": False,
        "threshold_search_on_test": False,
        "model_parameters_changed": False,
        "report_text_used": False,
    }
    atomic_write_json(SMOKE_SUMMARY, summary)
    hash_rows = [
        {"role": "summary", "path": str(SMOKE_SUMMARY), "sha256": sha256_file(SMOKE_SUMMARY)},
        {"role": "cases", "path": str(SMOKE_CASES_CSV), "sha256": sha256_file(SMOKE_CASES_CSV)},
        {"role": "script", "path": str(SCRIPT_COPY), "sha256": sha256_file(SCRIPT_COPY)},
        {"role": "checkpoint", "path": str(CHECKPOINT), "sha256": sha256_file(CHECKPOINT)},
    ]
    atomic_write_csv(SMOKE_HASHES, hash_rows, ["role", "path", "sha256"])
    for path in [SMOKE_SUMMARY, SMOKE_CASES_CSV, SMOKE_HASHES, SCRIPT_COPY]:
        make_read_only(path)

    print("=" * 128)
    print(" Phase 4 — Corrected 2.5D HU-only Validation-Parity Smoke Summary v1.2")
    print("=" * 128)
    print("Status                          : PASSED")
    print(f"Validation cases                : {len(selected_cases)}")
    print("Case keys                       : " + ", ".join(selected_cases))
    print(f"Input tensor max abs diff       : {maximum_image_diff:.12g}")
    print(f"Logit max abs diff              : {maximum_logit_diff:.12g}")
    print(f"Attention max abs diff          : {maximum_attention_diff:.12g}")
    print(f"GGO probability std/range       : {primary_std['ground_glass_opacity']:.12g} / {primary_range['ground_glass_opacity']:.12g}")
    print(f"Retic probability std/range     : {primary_std['reticulation_or_fibrosis']:.12g} / {primary_range['reticulation_or_fibrosis']:.12g}")
    print("HU normalize_hu applied         : true")
    print("Corrected input range [0,1]     : true")
    print("Test images/labels read         : false / false")
    print("Model parameters changed        : false")
    print(f"Smoke summary                   : {SMOKE_SUMMARY}")
    print("Next action                     : RUN_CORRECTED_25D_TEST_INFERENCE_V1_2_PREFLIGHT")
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
    run_smoke()


if __name__ == "__main__":
    main()
