#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F


from hrct_public.paths import project_root, phase4_root

ROOT = project_root()
PHASE4 = phase4_root()

MODELING_ROOT = (
    PHASE4
    / "05_modeling_17active_v2"
)

AUDIT_SCRIPT = (
    MODELING_ROOT
    / "scripts"
    / "phase4_medicalnet_resnet18_assets_and_compatibility_audit_v1.py"
)

EXPECTED_AUDIT_SCRIPT_SHA256 = (
    "03fafb8f0dbdb1d63fc96509e95f3c31afca4779c28430b60b5ef49f6ad6b1ce"
)

ASSET_ROOT = (
    MODELING_ROOT
    / "09_modeling_3d"
    / "00_medicalnet_assets"
    / "medicalnet_resnet18_23dataset_v1"
)

WEIGHTS_PATH = (
    ASSET_ROOT
    / "weights"
    / "resnet_18_23dataset.pth"
)

EXPECTED_WEIGHTS_SHA256 = (
    "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"
)

ASSET_MANIFEST = (
    ASSET_ROOT
    / "ASSET_MANIFEST.json"
)

COMPATIBILITY_AUDIT_SUMMARY = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_compatibility_audit_v1"
    / "medicalnet_resnet18_compatibility_audit_summary_v1.json"
)

PHASE3_IMAGE_MANIFEST = (
    ROOT
    / "phaze3"
    / "05_image_label_manifests"
    / "phase3_structured_image_manifest_v1.csv"
)

CANONICAL_SPLIT_MANIFEST = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_case_manifest_17_v1.jsonl"
)

EXPECTED_CANONICAL_SPLIT_MANIFEST_SHA256 = (
    "b5fc879b2abdb85720ab33a61842e0b2db24de67e3607c258bb35314a8b65480"
)

PREFLIGHT_ROOT = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_full_input_mps_smoke_preflight_v1_2"
)

PREFLIGHT_SUMMARY = (
    PREFLIGHT_ROOT
    / "medicalnet_resnet18_full_input_mps_smoke_preflight_summary_v1_2.json"
)

SMOKE_ROOT = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_full_input_mps_smoke_v1_2"
)

SMOKE_SUMMARY = (
    SMOKE_ROOT
    / "medicalnet_resnet18_full_input_mps_smoke_summary_v1_2.json"
)

EXPECTED_VOLUME_KEY = "hu_volume"
EXPECTED_VOLUME_SHAPE = (64, 256, 256)
EXPECTED_VOLUME_DTYPE = "int16"

HU_CLIP_MIN = -1200.0
HU_CLIP_MAX = 600.0

EXPECTED_OUTPUTS = 17
EXPECTED_FEATURE_DIM = 512
SMOKE_LEARNING_RATE = 1e-4
SMOKE_WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 5.0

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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_object:
        for chunk in iter(lambda: file_object.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        temporary_file.write(text)
    os.replace(temporary_path, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )


def load_module(module_name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def read_npz_header(path: Path, key: str) -> tuple[tuple[int, ...], str]:
    member = key + ".npy"

    with zipfile.ZipFile(path, "r") as archive:
        if member not in archive.namelist():
            raise RuntimeError(f"Missing NPZ key {key}: {path}")

        with archive.open(member, "r") as stream:
            version = np.lib.format.read_magic(stream)

            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version in {(2, 0), (3, 0)}:
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise RuntimeError(
                    f"Unsupported NPY version {version}: {path}"
                )

    return tuple(int(value) for value in shape), str(np.dtype(dtype))


def find_column(
    fields: list[str],
    candidates: list[str],
) -> str:
    for candidate in candidates:
        if candidate in fields:
            return candidate

    raise RuntimeError(
        "Missing required manifest column. "
        f"Candidates={candidates}; available={fields}"
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        return list(csv.DictReader(file_object))


def first_existing_npz_path(
    row: dict[str, str],
    fields: list[str],
) -> Path:
    for field in fields:
        value = str(row.get(field, "")).strip()

        if not value:
            continue

        path = Path(value)

        if path.exists() and path.suffix.lower() == ".npz":
            return path

    raise FileNotFoundError(
        "No existing HU NPZ path was found for "
        f"case={row}"
    )


def read_canonical_split_map() -> dict[str, str]:
    actual_sha256 = sha256_file(
        CANONICAL_SPLIT_MANIFEST
    )

    if actual_sha256 != (
        EXPECTED_CANONICAL_SPLIT_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "Canonical split manifest SHA256 changed."
        )

    output: dict[str, str] = {}

    with CANONICAL_SPLIT_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line_number, line in enumerate(
            file_object,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            record = json.loads(line)
            case_key = str(
                record.get("case_key", "")
            ).strip()
            split = str(
                record.get("split", "")
            ).strip().lower()

            if not case_key.startswith("CASE_"):
                raise RuntimeError(
                    f"Invalid case key at line {line_number}: {case_key}"
                )

            if split not in {"train", "val", "test"}:
                raise RuntimeError(
                    f"Invalid split at line {line_number}: {split}"
                )

            if case_key in output:
                raise RuntimeError(
                    f"Duplicate canonical split case: {case_key}"
                )

            output[case_key] = split

    if len(output) != 1992:
        raise RuntimeError(
            f"Expected 1992 canonical split cases; found {len(output)}."
        )

    return output


def select_deterministic_train_case() -> dict[str, Any]:
    canonical_splits = read_canonical_split_map()
    manifest_sha256 = sha256_file(
        PHASE3_IMAGE_MANIFEST
    )

    rows = read_csv_rows(
        PHASE3_IMAGE_MANIFEST
    )

    if len(rows) != 1992:
        raise RuntimeError(
            f"Expected 1992 Phase 3 image rows; found {len(rows)}."
        )

    fields = list(rows[0].keys())

    case_column = find_column(
        fields,
        [
            "case_key",
            "case_id",
            "case",
        ],
    )

    split_column = find_column(
        fields,
        [
            "split",
            "dataset_split",
        ],
    )

    path_candidates = [
        candidate
        for candidate in [
            "npz_path_hu_v2",
            "hu_v2_npz_path",
            "npz_path",
            "volume_path",
            "image_volume_path",
            "hu_volume_path",
        ]
        if candidate in fields
    ]

    if not path_candidates:
        path_candidates = [
            field
            for field in fields
            if (
                "path" in field.lower()
                and (
                    "npz" in field.lower()
                    or "volume" in field.lower()
                    or "hu" in field.lower()
                )
            )
        ]

    if not path_candidates:
        raise RuntimeError(
            "No HU NPZ path column was found in "
            f"{PHASE3_IMAGE_MANIFEST}. Available fields={fields}"
        )

    candidates = []
    phase3_splits: dict[str, str] = {}
    missing_paths = []

    for row in rows:
        case_key = str(
            row.get(case_column, "")
        ).strip()
        split = str(
            row.get(split_column, "")
        ).strip().lower()

        if not case_key.startswith("CASE_"):
            raise RuntimeError(
                f"Invalid Phase 3 case key: {case_key}"
            )

        if split not in {"train", "val", "test"}:
            raise RuntimeError(
                f"Invalid Phase 3 split for {case_key}: {split}"
            )

        if case_key in phase3_splits:
            raise RuntimeError(
                f"Duplicate Phase 3 case: {case_key}"
            )

        phase3_splits[case_key] = split

        try:
            volume_path = first_existing_npz_path(
                row,
                path_candidates,
            )
        except FileNotFoundError:
            missing_paths.append(case_key)
            continue

        if split == "train":
            candidates.append(
                {
                    "case_key": case_key,
                    "split": split,
                    "volume_path": str(volume_path),
                }
            )

    if missing_paths:
        raise RuntimeError(
            "Phase 3 image manifest contains missing NPZ paths. "
            f"Count={len(missing_paths)}; examples={missing_paths[:5]}"
        )

    if set(phase3_splits) != set(canonical_splits):
        raise RuntimeError(
            "Phase 3 and canonical 2.5D case sets differ."
        )

    split_mismatches = [
        case_key
        for case_key, split in phase3_splits.items()
        if canonical_splits[case_key] != split
    ]

    if split_mismatches:
        raise RuntimeError(
            "Phase 3 and canonical split assignments differ. "
            f"Examples={split_mismatches[:5]}"
        )

    split_counts = {
        split: sum(
            value == split
            for value in phase3_splits.values()
        )
        for split in ["train", "val", "test"]
    }

    expected_counts = {
        "train": 1393,
        "val": 298,
        "test": 301,
    }

    if split_counts != expected_counts:
        raise RuntimeError(
            f"Phase 3 split counts changed: {split_counts}"
        )

    if len(candidates) != 1393:
        raise RuntimeError(
            f"Expected 1393 Train volume candidates; found {len(candidates)}."
        )

    candidates.sort(
        key=lambda row: row["case_key"]
    )

    selected = candidates[0]
    path = Path(selected["volume_path"])
    shape, dtype = read_npz_header(
        path,
        EXPECTED_VOLUME_KEY,
    )

    if shape != EXPECTED_VOLUME_SHAPE:
        raise RuntimeError(
            f"Unexpected selected volume shape: {shape}"
        )

    if dtype != EXPECTED_VOLUME_DTYPE:
        raise RuntimeError(
            f"Unexpected selected volume dtype: {dtype}"
        )

    selected["shape"] = list(shape)
    selected["dtype"] = dtype
    selected["npz_key"] = EXPECTED_VOLUME_KEY
    selected["phase3_manifest_path"] = str(
        PHASE3_IMAGE_MANIFEST
    )
    selected["phase3_manifest_sha256"] = (
        manifest_sha256
    )
    selected["canonical_split_manifest_sha256"] = (
        EXPECTED_CANONICAL_SPLIT_MANIFEST_SHA256
    )
    selected["split_counts"] = split_counts
    selected["case_set_matches_canonical"] = True
    selected["split_assignments_match_canonical"] = True

    return selected


def mps_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def mps_memory_snapshot() -> dict[str, int | None]:
    values: dict[str, int | None] = {
        "current_allocated_bytes": None,
        "driver_allocated_bytes": None,
    }

    if not mps_available():
        return values

    try:
        values["current_allocated_bytes"] = int(
            torch.mps.current_allocated_memory()
        )
    except Exception:
        pass

    try:
        values["driver_allocated_bytes"] = int(
            torch.mps.driver_allocated_memory()
        )
    except Exception:
        pass

    return values


def load_pretrained_model(audit_module):
    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True,
    )

    source_state = audit_module.extract_checkpoint_state(checkpoint)

    model = audit_module.MedicalNetResNet18Classifier(
        num_outputs=EXPECTED_OUTPUTS,
        dropout=0.30,
    )

    target_state = model.backbone.state_dict()

    transferable = {
        key: value
        for key, value in source_state.items()
        if key in target_state
        and tuple(value.shape) == tuple(target_state[key].shape)
    }

    missing = sorted(set(target_state) - set(transferable))

    if missing:
        raise RuntimeError(
            "MedicalNet backbone keys are missing during smoke load: "
            f"{missing}"
        )

    model.backbone.load_state_dict(
        transferable,
        strict=True,
    )

    return model, len(transferable)


def run_preflight() -> dict[str, Any]:
    required = [
        AUDIT_SCRIPT,
        ASSET_MANIFEST,
        WEIGHTS_PATH,
        COMPATIBILITY_AUDIT_SUMMARY,
        PHASE3_IMAGE_MANIFEST,
        CANONICAL_SPLIT_MANIFEST,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise RuntimeError(
            "Missing smoke prerequisites: " + " | ".join(missing)
        )

    if sha256_file(AUDIT_SCRIPT) != EXPECTED_AUDIT_SCRIPT_SHA256:
        raise RuntimeError("MedicalNet audit script SHA256 changed.")

    if sha256_file(WEIGHTS_PATH) != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError("MedicalNet weight SHA256 changed.")

    compatibility = read_json(COMPATIBILITY_AUDIT_SUMMARY)

    if compatibility.get("status") != (
        "PASSED_AWAITING_MEDICALNET_FULL_INPUT_MPS_SMOKE_PREFLIGHT"
    ):
        raise RuntimeError(
            "Matching PASSED MedicalNet compatibility audit not found."
        )

    if compatibility.get("strict_backbone_load") is not True:
        raise RuntimeError("Strict MedicalNet backbone load was not verified.")

    if compatibility.get("loaded_weight_max_abs_diff") != 0.0:
        raise RuntimeError("Loaded MedicalNet weights were not exact.")

    if not mps_available():
        raise RuntimeError("MPS is not available.")

    selected = select_deterministic_train_case()

    summary = {
        "version": "medicalnet_resnet18_full_input_mps_smoke_preflight_v1_2",
        "status": (
            "PASSED_AWAITING_MEDICALNET_FULL_INPUT_MPS_SMOKE_V1_2"
        ),
        "created_utc": utc_now(),
        "medicalnet_weight_sha256": EXPECTED_WEIGHTS_SHA256,
        "strict_backbone_compatibility_passed": True,
        "planned_case_key": selected["case_key"],
        "planned_case_split": selected["split"],
        "planned_volume_path": selected["volume_path"],
        "phase3_image_manifest": selected["phase3_manifest_path"],
        "phase3_image_manifest_sha256": selected["phase3_manifest_sha256"],
        "canonical_split_manifest_sha256": selected["canonical_split_manifest_sha256"],
        "phase3_split_counts": selected["split_counts"],
        "phase3_case_set_matches_canonical": selected["case_set_matches_canonical"],
        "phase3_split_assignments_match_canonical": selected["split_assignments_match_canonical"],
        "planned_input_shape": [1, 1, *EXPECTED_VOLUME_SHAPE],
        "planned_input_dtype": "float32",
        "planned_normalization": (
            "clip[-1200,600] then linear scale to [0,1]"
        ),
        "planned_outputs": EXPECTED_OUTPUTS,
        "planned_device": "mps",
        "planned_objective": (
            "synthetic alternating-label BCE; no project labels"
        ),
        "planned_optimizer_step": True,
        "planned_gradient_clip_norm": GRADIENT_CLIP_NORM,
        "planned_checks": [
            "full input forward",
            "finite logits",
            "all 17 head rows receive gradient",
            "backbone conv1 receives gradient",
            "one optimizer step changes backbone and head weights",
            "MPS memory snapshot",
        ],
        "volume_header_checked": True,
        "volume_array_loaded": False,
        "project_labels_read": False,
        "report_text_read": False,
        "case_level_test_labels_read": False,
        "test_images_read": False,
        "model_forward_run": False,
        "model_backward_run": False,
        "optimizer_step_run": False,
        "model_training_run": False,
        "test_used": False,
        "issues": [],
        "preflight_summary": str(PREFLIGHT_SUMMARY),
    }

    PREFLIGHT_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(PREFLIGHT_SUMMARY, summary)

    return summary


def print_preflight(summary: dict[str, Any]) -> None:
    print("=" * 128)
    print(" Phase 4 — MedicalNet ResNet-18 Full-input MPS Smoke Preflight v1.2.1")
    print("=" * 128)
    print(f"Status                          : {summary['status']}")
    print(f"Weight SHA256                   : {summary['medicalnet_weight_sha256']}")
    print(f"Strict backbone load verified   : {str(summary['strict_backbone_compatibility_passed']).lower()}")
    print(f"Planned Train case              : {summary['planned_case_key']}")
    print(f"Phase 3 manifest SHA256         : {summary['phase3_image_manifest_sha256']}")
    print(f"Phase 3 split counts            : {summary['phase3_split_counts']}")
    print(f"Case set / split parity         : {str(summary['phase3_case_set_matches_canonical']).lower()} / {str(summary['phase3_split_assignments_match_canonical']).lower()}")
    print(f"Planned input shape             : {summary['planned_input_shape']}")
    print(f"Planned device / outputs        : {summary['planned_device']} / {summary['planned_outputs']}")
    print(f"Planned objective               : {summary['planned_objective']}")
    print(f"Volume array loaded             : {str(summary['volume_array_loaded']).lower()}")
    print(f"Project labels / report read    : {str(summary['project_labels_read']).lower()} / {str(summary['report_text_read']).lower()}")
    print(f"Test images / labels read       : {str(summary['test_images_read']).lower()} / {str(summary['case_level_test_labels_read']).lower()}")
    print(f"Forward / backward / step run   : {str(summary['model_forward_run']).lower()} / {str(summary['model_backward_run']).lower()} / {str(summary['optimizer_step_run']).lower()}")
    print(f"Preflight summary               : {summary['preflight_summary']}")
    print("=" * 128)


def run_smoke() -> dict[str, Any]:
    if not PREFLIGHT_SUMMARY.exists():
        raise RuntimeError("Run --preflight-only before --run-smoke.")

    preflight = read_json(PREFLIGHT_SUMMARY)

    if preflight.get("status") != (
        "PASSED_AWAITING_MEDICALNET_FULL_INPUT_MPS_SMOKE_V1_2"
    ):
        raise RuntimeError("Matching PASSED smoke preflight was not found.")

    if not mps_available():
        raise RuntimeError("MPS is not available.")

    if sha256_file(WEIGHTS_PATH) != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError("MedicalNet weight SHA256 changed.")

    selected = select_deterministic_train_case()

    if selected["case_key"] != preflight["planned_case_key"]:
        raise RuntimeError("Planned Train case changed after preflight.")

    if (
        selected["phase3_manifest_sha256"]
        != preflight["phase3_image_manifest_sha256"]
    ):
        raise RuntimeError(
            "Phase 3 image manifest changed after preflight."
        )

    volume_path = Path(selected["volume_path"])

    started_total = time.perf_counter()
    load_started = time.perf_counter()

    with np.load(volume_path, allow_pickle=False) as archive:
        if EXPECTED_VOLUME_KEY not in archive.files:
            raise RuntimeError(
                f"Missing {EXPECTED_VOLUME_KEY} in {volume_path}"
            )

        volume = np.asarray(
            archive[EXPECTED_VOLUME_KEY]
        )

    load_seconds = time.perf_counter() - load_started

    if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
        raise RuntimeError(f"Unexpected volume shape: {volume.shape}")

    if str(volume.dtype) != EXPECTED_VOLUME_DTYPE:
        raise RuntimeError(f"Unexpected volume dtype: {volume.dtype}")

    raw_min = int(volume.min())
    raw_max = int(volume.max())

    normalized = np.clip(
        volume.astype(np.float32, copy=False),
        HU_CLIP_MIN,
        HU_CLIP_MAX,
    )

    normalized = (
        normalized - HU_CLIP_MIN
    ) / (
        HU_CLIP_MAX - HU_CLIP_MIN
    )

    normalized_min = float(normalized.min())
    normalized_max = float(normalized.max())

    if normalized_min < 0.0 or normalized_max > 1.0:
        raise RuntimeError(
            "Normalized volume is outside [0,1]."
        )

    input_cpu = torch.from_numpy(
        np.ascontiguousarray(normalized)
    ).unsqueeze(0).unsqueeze(0)

    if tuple(input_cpu.shape) != (1, 1, *EXPECTED_VOLUME_SHAPE):
        raise RuntimeError(
            f"Unexpected input tensor shape: {tuple(input_cpu.shape)}"
        )

    audit_module = load_module(
        "phase4_medicalnet_audit_module_for_smoke",
        AUDIT_SCRIPT,
    )

    model, loaded_backbone_keys = load_pretrained_model(audit_module)

    if tuple(model.classifier.weight.shape) != (
        EXPECTED_OUTPUTS,
        EXPECTED_FEATURE_DIM,
    ):
        raise RuntimeError("Unexpected classifier head shape.")

    device = torch.device("mps")
    torch.mps.empty_cache()

    memory_before = mps_memory_snapshot()

    model = model.to(device)
    model.train()

    input_mps = input_cpu.to(
        device=device,
        dtype=torch.float32,
    )

    synthetic_target = torch.tensor(
        [[float(index % 2) for index in range(EXPECTED_OUTPUTS)]],
        dtype=torch.float32,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=SMOKE_LEARNING_RATE,
        weight_decay=SMOKE_WEIGHT_DECAY,
    )

    conv1_before = (
        model.backbone.conv1.weight
        .detach()
        .float()
        .cpu()
        .clone()
    )

    head_before = (
        model.classifier.weight
        .detach()
        .float()
        .cpu()
        .clone()
    )

    optimizer.zero_grad(set_to_none=True)

    forward_started = time.perf_counter()
    logits = model(input_mps)
    torch.mps.synchronize()
    forward_seconds = time.perf_counter() - forward_started

    if tuple(logits.shape) != (1, EXPECTED_OUTPUTS):
        raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")

    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits in full-input MPS smoke.")

    loss = F.binary_cross_entropy_with_logits(
        logits,
        synthetic_target,
    )

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite smoke loss.")

    backward_started = time.perf_counter()
    loss.backward()
    torch.mps.synchronize()
    backward_seconds = time.perf_counter() - backward_started

    conv1_gradient_norm = float(
        model.backbone.conv1.weight.grad
        .detach()
        .float()
        .norm()
        .cpu()
        .item()
    )

    head_gradient = (
        model.classifier.weight.grad
        .detach()
        .float()
        .cpu()
    )

    head_row_gradient_norms = (
        head_gradient.norm(dim=1).numpy()
    )

    active_head_rows = int(
        np.sum(head_row_gradient_norms > 0)
    )

    if conv1_gradient_norm <= 0.0:
        raise RuntimeError("Backbone conv1 received no gradient.")

    if active_head_rows != EXPECTED_OUTPUTS:
        raise RuntimeError(
            f"Expected 17 head rows with gradient; found {active_head_rows}."
        )

    preclip_gradient_norm = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP_NORM,
        )
        .detach()
        .float()
        .cpu()
        .item()
    )

    optimizer_started = time.perf_counter()
    optimizer.step()
    torch.mps.synchronize()
    optimizer_seconds = time.perf_counter() - optimizer_started

    conv1_after = (
        model.backbone.conv1.weight
        .detach()
        .float()
        .cpu()
    )

    head_after = (
        model.classifier.weight
        .detach()
        .float()
        .cpu()
    )

    conv1_weight_max_abs_change = float(
        (conv1_after - conv1_before)
        .abs()
        .max()
        .item()
    )

    head_weight_max_abs_change = float(
        (head_after - head_before)
        .abs()
        .max()
        .item()
    )

    if conv1_weight_max_abs_change <= 0.0:
        raise RuntimeError("Backbone weight did not change.")

    if head_weight_max_abs_change <= 0.0:
        raise RuntimeError("Classification head weight did not change.")

    memory_after = mps_memory_snapshot()

    logits_cpu = logits.detach().float().cpu().numpy()
    total_seconds = time.perf_counter() - started_total

    summary = {
        "version": "medicalnet_resnet18_full_input_mps_smoke_v1_2",
        "status": "PASSED",
        "created_utc": utc_now(),
        "case_key": selected["case_key"],
        "case_split": selected["split"],
        "volume_path": selected["volume_path"],
        "phase3_image_manifest": selected["phase3_manifest_path"],
        "phase3_image_manifest_sha256": selected["phase3_manifest_sha256"],
        "canonical_split_manifest_sha256": selected["canonical_split_manifest_sha256"],
        "case_set_matches_canonical": selected["case_set_matches_canonical"],
        "split_assignments_match_canonical": selected["split_assignments_match_canonical"],
        "volume_key": EXPECTED_VOLUME_KEY,
        "raw_volume_shape": list(volume.shape),
        "raw_volume_dtype": str(volume.dtype),
        "raw_hu_min": raw_min,
        "raw_hu_max": raw_max,
        "normalized_input_shape": list(input_cpu.shape),
        "normalized_input_dtype": str(input_cpu.dtype),
        "normalized_input_min": normalized_min,
        "normalized_input_max": normalized_max,
        "hu_clip": [HU_CLIP_MIN, HU_CLIP_MAX],
        "device": "mps",
        "medicalnet_weight_sha256": EXPECTED_WEIGHTS_SHA256,
        "loaded_backbone_tensor_keys": loaded_backbone_keys,
        "strict_pretrained_backbone_load": True,
        "output_shape": list(logits.shape),
        "output_count": EXPECTED_OUTPUTS,
        "logits_min": float(logits_cpu.min()),
        "logits_max": float(logits_cpu.max()),
        "logits_std": float(logits_cpu.std()),
        "loss": float(loss.detach().float().cpu().item()),
        "synthetic_objective_only": True,
        "project_labels_read": False,
        "head_rows_with_nonzero_gradient": active_head_rows,
        "head_row_gradient_norm_min": float(
            head_row_gradient_norms.min()
        ),
        "head_row_gradient_norm_max": float(
            head_row_gradient_norms.max()
        ),
        "backbone_conv1_gradient_norm": conv1_gradient_norm,
        "preclip_total_gradient_norm": preclip_gradient_norm,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "backbone_conv1_weight_max_abs_change": (
            conv1_weight_max_abs_change
        ),
        "classification_head_weight_max_abs_change": (
            head_weight_max_abs_change
        ),
        "optimizer": "AdamW",
        "learning_rate": SMOKE_LEARNING_RATE,
        "weight_decay": SMOKE_WEIGHT_DECAY,
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "optimizer_step_seconds": optimizer_seconds,
        "total_seconds": total_seconds,
        "mps_memory_before": memory_before,
        "mps_memory_after": memory_after,
        "report_text_read": False,
        "test_images_read": False,
        "case_level_test_labels_read": False,
        "test_used": False,
        "full_input_forward_run": True,
        "full_input_backward_run": True,
        "optimizer_step_run": True,
        "production_training_run": False,
        "model_parameters_persisted": False,
        "next_action": (
            "BUILD_CORRECTED_3D_SCRATCH_VS_MEDICALNET_PAIRED_PROTOCOL"
        ),
        "smoke_summary": str(SMOKE_SUMMARY),
    }

    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(SMOKE_SUMMARY, summary)

    del (
        model,
        optimizer,
        input_mps,
        logits,
        loss,
        synthetic_target,
    )

    torch.mps.synchronize()
    torch.mps.empty_cache()

    return summary


def print_smoke(summary: dict[str, Any]) -> None:
    print("=" * 128)
    print(" Phase 4 — MedicalNet ResNet-18 Full-input MPS Smoke Summary v1.2.1")
    print("=" * 128)
    print(f"Status                          : {summary['status']}")
    print(f"Train case                      : {summary['case_key']}")
    print(f"Raw volume shape / dtype        : {summary['raw_volume_shape']} / {summary['raw_volume_dtype']}")
    print(f"Raw HU min / max                : {summary['raw_hu_min']} / {summary['raw_hu_max']}")
    print(f"Normalized input shape          : {summary['normalized_input_shape']}")
    print(f"Normalized input min / max      : {summary['normalized_input_min']} / {summary['normalized_input_max']}")
    print(f"Loaded backbone tensor keys     : {summary['loaded_backbone_tensor_keys']}")
    print(f"Output shape                    : {summary['output_shape']}")
    print(f"Logits std / range              : {summary['logits_std']} / {summary['logits_max'] - summary['logits_min']}")
    print(f"Smoke loss                      : {summary['loss']}")
    print(f"Head rows with gradient         : {summary['head_rows_with_nonzero_gradient']}")
    print(f"Backbone conv1 gradient norm    : {summary['backbone_conv1_gradient_norm']}")
    print(f"Preclip total gradient norm     : {summary['preclip_total_gradient_norm']}")
    print(f"Backbone/head weight change     : {summary['backbone_conv1_weight_max_abs_change']} / {summary['classification_head_weight_max_abs_change']}")
    print(f"Load / forward seconds          : {summary['load_seconds']:.3f} / {summary['forward_seconds']:.3f}")
    print(f"Backward / step seconds         : {summary['backward_seconds']:.3f} / {summary['optimizer_step_seconds']:.3f}")
    print(f"Project labels read             : {str(summary['project_labels_read']).lower()}")
    print(f"Reports / Test images / labels  : {str(summary['report_text_read']).lower()} / {str(summary['test_images_read']).lower()} / {str(summary['case_level_test_labels_read']).lower()}")
    print(f"Model parameters persisted      : {str(summary['model_parameters_persisted']).lower()}")
    print(f"Smoke summary                   : {summary['smoke_summary']}")
    print(f"Next action                     : {summary['next_action']}")
    print("=" * 128)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight and full-input MPS smoke test for "
            "MedicalNet ResNet-18 with a new 17-output head."
        )
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--preflight-only",
        action="store_true",
    )

    mode.add_argument(
        "--run-smoke",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.preflight_only:
        summary = run_preflight()
        print_preflight(summary)
        return

    summary = run_smoke()
    print_smoke(summary)


if __name__ == "__main__":
    main()
