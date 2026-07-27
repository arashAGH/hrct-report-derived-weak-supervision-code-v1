#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import stat
import tempfile
import zipfile

import numpy as np


ROOT = project_root()
PHASE3 = ROOT / "phaze3"
PHASE4 = ROOT / "phaze4"

MODELING_ROOT = (
    PHASE4
    / "05_modeling_17active_v2"
)

POLICY_POINTER = (
    MODELING_ROOT
    / "01_training_policy"
    / "releases"
    / "CURRENT_CANONICAL_17_ACTIVE_TRAINING_POLICY.json"
)

CORRECTED_25D_POINTER = (
    MODELING_ROOT
    / "07_releases"
    / "CURRENT_CANONICAL_CORRECTED_25D_HU_ONLY_17ACTIVE.json"
)

PHASE3_IMAGE_MANIFEST = (
    PHASE3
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

MEDICALNET_ASSET_ROOT = (
    MODELING_ROOT
    / "09_modeling_3d"
    / "00_medicalnet_assets"
    / "medicalnet_resnet18_23dataset_v1"
)

MEDICALNET_ASSET_MANIFEST = (
    MEDICALNET_ASSET_ROOT
    / "ASSET_MANIFEST.json"
)

MEDICALNET_WEIGHTS = (
    MEDICALNET_ASSET_ROOT
    / "weights"
    / "resnet_18_23dataset.pth"
)

MEDICALNET_COMPATIBILITY_SUMMARY = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_compatibility_audit_v1"
    / "medicalnet_resnet18_compatibility_audit_summary_v1.json"
)

MEDICALNET_FULL_INPUT_SMOKE_SUMMARY = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_full_input_mps_smoke_v1_2"
    / "medicalnet_resnet18_full_input_mps_smoke_summary_v1_2.json"
)

MEDICALNET_AUDIT_SCRIPT = (
    MODELING_ROOT
    / "scripts"
    / "phase4_medicalnet_resnet18_assets_and_compatibility_audit_v1.py"
)

MEDICALNET_SMOKE_SCRIPT = (
    MODELING_ROOT
    / "scripts"
    / "phase4_medicalnet_resnet18_full_input_mps_smoke_v1_2.py"
)

PROTOCOL_PARENT = (
    MODELING_ROOT
    / "09_modeling_3d"
    / "01_protocols"
)

RELEASES_ROOT = (
    PROTOCOL_PARENT
    / "releases"
)

RELEASE_ROOT = (
    RELEASES_ROOT
    / "corrected_3d_scratch_vs_medicalnet_17active_v1_canonical"
)

CURRENT_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_CORRECTED_3D_SCRATCH_VS_MEDICALNET_17ACTIVE_PROTOCOL.json"
)

PREFLIGHT_ROOT = (
    MODELING_ROOT
    / "04_tests"
    / "corrected_3d_scratch_vs_medicalnet_protocol_builder_preflight_v1"
)

PREFLIGHT_SUMMARY = (
    PREFLIGHT_ROOT
    / "corrected_3d_scratch_vs_medicalnet_protocol_builder_preflight_summary_v1.json"
)

PREFLIGHT_HASHES = (
    PREFLIGHT_ROOT
    / "corrected_3d_scratch_vs_medicalnet_protocol_builder_preflight_hashes_v1.csv"
)

EXPECTED_POLICY_LOCK_SHA256 = (
    "c043aba221024935e4a5a870ad08ce0cb93cc319c70f1c7b7487e02e15719a4d"
)

EXPECTED_CORRECTED_25D_LOCK_SHA256 = (
    "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
)

EXPECTED_PHASE3_IMAGE_MANIFEST_SHA256 = (
    "d6e5edd9c3c59c3cef515374124dd41bb326d2fc7fc89bca06229d86f088de9c"
)

EXPECTED_CANONICAL_SPLIT_MANIFEST_SHA256 = (
    "b5fc879b2abdb85720ab33a61842e0b2db24de67e3607c258bb35314a8b65480"
)

EXPECTED_MEDICALNET_WEIGHTS_SHA256 = (
    "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"
)

EXPECTED_MEDICALNET_AUDIT_SCRIPT_SHA256 = (
    "03fafb8f0dbdb1d63fc96509e95f3c31afca4779c28430b60b5ef49f6ad6b1ce"
)

EXPECTED_MEDICALNET_SMOKE_SCRIPT_SHA256 = (
    "3347c2867b91abbf854b8962bf73c039092680f31ea3970df6c81f48666a9b9d"
)

EXPECTED_SPLIT_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_TOTAL_CASES = sum(
    EXPECTED_SPLIT_COUNTS.values()
)

EXPECTED_VOLUME_SHAPE = (
    64,
    256,
    256,
)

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

EXCLUDED_SCHEMA_LABELS = [
    "traction_bronchiectasis",
    "tree_in_bud",
]

RANDOM_SEED = 42017
MAXIMUM_EPOCHS = 12
EARLY_STOPPING_PATIENCE = 4
BATCH_SIZE_CASES = 1
GRADIENT_ACCUMULATION_STEPS = 8
EFFECTIVE_BATCH_SIZE = (
    BATCH_SIZE_CASES
    * GRADIENT_ACCUMULATION_STEPS
)

LEARNING_RATE = 1.0e-4
MINIMUM_LEARNING_RATE = 1.0e-6
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP_NORM = 5.0
DROPOUT = 0.30

HU_LOW = -1000.0
HU_HIGH = 400.0

PRETRAINED_PROMOTION_MINIMUM_DELTA = 0.005
PRIMARY_SAFETY_MINIMUM_DELTA = -0.010


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file_object:
        for chunk in iter(
            lambda: file_object.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def atomic_write_text(
    path: Path,
    text: str,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )
        temporary_file.write(text)

    os.replace(
        temporary_path,
        path,
    )


def atomic_write_json(
    path: Path,
    value: Any,
) -> None:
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


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fields: list[str],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )

        writer = csv.DictWriter(
            temporary_file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(
        temporary_path,
        path,
    )


def verify_canonical_pointer(
    pointer_path: Path,
    expected_lock_sha256: str,
) -> dict[str, Any]:
    pointer = read_json(
        pointer_path
    )

    if pointer.get("status") != "CANONICAL":
        raise RuntimeError(
            f"Pointer is not CANONICAL: {pointer_path}"
        )

    lock_manifest_value = pointer.get(
        "lock_manifest"
    )

    if not lock_manifest_value:
        raise RuntimeError(
            f"Pointer has no lock_manifest: {pointer_path}"
        )

    lock_manifest = Path(
        lock_manifest_value
    )

    if not lock_manifest.exists():
        raise FileNotFoundError(
            lock_manifest
        )

    actual_sha256 = sha256_file(
        lock_manifest
    )

    if actual_sha256 != pointer.get(
        "lock_manifest_sha256"
    ):
        raise RuntimeError(
            f"Pointer lock mismatch: {pointer_path}"
        )

    if actual_sha256 != expected_lock_sha256:
        raise RuntimeError(
            "Unexpected canonical lock. "
            f"Expected={expected_lock_sha256}; "
            f"actual={actual_sha256}"
        )

    return pointer


def find_column(
    fields: list[str],
    candidates: list[str],
) -> str:
    for candidate in candidates:
        if candidate in fields:
            return candidate

    raise RuntimeError(
        "Required manifest column was not found. "
        f"Candidates={candidates}; fields={fields}"
    )


def read_phase3_inventory() -> tuple[
    list[dict[str, str]],
    dict[str, int],
    str,
]:
    actual_manifest_sha256 = sha256_file(
        PHASE3_IMAGE_MANIFEST
    )

    if (
        actual_manifest_sha256
        != EXPECTED_PHASE3_IMAGE_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "Phase 3 image manifest SHA256 changed."
        )

    with PHASE3_IMAGE_MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        rows = list(
            csv.DictReader(
                file_object
            )
        )

    if len(rows) != EXPECTED_TOTAL_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_CASES} Phase 3 rows; "
            f"found {len(rows)}."
        )

    fields = list(
        rows[0].keys()
    )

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
        column
        for column in [
            "npz_path_hu_v2",
            "hu_v2_npz_path",
            "npz_path",
            "volume_path",
            "image_volume_path",
            "hu_volume_path",
        ]
        if column in fields
    ]

    if not path_candidates:
        path_candidates = [
            column
            for column in fields
            if (
                "path" in column.lower()
                and (
                    "npz" in column.lower()
                    or "volume" in column.lower()
                    or "hu" in column.lower()
                )
            )
        ]

    if not path_candidates:
        raise RuntimeError(
            "No HU NPZ path column found in Phase 3 manifest."
        )

    output: list[dict[str, str]] = []
    split_counts = {
        key: 0
        for key in EXPECTED_SPLIT_COUNTS
    }
    seen_cases: set[str] = set()

    for row in rows:
        case_key = str(
            row.get(
                case_column,
                "",
            )
        ).strip()

        split = str(
            row.get(
                split_column,
                "",
            )
        ).strip().lower()

        if not case_key.startswith(
            "CASE_"
        ):
            raise RuntimeError(
                f"Invalid case key: {case_key}"
            )

        if case_key in seen_cases:
            raise RuntimeError(
                f"Duplicate case key: {case_key}"
            )

        if split not in EXPECTED_SPLIT_COUNTS:
            raise RuntimeError(
                f"Unexpected split for {case_key}: {split}"
            )

        existing_paths = []

        for column in path_candidates:
            value = str(
                row.get(
                    column,
                    "",
                )
            ).strip()

            if not value:
                continue

            path = Path(value)

            if (
                path.exists()
                and path.suffix.lower()
                == ".npz"
            ):
                existing_paths.append(
                    path
                )

        unique_paths = sorted(
            {
                str(path): path
                for path in existing_paths
            }.values(),
            key=str,
        )

        if len(unique_paths) != 1:
            raise RuntimeError(
                "Expected exactly one existing HU NPZ path "
                f"for {case_key}; found={unique_paths}"
            )

        volume_path = unique_paths[0]

        seen_cases.add(
            case_key
        )
        split_counts[
            split
        ] += 1

        output.append(
            {
                "case_key": case_key,
                "split": split,
                "hu_npz_path": str(
                    volume_path
                ),
                "npz_key": EXPECTED_VOLUME_KEY,
                "depth": str(
                    EXPECTED_VOLUME_SHAPE[0]
                ),
                "height": str(
                    EXPECTED_VOLUME_SHAPE[1]
                ),
                "width": str(
                    EXPECTED_VOLUME_SHAPE[2]
                ),
                "dtype": EXPECTED_VOLUME_DTYPE,
            }
        )

    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(
            "Phase 3 split counts changed. "
            f"Expected={EXPECTED_SPLIT_COUNTS}; "
            f"actual={split_counts}"
        )

    return (
        output,
        split_counts,
        actual_manifest_sha256,
    )


def read_canonical_split_map() -> dict[str, str]:
    actual_sha256 = sha256_file(
        CANONICAL_SPLIT_MANIFEST
    )

    if (
        actual_sha256
        != EXPECTED_CANONICAL_SPLIT_MANIFEST_SHA256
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

            record = json.loads(
                line
            )

            case_key = str(
                record.get(
                    "case_key",
                    "",
                )
            ).strip()

            split = str(
                record.get(
                    "split",
                    "",
                )
            ).strip().lower()

            if case_key in output:
                raise RuntimeError(
                    f"Duplicate canonical split case: {case_key}"
                )

            if split not in EXPECTED_SPLIT_COUNTS:
                raise RuntimeError(
                    f"Invalid canonical split at line {line_number}: {split}"
                )

            output[
                case_key
            ] = split

    if len(output) != EXPECTED_TOTAL_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL_CASES} canonical split rows; "
            f"found {len(output)}."
        )

    return output


def verify_inventory_split_parity(
    inventory: list[dict[str, str]],
    canonical_splits: dict[str, str],
) -> None:
    inventory_map = {
        row["case_key"]: row["split"]
        for row in inventory
    }

    if set(inventory_map) != set(
        canonical_splits
    ):
        raise RuntimeError(
            "Phase 3 and canonical case sets differ."
        )

    mismatches = [
        case_key
        for case_key, split in inventory_map.items()
        if canonical_splits[
            case_key
        ] != split
    ]

    if mismatches:
        raise RuntimeError(
            "Phase 3 and canonical split assignments differ. "
            f"Examples={mismatches[:5]}"
        )


def read_npz_header(
    path: Path,
    key: str,
) -> tuple[tuple[int, ...], str]:
    member = key + ".npy"

    with zipfile.ZipFile(
        path,
        "r",
    ) as archive:
        if member not in archive.namelist():
            raise RuntimeError(
                f"Missing NPZ key {key}: {path}"
            )

        with archive.open(
            member,
            "r",
        ) as stream:
            version = np.lib.format.read_magic(
                stream
            )

            if version == (
                1,
                0,
            ):
                shape, _, dtype = (
                    np.lib.format
                    .read_array_header_1_0(
                        stream
                    )
                )

            elif version in {
                (2, 0),
                (3, 0),
            }:
                shape, _, dtype = (
                    np.lib.format
                    .read_array_header_2_0(
                        stream
                    )
                )

            else:
                raise RuntimeError(
                    f"Unsupported NPY version {version}: {path}"
                )

    return (
        tuple(
            int(value)
            for value in shape
        ),
        str(
            np.dtype(
                dtype
            )
        ),
    )


def verify_inventory_headers(
    inventory: list[dict[str, str]],
) -> dict[str, int]:
    shape_counts: dict[str, int] = {}

    for index, row in enumerate(
        inventory,
        start=1,
    ):
        path = Path(
            row["hu_npz_path"]
        )

        shape, dtype = read_npz_header(
            path,
            EXPECTED_VOLUME_KEY,
        )

        if shape != EXPECTED_VOLUME_SHAPE:
            raise RuntimeError(
                f"Unexpected volume shape for {row['case_key']}: {shape}"
            )

        if dtype != EXPECTED_VOLUME_DTYPE:
            raise RuntimeError(
                f"Unexpected volume dtype for {row['case_key']}: {dtype}"
            )

        shape_key = "x".join(
            str(value)
            for value in shape
        )

        shape_counts[
            shape_key
        ] = shape_counts.get(
            shape_key,
            0,
        ) + 1

        if (
            index % 250 == 0
            or index == len(
                inventory
            )
        ):
            print(
                "  volume-header audit: "
                f"{index}/{len(inventory)}"
            )

    return shape_counts


def verify_medicalnet_dependencies() -> dict[str, Any]:
    if sha256_file(
        MEDICALNET_WEIGHTS
    ) != EXPECTED_MEDICALNET_WEIGHTS_SHA256:
        raise RuntimeError(
            "MedicalNet weight SHA256 changed."
        )

    if sha256_file(
        MEDICALNET_AUDIT_SCRIPT
    ) != EXPECTED_MEDICALNET_AUDIT_SCRIPT_SHA256:
        raise RuntimeError(
            "MedicalNet audit script SHA256 changed."
        )

    if sha256_file(
        MEDICALNET_SMOKE_SCRIPT
    ) != EXPECTED_MEDICALNET_SMOKE_SCRIPT_SHA256:
        raise RuntimeError(
            "MedicalNet smoke script SHA256 changed."
        )

    asset_manifest = read_json(
        MEDICALNET_ASSET_MANIFEST
    )

    if asset_manifest.get(
        "status"
    ) != "ASSETS_READY":
        raise RuntimeError(
            "MedicalNet asset manifest is not ASSETS_READY."
        )

    if asset_manifest.get(
        "weight_sha256"
    ) != EXPECTED_MEDICALNET_WEIGHTS_SHA256:
        raise RuntimeError(
            "MedicalNet asset manifest weight hash mismatch."
        )

    compatibility = read_json(
        MEDICALNET_COMPATIBILITY_SUMMARY
    )

    if compatibility.get(
        "status"
    ) != (
        "PASSED_AWAITING_MEDICALNET_FULL_INPUT_MPS_SMOKE_PREFLIGHT"
    ):
        raise RuntimeError(
            "MedicalNet compatibility audit status changed."
        )

    required_compatibility = {
        "strict_backbone_load": True,
        "loaded_weight_max_abs_diff": 0.0,
        "model_depth": 18,
        "shortcut_type": "A",
        "input_channels": 1,
        "feature_dim": 512,
        "new_classification_outputs": 17,
        "all_model_parameters_trainable": True,
        "loaded_backbone_tensor_keys": 102,
    }

    for key, expected in required_compatibility.items():
        if compatibility.get(
            key
        ) != expected:
            raise RuntimeError(
                "MedicalNet compatibility field changed: "
                f"{key}={compatibility.get(key)}"
            )

    smoke = read_json(
        MEDICALNET_FULL_INPUT_SMOKE_SUMMARY
    )

    if smoke.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "MedicalNet full-input MPS smoke is not PASSED."
        )

    required_smoke = {
        "raw_volume_shape": list(
            EXPECTED_VOLUME_SHAPE
        ),
        "raw_volume_dtype": EXPECTED_VOLUME_DTYPE,
        "normalized_input_shape": [
            1,
            1,
            *EXPECTED_VOLUME_SHAPE,
        ],
        "device": "mps",
        "loaded_backbone_tensor_keys": 102,
        "strict_pretrained_backbone_load": True,
        "output_shape": [
            1,
            17,
        ],
        "head_rows_with_nonzero_gradient": 17,
        "project_labels_read": False,
        "report_text_read": False,
        "test_images_read": False,
        "case_level_test_labels_read": False,
        "test_used": False,
        "full_input_forward_run": True,
        "full_input_backward_run": True,
        "optimizer_step_run": True,
        "production_training_run": False,
        "model_parameters_persisted": False,
    }

    for key, expected in required_smoke.items():
        if smoke.get(
            key
        ) != expected:
            raise RuntimeError(
                "MedicalNet smoke field changed: "
                f"{key}={smoke.get(key)}"
            )

    if float(
        smoke.get(
            "backbone_conv1_gradient_norm",
            0.0,
        )
    ) <= 0.0:
        raise RuntimeError(
            "MedicalNet smoke backbone gradient is not positive."
        )

    if float(
        smoke.get(
            "backbone_conv1_weight_max_abs_change",
            0.0,
        )
    ) <= 0.0:
        raise RuntimeError(
            "MedicalNet smoke backbone weight did not change."
        )

    if float(
        smoke.get(
            "classification_head_weight_max_abs_change",
            0.0,
        )
    ) <= 0.0:
        raise RuntimeError(
            "MedicalNet smoke head weight did not change."
        )

    return {
        "asset_manifest_sha256": sha256_file(
            MEDICALNET_ASSET_MANIFEST
        ),
        "compatibility_summary_sha256": sha256_file(
            MEDICALNET_COMPATIBILITY_SUMMARY
        ),
        "full_input_smoke_summary_sha256": sha256_file(
            MEDICALNET_FULL_INPUT_SMOKE_SUMMARY
        ),
        "weights_sha256": EXPECTED_MEDICALNET_WEIGHTS_SHA256,
        "loaded_backbone_tensor_keys": 102,
        "smoke_forward_seconds": smoke.get(
            "forward_seconds"
        ),
        "smoke_backward_seconds": smoke.get(
            "backward_seconds"
        ),
        "maxpool3d_mps_fallback_observed": True,
    }


def generate_train_case_order(
    train_case_keys: list[str],
) -> list[dict[str, Any]]:
    if len(train_case_keys) != EXPECTED_SPLIT_COUNTS[
        "train"
    ]:
        raise RuntimeError(
            "Unexpected Train case-key count."
        )

    base = sorted(
        train_case_keys
    )

    rows: list[dict[str, Any]] = []

    for epoch in range(
        1,
        MAXIMUM_EPOCHS + 1,
    ):
        rng = random.Random(
            RANDOM_SEED
            + epoch
        )

        epoch_order = list(
            base
        )

        rng.shuffle(
            epoch_order
        )

        for order_index, case_key in enumerate(
            epoch_order
        ):
            rows.append(
                {
                    "epoch": epoch,
                    "order_index": order_index,
                    "case_key": case_key,
                    "effective_batch_index": (
                        order_index
                        // EFFECTIVE_BATCH_SIZE
                    ),
                    "microbatch_index_within_effective_batch": (
                        order_index
                        % EFFECTIVE_BATCH_SIZE
                    ),
                }
            )

    expected_rows = (
        EXPECTED_SPLIT_COUNTS[
            "train"
        ]
        * MAXIMUM_EPOCHS
    )

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Unexpected train case-order rows: {len(rows)}"
        )

    return rows


def target_contract_rows() -> list[dict[str, Any]]:
    rows = []

    for index, target in enumerate(
        TARGET_ORDER
    ):
        if target in MASKED_BCE_TARGETS:
            loss_mode = "masked_bce"

        elif target in NNPU_TARGETS:
            loss_mode = "nnpu"

        else:
            raise RuntimeError(
                f"Target does not have an active loss: {target}"
            )

        rows.append(
            {
                "target_index": index,
                "target": target,
                "loss_mode": loss_mode,
                "direct_gradient_required": True,
                "primary_target": (
                    target
                    in PRIMARY_TARGETS
                ),
                "checkpoint_target": (
                    target
                    in CHECKPOINT_TARGETS
                ),
                "validation_threshold_eligible": (
                    target
                    in CHECKPOINT_TARGETS
                ),
                "not_mentioned_treated_as_negative": False,
                "test_used_for_model_selection": False,
            }
        )

    if sum(
        row["loss_mode"] == "masked_bce"
        for row in rows
    ) != 10:
        raise RuntimeError(
            "Expected 10 masked-BCE targets."
        )

    if sum(
        row["loss_mode"] == "nnpu"
        for row in rows
    ) != 7:
        raise RuntimeError(
            "Expected 7 nnPU targets."
        )

    return rows


def build_protocol_document(
    split_counts: dict[str, int],
    dependency_hashes: dict[str, Any],
) -> dict[str, Any]:
    return {
        "version": (
            "corrected_3d_scratch_vs_medicalnet_17active_protocol_v1"
        ),
        "status": "CANONICAL_PROTOCOL_CONTRACT",
        "created_utc": utc_now(),
        "scientific_question": (
            "Does MedicalNet 23-dataset pretraining improve a "
            "MedicalNet-compatible 3D ResNet-18 on the locked "
            "17-active HRCT weak-supervision task compared with "
            "the identical architecture trained from scratch?"
        ),
        "data": {
            "train_cases": split_counts[
                "train"
            ],
            "validation_cases": split_counts[
                "val"
            ],
            "test_cases_in_source_split": split_counts[
                "test"
            ],
            "test_cases_used_for_training_or_model_selection": 0,
            "input_representation": "native_3d_hu_volume",
            "source_tensor_shape": list(
                EXPECTED_VOLUME_SHAPE
            ),
            "model_tensor_shape": [
                "B",
                1,
                *EXPECTED_VOLUME_SHAPE,
            ],
            "source_dtype": EXPECTED_VOLUME_DTYPE,
            "npz_key": EXPECTED_VOLUME_KEY,
            "hu_clip": [
                HU_LOW,
                HU_HIGH,
            ],
            "hu_scale": "[0,1]",
            "normalization_formula": (
                "(clip(HU,-1000,400)+1000)/1400"
            ),
            "normalization_alignment": (
                "Same HU clipping and linear scaling as the "
                "locked corrected 2.5D HU-only pipeline."
            ),
            "spatial_augmentation": "none",
            "intensity_augmentation": "none",
            "report_text_input": False,
            "demographic_input": False,
            "lung_mask_input": False,
        },
        "shared_architecture": {
            "family": (
                "MedicalNet-compatible 3D ResNet-18"
            ),
            "shortcut_type": "A",
            "input_channels": 1,
            "stage_blocks": [
                2,
                2,
                2,
                2,
            ],
            "feature_dimension": 512,
            "pooling": (
                "AdaptiveAvgPool3d(1)"
            ),
            "dropout": DROPOUT,
            "classification_head": (
                "Linear(512,17)"
            ),
            "outputs": 17,
            "all_layers_trainable": True,
            "maxpool3d_mps_fallback": (
                "Allowed and logged; architecture is not altered."
            ),
        },
        "paired_arms": {
            "arm_A_scratch": {
                "architecture": (
                    "identical shared 3D ResNet-18"
                ),
                "backbone_initialization": (
                    "random Kaiming initialization"
                ),
                "classification_head_initialization": (
                    "shared deterministic random initialization"
                ),
                "medicalnet_weights_loaded": False,
            },
            "arm_B_medicalnet": {
                "architecture": (
                    "identical shared 3D ResNet-18"
                ),
                "backbone_initialization": (
                    "MedicalNet resnet_18_23dataset.pth"
                ),
                "medicalnet_weight_sha256": (
                    EXPECTED_MEDICALNET_WEIGHTS_SHA256
                ),
                "strict_loaded_backbone_tensor_keys": 102,
                "classification_head_initialization": (
                    "same deterministic random initialization as Arm A"
                ),
                "medicalnet_weights_loaded": True,
            },
        },
        "paired_controls": {
            "same_target_order": True,
            "same_classification_head_initialization": True,
            "same_case_order": True,
            "same_optimizer": True,
            "same_learning_rate_schedule": True,
            "same_loss_policy": True,
            "same_epoch_budget": True,
            "same_early_stopping": True,
            "same_validation_threshold_search": True,
            "same_checkpoint_metric": True,
            "same_random_seed": RANDOM_SEED,
            "only_planned_difference": (
                "backbone initialization"
            ),
        },
        "training": {
            "case_batch_size": BATCH_SIZE_CASES,
            "gradient_accumulation_steps": (
                GRADIENT_ACCUMULATION_STEPS
            ),
            "effective_case_batch_size": (
                EFFECTIVE_BATCH_SIZE
            ),
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "learning_rate_schedule": (
                "one-epoch linear warmup followed by cosine decay"
            ),
            "minimum_learning_rate": (
                MINIMUM_LEARNING_RATE
            ),
            "maximum_epochs": MAXIMUM_EPOCHS,
            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),
            "gradient_clip_norm": (
                GRADIENT_CLIP_NORM
            ),
            "num_workers": 0,
            "automatic_mixed_precision": False,
            "resume_supported": True,
            "checkpoint_each_epoch": True,
            "nnpu_computed_on_effective_batch": True,
        },
        "loss_policy": {
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_active_targets": 0,
            "not_mentioned_treated_as_negative": False,
            "nnpu_prior_scenario": "central",
            "target_order": TARGET_ORDER,
        },
        "checkpoint_selection": {
            "primary_metric": (
                "validation_macro_balanced_accuracy_4_targets"
            ),
            "checkpoint_targets": CHECKPOINT_TARGETS,
            "tie_break_1": (
                "validation_primary_mean_balanced_accuracy"
            ),
            "tie_break_2": (
                "validation_macro_auroc_4_targets"
            ),
            "validation_thresholds_selected_each_epoch": True,
            "test_used": False,
        },
        "arm_selection_rule": {
            "preferred_candidate": "arm_B_medicalnet",
            "promote_medicalnet_when": {
                "macro_bacc4_delta_B_minus_A_minimum": (
                    PRETRAINED_PROMOTION_MINIMUM_DELTA
                ),
                "ggo_bacc_delta_B_minus_A_minimum": (
                    PRIMARY_SAFETY_MINIMUM_DELTA
                ),
                "reticulation_bacc_delta_B_minus_A_minimum": (
                    PRIMARY_SAFETY_MINIMUM_DELTA
                ),
            },
            "otherwise": "RETAIN_3D_SCRATCH",
            "selection_source": "validation_only",
            "test_used": False,
        },
        "schema": {
            "schema_labels": 19,
            "active_outputs": 17,
            "excluded_labels": EXCLUDED_SCHEMA_LABELS,
        },
        "final_comparison_contract": {
            "corrected_25d_model": (
                "locked corrected 2.5D HU-only 17-active model"
            ),
            "corrected_3d_model": (
                "selected and locked winner of scratch versus MedicalNet"
            ),
            "same_case_split": True,
            "same_target_order": True,
            "same_hu_window": True,
            "same_17_active_loss_policy": True,
            "paired_test_comparison_only_after_3d_model_lock": True,
        },
        "dependencies": {
            **dependency_hashes,
            "policy_pointer": str(
                POLICY_POINTER
            ),
            "corrected_25d_pointer": str(
                CORRECTED_25D_POINTER
            ),
            "phase3_image_manifest": str(
                PHASE3_IMAGE_MANIFEST
            ),
            "canonical_split_manifest": str(
                CANONICAL_SPLIT_MANIFEST
            ),
            "medicalnet_weights": str(
                MEDICALNET_WEIGHTS
            ),
        },
        "restrictions": {
            "do_not_read_case_level_test_labels_during_training": True,
            "do_not_run_test_inference_before_3d_model_lock": True,
            "do_not_search_thresholds_on_test": True,
            "do_not_change_architecture_between_arms": True,
            "do_not_freeze_medicalnet_backbone": True,
            "do_not_treat_unlabeled_as_negative": True,
            "do_not_call_arm_A_medicalnet": True,
        },
    }


def dependency_hashes(
    policy_pointer: dict[str, Any],
    corrected_25d_pointer: dict[str, Any],
    medicalnet_hashes: dict[str, Any],
    phase3_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "canonical_training_policy_lock_sha256": (
            EXPECTED_POLICY_LOCK_SHA256
        ),
        "canonical_corrected_25d_lock_sha256": (
            EXPECTED_CORRECTED_25D_LOCK_SHA256
        ),
        "phase3_image_manifest_sha256": (
            phase3_manifest_sha256
        ),
        "canonical_split_manifest_sha256": (
            EXPECTED_CANONICAL_SPLIT_MANIFEST_SHA256
        ),
        "medicalnet_weights_sha256": (
            EXPECTED_MEDICALNET_WEIGHTS_SHA256
        ),
        "medicalnet_asset_manifest_sha256": (
            medicalnet_hashes[
                "asset_manifest_sha256"
            ]
        ),
        "medicalnet_compatibility_summary_sha256": (
            medicalnet_hashes[
                "compatibility_summary_sha256"
            ]
        ),
        "medicalnet_full_input_smoke_summary_sha256": (
            medicalnet_hashes[
                "full_input_smoke_summary_sha256"
            ]
        ),
        "policy_release_root": policy_pointer.get(
            "release_root"
        ),
        "corrected_25d_release_root": corrected_25d_pointer.get(
            "release_root"
        ),
    }


def build_preflight() -> dict[str, Any]:
    required_paths = [
        POLICY_POINTER,
        CORRECTED_25D_POINTER,
        PHASE3_IMAGE_MANIFEST,
        CANONICAL_SPLIT_MANIFEST,
        MEDICALNET_ASSET_MANIFEST,
        MEDICALNET_WEIGHTS,
        MEDICALNET_COMPATIBILITY_SUMMARY,
        MEDICALNET_FULL_INPUT_SMOKE_SUMMARY,
        MEDICALNET_AUDIT_SCRIPT,
        MEDICALNET_SMOKE_SCRIPT,
    ]

    missing = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]

    if missing:
        raise RuntimeError(
            "Missing paired-3D protocol prerequisites: "
            + " | ".join(
                missing
            )
        )

    policy_pointer = verify_canonical_pointer(
        POLICY_POINTER,
        EXPECTED_POLICY_LOCK_SHA256,
    )

    corrected_25d_pointer = verify_canonical_pointer(
        CORRECTED_25D_POINTER,
        EXPECTED_CORRECTED_25D_LOCK_SHA256,
    )

    inventory, split_counts, phase3_sha256 = (
        read_phase3_inventory()
    )

    canonical_splits = read_canonical_split_map()

    verify_inventory_split_parity(
        inventory,
        canonical_splits,
    )

    shape_counts = verify_inventory_headers(
        inventory
    )

    medicalnet_hashes = (
        verify_medicalnet_dependencies()
    )

    dependencies = dependency_hashes(
        policy_pointer,
        corrected_25d_pointer,
        medicalnet_hashes,
        phase3_sha256,
    )

    train_rows = [
        row
        for row in inventory
        if row["split"] == "train"
    ]

    val_rows = [
        row
        for row in inventory
        if row["split"] == "val"
    ]

    train_case_order = generate_train_case_order(
        [
            row["case_key"]
            for row in train_rows
        ]
    )

    target_rows = target_contract_rows()

    summary = {
        "version": (
            "corrected_3d_scratch_vs_medicalnet_protocol_builder_preflight_v1"
        ),
        "status": (
            "PASSED_AWAITING_CORRECTED_3D_SCRATCH_VS_MEDICALNET_PROTOCOL_BUILD"
        ),
        "created_utc": utc_now(),
        "split_counts": split_counts,
        "phase3_case_set_matches_canonical": True,
        "phase3_split_assignments_match_canonical": True,
        "volume_header_cases_verified": len(
            inventory
        ),
        "volume_shape_counts": shape_counts,
        "volume_dtype": EXPECTED_VOLUME_DTYPE,
        "volume_key": EXPECTED_VOLUME_KEY,
        "paired_arms": [
            "arm_A_scratch",
            "arm_B_medicalnet",
        ],
        "shared_architecture": (
            "MedicalNet-compatible 3D ResNet-18, shortcut A"
        ),
        "only_planned_arm_difference": (
            "backbone initialization"
        ),
        "hu_clip": [
            HU_LOW,
            HU_HIGH,
        ],
        "hu_scale": "[0,1]",
        "active_outputs": len(
            target_rows
        ),
        "masked_bce_targets": sum(
            row["loss_mode"] == "masked_bce"
            for row in target_rows
        ),
        "nnpu_targets": sum(
            row["loss_mode"] == "nnpu"
            for row in target_rows
        ),
        "disabled_active_targets": 0,
        "checkpoint_targets": CHECKPOINT_TARGETS,
        "maximum_epochs": MAXIMUM_EPOCHS,
        "train_case_order_rows": len(
            train_case_order
        ),
        "validation_case_rows": len(
            val_rows
        ),
        "effective_batch_size": (
            EFFECTIVE_BATCH_SIZE
        ),
        "medicalnet_backbone_tensor_keys": (
            medicalnet_hashes[
                "loaded_backbone_tensor_keys"
            ]
        ),
        "medicalnet_full_input_smoke_passed": True,
        "test_cases_used_for_training_or_model_selection": 0,
        "volume_arrays_loaded": False,
        "case_level_test_labels_read": False,
        "report_text_read": False,
        "model_training_run": False,
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "dependencies": dependencies,
        "issues": [],
        "preflight_summary": str(
            PREFLIGHT_SUMMARY
        ),
    }

    PREFLIGHT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic_write_json(
        PREFLIGHT_SUMMARY,
        summary,
    )

    hash_rows = []

    for role, path in [
        (
            "builder_script",
            Path(__file__),
        ),
        (
            "canonical_policy_pointer",
            POLICY_POINTER,
        ),
        (
            "corrected_25d_pointer",
            CORRECTED_25D_POINTER,
        ),
        (
            "phase3_image_manifest",
            PHASE3_IMAGE_MANIFEST,
        ),
        (
            "canonical_split_manifest",
            CANONICAL_SPLIT_MANIFEST,
        ),
        (
            "medicalnet_asset_manifest",
            MEDICALNET_ASSET_MANIFEST,
        ),
        (
            "medicalnet_weights",
            MEDICALNET_WEIGHTS,
        ),
        (
            "medicalnet_compatibility_summary",
            MEDICALNET_COMPATIBILITY_SUMMARY,
        ),
        (
            "medicalnet_full_input_smoke_summary",
            MEDICALNET_FULL_INPUT_SMOKE_SUMMARY,
        ),
        (
            "medicalnet_audit_script",
            MEDICALNET_AUDIT_SCRIPT,
        ),
        (
            "medicalnet_smoke_script",
            MEDICALNET_SMOKE_SCRIPT,
        ),
    ]:
        hash_rows.append(
            {
                "role": role,
                "absolute_path": str(
                    path
                ),
                "sha256": sha256_file(
                    path
                ),
                "bytes": path.stat().st_size,
            }
        )

    write_csv(
        PREFLIGHT_HASHES,
        hash_rows,
        [
            "role",
            "absolute_path",
            "sha256",
            "bytes",
        ],
    )

    return summary


def print_preflight(
    summary: dict[str, Any],
) -> None:
    print("=" * 132)
    print(
        " Phase 4 — Corrected 3D Scratch vs MedicalNet "
        "17-Active Protocol Builder Preflight v1"
    )
    print("=" * 132)
    print(
        f"Status                              : "
        f"{summary['status']}"
    )
    print(
        f"Train / Validation / Test source    : "
        f"{summary['split_counts']['train']} / "
        f"{summary['split_counts']['val']} / "
        f"{summary['split_counts']['test']}"
    )
    print(
        f"Test used for model development     : "
        f"{summary['test_cases_used_for_training_or_model_selection']}"
    )
    print(
        f"Case set / split parity             : "
        f"{str(summary['phase3_case_set_matches_canonical']).lower()} / "
        f"{str(summary['phase3_split_assignments_match_canonical']).lower()}"
    )
    print(
        f"Volume headers verified             : "
        f"{summary['volume_header_cases_verified']}"
    )
    print(
        f"Volume shape / dtype / key          : "
        f"{EXPECTED_VOLUME_SHAPE} / "
        f"{summary['volume_dtype']} / "
        f"{summary['volume_key']}"
    )
    print(
        f"Paired arms                         : "
        f"{' / '.join(summary['paired_arms'])}"
    )
    print(
        f"Shared architecture                 : "
        f"{summary['shared_architecture']}"
    )
    print(
        f"Only planned arm difference         : "
        f"{summary['only_planned_arm_difference']}"
    )
    print(
        f"HU clip / scale                     : "
        f"{summary['hu_clip']} / "
        f"{summary['hu_scale']}"
    )
    print(
        f"Active / BCE / nnPU / disabled      : "
        f"{summary['active_outputs']} / "
        f"{summary['masked_bce_targets']} / "
        f"{summary['nnpu_targets']} / "
        f"{summary['disabled_active_targets']}"
    )
    print(
        f"Checkpoint targets                  : "
        f"{len(summary['checkpoint_targets'])}"
    )
    print(
        f"Epochs / effective batch            : "
        f"{summary['maximum_epochs']} / "
        f"{summary['effective_batch_size']}"
    )
    print(
        f"Train case-order rows               : "
        f"{summary['train_case_order_rows']}"
    )
    print(
        f"MedicalNet loaded backbone tensors  : "
        f"{summary['medicalnet_backbone_tensor_keys']}"
    )
    print(
        f"MedicalNet full-input smoke passed  : "
        f"{str(summary['medicalnet_full_input_smoke_passed']).lower()}"
    )
    print(
        f"Volume arrays loaded                : "
        f"{str(summary['volume_arrays_loaded']).lower()}"
    )
    print(
        f"Test labels / report text read      : "
        f"{str(summary['case_level_test_labels_read']).lower()} / "
        f"{str(summary['report_text_read']).lower()}"
    )
    print(
        f"Training / inference run            : "
        f"{str(summary['model_training_run']).lower()} / "
        f"{str(summary['model_inference_run']).lower()}"
    )
    print(
        f"Threshold search on Test            : "
        f"{str(summary['threshold_search_on_test']).lower()}"
    )
    print(
        f"Preflight summary                   : "
        f"{summary['preflight_summary']}"
    )
    print("=" * 132)


def build_lock_manifest(
    root: Path,
) -> tuple[dict[str, Any], int]:
    rows = []

    for path in sorted(
        root.rglob("*")
    ):
        if (
            path.is_file()
            and path.name
            != "LOCK_MANIFEST.json"
        ):
            rows.append(
                {
                    "relative_path": (
                        path.relative_to(
                            root
                        ).as_posix()
                    ),
                    "sha256": sha256_file(
                        path
                    ),
                    "bytes": path.stat().st_size,
                }
            )

    manifest = {
        "version": (
            "corrected_3d_scratch_vs_medicalnet_17active_protocol_lock_v1"
        ),
        "status": "CANONICAL",
        "created_utc": utc_now(),
        "release_root": str(
            root
        ),
        "locked_file_count": len(
            rows
        ),
        "files": rows,
    }

    return (
        manifest,
        len(
            rows
        ),
    )


def make_read_only(
    root: Path,
) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(
                stat.S_IRUSR
                | stat.S_IRGRP
                | stat.S_IROTH
            )

    directories = sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_dir()
        ],
        key=lambda value: len(
            value.parts
        ),
        reverse=True,
    )

    for path in directories:
        path.chmod(
            stat.S_IRUSR
            | stat.S_IXUSR
            | stat.S_IRGRP
            | stat.S_IXGRP
            | stat.S_IROTH
            | stat.S_IXOTH
        )

    root.chmod(
        stat.S_IRUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


def build_release() -> dict[str, Any]:
    if not PREFLIGHT_SUMMARY.exists():
        raise RuntimeError(
            "Run --preflight-only before --build."
        )

    preflight = read_json(
        PREFLIGHT_SUMMARY
    )

    if preflight.get(
        "status"
    ) != (
        "PASSED_AWAITING_CORRECTED_3D_SCRATCH_VS_MEDICALNET_PROTOCOL_BUILD"
    ):
        raise RuntimeError(
            "Matching PASSED paired-3D protocol preflight was not found."
        )

    if RELEASE_ROOT.exists():
        if not CURRENT_POINTER.exists():
            raise RuntimeError(
                "Protocol release exists without canonical pointer."
            )

        pointer = read_json(
            CURRENT_POINTER
        )

        lock_manifest = Path(
            pointer[
                "lock_manifest"
            ]
        )

        actual_lock_sha256 = sha256_file(
            lock_manifest
        )

        if actual_lock_sha256 != pointer.get(
            "lock_manifest_sha256"
        ):
            raise RuntimeError(
                "Existing paired-3D protocol pointer is invalid."
            )

        return {
            "status": (
                "CANONICAL_CORRECTED_3D_SCRATCH_VS_MEDICALNET_PROTOCOL_ALREADY_EXISTS"
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "pointer": str(
                CURRENT_POINTER
            ),
            "lock_manifest": str(
                lock_manifest
            ),
            "lock_manifest_sha256": (
                actual_lock_sha256
            ),
            "locked_files": pointer.get(
                "locked_files"
            ),
            "next_action": (
                "BUILD_CORRECTED_3D_PAIRED_PRODUCTION_TRAINER_PREFLIGHT"
            ),
        }

    policy_pointer = verify_canonical_pointer(
        POLICY_POINTER,
        EXPECTED_POLICY_LOCK_SHA256,
    )

    corrected_25d_pointer = verify_canonical_pointer(
        CORRECTED_25D_POINTER,
        EXPECTED_CORRECTED_25D_LOCK_SHA256,
    )

    inventory, split_counts, phase3_sha256 = (
        read_phase3_inventory()
    )

    canonical_splits = read_canonical_split_map()

    verify_inventory_split_parity(
        inventory,
        canonical_splits,
    )

    shape_counts = verify_inventory_headers(
        inventory
    )

    medicalnet_hashes = (
        verify_medicalnet_dependencies()
    )

    dependencies = dependency_hashes(
        policy_pointer,
        corrected_25d_pointer,
        medicalnet_hashes,
        phase3_sha256,
    )

    protocol = build_protocol_document(
        split_counts,
        dependencies,
    )

    target_rows = target_contract_rows()

    train_rows = [
        row
        for row in inventory
        if row["split"] == "train"
    ]

    val_rows = [
        row
        for row in inventory
        if row["split"] == "val"
    ]

    train_case_order = generate_train_case_order(
        [
            row["case_key"]
            for row in train_rows
        ]
    )

    val_case_order = [
        {
            "order_index": index,
            "case_key": row["case_key"],
        }
        for index, row in enumerate(
            sorted(
                val_rows,
                key=lambda value: (
                    value["case_key"]
                ),
            )
        )
    ]

    temporary_root = (
        RELEASES_ROOT
        / (
            ".corrected_3d_scratch_vs_medicalnet_"
            f"17active_v1.{os.getpid()}.tmp"
        )
    )

    if temporary_root.exists():
        shutil.rmtree(
            temporary_root
        )

    temporary_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    atomic_write_json(
        temporary_root
        / "protocol"
        / "corrected_3d_scratch_vs_medicalnet_17active_protocol_v1.json",
        protocol,
    )

    write_csv(
        temporary_root
        / "protocol"
        / "corrected_3d_target_gradient_contract_v1.csv",
        target_rows,
        [
            "target_index",
            "target",
            "loss_mode",
            "direct_gradient_required",
            "primary_target",
            "checkpoint_target",
            "validation_threshold_eligible",
            "not_mentioned_treated_as_negative",
            "test_used_for_model_selection",
        ],
    )

    write_csv(
        temporary_root
        / "data_contract"
        / "corrected_3d_train_case_manifest_v1.csv",
        sorted(
            train_rows,
            key=lambda value: value[
                "case_key"
            ],
        ),
        [
            "case_key",
            "split",
            "hu_npz_path",
            "npz_key",
            "depth",
            "height",
            "width",
            "dtype",
        ],
    )

    write_csv(
        temporary_root
        / "data_contract"
        / "corrected_3d_validation_case_manifest_v1.csv",
        sorted(
            val_rows,
            key=lambda value: value[
                "case_key"
            ],
        ),
        [
            "case_key",
            "split",
            "hu_npz_path",
            "npz_key",
            "depth",
            "height",
            "width",
            "dtype",
        ],
    )

    write_csv(
        temporary_root
        / "schedules"
        / "corrected_3d_shared_train_case_order_12epochs_v1.csv",
        train_case_order,
        [
            "epoch",
            "order_index",
            "case_key",
            "effective_batch_index",
            "microbatch_index_within_effective_batch",
        ],
    )

    write_csv(
        temporary_root
        / "schedules"
        / "corrected_3d_shared_validation_case_order_v1.csv",
        val_case_order,
        [
            "order_index",
            "case_key",
        ],
    )

    atomic_write_json(
        temporary_root
        / "protocol"
        / "corrected_3d_shared_architecture_contract_v1.json",
        protocol[
            "shared_architecture"
        ],
    )

    atomic_write_json(
        temporary_root
        / "protocol"
        / "corrected_3d_paired_initialization_contract_v1.json",
        {
            "paired_arms": protocol[
                "paired_arms"
            ],
            "paired_controls": protocol[
                "paired_controls"
            ],
        },
    )

    atomic_write_json(
        temporary_root
        / "protocol"
        / "corrected_3d_training_hyperparameters_v1.json",
        protocol[
            "training"
        ],
    )

    atomic_write_json(
        temporary_root
        / "protocol"
        / "corrected_3d_model_selection_rule_v1.json",
        {
            "checkpoint_selection": protocol[
                "checkpoint_selection"
            ],
            "arm_selection_rule": protocol[
                "arm_selection_rule"
            ],
        },
    )

    atomic_write_json(
        temporary_root
        / "audit"
        / "corrected_3d_protocol_build_validation_v1.json",
        {
            "status": "PASSED",
            "created_utc": utc_now(),
            "split_counts": split_counts,
            "volume_shape_counts": shape_counts,
            "train_case_order_rows": len(
                train_case_order
            ),
            "validation_case_order_rows": len(
                val_case_order
            ),
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_active_targets": 0,
            "medicalnet_backbone_tensor_keys": 102,
            "test_paths_written_to_training_release": False,
            "case_level_test_labels_read": False,
            "model_training_run": False,
            "model_inference_run": False,
        },
    )

    dependencies_root = (
        temporary_root
        / "dependencies"
    )

    dependencies_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for source, relative in [
        (
            POLICY_POINTER,
            Path(
                "canonical_policy"
            )
            / POLICY_POINTER.name,
        ),
        (
            CORRECTED_25D_POINTER,
            Path(
                "corrected_25d"
            )
            / CORRECTED_25D_POINTER.name,
        ),
        (
            MEDICALNET_ASSET_MANIFEST,
            Path(
                "medicalnet"
            )
            / MEDICALNET_ASSET_MANIFEST.name,
        ),
        (
            MEDICALNET_COMPATIBILITY_SUMMARY,
            Path(
                "medicalnet"
            )
            / MEDICALNET_COMPATIBILITY_SUMMARY.name,
        ),
        (
            MEDICALNET_FULL_INPUT_SMOKE_SUMMARY,
            Path(
                "medicalnet"
            )
            / MEDICALNET_FULL_INPUT_SMOKE_SUMMARY.name,
        ),
        (
            PREFLIGHT_SUMMARY,
            Path(
                "preflight"
            )
            / PREFLIGHT_SUMMARY.name,
        ),
        (
            PREFLIGHT_HASHES,
            Path(
                "preflight"
            )
            / PREFLIGHT_HASHES.name,
        ),
    ]:
        destination = (
            dependencies_root
            / relative
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            source,
            destination,
        )

    scripts_root = (
        temporary_root
        / "scripts"
    )

    scripts_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        Path(__file__),
        scripts_root
        / Path(__file__).name,
    )

    readme = """# Corrected 3D Scratch vs MedicalNet 17-Active Protocol v1

This immutable protocol defines a paired validation experiment using one
MedicalNet-compatible 3D ResNet-18 architecture.

Arm A:
- random backbone initialization
- deterministic shared 17-output head initialization

Arm B:
- MedicalNet `resnet_18_23dataset.pth` backbone initialization
- the identical deterministic 17-output head initialization

Everything except backbone initialization is shared:
- Train/Validation cases and order
- HU preprocessing
- architecture
- optimizer and schedule
- 10 masked BCE + 7 nnPU losses
- checkpoint metric
- epoch budget

The protocol uses HU clipping [-1000, 400] and scaling to [0,1], matching the
locked corrected 2.5D HU-only pipeline. Test is excluded from training,
checkpoint selection, threshold selection, and arm selection.
"""

    atomic_write_text(
        temporary_root
        / "README.md",
        readme,
    )

    lock_manifest, locked_files = (
        build_lock_manifest(
            temporary_root
        )
    )

    atomic_write_json(
        temporary_root
        / "LOCK_MANIFEST.json",
        lock_manifest,
    )

    RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    os.replace(
        temporary_root,
        RELEASE_ROOT,
    )

    lock_path = (
        RELEASE_ROOT
        / "LOCK_MANIFEST.json"
    )

    lock_sha256 = sha256_file(
        lock_path
    )

    pointer = {
        "version": (
            "corrected_3d_scratch_vs_medicalnet_17active_protocol_pointer_v1"
        ),
        "status": "CANONICAL",
        "created_utc": utc_now(),
        "release_root": str(
            RELEASE_ROOT
        ),
        "lock_manifest": str(
            lock_path
        ),
        "lock_manifest_sha256": (
            lock_sha256
        ),
        "locked_files": locked_files,
        "paired_arms": [
            "arm_A_scratch",
            "arm_B_medicalnet",
        ],
        "shared_architecture": (
            "MedicalNet-compatible 3D ResNet-18, shortcut A"
        ),
        "only_planned_arm_difference": (
            "backbone initialization"
        ),
        "train_cases": split_counts[
            "train"
        ],
        "validation_cases": split_counts[
            "val"
        ],
        "test_cases_used_for_training_or_model_selection": 0,
        "active_outputs": 17,
        "masked_bce_targets": 10,
        "nnpu_targets": 7,
        "disabled_active_targets": 0,
        "hu_clip": [
            HU_LOW,
            HU_HIGH,
        ],
        "maximum_epochs": (
            MAXIMUM_EPOCHS
        ),
        "next_action": (
            "BUILD_CORRECTED_3D_PAIRED_PRODUCTION_TRAINER_PREFLIGHT"
        ),
    }

    atomic_write_json(
        CURRENT_POINTER,
        pointer,
    )

    make_read_only(
        RELEASE_ROOT
    )

    return {
        "status": (
            "CANONICAL_CORRECTED_3D_SCRATCH_VS_MEDICALNET_PROTOCOL_LOCKED"
        ),
        "release_root": str(
            RELEASE_ROOT
        ),
        "pointer": str(
            CURRENT_POINTER
        ),
        "lock_manifest": str(
            lock_path
        ),
        "lock_manifest_sha256": (
            lock_sha256
        ),
        "locked_files": locked_files,
        "train_cases": split_counts[
            "train"
        ],
        "validation_cases": split_counts[
            "val"
        ],
        "test_cases_used_for_training_or_model_selection": 0,
        "active_outputs": 17,
        "masked_bce_targets": 10,
        "nnpu_targets": 7,
        "disabled_active_targets": 0,
        "paired_arms": [
            "arm_A_scratch",
            "arm_B_medicalnet",
        ],
        "hu_clip": [
            HU_LOW,
            HU_HIGH,
        ],
        "maximum_epochs": (
            MAXIMUM_EPOCHS
        ),
        "next_action": (
            "BUILD_CORRECTED_3D_PAIRED_PRODUCTION_TRAINER_PREFLIGHT"
        ),
    }


def print_build(
    summary: dict[str, Any],
) -> None:
    print("=" * 132)
    print(
        " Phase 4 — Corrected 3D Scratch vs MedicalNet "
        "17-Active Protocol Lock Summary v1"
    )
    print("=" * 132)
    print(
        f"Status                              : "
        f"{summary['status']}"
    )
    print(
        f"Train / Validation / Test used      : "
        f"{summary.get('train_cases', 1393)} / "
        f"{summary.get('validation_cases', 298)} / "
        f"{summary.get('test_cases_used_for_training_or_model_selection', 0)}"
    )
    print(
        f"Paired arms                         : "
        f"{' / '.join(summary.get('paired_arms', []))}"
    )
    print(
        f"Active / BCE / nnPU / disabled      : "
        f"{summary.get('active_outputs', 17)} / "
        f"{summary.get('masked_bce_targets', 10)} / "
        f"{summary.get('nnpu_targets', 7)} / "
        f"{summary.get('disabled_active_targets', 0)}"
    )
    print(
        f"HU clip                             : "
        f"{summary.get('hu_clip', [HU_LOW, HU_HIGH])}"
    )
    print(
        f"Maximum epochs                      : "
        f"{summary.get('maximum_epochs', MAXIMUM_EPOCHS)}"
    )
    print(
        f"Locked files                        : "
        f"{summary['locked_files']}"
    )
    print(
        f"LOCK_MANIFEST SHA256                : "
        f"{summary['lock_manifest_sha256']}"
    )
    print(
        f"Release                             : "
        f"{summary['release_root']}"
    )
    print(
        f"Pointer                             : "
        f"{summary['pointer']}"
    )
    print(
        f"Next action                         : "
        f"{summary['next_action']}"
    )
    print("=" * 132)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build and lock the corrected paired 3D "
            "Scratch-versus-MedicalNet 17-active protocol."
        )
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--preflight-only",
        action="store_true",
    )

    mode.add_argument(
        "--build",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.preflight_only:
        summary = build_preflight()
        print_preflight(
            summary
        )
        return

    summary = build_release()
    print_build(
        summary
    )


if __name__ == "__main__":
    main()
