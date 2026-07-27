#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Build and lock the corrected paired 2.5D training protocol v1.

Preflight mode (--preflight-only)
---------------------------------
Verifies the canonical 19-schema / 17-active policy, the fixed 2.5D manifests,
the Train/Validation R231 2D-r5 mask cache, the deterministic paired schedules,
the reference loader/trainer implementations, MPS availability, and output
non-existence. It creates only a preflight package.

Full mode
---------
Repeats the checks and creates a read-only canonical protocol release for the
corrected paired 2.5D ablation:

Arm A: HU triplet [3,H,W]
Arm B: HU triplet + R231 2D-r5 mask triplet [6,H,W]

Both arms:
- fully trainable EfficientNet-B3,
- gated Attention-MIL,
- 17 active outputs,
- 10 masked BCE + 7 nnPU + 0 disabled,
- shared initialization, case order, window schedule, optimizer and epoch budget,
- Validation-only checkpoint selection using unweighted macro Balanced Accuracy
  over the four predeclared eligible targets,
- no Test cases, Test performance, report text, previous checkpoint, or feature
  cache in training or selection.

This script does not train a model.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import sys
import tempfile

import torch


# =============================================================================
# Fixed project paths
# =============================================================================

PHASE4 = Path(
    str(phase4_root())
)

ROOT = (
    PHASE4
    / "05_modeling_17active_v2"
)

POLICY_RELEASES_ROOT = (
    ROOT
    / "01_training_policy"
    / "releases"
)

POLICY_POINTER = (
    POLICY_RELEASES_ROOT
    / "CURRENT_CANONICAL_17_ACTIVE_TRAINING_POLICY.json"
)

POLICY_RELEASE = (
    POLICY_RELEASES_ROOT
    / "training_policy_17_active_v1_canonical"
)

POLICY_LOCK_MANIFEST = (
    POLICY_RELEASE
    / "LOCK_MANIFEST.json"
)

POLICY_CSV = (
    POLICY_RELEASE
    / "policy"
    / "canonical_training_policy_17_active_v1.csv"
)

POLICY_JSON = (
    POLICY_RELEASE
    / "policy"
    / "canonical_training_policy_17_active_v1.json"
)

PU_SCENARIOS_CSV = (
    POLICY_RELEASE
    / "policy"
    / "pu_prior_scenarios_7_targets_v1.csv"
)

VALIDATION_ELIGIBILITY_CSV = (
    POLICY_RELEASE
    / "policy"
    / "validation_metric_eligibility_17_v1.csv"
)

POLICY_CHECKPOINT_PROTOCOL = (
    POLICY_RELEASE
    / "protocol"
    / "checkpoint_selection_protocol_v1.json"
)

CASE_MANIFEST = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_case_manifest_17_v1.jsonl"
)

VALID_TRIPLETS = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_valid_triplets_v1.csv"
)

OLD_E2E_ROOT = (
    PHASE4
    / "05_modeling_25d_e2e_v1"
)

REFERENCE_LOADER = (
    OLD_E2E_ROOT
    / "04_tests"
    / "phase4_smoke_hu_mask_6ch_loader_v3.py"
)

REFERENCE_TRAINER = (
    OLD_E2E_ROOT
    / "05_trainers"
    / "phase4_train_paired_end_to_end_hu_vs_humask_v1.py"
)

OLD_SCHEDULE_ROOT = (
    OLD_E2E_ROOT
    / "04_tests"
    / "paired_production_trainer_preflight_v1"
)

OLD_CASE_ORDER = (
    OLD_SCHEDULE_ROOT
    / "paired_epoch_case_order_v1.csv"
)

OLD_WINDOW_SCHEDULE = (
    OLD_SCHEDULE_ROOT
    / "paired_epoch_window_schedule_v1.csv"
)

DEVELOPMENT_MASK_CACHE = (
    OLD_E2E_ROOT
    / "01_data"
    / "lung_mask_cache_r231_2d_r5_v1"
)

DEVELOPMENT_MASK_SUMMARY = (
    DEVELOPMENT_MASK_CACHE
    / "mask_cache_summary.json"
)

DEVELOPMENT_MASK_VALIDATION = (
    DEVELOPMENT_MASK_CACHE
    / "mask_cache_validation.json"
)

PROTOCOL_RELEASES_ROOT = (
    ROOT
    / "02_protocols"
    / "releases"
)

RELEASE_ROOT = (
    PROTOCOL_RELEASES_ROOT
    / "corrected_25d_paired_training_protocol_v1_canonical"
)

CURRENT_POINTER = (
    PROTOCOL_RELEASES_ROOT
    / "CURRENT_CANONICAL_CORRECTED_25D_PAIRED_TRAINING_PROTOCOL.json"
)

PREFLIGHT_ROOT = (
    ROOT
    / "04_tests"
    / "corrected_25d_paired_training_protocol_preflight_v1"
)

PREFLIGHT_SUMMARY = (
    PREFLIGHT_ROOT
    / "corrected_25d_paired_training_protocol_preflight_summary_v1.json"
)

PREFLIGHT_HASHES = (
    PREFLIGHT_ROOT
    / "corrected_25d_paired_training_protocol_preflight_sha256_v1.csv"
)

PLANNED_RUN_ROOT = (
    ROOT
    / "06_runs"
    / "corrected_paired_hu_vs_humask_ablation_v1"
)


# Release-relative paths
PROTOCOL_JSON_REL = Path(
    "protocol"
    "/corrected_25d_paired_training_protocol_v1.json"
)

GRADIENT_CONTRACT_REL = Path(
    "protocol"
    "/corrected_25d_target_gradient_contract_v1.csv"
)

SCHEDULE_SUMMARY_REL = Path(
    "protocol"
    "/corrected_25d_shared_schedule_v1.csv"
)

CHECKPOINT_CONTRACT_REL = Path(
    "protocol"
    "/corrected_25d_checkpoint_selection_contract_v1.json"
)

PROMOTION_RULE_REL = Path(
    "protocol"
    "/corrected_25d_ablation_promotion_rule_v1.json"
)

CASE_ORDER_REL = Path(
    "schedules"
    "/paired_epoch_case_order_v1.csv"
)

WINDOW_SCHEDULE_REL = Path(
    "schedules"
    "/paired_epoch_window_schedule_v1.csv"
)

POLICY_DEPENDENCY_REL = Path(
    "dependencies"
    "/canonical_17_active_training_policy"
)

DATA_DEPENDENCY_REL = Path(
    "dependencies"
    "/fixed_25d_data"
)

REFERENCE_CODE_REL = Path(
    "reference_code"
)

SCRIPT_REL = Path(
    "scripts"
    "/phase4_build_and_lock_corrected_25d_paired_training_protocol_v1_1.py"
)

RELEASE_SUMMARY_REL = Path(
    "RELEASE_SUMMARY.json"
)

LOCK_MANIFEST_REL = Path(
    "LOCK_MANIFEST.json"
)


# =============================================================================
# Locked constants
# =============================================================================

VERSION = (
    "phase4_corrected_25d_paired_training_protocol_v1"
)

EXPECTED_POLICY_LOCK_SHA256 = (
    "c043aba221024935e4a5a870ad08ce0c"
    "b93cc319c70f1c7b7487e02e15719a4d"
)

EXPECTED_POLICY_LOCKED_FILES = 12

EXPECTED_CASE_MANIFEST_SHA256 = (
    "b5fc879b2abdb85720ab33a61842e0b2"
    "db24de67e3607c258bb35314a8b65480"
)

EXPECTED_VALID_TRIPLETS_SHA256 = (
    "ff931fd02bf6107da74a98cafec1f5e9"
    "4a50cb95106f8aa60b65e596cae24a0c"
)

EXPECTED_REFERENCE_LOADER_SHA256 = (
    "6cf392e45e35acf0d57f6cc2f9a40bd4"
    "2af8084b8ad4d9d89770850f0cedf27b"
)

EXPECTED_REFERENCE_TRAINER_SHA256 = (
    "a028b460afdb412e821ed4e2202bf85ec"
    "ecf3e3d5e2e84511ba00f19f6a03dc2"
)

EXPECTED_CASE_ORDER_SHA256 = (
    "eee7b62a3cc99186a41bb8aefd79cb02"
    "f58b3569dedbb5f1880fbf6cf449bb66"
)

EXPECTED_WINDOW_SCHEDULE_SHA256 = (
    "feeeda9063b53a3213d7bb2887d009d1"
    "fb5d141ca0729e851191d2bca0c6d6e3"
)

EXPECTED_CASE_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_VALID_TRIPLET_COUNTS = {
    "train": 51646,
    "val": 11031,
    "test": 11079,
}

EXPECTED_DEVELOPMENT_MASK_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 0,
}

EXPECTED_TARGETS = 17
EXPECTED_MASKED_BCE = 10
EXPECTED_NNPU = 7
EXPECTED_DISABLED = 0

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

CHECKPOINT_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

PAIRING_SEED = 42017

REQUESTED_WINDOWS = 32
TRAIN_WINDOWS_PER_CASE_PER_EPOCH = 8
VALIDATION_WINDOWS = 9436

MAX_EPOCHS = 12
MIN_EPOCHS_BEFORE_EARLY_STOP = 4
EARLY_STOPPING_PATIENCE = 4
EARLY_STOPPING_MIN_DELTA = 1.0e-4

CASE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_CASES = 8
EFFECTIVE_CASES_PER_UPDATE = 8
OPTIMIZER_STEPS_PER_EPOCH = 175

BACKBONE_LR = 1.0e-5
MIL_HEAD_LR = 1.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP_NORM = 5.0

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
SCHEDULER_MIN_LR = 1.0e-7

CHECKPOINT_TIE_TOLERANCE = 0.002
MINIMUM_MASK_MACRO_DELTA = 0.005
MAXIMUM_PRIMARY_TARGET_DROP = 0.01

EXPECTED_CASE_ORDER_ROWS = 16716
EXPECTED_TRAIN_SCHEDULE_ROWS = 133728
EXPECTED_VALIDATION_SCHEDULE_ROWS = 9436
EXPECTED_COMBINED_SCHEDULE_ROWS = 143164

MINIMUM_FREE_DISK_GIB = 30.0

PU_WEIGHT_SCHEDULE = [
    {"epoch": 1, "pu_loss_weight": 0.00},
    {"epoch": 2, "pu_loss_weight": 0.00},
    {"epoch": 3, "pu_loss_weight": 0.05},
    {"epoch": 4, "pu_loss_weight": 0.10},
    {"epoch": 5, "pu_loss_weight": 0.15},
    {"epoch": 6, "pu_loss_weight": 0.20},
    {"epoch": 7, "pu_loss_weight": 0.25},
    {"epoch": 8, "pu_loss_weight": 0.25},
    {"epoch": 9, "pu_loss_weight": 0.25},
    {"epoch": 10, "pu_loss_weight": 0.25},
    {"epoch": 11, "pu_loss_weight": 0.25},
    {"epoch": 12, "pu_loss_weight": 0.25},
]


# =============================================================================
# Generic utilities
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file_object:
        for chunk in iter(
            lambda: file_object.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


def read_json(
    path: Path,
) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        value,
        dict,
    ):
        raise RuntimeError(
            "JSON root is not an object: "
            f"{path}"
        )

    return value


def read_csv(
    path: Path,
) -> Tuple[
    List[Dict[str, str]],
    List[str],
]:
    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        reader = csv.DictReader(
            file_object
        )

        rows = list(
            reader
        )

        fields = list(
            reader.fieldnames
            or []
        )

    return rows, fields


def parse_int(
    value: Any,
    name: str,
) -> int:
    text = str(
        value
    ).strip()

    if text == "":
        raise RuntimeError(
            f"Missing integer value: {name}"
        )

    try:
        return int(
            float(
                text
            )
        )
    except Exception as exc:
        raise RuntimeError(
            f"Invalid integer for {name}: {value!r}"
        ) from exc


def atomic_write_json(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        path.parent
        / f".{path.name}.{os.getpid()}.tmp"
    )

    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    os.replace(
        temporary,
        path,
    )


def atomic_write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
    fields: Sequence[str],
) -> None:
    if not rows:
        raise RuntimeError(
            "Cannot write an empty CSV: "
            f"{path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        path.parent
        / f".{path.name}.{os.getpid()}.tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        writer = csv.DictWriter(
            file_object,
            fieldnames=list(
                fields
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    os.replace(
        temporary,
        path,
    )


def set_read_only(
    path: Path,
) -> None:
    if path.is_file():
        path.chmod(
            stat.S_IRUSR
            | stat.S_IRGRP
            | stat.S_IROTH
        )


def normalize_split(
    value: Any,
) -> str:
    split = str(
        value
    ).strip().lower()

    aliases = {
        "training": "train",
        "validation": "val",
        "valid": "val",
        "testing": "test",
    }

    split = aliases.get(
        split,
        split,
    )

    if split not in {
        "train",
        "val",
        "test",
    }:
        raise RuntimeError(
            f"Unexpected split: {value}"
        )

    return split


# =============================================================================
# Canonical policy verification
# =============================================================================

def verify_policy_release() -> Dict[str, Any]:
    pointer = read_json(
        POLICY_POINTER
    )

    if pointer.get(
        "status"
    ) != "CANONICAL":
        raise RuntimeError(
            "17-active policy pointer is not CANONICAL."
        )

    if Path(
        pointer.get(
            "release_root",
            ""
        )
    ) != POLICY_RELEASE:
        raise RuntimeError(
            "17-active policy release path changed."
        )

    pointer_lock_sha = pointer.get(
        "lock_manifest_sha256"
    )

    if pointer_lock_sha != (
        EXPECTED_POLICY_LOCK_SHA256
    ):
        raise RuntimeError(
            "Policy pointer lock SHA256 changed."
        )

    actual_lock_sha = sha256_file(
        POLICY_LOCK_MANIFEST
    )

    if actual_lock_sha != (
        EXPECTED_POLICY_LOCK_SHA256
    ):
        raise RuntimeError(
            "Policy lock manifest SHA256 changed: "
            f"{actual_lock_sha}"
        )

    lock = read_json(
        POLICY_LOCK_MANIFEST
    )

    if lock.get(
        "status"
    ) != "CANONICAL_POLICY_LOCKED":
        raise RuntimeError(
            "Policy lock status changed."
        )

    if int(
        lock.get(
            "file_count",
            -1,
        )
    ) != EXPECTED_POLICY_LOCKED_FILES:
        raise RuntimeError(
            "Policy locked-file count changed."
        )

    file_rows = lock.get(
        "files"
    )

    if not isinstance(
        file_rows,
        list,
    ):
        raise RuntimeError(
            "Policy lock file list is missing."
        )

    if len(
        file_rows
    ) != EXPECTED_POLICY_LOCKED_FILES:
        raise RuntimeError(
            "Policy lock file-list length changed."
        )

    seen = set()

    for row in file_rows:
        relative = Path(
            row[
                "relative_path"
            ]
        )

        if (
            relative.is_absolute()
            or ".." in relative.parts
        ):
            raise RuntimeError(
                "Unsafe policy lock path: "
                f"{relative}"
            )

        relative_text = (
            relative.as_posix()
        )

        if relative_text in seen:
            raise RuntimeError(
                "Duplicate policy lock path: "
                f"{relative_text}"
            )

        seen.add(
            relative_text
        )

        path = (
            POLICY_RELEASE
            / relative
        )

        if int(
            path.stat().st_size
        ) != int(
            row[
                "bytes"
            ]
        ):
            raise RuntimeError(
                "Policy dependency size changed: "
                f"{relative}"
            )

        if sha256_file(
            path
        ) != row[
            "sha256"
        ]:
            raise RuntimeError(
                "Policy dependency SHA256 changed: "
                f"{relative}"
            )

    policy_rows, policy_fields = (
        read_csv(
            POLICY_CSV
        )
    )

    if len(
        policy_rows
    ) != EXPECTED_TARGETS:
        raise RuntimeError(
            "Canonical policy no longer contains "
            "17 targets."
        )

    targets = [
        row[
            "target"
        ]
        for row in policy_rows
    ]

    if targets != TARGET_ORDER:
        raise RuntimeError(
            "Canonical 17-target order changed."
        )

    mode_counts = {
        "masked_bce": 0,
        "nnpu": 0,
    }

    gradient_enabled = 0
    checkpoint_targets = []
    threshold_targets = []

    for expected_index, row in enumerate(
        policy_rows
    ):
        if parse_int(
            row[
                "target_index"
            ],
            "target_index",
        ) != expected_index:
            raise RuntimeError(
                "Canonical target index changed."
            )

        mode = row[
            "loss_mode"
        ]

        if mode not in mode_counts:
            raise RuntimeError(
                "Unexpected active loss mode: "
                f"{mode}"
            )

        mode_counts[
            mode
        ] += 1

        gradient_enabled += parse_int(
            row[
                "direct_gradient_enabled"
            ],
            (
                row[
                    "target"
                ]
                + ".direct_gradient_enabled"
            ),
        )

        if parse_int(
            row[
                "checkpoint_metric_eligible"
            ],
            (
                row[
                    "target"
                ]
                + ".checkpoint_metric_eligible"
            ),
        ) == 1:
            checkpoint_targets.append(
                row[
                    "target"
                ]
            )

        if parse_int(
            row[
                "threshold_eligible"
            ],
            (
                row[
                    "target"
                ]
                + ".threshold_eligible"
            ),
        ) == 1:
            threshold_targets.append(
                row[
                    "target"
                ]
            )

    if mode_counts != {
        "masked_bce": EXPECTED_MASKED_BCE,
        "nnpu": EXPECTED_NNPU,
    }:
        raise RuntimeError(
            "Canonical policy loss counts changed: "
            f"{mode_counts}"
        )

    if gradient_enabled != EXPECTED_TARGETS:
        raise RuntimeError(
            "Not all 17 outputs receive direct gradient."
        )

    if checkpoint_targets != CHECKPOINT_TARGETS:
        raise RuntimeError(
            "Checkpoint target set changed: "
            f"{checkpoint_targets}"
        )

    if threshold_targets != CHECKPOINT_TARGETS:
        raise RuntimeError(
            "Threshold target set changed: "
            f"{threshold_targets}"
        )

    mosaic = next(
        row
        for row in policy_rows
        if row[
            "target"
        ] == "mosaic_attenuation"
    )

    if (
        mosaic[
            "loss_mode"
        ] != "nnpu"
        or parse_int(
            mosaic[
                "direct_gradient_enabled"
            ],
            "mosaic.direct_gradient_enabled",
        ) != 1
        or parse_int(
            mosaic[
                "train_positive"
            ],
            "mosaic.train_positive",
        ) != 2
    ):
        raise RuntimeError(
            "Mosaic attenuation is not an active "
            "two-positive Train nnPU target."
        )

    pu_rows, _ = read_csv(
        PU_SCENARIOS_CSV
    )

    if len(
        pu_rows
    ) != 21:
        raise RuntimeError(
            "Canonical PU scenario count changed."
        )

    selected_pu_rows = [
        row
        for row in pu_rows
        if parse_int(
            row[
                "selected_for_primary_training"
            ],
            "selected_for_primary_training",
        ) == 1
    ]

    if len(
        selected_pu_rows
    ) != EXPECTED_NNPU:
        raise RuntimeError(
            "Canonical selected PU-prior count changed."
        )

    checkpoint_protocol = read_json(
        POLICY_CHECKPOINT_PROTOCOL
    )

    if checkpoint_protocol.get(
        "selection_scope"
    ) != "validation_only":
        raise RuntimeError(
            "Canonical checkpoint protocol is not "
            "Validation-only."
        )

    main_metric = checkpoint_protocol.get(
        "main_checkpoint_metric",
        {},
    )

    if main_metric.get(
        "eligible_targets"
    ) != CHECKPOINT_TARGETS:
        raise RuntimeError(
            "Canonical checkpoint contract changed."
        )

    if checkpoint_protocol.get(
        "primary_targets_are_not_the_sole_selection_metric"
    ) is not True:
        raise RuntimeError(
            "Primary targets became the sole selection metric."
        )

    return {
        "pointer": pointer,
        "lock": lock,
        "policy_rows": policy_rows,
        "policy_fields": policy_fields,
        "mode_counts": mode_counts,
        "checkpoint_targets": checkpoint_targets,
        "threshold_targets": threshold_targets,
        "mosaic": mosaic,
        "selected_pu_rows": selected_pu_rows,
        "checkpoint_protocol": checkpoint_protocol,
        "hashes": {
            "policy_pointer": (
                sha256_file(
                    POLICY_POINTER
                )
            ),
            "policy_lock_manifest": (
                actual_lock_sha
            ),
            "policy_csv": (
                sha256_file(
                    POLICY_CSV
                )
            ),
            "policy_json": (
                sha256_file(
                    POLICY_JSON
                )
            ),
            "pu_scenarios": (
                sha256_file(
                    PU_SCENARIOS_CSV
                )
            ),
            "validation_eligibility": (
                sha256_file(
                    VALIDATION_ELIGIBILITY_CSV
                )
            ),
            "checkpoint_protocol": (
                sha256_file(
                    POLICY_CHECKPOINT_PROTOCOL
                )
            ),
        },
    }


# =============================================================================
# Fixed data and cache verification
# =============================================================================

def verify_case_manifest() -> Dict[str, Any]:
    actual_hash = sha256_file(
        CASE_MANIFEST
    )

    if actual_hash != (
        EXPECTED_CASE_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "Case manifest SHA256 changed: "
            f"{actual_hash}"
        )

    counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    case_keys = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    with CASE_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line_number, line in enumerate(
            file_object,
            start=1,
        ):
            text = line.strip()

            if not text:
                continue

            row = json.loads(
                text
            )

            if not isinstance(
                row,
                dict,
            ):
                raise RuntimeError(
                    "Case manifest line is not an object: "
                    f"{line_number}"
                )

            split = normalize_split(
                row.get(
                    "split"
                )
            )

            case_key = str(
                row.get(
                    "case_key"
                )
            )

            if not case_key.startswith(
                "CASE_"
            ):
                raise RuntimeError(
                    "Unsafe case key in case manifest."
                )

            if case_key in case_keys[
                split
            ]:
                raise RuntimeError(
                    "Duplicate case key in split: "
                    f"{case_key}"
                )

            case_keys[
                split
            ].add(
                case_key
            )

            counts[
                split
            ] += 1

    if counts != EXPECTED_CASE_COUNTS:
        raise RuntimeError(
            "Case split counts changed: "
            f"{counts}"
        )

    if (
        case_keys[
            "train"
        ]
        & case_keys[
            "val"
        ]
        or case_keys[
            "train"
        ]
        & case_keys[
            "test"
        ]
        or case_keys[
            "val"
        ]
        & case_keys[
            "test"
        ]
    ):
        raise RuntimeError(
            "Case split overlap detected."
        )

    return {
        "counts": counts,
        "case_keys": case_keys,
        "sha256": actual_hash,
    }


def verify_valid_triplets(
    case_state: Dict[str, Any],
) -> Dict[str, Any]:
    actual_hash = sha256_file(
        VALID_TRIPLETS
    )

    if actual_hash != (
        EXPECTED_VALID_TRIPLETS_SHA256
    ):
        raise RuntimeError(
            "Valid-triplet SHA256 changed: "
            f"{actual_hash}"
        )

    rows, fields = read_csv(
        VALID_TRIPLETS
    )

    required_fields = {
        "case_key",
        "split",
        "triplet_index",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    }

    if not required_fields.issubset(
        set(
            fields
        )
    ):
        raise RuntimeError(
            "Valid-triplet schema changed."
        )

    counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    case_triplet_counts: Dict[
        Tuple[str, str],
        int,
    ] = {}

    for row in rows:
        split = normalize_split(
            row[
                "split"
            ]
        )

        case_key = row[
            "case_key"
        ]

        if case_key not in (
            case_state[
                "case_keys"
            ][
                split
            ]
        ):
            raise RuntimeError(
                "Triplet case/split mismatch: "
                f"{case_key}/{split}"
            )

        counts[
            split
        ] += 1

        key = (
            split,
            case_key,
        )

        case_triplet_counts[
            key
        ] = (
            case_triplet_counts.get(
                key,
                0,
            )
            + 1
        )

    if counts != (
        EXPECTED_VALID_TRIPLET_COUNTS
    ):
        raise RuntimeError(
            "Valid-triplet counts changed: "
            f"{counts}"
        )

    for split in [
        "train",
        "val",
        "test",
    ]:
        covered = {
            case_key
            for (
                row_split,
                case_key,
            ), count in (
                case_triplet_counts.items()
            )
            if (
                row_split == split
                and count > 0
            )
        }

        if covered != (
            case_state[
                "case_keys"
            ][
                split
            ]
        ):
            raise RuntimeError(
                "Triplets no longer cover exact split: "
                f"{split}"
            )

    return {
        "counts": counts,
        "case_triplet_counts": (
            case_triplet_counts
        ),
        "sha256": actual_hash,
    }


def discover_development_mask_manifest() -> Path:
    """
    Select the completed canonical development-mask manifest.

    The cache directory intentionally contains both:
    - mask_cache_manifest.csv          -> final completed manifest
    - mask_cache_manifest_progress.csv -> resumable build-progress manifest

    Both can contain 1,691 rows after a completed run. Therefore, the final
    manifest must be selected explicitly rather than requiring exactly one
    1,691-row CSV in the directory.
    """
    preferred = (
        DEVELOPMENT_MASK_CACHE
        / "mask_cache_manifest.csv"
    )

    if not preferred.is_file():
        raise FileNotFoundError(
            "Final development mask manifest is missing: "
            f"{preferred}"
        )

    rows, fields = read_csv(
        preferred
    )

    required_fields = {
        "case_key",
        "split",
    }

    if not required_fields.issubset(
        set(
            fields
        )
    ):
        raise RuntimeError(
            "Final development mask manifest "
            "is missing required columns: "
            f"{sorted(required_fields - set(fields))}"
        )

    expected_rows = (
        EXPECTED_DEVELOPMENT_MASK_COUNTS[
            "train"
        ]
        + EXPECTED_DEVELOPMENT_MASK_COUNTS[
            "val"
        ]
    )

    if len(
        rows
    ) != expected_rows:
        raise RuntimeError(
            "Final development mask manifest "
            "row count changed: "
            f"{len(rows)} != {expected_rows}"
        )

    progress = (
        DEVELOPMENT_MASK_CACHE
        / "mask_cache_manifest_progress.csv"
    )

    if progress.is_file():
        progress_rows, progress_fields = read_csv(
            progress
        )

        if not required_fields.issubset(
            set(
                progress_fields
            )
        ):
            raise RuntimeError(
                "Progress mask manifest exists but "
                "is structurally invalid."
            )

        if len(
            progress_rows
        ) > expected_rows:
            raise RuntimeError(
                "Progress mask manifest contains "
                "more rows than the completed cache: "
                f"{len(progress_rows)} > {expected_rows}"
            )

    return preferred


def verify_development_mask_cache(
    case_state: Dict[str, Any],
) -> Dict[str, Any]:
    summary = read_json(
        DEVELOPMENT_MASK_SUMMARY
    )

    validation = read_json(
        DEVELOPMENT_MASK_VALIDATION
    )

    if validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Development mask-cache validation "
            "is not PASSED."
        )

    if validation.get(
        "issues"
    ) not in (
        [],
        None,
    ):
        raise RuntimeError(
            "Development mask-cache validation "
            "contains issues."
        )

    manifest_path = (
        discover_development_mask_manifest()
    )

    rows, fields = read_csv(
        manifest_path
    )

    counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    seen = set()

    for row in rows:
        split = normalize_split(
            row[
                "split"
            ]
        )

        case_key = row[
            "case_key"
        ]

        key = (
            split,
            case_key,
        )

        if key in seen:
            raise RuntimeError(
                "Duplicate development mask case: "
                f"{key}"
            )

        seen.add(
            key
        )

        counts[
            split
        ] += 1

        if split == "test":
            raise RuntimeError(
                "Test case entered development "
                "mask cache."
            )

        if case_key not in (
            case_state[
                "case_keys"
            ][
                split
            ]
        ):
            raise RuntimeError(
                "Mask-cache case/split mismatch: "
                f"{key}"
            )

    if counts != (
        EXPECTED_DEVELOPMENT_MASK_COUNTS
    ):
        raise RuntimeError(
            "Development mask-cache counts changed: "
            f"{counts}"
        )

    expected_pairs = {
        (
            split,
            case_key,
        )
        for split in [
            "train",
            "val",
        ]
        for case_key in (
            case_state[
                "case_keys"
            ][
                split
            ]
        )
    }

    if seen != expected_pairs:
        raise RuntimeError(
            "Development mask cache no longer "
            "covers exact Train/Validation cases."
        )

    return {
        "summary": summary,
        "validation": validation,
        "manifest_path": (
            manifest_path
        ),
        "manifest_fields": fields,
        "counts": counts,
        "hashes": {
            "mask_summary": (
                sha256_file(
                    DEVELOPMENT_MASK_SUMMARY
                )
            ),
            "mask_validation": (
                sha256_file(
                    DEVELOPMENT_MASK_VALIDATION
                )
            ),
            "mask_manifest": (
                sha256_file(
                    manifest_path
                )
            ),
        },
    }


# =============================================================================
# Paired schedule verification
# =============================================================================

def verify_reference_code_and_schedules(
    case_state: Dict[str, Any],
    triplet_state: Dict[str, Any],
) -> Dict[str, Any]:
    if sha256_file(
        REFERENCE_LOADER
    ) != (
        EXPECTED_REFERENCE_LOADER_SHA256
    ):
        raise RuntimeError(
            "Reference loader SHA256 changed."
        )

    if sha256_file(
        REFERENCE_TRAINER
    ) != (
        EXPECTED_REFERENCE_TRAINER_SHA256
    ):
        raise RuntimeError(
            "Reference trainer SHA256 changed."
        )

    if sha256_file(
        OLD_CASE_ORDER
    ) != (
        EXPECTED_CASE_ORDER_SHA256
    ):
        raise RuntimeError(
            "Paired case-order SHA256 changed."
        )

    if sha256_file(
        OLD_WINDOW_SCHEDULE
    ) != (
        EXPECTED_WINDOW_SCHEDULE_SHA256
    ):
        raise RuntimeError(
            "Paired window-schedule SHA256 changed."
        )

    case_order_rows, case_order_fields = (
        read_csv(
            OLD_CASE_ORDER
        )
    )

    required_case_order_fields = {
        "epoch",
        "order_index",
        "case_key",
    }

    if not required_case_order_fields.issubset(
        set(
            case_order_fields
        )
    ):
        raise RuntimeError(
            "Paired case-order schema changed."
        )

    if len(
        case_order_rows
    ) != EXPECTED_CASE_ORDER_ROWS:
        raise RuntimeError(
            "Paired case-order row count changed."
        )

    grouped_case_order: Dict[
        int,
        List[
            Tuple[
                int,
                str,
            ]
        ],
    ] = {}

    for row in case_order_rows:
        epoch = parse_int(
            row[
                "epoch"
            ],
            "case_order.epoch",
        )

        grouped_case_order.setdefault(
            epoch,
            [],
        ).append(
            (
                parse_int(
                    row[
                        "order_index"
                    ],
                    "case_order.order_index",
                ),
                row[
                    "case_key"
                ],
            )
        )

    if set(
        grouped_case_order
    ) != set(
        range(
            1,
            MAX_EPOCHS + 1,
        )
    ):
        raise RuntimeError(
            "Paired case-order epoch coverage changed."
        )

    train_case_keys = (
        case_state[
            "case_keys"
        ][
            "train"
        ]
    )

    for epoch, values in (
        grouped_case_order.items()
    ):
        values.sort(
            key=lambda item: item[
                0
            ]
        )

        orders = [
            order
            for order, _ in values
        ]

        if orders != list(
            range(
                EXPECTED_CASE_COUNTS[
                    "train"
                ]
            )
        ):
            raise RuntimeError(
                "Case-order indices changed for "
                f"epoch {epoch}."
            )

        epoch_cases = [
            case_key
            for _, case_key in values
        ]

        if set(
            epoch_cases
        ) != train_case_keys:
            raise RuntimeError(
                "Case order does not cover exact "
                f"Train split in epoch {epoch}."
            )

        if len(
            epoch_cases
        ) != len(
            set(
                epoch_cases
            )
        ):
            raise RuntimeError(
                "Duplicate Train case in case order."
            )

    schedule_rows, schedule_fields = (
        read_csv(
            OLD_WINDOW_SCHEDULE
        )
    )

    required_schedule_fields = {
        "epoch",
        "split",
        "case_key",
        "epoch_window_order",
        "source_window_order",
        "triplet_index",
        "previous_slice_index",
        "center_slice_index",
        "next_slice_index",
    }

    if not required_schedule_fields.issubset(
        set(
            schedule_fields
        )
    ):
        raise RuntimeError(
            "Paired window-schedule schema changed."
        )

    if len(
        schedule_rows
    ) != EXPECTED_COMBINED_SCHEDULE_ROWS:
        raise RuntimeError(
            "Paired window-schedule row count changed."
        )

    train_rows = 0
    val_rows = 0
    test_rows = 0

    grouped: Dict[
        Tuple[
            int,
            str,
            str,
        ],
        List[
            Tuple[
                int,
                int,
            ]
        ],
    ] = {}

    for row in schedule_rows:
        epoch = parse_int(
            row[
                "epoch"
            ],
            "schedule.epoch",
        )

        split = normalize_split(
            row[
                "split"
            ]
        )

        case_key = row[
            "case_key"
        ]

        if split == "test":
            test_rows += 1
            raise RuntimeError(
                "Test row entered paired schedule."
            )

        if case_key not in (
            case_state[
                "case_keys"
            ][
                split
            ]
        ):
            raise RuntimeError(
                "Schedule case/split mismatch: "
                f"{case_key}/{split}"
            )

        key = (
            epoch,
            split,
            case_key,
        )

        grouped.setdefault(
            key,
            [],
        ).append(
            (
                parse_int(
                    row[
                        "epoch_window_order"
                    ],
                    "schedule.epoch_window_order",
                ),
                parse_int(
                    row[
                        "triplet_index"
                    ],
                    "schedule.triplet_index",
                ),
            )
        )

        if split == "train":
            if not (
                1 <= epoch <= MAX_EPOCHS
            ):
                raise RuntimeError(
                    "Invalid Train schedule epoch."
                )

            train_rows += 1
        else:
            if epoch != 0:
                raise RuntimeError(
                    "Validation schedule epoch "
                    "must be zero."
                )

            val_rows += 1

    if train_rows != EXPECTED_TRAIN_SCHEDULE_ROWS:
        raise RuntimeError(
            "Total Train schedule rows changed."
        )

    if val_rows != EXPECTED_VALIDATION_SCHEDULE_ROWS:
        raise RuntimeError(
            "Validation schedule rows changed."
        )

    if test_rows != 0:
        raise RuntimeError(
            "Test rows found in paired schedule."
        )

    for key, values in (
        grouped.items()
    ):
        values.sort(
            key=lambda item: item[
                0
            ]
        )

        orders = [
            order
            for order, _ in values
        ]

        if orders != list(
            range(
                len(
                    values
                )
            )
        ):
            raise RuntimeError(
                "Non-contiguous schedule window order: "
                f"{key}"
            )

        triplet_indices = [
            triplet_index
            for _, triplet_index in values
        ]

        if len(
            triplet_indices
        ) != len(
            set(
                triplet_indices
            )
        ):
            raise RuntimeError(
                "Duplicate triplet inside case/epoch: "
                f"{key}"
            )

        epoch, split, case_key = key

        if split == "train":
            if len(
                values
            ) != TRAIN_WINDOWS_PER_CASE_PER_EPOCH:
                raise RuntimeError(
                    "Train windows/case/epoch changed: "
                    f"{key}={len(values)}"
                )
        else:
            available = (
                triplet_state[
                    "case_triplet_counts"
                ][
                    (
                        "val",
                        case_key,
                    )
                ]
            )

            expected_selected = min(
                REQUESTED_WINDOWS,
                available,
            )

            if len(
                values
            ) != expected_selected:
                raise RuntimeError(
                    "Validation selected-window count "
                    f"changed for {case_key}: "
                    f"{len(values)} != {expected_selected}"
                )

    scheduled_val_cases = {
        case_key
        for (
            epoch,
            split,
            case_key,
        ) in grouped
        if (
            epoch == 0
            and split == "val"
        )
    }

    if scheduled_val_cases != (
        case_state[
            "case_keys"
        ][
            "val"
        ]
    ):
        raise RuntimeError(
            "Validation schedule does not cover "
            "the exact Validation split."
        )

    return {
        "case_order_rows": len(
            case_order_rows
        ),
        "train_schedule_rows": (
            train_rows
        ),
        "validation_schedule_rows": (
            val_rows
        ),
        "combined_schedule_rows": len(
            schedule_rows
        ),
        "test_schedule_rows": (
            test_rows
        ),
        "hashes": {
            "reference_loader": (
                EXPECTED_REFERENCE_LOADER_SHA256
            ),
            "reference_trainer": (
                EXPECTED_REFERENCE_TRAINER_SHA256
            ),
            "paired_case_order": (
                EXPECTED_CASE_ORDER_SHA256
            ),
            "paired_window_schedule": (
                EXPECTED_WINDOW_SCHEDULE_SHA256
            ),
        },
    }


# =============================================================================
# Protocol derivation
# =============================================================================

def build_gradient_contract(
    policy_state: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows = []

    for policy_row in (
        policy_state[
            "policy_rows"
        ]
    ):
        target = policy_row[
            "target"
        ]

        rows.append(
            {
                "target_index": (
                    parse_int(
                        policy_row[
                            "target_index"
                        ],
                        (
                            target
                            + ".target_index"
                        ),
                    )
                ),
                "target": target,
                "role": (
                    policy_row[
                        "role"
                    ]
                ),
                "loss_mode": (
                    policy_row[
                        "loss_mode"
                    ]
                ),
                "direct_gradient_enabled": 1,
                "train_positive": (
                    parse_int(
                        policy_row[
                            "train_positive"
                        ],
                        (
                            target
                            + ".train_positive"
                        ),
                    )
                ),
                "train_negative": (
                    parse_int(
                        policy_row[
                            "train_negative"
                        ],
                        (
                            target
                            + ".train_negative"
                        ),
                    )
                ),
                "train_unlabeled": (
                    parse_int(
                        policy_row[
                            "train_unlabeled"
                        ],
                        (
                            target
                            + ".train_unlabeled"
                        ),
                    )
                ),
                "val_positive": (
                    parse_int(
                        policy_row[
                            "val_positive"
                        ],
                        (
                            target
                            + ".val_positive"
                        ),
                    )
                ),
                "val_negative": (
                    parse_int(
                        policy_row[
                            "val_negative"
                        ],
                        (
                            target
                            + ".val_negative"
                        ),
                    )
                ),
                "val_unlabeled": (
                    parse_int(
                        policy_row[
                            "val_unlabeled"
                        ],
                        (
                            target
                            + ".val_unlabeled"
                        ),
                    )
                ),
                "positive_class_weight": (
                    policy_row[
                        "positive_class_weight"
                    ]
                ),
                "pu_primary_scenario": (
                    policy_row[
                        "pu_primary_scenario"
                    ]
                ),
                "pu_primary_class_prior": (
                    policy_row[
                        "pu_primary_class_prior"
                    ]
                ),
                "checkpoint_metric_eligible": (
                    parse_int(
                        policy_row[
                            "checkpoint_metric_eligible"
                        ],
                        (
                            target
                            + ".checkpoint_metric_eligible"
                        ),
                    )
                ),
                "threshold_eligible": (
                    parse_int(
                        policy_row[
                            "threshold_eligible"
                        ],
                        (
                            target
                            + ".threshold_eligible"
                        ),
                    )
                ),
                "test_reporting_mode": (
                    policy_row[
                        "test_reporting_mode"
                    ]
                ),
                "support_warning": (
                    policy_row[
                        "support_warning"
                    ]
                ),
                "not_mentioned_used_as_confirmed_negative": 0,
                "test_support_used_for_training": 0,
                "test_support_used_for_checkpoint_selection": 0,
                "test_support_used_for_thresholds": 0,
            }
        )

    if len(
        rows
    ) != EXPECTED_TARGETS:
        raise RuntimeError(
            "Gradient contract does not contain "
            "17 active targets."
        )

    if sum(
        int(
            row[
                "direct_gradient_enabled"
            ]
        )
        for row in rows
    ) != EXPECTED_TARGETS:
        raise RuntimeError(
            "Gradient contract disables an "
            "active output."
        )

    return rows


def build_protocol_documents(
    policy_state: Dict[str, Any],
    case_state: Dict[str, Any],
    triplet_state: Dict[str, Any],
    mask_state: Dict[str, Any],
    schedule_state: Dict[str, Any],
) -> Dict[str, Any]:
    gradient_rows = (
        build_gradient_contract(
            policy_state
        )
    )

    schedule_summary_rows = [
        {
            "schedule_component": (
                "pairing_seed"
            ),
            "value": PAIRING_SEED,
            "unit_or_semantics": (
                "fixed_integer"
            ),
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "maximum_epochs"
            ),
            "value": MAX_EPOCHS,
            "unit_or_semantics": "epochs",
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "train_cases_per_epoch"
            ),
            "value": EXPECTED_CASE_COUNTS[
                "train"
            ],
            "unit_or_semantics": (
                "unique_cases"
            ),
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "train_windows_per_case_per_epoch"
            ),
            "value": (
                TRAIN_WINDOWS_PER_CASE_PER_EPOCH
            ),
            "unit_or_semantics": (
                "deterministic_cyclic_"
                "rotation_no_duplicates_"
                "within_case_epoch"
            ),
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "train_windows_per_epoch"
            ),
            "value": (
                EXPECTED_CASE_COUNTS[
                    "train"
                ]
                * TRAIN_WINDOWS_PER_CASE_PER_EPOCH
            ),
            "unit_or_semantics": (
                "window_rows"
            ),
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "validation_cases"
            ),
            "value": EXPECTED_CASE_COUNTS[
                "val"
            ],
            "unit_or_semantics": (
                "unique_cases"
            ),
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "validation_windows"
            ),
            "value": VALIDATION_WINDOWS,
            "unit_or_semantics": (
                "all_locked_windows_up_to_32"
            ),
            "source_sha256": "",
        },
        {
            "schedule_component": (
                "case_order_rows"
            ),
            "value": (
                schedule_state[
                    "case_order_rows"
                ]
            ),
            "unit_or_semantics": "rows",
            "source_sha256": (
                EXPECTED_CASE_ORDER_SHA256
            ),
        },
        {
            "schedule_component": (
                "combined_window_schedule_rows"
            ),
            "value": (
                schedule_state[
                    "combined_schedule_rows"
                ]
            ),
            "unit_or_semantics": "rows",
            "source_sha256": (
                EXPECTED_WINDOW_SCHEDULE_SHA256
            ),
        },
        {
            "schedule_component": (
                "test_schedule_rows"
            ),
            "value": 0,
            "unit_or_semantics": (
                "must_remain_zero"
            ),
            "source_sha256": "",
        },
    ]

    checkpoint_contract = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "selection_scope": (
            "validation_only"
        ),
        "main_metric": {
            "name": (
                "unweighted_macro_balanced_accuracy"
            ),
            "eligible_targets": (
                CHECKPOINT_TARGETS
            ),
            "target_count": len(
                CHECKPOINT_TARGETS
            ),
            "per_target_threshold_method": (
                "youden_j_on_validation_only"
            ),
            "higher_is_better": True,
        },
        "tie_break_protocol": {
            "main_metric_tie_tolerance": (
                CHECKPOINT_TIE_TOLERANCE
            ),
            "tie_break_1": (
                "higher_primary_mean_"
                "balanced_accuracy"
            ),
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "tie_break_2": (
                "higher_macro_auroc_over_"
                "checkpoint_targets"
            ),
            "tie_break_3": (
                "earlier_epoch"
            ),
        },
        "early_stopping": {
            "monitor": (
                "validation_unweighted_macro_"
                "balanced_accuracy"
            ),
            "minimum_epoch": (
                MIN_EPOCHS_BEFORE_EARLY_STOP
            ),
            "patience": (
                EARLY_STOPPING_PATIENCE
            ),
            "minimum_delta": (
                EARLY_STOPPING_MIN_DELTA
            ),
        },
        "primary_targets_are_the_sole_metric": (
            False
        ),
        "test_cases_used": 0,
        "case_level_test_labels_read": False,
        "test_performance_used": False,
        "test_threshold_search": False,
    }

    promotion_rule = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "comparison": (
            "Arm_B_HU_plus_R231_2D_r5_mask "
            "minus Arm_A_HU_only"
        ),
        "selection_scope": (
            "validation_only"
        ),
        "main_condition": {
            "metric": (
                "unweighted_macro_balanced_"
                "accuracy_over_checkpoint_targets"
            ),
            "minimum_delta": (
                MINIMUM_MASK_MACRO_DELTA
            ),
            "operator": (
                "greater_than_or_equal"
            ),
        },
        "primary_safety_conditions": {
            "targets": PRIMARY_TARGETS,
            "maximum_allowed_drop_per_target": (
                MAXIMUM_PRIMARY_TARGET_DROP
            ),
        },
        "decision_logic": (
            "PROMOTE_HU_PLUS_MASK only when "
            "the macro condition and both "
            "primary safety conditions pass; "
            "otherwise retain HU-only."
        ),
        "test_performance_used": False,
        "report_text_used": False,
    }

    protocol = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "CANONICAL_PROTOCOL_CONTENT_VALIDATED"
        ),
        "purpose": (
            "Corrected sequential paired "
            "end-to-end 2.5D Validation ablation "
            "under the canonical 17-active policy."
        ),
        "arms": {
            "A_hu_only": {
                "input_channels": 3,
                "input": (
                    "HU triplet z-1,z,z+1"
                ),
                "run_directory": str(
                    PLANNED_RUN_ROOT
                    / "arm_A_hu_only"
                ),
            },
            "B_hu_plus_mask": {
                "input_channels": 6,
                "input": (
                    "HU triplet plus aligned "
                    "R231 slice-wise 2D-r5 "
                    "mask triplet"
                ),
                "initial_mask_channel_weights": (
                    "zeros"
                ),
                "run_directory": str(
                    PLANNED_RUN_ROOT
                    / "arm_B_hu_plus_mask"
                ),
            },
        },
        "execution": {
            "mode": (
                "sequential_arms_to_avoid_"
                "simultaneous_mps_memory_pressure"
            ),
            "pairing_seed": PAIRING_SEED,
            "shared_initialization": (
                "One ImageNet EfficientNet-B3 "
                "plus Gated Attention-MIL and "
                "17-head state; Arm B copies "
                "the three HU input-channel "
                "weights and appends three "
                "zero mask-channel weights."
            ),
            "shared_case_order": True,
            "shared_window_schedule": True,
            "shared_optimizer_protocol": True,
            "shared_epoch_budget": True,
            "previous_checkpoint_used": False,
            "feature_cache_used": False,
        },
        "data": {
            "train_cases": (
                EXPECTED_CASE_COUNTS[
                    "train"
                ]
            ),
            "validation_cases": (
                EXPECTED_CASE_COUNTS[
                    "val"
                ]
            ),
            "test_cases": 0,
            "image_size": [
                384,
                384,
            ],
            "requested_windows": (
                REQUESTED_WINDOWS
            ),
            "train_windows_per_case_per_epoch": (
                TRAIN_WINDOWS_PER_CASE_PER_EPOCH
            ),
            "train_windows_per_epoch": (
                EXPECTED_CASE_COUNTS[
                    "train"
                ]
                * TRAIN_WINDOWS_PER_CASE_PER_EPOCH
            ),
            "train_sampling": (
                "deterministic_cyclic_rotation_"
                "over_locked_triplets"
            ),
            "validation_windows": (
                VALIDATION_WINDOWS
            ),
            "validation_sampling": (
                "all_deterministic_locked_windows_"
                "up_to_32"
            ),
            "augmentation": (
                "disabled_for_controlled_ablation"
            ),
            "case_manifest_sha256": (
                case_state[
                    "sha256"
                ]
            ),
            "valid_triplets_sha256": (
                triplet_state[
                    "sha256"
                ]
            ),
            "development_mask_manifest": str(
                mask_state[
                    "manifest_path"
                ]
            ),
            "development_mask_counts": (
                mask_state[
                    "counts"
                ]
            ),
        },
        "architecture": {
            "backbone": (
                "torchvision EfficientNet-B3"
            ),
            "backbone_initialization": (
                "ImageNet pretrained weights"
            ),
            "fully_trainable_backbone": True,
            "mil": (
                "Gated Attention-MIL"
            ),
            "feature_dim": 1536,
            "projection_dim": 512,
            "attention_dim": 128,
            "independent_output_heads": 17,
            "batch_normalization_running_stats": (
                "frozen_during_optimization"
            ),
            "batch_normalization_affine_weights": (
                "trainable"
            ),
            "stochastic_depth": (
                "disabled_by_deterministic_eval_"
                "behavior_during_optimization"
            ),
            "gradient_checkpointing": (
                "explicit_torchvision_feature_"
                "block_checkpointing"
            ),
        },
        "loss": {
            "target_order": TARGET_ORDER,
            "masked_bce_targets": (
                EXPECTED_MASKED_BCE
            ),
            "nnpu_targets": EXPECTED_NNPU,
            "disabled_targets": 0,
            "all_17_heads_direct_gradient": True,
            "mosaic_attenuation_active_nnpu": True,
            "masked_bce_positive_weights": (
                "read_from_canonical_policy"
            ),
            "nnpu_class_priors": (
                "central_scenario_from_"
                "canonical_policy"
            ),
            "nnpu_implementation": (
                "exact_two_pass_logit_gradient_"
                "over_effective_8_case_batch"
            ),
            "not_mentioned_used_as_confirmed_"
            "negative_for_nnpu": False,
            "pu_weight_schedule": (
                PU_WEIGHT_SCHEDULE
            ),
        },
        "optimization": {
            "optimizer": "AdamW",
            "case_batch_size": (
                CASE_BATCH_SIZE
            ),
            "gradient_accumulation_cases": (
                GRADIENT_ACCUMULATION_CASES
            ),
            "effective_cases_per_update": (
                EFFECTIVE_CASES_PER_UPDATE
            ),
            "optimizer_steps_per_epoch": (
                OPTIMIZER_STEPS_PER_EPOCH
            ),
            "backbone_learning_rate": (
                BACKBONE_LR
            ),
            "mil_head_learning_rate": (
                MIL_HEAD_LR
            ),
            "weight_decay": (
                WEIGHT_DECAY
            ),
            "gradient_clip_norm": (
                GRADIENT_CLIP_NORM
            ),
            "scheduler": {
                "name": (
                    "ReduceLROnPlateau"
                ),
                "mode": "max",
                "factor": (
                    SCHEDULER_FACTOR
                ),
                "patience": (
                    SCHEDULER_PATIENCE
                ),
                "minimum_learning_rate": (
                    SCHEDULER_MIN_LR
                ),
            },
            "mixed_precision": False,
            "dataloader_workers": 0,
        },
        "epochs": {
            "maximum": MAX_EPOCHS,
            "minimum_before_early_stop": (
                MIN_EPOCHS_BEFORE_EARLY_STOP
            ),
            "early_stopping_patience": (
                EARLY_STOPPING_PATIENCE
            ),
            "early_stopping_min_delta": (
                EARLY_STOPPING_MIN_DELTA
            ),
            "pu_weight_schedule": (
                PU_WEIGHT_SCHEDULE
            ),
        },
        "validation_and_selection": (
            checkpoint_contract
        ),
        "promotion_rule": (
            promotion_rule
        ),
        "paired_schedules": {
            "case_order_sha256": (
                EXPECTED_CASE_ORDER_SHA256
            ),
            "window_schedule_sha256": (
                EXPECTED_WINDOW_SCHEDULE_SHA256
            ),
            "case_order_rows": (
                schedule_state[
                    "case_order_rows"
                ]
            ),
            "combined_window_schedule_rows": (
                schedule_state[
                    "combined_schedule_rows"
                ]
            ),
            "shared_by_arms": True,
        },
        "planned_outputs": {
            "run_root": str(
                PLANNED_RUN_ROOT
            ),
            "shared_initialization": str(
                PLANNED_RUN_ROOT
                / "shared_initialization"
                / "paired_initial_state.pt"
            ),
            "arm_A_best_checkpoint": str(
                PLANNED_RUN_ROOT
                / "arm_A_hu_only"
                / "checkpoints"
                / "best_checkpoint.pt"
            ),
            "arm_B_best_checkpoint": str(
                PLANNED_RUN_ROOT
                / "arm_B_hu_plus_mask"
                / "checkpoints"
                / "best_checkpoint.pt"
            ),
            "comparison_decision": str(
                PLANNED_RUN_ROOT
                / "comparison"
                / "mask_promotion_decision.json"
            ),
        },
        "compliance": {
            "training_run_by_this_builder": False,
            "model_inference_run": False,
            "image_data_read": False,
            "report_text_read": False,
            "case_level_test_labels_read": False,
            "test_cases_in_schedule": 0,
            "test_performance_used_for_training": (
                False
            ),
            "test_performance_used_for_checkpoint_"
            "selection": False,
            "test_performance_used_for_thresholds": (
                False
            ),
            "existing_model_artifacts_modified": (
                False
            ),
            "canonical_policy_modified": False,
        },
    }

    return {
        "gradient_rows": gradient_rows,
        "schedule_summary_rows": (
            schedule_summary_rows
        ),
        "checkpoint_contract": (
            checkpoint_contract
        ),
        "promotion_rule": promotion_rule,
        "protocol": protocol,
    }


# =============================================================================
# Preflight
# =============================================================================

def build_preflight_state() -> Dict[str, Any]:
    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Canonical corrected 2.5D protocol "
            "release already exists. Do not overwrite: "
            f"{RELEASE_ROOT}"
        )

    if CURRENT_POINTER.exists():
        raise RuntimeError(
            "Canonical corrected 2.5D protocol "
            "pointer already exists. Do not overwrite: "
            f"{CURRENT_POINTER}"
        )

    if PLANNED_RUN_ROOT.exists():
        raise RuntimeError(
            "Planned corrected paired-training "
            "run root already exists. Inspect before "
            f"continuing: {PLANNED_RUN_ROOT}"
        )

    policy_state = (
        verify_policy_release()
    )

    case_state = (
        verify_case_manifest()
    )

    triplet_state = (
        verify_valid_triplets(
            case_state
        )
    )

    mask_state = (
        verify_development_mask_cache(
            case_state
        )
    )

    schedule_state = (
        verify_reference_code_and_schedules(
            case_state=case_state,
            triplet_state=triplet_state,
        )
    )

    documents = (
        build_protocol_documents(
            policy_state=policy_state,
            case_state=case_state,
            triplet_state=triplet_state,
            mask_state=mask_state,
            schedule_state=schedule_state,
        )
    )

    mps_available = bool(
        hasattr(
            torch.backends,
            "mps",
        )
        and torch.backends.mps.is_available()
    )

    if not mps_available:
        raise RuntimeError(
            "MPS is required by the corrected "
            "paired 2.5D production protocol."
        )

    free_disk_bytes = (
        shutil.disk_usage(
            ROOT
        ).free
    )

    free_disk_gib = (
        free_disk_bytes
        / (
            1024 ** 3
        )
    )

    if free_disk_gib < (
        MINIMUM_FREE_DISK_GIB
    ):
        raise RuntimeError(
            "Insufficient free disk for paired "
            f"training: {free_disk_gib:.3f} GiB"
        )

    source_hashes = {
        **policy_state[
            "hashes"
        ],
        "case_manifest": (
            case_state[
                "sha256"
            ]
        ),
        "valid_triplets": (
            triplet_state[
                "sha256"
            ]
        ),
        **mask_state[
            "hashes"
        ],
        **schedule_state[
            "hashes"
        ],
        "builder_script": (
            sha256_file(
                Path(
                    __file__
                )
            )
        ),
    }

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED_AWAITING_CANONICAL_"
            "CORRECTED_25D_PAIRED_PROTOCOL_BUILD"
        ),
        "issues": [],
        "canonical_policy_lock_sha256": (
            EXPECTED_POLICY_LOCK_SHA256
        ),
        "data": {
            "train_cases": (
                EXPECTED_CASE_COUNTS[
                    "train"
                ]
            ),
            "validation_cases": (
                EXPECTED_CASE_COUNTS[
                    "val"
                ]
            ),
            "test_cases_in_protocol": 0,
            "valid_triplets": (
                EXPECTED_VALID_TRIPLET_COUNTS
            ),
            "development_mask_counts": (
                mask_state[
                    "counts"
                ]
            ),
        },
        "arms": {
            "A": "HU-only 3-channel",
            "B": (
                "HU + R231 2D-r5 mask "
                "6-channel"
            ),
        },
        "loss": {
            "targets": 17,
            "masked_bce": 10,
            "nnpu": 7,
            "disabled": 0,
            "mosaic_active_nnpu": True,
            "all_heads_direct_gradient": True,
        },
        "schedule": {
            "pairing_seed": (
                PAIRING_SEED
            ),
            "maximum_epochs": (
                MAX_EPOCHS
            ),
            "train_windows_per_case_per_epoch": (
                TRAIN_WINDOWS_PER_CASE_PER_EPOCH
            ),
            "train_windows_per_epoch": (
                EXPECTED_CASE_COUNTS[
                    "train"
                ]
                * TRAIN_WINDOWS_PER_CASE_PER_EPOCH
            ),
            "validation_windows": (
                VALIDATION_WINDOWS
            ),
            "case_order_rows": (
                schedule_state[
                    "case_order_rows"
                ]
            ),
            "combined_window_schedule_rows": (
                schedule_state[
                    "combined_schedule_rows"
                ]
            ),
            "case_order_sha256": (
                EXPECTED_CASE_ORDER_SHA256
            ),
            "window_schedule_sha256": (
                EXPECTED_WINDOW_SCHEDULE_SHA256
            ),
        },
        "selection": {
            "main_metric": (
                "unweighted_macro_balanced_"
                "accuracy"
            ),
            "checkpoint_targets": (
                CHECKPOINT_TARGETS
            ),
            "primary_targets_sole_metric": (
                False
            ),
            "primary_targets_tie_break": (
                True
            ),
            "threshold_targets": (
                CHECKPOINT_TARGETS
            ),
            "test_performance_used": False,
        },
        "promotion": {
            "minimum_macro_delta": (
                MINIMUM_MASK_MACRO_DELTA
            ),
            "maximum_primary_drop": (
                MAXIMUM_PRIMARY_TARGET_DROP
            ),
            "test_performance_used": False,
        },
        "environment": {
            "python": (
                sys.version.split()[
                    0
                ]
            ),
            "torch": (
                torch.__version__
            ),
            "mps_available": (
                mps_available
            ),
            "free_disk_gib": (
                free_disk_gib
            ),
        },
        "source_hashes": (
            source_hashes
        ),
        "planned_release": str(
            RELEASE_ROOT
        ),
        "planned_run_root": str(
            PLANNED_RUN_ROOT
        ),
        "training_run": False,
        "image_data_read": False,
        "report_text_read": False,
        "case_level_test_labels_read": False,
        "test_cases_in_schedule": 0,
        "test_performance_used": False,
        "existing_model_artifacts_modified": False,
        "canonical_policy_modified": False,
        "next_action": (
            "RUN_CANONICAL_CORRECTED_25D_"
            "PAIRED_PROTOCOL_BUILD"
        ),
    }

    return {
        "summary": summary,
        "policy_state": policy_state,
        "case_state": case_state,
        "triplet_state": triplet_state,
        "mask_state": mask_state,
        "schedule_state": (
            schedule_state
        ),
        "documents": documents,
    }


def write_or_reuse_preflight(
    state: Dict[str, Any],
) -> None:
    summary = state[
        "summary"
    ]

    if PREFLIGHT_ROOT.exists():
        if not PREFLIGHT_SUMMARY.is_file():
            raise RuntimeError(
                "Preflight root exists without "
                f"summary: {PREFLIGHT_ROOT}"
            )

        existing = read_json(
            PREFLIGHT_SUMMARY
        )

        if existing.get(
            "status"
        ) != summary[
            "status"
        ]:
            raise RuntimeError(
                "Existing corrected 2.5D protocol "
                "preflight is not PASSED."
            )

        if existing.get(
            "source_hashes"
        ) != summary[
            "source_hashes"
        ]:
            raise RuntimeError(
                "Existing corrected 2.5D protocol "
                "preflight was created from "
                "different dependencies."
            )

        print(
            "Existing matching PASSED corrected "
            "2.5D protocol preflight reused: "
            f"{PREFLIGHT_SUMMARY}"
        )

        return

    scripts_root = (
        PREFLIGHT_ROOT
        / "scripts"
    )

    scripts_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    shutil.copy2(
        Path(
            __file__
        ),
        scripts_root
        / Path(
            __file__
        ).name,
    )

    atomic_write_json(
        PREFLIGHT_SUMMARY,
        summary,
    )

    hash_rows = [
        {
            "artifact": key,
            "sha256": value,
        }
        for key, value in (
            summary[
                "source_hashes"
            ].items()
        )
    ]

    atomic_write_csv(
        PREFLIGHT_HASHES,
        hash_rows,
        [
            "artifact",
            "sha256",
        ],
    )


def print_preflight_summary(
    summary: Dict[str, Any],
) -> None:
    print()
    print("=" * 128)
    print(
        " Phase 4 — Corrected Paired 2.5D "
        "Training Protocol Preflight v1"
    )
    print("=" * 128)
    print(
        "Status                          : "
        f"{summary['status']}"
    )
    print(
        "Canonical policy lock SHA256    : "
        f"{summary['canonical_policy_lock_sha256']}"
    )
    print(
        "Train / Validation / Test       : "
        f"{summary['data']['train_cases']} / "
        f"{summary['data']['validation_cases']} / "
        f"{summary['data']['test_cases_in_protocol']}"
    )
    print(
        "Arms                            : "
        "HU-only 3ch / HU+Mask 6ch"
    )
    print(
        "Execution                       : "
        "sequential, shared initialization"
    )
    print(
        "Active outputs                  : "
        f"{summary['loss']['targets']}"
    )
    print(
        "Loss modes                      : "
        f"{summary['loss']['masked_bce']} masked BCE / "
        f"{summary['loss']['nnpu']} nnPU / "
        f"{summary['loss']['disabled']} disabled"
    )
    print(
        "Mosaic loss / direct gradient   : "
        "nnPU / true"
    )
    print(
        "Train windows/case/epoch        : "
        f"{summary['schedule']['train_windows_per_case_per_epoch']}"
    )
    print(
        "Train windows per epoch         : "
        f"{summary['schedule']['train_windows_per_epoch']}"
    )
    print(
        "Validation windows              : "
        f"{summary['schedule']['validation_windows']}"
    )
    print(
        "Maximum epochs                  : "
        f"{summary['schedule']['maximum_epochs']}"
    )
    print(
        "Pairing seed                    : "
        f"{summary['schedule']['pairing_seed']}"
    )
    print(
        "Case-order rows                 : "
        f"{summary['schedule']['case_order_rows']}"
    )
    print(
        "Window-schedule rows            : "
        f"{summary['schedule']['combined_window_schedule_rows']}"
    )
    print(
        "Checkpoint metric targets       : "
        f"{len(summary['selection']['checkpoint_targets'])}"
    )
    print(
        "Checkpoint target set           : "
        + ", ".join(
            summary[
                "selection"
            ][
                "checkpoint_targets"
            ]
        )
    )
    print(
        "Primary targets sole metric     : false"
    )
    print(
        "Primary targets tie-break       : true"
    )
    print(
        "Mask promotion rule             : "
        "macro delta >= 0.005; "
        "no primary drop > 0.01"
    )
    print(
        "MPS available                   : "
        f"{str(summary['environment']['mps_available']).lower()}"
    )
    print(
        "Free disk                       : "
        f"{summary['environment']['free_disk_gib']:.3f} GiB"
    )
    print(
        "Previous checkpoint used        : false"
    )
    print(
        "Feature cache used              : false"
    )
    print(
        "Training run                    : false"
    )
    print(
        "Images read                     : false"
    )
    print(
        "Report text read                : false"
    )
    print(
        "Case-level Test labels read     : false"
    )
    print(
        "Test cases in schedule          : 0"
    )
    print(
        "Test performance used           : false"
    )
    print(
        "Preflight summary               : "
        f"{PREFLIGHT_SUMMARY}"
    )
    print(
        "Decision                         : "
        "PASSED_AWAITING_CANONICAL_"
        "CORRECTED_25D_PAIRED_PROTOCOL_BUILD"
    )
    print("=" * 128)


# =============================================================================
# Canonical release build
# =============================================================================

def copy_dependency(
    source: Path,
    destination: Path,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source,
        destination,
    )


def build_canonical_release(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Corrected 2.5D protocol release "
            f"already exists: {RELEASE_ROOT}"
        )

    if CURRENT_POINTER.exists():
        raise RuntimeError(
            "Corrected 2.5D protocol pointer "
            f"already exists: {CURRENT_POINTER}"
        )

    if PLANNED_RUN_ROOT.exists():
        raise RuntimeError(
            "Planned paired-training run root "
            f"already exists: {PLANNED_RUN_ROOT}"
        )

    PROTOCOL_RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=(
                ".corrected_25d_paired_"
                "protocol_v1_build_"
            ),
            dir=str(
                PROTOCOL_RELEASES_ROOT
            ),
        )
    )

    try:
        documents = state[
            "documents"
        ]

        protocol_path = (
            temporary_root
            / PROTOCOL_JSON_REL
        )

        gradient_path = (
            temporary_root
            / GRADIENT_CONTRACT_REL
        )

        schedule_summary_path = (
            temporary_root
            / SCHEDULE_SUMMARY_REL
        )

        checkpoint_path = (
            temporary_root
            / CHECKPOINT_CONTRACT_REL
        )

        promotion_path = (
            temporary_root
            / PROMOTION_RULE_REL
        )

        case_order_path = (
            temporary_root
            / CASE_ORDER_REL
        )

        window_schedule_path = (
            temporary_root
            / WINDOW_SCHEDULE_REL
        )

        release_summary_path = (
            temporary_root
            / RELEASE_SUMMARY_REL
        )

        lock_manifest_path = (
            temporary_root
            / LOCK_MANIFEST_REL
        )

        script_copy = (
            temporary_root
            / SCRIPT_REL
        )

        atomic_write_json(
            protocol_path,
            documents[
                "protocol"
            ],
        )

        atomic_write_csv(
            gradient_path,
            documents[
                "gradient_rows"
            ],
            list(
                documents[
                    "gradient_rows"
                ][
                    0
                ].keys()
            ),
        )

        atomic_write_csv(
            schedule_summary_path,
            documents[
                "schedule_summary_rows"
            ],
            list(
                documents[
                    "schedule_summary_rows"
                ][
                    0
                ].keys()
            ),
        )

        atomic_write_json(
            checkpoint_path,
            documents[
                "checkpoint_contract"
            ],
        )

        atomic_write_json(
            promotion_path,
            documents[
                "promotion_rule"
            ],
        )

        copy_dependency(
            OLD_CASE_ORDER,
            case_order_path,
        )

        copy_dependency(
            OLD_WINDOW_SCHEDULE,
            window_schedule_path,
        )

        copy_dependency(
            Path(
                __file__
            ),
            script_copy,
        )

        for source in [
            POLICY_POINTER,
            POLICY_LOCK_MANIFEST,
            POLICY_CSV,
            POLICY_JSON,
            PU_SCENARIOS_CSV,
            VALIDATION_ELIGIBILITY_CSV,
            POLICY_CHECKPOINT_PROTOCOL,
        ]:
            copy_dependency(
                source,
                (
                    temporary_root
                    / POLICY_DEPENDENCY_REL
                    / source.name
                ),
            )

        for source in [
            CASE_MANIFEST,
            VALID_TRIPLETS,
            DEVELOPMENT_MASK_SUMMARY,
            DEVELOPMENT_MASK_VALIDATION,
            state[
                "mask_state"
            ][
                "manifest_path"
            ],
        ]:
            copy_dependency(
                source,
                (
                    temporary_root
                    / DATA_DEPENDENCY_REL
                    / source.name
                ),
            )

        copy_dependency(
            REFERENCE_LOADER,
            (
                temporary_root
                / REFERENCE_CODE_REL
                / REFERENCE_LOADER.name
            ),
        )

        copy_dependency(
            REFERENCE_TRAINER,
            (
                temporary_root
                / REFERENCE_CODE_REL
                / REFERENCE_TRAINER.name
            ),
        )

        release_summary = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": "CANONICAL",
            "release_role": (
                "Corrected paired 2.5D "
                "training/selection contract "
                "for 17 active outputs"
            ),
            "canonical_policy_lock_sha256": (
                EXPECTED_POLICY_LOCK_SHA256
            ),
            "counts": {
                "train_cases": 1393,
                "validation_cases": 298,
                "test_cases_in_protocol": 0,
                "active_outputs": 17,
                "masked_bce_targets": 10,
                "nnpu_targets": 7,
                "disabled_targets": 0,
                "checkpoint_targets": 4,
                "maximum_epochs": 12,
                "train_windows_per_case_per_epoch": 8,
                "validation_windows": 9436,
            },
            "checkpoint_targets": (
                CHECKPOINT_TARGETS
            ),
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "source_hashes": (
                state[
                    "summary"
                ][
                    "source_hashes"
                ]
            ),
            "outputs": {
                "protocol": (
                    PROTOCOL_JSON_REL.as_posix()
                ),
                "gradient_contract": (
                    GRADIENT_CONTRACT_REL.as_posix()
                ),
                "schedule_summary": (
                    SCHEDULE_SUMMARY_REL.as_posix()
                ),
                "checkpoint_contract": (
                    CHECKPOINT_CONTRACT_REL.as_posix()
                ),
                "promotion_rule": (
                    PROMOTION_RULE_REL.as_posix()
                ),
                "case_order": (
                    CASE_ORDER_REL.as_posix()
                ),
                "window_schedule": (
                    WINDOW_SCHEDULE_REL.as_posix()
                ),
            },
            "compliance": {
                "all_17_outputs_receive_direct_gradient": (
                    True
                ),
                "mosaic_attenuation_active_nnpu": (
                    True
                ),
                "previous_checkpoint_used": (
                    False
                ),
                "feature_cache_used": False,
                "training_run": False,
                "image_data_read": False,
                "report_text_read": False,
                "case_level_test_labels_read": (
                    False
                ),
                "test_cases_in_schedule": 0,
                "test_performance_used": False,
                "existing_model_artifacts_modified": (
                    False
                ),
                "canonical_policy_modified": (
                    False
                ),
            },
            "next_action": (
                "BUILD_AND_SMOKE_CORRECTED_"
                "2P5D_PAIRED_PRODUCTION_TRAINER"
            ),
        }

        atomic_write_json(
            release_summary_path,
            release_summary,
        )

        files_to_lock = sorted(
            [
                path
                for path in (
                    temporary_root.rglob(
                        "*"
                    )
                )
                if (
                    path.is_file()
                    and path
                    != lock_manifest_path
                )
            ],
            key=lambda path: (
                path.relative_to(
                    temporary_root
                ).as_posix()
            ),
        )

        lock_rows = [
            {
                "relative_path": (
                    path.relative_to(
                        temporary_root
                    ).as_posix()
                ),
                "bytes": int(
                    path.stat().st_size
                ),
                "sha256": (
                    sha256_file(
                        path
                    )
                ),
            }
            for path in files_to_lock
        ]

        lock = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": (
                "CANONICAL_CORRECTED_25D_"
                "PAIRED_PROTOCOL_LOCKED"
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "file_count": len(
                lock_rows
            ),
            "files": lock_rows,
            "canonical_policy_lock_sha256": (
                EXPECTED_POLICY_LOCK_SHA256
            ),
            "case_manifest_sha256": (
                EXPECTED_CASE_MANIFEST_SHA256
            ),
            "valid_triplets_sha256": (
                EXPECTED_VALID_TRIPLETS_SHA256
            ),
            "case_order_sha256": (
                EXPECTED_CASE_ORDER_SHA256
            ),
            "window_schedule_sha256": (
                EXPECTED_WINDOW_SCHEDULE_SHA256
            ),
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_targets": 0,
            "checkpoint_targets": (
                CHECKPOINT_TARGETS
            ),
            "test_cases_in_schedule": 0,
            "test_performance_used": False,
            "training_run": False,
            "image_data_read": False,
            "report_text_read": False,
        }

        atomic_write_json(
            lock_manifest_path,
            lock,
        )

        lock_sha256 = sha256_file(
            lock_manifest_path
        )

        os.replace(
            temporary_root,
            RELEASE_ROOT,
        )

        pointer = {
            "version": VERSION,
            "status": "CANONICAL",
            "locked_utc": utc_now(),
            "release_root": str(
                RELEASE_ROOT
            ),
            "protocol": str(
                RELEASE_ROOT
                / PROTOCOL_JSON_REL
            ),
            "gradient_contract": str(
                RELEASE_ROOT
                / GRADIENT_CONTRACT_REL
            ),
            "schedule_summary": str(
                RELEASE_ROOT
                / SCHEDULE_SUMMARY_REL
            ),
            "checkpoint_contract": str(
                RELEASE_ROOT
                / CHECKPOINT_CONTRACT_REL
            ),
            "promotion_rule": str(
                RELEASE_ROOT
                / PROMOTION_RULE_REL
            ),
            "case_order": str(
                RELEASE_ROOT
                / CASE_ORDER_REL
            ),
            "window_schedule": str(
                RELEASE_ROOT
                / WINDOW_SCHEDULE_REL
            ),
            "release_summary": str(
                RELEASE_ROOT
                / RELEASE_SUMMARY_REL
            ),
            "lock_manifest": str(
                RELEASE_ROOT
                / LOCK_MANIFEST_REL
            ),
            "lock_manifest_sha256": (
                lock_sha256
            ),
            "canonical_policy_lock_sha256": (
                EXPECTED_POLICY_LOCK_SHA256
            ),
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_targets": 0,
            "checkpoint_targets": (
                CHECKPOINT_TARGETS
            ),
            "test_cases_in_schedule": 0,
            "test_performance_used": False,
            "planned_run_root": str(
                PLANNED_RUN_ROOT
            ),
            "next_action": (
                "BUILD_AND_SMOKE_CORRECTED_"
                "2P5D_PAIRED_PRODUCTION_TRAINER"
            ),
        }

        atomic_write_json(
            CURRENT_POINTER,
            pointer,
        )

        for path in (
            RELEASE_ROOT.rglob(
                "*"
            )
        ):
            if path.is_file():
                set_read_only(
                    path
                )

        return {
            "pointer": pointer,
            "lock_sha256": (
                lock_sha256
            ),
            "locked_files": len(
                lock_rows
            ),
        }

    except Exception:
        if temporary_root.exists():
            shutil.rmtree(
                temporary_root
            )

        raise


def print_build_summary(
    result: Dict[str, Any],
) -> None:
    print()
    print("=" * 128)
    print(
        " Phase 4 — Canonical Corrected "
        "Paired 2.5D Training Protocol "
        "Lock Summary v1"
    )
    print("=" * 128)
    print(
        "Status                          : "
        "CANONICAL"
    )
    print(
        "Train / Validation / Test       : "
        "1393 / 298 / 0"
    )
    print(
        "Arms                            : "
        "HU-only 3ch / HU+Mask 6ch"
    )
    print(
        "Active outputs                  : 17"
    )
    print(
        "Loss modes                      : "
        "10 masked BCE / 7 nnPU / 0 disabled"
    )
    print(
        "Mosaic loss / direct gradient   : "
        "nnPU / true"
    )
    print(
        "Checkpoint metric targets       : 4"
    )
    print(
        "Primary targets sole metric     : false"
    )
    print(
        "Primary targets tie-break       : true"
    )
    print(
        "Paired case-order SHA256        : "
        f"{EXPECTED_CASE_ORDER_SHA256}"
    )
    print(
        "Paired window-schedule SHA256   : "
        f"{EXPECTED_WINDOW_SCHEDULE_SHA256}"
    )
    print(
        "Locked files                    : "
        f"{result['locked_files']}"
    )
    print(
        "LOCK_MANIFEST SHA256            : "
        f"{result['lock_sha256']}"
    )
    print(
        "Training run                    : false"
    )
    print(
        "Images read                     : false"
    )
    print(
        "Report text read                : false"
    )
    print(
        "Test cases in schedule          : 0"
    )
    print(
        "Test performance used           : false"
    )
    print(
        "Release                         : "
        f"{RELEASE_ROOT}"
    )
    print(
        "Pointer                         : "
        f"{CURRENT_POINTER}"
    )
    print(
        "Next action                     : "
        "BUILD_AND_SMOKE_CORRECTED_"
        "2P5D_PAIRED_PRODUCTION_TRAINER"
    )
    print("=" * 128)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Validate and derive the corrected "
            "paired 2.5D protocol without "
            "creating the canonical release."
        ),
    )

    args = parser.parse_args()

    state = build_preflight_state()

    write_or_reuse_preflight(
        state
    )

    print_preflight_summary(
        state[
            "summary"
        ]
    )

    if args.preflight_only:
        return

    result = build_canonical_release(
        state
    )

    print_build_summary(
        result
    )


if __name__ == "__main__":
    main()
