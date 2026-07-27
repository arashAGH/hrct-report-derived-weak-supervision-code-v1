#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import argparse
import copy
import csv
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
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import (
    EfficientNet_B3_Weights,
    efficientnet_b3,
)


# =============================================================================
# Fixed project paths and dependencies
# =============================================================================

PHASE4 = Path(
    str(phase4_root())
)

E2E_ROOT = (
    PHASE4
    / "05_modeling_25d_e2e_v1"
)

LOADER_SCRIPT = (
    E2E_ROOT
    / "04_tests"
    / "phase4_smoke_hu_mask_6ch_loader_v3.py"
)

PRODUCTION_PREFLIGHT_ROOT = (
    E2E_ROOT
    / "04_tests"
    / "paired_production_trainer_preflight_v1"
)

PROTOCOL_PATH = (
    PRODUCTION_PREFLIGHT_ROOT
    / "paired_production_training_protocol_v1.json"
)

PREFLIGHT_VALIDATION_PATH = (
    PRODUCTION_PREFLIGHT_ROOT
    / "paired_production_trainer_preflight_validation_v1.json"
)

PREFLIGHT_CHECKSUMS_PATH = (
    PRODUCTION_PREFLIGHT_ROOT
    / "paired_production_trainer_preflight_sha256_v1.csv"
)

TARGET_POLICY_PATH = (
    PRODUCTION_PREFLIGHT_ROOT
    / "derived_training_target_policy_v1.csv"
)

EPOCH_CASE_ORDER_PATH = (
    PRODUCTION_PREFLIGHT_ROOT
    / "paired_epoch_case_order_v1.csv"
)

EPOCH_WINDOW_SCHEDULE_PATH = (
    PRODUCTION_PREFLIGHT_ROOT
    / "paired_epoch_window_schedule_v1.csv"
)

PRODUCTION_PREFLIGHT_SCRIPT = (
    E2E_ROOT
    / "04_tests"
    / "phase4_preflight_paired_production_trainer_v1.py"
)

PAIRED_SMOKE_SUMMARY = (
    E2E_ROOT
    / "04_tests"
    / "paired_hu_vs_humask_training_smoke_v1"
    / "paired_training_smoke_summary_v1.json"
)

RUN_ROOT = (
    E2E_ROOT
    / "06_runs"
    / "paired_hu_vs_humask_ablation_v1"
)

SHARED_INITIALIZATION_PATH = (
    RUN_ROOT
    / "shared_initialization"
    / "paired_initial_state.pt"
)

SHARED_INITIALIZATION_METADATA_PATH = (
    RUN_ROOT
    / "shared_initialization"
    / "paired_initial_state_metadata.json"
)

COMPARISON_ROOT = (
    RUN_ROOT
    / "comparison"
)

PROMOTION_DECISION_PATH = (
    COMPARISON_ROOT
    / "mask_promotion_decision.json"
)

SMOKE_OUTPUT_ROOT = (
    E2E_ROOT
    / "04_tests"
    / "paired_production_trainer_smoke_v1"
)

SMOKE_SUMMARY_PATH = (
    SMOKE_OUTPUT_ROOT
    / "paired_production_trainer_smoke_summary_v1.json"
)

VERSION = (
    "phase4_paired_end_to_end_"
    "production_trainer_v1"
)

EXPECTED_LOADER_SCRIPT_SHA256 = (
    "6cf392e45e35acf0d57f6cc2f9a40bd4"
    "2af8084b8ad4d9d89770850f0cedf27b"
)

EXPECTED_PRODUCTION_PREFLIGHT_SCRIPT_SHA256 = (
    "bb28a699344e6370e8a0c02d65e17965"
    "55a64cefe10a6a189370a03e366731c9"
)

EXPECTED_CASE_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_TRAIN_WINDOWS_PER_EPOCH = 11144
EXPECTED_VALIDATION_WINDOWS = 9436
EXPECTED_EPOCHS = 12
EXPECTED_GRADIENT_ACCUMULATION_CASES = 8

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

DISABLED_TARGET = "mosaic_attenuation"

TARGET_TO_INDEX = {
    target: index
    for index, target in enumerate(
        TARGET_ORDER
    )
}

PRIMARY_INDICES = [
    TARGET_TO_INDEX[target]
    for target in PRIMARY_TARGETS
]

DISABLED_INDEX = TARGET_TO_INDEX[
    DISABLED_TARGET
]

FEATURE_DIM = 1536
PROJECTION_DIM = 512
ATTENTION_DIM = 128

IMAGE_HEIGHT = 384
IMAGE_WIDTH = 384

PAIRING_SEED = 42017
ENCODE_CHUNK_SIZE = 4

CHECKPOINT_EQUIVALENCE_TOLERANCE = 3.0e-5
INITIAL_PAIRING_TOLERANCE = 3.0e-5
TWO_PASS_GRADIENT_TOLERANCE = 5.0e-5
RESUME_PARAMETER_TOLERANCE = 0.0

SMOKE_CASE_COUNT = 8
SMOKE_WINDOWS_PER_CASE = 2
SMOKE_PU_WEIGHT = 0.25

PROGRESS_INTERVAL_CASES = 100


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


def read_json(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)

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
            f"JSON is not an object: {path}"
        )

    return value


def read_csv(
    path: Path,
) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        return list(
            csv.DictReader(
                file_object
            )
        )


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
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        raise RuntimeError(
            f"Cannot write empty CSV: {path}"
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
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(
        temporary,
        path,
    )


def atomic_torch_save(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as file_object:
        temporary = Path(
            file_object.name
        )

    try:
        torch.save(
            value,
            temporary,
        )

        os.replace(
            temporary,
            path,
        )

    finally:
        if temporary.exists():
            temporary.unlink()


def load_torch(
    path: Path,
    map_location: str | torch.device = "cpu",
) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)

    return torch.load(
        path,
        map_location=map_location,
        weights_only=False,
    )


def load_module(
    module_path: Path,
):
    if not module_path.exists():
        raise FileNotFoundError(
            module_path
        )

    spec = (
        importlib.util
        .spec_from_file_location(
            "phase4_loader_for_"
            "paired_production_trainer",
            module_path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import module: "
            f"{module_path}"
        )

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


def choose_device() -> torch.device:
    if (
        hasattr(
            torch.backends,
            "mps",
        )
        and torch.backends.mps.is_available()
    ):
        return torch.device(
            "mps"
        )

    if torch.cuda.is_available():
        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
    )


def synchronize(
    device: torch.device,
) -> None:
    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def empty_device_cache(
    device: torch.device,
) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()

    elif device.type == "cuda":
        torch.cuda.empty_cache()


def set_global_seed(
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def state_dict_to_cpu(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }


def max_state_dict_difference(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> float:
    if set(left) != set(right):
        raise RuntimeError(
            "State-dict keys differ."
        )

    maximum = 0.0

    for key in left:
        difference = float(
            torch.max(
                torch.abs(
                    left[key].detach().cpu()
                    - right[key].detach().cpu()
                )
            ).item()
        )

        maximum = max(
            maximum,
            difference,
        )

    return maximum


def optimizer_to_device(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(
                value,
                torch.Tensor,
            ):
                state[key] = value.to(
                    device
                )


# =============================================================================
# Locked dependency and protocol validation
# =============================================================================

def verify_checksum_manifest() -> None:
    rows = read_csv(
        PREFLIGHT_CHECKSUMS_PATH
    )

    if len(rows) < 5:
        raise RuntimeError(
            "Production-preflight checksum "
            "manifest is unexpectedly short."
        )

    issues = []

    for row in rows:
        path = Path(
            row[
                "absolute_path"
            ]
        )

        if not path.exists():
            issues.append(
                f"missing:{path}"
            )
            continue

        actual = sha256_file(
            path
        )

        if actual != row[
            "sha256"
        ]:
            issues.append(
                f"checksum:{path}"
            )

    if issues:
        raise RuntimeError(
            "Production-preflight checksum "
            "verification failed: "
            + " | ".join(
                issues
            )
        )


def validate_dependencies() -> dict[str, Any]:
    if sha256_file(
        LOADER_SCRIPT
    ) != EXPECTED_LOADER_SCRIPT_SHA256:
        raise RuntimeError(
            "Loader script hash changed."
        )

    if sha256_file(
        PRODUCTION_PREFLIGHT_SCRIPT
    ) != (
        EXPECTED_PRODUCTION_PREFLIGHT_SCRIPT_SHA256
    ):
        raise RuntimeError(
            "Production-preflight script "
            "hash changed."
        )

    verify_checksum_manifest()

    validation = read_json(
        PREFLIGHT_VALIDATION_PATH
    )

    if validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Production trainer preflight is "
            "not PASSED."
        )

    if validation.get(
        "issues"
    ):
        raise RuntimeError(
            "Production trainer preflight "
            "contains issues."
        )

    checks = validation.get(
        "checks"
    )

    if not isinstance(
        checks,
        dict,
    ):
        raise RuntimeError(
            "Preflight checks missing."
        )

    expected_checks = {
        "target_count": 17,
        "masked_bce_targets": 10,
        "nnpu_targets": 6,
        "disabled_targets": 1,
        "train_cases": 1393,
        "validation_cases": 298,
        "test_cases": 0,
        "train_windows_per_epoch": (
            EXPECTED_TRAIN_WINDOWS_PER_EPOCH
        ),
        "validation_windows": (
            EXPECTED_VALIDATION_WINDOWS
        ),
    }

    for key, expected in (
        expected_checks.items()
    ):
        if checks.get(key) != expected:
            raise RuntimeError(
                f"Preflight check changed: "
                f"{key}={checks.get(key)} "
                f"expected={expected}"
            )

    protocol = read_json(
        PROTOCOL_PATH
    )

    if protocol.get(
        "status"
    ) != (
        "PASSED_AWAITING_"
        "PRODUCTION_TRAINER_BUILD"
    ):
        raise RuntimeError(
            "Unexpected production protocol "
            f"status: {protocol.get('status')}"
        )

    if protocol.get(
        "test_used"
    ) is not False:
        raise RuntimeError(
            "Production protocol used test."
        )

    if protocol.get(
        "report_text_used"
    ) is not False:
        raise RuntimeError(
            "Production protocol used report "
            "text."
        )

    smoke_summary = read_json(
        PAIRED_SMOKE_SUMMARY
    )

    if smoke_summary.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Paired training smoke is not "
            "PASSED."
        )

    if smoke_summary.get(
        "test_used"
    ) is not False:
        raise RuntimeError(
            "Paired smoke used test."
        )

    if smoke_summary.get(
        "report_text_used"
    ) is not False:
        raise RuntimeError(
            "Paired smoke used report text."
        )

    environment = protocol.get(
        "environment"
    )

    if not isinstance(
        environment,
        dict,
    ):
        raise RuntimeError(
            "Protocol environment metadata "
            "missing."
        )

    current_environment = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
    }

    if current_environment[
        "python"
    ] != environment.get(
        "python"
    ):
        raise RuntimeError(
            "Python version differs from "
            "locked preflight."
        )

    if current_environment[
        "torch"
    ] != environment.get(
        "torch"
    ):
        raise RuntimeError(
            "Torch version differs from "
            "locked preflight."
        )

    return {
        "protocol": protocol,
        "protocol_sha256": (
            sha256_file(
                PROTOCOL_PATH
            )
        ),
        "target_policy_sha256": (
            sha256_file(
                TARGET_POLICY_PATH
            )
        ),
        "case_order_sha256": (
            sha256_file(
                EPOCH_CASE_ORDER_PATH
            )
        ),
        "window_schedule_sha256": (
            sha256_file(
                EPOCH_WINDOW_SCHEDULE_PATH
            )
        ),
        "preflight_validation_sha256": (
            sha256_file(
                PREFLIGHT_VALIDATION_PATH
            )
        ),
    }


# =============================================================================
# Locked schedules and target policy
# =============================================================================

def load_target_policy() -> dict[str, Any]:
    rows = read_csv(
        TARGET_POLICY_PATH
    )

    if len(rows) != len(
        TARGET_ORDER
    ):
        raise RuntimeError(
            "Target-policy row count changed."
        )

    policy_by_target = {}

    for expected_index, row in enumerate(
        rows
    ):
        target = row[
            "target"
        ]

        if target != TARGET_ORDER[
            expected_index
        ]:
            raise RuntimeError(
                "Target order changed in "
                "derived policy."
            )

        loss_mode = row[
            "loss_mode"
        ]

        if loss_mode not in {
            "masked_bce",
            "nnpu",
            "disabled_low_support",
        }:
            raise RuntimeError(
                f"Unexpected loss mode: "
                f"{loss_mode}"
            )

        positive_class_weight = (
            None
            if row[
                "positive_class_weight"
            ] == ""
            else float(
                row[
                    "positive_class_weight"
                ]
            )
        )

        pu_class_prior = (
            None
            if row[
                "pu_class_prior"
            ] == ""
            else float(
                row[
                    "pu_class_prior"
                ]
            )
        )

        policy_by_target[
            target
        ] = {
            "target_index": int(
                row[
                    "target_index"
                ]
            ),
            "target": target,
            "role": row[
                "role"
            ],
            "loss_mode": loss_mode,
            "direct_gradient_enabled": (
                int(
                    row[
                        "direct_gradient_enabled"
                    ]
                )
            ),
            "train_positive": int(
                row[
                    "train_positive"
                ]
            ),
            "train_negative": int(
                row[
                    "train_negative"
                ]
            ),
            "train_unlabeled": int(
                row[
                    "train_unlabeled"
                ]
            ),
            "val_positive": int(
                row[
                    "val_positive"
                ]
            ),
            "val_negative": int(
                row[
                    "val_negative"
                ]
            ),
            "val_unlabeled": int(
                row[
                    "val_unlabeled"
                ]
            ),
            "positive_class_weight": (
                positive_class_weight
            ),
            "pu_class_prior": (
                pu_class_prior
            ),
        }

    counts = {
        "masked_bce": 0,
        "nnpu": 0,
        "disabled_low_support": 0,
    }

    for policy in (
        policy_by_target.values()
    ):
        counts[
            policy[
                "loss_mode"
            ]
        ] += 1

    if counts != {
        "masked_bce": 10,
        "nnpu": 6,
        "disabled_low_support": 1,
    }:
        raise RuntimeError(
            f"Loss-mode counts changed: "
            f"{counts}"
        )

    if policy_by_target[
        DISABLED_TARGET
    ][
        "loss_mode"
    ] != "disabled_low_support":
        raise RuntimeError(
            "Mosaic attenuation is not the "
            "disabled target."
        )

    return {
        "rows": rows,
        "by_target": policy_by_target,
        "counts": counts,
    }


def load_case_order() -> dict[int, list[str]]:
    rows = read_csv(
        EPOCH_CASE_ORDER_PATH
    )

    grouped: dict[
        int,
        list[
            tuple[int, str]
        ],
    ] = {}

    for row in rows:
        epoch = int(
            row[
                "epoch"
            ]
        )

        grouped.setdefault(
            epoch,
            [],
        ).append(
            (
                int(
                    row[
                        "order_index"
                    ]
                ),
                row[
                    "case_key"
                ],
            )
        )

    if set(
        grouped
    ) != set(
        range(
            1,
            EXPECTED_EPOCHS + 1,
        )
    ):
        raise RuntimeError(
            "Epoch case-order coverage changed."
        )

    output = {}

    for epoch, values in grouped.items():
        values.sort(
            key=lambda item: item[0]
        )

        case_keys = [
            case_key
            for _, case_key in values
        ]

        if len(
            case_keys
        ) != EXPECTED_CASE_COUNTS[
            "train"
        ]:
            raise RuntimeError(
                f"Case-order count changed for "
                f"epoch {epoch}."
            )

        if len(
            case_keys
        ) != len(
            set(
                case_keys
            )
        ):
            raise RuntimeError(
                f"Duplicate case in epoch "
                f"{epoch}."
            )

        output[
            epoch
        ] = case_keys

    return output


def load_window_schedule() -> dict[
    tuple[int, str, str],
    list[dict[str, int]],
]:
    rows = read_csv(
        EPOCH_WINDOW_SCHEDULE_PATH
    )

    grouped: dict[
        tuple[int, str, str],
        list[dict[str, int]],
    ] = {}

    for row in rows:
        epoch = int(
            row[
                "epoch"
            ]
        )

        split = row[
            "split"
        ]

        if split not in {
            "train",
            "val",
        }:
            raise RuntimeError(
                f"Unexpected schedule split: "
                f"{split}"
            )

        case_key = row[
            "case_key"
        ]

        grouped.setdefault(
            (
                epoch,
                split,
                case_key,
            ),
            [],
        ).append(
            {
                "epoch_window_order": int(
                    row[
                        "epoch_window_order"
                    ]
                ),
                "source_window_order": int(
                    row[
                        "source_window_order"
                    ]
                ),
                "triplet_index": int(
                    row[
                        "triplet_index"
                    ]
                ),
                "previous_slice_index": int(
                    row[
                        "previous_slice_index"
                    ]
                ),
                "center_slice_index": int(
                    row[
                        "center_slice_index"
                    ]
                ),
                "next_slice_index": int(
                    row[
                        "next_slice_index"
                    ]
                ),
            }
        )

    train_rows = 0
    validation_rows = 0

    for key, values in grouped.items():
        values.sort(
            key=lambda item: item[
                "epoch_window_order"
            ]
        )

        orders = [
            item[
                "epoch_window_order"
            ]
            for item in values
        ]

        if orders != list(
            range(
                len(
                    values
                )
            )
        ):
            raise RuntimeError(
                f"Non-contiguous window order: "
                f"{key}"
            )

        if len(
            {
                item[
                    "triplet_index"
                ]
                for item in values
            }
        ) != len(
            values
        ):
            raise RuntimeError(
                f"Duplicate scheduled triplet: "
                f"{key}"
            )

        epoch, split, _ = key

        if split == "train":
            if epoch < 1:
                raise RuntimeError(
                    "Train schedule has invalid "
                    "epoch."
                )

            train_rows += len(
                values
            )

        else:
            if epoch != 0:
                raise RuntimeError(
                    "Validation schedule epoch "
                    "must be zero."
                )

            validation_rows += len(
                values
            )

    if train_rows != (
        EXPECTED_TRAIN_WINDOWS_PER_EPOCH
        * EXPECTED_EPOCHS
    ):
        raise RuntimeError(
            "Total train schedule rows "
            "changed."
        )

    if validation_rows != (
        EXPECTED_VALIDATION_WINDOWS
    ):
        raise RuntimeError(
            "Validation schedule rows "
            "changed."
        )

    return grouped


# =============================================================================
# Model
# =============================================================================

class IndependentGatedAttentionMIL(
    nn.Module):
    def __init__(
        self,
    ) -> None:
        super().__init__()

        self.projection = nn.Linear(
            FEATURE_DIM,
            PROJECTION_DIM,
        )

        self.attention_v = nn.Linear(
            PROJECTION_DIM,
            ATTENTION_DIM,
        )

        self.attention_u = nn.Linear(
            PROJECTION_DIM,
            ATTENTION_DIM,
        )

        self.attention_w = nn.Linear(
            ATTENTION_DIM,
            1,
        )

        self.heads = nn.ModuleList(
            [
                nn.Linear(
                    PROJECTION_DIM,
                    1,
                )
                for _ in TARGET_ORDER
            ]
        )

    def forward(
        self,
        features: torch.Tensor,
        bag_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        projected = torch.relu(
            self.projection(
                features
            )
        )

        attention_logits = (
            self.attention_w(
                torch.tanh(
                    self.attention_v(
                        projected
                    )
                )
                * torch.sigmoid(
                    self.attention_u(
                        projected
                    )
                )
            ).squeeze(
                -1
            )
        )

        attention_logits = (
            attention_logits.masked_fill(
                ~bag_mask,
                torch.finfo(
                    attention_logits.dtype
                ).min,
            )
        )

        attention_weights = torch.softmax(
            attention_logits,
            dim=1,
        )

        pooled = torch.sum(
            attention_weights.unsqueeze(
                -1
            )
            * projected,
            dim=1,
        )

        logits = torch.cat(
            [
                head(
                    pooled
                )
                for head in self.heads
            ],
            dim=1,
        )

        return logits, attention_weights


class EndToEndEfficientNetMIL(
    nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        mil: IndependentGatedAttentionMIL,
        input_channels: int,
    ) -> None:
        super().__init__()

        if input_channels not in {
            3,
            6,
        }:
            raise ValueError(
                "input_channels must be 3 or 6."
            )

        self.backbone = backbone
        self.mil = mil
        self.input_channels = (
            input_channels
        )

    def set_deterministic_train_mode(
        self,
    ) -> None:
        # All weights remain trainable, but the
        # module stays in eval behavior. This
        # freezes BatchNorm running statistics
        # and disables stochastic depth, making
        # the exact two-pass logit-gradient
        # method valid and stable for case
        # batch size one.
        self.eval()

    def encode_flat(
        self,
        images: torch.Tensor,
        use_gradient_checkpointing: bool,
        loader_module,
    ) -> torch.Tensor:
        if self.input_channels == 3:
            images = (
                loader_module
                .normalize_hu_tensor(
                    images
                )
            )

        else:
            images = (
                loader_module
                .normalize_six_channel_tensor(
                    images
                )
            )

        chunks = []

        for start in range(
            0,
            int(
                images.shape[0]
            ),
            ENCODE_CHUNK_SIZE,
        ):
            end = min(
                start + ENCODE_CHUNK_SIZE,
                int(
                    images.shape[0]
                ),
            )

            x = images[
                start:end
            ]

            for block in (
                self.backbone.features
            ):
                if (
                    use_gradient_checkpointing
                    and torch.is_grad_enabled()
                ):
                    x = checkpoint(
                        block,
                        x,
                        use_reentrant=False,
                    )

                else:
                    x = block(
                        x
                    )

            x = self.backbone.avgpool(
                x
            )

            x = torch.flatten(
                x,
                1,
            )

            chunks.append(
                x
            )

        encoded = torch.cat(
            chunks,
            dim=0,
        )

        if encoded.shape[1] != (
            FEATURE_DIM
        ):
            raise RuntimeError(
                "Unexpected EfficientNet "
                f"feature width: "
                f"{tuple(encoded.shape)}"
            )

        return encoded

    def forward(
        self,
        images: torch.Tensor,
        bag_mask: torch.Tensor,
        use_gradient_checkpointing: bool,
        loader_module,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        if images.ndim != 5:
            raise RuntimeError(
                "Expected images "
                "[B,K,C,H,W]."
            )

        batch_size, windows = (
            images.shape[
                :2
            ]
        )

        if images.shape[2] != (
            self.input_channels
        ):
            raise RuntimeError(
                "Input-channel mismatch."
            )

        flat = images.reshape(
            batch_size
            * windows,
            self.input_channels,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        )

        encoded = self.encode_flat(
            flat,
            use_gradient_checkpointing=(
                use_gradient_checkpointing
            ),
            loader_module=loader_module,
        )

        encoded = encoded.reshape(
            batch_size,
            windows,
            FEATURE_DIM,
        )

        return self.mil(
            encoded,
            bag_mask,
        )


def create_shared_initialization(
    loader_module,
    output_path: Path,
    metadata_path: Path,
    protocol_sha256: str,
) -> dict[str, Any]:
    if output_path.exists():
        payload = load_torch(
            output_path,
            map_location="cpu",
        )

        metadata = read_json(
            metadata_path
        )

        if metadata.get(
            "status"
        ) != "LOCKED":
            raise RuntimeError(
                "Shared initialization metadata "
                "is not LOCKED."
            )

        if metadata.get(
            "protocol_sha256"
        ) != protocol_sha256:
            raise RuntimeError(
                "Shared initialization protocol "
                "hash mismatch."
            )

        if sha256_file(
            output_path
        ) != metadata.get(
            "artifact_sha256"
        ):
            raise RuntimeError(
                "Shared initialization artifact "
                "checksum mismatch."
            )

        return payload

    set_global_seed(
        PAIRING_SEED
    )

    backbone = efficientnet_b3(
        weights=(
            EfficientNet_B3_Weights
            .IMAGENET1K_V1
        )
    )

    mil = IndependentGatedAttentionMIL()

    payload = {
        "version": VERSION,
        "created_utc": utc_now(),
        "pairing_seed": PAIRING_SEED,
        "protocol_sha256": (
            protocol_sha256
        ),
        "backbone_state_dict": (
            state_dict_to_cpu(
                backbone.state_dict()
            )
        ),
        "mil_state_dict": (
            state_dict_to_cpu(
                mil.state_dict()
            )
        ),
        "feature_dim": FEATURE_DIM,
        "projection_dim": PROJECTION_DIM,
        "attention_dim": ATTENTION_DIM,
        "target_order": TARGET_ORDER,
    }

    atomic_torch_save(
        output_path,
        payload,
    )

    artifact_sha256 = sha256_file(
        output_path
    )

    metadata = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": "LOCKED",
        "artifact": str(
            output_path
        ),
        "artifact_sha256": (
            artifact_sha256
        ),
        "protocol_sha256": (
            protocol_sha256
        ),
        "pairing_seed": PAIRING_SEED,
        "source_weights": (
            "EfficientNet_B3_Weights."
            "IMAGENET1K_V1"
        ),
        "test_used": False,
        "report_text_used": False,
    }

    atomic_write_json(
        metadata_path,
        metadata,
    )

    del backbone
    del mil

    return payload


def build_arm_model(
    arm: str,
    shared_payload: dict[str, Any],
    loader_module,
    device: torch.device,
) -> tuple[
    EndToEndEfficientNetMIL,
    str,
]:
    if arm not in {
        "A",
        "B",
    }:
        raise ValueError(
            "arm must be A or B."
        )

    baseline_backbone = efficientnet_b3(
        weights=None
    )

    baseline_backbone.load_state_dict(
        shared_payload[
            "backbone_state_dict"
        ],
        strict=True,
    )

    if arm == "A":
        backbone = baseline_backbone
        input_channels = 3
        first_conv_name, _ = (
            loader_module
            .find_first_rgb_conv(
                backbone
            )
        )

    else:
        backbone, first_conv_name = (
            loader_module
            .make_six_channel_model(
                baseline_backbone
            )
        )

        input_channels = 6

    mil = IndependentGatedAttentionMIL()

    mil.load_state_dict(
        shared_payload[
            "mil_state_dict"
        ],
        strict=True,
    )

    model = EndToEndEfficientNetMIL(
        backbone=backbone,
        mil=mil,
        input_channels=input_channels,
    )

    model.to(
        device
    )

    model.set_deterministic_train_mode()

    return model, first_conv_name


def active_mil_parameters(
    model: EndToEndEfficientNetMIL,
) -> Iterable[nn.Parameter]:
    for name, parameter in (
        model.mil.named_parameters()
    ):
        if name.startswith(
            f"heads.{DISABLED_INDEX}."
        ):
            parameter.requires_grad_(
                False
            )
            continue

        yield parameter


def build_optimizer(
    model: EndToEndEfficientNetMIL,
    protocol: dict[str, Any],
) -> torch.optim.Optimizer:
    optimization = protocol[
        "optimization"
    ]

    backbone_parameters = [
        parameter
        for parameter in (
            model.backbone.parameters()
        )
        if parameter.requires_grad
    ]

    mil_parameters = list(
        active_mil_parameters(
            model
        )
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": (
                    backbone_parameters
                ),
                "lr": float(
                    optimization[
                        "backbone_learning_rate"
                    ]
                ),
                "name": "backbone",
            },
            {
                "params": (
                    mil_parameters
                ),
                "lr": float(
                    optimization[
                        "mil_head_learning_rate"
                    ]
                ),
                "name": "mil_and_active_heads",
            },
        ],
        weight_decay=float(
            optimization[
                "weight_decay"
            ]
        ),
    )

    return optimizer


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
):
    scheduler_config = protocol[
        "optimization"
    ][
        "scheduler"
    ]

    return (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(
                scheduler_config[
                    "factor"
                ]
            ),
            patience=int(
                scheduler_config[
                    "patience"
                ]
            ),
            min_lr=float(
                scheduler_config[
                    "minimum_learning_rate"
                ]
            ),
        )
    )


# =============================================================================
# Case loading
# =============================================================================

def build_case_tensor(
    arm: str,
    split: str,
    case_key: str,
    scheduled_windows: list[
        dict[str, int]
    ],
    case_records: dict[
        str,
        dict[str, Any],
    ],
    mask_rows: dict[
        tuple[str, str],
        dict[str, Any],
    ],
    loader_module,
) -> dict[str, Any]:
    if arm not in {
        "A",
        "B",
    }:
        raise ValueError(
            "arm must be A or B."
        )

    if split not in {
        "train",
        "val",
    }:
        raise RuntimeError(
            "Production trainer may only load "
            "train or validation cases."
        )

    case_entry = case_records.get(
        case_key
    )

    if case_entry is None:
        raise RuntimeError(
            f"Case record missing: "
            f"{case_key}"
        )

    if case_entry[
        "split"
    ] != split:
        raise RuntimeError(
            f"Case split mismatch: "
            f"{case_key}"
        )

    mask_entry = mask_rows.get(
        (
            split,
            case_key,
        )
    )

    if mask_entry is None:
        raise RuntimeError(
            f"Mask cache missing: "
            f"{case_key}"
        )

    volume = loader_module.load_hu_volume(
        mask_entry[
            "volume_path"
        ]
    )

    mask = None

    if arm == "B":
        mask = loader_module.load_r5_mask(
            mask_entry[
                "mask_path"
            ]
        )

        if mask.shape != volume.shape:
            raise RuntimeError(
                "HU/mask shape mismatch for "
                f"{case_key}."
            )

    channel_count = (
        3
        if arm == "A"
        else 6
    )

    images = np.empty(
        (
            len(
                scheduled_windows
            ),
            channel_count,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        ),
        dtype=np.float32,
    )

    triplet_indices = []

    for window_index, window in enumerate(
        scheduled_windows
    ):
        indices = [
            int(
                window[
                    "previous_slice_index"
                ]
            ),
            int(
                window[
                    "center_slice_index"
                ]
            ),
            int(
                window[
                    "next_slice_index"
                ]
            ),
        ]

        if not all(
            0
            <= value
            < volume.shape[0]
            for value in indices
        ):
            raise RuntimeError(
                f"Scheduled triplet out of "
                f"bounds for {case_key}: "
                f"{indices}"
            )

        images[
            window_index,
            :3,
        ] = loader_module.normalize_hu(
            volume[
                indices
            ]
        )

        if arm == "B":
            images[
                window_index,
                3:,
            ] = mask[
                indices
            ]

        triplet_indices.append(
            int(
                window[
                    "triplet_index"
                ]
            )
        )

    if len(
        triplet_indices
    ) != len(
        set(
            triplet_indices
        )
    ):
        raise RuntimeError(
            f"Duplicate scheduled triplet for "
            f"{case_key}."
        )

    labels, supervision_masks, _ = (
        loader_module
        .resolve_supervision(
            case_entry[
                "record"
            ]
        )
    )

    tensor = torch.from_numpy(
        images
    )

    if not torch.isfinite(
        tensor
    ).all():
        raise RuntimeError(
            f"Non-finite case tensor: "
            f"{case_key}"
        )

    if arm == "B":
        unique_mask_values = set(
            torch.unique(
                tensor[
                    :,
                    3:,
                ]
            ).tolist()
        )

        if not unique_mask_values.issubset(
            {
                0.0,
                1.0,
            }
        ):
            raise RuntimeError(
                f"Non-binary auxiliary mask: "
                f"{case_key}"
            )

    return {
        "case_key": case_key,
        "split": split,
        "images": tensor,
        "bag_mask": torch.ones(
            (
                1,
                tensor.shape[0],
            ),
            dtype=torch.bool,
        ),
        "labels": torch.tensor(
            labels,
            dtype=torch.float32,
        ),
        "supervision_masks": (
            torch.tensor(
                supervision_masks,
                dtype=torch.float32,
            )
        ),
        "triplet_indices": (
            triplet_indices
        ),
    }


# =============================================================================
# Loss and exact memory-safe effective-batch gradient
# =============================================================================

def pu_weight_for_epoch(
    protocol: dict[str, Any],
    epoch: int,
) -> float:
    rows = protocol[
        "epochs"
    ][
        "pu_weight_schedule"
    ]

    mapping = {
        int(
            row[
                "epoch"
            ]
        ): float(
            row[
                "pu_loss_weight"
            ]
        )
        for row in rows
    }

    if epoch not in mapping:
        raise RuntimeError(
            f"PU weight missing for epoch "
            f"{epoch}."
        )

    return mapping[
        epoch
    ]


def compute_effective_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    supervision_masks: torch.Tensor,
    target_policy: dict[str, Any],
    pu_weight: float,
) -> tuple[
    torch.Tensor,
    dict[str, Any],
]:
    if logits.shape != labels.shape:
        raise RuntimeError(
            "Logit/label shape mismatch."
        )

    if logits.shape != (
        supervision_masks.shape
    ):
        raise RuntimeError(
            "Logit/supervision-mask shape "
            "mismatch."
        )

    bce_losses = []
    pu_losses = []
    active_bce_targets = []
    active_pu_targets = []

    for target_index, target in enumerate(
        TARGET_ORDER
    ):
        policy = target_policy[
            "by_target"
        ][
            target
        ]

        loss_mode = policy[
            "loss_mode"
        ]

        target_logits = logits[
            :,
            target_index,
        ]

        target_labels = labels[
            :,
            target_index,
        ]

        target_masks = (
            supervision_masks[
                :,
                target_index,
            ]
            > 0.5
        )

        if loss_mode == "masked_bce":
            if not target_masks.any():
                continue

            selected_logits = target_logits[
                target_masks
            ]

            selected_labels = target_labels[
                target_masks
            ]

            pos_weight = torch.tensor(
                float(
                    policy[
                        "positive_class_weight"
                    ]
                ),
                dtype=logits.dtype,
                device=logits.device,
            )

            target_loss = (
                F.binary_cross_entropy_with_logits(
                    selected_logits,
                    selected_labels,
                    pos_weight=pos_weight,
                    reduction="mean",
                )
            )

            bce_losses.append(
                target_loss
            )

            active_bce_targets.append(
                target
            )

        elif loss_mode == "nnpu":
            positive_mask = (
                target_masks
                & (
                    target_labels
                    > 0.5
                )
            )

            unlabeled_mask = (
                ~target_masks
            )

            if not (
                positive_mask.any()
                and unlabeled_mask.any()
            ):
                continue

            positive_logits = (
                target_logits[
                    positive_mask
                ]
            )

            unlabeled_logits = (
                target_logits[
                    unlabeled_mask
                ]
            )

            class_prior = torch.tensor(
                float(
                    policy[
                        "pu_class_prior"
                    ]
                ),
                dtype=logits.dtype,
                device=logits.device,
            )

            positive_risk = (
                class_prior
                * F.softplus(
                    -positive_logits
                ).mean()
            )

            negative_risk = (
                F.softplus(
                    unlabeled_logits
                ).mean()
                - class_prior
                * F.softplus(
                    positive_logits
                ).mean()
            )

            target_loss = (
                positive_risk
                + torch.clamp(
                    negative_risk,
                    min=0.0,
                )
            )

            pu_losses.append(
                target_loss
            )

            active_pu_targets.append(
                target
            )

        elif loss_mode == (
            "disabled_low_support"
        ):
            continue

        else:
            raise RuntimeError(
                f"Unsupported loss mode: "
                f"{loss_mode}"
            )

    if not bce_losses:
        raise RuntimeError(
            "Effective batch has no active "
            "masked-BCE target."
        )

    bce_loss = torch.stack(
        bce_losses
    ).mean()

    if pu_losses:
        pu_loss = torch.stack(
            pu_losses
        ).mean()

    else:
        pu_loss = torch.zeros(
            (),
            dtype=logits.dtype,
            device=logits.device,
        )

    total_loss = (
        bce_loss
        + float(
            pu_weight
        )
        * pu_loss
    )

    details = {
        "total_loss": float(
            total_loss.detach()
            .cpu().item()
        ),
        "masked_bce_loss": float(
            bce_loss.detach()
            .cpu().item()
        ),
        "nnpu_loss": float(
            pu_loss.detach()
            .cpu().item()
        ),
        "pu_weight": float(
            pu_weight
        ),
        "active_masked_bce_targets": (
            active_bce_targets
        ),
        "active_nnpu_targets": (
            active_pu_targets
        ),
    }

    return total_loss, details


def compute_logit_gradient_coefficients(
    detached_logits: torch.Tensor,
    labels: torch.Tensor,
    supervision_masks: torch.Tensor,
    target_policy: dict[str, Any],
    pu_weight: float,
) -> tuple[
    torch.Tensor,
    dict[str, Any],
]:
    proxy = (
        detached_logits.detach()
        .clone()
        .requires_grad_(
            True
        )
    )

    loss, details = (
        compute_effective_batch_loss(
            logits=proxy,
            labels=labels,
            supervision_masks=(
                supervision_masks
            ),
            target_policy=target_policy,
            pu_weight=pu_weight,
        )
    )

    coefficients = torch.autograd.grad(
        loss,
        proxy,
        retain_graph=False,
        create_graph=False,
    )[0].detach()

    if coefficients.shape != (
        detached_logits.shape
    ):
        raise RuntimeError(
            "Logit-gradient coefficient shape "
            "mismatch."
        )

    if not torch.isfinite(
        coefficients
    ).all():
        raise RuntimeError(
            "Non-finite logit-gradient "
            "coefficients."
        )

    return coefficients, details


def forward_case(
    model: EndToEndEfficientNetMIL,
    sample: dict[str, Any],
    device: torch.device,
    loader_module,
    use_gradient_checkpointing: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    images = sample[
        "images"
    ].unsqueeze(
        0
    ).to(
        device=device,
        dtype=torch.float32,
    )

    bag_mask = sample[
        "bag_mask"
    ].to(
        device=device,
    )

    logits, attention = model(
        images=images,
        bag_mask=bag_mask,
        use_gradient_checkpointing=(
            use_gradient_checkpointing
        ),
        loader_module=loader_module,
    )

    return logits, attention


def exact_two_pass_update(
    model: EndToEndEfficientNetMIL,
    optimizer: torch.optim.Optimizer,
    samples: list[dict[str, Any]],
    device: torch.device,
    loader_module,
    target_policy: dict[str, Any],
    pu_weight: float,
    gradient_clip_norm: float,
) -> dict[str, Any]:
    model.set_deterministic_train_mode()

    detached_logits = []
    labels = []
    supervision_masks = []

    with torch.no_grad():
        for sample in samples:
            logits, _ = forward_case(
                model=model,
                sample=sample,
                device=device,
                loader_module=loader_module,
                use_gradient_checkpointing=(
                    False
                ),
            )

            detached_logits.append(
                logits.squeeze(
                    0
                ).detach()
            )

            labels.append(
                sample[
                    "labels"
                ].to(
                    device
                )
            )

            supervision_masks.append(
                sample[
                    "supervision_masks"
                ].to(
                    device
                )
            )

            del logits

    logits_batch = torch.stack(
        detached_logits,
        dim=0,
    )

    labels_batch = torch.stack(
        labels,
        dim=0,
    )

    masks_batch = torch.stack(
        supervision_masks,
        dim=0,
    )

    coefficients, loss_details = (
        compute_logit_gradient_coefficients(
            detached_logits=logits_batch,
            labels=labels_batch,
            supervision_masks=(
                masks_batch
            ),
            target_policy=target_policy,
            pu_weight=pu_weight,
        )
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    for case_index, sample in enumerate(
        samples
    ):
        logits, _ = forward_case(
            model=model,
            sample=sample,
            device=device,
            loader_module=loader_module,
            use_gradient_checkpointing=True,
        )

        torch.autograd.backward(
            logits.squeeze(
                0
            ),
            grad_tensors=(
                coefficients[
                    case_index
                ]
            ),
        )

        del logits

    active_parameters = [
        parameter
        for parameter in (
            model.parameters()
        )
        if (
            parameter.requires_grad
            and parameter.grad is not None
        )
    ]

    gradient_norm = float(
        torch.nn.utils.clip_grad_norm_(
            active_parameters,
            max_norm=float(
                gradient_clip_norm
            ),
        ).detach().cpu().item()
    )

    if not math.isfinite(
        gradient_norm
    ):
        raise RuntimeError(
            "Non-finite gradient norm."
        )

    optimizer.step()

    synchronize(
        device
    )

    return {
        **loss_details,
        "gradient_norm_before_clipping": (
            gradient_norm
        ),
        "effective_batch_cases": len(
            samples
        ),
    }


# =============================================================================
# Validation metrics
# =============================================================================

def choose_youden_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    positives = int(
        np.sum(
            labels == 1
        )
    )

    negatives = int(
        np.sum(
            labels == 0
        )
    )

    if positives <= 0 or negatives <= 0:
        raise RuntimeError(
            "Threshold selection requires both "
            "positive and negative labels."
        )

    unique = np.unique(
        probabilities
    )

    candidates = np.unique(
        np.concatenate(
            [
                np.array(
                    [
                        0.0,
                        0.5,
                        1.0,
                    ],
                    dtype=np.float64,
                ),
                unique,
            ]
        )
    )

    best = None

    for threshold in candidates:
        predictions = (
            probabilities
            >= threshold
        ).astype(
            np.int64
        )

        tp = int(
            np.sum(
                (
                    predictions == 1
                )
                & (
                    labels == 1
                )
            )
        )

        tn = int(
            np.sum(
                (
                    predictions == 0
                )
                & (
                    labels == 0
                )
            )
        )

        fp = int(
            np.sum(
                (
                    predictions == 1
                )
                & (
                    labels == 0
                )
            )
        )

        fn = int(
            np.sum(
                (
                    predictions == 0
                )
                & (
                    labels == 1
                )
            )
        )

        sensitivity = (
            tp
            / positives
        )

        specificity = (
            tn
            / negatives
        )

        balanced_accuracy = (
            sensitivity
            + specificity
        ) / 2.0

        candidate = {
            "threshold": float(
                threshold
            ),
            "balanced_accuracy": float(
                balanced_accuracy
            ),
            "sensitivity": float(
                sensitivity
            ),
            "specificity": float(
                specificity
            ),
            "youden_j": float(
                sensitivity
                + specificity
                - 1.0
            ),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "positive_count": positives,
            "negative_count": negatives,
        }

        ranking = (
            candidate[
                "balanced_accuracy"
            ],
            -abs(
                candidate[
                    "threshold"
                ]
                - 0.5
            ),
            -candidate[
                "threshold"
            ],
        )

        if (
            best is None
            or ranking
            > best[
                "_ranking"
            ]
        ):
            candidate[
                "_ranking"
            ] = ranking

            best = candidate

    best.pop(
        "_ranking"
    )

    return best


def validate_arm(
    model: EndToEndEfficientNetMIL,
    arm: str,
    validation_case_keys: list[str],
    window_schedule: dict[
        tuple[int, str, str],
        list[dict[str, int]],
    ],
    case_records: dict[
        str,
        dict[str, Any],
    ],
    mask_rows: dict[
        tuple[str, str],
        dict[str, Any],
    ],
    loader_module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()

    probabilities = []
    labels = []
    masks = []
    case_keys = []

    started = time.perf_counter()

    with torch.no_grad():
        for index, case_key in enumerate(
            validation_case_keys,
            start=1,
        ):
            scheduled_windows = (
                window_schedule[
                    (
                        0,
                        "val",
                        case_key,
                    )
                ]
            )

            sample = build_case_tensor(
                arm=arm,
                split="val",
                case_key=case_key,
                scheduled_windows=(
                    scheduled_windows
                ),
                case_records=case_records,
                mask_rows=mask_rows,
                loader_module=loader_module,
            )

            logits, _ = forward_case(
                model=model,
                sample=sample,
                device=device,
                loader_module=loader_module,
                use_gradient_checkpointing=(
                    False
                ),
            )

            probabilities.append(
                torch.sigmoid(
                    logits.squeeze(
                        0
                    )
                ).detach().cpu()
                .numpy()
            )

            labels.append(
                sample[
                    "labels"
                ].numpy()
            )

            masks.append(
                sample[
                    "supervision_masks"
                ].numpy()
            )

            case_keys.append(
                case_key
            )

            del logits
            del sample

            if (
                index
                % PROGRESS_INTERVAL_CASES
                == 0
            ):
                print(
                    f"  validation {arm}: "
                    f"{index}/"
                    f"{len(validation_case_keys)}"
                )

    probability_array = np.stack(
        probabilities,
        axis=0,
    )

    label_array = np.stack(
        labels,
        axis=0,
    )

    mask_array = np.stack(
        masks,
        axis=0,
    )

    primary_metrics = {}

    for target in PRIMARY_TARGETS:
        target_index = (
            TARGET_TO_INDEX[
                target
            ]
        )

        active = (
            mask_array[
                :,
                target_index,
            ]
            > 0.5
        )

        primary_metrics[
            target
        ] = choose_youden_threshold(
            probabilities=(
                probability_array[
                    active,
                    target_index,
                ]
            ),
            labels=(
                label_array[
                    active,
                    target_index,
                ]
            ),
        )

    primary_mean = float(
        np.mean(
            [
                primary_metrics[
                    target
                ][
                    "balanced_accuracy"
                ]
                for target in (
                    PRIMARY_TARGETS
                )
            ]
        )
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    return {
        "primary_mean_balanced_accuracy": (
            primary_mean
        ),
        "primary_metrics": (
            primary_metrics
        ),
        "validation_case_count": len(
            validation_case_keys
        ),
        "validation_window_count": sum(
            len(
                window_schedule[
                    (
                        0,
                        "val",
                        case_key,
                    )
                ]
            )
            for case_key in (
                validation_case_keys
            )
        ),
        "runtime_seconds": float(
            elapsed
        ),
        "test_used": False,
        "report_text_used": False,
    }


# =============================================================================
# Checkpoints and resume
# =============================================================================

def arm_name(
    arm: str,
) -> str:
    return (
        "arm_A_hu_only"
        if arm == "A"
        else "arm_B_hu_plus_mask"
    )


def arm_root(
    arm: str,
) -> Path:
    return (
        RUN_ROOT
        / arm_name(
            arm
        )
    )


def checkpoint_paths(
    arm: str,
) -> dict[str, Path]:
    root = arm_root(
        arm
    )

    return {
        "root": root,
        "last": (
            root
            / "checkpoints"
            / "last_checkpoint.pt"
        ),
        "best": (
            root
            / "checkpoints"
            / "best_checkpoint.pt"
        ),
        "history": (
            root
            / "metrics"
            / "epoch_history.csv"
        ),
        "summary": (
            root
            / "training_summary.json"
        ),
    }


def checkpoint_payload(
    arm: str,
    model: EndToEndEfficientNetMIL,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_epoch: int,
    best_score: float,
    patience_counter: int,
    history_rows: list[
        dict[str, Any]
    ],
    protocol_sha256: str,
    shared_initialization_sha256: str,
    schedule_sha256: str,
) -> dict[str, Any]:
    return {
        "version": VERSION,
        "saved_utc": utc_now(),
        "arm": arm,
        "epoch": int(
            epoch
        ),
        "best_epoch": int(
            best_epoch
        ),
        "best_score": float(
            best_score
        ),
        "patience_counter": int(
            patience_counter
        ),
        "model_state_dict": (
            state_dict_to_cpu(
                model.state_dict()
            )
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
        ),
        "history_rows": (
            history_rows
        ),
        "protocol_sha256": (
            protocol_sha256
        ),
        "shared_initialization_sha256": (
            shared_initialization_sha256
        ),
        "schedule_sha256": (
            schedule_sha256
        ),
        "test_used": False,
        "report_text_used": False,
    }


def load_arm_checkpoint(
    path: Path,
    arm: str,
    model: EndToEndEfficientNetMIL,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    protocol_sha256: str,
    shared_initialization_sha256: str,
    schedule_sha256: str,
) -> dict[str, Any]:
    payload = load_torch(
        path,
        map_location="cpu",
    )

    if payload.get(
        "version"
    ) != VERSION:
        raise RuntimeError(
            "Checkpoint version mismatch."
        )

    if payload.get(
        "arm"
    ) != arm:
        raise RuntimeError(
            "Checkpoint arm mismatch."
        )

    expected_hashes = {
        "protocol_sha256": (
            protocol_sha256
        ),
        "shared_initialization_sha256": (
            shared_initialization_sha256
        ),
        "schedule_sha256": (
            schedule_sha256
        ),
    }

    for key, expected in (
        expected_hashes.items()
    ):
        if payload.get(key) != expected:
            raise RuntimeError(
                f"Checkpoint hash mismatch: "
                f"{key}"
            )

    if payload.get(
        "test_used"
    ) is not False:
        raise RuntimeError(
            "Checkpoint metadata indicates "
            "test use."
        )

    if payload.get(
        "report_text_used"
    ) is not False:
        raise RuntimeError(
            "Checkpoint metadata indicates "
            "report-text use."
        )

    model.load_state_dict(
        payload[
            "model_state_dict"
        ],
        strict=True,
    )

    optimizer.load_state_dict(
        payload[
            "optimizer_state_dict"
        ]
    )

    optimizer_to_device(
        optimizer,
        device,
    )

    scheduler.load_state_dict(
        payload[
            "scheduler_state_dict"
        ]
    )

    model.set_deterministic_train_mode()

    return payload


# =============================================================================
# Production arm training
# =============================================================================

def train_arm(
    arm: str,
    context: dict[str, Any],
) -> dict[str, Any]:
    protocol = context[
        "dependencies"
    ][
        "protocol"
    ]

    protocol_sha256 = context[
        "dependencies"
    ][
        "protocol_sha256"
    ]

    schedule_sha256 = context[
        "dependencies"
    ][
        "window_schedule_sha256"
    ]

    loader_module = context[
        "loader_module"
    ]

    device = context[
        "device"
    ]

    shared_payload = (
        create_shared_initialization(
            loader_module=loader_module,
            output_path=(
                SHARED_INITIALIZATION_PATH
            ),
            metadata_path=(
                SHARED_INITIALIZATION_METADATA_PATH
            ),
            protocol_sha256=(
                protocol_sha256
            ),
        )
    )

    shared_initialization_sha256 = (
        sha256_file(
            SHARED_INITIALIZATION_PATH
        )
    )

    model, _ = build_arm_model(
        arm=arm,
        shared_payload=shared_payload,
        loader_module=loader_module,
        device=device,
    )

    optimizer = build_optimizer(
        model,
        protocol,
    )

    scheduler = build_scheduler(
        optimizer,
        protocol,
    )

    paths = checkpoint_paths(
        arm
    )

    paths[
        "root"
    ].mkdir(
        parents=True,
        exist_ok=True,
    )

    start_epoch = 1
    best_epoch = 0
    best_score = -math.inf
    patience_counter = 0
    history_rows: list[
        dict[str, Any]
    ] = []

    if paths[
        "last"
    ].exists():
        payload = load_arm_checkpoint(
            path=paths[
                "last"
            ],
            arm=arm,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            protocol_sha256=(
                protocol_sha256
            ),
            shared_initialization_sha256=(
                shared_initialization_sha256
            ),
            schedule_sha256=(
                schedule_sha256
            ),
        )

        start_epoch = int(
            payload[
                "epoch"
            ]
        ) + 1

        best_epoch = int(
            payload[
                "best_epoch"
            ]
        )

        best_score = float(
            payload[
                "best_score"
            ]
        )

        patience_counter = int(
            payload[
                "patience_counter"
            ]
        )

        history_rows = list(
            payload[
                "history_rows"
            ]
        )

        print(
            f"Resuming arm {arm} from "
            f"epoch {start_epoch}."
        )

    max_epochs = int(
        protocol[
            "epochs"
        ][
            "maximum"
        ]
    )

    early_stopping = protocol[
        "epochs"
    ]

    gradient_clip_norm = float(
        protocol[
            "optimization"
        ][
            "gradient_clip_norm"
        ]
    )

    accumulation_cases = int(
        protocol[
            "optimization"
        ][
            "gradient_accumulation_cases"
        ]
    )

    validation_case_keys = sorted(
        [
            case_key
            for case_key, entry in (
                context[
                    "case_records"
                ].items()
            )
            if entry[
                "split"
            ] == "val"
        ]
    )

    status = "COMPLETED_MAX_EPOCHS"

    for epoch in range(
        start_epoch,
        max_epochs + 1,
    ):
        epoch_started = (
            time.perf_counter()
        )

        pu_weight = pu_weight_for_epoch(
            protocol,
            epoch,
        )

        case_order = context[
            "case_order"
        ][
            epoch
        ]

        epoch_loss_rows = []
        effective_batch = []

        for case_index, case_key in enumerate(
            case_order,
            start=1,
        ):
            scheduled_windows = context[
                "window_schedule"
            ][
                (
                    epoch,
                    "train",
                    case_key,
                )
            ]

            sample = build_case_tensor(
                arm=arm,
                split="train",
                case_key=case_key,
                scheduled_windows=(
                    scheduled_windows
                ),
                case_records=context[
                    "case_records"
                ],
                mask_rows=context[
                    "mask_rows"
                ],
                loader_module=loader_module,
            )

            effective_batch.append(
                sample
            )

            is_last_case = (
                case_index
                == len(
                    case_order
                )
            )

            if (
                len(
                    effective_batch
                )
                == accumulation_cases
                or is_last_case
            ):
                update_details = (
                    exact_two_pass_update(
                        model=model,
                        optimizer=optimizer,
                        samples=effective_batch,
                        device=device,
                        loader_module=(
                            loader_module
                        ),
                        target_policy=context[
                            "target_policy"
                        ],
                        pu_weight=pu_weight,
                        gradient_clip_norm=(
                            gradient_clip_norm
                        ),
                    )
                )

                epoch_loss_rows.append(
                    update_details
                )

                effective_batch = []

                empty_device_cache(
                    device
                )

            if (
                case_index
                % PROGRESS_INTERVAL_CASES
                == 0
            ):
                print(
                    f"  train arm {arm} "
                    f"epoch {epoch}: "
                    f"{case_index}/"
                    f"{len(case_order)}"
                )

        validation = validate_arm(
            model=model,
            arm=arm,
            validation_case_keys=(
                validation_case_keys
            ),
            window_schedule=context[
                "window_schedule"
            ],
            case_records=context[
                "case_records"
            ],
            mask_rows=context[
                "mask_rows"
            ],
            loader_module=loader_module,
            device=device,
        )

        score = float(
            validation[
                "primary_mean_balanced_accuracy"
            ]
        )

        scheduler.step(
            score
        )

        minimum_delta = float(
            early_stopping[
                "early_stopping_min_delta"
            ]
        )

        improved = (
            score
            > best_score
            + minimum_delta
        )

        if improved:
            best_score = score
            best_epoch = epoch
            patience_counter = 0

        else:
            patience_counter += 1

        elapsed = (
            time.perf_counter()
            - epoch_started
        )

        row = {
            "epoch": epoch,
            "arm": arm,
            "pu_weight": pu_weight,
            "mean_total_loss": float(
                np.mean(
                    [
                        item[
                            "total_loss"
                        ]
                        for item in (
                            epoch_loss_rows
                        )
                    ]
                )
            ),
            "mean_masked_bce_loss": float(
                np.mean(
                    [
                        item[
                            "masked_bce_loss"
                        ]
                        for item in (
                            epoch_loss_rows
                        )
                    ]
                )
            ),
            "mean_nnpu_loss": float(
                np.mean(
                    [
                        item[
                            "nnpu_loss"
                        ]
                        for item in (
                            epoch_loss_rows
                        )
                    ]
                )
            ),
            "mean_gradient_norm": float(
                np.mean(
                    [
                        item[
                            "gradient_norm_before_clipping"
                        ]
                        for item in (
                            epoch_loss_rows
                        )
                    ]
                )
            ),
            "validation_primary_mean_bacc": (
                score
            ),
            "validation_ggo_bacc": float(
                validation[
                    "primary_metrics"
                ][
                    "ground_glass_opacity"
                ][
                    "balanced_accuracy"
                ]
            ),
            "validation_reticulation_bacc": (
                float(
                    validation[
                        "primary_metrics"
                    ][
                        "reticulation_or_fibrosis"
                    ][
                        "balanced_accuracy"
                    ]
                )
            ),
            "validation_ggo_threshold": float(
                validation[
                    "primary_metrics"
                ][
                    "ground_glass_opacity"
                ][
                    "threshold"
                ]
            ),
            "validation_reticulation_threshold": (
                float(
                    validation[
                        "primary_metrics"
                    ][
                        "reticulation_or_fibrosis"
                    ][
                        "threshold"
                    ]
                )
            ),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "patience_counter": (
                patience_counter
            ),
            "backbone_lr": float(
                optimizer.param_groups[
                    0
                ][
                    "lr"
                ]
            ),
            "mil_head_lr": float(
                optimizer.param_groups[
                    1
                ][
                    "lr"
                ]
            ),
            "runtime_seconds": float(
                elapsed
            ),
        }

        history_rows.append(
            row
        )

        payload = checkpoint_payload(
            arm=arm,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_epoch=best_epoch,
            best_score=best_score,
            patience_counter=(
                patience_counter
            ),
            history_rows=history_rows,
            protocol_sha256=(
                protocol_sha256
            ),
            shared_initialization_sha256=(
                shared_initialization_sha256
            ),
            schedule_sha256=(
                schedule_sha256
            ),
        )

        atomic_torch_save(
            paths[
                "last"
            ],
            payload,
        )

        if improved:
            atomic_torch_save(
                paths[
                    "best"
                ],
                payload,
            )

        atomic_write_csv(
            paths[
                "history"
            ],
            history_rows,
        )

        print(
            f"Epoch {epoch:02d}/{max_epochs} "
            f"| arm={arm} "
            f"| PU={pu_weight:.3f} "
            f"| train="
            f"{row['mean_total_loss']:.6f} "
            f"| val_primary={score:.6f} "
            f"| GGO="
            f"{row['validation_ggo_bacc']:.6f} "
            f"| Retic="
            f"{row['validation_reticulation_bacc']:.6f} "
            f"| best={best_score:.6f}"
            f"@{best_epoch} "
            f"| patience="
            f"{patience_counter}/"
            f"{early_stopping['early_stopping_patience']}"
        )

        if (
            epoch
            >= int(
                early_stopping[
                    "minimum_before_early_stop"
                ]
            )
            and patience_counter
            >= int(
                early_stopping[
                    "early_stopping_patience"
                ]
            )
        ):
            status = (
                "COMPLETED_EARLY_STOPPING"
            )

            print(
                f"Early stopping arm {arm} "
                f"at epoch {epoch}."
            )

            break

    if not paths[
        "best"
    ].exists():
        raise RuntimeError(
            f"Best checkpoint missing for "
            f"arm {arm}."
        )

    best_payload = load_torch(
        paths[
            "best"
        ],
        map_location="cpu",
    )

    best_history = [
        row
        for row in history_rows
        if int(
            row[
                "epoch"
            ]
        ) == int(
            best_payload[
                "best_epoch"
            ]
        )
    ]

    if len(
        best_history
    ) != 1:
        raise RuntimeError(
            "Best epoch was not found exactly "
            "once in history."
        )

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": status,
        "arm": arm,
        "arm_name": arm_name(
            arm
        ),
        "completed_epochs": len(
            history_rows
        ),
        "best_epoch": int(
            best_payload[
                "best_epoch"
            ]
        ),
        "best_primary_mean_balanced_accuracy": (
            float(
                best_payload[
                    "best_score"
                ]
            )
        ),
        "best_epoch_metrics": (
            best_history[
                0
            ]
        ),
        "last_checkpoint": str(
            paths[
                "last"
            ]
        ),
        "last_checkpoint_sha256": (
            sha256_file(
                paths[
                    "last"
                ]
            )
        ),
        "best_checkpoint": str(
            paths[
                "best"
            ]
        ),
        "best_checkpoint_sha256": (
            sha256_file(
                paths[
                    "best"
                ]
            )
        ),
        "history": str(
            paths[
                "history"
            ]
        ),
        "test_used": False,
        "report_text_used": False,
    }

    atomic_write_json(
        paths[
            "summary"
        ],
        summary,
    )

    del model
    del optimizer
    del scheduler

    empty_device_cache(
        device
    )

    return summary


# =============================================================================
# Promotion comparison
# =============================================================================

def compare_completed_arms() -> dict[str, Any]:
    arm_a_summary_path = (
        checkpoint_paths(
            "A"
        )[
            "summary"
        ]
    )

    arm_b_summary_path = (
        checkpoint_paths(
            "B"
        )[
            "summary"
        ]
    )

    arm_a = read_json(
        arm_a_summary_path
    )

    arm_b = read_json(
        arm_b_summary_path
    )

    arm_a_metrics = arm_a[
        "best_epoch_metrics"
    ]

    arm_b_metrics = arm_b[
        "best_epoch_metrics"
    ]

    primary_delta = (
        float(
            arm_b[
                "best_primary_mean_balanced_accuracy"
            ]
        )
        - float(
            arm_a[
                "best_primary_mean_balanced_accuracy"
            ]
        )
    )

    ggo_delta = (
        float(
            arm_b_metrics[
                "validation_ggo_bacc"
            ]
        )
        - float(
            arm_a_metrics[
                "validation_ggo_bacc"
            ]
        )
    )

    reticulation_delta = (
        float(
            arm_b_metrics[
                "validation_reticulation_bacc"
            ]
        )
        - float(
            arm_a_metrics[
                "validation_reticulation_bacc"
            ]
        )
    )

    minimum_delta = 0.005
    maximum_drop = 0.01

    mean_condition = (
        primary_delta
        >= minimum_delta
    )

    ggo_condition = (
        ggo_delta
        >= -maximum_drop
    )

    reticulation_condition = (
        reticulation_delta
        >= -maximum_drop
    )

    promote_mask = (
        mean_condition
        and ggo_condition
        and reticulation_condition
    )

    decision = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED",
        "decision": (
            "PROMOTE_HU_PLUS_MASK"
            if promote_mask
            else "RETAIN_HU_ONLY"
        ),
        "arm_A_hu_only": {
            "best_epoch": arm_a[
                "best_epoch"
            ],
            "primary_mean_balanced_accuracy": (
                arm_a[
                    "best_primary_mean_balanced_accuracy"
                ]
            ),
            "ggo_balanced_accuracy": (
                arm_a_metrics[
                    "validation_ggo_bacc"
                ]
            ),
            "reticulation_balanced_accuracy": (
                arm_a_metrics[
                    "validation_reticulation_bacc"
                ]
            ),
            "best_checkpoint": (
                arm_a[
                    "best_checkpoint"
                ]
            ),
        },
        "arm_B_hu_plus_mask": {
            "best_epoch": arm_b[
                "best_epoch"
            ],
            "primary_mean_balanced_accuracy": (
                arm_b[
                    "best_primary_mean_balanced_accuracy"
                ]
            ),
            "ggo_balanced_accuracy": (
                arm_b_metrics[
                    "validation_ggo_bacc"
                ]
            ),
            "reticulation_balanced_accuracy": (
                arm_b_metrics[
                    "validation_reticulation_bacc"
                ]
            ),
            "best_checkpoint": (
                arm_b[
                    "best_checkpoint"
                ]
            ),
        },
        "paired_deltas_B_minus_A": {
            "primary_mean_balanced_accuracy": (
                primary_delta
            ),
            "ground_glass_opacity": (
                ggo_delta
            ),
            "reticulation_or_fibrosis": (
                reticulation_delta
            ),
        },
        "promotion_rule": {
            "minimum_primary_mean_delta": (
                minimum_delta
            ),
            "maximum_allowed_single_primary_"
            "drop": (
                maximum_drop
            ),
        },
        "conditions": {
            "primary_mean_condition": (
                mean_condition
            ),
            "ggo_no_excessive_drop": (
                ggo_condition
            ),
            "reticulation_no_excessive_drop": (
                reticulation_condition
            ),
        },
        "test_used": False,
        "report_text_used": False,
    }

    atomic_write_json(
        PROMOTION_DECISION_PATH,
        decision,
    )

    return decision


# =============================================================================
# Production trainer smoke
# =============================================================================

def select_smoke_cases(
    case_order: dict[int, list[str]],
    case_records: dict[
        str,
        dict[str, Any],
    ],
    loader_module,
) -> list[str]:
    candidates = case_order[
        1
    ]

    selected = []
    covered_pu = set()
    positive_primary = False
    negative_primary = False

    target_policy = load_target_policy()

    for case_key in candidates:
        labels, masks, _ = (
            loader_module
            .resolve_supervision(
                case_records[
                    case_key
                ][
                    "record"
                ]
            )
        )

        case_pu = {
            target
            for target in TARGET_ORDER
            if (
                target_policy[
                    "by_target"
                ][
                    target
                ][
                    "loss_mode"
                ]
                == "nnpu"
                and masks[
                    TARGET_TO_INDEX[
                        target
                    ]
                ]
                == 1
                and labels[
                    TARGET_TO_INDEX[
                        target
                    ]
                ]
                == 1
            )
        }

        primary_pair = (
            labels[
                PRIMARY_INDICES[
                    0
                ]
            ],
            labels[
                PRIMARY_INDICES[
                    1
                ]
            ],
        )

        primary_masks = (
            masks[
                PRIMARY_INDICES[
                    0
                ]
            ],
            masks[
                PRIMARY_INDICES[
                    1
                ]
            ],
        )

        adds_information = bool(
            case_pu
            - covered_pu
        )

        if (
            primary_masks == (
                1,
                1,
            )
            and primary_pair == (
                1,
                1,
            )
            and not positive_primary
        ):
            adds_information = True

        if (
            primary_masks == (
                1,
                1,
            )
            and primary_pair == (
                0,
                0,
            )
            and not negative_primary
        ):
            adds_information = True

        if not adds_information:
            continue

        selected.append(
            case_key
        )

        covered_pu.update(
            case_pu
        )

        if (
            primary_masks == (
                1,
                1,
            )
            and primary_pair == (
                1,
                1,
            )
        ):
            positive_primary = True

        if (
            primary_masks == (
                1,
                1,
            )
            and primary_pair == (
                0,
                0,
            )
        ):
            negative_primary = True

        if len(
            selected
        ) >= SMOKE_CASE_COUNT:
            break

    for case_key in candidates:
        if len(
            selected
        ) >= SMOKE_CASE_COUNT:
            break

        if case_key not in selected:
            selected.append(
                case_key
            )

    if len(
        selected
    ) != SMOKE_CASE_COUNT:
        raise RuntimeError(
            "Could not select eight smoke "
            "cases."
        )

    if not (
        positive_primary
        and negative_primary
    ):
        raise RuntimeError(
            "Smoke cases do not contain both "
            "positive and negative primary "
            "examples."
        )

    return selected


def run_smoke(
    context: dict[str, Any],
) -> dict[str, Any]:
    if SMOKE_OUTPUT_ROOT.exists():
        raise RuntimeError(
            "Production-trainer smoke output "
            "already exists: "
            f"{SMOKE_OUTPUT_ROOT}"
        )

    SMOKE_OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    script_copy_root = (
        SMOKE_OUTPUT_ROOT
        / "scripts"
    )

    script_copy_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        Path(__file__),
        script_copy_root
        / Path(__file__).name,
    )

    loader_module = context[
        "loader_module"
    ]

    device = context[
        "device"
    ]

    protocol = context[
        "dependencies"
    ][
        "protocol"
    ]

    protocol_sha256 = context[
        "dependencies"
    ][
        "protocol_sha256"
    ]

    smoke_shared_path = (
        SMOKE_OUTPUT_ROOT
        / "shared_initialization"
        / "paired_initial_state.pt"
    )

    smoke_shared_metadata = (
        SMOKE_OUTPUT_ROOT
        / "shared_initialization"
        / "paired_initial_state_metadata.json"
    )

    shared_payload = (
        create_shared_initialization(
            loader_module=loader_module,
            output_path=smoke_shared_path,
            metadata_path=(
                smoke_shared_metadata
            ),
            protocol_sha256=(
                protocol_sha256
            ),
        )
    )

    model_a, _ = build_arm_model(
        arm="A",
        shared_payload=shared_payload,
        loader_module=loader_module,
        device=device,
    )

    model_b, first_conv_name_b = (
        build_arm_model(
            arm="B",
            shared_payload=shared_payload,
            loader_module=loader_module,
            device=device,
        )
    )

    smoke_case_keys = select_smoke_cases(
        case_order=context[
            "case_order"
        ],
        case_records=context[
            "case_records"
        ],
        loader_module=loader_module,
    )

    smoke_samples_a = []
    smoke_samples_b = []

    for case_key in smoke_case_keys:
        schedule = context[
            "window_schedule"
        ][
            (
                1,
                "train",
                case_key,
            )
        ][
            :SMOKE_WINDOWS_PER_CASE
        ]

        smoke_samples_a.append(
            build_case_tensor(
                arm="A",
                split="train",
                case_key=case_key,
                scheduled_windows=(
                    schedule
                ),
                case_records=context[
                    "case_records"
                ],
                mask_rows=context[
                    "mask_rows"
                ],
                loader_module=loader_module,
            )
        )

        smoke_samples_b.append(
            build_case_tensor(
                arm="B",
                split="train",
                case_key=case_key,
                scheduled_windows=(
                    schedule
                ),
                case_records=context[
                    "case_records"
                ],
                mask_rows=context[
                    "mask_rows"
                ],
                loader_module=loader_module,
            )
        )

    # Initial paired equivalence.
    with torch.no_grad():
        logits_a, attention_a = (
            forward_case(
                model=model_a,
                sample=smoke_samples_a[
                    0
                ],
                device=device,
                loader_module=loader_module,
                use_gradient_checkpointing=(
                    False
                ),
            )
        )

        logits_b, attention_b = (
            forward_case(
                model=model_b,
                sample=smoke_samples_b[
                    0
                ],
                device=device,
                loader_module=loader_module,
                use_gradient_checkpointing=(
                    False
                ),
            )
        )

    initial_logit_difference = float(
        torch.max(
            torch.abs(
                logits_a
                - logits_b
            )
        ).detach().cpu().item()
    )

    initial_attention_difference = float(
        torch.max(
            torch.abs(
                attention_a
                - attention_b
            )
        ).detach().cpu().item()
    )

    if initial_logit_difference > (
        INITIAL_PAIRING_TOLERANCE
    ):
        raise RuntimeError(
            "Initial arm logits are not "
            "paired."
        )

    if initial_attention_difference > (
        INITIAL_PAIRING_TOLERANCE
    ):
        raise RuntimeError(
            "Initial arm attention is not "
            "paired."
        )

    # Gradient-checkpointing forward equivalence.
    model_a.zero_grad(
        set_to_none=True
    )

    logits_plain, _ = forward_case(
        model=model_a,
        sample=smoke_samples_a[
            0
        ],
        device=device,
        loader_module=loader_module,
        use_gradient_checkpointing=False,
    )

    logits_checkpointed, _ = (
        forward_case(
            model=model_a,
            sample=smoke_samples_a[
                0
            ],
            device=device,
            loader_module=loader_module,
            use_gradient_checkpointing=True,
        )
    )

    checkpoint_difference = float(
        torch.max(
            torch.abs(
                logits_plain
                - logits_checkpointed
            )
        ).detach().cpu().item()
    )

    if checkpoint_difference > (
        CHECKPOINT_EQUIVALENCE_TOLERANCE
    ):
        raise RuntimeError(
            "Checkpointed/non-checkpointed "
            "forward mismatch."
        )

    # Exact two-pass update on both arms.
    optimizer_a = build_optimizer(
        model_a,
        protocol,
    )

    optimizer_b = build_optimizer(
        model_b,
        protocol,
    )

    disabled_a_before = (
        state_dict_to_cpu(
            model_a.mil.heads[
                DISABLED_INDEX
            ].state_dict()
        )
    )

    disabled_b_before = (
        state_dict_to_cpu(
            model_b.mil.heads[
                DISABLED_INDEX
            ].state_dict()
        )
    )

    first_conv_b = dict(
        model_b.backbone.named_modules()
    )[
        first_conv_name_b
    ]

    mask_weights_before = (
        first_conv_b.weight[
            :,
            3:,
        ].detach().cpu().clone()
    )

    update_a = exact_two_pass_update(
        model=model_a,
        optimizer=optimizer_a,
        samples=smoke_samples_a,
        device=device,
        loader_module=loader_module,
        target_policy=context[
            "target_policy"
        ],
        pu_weight=SMOKE_PU_WEIGHT,
        gradient_clip_norm=float(
            protocol[
                "optimization"
            ][
                "gradient_clip_norm"
            ]
        ),
    )

    update_b = exact_two_pass_update(
        model=model_b,
        optimizer=optimizer_b,
        samples=smoke_samples_b,
        device=device,
        loader_module=loader_module,
        target_policy=context[
            "target_policy"
        ],
        pu_weight=SMOKE_PU_WEIGHT,
        gradient_clip_norm=float(
            protocol[
                "optimization"
            ][
                "gradient_clip_norm"
            ]
        ),
    )

    mask_weight_change = float(
        torch.max(
            torch.abs(
                first_conv_b.weight[
                    :,
                    3:,
                ].detach().cpu()
                - mask_weights_before
            )
        ).item()
    )

    if mask_weight_change <= 0.0:
        raise RuntimeError(
            "Mask-channel weights did not "
            "change in production smoke."
        )

    disabled_a_after = (
        state_dict_to_cpu(
            model_a.mil.heads[
                DISABLED_INDEX
            ].state_dict()
        )
    )

    disabled_b_after = (
        state_dict_to_cpu(
            model_b.mil.heads[
                DISABLED_INDEX
            ].state_dict()
        )
    )

    disabled_a_difference = (
        max_state_dict_difference(
            disabled_a_before,
            disabled_a_after,
        )
    )

    disabled_b_difference = (
        max_state_dict_difference(
            disabled_b_before,
            disabled_b_after,
        )
    )

    if disabled_a_difference != 0.0:
        raise RuntimeError(
            "Disabled arm-A head changed."
        )

    if disabled_b_difference != 0.0:
        raise RuntimeError(
            "Disabled arm-B head changed."
        )

    # Resume round-trip on arm A.
    scheduler_a = build_scheduler(
        optimizer_a,
        protocol,
    )

    smoke_checkpoint_path = (
        SMOKE_OUTPUT_ROOT
        / "resume"
        / "arm_A_smoke_checkpoint.pt"
    )

    smoke_schedule_hash = context[
        "dependencies"
    ][
        "window_schedule_sha256"
    ]

    payload = checkpoint_payload(
        arm="A",
        model=model_a,
        optimizer=optimizer_a,
        scheduler=scheduler_a,
        epoch=1,
        best_epoch=1,
        best_score=0.5,
        patience_counter=0,
        history_rows=[
            {
                "epoch": 1,
                "smoke": 1,
            }
        ],
        protocol_sha256=(
            protocol_sha256
        ),
        shared_initialization_sha256=(
            sha256_file(
                smoke_shared_path
            )
        ),
        schedule_sha256=(
            smoke_schedule_hash
        ),
    )

    atomic_torch_save(
        smoke_checkpoint_path,
        payload,
    )

    model_a_resumed, _ = (
        build_arm_model(
            arm="A",
            shared_payload=(
                shared_payload
            ),
            loader_module=loader_module,
            device=device,
        )
    )

    optimizer_a_resumed = (
        build_optimizer(
            model_a_resumed,
            protocol,
        )
    )

    scheduler_a_resumed = (
        build_scheduler(
            optimizer_a_resumed,
            protocol,
        )
    )

    load_arm_checkpoint(
        path=smoke_checkpoint_path,
        arm="A",
        model=model_a_resumed,
        optimizer=optimizer_a_resumed,
        scheduler=scheduler_a_resumed,
        device=device,
        protocol_sha256=(
            protocol_sha256
        ),
        shared_initialization_sha256=(
            sha256_file(
                smoke_shared_path
            )
        ),
        schedule_sha256=(
            smoke_schedule_hash
        ),
    )

    resume_parameter_difference = (
        max_state_dict_difference(
            state_dict_to_cpu(
                model_a.state_dict()
            ),
            state_dict_to_cpu(
                model_a_resumed.state_dict()
            ),
        )
    )

    if resume_parameter_difference > (
        RESUME_PARAMETER_TOLERANCE
    ):
        raise RuntimeError(
            "Resume model parameters differ."
        )

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": "PASSED",
        "device": str(
            device
        ),
        "selected_train_cases": (
            smoke_case_keys
        ),
        "windows_per_case": (
            SMOKE_WINDOWS_PER_CASE
        ),
        "initial_pairing": {
            "logit_max_abs_difference": (
                initial_logit_difference
            ),
            "attention_max_abs_difference": (
                initial_attention_difference
            ),
        },
        "gradient_checkpointing": {
            "forward_max_abs_difference": (
                checkpoint_difference
            ),
            "tolerance": (
                CHECKPOINT_EQUIVALENCE_TOLERANCE
            ),
        },
        "arm_A_update": (
            update_a
        ),
        "arm_B_update": (
            update_b
        ),
        "mask_channel_weight_max_change": (
            mask_weight_change
        ),
        "disabled_head_max_change": {
            "arm_A": (
                disabled_a_difference
            ),
            "arm_B": (
                disabled_b_difference
            ),
        },
        "resume": {
            "checkpoint": str(
                smoke_checkpoint_path
            ),
            "checkpoint_sha256": (
                sha256_file(
                    smoke_checkpoint_path
                )
            ),
            "model_parameter_max_abs_"
            "difference_after_reload": (
                resume_parameter_difference
            ),
        },
        "test_used": False,
        "report_text_used": False,
    }

    atomic_write_json(
        SMOKE_SUMMARY_PATH,
        summary,
    )

    print()
    print("=" * 122)
    print(
        " Paired End-to-End Production "
        "Trainer Smoke Summary v1"
    )
    print("=" * 122)
    print(
        "Status                       : "
        "PASSED"
    )
    print(
        f"Device                       : "
        f"{device}"
    )
    print(
        f"Smoke train cases            : "
        f"{len(smoke_case_keys)}"
    )
    print(
        f"Windows per case             : "
        f"{SMOKE_WINDOWS_PER_CASE}"
    )
    print(
        f"Initial logits max diff      : "
        f"{initial_logit_difference:.10f}"
    )
    print(
        f"Initial attention max diff   : "
        f"{initial_attention_difference:.10f}"
    )
    print(
        f"Checkpoint forward max diff  : "
        f"{checkpoint_difference:.10f}"
    )
    print(
        f"Arm A active nnPU targets    : "
        f"{len(update_a['active_nnpu_targets'])}"
    )
    print(
        f"Arm B active nnPU targets    : "
        f"{len(update_b['active_nnpu_targets'])}"
    )
    print(
        f"Mask weight max change       : "
        f"{mask_weight_change:.10f}"
    )
    print(
        f"Disabled head max change A/B : "
        f"{disabled_a_difference:.10f} / "
        f"{disabled_b_difference:.10f}"
    )
    print(
        f"Resume parameter max diff    : "
        f"{resume_parameter_difference:.10f}"
    )
    print(
        "Test used                   : false"
    )
    print(
        "Report text used            : false"
    )
    print(
        f"Summary                      : "
        f"{SMOKE_SUMMARY_PATH}"
    )
    print("=" * 122)

    return summary


# =============================================================================
# Context and command modes
# =============================================================================

def build_context() -> dict[str, Any]:
    dependencies = (
        validate_dependencies()
    )

    loader_module = load_module(
        LOADER_SCRIPT
    )

    case_records = (
        loader_module.load_case_records()
    )

    _, triplet_counts = (
        loader_module.load_triplet_groups()
    )

    mask_rows = (
        loader_module.load_mask_rows()
    )

    if len(
        case_records
    ) != sum(
        EXPECTED_CASE_COUNTS.values()
    ):
        raise RuntimeError(
            "Canonical case count changed."
        )

    if triplet_counts != (
        loader_module
        .EXPECTED_TRIPLET_COUNTS
    ):
        raise RuntimeError(
            "Official triplet counts changed."
        )

    if len(
        mask_rows
    ) != (
        EXPECTED_CASE_COUNTS[
            "train"
        ]
        + EXPECTED_CASE_COUNTS[
            "val"
        ]
    ):
        raise RuntimeError(
            "Development mask-cache count "
            "changed."
        )

    if any(
        split == "test"
        for split, _ in (
            mask_rows.keys()
        )
    ):
        raise RuntimeError(
            "Test mask entered trainer "
            "context."
        )

    target_policy = load_target_policy()
    case_order = load_case_order()
    window_schedule = (
        load_window_schedule()
    )

    train_keys = {
        case_key
        for case_key, entry in (
            case_records.items()
        )
        if entry[
            "split"
        ] == "train"
    }

    val_keys = {
        case_key
        for case_key, entry in (
            case_records.items()
        )
        if entry[
            "split"
        ] == "val"
    }

    if set(
        case_order[
            1
        ]
    ) != train_keys:
        raise RuntimeError(
            "Epoch-one case order does not "
            "cover the exact train split."
        )

    scheduled_val_keys = {
        case_key
        for (
            epoch,
            split,
            case_key,
        ) in window_schedule
        if (
            epoch == 0
            and split == "val"
        )
    }

    if scheduled_val_keys != val_keys:
        raise RuntimeError(
            "Validation schedule does not "
            "cover the exact validation split."
        )

    device = choose_device()

    if device.type != "mps":
        raise RuntimeError(
            "Locked production protocol "
            "requires MPS."
        )

    return {
        "dependencies": (
            dependencies
        ),
        "loader_module": (
            loader_module
        ),
        "case_records": (
            case_records
        ),
        "mask_rows": mask_rows,
        "target_policy": (
            target_policy
        ),
        "case_order": case_order,
        "window_schedule": (
            window_schedule
        ),
        "device": device,
    }


def print_preflight(
    context: dict[str, Any],
) -> None:
    protocol = context[
        "dependencies"
    ][
        "protocol"
    ]

    print()
    print("=" * 122)
    print(
        " Phase 4 Paired End-to-End "
        "Production Trainer Code "
        "Preflight v1"
    )
    print("=" * 122)
    print(
        "Dependency validation        : "
        "PASSED"
    )
    print(
        f"Train / Validation / Test    : "
        f"{EXPECTED_CASE_COUNTS['train']} / "
        f"{EXPECTED_CASE_COUNTS['val']} / 0"
    )
    print(
        "Arms                         : "
        "HU-only 3ch / HU+Mask 6ch"
    )
    print(
        "Execution                    : "
        "sequential, shared initialization"
    )
    print(
        f"Maximum epochs               : "
        f"{protocol['epochs']['maximum']}"
    )
    print(
        f"Train windows/case/epoch     : "
        f"{protocol['data']['train_windows_per_case_per_epoch']}"
    )
    print(
        f"Gradient accumulation cases  : "
        f"{protocol['optimization']['gradient_accumulation_cases']}"
    )
    print(
        "Effective nnPU implementation: "
        "exact two-pass logit gradient"
    )
    print(
        "Normalization behavior       : "
        "BN running stats frozen; "
        "all backbone weights trainable"
    )
    print(
        "Stochastic depth behavior    : "
        "disabled by deterministic eval "
        "behavior during optimization"
    )
    print(
        "Gradient checkpointing       : "
        "explicit torchvision feature-block "
        "checkpointing"
    )
    print(
        f"Loss modes                   : "
        f"{context['target_policy']['counts']}"
    )
    print(
        f"Device                       : "
        f"{context['device']}"
    )
    print(
        f"Production run root exists   : "
        f"{str(RUN_ROOT.exists()).lower()}"
    )
    print(
        f"Smoke output exists          : "
        f"{str(SMOKE_OUTPUT_ROOT.exists()).lower()}"
    )
    print(
        "Test used                    : false"
    )
    print(
        "Report text used             : false"
    )
    print(
        "Preflight status             : "
        "PASSED_AWAITING_PRODUCTION_"
        "TRAINER_SMOKE"
    )
    print("=" * 122)


def main() -> None:
    parser = argparse.ArgumentParser()

    mode = (
        parser.add_mutually_exclusive_group(
            required=True
        )
    )

    mode.add_argument(
        "--preflight-only",
        action="store_true",
    )

    mode.add_argument(
        "--smoke-only",
        action="store_true",
    )

    mode.add_argument(
        "--train-arm",
        choices=[
            "A",
            "B",
            "both",
        ],
    )

    mode.add_argument(
        "--compare-only",
        action="store_true",
    )

    args = parser.parse_args()

    context = build_context()

    print_preflight(
        context
    )

    if args.preflight_only:
        return

    if args.smoke_only:
        run_smoke(
            context
        )

        return

    if args.compare_only:
        decision = (
            compare_completed_arms()
        )

        print(
            json.dumps(
                decision,
                ensure_ascii=False,
                indent=2,
            )
        )

        return

    if args.train_arm in {
        "A",
        "both",
    }:
        summary_a = train_arm(
            "A",
            context,
        )

        print(
            json.dumps(
                summary_a,
                ensure_ascii=False,
                indent=2,
            )
        )

    if args.train_arm in {
        "B",
        "both",
    }:
        summary_b = train_arm(
            "B",
            context,
        )

        print(
            json.dumps(
                summary_b,
                ensure_ascii=False,
                indent=2,
            )
        )

    if args.train_arm == "both":
        decision = (
            compare_completed_arms()
        )

        print(
            json.dumps(
                decision,
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
