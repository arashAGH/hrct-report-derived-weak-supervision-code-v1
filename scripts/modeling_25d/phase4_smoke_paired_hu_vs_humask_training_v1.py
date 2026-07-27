#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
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
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


from hrct_public.paths import phase4_root

PHASE4 = phase4_root()

E2E_ROOT = (
    PHASE4
    / "05_modeling_25d_e2e_v1"
)

LOADER_SCRIPT = (
    E2E_ROOT
    / "04_tests"
    / "phase4_smoke_hu_mask_6ch_loader_v3.py"
)

LOADER_SUMMARY = (
    E2E_ROOT
    / "04_tests"
    / "hu_mask_6ch_loader_smoke_v3"
    / "smoke_summary.json"
)

ABLATION_PREFLIGHT_ROOT = (
    E2E_ROOT
    / "04_tests"
    / "paired_hu_vs_humask_ablation_preflight_v1"
)

ABLATION_PLAN = (
    ABLATION_PREFLIGHT_ROOT
    / "paired_ablation_plan_v1.json"
)

ABLATION_CASE_SCHEDULE = (
    ABLATION_PREFLIGHT_ROOT
    / "paired_case_schedule_v1.csv"
)

ABLATION_WINDOW_SCHEDULE = (
    ABLATION_PREFLIGHT_ROOT
    / "paired_window_schedule_v1.csv"
)

ABLATION_VALIDATION = (
    ABLATION_PREFLIGHT_ROOT
    / "paired_ablation_preflight_validation_v1.json"
)

OUTPUT_ROOT = (
    E2E_ROOT
    / "04_tests"
    / "paired_hu_vs_humask_training_smoke_v1"
)

SMOKE_PLAN_PATH = (
    OUTPUT_ROOT
    / "paired_training_smoke_plan_v1.json"
)

SMOKE_SUMMARY_PATH = (
    OUTPUT_ROOT
    / "paired_training_smoke_summary_v1.json"
)

SCRIPT_COPY_ROOT = (
    OUTPUT_ROOT
    / "scripts"
)

VERSION = (
    "phase4_paired_hu_vs_humask_"
    "training_smoke_v1"
)

EXPECTED_LOADER_SCRIPT_SHA256 = (
    "6cf392e45e35acf0d57f6cc2f9a40bd4"
    "2af8084b8ad4d9d89770850f0cedf27b"
)

EXPECTED_PREFLIGHT_SCRIPT_SHA256 = (
    "1b8be0bfbd11d261e0130c4c2de133f4"
    "2ce664f82f2aa5f855e3b808ac540b76"
)

PREFLIGHT_SCRIPT = (
    E2E_ROOT
    / "04_tests"
    / "phase4_preflight_paired_hu_vs_humask_ablation_v1.py"
)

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

PRIMARY_INDICES = [0, 1]

MASKED_BCE_INDICES = [
    0,
    1,
    2,
    8,
    9,
    10,
    11,
    12,
    13,
    15,
]

NNPU_INDICES = [
    3,
    4,
    5,
    6,
    7,
    14,
]

DISABLED_INDEX = 16

SMOKE_WINDOWS_PER_CASE = 2

PAIRING_SEED = 42017

FEATURE_DIM = 1536
ATTENTION_DIM = 64

LEARNING_RATE = 1.0e-4
WEIGHT_DECAY = 0.0

INITIAL_EQUIVALENCE_TOLERANCE = 2.0e-5
SHARED_GRADIENT_TOLERANCE = 2.0e-5
SHARED_UPDATE_TOLERANCE = 2.0e-5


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
            "phase4_loader_v3_for_training_smoke",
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


def validate_dependencies() -> dict[str, str]:
    loader_hash = sha256_file(
        LOADER_SCRIPT
    )

    if loader_hash != (
        EXPECTED_LOADER_SCRIPT_SHA256
    ):
        raise RuntimeError(
            "Loader v3 script hash changed."
        )

    preflight_hash = sha256_file(
        PREFLIGHT_SCRIPT
    )

    if preflight_hash != (
        EXPECTED_PREFLIGHT_SCRIPT_SHA256
    ):
        raise RuntimeError(
            "Paired ablation preflight "
            "script hash changed."
        )

    loader_summary = read_json(
        LOADER_SUMMARY
    )

    if loader_summary.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "6-channel loader smoke is not "
            "PASSED."
        )

    ablation_validation = read_json(
        ABLATION_VALIDATION
    )

    if ablation_validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Paired ablation preflight is "
            "not PASSED."
        )

    if ablation_validation.get(
        "issues"
    ):
        raise RuntimeError(
            "Paired ablation preflight "
            "contains issues."
        )

    plan = read_json(
        ABLATION_PLAN
    )

    if plan.get(
        "status"
    ) != (
        "PASSED_AWAITING_"
        "PAIRED_TRAINING_SMOKE"
    ):
        raise RuntimeError(
            "Unexpected paired ablation "
            f"plan status: {plan.get('status')}"
        )

    if plan.get(
        "test_used"
    ) is not False:
        raise RuntimeError(
            "Paired plan used test data."
        )

    if plan.get(
        "report_text_used"
    ) is not False:
        raise RuntimeError(
            "Paired plan used report text."
        )

    schedule = plan.get(
        "schedule"
    )

    if not isinstance(
        schedule,
        dict,
    ):
        raise RuntimeError(
            "Paired plan schedule missing."
        )

    if sha256_file(
        ABLATION_CASE_SCHEDULE
    ) != schedule.get(
        "case_schedule_sha256"
    ):
        raise RuntimeError(
            "Paired case schedule hash "
            "mismatch."
        )

    if sha256_file(
        ABLATION_WINDOW_SCHEDULE
    ) != schedule.get(
        "window_schedule_sha256"
    ):
        raise RuntimeError(
            "Paired window schedule hash "
            "mismatch."
        )

    return {
        "loader_script_sha256": (
            loader_hash
        ),
        "loader_summary_sha256": (
            sha256_file(
                LOADER_SUMMARY
            )
        ),
        "ablation_preflight_script_sha256": (
            preflight_hash
        ),
        "ablation_plan_sha256": (
            sha256_file(
                ABLATION_PLAN
            )
        ),
        "case_schedule_sha256": (
            sha256_file(
                ABLATION_CASE_SCHEDULE
            )
        ),
        "window_schedule_sha256": (
            sha256_file(
                ABLATION_WINDOW_SCHEDULE
            )
        ),
        "ablation_validation_sha256": (
            sha256_file(
                ABLATION_VALIDATION
            )
        ),
    }


def choose_paired_cases(
    module,
    case_records,
    triplet_groups,
    mask_rows,
    schedule_rows: list[
        dict[str, str]
    ],
) -> list[dict[str, Any]]:
    train_schedule = [
        row
        for row in schedule_rows
        if row[
            "split"
        ] == "train"
    ]

    schedule_by_case: dict[
        str,
        list[dict[str, str]],
    ] = {}

    for row in train_schedule:
        schedule_by_case.setdefault(
            row[
                "case_key"
            ],
            [],
        ).append(
            row
        )

    positive_candidates = []
    negative_candidates = []

    for case_key in sorted(
        schedule_by_case
    ):
        case_entry = case_records.get(
            case_key
        )

        if case_entry is None:
            raise RuntimeError(
                f"Missing case record: "
                f"{case_key}"
            )

        labels, masks, null_count = (
            module.resolve_supervision(
                case_entry[
                    "record"
                ]
            )
        )

        if not all(
            masks[index] == 1
            for index in PRIMARY_INDICES
        ):
            continue

        primary_labels = tuple(
            labels[index]
            for index in PRIMARY_INDICES
        )

        candidate = {
            "case_key": case_key,
            "split": "train",
            "primary_labels": list(
                primary_labels
            ),
            "active_supervision_masks": (
                sum(masks)
            ),
            "null_labels": null_count,
        }

        if primary_labels == (
            1,
            1,
        ):
            positive_candidates.append(
                candidate
            )

        elif primary_labels == (
            0,
            0,
        ):
            negative_candidates.append(
                candidate
            )

    if not positive_candidates:
        raise RuntimeError(
            "No train case with both primary "
            "targets positive was found."
        )

    if not negative_candidates:
        raise RuntimeError(
            "No train case with both primary "
            "targets negative was found."
        )

    chosen = [
        positive_candidates[0],
        negative_candidates[0],
    ]

    triplet_lookup = {}

    for (
        split,
        case_key,
    ), rows in triplet_groups.items():
        if split != "train":
            continue

        triplet_lookup[
            case_key
        ] = {
            int(
                row[
                    "triplet_index"
                ]
            ): row
            for row in rows
        }

    for case in chosen:
        case_key = case[
            "case_key"
        ]

        schedule_case_rows = sorted(
            schedule_by_case[
                case_key
            ],
            key=lambda row: int(
                row[
                    "window_order"
                ]
            ),
        )

        mask_row = mask_rows[
            (
                "train",
                case_key,
            )
        ]

        mask = module.load_r5_mask(
            mask_row[
                "mask_path"
            ]
        )

        scored_windows = []

        for schedule_row in (
            schedule_case_rows
        ):
            triplet_index = int(
                schedule_row[
                    "triplet_index"
                ]
            )

            triplet_row = (
                triplet_lookup[
                    case_key
                ][
                    triplet_index
                ]
            )

            indices = tuple(
                int(value)
                for value in triplet_row[
                    "indices"
                ]
            )

            mask_sum = float(
                mask[
                    list(indices)
                ].sum()
            )

            scored_windows.append(
                {
                    "window_order": int(
                        schedule_row[
                            "window_order"
                        ]
                    ),
                    "triplet_index": (
                        triplet_index
                    ),
                    "indices": list(
                        indices
                    ),
                    "mask_sum": mask_sum,
                }
            )

        selected_windows = sorted(
            scored_windows,
            key=lambda row: (
                -row[
                    "mask_sum"
                ],
                row[
                    "window_order"
                ],
            ),
        )[
            :SMOKE_WINDOWS_PER_CASE
        ]

        if len(
            selected_windows
        ) != (
            SMOKE_WINDOWS_PER_CASE
        ):
            raise RuntimeError(
                f"Not enough smoke windows "
                f"for {case_key}."
            )

        if any(
            row[
                "mask_sum"
            ] <= 0.0
            for row in selected_windows
        ):
            raise RuntimeError(
                "Selected paired smoke window "
                "has an empty auxiliary mask: "
                f"{case_key}"
            )

        selected_windows.sort(
            key=lambda row: row[
                "window_order"
            ]
        )

        case[
            "selected_windows"
        ] = selected_windows

        case[
            "volume_path"
        ] = str(
            mask_row[
                "volume_path"
            ]
        )

        case[
            "mask_path"
        ] = str(
            mask_row[
                "mask_path"
            ]
        )

    return chosen


def build_preflight_state() -> dict[str, Any]:
    source_hashes = (
        validate_dependencies()
    )

    module = load_module(
        LOADER_SCRIPT
    )

    case_records = (
        module.load_case_records()
    )

    triplet_groups, (
        triplet_counts
    ) = module.load_triplet_groups()

    mask_rows = (
        module.load_mask_rows()
    )

    schedule_rows = read_csv(
        ABLATION_WINDOW_SCHEDULE
    )

    selected_cases = (
        choose_paired_cases(
            module=module,
            case_records=case_records,
            triplet_groups=triplet_groups,
            mask_rows=mask_rows,
            schedule_rows=schedule_rows,
        )
    )

    if any(
        case[
            "split"
        ] != "train"
        for case in selected_cases
    ):
        raise RuntimeError(
            "Non-train case entered paired "
            "training smoke."
        )

    case_keys = [
        case[
            "case_key"
        ]
        for case in selected_cases
    ]

    if len(
        case_keys
    ) != len(
        set(
            case_keys
        )
    ):
        raise RuntimeError(
            "Duplicate paired smoke case."
        )

    state = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PREFLIGHT_PASSED_"
            "AWAITING_PAIRED_SMOKE"
        ),
        "selected_cases": (
            selected_cases
        ),
        "smoke_windows_per_case": (
            SMOKE_WINDOWS_PER_CASE
        ),
        "pairing_seed": (
            PAIRING_SEED
        ),
        "paired_controls": {
            "same_cases": True,
            "same_windows": True,
            "same_window_order": True,
            "same_pretrained_backbone_state": (
                True
            ),
            "same_attention_state": True,
            "same_active_head_state": True,
            "mask_channels_zero_initialized": (
                True
            ),
            "same_optimizer_configuration": (
                True
            ),
            "test_excluded": True,
            "report_text_excluded": True,
        },
        "smoke_checks_planned": [
            "initial_3ch_6ch_logit_equivalence",
            "shared_gradient_equivalence_before_first_step",
            "shared_parameter_update_equivalence",
            "mask_channel_gradient_nonzero",
            "mask_channel_weight_update_nonzero",
            "padding_attention_exclusion",
            "10_masked_bce_policy",
            "6_nnpu_policy",
            "disabled_head_excluded_from_optimizer",
            "disabled_head_unchanged",
        ],
        "optimizer": {
            "name": "AdamW",
            "learning_rate": (
                LEARNING_RATE
            ),
            "weight_decay": (
                WEIGHT_DECAY
            ),
        },
        "loss_policy": {
            "masked_bce_indices": (
                MASKED_BCE_INDICES
            ),
            "nnpu_indices": (
                NNPU_INDICES
            ),
            "disabled_index": (
                DISABLED_INDEX
            ),
        },
        "official_triplet_counts": (
            triplet_counts
        ),
        "source_hashes": (
            source_hashes
        ),
        "test_used": False,
        "report_text_used": False,
    }

    return {
        "module": module,
        "case_records": case_records,
        "triplet_groups": (
            triplet_groups
        ),
        "mask_rows": mask_rows,
        "plan": state,
    }


def print_preflight(
    state: dict[str, Any],
) -> None:
    plan = state[
        "plan"
    ]

    print()
    print("=" * 120)
    print(
        " Phase 4 Paired HU-only vs "
        "HU+Mask Training Smoke "
        "Preflight v1"
    )
    print("=" * 120)
    print(
        f"Dependency validation       : "
        "PASSED"
    )
    print(
        f"Selected train cases        : "
        f"{len(plan['selected_cases'])}"
    )
    print(
        f"Windows per case            : "
        f"{SMOKE_WINDOWS_PER_CASE}"
    )
    print(
        f"Paired image forwards/arm   : "
        f"{len(plan['selected_cases']) * SMOKE_WINDOWS_PER_CASE}"
    )
    print(
        "Primary case composition   : "
        "one [GGO+,Retic+] and one "
        "[GGO-,Retic-]"
    )
    print(
        "Model arms                 : "
        "3-channel HU-only / "
        "6-channel HU+Mask"
    )
    print(
        "Initial pairing            : "
        "same ImageNet, Attention, "
        "and Head states"
    )
    print(
        "Mask initialization        : "
        "three additional channels = 0"
    )
    print(
        "Loss policy smoke          : "
        "10 masked BCE / 6 nnPU / "
        "1 disabled"
    )
    print(
        "Optimizer smoke            : "
        f"AdamW lr={LEARNING_RATE} "
        f"weight_decay={WEIGHT_DECAY}"
    )
    print(
        "Test used                  : false"
    )
    print(
        "Report text used           : false"
    )
    print("-" * 120)

    for case in plan[
        "selected_cases"
    ]:
        print(
            f"{case['case_key']} | "
            f"primary={case['primary_labels']} | "
            f"windows="
            f"{[row['triplet_index'] for row in case['selected_windows']]} | "
            f"mask_sums="
            f"{[round(row['mask_sum'], 1) for row in case['selected_windows']]}"
        )

    print("-" * 120)
    print(
        "Preflight status           : "
        "PASSED_AWAITING_PAIRED_SMOKE"
    )
    print("=" * 120)


class IndependentAttentionMIL(
    nn.Module):
    def __init__(
        self,
        output_count: int = 17,
    ) -> None:
        super().__init__()

        self.projection = nn.Linear(
            FEATURE_DIM,
            ATTENTION_DIM,
        )

        self.attention_v = nn.Linear(
            ATTENTION_DIM,
            ATTENTION_DIM,
        )

        self.attention_u = nn.Linear(
            ATTENTION_DIM,
            ATTENTION_DIM,
        )

        self.attention_w = nn.Linear(
            ATTENTION_DIM,
            1,
        )

        self.heads = nn.ModuleList(
            [
                nn.Linear(
                    ATTENTION_DIM,
                    1,
                )
                for _ in range(
                    output_count
                )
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

        attention_weights = (
            torch.softmax(
                attention_logits,
                dim=1,
            )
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


class EndToEndArm(
    nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        mil: IndependentAttentionMIL,
    ) -> None:
        super().__init__()

        self.backbone = backbone
        self.mil = mil

    def forward(
        self,
        images: torch.Tensor,
        bag_mask: torch.Tensor,
        module,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        batch_size, windows = (
            images.shape[
                :2
            ]
        )

        flat = images.reshape(
            batch_size
            * windows,
            *images.shape[
                2:
            ],
        )

        if flat.shape[1] == 3:
            flat = (
                module.normalize_hu_tensor(
                    flat
                )
            )

        elif flat.shape[1] == 6:
            flat = (
                module
                .normalize_six_channel_tensor(
                    flat
                )
            )

        else:
            raise RuntimeError(
                "Unexpected input channel "
                f"count: {flat.shape[1]}"
            )

        encoded = (
            module.encode_features(
                self.backbone,
                flat,
            )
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


def build_smoke_batch(
    state: dict[str, Any],
) -> dict[str, torch.Tensor]:
    module = state[
        "module"
    ]

    plan = state[
        "plan"
    ]

    images6 = []
    labels = []
    supervision_masks = []

    for case in plan[
        "selected_cases"
    ]:
        volume = module.load_hu_volume(
            Path(
                case[
                    "volume_path"
                ]
            )
        )

        mask = module.load_r5_mask(
            Path(
                case[
                    "mask_path"
                ]
            )
        )

        case_windows = []

        for window in case[
            "selected_windows"
        ]:
            indices = window[
                "indices"
            ]

            hu = module.normalize_hu(
                volume[
                    indices
                ]
            )

            mask_triplet = mask[
                indices
            ]

            six = np.concatenate(
                [
                    hu.astype(
                        np.float32,
                        copy=False,
                    ),
                    mask_triplet.astype(
                        np.float32,
                        copy=False,
                    ),
                ],
                axis=0,
            )

            case_windows.append(
                six
            )

        images6.append(
            torch.from_numpy(
                np.stack(
                    case_windows,
                    axis=0,
                )
            )
        )

        record = state[
            "case_records"
        ][
            case[
                "case_key"
            ]
        ][
            "record"
        ]

        case_labels, (
            case_masks
        ), _ = module.resolve_supervision(
            record
        )

        labels.append(
            torch.tensor(
                case_labels,
                dtype=torch.float32,
            )
        )

        supervision_masks.append(
            torch.tensor(
                case_masks,
                dtype=torch.float32,
            )
        )

    images6_tensor = torch.stack(
        images6,
        dim=0,
    )

    bag_mask = torch.ones(
        images6_tensor.shape[
            :2
        ],
        dtype=torch.bool,
    )

    return {
        "images6": images6_tensor,
        "images3": images6_tensor[
            :,
            :,
            :3,
        ],
        "bag_mask": bag_mask,
        "labels": torch.stack(
            labels,
            dim=0,
        ),
        "supervision_masks": (
            torch.stack(
                supervision_masks,
                dim=0,
            )
        ),
    }


def active_parameters(
    model: EndToEndArm,
):
    for name, parameter in (
        model.named_parameters()
    ):
        if (
            f"mil.heads.{DISABLED_INDEX}."
            in name
        ):
            continue

        yield parameter


def primary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
) -> torch.Tensor:
    selected_logits = logits[
        :,
        PRIMARY_INDICES,
    ]

    selected_labels = labels[
        :,
        PRIMARY_INDICES,
    ]

    selected_masks = masks[
        :,
        PRIMARY_INDICES,
    ]

    loss = F.binary_cross_entropy_with_logits(
        selected_logits,
        selected_labels,
        reduction="none",
    )

    denominator = selected_masks.sum()

    if denominator <= 0:
        raise RuntimeError(
            "Primary smoke batch has no "
            "active labels."
        )

    return (
        loss
        * selected_masks
    ).sum() / denominator


def synthetic_full_policy_check(
    mil: IndependentAttentionMIL,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(
        PAIRING_SEED + 101
    )

    pooled = torch.randn(
        (
            4,
            ATTENTION_DIM,
        ),
        device=device,
        requires_grad=True,
    )

    logits = torch.cat(
        [
            head(
                pooled
            )
            for head in mil.heads
        ],
        dim=1,
    )

    labels = torch.zeros_like(
        logits
    )

    masks = torch.zeros_like(
        logits
    )

    for index in MASKED_BCE_INDICES:
        labels[
            :,
            index,
        ] = torch.tensor(
            [
                1.0,
                0.0,
                1.0,
                0.0,
            ],
            device=device,
        )

        masks[
            :,
            index,
        ] = 1.0

    total = torch.zeros(
        (),
        device=device,
    )

    bce_losses = []

    for index in MASKED_BCE_INDICES:
        loss = (
            F.binary_cross_entropy_with_logits(
                logits[
                    :,
                    index,
                ],
                labels[
                    :,
                    index,
                ],
            )
        )

        bce_losses.append(
            loss
        )

    total = total + torch.stack(
        bce_losses
    ).mean()

    nnpu_losses = []

    class_prior = 0.10

    for index in NNPU_INDICES:
        positive_logits = logits[
            :1,
            index,
        ]

        unlabeled_logits = logits[
            1:,
            index,
        ]

        positive_risk = (
            class_prior
            * F.binary_cross_entropy_with_logits(
                positive_logits,
                torch.ones_like(
                    positive_logits
                ),
            )
        )

        negative_risk = (
            F.binary_cross_entropy_with_logits(
                unlabeled_logits,
                torch.zeros_like(
                    unlabeled_logits
                ),
            )
            - class_prior
            * F.binary_cross_entropy_with_logits(
                positive_logits,
                torch.zeros_like(
                    positive_logits
                ),
            )
        )

        nnpu = positive_risk + torch.clamp(
            negative_risk,
            min=0.0,
        )

        nnpu_losses.append(
            nnpu
        )

    total = total + torch.stack(
        nnpu_losses
    ).mean()

    disabled_before = {
        name: parameter.detach().clone()
        for name, parameter in (
            mil.heads[
                DISABLED_INDEX
            ].named_parameters()
        )
    }

    for parameter in (
        mil.parameters()
    ):
        if parameter.grad is not None:
            parameter.grad = None

    total.backward()

    active_head_gradient_norms = {}

    for index in (
        MASKED_BCE_INDICES
        + NNPU_INDICES
    ):
        gradient = (
            mil.heads[
                index
            ].weight.grad
        )

        active_head_gradient_norms[
            TARGET_ORDER[
                index
            ]
        ] = (
            0.0
            if gradient is None
            else float(
                gradient.norm()
                .detach()
                .cpu()
                .item()
            )
        )

    disabled_gradient = (
        mil.heads[
            DISABLED_INDEX
        ].weight.grad
    )

    disabled_gradient_norm = (
        0.0
        if disabled_gradient is None
        else float(
            disabled_gradient.norm()
            .detach()
            .cpu()
            .item()
        )
    )

    if any(
        value <= 0.0
        for value in (
            active_head_gradient_norms.values()
        )
    ):
        raise RuntimeError(
            "At least one active output head "
            "has zero synthetic-policy "
            "gradient."
        )

    if disabled_gradient_norm != 0.0:
        raise RuntimeError(
            "Disabled output head received "
            "a gradient."
        )

    disabled_unchanged = all(
        torch.equal(
            parameter.detach(),
            disabled_before[
                name
            ],
        )
        for name, parameter in (
            mil.heads[
                DISABLED_INDEX
            ].named_parameters()
        )
    )

    if not disabled_unchanged:
        raise RuntimeError(
            "Disabled output head changed "
            "during policy gradient check."
        )

    return {
        "full_policy_loss": float(
            total.detach()
            .cpu().item()
        ),
        "active_head_gradient_norms": (
            active_head_gradient_norms
        ),
        "disabled_head_gradient_norm": (
            disabled_gradient_norm
        ),
        "disabled_head_unchanged": (
            disabled_unchanged
        ),
    }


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


def run_full_smoke(
    state: dict[str, Any],
) -> None:
    if OUTPUT_ROOT.exists():
        raise RuntimeError(
            "Paired training-smoke output "
            "already exists: "
            f"{OUTPUT_ROOT}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    SCRIPT_COPY_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        Path(__file__),
        SCRIPT_COPY_ROOT
        / Path(__file__).name,
    )

    atomic_write_json(
        SMOKE_PLAN_PATH,
        state[
            "plan"
        ],
    )

    random.seed(
        PAIRING_SEED
    )

    np.random.seed(
        PAIRING_SEED
    )

    torch.manual_seed(
        PAIRING_SEED
    )

    device = choose_device()

    batch = build_smoke_batch(
        state
    )

    try:
        from torchvision.models import (
            EfficientNet_B3_Weights,
            efficientnet_b3,
        )

    except Exception as exc:
        raise RuntimeError(
            "torchvision EfficientNet-B3 "
            "could not be imported."
        ) from exc

    baseline_backbone = efficientnet_b3(
        weights=(
            EfficientNet_B3_Weights
            .IMAGENET1K_V1
        )
    )

    hu_backbone = copy.deepcopy(
        baseline_backbone
    )

    mask_backbone, first_conv_name = (
        state[
            "module"
        ].make_six_channel_model(
            baseline_backbone
        )
    )

    torch.manual_seed(
        PAIRING_SEED + 1
    )

    hu_mil = IndependentAttentionMIL()

    mask_mil = copy.deepcopy(
        hu_mil
    )

    hu_arm = EndToEndArm(
        hu_backbone,
        hu_mil,
    ).to(
        device
    )

    mask_arm = EndToEndArm(
        mask_backbone,
        mask_mil,
    ).to(
        device
    )

    hu_arm.eval()
    mask_arm.eval()

    images3 = batch[
        "images3"
    ].to(
        device
    )

    images6 = batch[
        "images6"
    ].to(
        device
    )

    bag_mask = batch[
        "bag_mask"
    ].to(
        device
    )

    labels = batch[
        "labels"
    ].to(
        device
    )

    supervision_masks = batch[
        "supervision_masks"
    ].to(
        device
    )

    hu_logits, hu_attention = hu_arm(
        images3,
        bag_mask,
        state[
            "module"
        ],
    )

    mask_logits, (
        mask_attention
    ) = mask_arm(
        images6,
        bag_mask,
        state[
            "module"
        ],
    )

    initial_logit_max_diff = float(
        torch.max(
            torch.abs(
                hu_logits
                - mask_logits
            )
        ).detach()
        .cpu().item()
    )

    initial_attention_max_diff = float(
        torch.max(
            torch.abs(
                hu_attention
                - mask_attention
            )
        ).detach()
        .cpu().item()
    )

    if initial_logit_max_diff > (
        INITIAL_EQUIVALENCE_TOLERANCE
    ):
        raise RuntimeError(
            "Initial paired logits are not "
            "equivalent."
        )

    if initial_attention_max_diff > (
        INITIAL_EQUIVALENCE_TOLERANCE
    ):
        raise RuntimeError(
            "Initial paired attention is not "
            "equivalent."
        )

    hu_optimizer = torch.optim.AdamW(
        active_parameters(
            hu_arm
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    mask_optimizer = torch.optim.AdamW(
        active_parameters(
            mask_arm
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    disabled_hu_before = {
        name: parameter.detach().clone()
        for name, parameter in (
            hu_arm.mil.heads[
                DISABLED_INDEX
            ].named_parameters()
        )
    }

    disabled_mask_before = {
        name: parameter.detach().clone()
        for name, parameter in (
            mask_arm.mil.heads[
                DISABLED_INDEX
            ].named_parameters()
        )
    }

    hu_optimizer.zero_grad(
        set_to_none=True
    )

    mask_optimizer.zero_grad(
        set_to_none=True
    )

    hu_loss = primary_loss(
        hu_logits,
        labels,
        supervision_masks,
    )

    mask_loss = primary_loss(
        mask_logits,
        labels,
        supervision_masks,
    )

    hu_loss.backward()
    mask_loss.backward()

    first_conv_mask = dict(
        mask_arm.backbone.named_modules()
    )[
        first_conv_name
    ]

    mask_channel_gradient_norm = float(
        first_conv_mask.weight.grad[
            :,
            3:,
        ].norm().detach()
        .cpu().item()
    )

    if mask_channel_gradient_norm <= 0.0:
        raise RuntimeError(
            "Mask-channel gradient is zero "
            "in paired training smoke."
        )

    shared_gradient_pairs = [
        (
            "mil_projection",
            hu_arm.mil.projection.weight.grad,
            mask_arm.mil.projection.weight.grad,
        ),
        (
            "mil_attention_w",
            hu_arm.mil.attention_w.weight.grad,
            mask_arm.mil.attention_w.weight.grad,
        ),
        (
            "primary_head_ggo",
            hu_arm.mil.heads[
                0
            ].weight.grad,
            mask_arm.mil.heads[
                0
            ].weight.grad,
        ),
        (
            "primary_head_retic",
            hu_arm.mil.heads[
                1
            ].weight.grad,
            mask_arm.mil.heads[
                1
            ].weight.grad,
        ),
    ]

    shared_gradient_diffs = {}

    for name, hu_gradient, (
        mask_gradient
    ) in shared_gradient_pairs:
        if (
            hu_gradient is None
            or mask_gradient is None
        ):
            raise RuntimeError(
                "Shared paired gradient "
                f"missing: {name}"
            )

        difference = float(
            torch.max(
                torch.abs(
                    hu_gradient
                    - mask_gradient
                )
            ).detach()
            .cpu().item()
        )

        shared_gradient_diffs[
            name
        ] = difference

        if difference > (
            SHARED_GRADIENT_TOLERANCE
        ):
            raise RuntimeError(
                "Shared paired gradient "
                f"mismatch for {name}: "
                f"{difference}"
            )

    hu_projection_before = (
        hu_arm.mil.projection.weight
        .detach().clone()
    )

    mask_projection_before = (
        mask_arm.mil.projection.weight
        .detach().clone()
    )

    mask_extra_before = (
        first_conv_mask.weight[
            :,
            3:,
        ].detach().clone()
    )

    hu_optimizer.step()
    mask_optimizer.step()

    synchronize(
        device
    )

    projection_pair_update_diff = float(
        torch.max(
            torch.abs(
                (
                    hu_arm.mil.projection.weight
                    - hu_projection_before
                )
                - (
                    mask_arm.mil.projection.weight
                    - mask_projection_before
                )
            )
        ).detach()
        .cpu().item()
    )

    if projection_pair_update_diff > (
        SHARED_UPDATE_TOLERANCE
    ):
        raise RuntimeError(
            "Shared paired parameter updates "
            "are not equivalent."
        )

    mask_weight_update = float(
        torch.max(
            torch.abs(
                first_conv_mask.weight[
                    :,
                    3:,
                ]
                - mask_extra_before
            )
        ).detach()
        .cpu().item()
    )

    if mask_weight_update <= 0.0:
        raise RuntimeError(
            "Mask-channel weights did not "
            "update."
        )

    disabled_hu_unchanged = all(
        torch.equal(
            parameter.detach(),
            disabled_hu_before[
                name
            ],
        )
        for name, parameter in (
            hu_arm.mil.heads[
                DISABLED_INDEX
            ].named_parameters()
        )
    )

    disabled_mask_unchanged = all(
        torch.equal(
            parameter.detach(),
            disabled_mask_before[
                name
            ],
        )
        for name, parameter in (
            mask_arm.mil.heads[
                DISABLED_INDEX
            ].named_parameters()
        )
    )

    if not (
        disabled_hu_unchanged
        and disabled_mask_unchanged
    ):
        raise RuntimeError(
            "Disabled head changed during "
            "paired optimizer smoke."
        )

    synthetic_policy = (
        synthetic_full_policy_check(
            hu_arm.mil,
            device,
        )
    )

    checks = {
        "initial_logit_equivalence": (
            initial_logit_max_diff
            <= INITIAL_EQUIVALENCE_TOLERANCE
        ),
        "initial_attention_equivalence": (
            initial_attention_max_diff
            <= INITIAL_EQUIVALENCE_TOLERANCE
        ),
        "shared_gradient_equivalence": all(
            value
            <= SHARED_GRADIENT_TOLERANCE
            for value in (
                shared_gradient_diffs.values()
            )
        ),
        "shared_update_equivalence": (
            projection_pair_update_diff
            <= SHARED_UPDATE_TOLERANCE
        ),
        "mask_channel_gradient_nonzero": (
            mask_channel_gradient_norm
            > 0.0
        ),
        "mask_channel_weight_update_nonzero": (
            mask_weight_update
            > 0.0
        ),
        "disabled_hu_head_unchanged": (
            disabled_hu_unchanged
        ),
        "disabled_mask_head_unchanged": (
            disabled_mask_unchanged
        ),
        "all_16_active_heads_receive_policy_gradient": all(
            value > 0.0
            for value in (
                synthetic_policy[
                    "active_head_gradient_norms"
                ].values()
            )
        ),
        "disabled_policy_head_gradient_zero": (
            synthetic_policy[
                "disabled_head_gradient_norm"
            ]
            == 0.0
        ),
        "test_used": False,
        "report_text_used": False,
    }

    issues = [
        name
        for name, passed in (
            checks.items()
        )
        if (
            name not in {
                "test_used",
                "report_text_used",
            }
            and passed is not True
        )
    ]

    if checks[
        "test_used"
    ] is not False:
        issues.append(
            "test_used"
        )

    if checks[
        "report_text_used"
    ] is not False:
        issues.append(
            "report_text_used"
        )

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED"
            if not issues
            else "FAILED"
        ),
        "issues": issues,
        "device": str(
            device
        ),
        "selected_cases": state[
            "plan"
        ][
            "selected_cases"
        ],
        "batch_shapes": {
            "images3": list(
                batch[
                    "images3"
                ].shape
            ),
            "images6": list(
                batch[
                    "images6"
                ].shape
            ),
            "bag_mask": list(
                batch[
                    "bag_mask"
                ].shape
            ),
            "labels": list(
                batch[
                    "labels"
                ].shape
            ),
        },
        "paired_metrics": {
            "initial_logit_max_abs_diff": (
                initial_logit_max_diff
            ),
            "initial_attention_max_abs_diff": (
                initial_attention_max_diff
            ),
            "hu_primary_loss": float(
                hu_loss.detach()
                .cpu().item()
            ),
            "mask_primary_loss": float(
                mask_loss.detach()
                .cpu().item()
            ),
            "shared_gradient_max_abs_diffs": (
                shared_gradient_diffs
            ),
            "projection_update_max_abs_diff": (
                projection_pair_update_diff
            ),
            "mask_channel_gradient_norm": (
                mask_channel_gradient_norm
            ),
            "mask_channel_weight_max_change": (
                mask_weight_update
            ),
        },
        "full_policy_check": (
            synthetic_policy
        ),
        "checks": checks,
        "test_used": False,
        "report_text_used": False,
        "runtime_seconds": float(
            time.perf_counter()
        ),
    }

    atomic_write_json(
        SMOKE_SUMMARY_PATH,
        summary,
    )

    if issues:
        raise RuntimeError(
            "Paired training smoke failed: "
            + " | ".join(
                issues
            )
        )

    print()
    print("=" * 120)
    print(
        " Paired HU-only vs HU+Mask "
        "Training Smoke Summary v1"
    )
    print("=" * 120)
    print(
        f"Status                       : "
        f"{summary['status']}"
    )
    print(
        f"Device                       : "
        f"{summary['device']}"
    )
    print(
        f"Images per arm               : "
        f"{batch['images3'].shape[0] * batch['images3'].shape[1]}"
    )
    print(
        f"Initial logits max diff      : "
        f"{initial_logit_max_diff:.10f}"
    )
    print(
        f"Initial attention max diff   : "
        f"{initial_attention_max_diff:.10f}"
    )
    print(
        f"Mask gradient norm           : "
        f"{mask_channel_gradient_norm:.10f}"
    )
    print(
        f"Mask weight max change       : "
        f"{mask_weight_update:.10f}"
    )
    print(
        f"Shared update max diff       : "
        f"{projection_pair_update_diff:.10f}"
    )
    print(
        f"Active policy heads          : "
        f"{len(synthetic_policy['active_head_gradient_norms'])}"
    )
    print(
        f"Disabled head gradient       : "
        f"{synthetic_policy['disabled_head_gradient_norm']:.10f}"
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
    print("=" * 120)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    args = parser.parse_args()

    state = build_preflight_state()

    print_preflight(
        state
    )

    if args.preflight_only:
        return

    run_full_smoke(
        state
    )


if __name__ == "__main__":
    main()
