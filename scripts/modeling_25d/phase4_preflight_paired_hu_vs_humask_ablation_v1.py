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


from hrct_public.paths import phase4_root

PHASE4 = phase4_root()

E2E_ROOT = (
    PHASE4
    / "05_modeling_25d_e2e_v1"
)

LOADER_SMOKE_SCRIPT = (
    E2E_ROOT
    / "04_tests"
    / "phase4_smoke_hu_mask_6ch_loader_v3.py"
)

LOADER_SMOKE_SUMMARY = (
    E2E_ROOT
    / "04_tests"
    / "hu_mask_6ch_loader_smoke_v3"
    / "smoke_summary.json"
)

OUTPUT_ROOT = (
    E2E_ROOT
    / "04_tests"
    / "paired_hu_vs_humask_ablation_preflight_v1"
)

PLAN_PATH = (
    OUTPUT_ROOT
    / "paired_ablation_plan_v1.json"
)

CASE_SCHEDULE_PATH = (
    OUTPUT_ROOT
    / "paired_case_schedule_v1.csv"
)

WINDOW_SCHEDULE_PATH = (
    OUTPUT_ROOT
    / "paired_window_schedule_v1.csv"
)

VALIDATION_PATH = (
    OUTPUT_ROOT
    / "paired_ablation_preflight_validation_v1.json"
)

CHECKSUMS_PATH = (
    OUTPUT_ROOT
    / "paired_ablation_preflight_sha256_v1.csv"
)

SCRIPT_COPY_ROOT = (
    OUTPUT_ROOT
    / "scripts"
)

VERSION = (
    "phase4_paired_hu_vs_humask_"
    "ablation_preflight_v1"
)

EXPECTED_LOADER_SMOKE_SCRIPT_SHA256 = (
    "6cf392e45e35acf0d57f6cc2f9a40bd4"
    "2af8084b8ad4d9d89770850f0cedf27b"
)

EXPECTED_CASE_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_DEVELOPMENT_CASES = (
    EXPECTED_CASE_COUNTS["train"]
    + EXPECTED_CASE_COUNTS["val"]
)

REQUESTED_WINDOWS = 32

PAIRING_SEED = 42017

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
]

DISABLED_TARGETS = [
    "mosaic_attenuation",
]

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]

PROMOTION_MIN_PRIMARY_MEAN_DELTA = 0.005
PROMOTION_MAX_SINGLE_PRIMARY_DROP = 0.01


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
            "phase4_loader_smoke_v3",
            module_path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import: {module_path}"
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


def verify_smoke_summary(
    summary: dict[str, Any],
) -> None:
    if summary.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "6-channel loader smoke status "
            "is not PASSED."
        )

    if summary.get(
        "test_used"
    ) is not False:
        raise RuntimeError(
            "Loader smoke used test data."
        )

    if summary.get(
        "report_text_used"
    ) is not False:
        raise RuntimeError(
            "Loader smoke used report text."
        )

    checks = summary.get(
        "checks"
    )

    if not isinstance(
        checks,
        dict,
    ):
        raise RuntimeError(
            "Loader-smoke checks missing."
        )

    required_true = [
        "loader_deterministic",
        "no_triplet_duplication",
        "hu_range_valid",
        "mask_binary",
        "padding_ignored_by_attention",
        "hu_weights_copied_exactly",
        "mask_weights_zero_initialized",
        "initial_3ch_6ch_equivalence",
        "mask_gradient_nonzero",
        "mask_weights_trainable",
    ]

    for name in required_true:
        if checks.get(name) is not True:
            raise RuntimeError(
                "Required loader-smoke check "
                f"is not true: {name}"
            )

    adapter = summary.get(
        "model_adapter"
    )

    if not isinstance(
        adapter,
        dict,
    ):
        raise RuntimeError(
            "Loader-smoke model adapter "
            "metadata missing."
        )

    if float(
        adapter.get(
            "initial_feature_max_abs_diff",
            float("inf"),
        )
    ) > float(
        adapter.get(
            "equivalence_tolerance",
            0.0,
        )
    ):
        raise RuntimeError(
            "Initial 3ch/6ch equivalence "
            "check is outside tolerance."
        )

    if float(
        adapter.get(
            "mask_gradient_norm",
            0.0,
        )
    ) <= 0.0:
        raise RuntimeError(
            "Mask gradient was not positive."
        )

    if float(
        adapter.get(
            "mask_weight_max_change",
            0.0,
        )
    ) <= 0.0:
        raise RuntimeError(
            "Mask-channel weights were not "
            "trainable."
        )


def target_policy_validation() -> dict[str, Any]:
    all_policy_targets = (
        MASKED_BCE_TARGETS
        + NNPU_TARGETS
        + DISABLED_TARGETS
    )

    duplicates = sorted(
        {
            target
            for target in all_policy_targets
            if all_policy_targets.count(
                target
            )
            > 1
        }
    )

    if duplicates:
        raise RuntimeError(
            f"Target-policy duplicates: "
            f"{duplicates}"
        )

    if set(
        all_policy_targets
    ) != set(
        TARGET_ORDER
    ):
        missing = sorted(
            set(
                TARGET_ORDER
            )
            - set(
                all_policy_targets
            )
        )

        extra = sorted(
            set(
                all_policy_targets
            )
            - set(
                TARGET_ORDER
            )
        )

        raise RuntimeError(
            "Target policy does not cover "
            f"the 17 outputs. missing={missing} "
            f"extra={extra}"
        )

    if not set(
        PRIMARY_TARGETS
    ).issubset(
        set(
            MASKED_BCE_TARGETS
        )
    ):
        raise RuntimeError(
            "Primary targets are not both "
            "inside masked BCE."
        )

    return {
        "target_count": len(
            TARGET_ORDER
        ),
        "masked_bce_count": len(
            MASKED_BCE_TARGETS
        ),
        "nnpu_count": len(
            NNPU_TARGETS
        ),
        "disabled_count": len(
            DISABLED_TARGETS
        ),
        "policy_duplicates": duplicates,
    }


def build_paired_schedules(
    module,
    triplet_groups,
    case_records,
    mask_rows,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    case_rows = []
    window_rows = []

    split_case_counts = {
        "train": 0,
        "val": 0,
    }

    split_selected_windows = {
        "train": 0,
        "val": 0,
    }

    selected_counts = []
    padded_case_counts = {
        "train": 0,
        "val": 0,
    }

    development_keys = sorted(
        [
            (
                split,
                case_key,
            )
            for (
                split,
                case_key,
            ) in triplet_groups
            if split in {
                "train",
                "val",
            }
        ],
        key=lambda item: (
            0
            if item[0] == "train"
            else 1,
            item[1],
        ),
    )

    if len(
        development_keys
    ) != EXPECTED_DEVELOPMENT_CASES:
        raise RuntimeError(
            "Unexpected number of "
            "development cases: "
            f"{len(development_keys)}"
        )

    if set(
        development_keys
    ) != set(
        mask_rows
    ):
        raise RuntimeError(
            "Development triplet cases and "
            "mask-cache cases are not equal."
        )

    for split, case_key in (
        development_keys
    ):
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

        group = triplet_groups[
            (
                split,
                case_key,
            )
        ]

        positions = (
            module
            .deterministic_even_indices(
                len(group),
                REQUESTED_WINDOWS,
            )
        )

        selected = [
            group[position]
            for position in positions
        ]

        selected_triplet_indices = [
            int(
                row[
                    "triplet_index"
                ]
            )
            for row in selected
        ]

        if len(
            selected_triplet_indices
        ) != len(
            set(
                selected_triplet_indices
            )
        ):
            raise RuntimeError(
                "Duplicate selected triplet "
                f"inside {case_key}."
            )

        if len(
            selected
        ) != min(
            REQUESTED_WINDOWS,
            len(group),
        ):
            raise RuntimeError(
                "Selected-window count changed "
                f"for {case_key}."
            )

        labels, supervision_masks, (
            null_labels
        ) = module.resolve_supervision(
            case_entry[
                "record"
            ]
        )

        if len(labels) != len(
            TARGET_ORDER
        ):
            raise RuntimeError(
                f"Label width changed for "
                f"{case_key}."
            )

        if len(
            supervision_masks
        ) != len(
            TARGET_ORDER
        ):
            raise RuntimeError(
                "Supervision-mask width "
                f"changed for {case_key}."
            )

        selected_count = len(
            selected
        )

        padding_count = (
            REQUESTED_WINDOWS
            - selected_count
        )

        selected_counts.append(
            selected_count
        )

        split_case_counts[
            split
        ] += 1

        split_selected_windows[
            split
        ] += selected_count

        if padding_count > 0:
            padded_case_counts[
                split
            ] += 1

        case_rows.append(
            {
                "split": split,
                "case_key": case_key,
                "valid_triplets": len(
                    group
                ),
                "selected_windows": (
                    selected_count
                ),
                "padding_to_32": (
                    padding_count
                ),
                "active_supervision_masks": (
                    sum(
                        supervision_masks
                    )
                ),
                "null_labels": (
                    null_labels
                ),
                "pairing_seed": (
                    PAIRING_SEED
                ),
                "schedule_shared_by_arms": 1,
            }
        )

        for window_order, row in enumerate(
            selected
        ):
            previous_index, (
                center_index
            ), next_index = row[
                "indices"
            ]

            window_rows.append(
                {
                    "split": split,
                    "case_key": case_key,
                    "window_order": (
                        window_order
                    ),
                    "triplet_index": int(
                        row[
                            "triplet_index"
                        ]
                    ),
                    "previous_slice_index": (
                        int(
                            previous_index
                        )
                    ),
                    "center_slice_index": int(
                        center_index
                    ),
                    "next_slice_index": int(
                        next_index
                    ),
                    "hu_only_arm": 1,
                    "hu_plus_mask_arm": 1,
                }
            )

    if split_case_counts != {
        "train": EXPECTED_CASE_COUNTS[
            "train"
        ],
        "val": EXPECTED_CASE_COUNTS[
            "val"
        ],
    }:
        raise RuntimeError(
            "Development split counts changed: "
            f"{split_case_counts}"
        )

    if any(
        row[
            "split"
        ]
        == "test"
        for row in case_rows
    ):
        raise RuntimeError(
            "Test case entered paired "
            "ablation schedule."
        )

    schedule_stats = {
        "case_counts": (
            split_case_counts
        ),
        "selected_window_counts": (
            split_selected_windows
        ),
        "total_selected_windows": sum(
            split_selected_windows.values()
        ),
        "min_selected_windows": min(
            selected_counts
        ),
        "max_selected_windows": max(
            selected_counts
        ),
        "cases_requiring_padding": (
            padded_case_counts
        ),
        "test_cases": 0,
    }

    return (
        case_rows,
        window_rows,
        schedule_stats,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if OUTPUT_ROOT.exists():
        if not args.overwrite:
            raise RuntimeError(
                "Preflight output already "
                "exists. Do not overwrite "
                "without reviewing it: "
                f"{OUTPUT_ROOT}"
            )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    actual_loader_hash = sha256_file(
        LOADER_SMOKE_SCRIPT
    )

    if actual_loader_hash != (
        EXPECTED_LOADER_SMOKE_SCRIPT_SHA256
    ):
        raise RuntimeError(
            "Loader-smoke v3 script hash "
            "changed."
        )

    smoke_summary = read_json(
        LOADER_SMOKE_SUMMARY
    )

    verify_smoke_summary(
        smoke_summary
    )

    policy_checks = (
        target_policy_validation()
    )

    module = load_module(
        LOADER_SMOKE_SCRIPT
    )

    case_records = (
        module.load_case_records()
    )

    triplet_groups, (
        triplet_split_counts
    ) = module.load_triplet_groups()

    mask_rows = (
        module.load_mask_rows()
    )

    if len(
        case_records
    ) != sum(
        EXPECTED_CASE_COUNTS.values()
    ):
        raise RuntimeError(
            "Case-manifest record count "
            "changed."
        )

    if triplet_split_counts != (
        module.EXPECTED_TRIPLET_COUNTS
    ):
        raise RuntimeError(
            "Official triplet counts changed."
        )

    case_rows, window_rows, (
        schedule_stats
    ) = build_paired_schedules(
        module=module,
        triplet_groups=triplet_groups,
        case_records=case_records,
        mask_rows=mask_rows,
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    SCRIPT_COPY_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    script_copy_path = (
        SCRIPT_COPY_ROOT
        / Path(__file__).name
    )

    shutil.copy2(
        Path(__file__),
        script_copy_path,
    )

    atomic_write_csv(
        CASE_SCHEDULE_PATH,
        case_rows,
    )

    atomic_write_csv(
        WINDOW_SCHEDULE_PATH,
        window_rows,
    )

    case_schedule_hash = (
        sha256_file(
            CASE_SCHEDULE_PATH
        )
    )

    window_schedule_hash = (
        sha256_file(
            WINDOW_SCHEDULE_PATH
        )
    )

    plan = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED_AWAITING_"
            "PAIRED_TRAINING_SMOKE"
        ),
        "purpose": (
            "Paired validation ablation of "
            "HU-only versus HU plus auxiliary "
            "R231 2D-r5 mask channels."
        ),
        "arms": {
            "A_hu_only": {
                "input_channels": 3,
                "channel_definition": [
                    "HU_z_minus_1",
                    "HU_z",
                    "HU_z_plus_1",
                ],
                "first_convolution": (
                    "ImageNet pretrained "
                    "EfficientNet-B3 RGB "
                    "convolution"
                ),
            },
            "B_hu_plus_mask": {
                "input_channels": 6,
                "channel_definition": [
                    "HU_z_minus_1",
                    "HU_z",
                    "HU_z_plus_1",
                    "Mask_z_minus_1",
                    "Mask_z",
                    "Mask_z_plus_1",
                ],
                "first_convolution": (
                    "HU weights copied exactly "
                    "from arm A; three mask "
                    "channel weights initialized "
                    "to zero"
                ),
            },
        },
        "paired_controls": {
            "same_case_split": True,
            "same_case_order": True,
            "same_window_schedule": True,
            "same_window_order": True,
            "same_pairing_seed": (
                PAIRING_SEED
            ),
            "same_imagenet_backbone_state": (
                True
            ),
            "same_attention_and_head_state": (
                True
            ),
            "same_optimizer_configuration": (
                True
            ),
            "same_loss_policy": True,
            "same_epoch_budget": True,
            "same_early_stopping_rule": True,
            "test_excluded": True,
            "report_text_excluded": True,
        },
        "requested_windows": (
            REQUESTED_WINDOWS
        ),
        "window_selection_rule": (
            "deterministic_even_without_"
            "duplication"
        ),
        "schedule": {
            **schedule_stats,
            "case_schedule_path": str(
                CASE_SCHEDULE_PATH
            ),
            "case_schedule_sha256": (
                case_schedule_hash
            ),
            "window_schedule_path": str(
                WINDOW_SCHEDULE_PATH
            ),
            "window_schedule_sha256": (
                window_schedule_hash
            ),
            "schedule_digest_shared_by_arms": (
                window_schedule_hash
            ),
        },
        "targets": {
            "target_order": TARGET_ORDER,
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "masked_bce_targets": (
                MASKED_BCE_TARGETS
            ),
            "nnpu_targets": (
                NNPU_TARGETS
            ),
            "disabled_targets": (
                DISABLED_TARGETS
            ),
        },
        "selection_metric": {
            "name": (
                "primary_mean_balanced_accuracy"
            ),
            "definition": (
                "mean validation Balanced "
                "Accuracy of GGO and "
                "Reticulation/Fibrosis"
            ),
        },
        "mask_promotion_rule": {
            "minimum_primary_mean_delta": (
                PROMOTION_MIN_PRIMARY_MEAN_DELTA
            ),
            "maximum_allowed_drop_for_each_"
            "primary_target": (
                PROMOTION_MAX_SINGLE_PRIMARY_DROP
            ),
            "decision": (
                "Promote HU+Mask only if both "
                "conditions are satisfied on "
                "validation."
            ),
        },
        "source_artifacts": {
            "loader_smoke_script": str(
                LOADER_SMOKE_SCRIPT
            ),
            "loader_smoke_script_sha256": (
                actual_loader_hash
            ),
            "loader_smoke_summary": str(
                LOADER_SMOKE_SUMMARY
            ),
            "loader_smoke_summary_sha256": (
                sha256_file(
                    LOADER_SMOKE_SUMMARY
                )
            ),
            "case_manifest": str(
                module.CASE_MANIFEST
            ),
            "case_manifest_sha256": (
                sha256_file(
                    module.CASE_MANIFEST
                )
            ),
            "valid_triplets": str(
                module.VALID_TRIPLETS
            ),
            "valid_triplets_sha256": (
                sha256_file(
                    module.VALID_TRIPLETS
                )
            ),
            "mask_cache_manifest": str(
                module.MASK_CACHE_MANIFEST
            ),
            "mask_cache_manifest_sha256": (
                sha256_file(
                    module.MASK_CACHE_MANIFEST
                )
            ),
        },
        "test_used": False,
        "report_text_used": False,
    }

    atomic_write_json(
        PLAN_PATH,
        plan,
    )

    issues = []

    checks = {
        "loader_smoke_status_passed": (
            smoke_summary[
                "status"
            ]
            == "PASSED"
        ),
        "loader_smoke_script_hash_match": (
            actual_loader_hash
            == (
                EXPECTED_LOADER_SMOKE_SCRIPT_SHA256
            )
        ),
        "target_count": policy_checks[
            "target_count"
        ],
        "masked_bce_targets": (
            policy_checks[
                "masked_bce_count"
            ]
        ),
        "nnpu_targets": policy_checks[
            "nnpu_count"
        ],
        "disabled_targets": policy_checks[
            "disabled_count"
        ],
        "development_cases": len(
            case_rows
        ),
        "train_cases": (
            schedule_stats[
                "case_counts"
            ][
                "train"
            ]
        ),
        "validation_cases": (
            schedule_stats[
                "case_counts"
            ][
                "val"
            ]
        ),
        "test_cases": 0,
        "window_schedule_rows": len(
            window_rows
        ),
        "schedule_shared_by_arms": True,
        "duplicate_case_keys": (
            len(
                case_rows
            )
            - len(
                {
                    row[
                        "case_key"
                    ]
                    for row in case_rows
                }
            )
        ),
        "duplicate_windows_within_case": 0,
        "test_used": False,
        "report_text_used": False,
    }

    if checks[
        "development_cases"
    ] != EXPECTED_DEVELOPMENT_CASES:
        issues.append(
            "development_case_count"
        )

    if checks[
        "train_cases"
    ] != EXPECTED_CASE_COUNTS[
        "train"
    ]:
        issues.append(
            "train_case_count"
        )

    if checks[
        "validation_cases"
    ] != EXPECTED_CASE_COUNTS[
        "val"
    ]:
        issues.append(
            "validation_case_count"
        )

    if checks[
        "duplicate_case_keys"
    ] != 0:
        issues.append(
            "duplicate_case_keys"
        )

    if checks[
        "target_count"
    ] != 17:
        issues.append(
            "target_count"
        )

    if checks[
        "masked_bce_targets"
    ] != 10:
        issues.append(
            "masked_bce_count"
        )

    if checks[
        "nnpu_targets"
    ] != 6:
        issues.append(
            "nnpu_count"
        )

    if checks[
        "disabled_targets"
    ] != 1:
        issues.append(
            "disabled_count"
        )

    validation = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED"
            if not issues
            else "FAILED"
        ),
        "issues": issues,
        "checks": checks,
        "schedule_statistics": (
            schedule_stats
        ),
        "next_status": (
            "AWAITING_PAIRED_TRAINING_SMOKE"
            if not issues
            else "BLOCKED"
        ),
    }

    atomic_write_json(
        VALIDATION_PATH,
        validation,
    )

    if issues:
        raise RuntimeError(
            "Paired ablation preflight "
            "failed: "
            + " | ".join(
                issues
            )
        )

    checksum_rows = []

    for artifact in [
        PLAN_PATH,
        CASE_SCHEDULE_PATH,
        WINDOW_SCHEDULE_PATH,
        VALIDATION_PATH,
        script_copy_path,
    ]:
        checksum_rows.append(
            {
                "artifact": (
                    artifact.name
                ),
                "absolute_path": str(
                    artifact
                ),
                "sha256": (
                    sha256_file(
                        artifact
                    )
                ),
                "size_bytes": (
                    artifact.stat()
                    .st_size
                ),
            }
        )

    atomic_write_csv(
        CHECKSUMS_PATH,
        checksum_rows,
    )

    print()
    print("=" * 120)
    print(
        " Phase 4 Paired HU-only vs "
        "HU+Mask Ablation Preflight v1"
    )
    print("=" * 120)
    print(
        f"Validation status            : "
        f"{validation['status']}"
    )
    print(
        f"Development cases            : "
        f"{len(case_rows)}"
    )
    print(
        f"Train / Validation           : "
        f"{schedule_stats['case_counts']['train']} / "
        f"{schedule_stats['case_counts']['val']}"
    )
    print(
        f"Test cases                   : 0"
    )
    print(
        f"Selected windows Train/Val   : "
        f"{schedule_stats['selected_window_counts']['train']} / "
        f"{schedule_stats['selected_window_counts']['val']}"
    )
    print(
        f"Total selected windows       : "
        f"{schedule_stats['total_selected_windows']}"
    )
    print(
        f"Windows per case min/max     : "
        f"{schedule_stats['min_selected_windows']} / "
        f"{schedule_stats['max_selected_windows']}"
    )
    print(
        f"Cases requiring padding      : "
        f"{schedule_stats['cases_requiring_padding']}"
    )
    print(
        f"Shared window schedule hash  : "
        f"{window_schedule_hash}"
    )
    print(
        f"Loss modes                   : "
        f"10 masked BCE / 6 nnPU / "
        f"1 disabled"
    )
    print(
        "Initial model pairing       : "
        "same HU weights; mask weights zero"
    )
    print(
        "Promotion criterion         : "
        "delta primary >= 0.005 and "
        "no primary drop > 0.01"
    )
    print(
        "Test used                   : false"
    )
    print(
        "Report text used            : false"
    )
    print(
        "Status                      : "
        "PASSED_AWAITING_PAIRED_"
        "TRAINING_SMOKE"
    )
    print(
        f"Plan                        : "
        f"{PLAN_PATH}"
    )
    print(
        f"Validation                  : "
        f"{VALIDATION_PATH}"
    )
    print("=" * 120)


if __name__ == "__main__":
    main()
