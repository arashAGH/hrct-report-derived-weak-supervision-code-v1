#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Build and lock the canonical 19-schema / 17-active training policy v1.

Preflight mode:
- verifies the completed 19-to-17 target-policy audit and all its checksums,
- derives the complete 17-active loss/evaluation policy in memory,
- derives 21 nnPU prior sensitivity rows for seven active PU targets,
- fixes the Validation-only checkpoint-selection protocol,
- does not create the canonical release,
- does not train a model, load images, read report text, or use Test performance.

Full mode:
- repeats all preflight checks,
- writes a canonical, read-only policy release,
- locks the release with SHA256,
- writes the current canonical policy pointer,
- still does not train a model or modify any existing model/data artifact.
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


# =============================================================================
# Fixed paths
# =============================================================================

PHASE4 = Path(
    str(phase4_root())
)

ROOT = (
    PHASE4
    / "05_modeling_17active_v2"
)

AUDIT_ROOT = (
    ROOT
    / "00_target_policy_audit_v1"
)

AUDIT_SCHEMA_SUPPORT = (
    AUDIT_ROOT
    / "schema_19_raw_support_by_split_v1.csv"
)

AUDIT_SUPERVISION_SUPPORT = (
    AUDIT_ROOT
    / "active_17_supervision_support_by_split_v1.csv"
)

AUDIT_PARTITION = (
    AUDIT_ROOT
    / "corrected_target_partition_19_to_17_v1.csv"
)

AUDIT_SUMMARY = (
    AUDIT_ROOT
    / "target_policy_audit_summary_v1.json"
)

AUDIT_CHECKSUMS = (
    AUDIT_ROOT
    / "target_policy_audit_sha256_v1.csv"
)

POLICY_ROOT = (
    ROOT
    / "01_training_policy"
)

RELEASES_ROOT = (
    POLICY_ROOT
    / "releases"
)

RELEASE_ROOT = (
    RELEASES_ROOT
    / "training_policy_17_active_v1_canonical"
)

CURRENT_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_17_ACTIVE_TRAINING_POLICY.json"
)

PREFLIGHT_ROOT = (
    ROOT
    / "04_tests"
    / "canonical_17_active_policy_preflight_v1"
)

PREFLIGHT_SUMMARY = (
    PREFLIGHT_ROOT
    / "canonical_17_active_policy_preflight_summary_v1.json"
)

PREFLIGHT_CHECKSUMS = (
    PREFLIGHT_ROOT
    / "canonical_17_active_policy_preflight_sha256_v1.csv"
)

POLICY_CSV_RELATIVE = Path(
    "policy"
    "/canonical_training_policy_17_active_v1.csv"
)

POLICY_JSON_RELATIVE = Path(
    "policy"
    "/canonical_training_policy_17_active_v1.json"
)

PU_SCENARIOS_RELATIVE = Path(
    "policy"
    "/pu_prior_scenarios_7_targets_v1.csv"
)

ELIGIBILITY_RELATIVE = Path(
    "policy"
    "/validation_metric_eligibility_17_v1.csv"
)

CHECKPOINT_PROTOCOL_RELATIVE = Path(
    "protocol"
    "/checkpoint_selection_protocol_v1.json"
)

RELEASE_SUMMARY_RELATIVE = Path(
    "RELEASE_SUMMARY.json"
)

LOCK_MANIFEST_RELATIVE = Path(
    "LOCK_MANIFEST.json"
)

SCRIPT_RELATIVE = Path(
    "scripts"
    "/phase4_build_and_lock_canonical_17_active_policy_v1.py"
)

AUDIT_DEPENDENCY_ROOT_RELATIVE = Path(
    "dependencies"
    "/target_policy_audit_v1"
)


# =============================================================================
# Locked constants
# =============================================================================

VERSION = (
    "phase4_canonical_training_policy_17_active_v1"
)

EXPECTED_AUDIT_STATUS = (
    "PASSED_AWAITING_CORRECTED_17_ACTIVE_TRAINING_POLICY"
)

EXPECTED_TOTAL_CASES = 1992

EXPECTED_SPLIT_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

SCHEMA_19 = [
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
    "traction_bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "lymphadenopathy",
    "atelectasis",
    "mosaic_attenuation",
    "tree_in_bud",
]

TARGET_ORDER_17 = [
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

EXCLUDED_SCHEMA_TARGETS = [
    "traction_bronchiectasis",
    "tree_in_bud",
]

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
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

EXPECTED_CHECKPOINT_ELIGIBLE_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

MIN_VAL_POSITIVES_FOR_CHECKPOINT = 10
MIN_VAL_NEGATIVES_FOR_CHECKPOINT = 20

MIN_VAL_POSITIVES_FOR_THRESHOLD = 10
MIN_VAL_NEGATIVES_FOR_THRESHOLD = 20

POS_WEIGHT_MIN = 1.0
POS_WEIGHT_MAX = 10.0

PU_LAPLACE_ALPHA = 1.0
PU_LAPLACE_BETA = 1.0
PU_PRIOR_MAXIMUM = 0.95

PU_MENTION_SENSITIVITY = {
    "lower": 1.00,
    "central": 0.75,
    "upper": 0.50,
}

PRIMARY_PU_SCENARIO = "central"

CHECKPOINT_TIE_TOLERANCE = 0.002
ABLATION_MIN_MACRO_DELTA = 0.005
ABLATION_MAX_PRIMARY_DROP = 0.01

EXPECTED_AUDIT_CHECKSUM_ROWS = 5
EXPECTED_SCHEMA_ROWS = 19
EXPECTED_ACTIVE_ROWS = 17
EXPECTED_PU_SCENARIO_ROWS = 21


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
    field: str,
) -> int:
    text = str(
        value
    ).strip()

    if text == "":
        raise RuntimeError(
            f"Required integer is empty: {field}"
        )

    try:
        return int(
            float(
                text
            )
        )
    except Exception as exc:
        raise RuntimeError(
            f"Invalid integer for {field}: {value!r}"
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


# =============================================================================
# Audit verification
# =============================================================================

def verify_audit_checksums() -> Dict[str, Any]:
    summary = read_json(
        AUDIT_SUMMARY
    )

    if summary.get(
        "status"
    ) != EXPECTED_AUDIT_STATUS:
        raise RuntimeError(
            "Target-policy audit status changed: "
            f"{summary.get('status')}"
        )

    if summary.get(
        "issues"
    ) not in (
        [],
        None,
    ):
        raise RuntimeError(
            "Target-policy audit contains issues."
        )

    counts = summary.get(
        "counts",
        {},
    )

    expected_counts = {
        "total_cases": 1992,
        "train_cases": 1393,
        "val_cases": 298,
        "test_cases": 301,
        "schema_labels": 19,
        "active_model_outputs": 17,
        "excluded_schema_labels": 2,
        "masked_bce_targets": 10,
        "nnpu_targets": 7,
        "disabled_active_targets": 0,
    }

    for key, expected in (
        expected_counts.items()
    ):
        actual = counts.get(
            key
        )

        if actual != expected:
            raise RuntimeError(
                "Audit count changed for "
                f"{key}: {actual} != {expected}"
            )

    rows, fields = read_csv(
        AUDIT_CHECKSUMS
    )

    required_fields = {
        "relative_path",
        "bytes",
        "sha256",
    }

    if set(
        fields
    ) != required_fields:
        raise RuntimeError(
            "Audit checksum schema changed: "
            f"{fields}"
        )

    if len(
        rows
    ) != EXPECTED_AUDIT_CHECKSUM_ROWS:
        raise RuntimeError(
            "Audit checksum row count changed: "
            f"{len(rows)}"
        )

    verified = []

    for row in rows:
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
                "Unsafe audit checksum path: "
                f"{relative}"
            )

        path = (
            AUDIT_ROOT
            / relative
        )

        if not path.is_file():
            raise FileNotFoundError(
                path
            )

        expected_bytes = int(
            row[
                "bytes"
            ]
        )

        actual_bytes = int(
            path.stat().st_size
        )

        if actual_bytes != expected_bytes:
            raise RuntimeError(
                "Audit artifact size changed: "
                f"{relative}"
            )

        actual_sha256 = sha256_file(
            path
        )

        if actual_sha256 != row[
            "sha256"
        ]:
            raise RuntimeError(
                "Audit artifact SHA256 changed: "
                f"{relative}"
            )

        verified.append(
            {
                "relative_path": (
                    relative.as_posix()
                ),
                "bytes": actual_bytes,
                "sha256": actual_sha256,
            }
        )

    return {
        "summary": summary,
        "verified": verified,
        "audit_summary_sha256": (
            sha256_file(
                AUDIT_SUMMARY
            )
        ),
        "audit_checksums_sha256": (
            sha256_file(
                AUDIT_CHECKSUMS
            )
        ),
    }


# =============================================================================
# Policy derivation
# =============================================================================

def load_and_validate_audit_tables() -> Dict[str, Any]:
    schema_rows, schema_fields = read_csv(
        AUDIT_SCHEMA_SUPPORT
    )

    supervision_rows, supervision_fields = read_csv(
        AUDIT_SUPERVISION_SUPPORT
    )

    partition_rows, partition_fields = read_csv(
        AUDIT_PARTITION
    )

    if len(
        schema_rows
    ) != EXPECTED_SCHEMA_ROWS:
        raise RuntimeError(
            "Schema-support row count changed."
        )

    if len(
        supervision_rows
    ) != EXPECTED_ACTIVE_ROWS:
        raise RuntimeError(
            "Supervision-support row count changed."
        )

    if len(
        partition_rows
    ) != EXPECTED_SCHEMA_ROWS:
        raise RuntimeError(
            "Partition row count changed."
        )

    schema_targets = [
        row[
            "target"
        ]
        for row in schema_rows
    ]

    if schema_targets != SCHEMA_19:
        raise RuntimeError(
            "19-label schema order changed."
        )

    supervision_targets = [
        row[
            "target"
        ]
        for row in supervision_rows
    ]

    if supervision_targets != TARGET_ORDER_17:
        raise RuntimeError(
            "17-output supervision order changed."
        )

    partition_schema_targets = [
        row[
            "schema_target"
        ]
        for row in partition_rows
    ]

    if partition_schema_targets != SCHEMA_19:
        raise RuntimeError(
            "19-to-17 partition order changed."
        )

    active_partition_targets = [
        row[
            "schema_target"
        ]
        for row in partition_rows
        if row[
            "model_status"
        ] == "active_model_output"
    ]

    if active_partition_targets != (
        TARGET_ORDER_17
    ):
        raise RuntimeError(
            "Active 17-target partition changed."
        )

    excluded_partition_targets = [
        row[
            "schema_target"
        ]
        for row in partition_rows
        if row[
            "model_status"
        ] != "active_model_output"
    ]

    if excluded_partition_targets != (
        EXCLUDED_SCHEMA_TARGETS
    ):
        raise RuntimeError(
            "Excluded schema targets changed: "
            f"{excluded_partition_targets}"
        )

    required_partition_fields = {
        "schema_index",
        "schema_target",
        "total_positive",
        "total_negative",
        "model_status",
        "model_target_index",
        "corrected_loss_mode",
        "direct_gradient_enabled",
        "evaluation_role",
        "train_supervised_positive",
        "train_supervised_negative",
        "train_unlabeled",
        "val_supervised_positive",
        "val_supervised_negative",
        "val_unlabeled",
        "test_supervised_positive",
        "test_supervised_negative",
        "test_unlabeled",
    }

    if not required_partition_fields.issubset(
        set(
            partition_fields
        )
    ):
        missing = sorted(
            required_partition_fields
            - set(
                partition_fields
            )
        )

        raise RuntimeError(
            "Partition fields missing: "
            f"{missing}"
        )

    return {
        "schema_rows": schema_rows,
        "schema_fields": schema_fields,
        "supervision_rows": supervision_rows,
        "supervision_fields": supervision_fields,
        "partition_rows": partition_rows,
        "partition_fields": partition_fields,
    }


def derive_policy(
    tables: Dict[str, Any],
) -> Dict[str, Any]:
    partition_by_target = {
        row[
            "schema_target"
        ]: row
        for row in tables[
            "partition_rows"
        ]
    }

    policy_rows = []
    eligibility_rows = []
    pu_rows = []

    checkpoint_targets = []
    threshold_targets = []

    for target_index, target in enumerate(
        TARGET_ORDER_17
    ):
        source = partition_by_target[
            target
        ]

        schema_index = parse_int(
            source[
                "schema_index"
            ],
            f"{target}.schema_index",
        )

        model_target_index = parse_int(
            source[
                "model_target_index"
            ],
            f"{target}.model_target_index",
        )

        if model_target_index != target_index:
            raise RuntimeError(
                "Model target index changed for "
                f"{target}: {model_target_index}"
            )

        loss_mode = source[
            "corrected_loss_mode"
        ]

        if target in MASKED_BCE_TARGETS:
            expected_loss_mode = "masked_bce"
        elif target in NNPU_TARGETS:
            expected_loss_mode = "nnpu"
        else:
            raise RuntimeError(
                "Active target not assigned to "
                f"a loss family: {target}"
            )

        if loss_mode != expected_loss_mode:
            raise RuntimeError(
                "Corrected loss mode changed for "
                f"{target}: {loss_mode}"
            )

        direct_gradient = parse_int(
            source[
                "direct_gradient_enabled"
            ],
            f"{target}.direct_gradient_enabled",
        )

        if direct_gradient != 1:
            raise RuntimeError(
                "An active target is still "
                f"gradient-disabled: {target}"
            )

        train_positive = parse_int(
            source[
                "train_supervised_positive"
            ],
            f"{target}.train_positive",
        )

        train_negative = parse_int(
            source[
                "train_supervised_negative"
            ],
            f"{target}.train_negative",
        )

        train_unlabeled = parse_int(
            source[
                "train_unlabeled"
            ],
            f"{target}.train_unlabeled",
        )

        val_positive = parse_int(
            source[
                "val_supervised_positive"
            ],
            f"{target}.val_positive",
        )

        val_negative = parse_int(
            source[
                "val_supervised_negative"
            ],
            f"{target}.val_negative",
        )

        val_unlabeled = parse_int(
            source[
                "val_unlabeled"
            ],
            f"{target}.val_unlabeled",
        )

        test_positive = parse_int(
            source[
                "test_supervised_positive"
            ],
            f"{target}.test_positive",
        )

        test_negative = parse_int(
            source[
                "test_supervised_negative"
            ],
            f"{target}.test_negative",
        )

        test_unlabeled = parse_int(
            source[
                "test_unlabeled"
            ],
            f"{target}.test_unlabeled",
        )

        for split, values in {
            "train": (
                train_positive,
                train_negative,
                train_unlabeled,
            ),
            "val": (
                val_positive,
                val_negative,
                val_unlabeled,
            ),
            "test": (
                test_positive,
                test_negative,
                test_unlabeled,
            ),
        }.items():
            if sum(
                values
            ) != EXPECTED_SPLIT_COUNTS[
                split
            ]:
                raise RuntimeError(
                    "Supervision counts do not sum "
                    f"to split size for {target}/"
                    f"{split}: {values}"
                )

        global_raw_positive = parse_int(
            source[
                "total_positive"
            ],
            f"{target}.global_raw_positive",
        )

        global_raw_negative = parse_int(
            source[
                "total_negative"
            ],
            f"{target}.global_raw_negative",
        )

        checkpoint_eligible = (
            val_positive
            >= MIN_VAL_POSITIVES_FOR_CHECKPOINT
            and val_negative
            >= MIN_VAL_NEGATIVES_FOR_CHECKPOINT
        )

        threshold_eligible = (
            val_positive
            >= MIN_VAL_POSITIVES_FOR_THRESHOLD
            and val_negative
            >= MIN_VAL_NEGATIVES_FOR_THRESHOLD
        )

        if checkpoint_eligible:
            checkpoint_targets.append(
                target
            )

        if threshold_eligible:
            threshold_targets.append(
                target
            )

        if target in PRIMARY_TARGETS:
            role = "primary"
        elif target == "mosaic_attenuation":
            role = (
                "very_low_support_"
                "exploratory_active"
            )
        elif checkpoint_eligible:
            role = (
                "secondary_validation_eligible"
            )
        else:
            role = (
                "secondary_or_exploratory_active"
            )

        if loss_mode == "masked_bce":
            if train_positive <= 0:
                raise RuntimeError(
                    "Masked-BCE target has no "
                    f"Train positive: {target}"
                )

            positive_class_weight = min(
                POS_WEIGHT_MAX,
                max(
                    POS_WEIGHT_MIN,
                    train_negative
                    / train_positive,
                ),
            )

            pu_primary_prior = None
            not_mentioned_semantics = (
                "mask_0_excluded_from_bce"
            )
        else:
            positive_class_weight = None

            observed_smoothed = (
                train_positive
                + PU_LAPLACE_ALPHA
            ) / (
                EXPECTED_SPLIT_COUNTS[
                    "train"
                ]
                + PU_LAPLACE_ALPHA
                + PU_LAPLACE_BETA
            )

            if observed_smoothed <= 0.0:
                raise RuntimeError(
                    "nnPU observed-positive rate "
                    f"is not positive: {target}"
                )

            scenario_values = {}

            for scenario in [
                "lower",
                "central",
                "upper",
            ]:
                mention_sensitivity = (
                    PU_MENTION_SENSITIVITY[
                        scenario
                    ]
                )

                class_prior = min(
                    PU_PRIOR_MAXIMUM,
                    observed_smoothed
                    / mention_sensitivity,
                )

                if class_prior < (
                    observed_smoothed
                    - 1.0e-12
                ):
                    raise RuntimeError(
                        "PU prior fell below the "
                        "observed positive rate for "
                        f"{target}/{scenario}."
                    )

                selected = int(
                    scenario
                    == PRIMARY_PU_SCENARIO
                )

                pu_rows.append(
                    {
                        "target_index": (
                            target_index
                        ),
                        "target": target,
                        "scenario": scenario,
                        "selected_for_primary_training": (
                            selected
                        ),
                        "train_cases": (
                            EXPECTED_SPLIT_COUNTS[
                                "train"
                            ]
                        ),
                        "train_positive": (
                            train_positive
                        ),
                        "train_unlabeled": (
                            train_unlabeled
                        ),
                        "laplace_alpha": (
                            PU_LAPLACE_ALPHA
                        ),
                        "laplace_beta": (
                            PU_LAPLACE_BETA
                        ),
                        "observed_positive_rate_smoothed": (
                            observed_smoothed
                        ),
                        "assumed_report_mention_sensitivity": (
                            mention_sensitivity
                        ),
                        "class_prior": (
                            class_prior
                        ),
                        "maximum_class_prior": (
                            PU_PRIOR_MAXIMUM
                        ),
                        "interpretation": (
                            "sensitivity_scenario_"
                            "not_empirical_prevalence"
                        ),
                        "not_mentioned_used_as_confirmed_negative": (
                            0
                        ),
                        "support_warning": (
                            "very_low_support"
                            if train_positive < 10
                            else ""
                        ),
                    }
                )

                scenario_values[
                    scenario
                ] = class_prior

            pu_primary_prior = (
                scenario_values[
                    PRIMARY_PU_SCENARIO
                ]
            )

            not_mentioned_semantics = (
                "mask_0_is_unlabeled_not_negative"
            )

        support_warning = ""

        if target == "mosaic_attenuation":
            support_warning = (
                "only_2_train_positive_"
                "active_per_advisor_rule_"
                "exploratory"
            )
        elif val_positive < 10:
            support_warning = (
                "low_validation_positive_support"
            )

        test_reporting_mode = (
            "primary_confirmatory"
            if target in PRIMARY_TARGETS
            else (
                "policy_secondary"
                if checkpoint_eligible
                else (
                    "very_low_support_exploratory"
                    if target
                    == "mosaic_attenuation"
                    else "exploratory_descriptive"
                )
            )
        )

        policy_rows.append(
            {
                "target_index": target_index,
                "schema_index": schema_index,
                "target": target,
                "active_model_output": 1,
                "role": role,
                "loss_mode": loss_mode,
                "direct_gradient_enabled": 1,
                "train_positive": (
                    train_positive
                ),
                "train_negative": (
                    train_negative
                ),
                "train_unlabeled": (
                    train_unlabeled
                ),
                "val_positive": (
                    val_positive
                ),
                "val_negative": (
                    val_negative
                ),
                "val_unlabeled": (
                    val_unlabeled
                ),
                "test_positive": (
                    test_positive
                ),
                "test_negative": (
                    test_negative
                ),
                "test_unlabeled": (
                    test_unlabeled
                ),
                "global_raw_positive": (
                    global_raw_positive
                ),
                "global_raw_negative": (
                    global_raw_negative
                ),
                "positive_class_weight": (
                    positive_class_weight
                ),
                "pu_primary_scenario": (
                    PRIMARY_PU_SCENARIO
                    if loss_mode == "nnpu"
                    else ""
                ),
                "pu_primary_class_prior": (
                    pu_primary_prior
                ),
                "checkpoint_metric_eligible": int(
                    checkpoint_eligible
                ),
                "threshold_eligible": int(
                    threshold_eligible
                ),
                "validation_metric": (
                    "balanced_accuracy"
                    if checkpoint_eligible
                    else ""
                ),
                "threshold_method": (
                    "youden_j_validation_only"
                    if threshold_eligible
                    else ""
                ),
                "test_reporting_mode": (
                    test_reporting_mode
                ),
                "not_mentioned_semantics": (
                    not_mentioned_semantics
                ),
                "not_mentioned_used_as_confirmed_negative": (
                    0
                ),
                "support_warning": (
                    support_warning
                ),
                "test_support_used_for_training": (
                    0
                ),
                "test_support_used_for_checkpoint_selection": (
                    0
                ),
                "test_support_used_for_thresholds": (
                    0
                ),
            }
        )

        eligibility_reason = (
            "eligible_minimum_validation_support_met"
            if checkpoint_eligible
            else (
                "insufficient_confirmed_validation_positive_or_negative_support"
            )
        )

        eligibility_rows.append(
            {
                "target_index": (
                    target_index
                ),
                "target": target,
                "role": role,
                "loss_mode": loss_mode,
                "val_positive": (
                    val_positive
                ),
                "val_negative": (
                    val_negative
                ),
                "val_unlabeled": (
                    val_unlabeled
                ),
                "minimum_val_positive": (
                    MIN_VAL_POSITIVES_FOR_CHECKPOINT
                ),
                "minimum_val_negative": (
                    MIN_VAL_NEGATIVES_FOR_CHECKPOINT
                ),
                "checkpoint_metric_eligible": int(
                    checkpoint_eligible
                ),
                "checkpoint_metric": (
                    "balanced_accuracy"
                    if checkpoint_eligible
                    else ""
                ),
                "unweighted_macro_member": int(
                    checkpoint_eligible
                ),
                "macro_weight": (
                    ""
                ),
                "threshold_eligible": int(
                    threshold_eligible
                ),
                "threshold_method": (
                    "youden_j_validation_only"
                    if threshold_eligible
                    else ""
                ),
                "primary_tracking_target": int(
                    target in PRIMARY_TARGETS
                ),
                "eligibility_reason": (
                    eligibility_reason
                ),
                "test_counts_used": 0,
            }
        )

    if checkpoint_targets != (
        EXPECTED_CHECKPOINT_ELIGIBLE_TARGETS
    ):
        raise RuntimeError(
            "Validation checkpoint-eligible "
            "target set changed: "
            f"{checkpoint_targets}"
        )

    if threshold_targets != (
        EXPECTED_CHECKPOINT_ELIGIBLE_TARGETS
    ):
        raise RuntimeError(
            "Validation threshold-eligible "
            "target set changed: "
            f"{threshold_targets}"
        )

    macro_weight = (
        1.0
        / len(
            checkpoint_targets
        )
    )

    for row in eligibility_rows:
        if int(
            row[
                "unweighted_macro_member"
            ]
        ) == 1:
            row[
                "macro_weight"
            ] = macro_weight

    if len(
        pu_rows
    ) != EXPECTED_PU_SCENARIO_ROWS:
        raise RuntimeError(
            "PU prior scenario row count "
            f"changed: {len(pu_rows)}"
        )

    mode_counts = {}

    for row in policy_rows:
        mode = str(
            row[
                "loss_mode"
            ]
        )

        mode_counts[
            mode
        ] = (
            mode_counts.get(
                mode,
                0,
            )
            + 1
        )

    if mode_counts != {
        "masked_bce": 10,
        "nnpu": 7,
    }:
        raise RuntimeError(
            "Canonical active loss counts "
            f"are wrong: {mode_counts}"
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
        or mosaic[
            "direct_gradient_enabled"
        ] != 1
        or mosaic[
            "train_positive"
        ] != 2
    ):
        raise RuntimeError(
            "Mosaic attenuation is not an "
            "active two-positive Train nnPU target."
        )

    excluded_rows = [
        row
        for row in tables[
            "partition_rows"
        ]
        if row[
            "schema_target"
        ] in EXCLUDED_SCHEMA_TARGETS
    ]

    excluded_support = {
        row[
            "schema_target"
        ]: {
            "total_positive": parse_int(
                row[
                    "total_positive"
                ],
                (
                    row[
                        "schema_target"
                    ]
                    + ".total_positive"
                ),
            ),
            "total_negative": parse_int(
                row[
                    "total_negative"
                ],
                (
                    row[
                        "schema_target"
                    ]
                    + ".total_negative"
                ),
            ),
            "reason": (
                "excluded_from_model_"
                "total_positive_le_2"
            ),
        }
        for row in excluded_rows
    }

    if excluded_support != {
        "traction_bronchiectasis": {
            "total_positive": 1,
            "total_negative": 1991,
            "reason": (
                "excluded_from_model_"
                "total_positive_le_2"
            ),
        },
        "tree_in_bud": {
            "total_positive": 0,
            "total_negative": 1992,
            "reason": (
                "excluded_from_model_"
                "total_positive_le_2"
            ),
        },
    }:
        raise RuntimeError(
            "Excluded-target support changed: "
            f"{excluded_support}"
        )

    checkpoint_protocol = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "selection_scope": (
            "validation_only"
        ),
        "main_checkpoint_metric": {
            "name": (
                "macro_balanced_accuracy"
            ),
            "aggregation": (
                "unweighted_mean"
            ),
            "eligible_targets": (
                checkpoint_targets
            ),
            "target_count": len(
                checkpoint_targets
            ),
            "per_target_threshold_method": (
                "youden_j_on_validation_only"
            ),
            "minimum_validation_positive": (
                MIN_VAL_POSITIVES_FOR_CHECKPOINT
            ),
            "minimum_validation_negative": (
                MIN_VAL_NEGATIVES_FOR_CHECKPOINT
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
                "checkpoint_eligible_targets"
            ),
            "tie_break_3": (
                "earlier_epoch"
            ),
        },
        "early_stopping": {
            "monitor": (
                "validation_macro_balanced_"
                "accuracy"
            ),
            "patience": (
                "defined_and_locked_in_each_"
                "model_training_protocol"
            ),
            "test_data_allowed": False,
        },
        "paired_25d_ablation_promotion": {
            "main_metric": (
                "validation_macro_balanced_"
                "accuracy"
            ),
            "minimum_hu_plus_mask_delta": (
                ABLATION_MIN_MACRO_DELTA
            ),
            "maximum_allowed_drop_for_"
            "each_primary_target": (
                ABLATION_MAX_PRIMARY_DROP
            ),
            "test_data_allowed": False,
        },
        "primary_targets_are_not_the_"
        "sole_selection_metric": True,
        "test_performance_used_for_selection": (
            False
        ),
        "test_labels_used_for_thresholds": (
            False
        ),
        "report_text_used_as_model_input": (
            False
        ),
    }

    policy_json = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "CANONICAL_POLICY_CONTENT_VALIDATED"
        ),
        "dataset": {
            "total_cases": (
                EXPECTED_TOTAL_CASES
            ),
            "split_counts": (
                EXPECTED_SPLIT_COUNTS
            ),
        },
        "schema": {
            "schema_19": SCHEMA_19,
            "active_target_order_17": (
                TARGET_ORDER_17
            ),
            "excluded_schema_targets": (
                excluded_support
            ),
        },
        "loss_policy": {
            "masked_bce_targets": (
                MASKED_BCE_TARGETS
            ),
            "nnpu_targets": NNPU_TARGETS,
            "disabled_active_targets": [],
            "mode_counts": {
                "masked_bce": 10,
                "nnpu": 7,
                "disabled_active": 0,
            },
            "not_mentioned_used_as_"
            "confirmed_negative_for_nnpu": (
                False
            ),
            "primary_pu_scenario": (
                PRIMARY_PU_SCENARIO
            ),
            "pu_prior_scenarios_are_"
            "sensitivity_assumptions_not_"
            "empirical_prevalence": True,
        },
        "validation_policy": {
            "checkpoint_eligible_targets": (
                checkpoint_targets
            ),
            "threshold_eligible_targets": (
                threshold_targets
            ),
            "main_metric": (
                "unweighted_macro_balanced_"
                "accuracy"
            ),
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "test_counts_used_for_eligibility": (
                False
            ),
        },
        "target_rows": policy_rows,
        "compliance": {
            "all_17_outputs_receive_direct_"
            "gradient": True,
            "test_performance_used_for_policy": (
                False
            ),
            "test_support_used_for_training": (
                False
            ),
            "test_support_used_for_checkpoint_"
            "selection": False,
            "test_support_used_for_thresholds": (
                False
            ),
            "image_data_read": False,
            "report_text_read": False,
            "model_training_run": False,
            "model_inference_run": False,
            "existing_artifacts_modified": (
                False
            ),
        },
    }

    return {
        "policy_rows": policy_rows,
        "eligibility_rows": (
            eligibility_rows
        ),
        "pu_rows": pu_rows,
        "policy_json": policy_json,
        "checkpoint_protocol": (
            checkpoint_protocol
        ),
        "checkpoint_targets": (
            checkpoint_targets
        ),
        "threshold_targets": (
            threshold_targets
        ),
        "excluded_support": (
            excluded_support
        ),
        "mosaic": mosaic,
    }


# =============================================================================
# Preflight
# =============================================================================

def build_preflight_state() -> Dict[str, Any]:
    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Canonical policy release already "
            "exists. Do not overwrite: "
            f"{RELEASE_ROOT}"
        )

    if CURRENT_POINTER.exists():
        raise RuntimeError(
            "Canonical policy pointer already "
            "exists. Do not overwrite: "
            f"{CURRENT_POINTER}"
        )

    audit = verify_audit_checksums()

    tables = (
        load_and_validate_audit_tables()
    )

    derived = derive_policy(
        tables
    )

    script_sha256 = sha256_file(
        Path(
            __file__
        )
    )

    source_hashes = {
        "audit_summary": (
            sha256_file(
                AUDIT_SUMMARY
            )
        ),
        "audit_checksums": (
            sha256_file(
                AUDIT_CHECKSUMS
            )
        ),
        "audit_schema_support": (
            sha256_file(
                AUDIT_SCHEMA_SUPPORT
            )
        ),
        "audit_supervision_support": (
            sha256_file(
                AUDIT_SUPERVISION_SUPPORT
            )
        ),
        "audit_partition": (
            sha256_file(
                AUDIT_PARTITION
            )
        ),
        "builder_script": (
            script_sha256
        ),
    }

    mosaic_priors = {
        row[
            "scenario"
        ]: row[
            "class_prior"
        ]
        for row in derived[
            "pu_rows"
        ]
        if row[
            "target"
        ] == "mosaic_attenuation"
    }

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED_AWAITING_CANONICAL_"
            "17_ACTIVE_POLICY_BUILD"
        ),
        "issues": [],
        "counts": {
            "schema_labels": 19,
            "active_model_outputs": 17,
            "excluded_schema_labels": 2,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_active_targets": 0,
            "pu_prior_scenario_rows": 21,
            "checkpoint_metric_targets": len(
                derived[
                    "checkpoint_targets"
                ]
            ),
            "threshold_eligible_targets": len(
                derived[
                    "threshold_targets"
                ]
            ),
        },
        "target_sets": {
            "checkpoint_metric_targets": (
                derived[
                    "checkpoint_targets"
                ]
            ),
            "threshold_eligible_targets": (
                derived[
                    "threshold_targets"
                ]
            ),
            "primary_targets": (
                PRIMARY_TARGETS
            ),
            "excluded_schema_targets": (
                EXCLUDED_SCHEMA_TARGETS
            ),
        },
        "mosaic_attenuation": {
            "loss_mode": (
                derived[
                    "mosaic"
                ][
                    "loss_mode"
                ]
            ),
            "direct_gradient_enabled": (
                bool(
                    derived[
                        "mosaic"
                    ][
                        "direct_gradient_enabled"
                    ]
                )
            ),
            "train_positive": (
                derived[
                    "mosaic"
                ][
                    "train_positive"
                ]
            ),
            "train_unlabeled": (
                derived[
                    "mosaic"
                ][
                    "train_unlabeled"
                ]
            ),
            "prior_scenarios": (
                mosaic_priors
            ),
            "checkpoint_metric_eligible": (
                bool(
                    derived[
                        "mosaic"
                    ][
                        "checkpoint_metric_eligible"
                    ]
                )
            ),
            "reporting_mode": (
                derived[
                    "mosaic"
                ][
                    "test_reporting_mode"
                ]
            ),
        },
        "checkpoint_selection": {
            "main_metric": (
                "unweighted_macro_balanced_"
                "accuracy"
            ),
            "eligible_target_count": len(
                derived[
                    "checkpoint_targets"
                ]
            ),
            "primary_targets_are_sole_metric": (
                False
            ),
            "primary_used_as_tie_break": (
                True
            ),
            "test_performance_used": (
                False
            ),
        },
        "source_hashes": source_hashes,
        "audit_checksum_rows_verified": len(
            audit[
                "verified"
            ]
        ),
        "planned_release": str(
            RELEASE_ROOT
        ),
        "training_run": False,
        "image_data_read": False,
        "report_text_read": False,
        "model_inference_run": False,
        "test_performance_used_for_policy": (
            False
        ),
        "test_support_used_for_training": (
            False
        ),
        "test_support_used_for_checkpoint_"
        "selection": False,
        "test_support_used_for_thresholds": (
            False
        ),
        "existing_artifacts_modified": False,
        "next_action": (
            "RUN_CANONICAL_POLICY_BUILD"
        ),
    }

    return {
        "summary": summary,
        "audit": audit,
        "tables": tables,
        "derived": derived,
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
                "Existing policy preflight is "
                "not PASSED."
            )

        if existing.get(
            "source_hashes"
        ) != summary[
            "source_hashes"
        ]:
            raise RuntimeError(
                "Existing policy preflight was "
                "created from different sources."
            )

        print(
            "Existing matching PASSED policy "
            "preflight reused: "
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

    checksum_rows = [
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
        PREFLIGHT_CHECKSUMS,
        checksum_rows,
        [
            "artifact",
            "sha256",
        ],
    )


def print_preflight_summary(
    summary: Dict[str, Any],
) -> None:
    counts = summary[
        "counts"
    ]

    mosaic = summary[
        "mosaic_attenuation"
    ]

    print()
    print("=" * 124)
    print(
        " Phase 4 — Canonical 19-Schema / "
        "17-Active Training Policy Preflight v1"
    )
    print("=" * 124)
    print(
        "Status                         : "
        f"{summary['status']}"
    )
    print(
        "Schema labels                  : "
        f"{counts['schema_labels']}"
    )
    print(
        "Active model outputs           : "
        f"{counts['active_model_outputs']}"
    )
    print(
        "Excluded schema labels         : "
        f"{counts['excluded_schema_labels']}"
    )
    print(
        "Masked BCE targets             : "
        f"{counts['masked_bce_targets']}"
    )
    print(
        "nnPU targets                   : "
        f"{counts['nnpu_targets']}"
    )
    print(
        "Disabled active targets        : "
        f"{counts['disabled_active_targets']}"
    )
    print(
        "PU prior scenario rows         : "
        f"{counts['pu_prior_scenario_rows']}"
    )
    print(
        "Checkpoint metric targets      : "
        f"{counts['checkpoint_metric_targets']}"
    )
    print(
        "Checkpoint target set          : "
        + ", ".join(
            summary[
                "target_sets"
            ][
                "checkpoint_metric_targets"
            ]
        )
    )
    print(
        "Threshold-eligible targets     : "
        f"{counts['threshold_eligible_targets']}"
    )
    print(
        "Mosaic loss / gradient         : "
        f"{mosaic['loss_mode']} / "
        f"{str(mosaic['direct_gradient_enabled']).lower()}"
    )
    print(
        "Mosaic Train positive          : "
        f"{mosaic['train_positive']}"
    )
    print(
        "Mosaic PU prior lower          : "
        f"{mosaic['prior_scenarios']['lower']:.12f}"
    )
    print(
        "Mosaic PU prior central        : "
        f"{mosaic['prior_scenarios']['central']:.12f}"
    )
    print(
        "Mosaic PU prior upper          : "
        f"{mosaic['prior_scenarios']['upper']:.12f}"
    )
    print(
        "Primary targets sole metric    : false"
    )
    print(
        "Primary targets tie-break      : true"
    )
    print(
        "Audit checksum rows verified   : "
        f"{summary['audit_checksum_rows_verified']}"
    )
    print(
        "Training run                   : false"
    )
    print(
        "Images read                    : false"
    )
    print(
        "Report text read               : false"
    )
    print(
        "Model inference run            : false"
    )
    print(
        "Test performance used          : false"
    )
    print(
        "Test support used for training : false"
    )
    print(
        "Test support used for selection: false"
    )
    print(
        "Test support used for thresholds: false"
    )
    print(
        "Preflight summary               : "
        f"{PREFLIGHT_SUMMARY}"
    )
    print(
        "Decision                        : "
        "PASSED_AWAITING_CANONICAL_"
        "17_ACTIVE_POLICY_BUILD"
    )
    print("=" * 124)


# =============================================================================
# Canonical release build
# =============================================================================

def build_canonical_release(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Canonical policy release already "
            f"exists: {RELEASE_ROOT}"
        )

    if CURRENT_POINTER.exists():
        raise RuntimeError(
            "Canonical policy pointer already "
            f"exists: {CURRENT_POINTER}"
        )

    RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=(
                ".training_policy_17_active_"
                "v1_build_"
            ),
            dir=str(
                RELEASES_ROOT
            ),
        )
    )

    try:
        policy_csv = (
            temporary_root
            / POLICY_CSV_RELATIVE
        )

        policy_json = (
            temporary_root
            / POLICY_JSON_RELATIVE
        )

        pu_scenarios = (
            temporary_root
            / PU_SCENARIOS_RELATIVE
        )

        eligibility = (
            temporary_root
            / ELIGIBILITY_RELATIVE
        )

        checkpoint_protocol = (
            temporary_root
            / CHECKPOINT_PROTOCOL_RELATIVE
        )

        release_summary = (
            temporary_root
            / RELEASE_SUMMARY_RELATIVE
        )

        lock_manifest = (
            temporary_root
            / LOCK_MANIFEST_RELATIVE
        )

        script_copy = (
            temporary_root
            / SCRIPT_RELATIVE
        )

        policy_rows = state[
            "derived"
        ][
            "policy_rows"
        ]

        eligibility_rows = state[
            "derived"
        ][
            "eligibility_rows"
        ]

        pu_rows = state[
            "derived"
        ][
            "pu_rows"
        ]

        atomic_write_csv(
            policy_csv,
            policy_rows,
            list(
                policy_rows[
                    0
                ].keys()
            ),
        )

        atomic_write_json(
            policy_json,
            state[
                "derived"
            ][
                "policy_json"
            ],
        )

        atomic_write_csv(
            pu_scenarios,
            pu_rows,
            list(
                pu_rows[
                    0
                ].keys()
            ),
        )

        atomic_write_csv(
            eligibility,
            eligibility_rows,
            list(
                eligibility_rows[
                    0
                ].keys()
            ),
        )

        atomic_write_json(
            checkpoint_protocol,
            state[
                "derived"
            ][
                "checkpoint_protocol"
            ],
        )

        script_copy.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            Path(
                __file__
            ),
            script_copy,
        )

        dependency_root = (
            temporary_root
            / AUDIT_DEPENDENCY_ROOT_RELATIVE
        )

        dependency_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        for source in [
            AUDIT_SCHEMA_SUPPORT,
            AUDIT_SUPERVISION_SUPPORT,
            AUDIT_PARTITION,
            AUDIT_SUMMARY,
            AUDIT_CHECKSUMS,
        ]:
            shutil.copy2(
                source,
                dependency_root
                / source.name,
            )

        summary = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": (
                "CANONICAL"
            ),
            "release_role": (
                "Shared 17-active target/loss/"
                "validation policy for corrected "
                "2.5D and native 3D models"
            ),
            "counts": (
                state[
                    "summary"
                ][
                    "counts"
                ]
            ),
            "target_sets": (
                state[
                    "summary"
                ][
                    "target_sets"
                ]
            ),
            "mosaic_attenuation": (
                state[
                    "summary"
                ][
                    "mosaic_attenuation"
                ]
            ),
            "checkpoint_selection": (
                state[
                    "derived"
                ][
                    "checkpoint_protocol"
                ]
            ),
            "source_hashes": (
                state[
                    "summary"
                ][
                    "source_hashes"
                ]
            ),
            "outputs": {
                "policy_csv": (
                    POLICY_CSV_RELATIVE.as_posix()
                ),
                "policy_json": (
                    POLICY_JSON_RELATIVE.as_posix()
                ),
                "pu_prior_scenarios": (
                    PU_SCENARIOS_RELATIVE.as_posix()
                ),
                "validation_eligibility": (
                    ELIGIBILITY_RELATIVE.as_posix()
                ),
                "checkpoint_protocol": (
                    CHECKPOINT_PROTOCOL_RELATIVE.as_posix()
                ),
            },
            "compliance": {
                "all_17_outputs_receive_direct_"
                "gradient": True,
                "disabled_active_outputs": 0,
                "test_performance_used_for_policy": (
                    False
                ),
                "test_support_used_for_training": (
                    False
                ),
                "test_support_used_for_checkpoint_"
                "selection": False,
                "test_support_used_for_thresholds": (
                    False
                ),
                "training_run": False,
                "image_data_read": False,
                "report_text_read": False,
                "model_inference_run": False,
                "existing_artifacts_modified": (
                    False
                ),
            },
            "next_action": (
                "BUILD_CORRECTED_2P5D_"
                "PAIRED_TRAINING_PROTOCOL"
            ),
        }

        atomic_write_json(
            release_summary,
            summary,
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
                    != lock_manifest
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
                "sha256": sha256_file(
                    path
                ),
            }
            for path in files_to_lock
        ]

        lock = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": (
                "CANONICAL_POLICY_LOCKED"
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "file_count": len(
                lock_rows
            ),
            "files": lock_rows,
            "schema_labels": 19,
            "active_model_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_active_targets": 0,
            "pu_prior_scenario_rows": 21,
            "checkpoint_metric_targets": (
                state[
                    "derived"
                ][
                    "checkpoint_targets"
                ]
            ),
            "test_performance_used_for_policy": (
                False
            ),
            "training_run": False,
            "image_data_read": False,
            "report_text_read": False,
            "model_inference_run": False,
        }

        atomic_write_json(
            lock_manifest,
            lock,
        )

        lock_sha256 = sha256_file(
            lock_manifest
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
            "policy_csv": str(
                RELEASE_ROOT
                / POLICY_CSV_RELATIVE
            ),
            "policy_json": str(
                RELEASE_ROOT
                / POLICY_JSON_RELATIVE
            ),
            "pu_prior_scenarios": str(
                RELEASE_ROOT
                / PU_SCENARIOS_RELATIVE
            ),
            "validation_eligibility": str(
                RELEASE_ROOT
                / ELIGIBILITY_RELATIVE
            ),
            "checkpoint_protocol": str(
                RELEASE_ROOT
                / CHECKPOINT_PROTOCOL_RELATIVE
            ),
            "release_summary": str(
                RELEASE_ROOT
                / RELEASE_SUMMARY_RELATIVE
            ),
            "lock_manifest": str(
                RELEASE_ROOT
                / LOCK_MANIFEST_RELATIVE
            ),
            "lock_manifest_sha256": (
                lock_sha256
            ),
            "schema_labels": 19,
            "active_model_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_active_targets": 0,
            "checkpoint_metric_targets": (
                state[
                    "derived"
                ][
                    "checkpoint_targets"
                ]
            ),
            "test_performance_used_for_policy": (
                False
            ),
            "next_action": (
                "BUILD_CORRECTED_2P5D_"
                "PAIRED_TRAINING_PROTOCOL"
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
            "lock_sha256": lock_sha256,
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
    print("=" * 124)
    print(
        " Phase 4 — Canonical 17-Active "
        "Training Policy Lock Summary v1"
    )
    print("=" * 124)
    print(
        "Status                         : "
        "CANONICAL"
    )
    print(
        "Schema labels                  : 19"
    )
    print(
        "Active model outputs           : 17"
    )
    print(
        "Excluded schema labels         : 2"
    )
    print(
        "Masked BCE targets             : 10"
    )
    print(
        "nnPU targets                   : 7"
    )
    print(
        "Disabled active targets        : 0"
    )
    print(
        "PU prior scenario rows         : 21"
    )
    print(
        "Checkpoint metric targets      : 4"
    )
    print(
        "Locked files                   : "
        f"{result['locked_files']}"
    )
    print(
        "LOCK_MANIFEST SHA256           : "
        f"{result['lock_sha256']}"
    )
    print(
        "Training run                   : false"
    )
    print(
        "Images read                    : false"
    )
    print(
        "Report text read               : false"
    )
    print(
        "Test performance used          : false"
    )
    print(
        "Release                        : "
        f"{RELEASE_ROOT}"
    )
    print(
        "Pointer                        : "
        f"{CURRENT_POINTER}"
    )
    print(
        "Next action                     : "
        "BUILD_CORRECTED_2P5D_"
        "PAIRED_TRAINING_PROTOCOL"
    )
    print("=" * 124)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Validate and derive the policy "
            "without creating the canonical "
            "release."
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
