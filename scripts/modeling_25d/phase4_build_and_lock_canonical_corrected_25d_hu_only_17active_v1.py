#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Build and lock the canonical corrected 2.5D HU-only 17-active model v1.

--preflight-only
    Verifies the canonical 17-active policy and corrected paired-training
    protocol, the corrected production trainer and smoke, both completed arms,
    the paired ablation decision, the selected Arm-A checkpoint payload, all
    locked hashes, and the absence of Test use. It writes only audit metadata.

--build
    Repeats the complete preflight and creates an immutable-style canonical
    release for the selected HU-only model. No training, image loading, report
    reading, Test inference, Test-label reading, or threshold search is run.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import stat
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

BUILDER_PATH = (
    ROOT
    / "scripts"
    / "phase4_build_and_lock_canonical_corrected_25d_hu_only_17active_v1.py"
)

POLICY_RELEASE = (
    ROOT
    / "01_training_policy"
    / "releases"
    / "training_policy_17_active_v1_canonical"
)

POLICY_POINTER = (
    ROOT
    / "01_training_policy"
    / "releases"
    / "CURRENT_CANONICAL_17_ACTIVE_TRAINING_POLICY.json"
)

POLICY_LOCK_MANIFEST = (
    POLICY_RELEASE
    / "LOCK_MANIFEST.json"
)

PROTOCOL_RELEASE = (
    ROOT
    / "02_protocols"
    / "releases"
    / "corrected_25d_paired_training_protocol_v1_canonical"
)

PROTOCOL_POINTER = (
    ROOT
    / "02_protocols"
    / "releases"
    / "CURRENT_CANONICAL_CORRECTED_25D_PAIRED_TRAINING_PROTOCOL.json"
)

PROTOCOL_LOCK_MANIFEST = (
    PROTOCOL_RELEASE
    / "LOCK_MANIFEST.json"
)

PROTOCOL_JSON = (
    PROTOCOL_RELEASE
    / "protocol"
    / "corrected_25d_paired_training_protocol_v1.json"
)

CHECKPOINT_CONTRACT = (
    PROTOCOL_RELEASE
    / "protocol"
    / "corrected_25d_checkpoint_selection_contract_v1.json"
)

PROMOTION_RULE = (
    PROTOCOL_RELEASE
    / "protocol"
    / "corrected_25d_ablation_promotion_rule_v1.json"
)

CASE_ORDER_SCHEDULE = (
    PROTOCOL_RELEASE
    / "schedules"
    / "paired_epoch_case_order_v1.csv"
)

WINDOW_SCHEDULE = (
    PROTOCOL_RELEASE
    / "schedules"
    / "paired_epoch_window_schedule_v1.csv"
)

TRAINER_PATH = (
    ROOT
    / "05_trainers"
    / "phase4_train_corrected_paired_end_to_end_17active_v1.py"
)

TRAINER_BUILDER_PREFLIGHT_SUMMARY = (
    ROOT
    / "04_tests"
    / "corrected_25d_production_trainer_builder_preflight_v1"
    / "corrected_25d_production_trainer_builder_preflight_summary_v1.json"
)

TRAINER_BUILD_SUMMARY = (
    ROOT
    / "04_tests"
    / "corrected_25d_production_trainer_build_v1"
    / "corrected_25d_production_trainer_build_summary_v1.json"
)

SMOKE_SUMMARY = (
    ROOT
    / "04_tests"
    / "corrected_paired_production_trainer_smoke_v1"
    / "corrected_paired_production_trainer_smoke_summary_v1.json"
)

RUN_ROOT = (
    ROOT
    / "06_runs"
    / "corrected_paired_hu_vs_humask_ablation_v1"
)

ARM_A_ROOT = (
    RUN_ROOT
    / "arm_A_hu_only"
)

ARM_B_ROOT = (
    RUN_ROOT
    / "arm_B_hu_plus_mask"
)

ARM_A_BEST = (
    ARM_A_ROOT
    / "checkpoints"
    / "best_checkpoint.pt"
)

ARM_A_LAST = (
    ARM_A_ROOT
    / "checkpoints"
    / "last_checkpoint.pt"
)

ARM_A_SUMMARY = (
    ARM_A_ROOT
    / "training_summary.json"
)

ARM_A_HISTORY = (
    ARM_A_ROOT
    / "metrics"
    / "epoch_history.csv"
)

ARM_B_BEST = (
    ARM_B_ROOT
    / "checkpoints"
    / "best_checkpoint.pt"
)

ARM_B_LAST = (
    ARM_B_ROOT
    / "checkpoints"
    / "last_checkpoint.pt"
)

ARM_B_SUMMARY = (
    ARM_B_ROOT
    / "training_summary.json"
)

ARM_B_HISTORY = (
    ARM_B_ROOT
    / "metrics"
    / "epoch_history.csv"
)

SHARED_INITIALIZATION = (
    RUN_ROOT
    / "shared_initialization"
    / "paired_initial_state.pt"
)

SHARED_INITIALIZATION_METADATA = (
    RUN_ROOT
    / "shared_initialization"
    / "paired_initial_state_metadata.json"
)

DECISION_PATH = (
    RUN_ROOT
    / "comparison"
    / "mask_promotion_decision.json"
)

PREFLIGHT_ROOT = (
    ROOT
    / "04_tests"
    / "corrected_25d_hu_only_canonical_lock_preflight_v1"
)

PREFLIGHT_SUMMARY = (
    PREFLIGHT_ROOT
    / "corrected_25d_hu_only_canonical_lock_preflight_summary_v1.json"
)

PREFLIGHT_HASHES = (
    PREFLIGHT_ROOT
    / "corrected_25d_hu_only_canonical_lock_preflight_sha256_v1.csv"
)

RELEASES_ROOT = (
    ROOT
    / "07_releases"
)

RELEASE_ROOT = (
    RELEASES_ROOT
    / "corrected_25d_hu_only_17active_v1_canonical"
)

CURRENT_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_CORRECTED_25D_HU_ONLY_17ACTIVE.json"
)

LOCK_MANIFEST = (
    RELEASE_ROOT
    / "LOCK_MANIFEST.json"
)

MODEL_CARD = (
    RELEASE_ROOT
    / "CANONICAL_MODEL_CARD.json"
)

README_PATH = (
    RELEASE_ROOT
    / "README.txt"
)

TEST_EVALUATION_ROOT = (
    ROOT
    / "08_test_evaluation"
)


# =============================================================================
# Locked scientific constants
# =============================================================================

VERSION = (
    "phase4_corrected_25d_hu_only_17active_v1_canonical"
)

EXPECTED_POLICY_LOCK_SHA256 = (
    "c043aba221024935e4a5a870ad08ce0c"
    "b93cc319c70f1c7b7487e02e15719a4d"
)

EXPECTED_PROTOCOL_LOCK_SHA256 = (
    "5b7d9714177a484d6fd49ebae89cc601"
    "7edfcb0194c2ca5af0c5e0dfcce3c1b9"
)

EXPECTED_TRAINER_SHA256 = (
    "c14c1fa972f7e6e911fd568073254af5"
    "20c028be310ce141e063b2782905a465"
)

EXPECTED_ARM_A_BEST_SHA256 = (
    "9073421a481e1af5d32ec6fcb3589ddb"
    "50f6605505c0340c2430fc141d23f56d"
)

EXPECTED_ARM_A_LAST_SHA256 = (
    "76e077ace6aa31f1f1602581d8ba8c1c"
    "1e0153f97c4faf59cffd5c7b16eafd77"
)

EXPECTED_ARM_B_BEST_SHA256 = (
    "c8e0a4561925b60dd9c7ccc9166ddbc"
    "10b47a7aa9506ef10b2bc19088b3194b1"
)

EXPECTED_ARM_B_LAST_SHA256 = (
    "e0cb53d4bc5910090eaab2491a92d787"
    "42ab730191de30a49b07c12d9c855154"
)

EXPECTED_POLICY_LOCKED_FILES = 12
EXPECTED_PROTOCOL_LOCKED_FILES = 23
EXPECTED_EPOCHS = 12
EXPECTED_SELECTED_EPOCH = 11
EXPECTED_TRAIN_CASES = 1393
EXPECTED_VALIDATION_CASES = 298
EXPECTED_TEST_CASES_USED = 0
MINIMUM_FREE_DISK_GIB = 5.0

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

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]

EXPECTED_VALUES = {
    "arm_A_macro_bacc_4": 0.8638574319625008,
    "arm_A_primary_mean_bacc": 0.8858008115526912,
    "arm_A_macro_auroc_4": 0.9115608511635729,
    "arm_B_macro_bacc_4": 0.8643676231835747,
    "arm_B_primary_mean_bacc": 0.8811761546723953,
    "arm_B_macro_auroc_4": 0.9118755515149033,
    "macro_delta_B_minus_A": 0.0005101912210739856,
    "ggo_delta_B_minus_A": -0.007787325456498406,
    "reticulation_delta_B_minus_A": -0.0014619883040936088,
}

EXPECTED_ARM_A_TARGET_VALUES = {
    "ground_glass_opacity": {
        "balanced_accuracy": 0.8929466523451486,
        "auroc": 0.9353144766678602,
        "threshold": 0.5302858352661133,
    },
    "reticulation_or_fibrosis": {
        "balanced_accuracy": 0.8786549707602339,
        "auroc": 0.9291576895455012,
        "threshold": 0.5581696033477783,
    },
    "parenchymal_abnormality": {
        "balanced_accuracy": 0.882637628554144,
        "auroc": 0.9305807622504537,
    },
    "bronchiectasis": {
        "balanced_accuracy": 0.8011904761904762,
        "auroc": 0.8511904761904762,
    },
}

REQUIRED_FILES = {
    "builder": BUILDER_PATH,
    "policy_pointer": POLICY_POINTER,
    "policy_lock_manifest": POLICY_LOCK_MANIFEST,
    "protocol_pointer": PROTOCOL_POINTER,
    "protocol_lock_manifest": PROTOCOL_LOCK_MANIFEST,
    "protocol_json": PROTOCOL_JSON,
    "checkpoint_contract": CHECKPOINT_CONTRACT,
    "promotion_rule": PROMOTION_RULE,
    "case_order_schedule": CASE_ORDER_SCHEDULE,
    "window_schedule": WINDOW_SCHEDULE,
    "trainer": TRAINER_PATH,
    "trainer_builder_preflight_summary": TRAINER_BUILDER_PREFLIGHT_SUMMARY,
    "trainer_build_summary": TRAINER_BUILD_SUMMARY,
    "smoke_summary": SMOKE_SUMMARY,
    "arm_A_best_checkpoint": ARM_A_BEST,
    "arm_A_last_checkpoint": ARM_A_LAST,
    "arm_A_training_summary": ARM_A_SUMMARY,
    "arm_A_epoch_history": ARM_A_HISTORY,
    "arm_B_best_checkpoint": ARM_B_BEST,
    "arm_B_last_checkpoint": ARM_B_LAST,
    "arm_B_training_summary": ARM_B_SUMMARY,
    "arm_B_epoch_history": ARM_B_HISTORY,
    "shared_initialization": SHARED_INITIALIZATION,
    "shared_initialization_metadata": SHARED_INITIALIZATION_METADATA,
    "ablation_decision": DECISION_PATH,
}


# =============================================================================
# Utilities
# =============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    with path.open("rb") as file_object:
        for chunk in iter(
            lambda: file_object.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise RuntimeError(
            f"JSON root is not an object: {path}"
        )

    return value


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        return list(csv.DictReader(file_object))


def atomic_write_json(path: Path, value: Any) -> None:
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
        json.dump(
            value,
            temporary_file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        temporary_file.write("\n")

    os.replace(temporary_path, path)


def atomic_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        writer = csv.DictWriter(
            temporary_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temporary_path, path)


def close_enough(
    actual: Any,
    expected: float,
    tolerance: float = 1e-9,
) -> bool:
    try:
        return math.isclose(
            float(actual),
            float(expected),
            rel_tol=0.0,
            abs_tol=tolerance,
        )
    except (TypeError, ValueError):
        return False


def load_torch(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        value = torch.load(
            path,
            map_location="cpu",
        )

    if not isinstance(value, dict):
        raise RuntimeError(
            f"Torch artifact is not a dictionary: {path}"
        )

    return value


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)

    shutil.copytree(
        source,
        destination,
        copy_function=shutil.copy2,
    )


def make_read_only(root: Path) -> None:
    for path in sorted(
        root.rglob("*"),
        reverse=True,
    ):
        if path.is_file():
            path.chmod(
                stat.S_IRUSR
                | stat.S_IRGRP
                | stat.S_IROTH
            )
        elif path.is_dir():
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


def build_file_manifest(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if path.name == "LOCK_MANIFEST.json":
            continue

        rows.append(
            {
                "relative_path": (
                    path.relative_to(root).as_posix()
                ),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )

    return rows


def verify_locked_release(
    release_root: Path,
    pointer_path: Path,
    lock_manifest_path: Path,
    expected_lock_sha256: str,
    expected_file_count: int,
    name: str,
) -> dict[str, Any]:
    if not release_root.is_dir():
        raise FileNotFoundError(release_root)

    pointer = read_json(pointer_path)
    lock = read_json(lock_manifest_path)

    if pointer.get("status") != "CANONICAL":
        raise RuntimeError(
            f"{name} pointer is not CANONICAL."
        )

    if Path(str(pointer.get("release_root"))) != release_root:
        raise RuntimeError(
            f"{name} pointer release root changed."
        )

    actual_lock_sha256 = sha256_file(
        lock_manifest_path
    )

    if actual_lock_sha256 != expected_lock_sha256:
        raise RuntimeError(
            f"{name} lock SHA256 changed: "
            f"{actual_lock_sha256} != {expected_lock_sha256}"
        )

    if pointer.get("lock_manifest_sha256") != actual_lock_sha256:
        raise RuntimeError(
            f"{name} pointer lock hash mismatch."
        )

    files = lock.get("files")

    if not isinstance(files, list):
        raise RuntimeError(
            f"{name} lock file list is invalid."
        )

    if int(lock.get("file_count", -1)) != expected_file_count:
        raise RuntimeError(
            f"{name} lock file count changed."
        )

    if len(files) != expected_file_count:
        raise RuntimeError(
            f"{name} lock row count changed."
        )

    for row in files:
        path = release_root / str(row["relative_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if int(path.stat().st_size) != int(row["bytes"]):
            raise RuntimeError(
                f"{name} locked byte count changed: {path}"
            )

        if sha256_file(path) != str(row["sha256"]):
            raise RuntimeError(
                f"{name} locked SHA256 changed: {path}"
            )

    return {
        "pointer": pointer,
        "lock": lock,
        "lock_sha256": actual_lock_sha256,
        "verified_files": len(files),
    }


def require_boolean(
    value: Any,
    expected: bool,
    label: str,
) -> None:
    if value is not expected:
        raise RuntimeError(
            f"Boolean contract changed for {label}: {value}"
        )


def require_exact_list(
    value: Any,
    expected: list[str],
    label: str,
) -> None:
    if value != expected:
        raise RuntimeError(
            f"List contract changed for {label}: {value}"
        )


def validate_history(
    path: Path,
    arm: str,
) -> list[dict[str, str]]:
    rows = read_csv_rows(path)

    if len(rows) != EXPECTED_EPOCHS:
        raise RuntimeError(
            f"Arm {arm} history row count changed: {len(rows)}"
        )

    epochs = [int(row["epoch"]) for row in rows]

    if epochs != list(range(1, EXPECTED_EPOCHS + 1)):
        raise RuntimeError(
            f"Arm {arm} epoch order changed."
        )

    if any(row.get("arm") != arm for row in rows):
        raise RuntimeError(
            f"Arm {arm} history contains another arm."
        )

    return rows


def validate_training_summary(
    path: Path,
    arm: str,
    expected_best_hash: str,
    expected_last_hash: str,
) -> dict[str, Any]:
    summary = read_json(path)

    if summary.get("status") != "COMPLETED_MAX_EPOCHS":
        raise RuntimeError(
            f"Arm {arm} did not complete maximum epochs."
        )

    if summary.get("arm") != arm:
        raise RuntimeError(
            f"Arm {arm} summary arm changed."
        )

    if int(summary.get("completed_epochs", -1)) != EXPECTED_EPOCHS:
        raise RuntimeError(
            f"Arm {arm} completed epoch count changed."
        )

    if int(summary.get("best_epoch", -1)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError(
            f"Arm {arm} best epoch changed."
        )

    require_exact_list(
        summary.get("checkpoint_targets"),
        CHECKPOINT_TARGETS,
        f"Arm {arm} checkpoint targets",
    )

    if summary.get("loss_modes") != {
        "masked_bce": 10,
        "nnpu": 7,
        "disabled": 0,
    }:
        raise RuntimeError(
            f"Arm {arm} loss modes changed."
        )

    require_boolean(
        summary.get("mosaic_attenuation_active_nnpu"),
        True,
        f"Arm {arm} Mosaic nnPU",
    )

    require_boolean(
        summary.get("all_17_heads_direct_gradient"),
        True,
        f"Arm {arm} 17-head gradient",
    )

    require_boolean(
        summary.get("test_used"),
        False,
        f"Arm {arm} Test use",
    )

    require_boolean(
        summary.get("report_text_used"),
        False,
        f"Arm {arm} report use",
    )

    best_path = Path(str(summary.get("best_checkpoint")))
    last_path = Path(str(summary.get("last_checkpoint")))

    if best_path != (
        ARM_A_BEST if arm == "A" else ARM_B_BEST
    ):
        raise RuntimeError(
            f"Arm {arm} best-checkpoint path changed."
        )

    if last_path != (
        ARM_A_LAST if arm == "A" else ARM_B_LAST
    ):
        raise RuntimeError(
            f"Arm {arm} last-checkpoint path changed."
        )

    if summary.get("best_checkpoint_sha256") != expected_best_hash:
        raise RuntimeError(
            f"Arm {arm} summary best hash changed."
        )

    if summary.get("last_checkpoint_sha256") != expected_last_hash:
        raise RuntimeError(
            f"Arm {arm} summary last hash changed."
        )

    if sha256_file(best_path) != expected_best_hash:
        raise RuntimeError(
            f"Arm {arm} actual best checkpoint hash changed."
        )

    if sha256_file(last_path) != expected_last_hash:
        raise RuntimeError(
            f"Arm {arm} actual last checkpoint hash changed."
        )

    metrics = summary.get("best_epoch_metrics")

    if not isinstance(metrics, dict):
        raise RuntimeError(
            f"Arm {arm} best metrics are missing."
        )

    if int(metrics.get("epoch", -1)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError(
            f"Arm {arm} best-metric epoch changed."
        )

    if metrics.get("arm") != arm:
        raise RuntimeError(
            f"Arm {arm} best-metric arm changed."
        )

    for target in CHECKPOINT_TARGETS:
        for suffix in [
            "bacc",
            "auroc",
            "threshold",
        ]:
            key = f"validation_{target}_{suffix}"

            if key not in metrics:
                raise RuntimeError(
                    f"Arm {arm} metric is missing: {key}"
                )

            value = float(metrics[key])

            if not math.isfinite(value):
                raise RuntimeError(
                    f"Arm {arm} metric is non-finite: {key}"
                )

            if suffix == "threshold" and not (0.0 <= value <= 1.0):
                raise RuntimeError(
                    f"Arm {arm} threshold is invalid: {key}"
                )

    return summary


def validate_smoke() -> dict[str, Any]:
    smoke = read_json(SMOKE_SUMMARY)

    if smoke.get("status") != "PASSED":
        raise RuntimeError(
            "Corrected production trainer smoke is not PASSED."
        )

    if int(smoke.get("effective_batch_cases", -1)) != 8:
        raise RuntimeError(
            "Smoke effective nnPU batch changed."
        )

    counts = (
        smoke.get("loss_activation", {})
        .get("counts")
    )

    if counts != {
        "masked_bce": 10,
        "nnpu": 7,
        "disabled": 0,
    }:
        raise RuntimeError(
            "Smoke loss activation counts changed."
        )

    changes = smoke.get(
        "all_17_head_parameter_changes"
    )

    if not isinstance(changes, dict):
        raise RuntimeError(
            "Smoke 17-head changes are missing."
        )

    for arm in ["arm_A", "arm_B"]:
        values = changes.get(arm)

        if not isinstance(values, dict):
            raise RuntimeError(
                f"Smoke head changes are missing for {arm}."
            )

        if list(values.keys()) != TARGET_ORDER:
            raise RuntimeError(
                f"Smoke target order changed for {arm}."
            )

        if len(values) != 17:
            raise RuntimeError(
                f"Smoke did not audit 17 heads for {arm}."
            )

        if not all(float(value) > 0.0 for value in values.values()):
            raise RuntimeError(
                f"Smoke found an unchanged active head for {arm}."
            )

    mosaic = smoke.get(
        "mosaic_attenuation_head_change"
    )

    if not isinstance(mosaic, dict):
        raise RuntimeError(
            "Smoke Mosaic-head changes are missing."
        )

    if not all(
        float(mosaic.get(arm, 0.0)) > 0.0
        for arm in ["arm_A", "arm_B"]
    ):
        raise RuntimeError(
            "Smoke Mosaic head did not change in both arms."
        )

    require_boolean(
        smoke.get("all_17_heads_direct_gradient"),
        True,
        "smoke 17-head gradient",
    )

    require_boolean(
        smoke.get("mosaic_attenuation_active_nnpu"),
        True,
        "smoke Mosaic nnPU",
    )

    require_boolean(
        smoke.get("test_used"),
        False,
        "smoke Test use",
    )

    require_boolean(
        smoke.get("report_text_used"),
        False,
        "smoke report use",
    )

    return smoke


def validate_decision(
    arm_a: dict[str, Any],
    arm_b: dict[str, Any],
) -> dict[str, Any]:
    decision = read_json(DECISION_PATH)

    if decision.get("status") != "PASSED":
        raise RuntimeError(
            "Corrected ablation decision is not PASSED."
        )

    if decision.get("decision") != "RETAIN_HU_ONLY":
        raise RuntimeError(
            "Corrected ablation did not retain HU-only."
        )

    require_exact_list(
        decision.get("checkpoint_targets"),
        CHECKPOINT_TARGETS,
        "ablation checkpoint targets",
    )

    require_boolean(
        decision.get("test_used"),
        False,
        "ablation Test use",
    )

    require_boolean(
        decision.get("report_text_used"),
        False,
        "ablation report use",
    )

    arm_a_decision = decision.get("arm_A_hu_only")
    arm_b_decision = decision.get("arm_B_hu_plus_mask")

    if not isinstance(arm_a_decision, dict):
        raise RuntimeError(
            "Arm-A decision payload is missing."
        )

    if not isinstance(arm_b_decision, dict):
        raise RuntimeError(
            "Arm-B decision payload is missing."
        )

    checks = [
        (
            arm_a_decision.get("best_epoch"),
            EXPECTED_SELECTED_EPOCH,
            0.0,
            "Arm-A decision epoch",
        ),
        (
            arm_a_decision.get("macro_balanced_accuracy_4"),
            EXPECTED_VALUES["arm_A_macro_bacc_4"],
            1e-12,
            "Arm-A decision macro BAcc",
        ),
        (
            arm_a_decision.get("primary_mean_balanced_accuracy"),
            EXPECTED_VALUES["arm_A_primary_mean_bacc"],
            1e-12,
            "Arm-A decision primary BAcc",
        ),
        (
            arm_a_decision.get("macro_auroc_4"),
            EXPECTED_VALUES["arm_A_macro_auroc_4"],
            1e-12,
            "Arm-A decision macro AUROC",
        ),
        (
            arm_b_decision.get("best_epoch"),
            EXPECTED_SELECTED_EPOCH,
            0.0,
            "Arm-B decision epoch",
        ),
        (
            arm_b_decision.get("macro_balanced_accuracy_4"),
            EXPECTED_VALUES["arm_B_macro_bacc_4"],
            1e-12,
            "Arm-B decision macro BAcc",
        ),
        (
            arm_b_decision.get("primary_mean_balanced_accuracy"),
            EXPECTED_VALUES["arm_B_primary_mean_bacc"],
            1e-12,
            "Arm-B decision primary BAcc",
        ),
        (
            arm_b_decision.get("macro_auroc_4"),
            EXPECTED_VALUES["arm_B_macro_auroc_4"],
            1e-12,
            "Arm-B decision macro AUROC",
        ),
    ]

    for actual, expected, tolerance, label in checks:
        if not close_enough(actual, expected, tolerance):
            raise RuntimeError(
                f"{label} changed: {actual} != {expected}"
            )

    deltas = decision.get("paired_deltas_B_minus_A")

    if not isinstance(deltas, dict):
        raise RuntimeError(
            "Corrected ablation deltas are missing."
        )

    delta_checks = {
        "macro_balanced_accuracy_4": (
            EXPECTED_VALUES["macro_delta_B_minus_A"]
        ),
        "ground_glass_opacity": (
            EXPECTED_VALUES["ggo_delta_B_minus_A"]
        ),
        "reticulation_or_fibrosis": (
            EXPECTED_VALUES["reticulation_delta_B_minus_A"]
        ),
    }

    for key, expected in delta_checks.items():
        if not close_enough(
            deltas.get(key),
            expected,
            1e-12,
        ):
            raise RuntimeError(
                f"Ablation delta changed for {key}."
            )

    conditions = decision.get("conditions")

    if not isinstance(conditions, dict):
        raise RuntimeError(
            "Corrected ablation conditions are missing."
        )

    require_boolean(
        conditions.get("macro_condition"),
        False,
        "ablation macro condition",
    )

    safety = conditions.get("primary_safety")

    if safety != {
        "ground_glass_opacity": True,
        "reticulation_or_fibrosis": True,
    }:
        raise RuntimeError(
            "Corrected ablation primary safety changed."
        )

    if Path(str(arm_a_decision.get("best_checkpoint"))) != ARM_A_BEST:
        raise RuntimeError(
            "Arm-A decision checkpoint path changed."
        )

    if Path(str(arm_b_decision.get("best_checkpoint"))) != ARM_B_BEST:
        raise RuntimeError(
            "Arm-B decision checkpoint path changed."
        )

    if not close_enough(
        arm_a.get("best_validation_macro_balanced_accuracy_4"),
        EXPECTED_VALUES["arm_A_macro_bacc_4"],
        1e-12,
    ):
        raise RuntimeError(
            "Arm-A training summary macro BAcc changed."
        )

    if not close_enough(
        arm_b.get("best_validation_macro_balanced_accuracy_4"),
        EXPECTED_VALUES["arm_B_macro_bacc_4"],
        1e-12,
    ):
        raise RuntimeError(
            "Arm-B training summary macro BAcc changed."
        )

    return decision


def validate_selected_checkpoint(
    arm_a_summary: dict[str, Any],
) -> dict[str, Any]:
    checkpoint = load_torch(ARM_A_BEST)

    if checkpoint.get("arm") != "A":
        raise RuntimeError(
            "Selected checkpoint is not Arm A."
        )

    if int(checkpoint.get("epoch", -1)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError(
            "Selected checkpoint payload epoch changed."
        )

    if int(checkpoint.get("best_epoch", -1)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError(
            "Selected checkpoint best epoch changed."
        )

    if not close_enough(
        checkpoint.get("best_score"),
        EXPECTED_VALUES["arm_A_macro_bacc_4"],
        1e-12,
    ):
        raise RuntimeError(
            "Selected checkpoint best score changed."
        )

    selection = checkpoint.get("best_selection")

    if not isinstance(selection, dict):
        raise RuntimeError(
            "Selected checkpoint best-selection metadata is missing."
        )

    selection_checks = {
        "epoch": float(EXPECTED_SELECTED_EPOCH),
        "macro_balanced_accuracy": (
            EXPECTED_VALUES["arm_A_macro_bacc_4"]
        ),
        "primary_mean_balanced_accuracy": (
            EXPECTED_VALUES["arm_A_primary_mean_bacc"]
        ),
        "macro_auroc": (
            EXPECTED_VALUES["arm_A_macro_auroc_4"]
        ),
    }

    for key, expected in selection_checks.items():
        tolerance = 0.0 if key == "epoch" else 1e-12

        if not close_enough(
            selection.get(key),
            expected,
            tolerance,
        ):
            raise RuntimeError(
                f"Selected checkpoint selection changed for {key}."
            )

    require_exact_list(
        checkpoint.get("checkpoint_targets"),
        CHECKPOINT_TARGETS,
        "selected checkpoint targets",
    )

    require_boolean(
        checkpoint.get("all_17_heads_direct_gradient"),
        True,
        "selected checkpoint 17-head gradient",
    )

    require_boolean(
        checkpoint.get("mosaic_attenuation_active_nnpu"),
        True,
        "selected checkpoint Mosaic nnPU",
    )

    require_boolean(
        checkpoint.get("test_used"),
        False,
        "selected checkpoint Test use",
    )

    require_boolean(
        checkpoint.get("report_text_used"),
        False,
        "selected checkpoint report use",
    )

    if not isinstance(
        checkpoint.get("model_state_dict"),
        dict,
    ):
        raise RuntimeError(
            "Selected checkpoint model state is missing."
        )

    if not isinstance(
        checkpoint.get("optimizer_state_dict"),
        dict,
    ):
        raise RuntimeError(
            "Selected checkpoint optimizer state is missing."
        )

    if not isinstance(
        checkpoint.get("scheduler_state_dict"),
        dict,
    ):
        raise RuntimeError(
            "Selected checkpoint scheduler state is missing."
        )

    if not close_enough(
        arm_a_summary.get("best_validation_macro_balanced_accuracy_4"),
        checkpoint.get("best_score"),
        1e-12,
    ):
        raise RuntimeError(
            "Selected checkpoint and Arm-A summary disagree."
        )

    return checkpoint


def validate_expected_arm_a_metrics(
    summary: dict[str, Any],
) -> dict[str, dict[str, float]]:
    metrics = summary["best_epoch_metrics"]
    selected: dict[str, dict[str, float]] = {}

    for target in CHECKPOINT_TARGETS:
        entry = {
            "balanced_accuracy": float(
                metrics[f"validation_{target}_bacc"]
            ),
            "auroc": float(
                metrics[f"validation_{target}_auroc"]
            ),
            "threshold": float(
                metrics[f"validation_{target}_threshold"]
            ),
        }

        selected[target] = entry

        expected = EXPECTED_ARM_A_TARGET_VALUES[target]

        for key, expected_value in expected.items():
            if not close_enough(
                entry[key],
                expected_value,
                1e-12,
            ):
                raise RuntimeError(
                    f"Arm-A {target} {key} changed."
                )

    macro = sum(
        selected[target]["balanced_accuracy"]
        for target in CHECKPOINT_TARGETS
    ) / len(CHECKPOINT_TARGETS)

    if not close_enough(
        macro,
        EXPECTED_VALUES["arm_A_macro_bacc_4"],
        1e-12,
    ):
        raise RuntimeError(
            "Arm-A four-target macro BAcc is inconsistent."
        )

    return selected


def gather_preflight_state() -> dict[str, Any]:
    missing = [
        f"{key}: {path}"
        for key, path in REQUIRED_FILES.items()
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            "Required canonical-lock artifacts are missing:\n"
            + "\n".join(missing)
        )

    if RELEASE_ROOT.exists():
        raise RuntimeError(
            f"Canonical release already exists: {RELEASE_ROOT}"
        )

    if CURRENT_POINTER.exists():
        raise RuntimeError(
            f"Canonical pointer already exists: {CURRENT_POINTER}"
        )

    if TEST_EVALUATION_ROOT.exists():
        test_files = [
            path
            for path in TEST_EVALUATION_ROOT.rglob("*")
            if path.is_file()
        ]

        if test_files:
            raise RuntimeError(
                "Corrected 2.5D Test-evaluation artifacts already exist; "
                "canonical model lock must precede corrected Test inference."
            )

    policy = verify_locked_release(
        release_root=POLICY_RELEASE,
        pointer_path=POLICY_POINTER,
        lock_manifest_path=POLICY_LOCK_MANIFEST,
        expected_lock_sha256=EXPECTED_POLICY_LOCK_SHA256,
        expected_file_count=EXPECTED_POLICY_LOCKED_FILES,
        name="Canonical 17-active policy",
    )

    protocol = verify_locked_release(
        release_root=PROTOCOL_RELEASE,
        pointer_path=PROTOCOL_POINTER,
        lock_manifest_path=PROTOCOL_LOCK_MANIFEST,
        expected_lock_sha256=EXPECTED_PROTOCOL_LOCK_SHA256,
        expected_file_count=EXPECTED_PROTOCOL_LOCKED_FILES,
        name="Canonical corrected 2.5D protocol",
    )

    if sha256_file(TRAINER_PATH) != EXPECTED_TRAINER_SHA256:
        raise RuntimeError(
            "Corrected production trainer SHA256 changed."
        )

    if sha256_file(ARM_A_BEST) != EXPECTED_ARM_A_BEST_SHA256:
        raise RuntimeError(
            "Arm-A best checkpoint SHA256 changed."
        )

    if sha256_file(ARM_A_LAST) != EXPECTED_ARM_A_LAST_SHA256:
        raise RuntimeError(
            "Arm-A last checkpoint SHA256 changed."
        )

    if sha256_file(ARM_B_BEST) != EXPECTED_ARM_B_BEST_SHA256:
        raise RuntimeError(
            "Arm-B best checkpoint SHA256 changed."
        )

    if sha256_file(ARM_B_LAST) != EXPECTED_ARM_B_LAST_SHA256:
        raise RuntimeError(
            "Arm-B last checkpoint SHA256 changed."
        )

    trainer_preflight = read_json(
        TRAINER_BUILDER_PREFLIGHT_SUMMARY
    )

    if trainer_preflight.get("status") != (
        "PASSED_AWAITING_CORRECTED_25D_PRODUCTION_TRAINER_BUILD"
    ):
        raise RuntimeError(
            "Corrected trainer-builder preflight status changed."
        )

    trainer_build = read_json(TRAINER_BUILD_SUMMARY)

    if trainer_build.get("status") != (
        "BUILT_AWAITING_CORRECTED_PRODUCTION_TRAINER_PREFLIGHT"
    ):
        raise RuntimeError(
            "Corrected trainer build status changed."
        )

    if trainer_build.get("trainer_sha256") != EXPECTED_TRAINER_SHA256:
        raise RuntimeError(
            "Corrected trainer build summary hash changed."
        )

    smoke = validate_smoke()

    arm_a = validate_training_summary(
        ARM_A_SUMMARY,
        "A",
        EXPECTED_ARM_A_BEST_SHA256,
        EXPECTED_ARM_A_LAST_SHA256,
    )

    arm_b = validate_training_summary(
        ARM_B_SUMMARY,
        "B",
        EXPECTED_ARM_B_BEST_SHA256,
        EXPECTED_ARM_B_LAST_SHA256,
    )

    validate_history(ARM_A_HISTORY, "A")
    validate_history(ARM_B_HISTORY, "B")

    decision = validate_decision(arm_a, arm_b)
    selected_checkpoint = validate_selected_checkpoint(arm_a)
    selected_metrics = validate_expected_arm_a_metrics(arm_a)

    protocol_document = read_json(PROTOCOL_JSON)
    checkpoint_contract = read_json(CHECKPOINT_CONTRACT)
    promotion_rule = read_json(PROMOTION_RULE)

    if protocol_document.get("status") != (
        "CANONICAL_PROTOCOL_CONTENT_VALIDATED"
    ):
        raise RuntimeError(
            "Corrected protocol content status changed."
        )

    if protocol_document.get("data", {}).get("train_cases") != (
        EXPECTED_TRAIN_CASES
    ):
        raise RuntimeError(
            "Corrected protocol Train count changed."
        )

    if protocol_document.get("data", {}).get("validation_cases") != (
        EXPECTED_VALIDATION_CASES
    ):
        raise RuntimeError(
            "Corrected protocol Validation count changed."
        )

    if protocol_document.get("data", {}).get("test_cases") != (
        EXPECTED_TEST_CASES_USED
    ):
        raise RuntimeError(
            "Corrected protocol Test count changed."
        )

    architecture = protocol_document.get("architecture", {})

    if architecture.get("independent_output_heads") != 17:
        raise RuntimeError(
            "Corrected protocol output count changed."
        )

    if architecture.get("fully_trainable_backbone") is not True:
        raise RuntimeError(
            "Corrected protocol backbone trainability changed."
        )

    require_exact_list(
        checkpoint_contract.get("main_metric", {}).get("eligible_targets"),
        CHECKPOINT_TARGETS,
        "checkpoint-contract eligible targets",
    )

    if checkpoint_contract.get(
        "primary_targets_are_the_sole_metric"
    ) is not False:
        raise RuntimeError(
            "Checkpoint metric reverted to primary-only."
        )

    if promotion_rule.get("selection_scope") != "validation_only":
        raise RuntimeError(
            "Ablation promotion scope changed."
        )

    require_boolean(
        promotion_rule.get("test_performance_used"),
        False,
        "promotion-rule Test performance",
    )

    require_boolean(
        promotion_rule.get("report_text_used"),
        False,
        "promotion-rule report use",
    )

    free_disk_gib = (
        shutil.disk_usage(ROOT).free
        / (1024 ** 3)
    )

    if free_disk_gib < MINIMUM_FREE_DISK_GIB:
        raise RuntimeError(
            f"Insufficient free disk: {free_disk_gib:.3f} GiB"
        )

    source_hashes = {
        key: sha256_file(path)
        for key, path in REQUIRED_FILES.items()
    }

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED_AWAITING_CANONICAL_CORRECTED_25D_HU_ONLY_LOCK_BUILD"
        ),
        "selected_model": {
            "arm": "A",
            "name": "HU-only",
            "input_channels": 3,
            "backbone": "torchvision EfficientNet-B3",
            "backbone_fully_trainable": True,
            "aggregation": "Gated Attention-MIL",
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_targets": 0,
            "mosaic_attenuation_active_nnpu": True,
            "selected_epoch": EXPECTED_SELECTED_EPOCH,
            "checkpoint": str(ARM_A_BEST),
            "checkpoint_sha256": EXPECTED_ARM_A_BEST_SHA256,
        },
        "validation_selection": {
            "checkpoint_targets": CHECKPOINT_TARGETS,
            "main_metric": (
                "unweighted_macro_balanced_accuracy_over_4_targets"
            ),
            "macro_balanced_accuracy_4": (
                EXPECTED_VALUES["arm_A_macro_bacc_4"]
            ),
            "primary_mean_balanced_accuracy": (
                EXPECTED_VALUES["arm_A_primary_mean_bacc"]
            ),
            "macro_auroc_4": (
                EXPECTED_VALUES["arm_A_macro_auroc_4"]
            ),
            "target_metrics": selected_metrics,
        },
        "ablation": {
            "decision": "RETAIN_HU_ONLY",
            "arm_A_macro_balanced_accuracy_4": (
                EXPECTED_VALUES["arm_A_macro_bacc_4"]
            ),
            "arm_B_macro_balanced_accuracy_4": (
                EXPECTED_VALUES["arm_B_macro_bacc_4"]
            ),
            "macro_delta_B_minus_A": (
                EXPECTED_VALUES["macro_delta_B_minus_A"]
            ),
            "macro_condition": False,
            "primary_safety": {
                "ground_glass_opacity": True,
                "reticulation_or_fibrosis": True,
            },
        },
        "canonical_dependencies": {
            "policy_lock_sha256": policy["lock_sha256"],
            "policy_locked_files": policy["verified_files"],
            "protocol_lock_sha256": protocol["lock_sha256"],
            "protocol_locked_files": protocol["verified_files"],
            "trainer_sha256": EXPECTED_TRAINER_SHA256,
            "smoke_status": smoke["status"],
        },
        "data_scope": {
            "train_cases": EXPECTED_TRAIN_CASES,
            "validation_cases": EXPECTED_VALIDATION_CASES,
            "test_cases_used": 0,
        },
        "source_hashes": source_hashes,
        "free_disk_gib": free_disk_gib,
        "release_exists": False,
        "pointer_exists": False,
        "training_run": False,
        "images_read": False,
        "report_text_read": False,
        "case_level_test_labels_read": False,
        "test_inference_run": False,
        "test_performance_used": False,
        "threshold_search_on_test": False,
        "model_parameters_changed": False,
        "existing_artifacts_modified": False,
        "next_action": (
            "BUILD_CANONICAL_CORRECTED_25D_HU_ONLY_LOCK"
        ),
    }

    return {
        "summary": summary,
        "policy": policy,
        "protocol": protocol,
        "trainer_preflight": trainer_preflight,
        "trainer_build": trainer_build,
        "smoke": smoke,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "decision": decision,
        "selected_checkpoint": selected_checkpoint,
        "selected_metrics": selected_metrics,
        "protocol_document": protocol_document,
        "checkpoint_contract": checkpoint_contract,
        "promotion_rule": promotion_rule,
    }


def persist_preflight(state: dict[str, Any]) -> None:
    summary = state["summary"]

    if PREFLIGHT_ROOT.exists():
        if not PREFLIGHT_SUMMARY.is_file():
            raise RuntimeError(
                f"Incomplete preflight output exists: {PREFLIGHT_ROOT}"
            )

        existing = read_json(PREFLIGHT_SUMMARY)

        if existing.get("status") != summary["status"]:
            raise RuntimeError(
                "Existing canonical-lock preflight is not PASSED."
            )

        if existing.get("source_hashes") != summary["source_hashes"]:
            raise RuntimeError(
                "Existing canonical-lock preflight uses different sources."
            )

        print(
            "Existing matching PASSED corrected 2.5D HU-only "
            f"canonical-lock preflight reused: {PREFLIGHT_SUMMARY}"
        )
        return

    scripts_root = PREFLIGHT_ROOT / "scripts"
    scripts_root.mkdir(parents=True, exist_ok=False)

    copy_file(
        BUILDER_PATH,
        scripts_root / BUILDER_PATH.name,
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
        for key, value in sorted(
            summary["source_hashes"].items()
        )
    ]

    atomic_write_csv(
        PREFLIGHT_HASHES,
        hash_rows,
        ["artifact", "sha256"],
    )


def print_preflight(summary: dict[str, Any]) -> None:
    selected = summary["selected_model"]
    validation = summary["validation_selection"]
    ablation = summary["ablation"]
    dependencies = summary["canonical_dependencies"]

    print()
    print("=" * 128)
    print(
        " Phase 4 — Canonical Corrected 2.5D HU-only "
        "17-Active Model Lock Preflight v1"
    )
    print("=" * 128)
    print(f"Status                          : {summary['status']}")
    print(
        "Canonical policy lock SHA256    : "
        f"{dependencies['policy_lock_sha256']}"
    )
    print(
        "Canonical protocol lock SHA256  : "
        f"{dependencies['protocol_lock_sha256']}"
    )
    print(
        "Selected model                  : "
        "Arm A — HU-only"
    )
    print(
        "Input channels / outputs        : "
        f"{selected['input_channels']} / {selected['active_outputs']}"
    )
    print(
        "Loss modes                      : "
        f"{selected['masked_bce_targets']} masked BCE / "
        f"{selected['nnpu_targets']} nnPU / "
        f"{selected['disabled_targets']} disabled"
    )
    print("Mosaic loss / direct gradient   : nnPU / true")
    print(
        "Selected epoch                  : "
        f"{selected['selected_epoch']}"
    )
    print(
        "Selected checkpoint SHA256      : "
        f"{selected['checkpoint_sha256']}"
    )
    print(
        "Validation macro BAcc-4         : "
        f"{validation['macro_balanced_accuracy_4']:.12f}"
    )
    print(
        "Validation primary mean BAcc    : "
        f"{validation['primary_mean_balanced_accuracy']:.12f}"
    )
    print(
        "Validation macro AUROC-4        : "
        f"{validation['macro_auroc_4']:.12f}"
    )
    print(
        "Ablation decision               : "
        f"{ablation['decision']}"
    )
    print(
        "Macro delta B-A                 : "
        f"{ablation['macro_delta_B_minus_A']:.12f}"
    )
    print(
        "Macro condition                 : "
        f"{str(ablation['macro_condition']).lower()}"
    )
    print("Primary safety                  : true / true")
    print(
        "Train / Validation / Test used  : "
        f"{EXPECTED_TRAIN_CASES} / {EXPECTED_VALIDATION_CASES} / 0"
    )
    print(
        "Corrected trainer SHA256        : "
        f"{dependencies['trainer_sha256']}"
    )
    print(
        "Production smoke                : "
        f"{dependencies['smoke_status']}"
    )
    print(
        "Free disk                       : "
        f"{summary['free_disk_gib']:.3f} GiB"
    )
    print("Training run                    : false")
    print("Images read                     : false")
    print("Report text read                : false")
    print("Case-level Test labels read     : false")
    print("Test inference run              : false")
    print("Test performance used           : false")
    print(f"Preflight summary               : {PREFLIGHT_SUMMARY}")
    print(
        "Decision                         : "
        "PASSED_AWAITING_CANONICAL_CORRECTED_25D_HU_ONLY_LOCK_BUILD"
    )
    print("=" * 128)


# =============================================================================
# Canonical release build
# =============================================================================

def build_release(state: dict[str, Any]) -> dict[str, Any]:
    if RELEASE_ROOT.exists():
        raise RuntimeError(
            f"Canonical release already exists: {RELEASE_ROOT}"
        )

    if CURRENT_POINTER.exists():
        raise RuntimeError(
            f"Canonical pointer already exists: {CURRENT_POINTER}"
        )

    RELEASES_ROOT.mkdir(parents=True, exist_ok=True)

    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=(
                ".corrected_25d_hu_only_17active_v1_build_"
            ),
            dir=str(RELEASES_ROOT),
        )
    )

    try:
        fixed_artifacts = [
            (
                ARM_A_BEST,
                Path("model/best_checkpoint.pt"),
            ),
            (
                ARM_A_SUMMARY,
                Path("model/training_summary.json"),
            ),
            (
                ARM_A_HISTORY,
                Path("model/epoch_history.csv"),
            ),
            (
                ARM_B_SUMMARY,
                Path("ablation/arm_B_training_summary.json"),
            ),
            (
                ARM_B_HISTORY,
                Path("ablation/arm_B_epoch_history.csv"),
            ),
            (
                DECISION_PATH,
                Path("ablation/mask_promotion_decision.json"),
            ),
            (
                SHARED_INITIALIZATION,
                Path("training/shared_initialization/paired_initial_state.pt"),
            ),
            (
                SHARED_INITIALIZATION_METADATA,
                Path("training/shared_initialization/paired_initial_state_metadata.json"),
            ),
            (
                TRAINER_PATH,
                Path("code/phase4_train_corrected_paired_end_to_end_17active_v1.py"),
            ),
            (
                BUILDER_PATH,
                Path("code/phase4_build_and_lock_canonical_corrected_25d_hu_only_17active_v1.py"),
            ),
            (
                TRAINER_BUILDER_PREFLIGHT_SUMMARY,
                Path("audit/corrected_trainer_builder_preflight_summary_v1.json"),
            ),
            (
                TRAINER_BUILD_SUMMARY,
                Path("audit/corrected_trainer_build_summary_v1.json"),
            ),
            (
                SMOKE_SUMMARY,
                Path("audit/corrected_production_trainer_smoke_summary_v1.json"),
            ),
            (
                PREFLIGHT_SUMMARY,
                Path("audit/canonical_lock_preflight_summary_v1.json"),
            ),
            (
                PREFLIGHT_HASHES,
                Path("audit/canonical_lock_preflight_sha256_v1.csv"),
            ),
            (
                POLICY_POINTER,
                Path("dependencies/canonical_policy_pointer.json"),
            ),
            (
                PROTOCOL_POINTER,
                Path("dependencies/canonical_protocol_pointer.json"),
            ),
        ]

        for source, relative in fixed_artifacts:
            copy_file(
                source,
                temporary_root / relative,
            )

        copy_tree(
            POLICY_RELEASE,
            temporary_root
            / "dependencies"
            / "canonical_17_active_training_policy",
        )

        copy_tree(
            PROTOCOL_RELEASE,
            temporary_root
            / "dependencies"
            / "canonical_corrected_25d_paired_protocol",
        )

        selected_metrics = state["selected_metrics"]
        arm_a = state["arm_a"]
        arm_b = state["arm_b"]
        decision = state["decision"]
        protocol_document = state["protocol_document"]

        model_card = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": "CANONICAL",
            "model_role": (
                "Selected corrected end-to-end 2.5D image-only model "
                "under the canonical 17-active target policy"
            ),
            "selection": {
                "selected_arm": "A",
                "selected_model": "HU-only",
                "selection_scope": "Validation only",
                "decision": "RETAIN_HU_ONLY",
                "selected_epoch": EXPECTED_SELECTED_EPOCH,
                "selected_checkpoint_relative_path": (
                    "model/best_checkpoint.pt"
                ),
                "selected_checkpoint_sha256": (
                    EXPECTED_ARM_A_BEST_SHA256
                ),
            },
            "architecture": {
                "input": "HU triplet z-1,z,z+1",
                "input_channels": 3,
                "image_size": [384, 384],
                "backbone": "torchvision EfficientNet-B3",
                "backbone_initialization": "ImageNet pretrained",
                "backbone_fully_trainable": True,
                "aggregation": "Gated Attention-MIL",
                "outputs": 17,
                "target_order": TARGET_ORDER,
            },
            "training_policy": {
                "masked_bce_targets": 10,
                "nnpu_targets": 7,
                "disabled_targets": 0,
                "all_17_heads_direct_gradient": True,
                "mosaic_attenuation_active_nnpu": True,
                "canonical_policy_lock_sha256": (
                    EXPECTED_POLICY_LOCK_SHA256
                ),
            },
            "training_protocol": {
                "canonical_protocol_lock_sha256": (
                    EXPECTED_PROTOCOL_LOCK_SHA256
                ),
                "train_cases": EXPECTED_TRAIN_CASES,
                "validation_cases": EXPECTED_VALIDATION_CASES,
                "test_cases_used": 0,
                "maximum_epochs": EXPECTED_EPOCHS,
                "selected_epoch": EXPECTED_SELECTED_EPOCH,
                "pairing_seed": (
                    protocol_document
                    .get("execution", {})
                    .get("pairing_seed")
                ),
                "previous_checkpoint_used": False,
                "feature_cache_used": False,
            },
            "validation_selection_metrics": {
                "checkpoint_targets": CHECKPOINT_TARGETS,
                "main_metric": (
                    "unweighted macro balanced accuracy over four "
                    "eligible Validation targets"
                ),
                "macro_balanced_accuracy_4": (
                    EXPECTED_VALUES["arm_A_macro_bacc_4"]
                ),
                "primary_mean_balanced_accuracy": (
                    EXPECTED_VALUES["arm_A_primary_mean_bacc"]
                ),
                "macro_auroc_4": (
                    EXPECTED_VALUES["arm_A_macro_auroc_4"]
                ),
                "targets": selected_metrics,
            },
            "paired_ablation": {
                "arm_A_hu_only": {
                    "best_epoch": arm_a["best_epoch"],
                    "macro_balanced_accuracy_4": (
                        arm_a["best_validation_macro_balanced_accuracy_4"]
                    ),
                    "primary_mean_balanced_accuracy": (
                        arm_a["best_primary_mean_balanced_accuracy"]
                    ),
                    "macro_auroc_4": (
                        arm_a["best_validation_macro_auroc_4"]
                    ),
                },
                "arm_B_hu_plus_mask": {
                    "best_epoch": arm_b["best_epoch"],
                    "macro_balanced_accuracy_4": (
                        arm_b["best_validation_macro_balanced_accuracy_4"]
                    ),
                    "primary_mean_balanced_accuracy": (
                        arm_b["best_primary_mean_balanced_accuracy"]
                    ),
                    "macro_auroc_4": (
                        arm_b["best_validation_macro_auroc_4"]
                    ),
                },
                "paired_deltas_B_minus_A": (
                    decision["paired_deltas_B_minus_A"]
                ),
                "promotion_rule": decision["promotion_rule"],
                "conditions": decision["conditions"],
                "decision": decision["decision"],
            },
            "test_status_at_lock_time": {
                "corrected_test_inference_run": False,
                "case_level_test_labels_read": False,
                "test_performance_used_for_selection": False,
                "test_threshold_search": False,
                "thresholds_changed_after_validation": False,
            },
            "privacy_and_input_scope": {
                "image_only_at_inference": True,
                "report_text_used_as_model_input": False,
                "report_text_used_during_model_selection": False,
                "patient_identifiers_copied_to_release": False,
            },
            "next_action": (
                "BUILD_AND_PREFLIGHT_CORRECTED_2P5D_TEST_INFERENCE_"
                "AND_17_TARGET_EVALUATION"
            ),
        }

        atomic_write_json(
            temporary_root / MODEL_CARD.name,
            model_card,
        )

        readme = f"""Canonical Corrected HRCT 2.5D HU-only 17-Active Model Release

Status: CANONICAL
Version: {VERSION}

Selected model:
- Arm A: HU-only triplets [3, H, W]
- Fully trainable EfficientNet-B3
- Gated Attention-MIL
- 17 active outputs
- 10 masked BCE + 7 nnPU + 0 disabled
- Mosaic attenuation active under nnPU
- Best Validation checkpoint: epoch {EXPECTED_SELECTED_EPOCH}

Validation-only selection:
- Four-target macro balanced accuracy: {EXPECTED_VALUES['arm_A_macro_bacc_4']:.12f}
- Primary mean balanced accuracy: {EXPECTED_VALUES['arm_A_primary_mean_bacc']:.12f}
- Four-target macro AUROC: {EXPECTED_VALUES['arm_A_macro_auroc_4']:.12f}
- Paired ablation decision: RETAIN_HU_ONLY
- HU+Mask macro delta: {EXPECTED_VALUES['macro_delta_B_minus_A']:.12f}

Locked Validation thresholds:
- Ground-glass opacity: {selected_metrics['ground_glass_opacity']['threshold']:.12f}
- Reticulation or fibrosis: {selected_metrics['reticulation_or_fibrosis']['threshold']:.12f}
- Parenchymal abnormality: {selected_metrics['parenchymal_abnormality']['threshold']:.12f}
- Bronchiectasis: {selected_metrics['bronchiectasis']['threshold']:.12f}

Test status at lock time:
- Corrected Test inference run: false
- Case-level Test labels read: false
- Test performance used for selection: false
- Threshold search on Test: false
- Report text used as model input: false

Do not modify files in this release.
Verify LOCK_MANIFEST.json and the canonical pointer before use.
"""

        (temporary_root / README_PATH.name).write_text(
            readme,
            encoding="utf-8",
        )

        manifest_rows = build_file_manifest(
            temporary_root
        )

        lock = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": (
                "CANONICAL_CORRECTED_25D_HU_ONLY_17ACTIVE_LOCKED"
            ),
            "release_root": str(RELEASE_ROOT),
            "selected_model": "HU-only",
            "selected_arm": "A",
            "selected_epoch": EXPECTED_SELECTED_EPOCH,
            "selected_checkpoint_relative_path": (
                "model/best_checkpoint.pt"
            ),
            "selected_checkpoint_sha256": (
                EXPECTED_ARM_A_BEST_SHA256
            ),
            "canonical_policy_lock_sha256": (
                EXPECTED_POLICY_LOCK_SHA256
            ),
            "canonical_protocol_lock_sha256": (
                EXPECTED_PROTOCOL_LOCK_SHA256
            ),
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_targets": 0,
            "checkpoint_targets": CHECKPOINT_TARGETS,
            "validation_macro_balanced_accuracy_4": (
                EXPECTED_VALUES["arm_A_macro_bacc_4"]
            ),
            "ablation_decision": "RETAIN_HU_ONLY",
            "file_count": len(manifest_rows),
            "total_bytes": sum(
                int(row["bytes"])
                for row in manifest_rows
            ),
            "files": manifest_rows,
            "training_run_during_lock": False,
            "images_read_during_lock": False,
            "report_text_read_during_lock": False,
            "case_level_test_labels_read": False,
            "test_inference_run": False,
            "test_performance_used": False,
        }

        atomic_write_json(
            temporary_root / LOCK_MANIFEST.name,
            lock,
        )

        os.replace(
            temporary_root,
            RELEASE_ROOT,
        )

        lock_sha256 = sha256_file(LOCK_MANIFEST)

        pointer = {
            "version": VERSION,
            "generated_utc": utc_now(),
            "status": "CANONICAL",
            "release_root": str(RELEASE_ROOT),
            "lock_manifest": str(LOCK_MANIFEST),
            "lock_manifest_sha256": lock_sha256,
            "model_card": str(MODEL_CARD),
            "model_card_sha256": sha256_file(MODEL_CARD),
            "selected_model": "HU-only",
            "selected_arm": "A",
            "input_channels": 3,
            "active_outputs": 17,
            "masked_bce_targets": 10,
            "nnpu_targets": 7,
            "disabled_targets": 0,
            "selected_epoch": EXPECTED_SELECTED_EPOCH,
            "selected_checkpoint": str(
                RELEASE_ROOT
                / "model"
                / "best_checkpoint.pt"
            ),
            "selected_checkpoint_sha256": (
                EXPECTED_ARM_A_BEST_SHA256
            ),
            "target_order": TARGET_ORDER,
            "checkpoint_targets": CHECKPOINT_TARGETS,
            "locked_validation_thresholds": {
                target: metrics["threshold"]
                for target, metrics in selected_metrics.items()
            },
            "validation_macro_balanced_accuracy_4": (
                EXPECTED_VALUES["arm_A_macro_bacc_4"]
            ),
            "validation_primary_mean_balanced_accuracy": (
                EXPECTED_VALUES["arm_A_primary_mean_bacc"]
            ),
            "validation_macro_auroc_4": (
                EXPECTED_VALUES["arm_A_macro_auroc_4"]
            ),
            "ablation_decision": "RETAIN_HU_ONLY",
            "canonical_policy_lock_sha256": (
                EXPECTED_POLICY_LOCK_SHA256
            ),
            "canonical_protocol_lock_sha256": (
                EXPECTED_PROTOCOL_LOCK_SHA256
            ),
            "corrected_test_evaluation_status": "NOT_RUN",
            "case_level_test_labels_read": False,
            "test_performance_used_for_selection": False,
            "report_text_used": False,
            "next_action": (
                "BUILD_AND_PREFLIGHT_CORRECTED_2P5D_TEST_INFERENCE_"
                "AND_17_TARGET_EVALUATION"
            ),
        }

        atomic_write_json(
            CURRENT_POINTER,
            pointer,
        )

        release_checkpoint = (
            RELEASE_ROOT
            / "model"
            / "best_checkpoint.pt"
        )

        if sha256_file(release_checkpoint) != (
            EXPECTED_ARM_A_BEST_SHA256
        ):
            raise RuntimeError(
                "Release checkpoint hash changed after copying."
            )

        pointer_check = read_json(CURRENT_POINTER)

        if pointer_check.get("status") != "CANONICAL":
            raise RuntimeError(
                "Canonical pointer validation failed."
            )

        if sha256_file(LOCK_MANIFEST) != (
            pointer_check.get("lock_manifest_sha256")
        ):
            raise RuntimeError(
                "Canonical lock-manifest hash mismatch."
            )

        make_read_only(RELEASE_ROOT)
        CURRENT_POINTER.chmod(
            stat.S_IRUSR
            | stat.S_IRGRP
            | stat.S_IROTH
        )

        return {
            "release_checkpoint": release_checkpoint,
            "lock_sha256": lock_sha256,
            "lock": read_json(LOCK_MANIFEST),
            "pointer": pointer_check,
        }

    except Exception:
        if temporary_root.exists():
            shutil.rmtree(
                temporary_root,
                ignore_errors=True,
            )
        raise


def print_build_summary(
    result: dict[str, Any],
    state: dict[str, Any],
) -> None:
    selected_metrics = state["selected_metrics"]

    print()
    print("=" * 128)
    print(
        " Phase 4 — Canonical Corrected 2.5D HU-only "
        "17-Active Model Lock Summary v1"
    )
    print("=" * 128)
    print("Status                          : CANONICAL")
    print("Selected model                  : Arm A — HU-only")
    print("Input channels / outputs        : 3 / 17")
    print("Loss modes                      : 10 masked BCE / 7 nnPU / 0 disabled")
    print("Mosaic loss / direct gradient   : nnPU / true")
    print(f"Selected epoch                  : {EXPECTED_SELECTED_EPOCH}")
    print(
        "Selected checkpoint SHA256      : "
        f"{EXPECTED_ARM_A_BEST_SHA256}"
    )
    print(
        "Validation macro BAcc-4         : "
        f"{EXPECTED_VALUES['arm_A_macro_bacc_4']:.12f}"
    )
    print(
        "Validation primary mean BAcc    : "
        f"{EXPECTED_VALUES['arm_A_primary_mean_bacc']:.12f}"
    )
    print(
        "Validation macro AUROC-4        : "
        f"{EXPECTED_VALUES['arm_A_macro_auroc_4']:.12f}"
    )
    print("Ablation decision               : RETAIN_HU_ONLY")
    print(
        "Locked GGO threshold            : "
        f"{selected_metrics['ground_glass_opacity']['threshold']:.12f}"
    )
    print(
        "Locked Reticulation threshold   : "
        f"{selected_metrics['reticulation_or_fibrosis']['threshold']:.12f}"
    )
    print(
        "Locked Parenchymal threshold    : "
        f"{selected_metrics['parenchymal_abnormality']['threshold']:.12f}"
    )
    print(
        "Locked Bronchiectasis threshold : "
        f"{selected_metrics['bronchiectasis']['threshold']:.12f}"
    )
    print(
        "Locked files                    : "
        f"{result['lock']['file_count']}"
    )
    print(
        "LOCK_MANIFEST SHA256            : "
        f"{result['lock_sha256']}"
    )
    print("Training run                    : false")
    print("Images read                     : false")
    print("Report text read                : false")
    print("Case-level Test labels read     : false")
    print("Test inference run              : false")
    print("Test performance used           : false")
    print(f"Release                         : {RELEASE_ROOT}")
    print(f"Pointer                         : {CURRENT_POINTER}")
    print(
        "Next action                     : "
        "BUILD_AND_PREFLIGHT_CORRECTED_2P5D_TEST_INFERENCE_AND_17_TARGET_EVALUATION"
    )
    print("=" * 128)


# =============================================================================
# Command-line entry
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight and build the canonical corrected 2.5D "
            "HU-only 17-active model release."
        )
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run metadata/checkpoint preflight only.",
    )

    group.add_argument(
        "--build",
        action="store_true",
        help="Repeat preflight and build the canonical release.",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    state = gather_preflight_state()
    persist_preflight(state)
    print_preflight(state["summary"])

    if arguments.preflight_only:
        return

    result = build_release(state)
    print_build_summary(result, state)


if __name__ == "__main__":
    main()
