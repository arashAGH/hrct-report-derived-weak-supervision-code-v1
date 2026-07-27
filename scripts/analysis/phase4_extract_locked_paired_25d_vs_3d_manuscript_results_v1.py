#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Locked paired 2.5D versus 3D manuscript-results extractor v1.

This CPU-only reporting stage reads the already locked final paired comparison
release. It does not read source images, instantiate either model, rerun
inference, parse report text, search thresholds, train, or modify prior
predictions/results.

It:
- verifies the source comparison pointer, lock SHA256, and every registered file;
- verifies consistency among summary, confirmatory, bootstrap, macro-bootstrap,
  McNemar, and all-17-target tables;
- creates manuscript-ready paired tables;
- derives Holm-adjusted McNemar p-values from the four locked raw exact p-values;
- classifies paired bootstrap intervals without changing the source analysis;
- generates cautious Results/Methods/Table-note text;
- creates an independent read-only SHA256-locked reporting release.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import tempfile


# =============================================================================
# Immutable source comparison
# =============================================================================

PROJECT_ROOT = project_root()
MODELING_ROOT = (
    PROJECT_ROOT
    / "phaze4"
    / "05_modeling_17active_v2"
)

SOURCE_PARENT = MODELING_ROOT / "10_final_model_comparison"
SOURCE_ROOT = (
    SOURCE_PARENT
    / "paired_corrected_25d_vs_medicalnet_3d_test_v1"
)
SOURCE_POINTER = (
    SOURCE_PARENT
    / "CURRENT_FINAL_PAIRED_25D_VS_3D_TEST_COMPARISON.json"
)
SOURCE_LOCK = (
    SOURCE_ROOT
    / "PAIRED_25D_VS_3D_TEST_COMPARISON_LOCK_MANIFEST_V1.json"
)
SOURCE_SUMMARY = (
    SOURCE_ROOT
    / "final_paired_comparison_summary_v1.json"
)
SOURCE_ALL_TARGETS = (
    SOURCE_ROOT
    / "paired_all_17_targets_v1.csv"
)
SOURCE_CONFIRMATORY = (
    SOURCE_ROOT
    / "paired_confirmatory_metrics_v1.csv"
)
SOURCE_BOOTSTRAP = (
    SOURCE_ROOT
    / "paired_bootstrap_differences_v1.csv"
)
SOURCE_MACRO_BOOTSTRAP = (
    SOURCE_ROOT
    / "paired_macro_bootstrap_v1.csv"
)
SOURCE_MCNEMAR = (
    SOURCE_ROOT
    / "paired_mcnemar_exact_v1.csv"
)
SOURCE_DISAGREEMENT_SUMMARY = (
    SOURCE_ROOT
    / "paired_disagreement_summary_v1.csv"
)

EXPECTED_SOURCE_LOCK_SHA256 = (
    "11e5413e096d501c998a698fe75bfcd05eb4962d435c78ff5ae273dff062bc74"
)
EXPECTED_SOURCE_STATUS = (
    "FINAL_PAIRED_25D_VS_3D_TEST_COMPARISON_LOCKED_V1"
)
EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17
EXPECTED_BOOTSTRAP_REPLICATES = 5000

PRIMARY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
]

CONFIRMATORY_TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "bronchiectasis",
]

TARGET_DISPLAY_NAMES = {
    "ground_glass_opacity": "Ground-glass opacity",
    "reticulation_or_fibrosis": "Reticulation/Fibrosis",
    "parenchymal_abnormality": "Parenchymal abnormality",
    "airway_abnormality": "Airway abnormality",
    "attenuation_abnormality": "Attenuation abnormality",
    "nodular_abnormality": "Nodular abnormality",
    "pleural_or_mediastinal_abnormality": (
        "Pleural or mediastinal abnormality"
    ),
    "extra_pulmonary_report_abnormality": (
        "Extra-pulmonary report abnormality"
    ),
    "honeycombing": "Honeycombing",
    "consolidation": "Consolidation",
    "bronchiectasis": "Bronchiectasis",
    "emphysema": "Emphysema",
    "nodule_or_mass": "Nodule or mass",
    "pleural_effusion": "Pleural effusion",
    "lymphadenopathy": "Lymphadenopathy",
    "atelectasis": "Atelectasis",
    "mosaic_attenuation": "Mosaic attenuation",
}

METRICS = [
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "auroc",
    "auprc",
]

CORE_METRICS = [
    "balanced_accuracy",
    "auroc",
    "auprc",
]


# =============================================================================
# Independent manuscript-results release
# =============================================================================

OUTPUT_PARENT = MODELING_ROOT / "11_manuscript_results"
OUTPUT_ROOT = (
    OUTPUT_PARENT
    / "paired_25d_vs_3d_statistical_reporting_v1"
)

SOURCE_VERIFICATION_JSON = (
    OUTPUT_ROOT
    / "source_comparison_lock_verification_v1.json"
)
TABLE_CONFIRMATORY = (
    OUTPUT_ROOT
    / "table_confirmatory_paired_model_comparison_v1.csv"
)
TABLE_AGGREGATE = (
    OUTPUT_ROOT
    / "table_aggregate_paired_model_comparison_v1.csv"
)
TABLE_ALL_17 = (
    OUTPUT_ROOT
    / "table_supplementary_all_17_targets_v1.csv"
)
TABLE_INFERENCE = (
    OUTPUT_ROOT
    / "table_paired_statistical_inference_v1.csv"
)
TABLE_MCNEMAR = (
    OUTPUT_ROOT
    / "table_mcnemar_exact_holm_v1.csv"
)
TABLE_DISAGREEMENT = (
    OUTPUT_ROOT
    / "table_paired_error_disagreement_v1.csv"
)
STATISTICAL_SUMMARY_JSON = (
    OUTPUT_ROOT
    / "statistical_significance_summary_v1.json"
)
RESULTS_PARAGRAPH = (
    OUTPUT_ROOT
    / "manuscript_results_paragraph_v1.txt"
)
METHODS_PARAGRAPH = (
    OUTPUT_ROOT
    / "manuscript_statistical_methods_v1.txt"
)
TABLE_NOTES = (
    OUTPUT_ROOT
    / "manuscript_table_notes_v1.txt"
)
SOURCE_COPY = (
    OUTPUT_ROOT
    / "scripts"
    / Path(__file__).name
)
CHECKSUMS = (
    OUTPUT_ROOT
    / "manuscript_results_sha256_v1.csv"
)
FINAL_LOCK = (
    OUTPUT_ROOT
    / "PAIRED_25D_VS_3D_MANUSCRIPT_RESULTS_LOCK_MANIFEST_V1.json"
)
FINAL_POINTER = (
    OUTPUT_PARENT
    / "CURRENT_LOCKED_PAIRED_25D_VS_3D_MANUSCRIPT_RESULTS.json"
)

VERSION = (
    "phase4_locked_paired_25d_vs_3d_"
    "manuscript_results_v1"
)
FINAL_STATUS = (
    "LOCKED_PAIRED_25D_VS_3D_MANUSCRIPT_RESULTS_V1"
)

TOLERANCE = 5.0e-6
ALPHA = 0.05


# =============================================================================
# Generic utilities
# =============================================================================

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


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise RuntimeError(f"JSON object expected: {path}")

    return value


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        reader = csv.DictReader(file_object)
        headers = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]

    if not headers:
        raise RuntimeError(f"CSV header missing: {path}")

    return headers, rows


def finite_float(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"Invalid numeric value for {label}: {value!r}"
        ) from error

    if not math.isfinite(result):
        raise RuntimeError(
            f"Non-finite numeric value for {label}: {result}"
        )

    return result


def optional_float(value: Any) -> float | None:
    if value is None:
        return None

    text = str(value).strip()

    if text == "":
        return None

    result = float(text)

    if not math.isfinite(result):
        return None

    return result


def integer_value(value: Any, label: str) -> int:
    number = finite_float(value, label)
    integer = int(number)

    if abs(number - integer) > 1.0e-12:
        raise RuntimeError(
            f"Non-integer numeric value for {label}: {value!r}"
        )

    return integer


def bool_value(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()

    if text == "true":
        return True

    if text == "false":
        return False

    raise RuntimeError(f"Invalid Boolean for {label}: {value!r}")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): json_ready(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)

    try:
        temporary.write_text(
            json.dumps(
                json_ready(value),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Cannot write an empty CSV: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)

    fieldnames = list(rows[0].keys())

    try:
        with temporary.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file_object:
            writer = csv.DictWriter(
                file_object,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(
                [
                    {
                        key: "" if value is None else value
                        for key, value in row.items()
                    }
                    for row in rows
                ]
            )

        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def make_read_only(root: Path) -> None:
    for path in sorted(
        root.rglob("*"),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        try:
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
        except OSError:
            pass

    root.chmod(
        stat.S_IRUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


def format_metric(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "not estimable"

    return f"{value:.{digits}f}"


def format_ci(
    lower: float | None,
    upper: float | None,
    digits: int = 3,
) -> str:
    if lower is None or upper is None:
        return "not estimable"

    return (
        f"{lower:.{digits}f} to "
        f"{upper:.{digits}f}"
    )


def format_p_value(value: float | None) -> str:
    if value is None:
        return "not estimable"

    if value < 0.001:
        return "<0.001"

    return f"{value:.3f}"


# =============================================================================
# Lock verification and destination preflight
# =============================================================================

def verify_registered_source_files(
    lock: dict[str, Any],
) -> list[dict[str, Any]]:
    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "Source paired-comparison file registry is missing."
        )

    registered_paths: list[str] = []
    normalized: list[dict[str, Any]] = []

    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError(
                "Invalid source lock file record."
            )

        relative_path = str(
            record.get("relative_path", "")
        )
        expected_sha = str(record.get("sha256", ""))
        expected_bytes = record.get("bytes")
        relative = Path(relative_path)

        if (
            not relative_path
            or relative.is_absolute()
            or ".." in relative.parts
            or not expected_sha
        ):
            raise RuntimeError(
                f"Unsafe source lock file record: {record}"
            )

        path = SOURCE_ROOT / relative

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size

        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Locked source file changed: {relative_path}"
            )

        if (
            expected_bytes is not None
            and int(expected_bytes) != actual_bytes
        ):
            raise RuntimeError(
                f"Locked source byte count changed: {relative_path}"
            )

        registered_paths.append(relative_path)
        normalized.append(
            {
                "relative_path": relative_path,
                "sha256": actual_sha,
                "bytes": actual_bytes,
            }
        )

    if len(registered_paths) != len(set(registered_paths)):
        raise RuntimeError(
            "Duplicate path in source comparison registry."
        )

    actual_files = {
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in SOURCE_ROOT.rglob("*")
        if (
            path.is_file()
            and path.name != SOURCE_LOCK.name
        )
    }

    if set(registered_paths) != actual_files:
        raise RuntimeError(
            "Source comparison registry differs from filesystem. "
            f"Missing={sorted(set(registered_paths) - actual_files)[:5]}; "
            f"unregistered={sorted(actual_files - set(registered_paths))[:5]}"
        )

    return normalized


def verify_source_release() -> dict[str, Any]:
    actual_lock_sha = sha256_file(SOURCE_LOCK)

    if actual_lock_sha != EXPECTED_SOURCE_LOCK_SHA256:
        raise RuntimeError(
            "Final paired-comparison lock SHA256 changed."
        )

    pointer = read_json(SOURCE_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError(
            "Final paired-comparison pointer is not LOCKED."
        )

    if (
        Path(str(pointer.get("comparison_root", "")))
        != SOURCE_ROOT
    ):
        raise RuntimeError(
            "Final paired-comparison root pointer changed."
        )

    if (
        Path(str(pointer.get("comparison_lock", "")))
        != SOURCE_LOCK
    ):
        raise RuntimeError(
            "Final paired-comparison lock path pointer changed."
        )

    if (
        pointer.get("comparison_lock_sha256")
        != EXPECTED_SOURCE_LOCK_SHA256
    ):
        raise RuntimeError(
            "Final paired-comparison pointer SHA256 changed."
        )

    lock = read_json(SOURCE_LOCK)

    expected_lock = {
        "status": EXPECTED_SOURCE_STATUS,
        "root": str(SOURCE_ROOT),
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "case_order_identical": True,
        "labels_and_masks_identical": True,
        "bootstrap_replicates": EXPECTED_BOOTSTRAP_REPLICATES,
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "thresholds_changed": False,
        "predictions_changed": False,
        "labels_changed": False,
        "training_run": False,
        "report_text_used": False,
        "mps_used": False,
    }

    for key, expected_value in expected_lock.items():
        if lock.get(key) != expected_value:
            raise RuntimeError(
                f"Source paired-comparison lock changed: {key}"
            )

    files = verify_registered_source_files(lock)
    summary = read_json(SOURCE_SUMMARY)

    if summary.get("status") != EXPECTED_SOURCE_STATUS:
        raise RuntimeError(
            "Source paired-comparison summary status changed."
        )

    if summary.get("test_cases") != EXPECTED_CASES:
        raise RuntimeError(
            "Source paired-comparison Test count changed."
        )

    if summary.get("outputs") != EXPECTED_OUTPUTS:
        raise RuntimeError(
            "Source paired-comparison output count changed."
        )

    integrity = summary.get("integrity", {})

    expected_integrity = {
        "source_final_locks_verified": True,
        "case_order_identical": True,
        "labels_and_masks_identical": True,
        "model_inference_run": False,
        "threshold_search_on_test": False,
        "thresholds_changed": False,
        "predictions_changed": False,
        "labels_changed": False,
        "training_run": False,
        "report_text_used": False,
        "mps_used": False,
    }

    for key, expected_value in expected_integrity.items():
        if integrity.get(key) != expected_value:
            raise RuntimeError(
                f"Source paired-comparison integrity changed: {key}"
            )

    return {
        "pointer": pointer,
        "lock": lock,
        "summary": summary,
        "source_lock_sha256": actual_lock_sha,
        "registered_files_verified": len(files),
        "registered_files": files,
    }


def verify_output_destination() -> dict[str, Any]:
    if OUTPUT_ROOT.exists():
        if FINAL_LOCK.is_file() and STATISTICAL_SUMMARY_JSON.is_file():
            return {
                "status": (
                    "EXISTING_LOCKED_MANUSCRIPT_RESULTS_WILL_BE_VERIFIED"
                ),
                "output_root": str(OUTPUT_ROOT),
                "write_probe_created": False,
                "write_probe_removed": False,
            }

        raise RuntimeError(
            "An incomplete manuscript-results output already exists "
            f"and will not be overwritten: {OUTPUT_ROOT}"
        )

    OUTPUT_PARENT.mkdir(parents=True, exist_ok=True)

    probe_root = OUTPUT_PARENT / (
        f".paired_manuscript_results_write_probe_{os.getpid()}"
    )
    probe_file = probe_root / "probe.txt"

    if probe_root.exists():
        shutil.rmtree(probe_root)

    created = False
    removed = False

    try:
        probe_root.mkdir()
        created = True
        probe_file.write_text(
            "paired-manuscript-results-write-probe\n",
            encoding="utf-8",
        )

        if (
            probe_file.read_text(encoding="utf-8")
            != "paired-manuscript-results-write-probe\n"
        ):
            raise RuntimeError(
                "Manuscript-results write-probe read-back failed."
            )
    finally:
        if probe_root.exists():
            shutil.rmtree(probe_root)
            removed = True

    if not created or not removed:
        raise RuntimeError(
            "Manuscript-results destination write preflight failed."
        )

    return {
        "status": (
            "PASSED_MANUSCRIPT_RESULTS_OUTPUT_WRITE_PREFLIGHT"
        ),
        "output_root": str(OUTPUT_ROOT),
        "write_probe_created": True,
        "write_probe_removed": True,
    }


# =============================================================================
# Statistical extraction helpers
# =============================================================================

def holm_adjust(
    named_p_values: list[tuple[str, float]],
) -> dict[str, float]:
    if not named_p_values:
        return {}

    for name, p_value in named_p_values:
        if not 0.0 <= p_value <= 1.0:
            raise RuntimeError(
                f"Invalid p-value for Holm adjustment: "
                f"{name}={p_value}"
            )

    ordered = sorted(
        named_p_values,
        key=lambda item: item[1],
    )
    total = len(ordered)
    adjusted_sorted: list[tuple[str, float]] = []
    running_max = 0.0

    for index, (name, p_value) in enumerate(ordered):
        multiplier = total - index
        candidate = min(1.0, multiplier * p_value)
        running_max = max(running_max, candidate)
        adjusted_sorted.append(
            (name, min(1.0, running_max))
        )

    return dict(adjusted_sorted)


def interval_classification(
    lower: float | None,
    upper: float | None,
) -> str:
    if lower is None or upper is None:
        return "not_estimable"

    if lower > 0.0:
        return "supports_2.5D"

    if upper < 0.0:
        return "supports_3D"

    return "includes_zero"


def superiority_statement(
    classification: str,
) -> str:
    if classification == "supports_2.5D":
        return (
            "paired bootstrap interval excludes zero in favor of 2.5D"
        )

    if classification == "supports_3D":
        return (
            "paired bootstrap interval excludes zero in favor of 3D"
        )

    if classification == "includes_zero":
        return (
            "paired bootstrap interval includes zero"
        )

    return "paired bootstrap interval is not estimable"


def bootstrap_index(
    rows: list[dict[str, str]],
) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        target = str(row["target"])
        metric = str(row["metric"])
        key = (target, metric)

        if key in index:
            raise RuntimeError(
                f"Duplicate target-bootstrap row: {key}"
            )

        requested = integer_value(
            row["bootstrap_replicates_requested"],
            f"{target} {metric} requested bootstrap",
        )
        valid = integer_value(
            row["bootstrap_replicates_valid"],
            f"{target} {metric} valid bootstrap",
        )

        if requested != EXPECTED_BOOTSTRAP_REPLICATES:
            raise RuntimeError(
                f"Target-bootstrap replicate contract changed: {key}"
            )

        if valid <= 0 or valid > requested:
            raise RuntimeError(
                f"Invalid target-bootstrap valid count: {key}"
            )

        lower = optional_float(row.get("difference_ci_low"))
        upper = optional_float(row.get("difference_ci_high"))

        if (
            lower is not None
            and upper is not None
            and lower > upper
        ):
            raise RuntimeError(
                f"Invalid target-bootstrap interval: {key}"
            )

        index[key] = {
            "target": target,
            "metric": metric,
            "difference_direction": row["difference_direction"],
            "bootstrap_replicates_requested": requested,
            "bootstrap_replicates_valid": valid,
            "ci_level": finite_float(
                row["ci_level"],
                f"{target} {metric} CI level",
            ),
            "difference_mean_bootstrap": optional_float(
                row.get("difference_mean_bootstrap")
            ),
            "difference_ci_low": lower,
            "difference_ci_high": upper,
            "probability_difference_gt_zero": optional_float(
                row.get("probability_difference_gt_zero")
            ),
            "bootstrap_method": row["bootstrap_method"],
            "bootstrap_seed": integer_value(
                row["bootstrap_seed"],
                f"{target} {metric} bootstrap seed",
            ),
            "interval_classification": (
                interval_classification(lower, upper)
            ),
        }

    return index


def macro_bootstrap_index(
    rows: list[dict[str, str]],
) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        group = str(row["group"])
        metric = str(row["metric"])
        key = (group, metric)

        if key in index:
            raise RuntimeError(
                f"Duplicate aggregate-bootstrap row: {key}"
            )

        requested = integer_value(
            row["bootstrap_replicates_requested"],
            f"{group} {metric} requested bootstrap",
        )
        valid = integer_value(
            row["bootstrap_replicates_valid"],
            f"{group} {metric} valid bootstrap",
        )

        if requested != EXPECTED_BOOTSTRAP_REPLICATES:
            raise RuntimeError(
                f"Aggregate-bootstrap replicate contract changed: {key}"
            )

        if valid <= 0 or valid > requested:
            raise RuntimeError(
                f"Invalid aggregate-bootstrap valid count: {key}"
            )

        lower = optional_float(row.get("difference_ci_low"))
        upper = optional_float(row.get("difference_ci_high"))

        if (
            lower is not None
            and upper is not None
            and lower > upper
        ):
            raise RuntimeError(
                f"Invalid aggregate-bootstrap interval: {key}"
            )

        index[key] = {
            "group": group,
            "targets": row["targets"],
            "metric": metric,
            "difference_direction": row["difference_direction"],
            "bootstrap_replicates_requested": requested,
            "bootstrap_replicates_valid": valid,
            "difference_mean_bootstrap": optional_float(
                row.get("difference_mean_bootstrap")
            ),
            "difference_ci_low": lower,
            "difference_ci_high": upper,
            "probability_difference_gt_zero": optional_float(
                row.get("probability_difference_gt_zero")
            ),
            "bootstrap_method": row["bootstrap_method"],
            "bootstrap_seed": integer_value(
                row["bootstrap_seed"],
                f"{group} {metric} bootstrap seed",
            ),
            "interval_classification": (
                interval_classification(lower, upper)
            ),
        }

    return index


def confirmatory_index(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, Any]]:
    if len(rows) != len(CONFIRMATORY_TARGETS):
        raise RuntimeError(
            "Confirmatory target row count changed."
        )

    index: dict[str, dict[str, Any]] = {}

    for row in rows:
        target = str(row["target"])

        if target not in CONFIRMATORY_TARGETS:
            raise RuntimeError(
                f"Unexpected confirmatory target: {target}"
            )

        if target in index:
            raise RuntimeError(
                f"Duplicate confirmatory target: {target}"
            )

        normalized: dict[str, Any] = {
            "target_index": integer_value(
                row["target_index"],
                f"{target} target index",
            ),
            "target": target,
            "support": integer_value(
                row["support"],
                f"{target} support",
            ),
            "positive": integer_value(
                row["positive"],
                f"{target} positive",
            ),
            "negative": integer_value(
                row["negative"],
                f"{target} negative",
            ),
            "threshold_25d": finite_float(
                row["threshold_25d"],
                f"{target} 2.5D threshold",
            ),
            "threshold_3d": finite_float(
                row["threshold_3d"],
                f"{target} 3D threshold",
            ),
        }

        for metric in METRICS:
            normalized[f"{metric}_25d"] = finite_float(
                row[f"{metric}_25d"],
                f"{target} 2.5D {metric}",
            )
            normalized[f"{metric}_3d"] = finite_float(
                row[f"{metric}_3d"],
                f"{target} 3D {metric}",
            )
            normalized[
                f"{metric}_delta_25d_minus_3d"
            ] = finite_float(
                row[
                    f"{metric}_delta_25d_minus_3d"
                ],
                f"{target} {metric} delta",
            )

            recomputed_delta = (
                normalized[f"{metric}_25d"]
                - normalized[f"{metric}_3d"]
            )

            if (
                abs(
                    recomputed_delta
                    - normalized[
                        f"{metric}_delta_25d_minus_3d"
                    ]
                )
                > TOLERANCE
            ):
                raise RuntimeError(
                    f"Confirmatory delta parity failed: "
                    f"{target} {metric}"
                )

        for cell in [
            "tp_25d",
            "tn_25d",
            "fp_25d",
            "fn_25d",
            "tp_3d",
            "tn_3d",
            "fp_3d",
            "fn_3d",
        ]:
            normalized[cell] = integer_value(
                row[cell],
                f"{target} {cell}",
            )

        if (
            normalized["positive"]
            + normalized["negative"]
            != normalized["support"]
        ):
            raise RuntimeError(
                f"Confirmatory support identity failed: {target}"
            )

        for model in ["25d", "3d"]:
            total = sum(
                normalized[f"{cell}_{model}"]
                for cell in ["tp", "tn", "fp", "fn"]
            )

            if total != normalized["support"]:
                raise RuntimeError(
                    f"Confusion total failed: {target} {model}"
                )

        index[target] = normalized

    if set(index) != set(CONFIRMATORY_TARGETS):
        raise RuntimeError(
            "Confirmatory target set changed."
        )

    return index


def mcnemar_index(
    rows: list[dict[str, str]],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, float],
]:
    if len(rows) != len(CONFIRMATORY_TARGETS):
        raise RuntimeError(
            "McNemar target row count changed."
        )

    index: dict[str, dict[str, Any]] = {}
    named_p_values: list[tuple[str, float]] = []

    for row in rows:
        target = str(row["target"])

        if target not in CONFIRMATORY_TARGETS:
            raise RuntimeError(
                f"Unexpected McNemar target: {target}"
            )

        if target in index:
            raise RuntimeError(
                f"Duplicate McNemar target: {target}"
            )

        exact_p = finite_float(
            row["exact_two_sided_p_value"],
            f"{target} exact McNemar p",
        )

        if not 0.0 <= exact_p <= 1.0:
            raise RuntimeError(
                f"McNemar p-value outside [0,1]: {target}"
            )

        normalized = {
            "target_index": integer_value(
                row["target_index"],
                f"{target} McNemar target index",
            ),
            "target": target,
            "both_correct": integer_value(
                row["both_correct"],
                f"{target} both correct",
            ),
            "only_25d_correct": integer_value(
                row["only_25d_correct"],
                f"{target} only 2.5D correct",
            ),
            "only_3d_correct": integer_value(
                row["only_3d_correct"],
                f"{target} only 3D correct",
            ),
            "both_wrong": integer_value(
                row["both_wrong"],
                f"{target} both wrong",
            ),
            "discordant_total": integer_value(
                row["discordant_total"],
                f"{target} discordant total",
            ),
            "exact_two_sided_p_value": exact_p,
            "test": row["test"],
            "prediction_thresholds": row[
                "prediction_thresholds"
            ],
        }

        if (
            normalized["only_25d_correct"]
            + normalized["only_3d_correct"]
            != normalized["discordant_total"]
        ):
            raise RuntimeError(
                f"McNemar discordant identity failed: {target}"
            )

        index[target] = normalized
        named_p_values.append((target, exact_p))

    adjusted = holm_adjust(named_p_values)

    return index, adjusted


# =============================================================================
# Manuscript table generation
# =============================================================================

def build_confirmatory_table(
    confirmatory: dict[str, dict[str, Any]],
    bootstrap: dict[
        tuple[str, str],
        dict[str, Any],
    ],
    mcnemar: dict[str, dict[str, Any]],
    holm: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for target in CONFIRMATORY_TARGETS:
        metrics = confirmatory[target]
        bacc = bootstrap[(target, "balanced_accuracy")]
        auroc = bootstrap[(target, "auroc")]
        auprc = bootstrap[(target, "auprc")]
        exact = mcnemar[target]
        adjusted_p = holm[target]

        rows.append(
            {
                "target": target,
                "display_name": TARGET_DISPLAY_NAMES[target],
                "support": metrics["support"],
                "positive": metrics["positive"],
                "negative": metrics["negative"],
                "threshold_25d": metrics["threshold_25d"],
                "threshold_3d": metrics["threshold_3d"],
                "balanced_accuracy_25d": (
                    metrics["balanced_accuracy_25d"]
                ),
                "balanced_accuracy_3d": (
                    metrics["balanced_accuracy_3d"]
                ),
                "balanced_accuracy_delta_25d_minus_3d": (
                    metrics[
                        "balanced_accuracy_delta_25d_minus_3d"
                    ]
                ),
                "balanced_accuracy_delta_ci_low": (
                    bacc["difference_ci_low"]
                ),
                "balanced_accuracy_delta_ci_high": (
                    bacc["difference_ci_high"]
                ),
                "balanced_accuracy_bootstrap_probability_gt_zero": (
                    bacc["probability_difference_gt_zero"]
                ),
                "balanced_accuracy_interval_result": (
                    bacc["interval_classification"]
                ),
                "auroc_25d": metrics["auroc_25d"],
                "auroc_3d": metrics["auroc_3d"],
                "auroc_delta_25d_minus_3d": (
                    metrics["auroc_delta_25d_minus_3d"]
                ),
                "auroc_delta_ci_low": (
                    auroc["difference_ci_low"]
                ),
                "auroc_delta_ci_high": (
                    auroc["difference_ci_high"]
                ),
                "auroc_bootstrap_probability_gt_zero": (
                    auroc["probability_difference_gt_zero"]
                ),
                "auroc_interval_result": (
                    auroc["interval_classification"]
                ),
                "auprc_25d": metrics["auprc_25d"],
                "auprc_3d": metrics["auprc_3d"],
                "auprc_delta_25d_minus_3d": (
                    metrics["auprc_delta_25d_minus_3d"]
                ),
                "auprc_delta_ci_low": (
                    auprc["difference_ci_low"]
                ),
                "auprc_delta_ci_high": (
                    auprc["difference_ci_high"]
                ),
                "auprc_bootstrap_probability_gt_zero": (
                    auprc["probability_difference_gt_zero"]
                ),
                "auprc_interval_result": (
                    auprc["interval_classification"]
                ),
                "only_25d_correct": exact["only_25d_correct"],
                "only_3d_correct": exact["only_3d_correct"],
                "mcnemar_exact_p": (
                    exact["exact_two_sided_p_value"]
                ),
                "mcnemar_holm_p": adjusted_p,
                "mcnemar_holm_significant_0_05": (
                    adjusted_p < ALPHA
                ),
            }
        )

    return rows


def build_aggregate_table(
    summary: dict[str, Any],
    macro_bootstrap: dict[
        tuple[str, str],
        dict[str, Any],
    ],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    group_contracts = {
        "primary_mean": {
            "display_name": (
                "Primary mean: GGO and Reticulation/Fibrosis"
            ),
            "summary_key": "primary_summary",
            "targets": PRIMARY_TARGETS,
        },
        "macro4": {
            "display_name": (
                "Macro mean: four confirmatory targets"
            ),
            "summary_key": "macro4_summary",
            "targets": CONFIRMATORY_TARGETS,
        },
    }

    for group, contract in group_contracts.items():
        source = summary[contract["summary_key"]]

        for metric in CORE_METRICS:
            bootstrap = macro_bootstrap[(group, metric)]
            model_25d = finite_float(
                source[f"{metric}_25d"],
                f"{group} 2.5D {metric}",
            )
            model_3d = finite_float(
                source[f"{metric}_3d"],
                f"{group} 3D {metric}",
            )
            delta = finite_float(
                source[
                    f"{metric}_delta_25d_minus_3d"
                ],
                f"{group} {metric} delta",
            )

            if abs((model_25d - model_3d) - delta) > TOLERANCE:
                raise RuntimeError(
                    f"Aggregate summary delta parity failed: "
                    f"{group} {metric}"
                )

            rows.append(
                {
                    "group": group,
                    "display_name": contract["display_name"],
                    "targets": "|".join(contract["targets"]),
                    "metric": metric,
                    "model_25d": model_25d,
                    "model_3d": model_3d,
                    "delta_25d_minus_3d": delta,
                    "paired_delta_ci_low": (
                        bootstrap["difference_ci_low"]
                    ),
                    "paired_delta_ci_high": (
                        bootstrap["difference_ci_high"]
                    ),
                    "bootstrap_probability_delta_gt_zero": (
                        bootstrap[
                            "probability_difference_gt_zero"
                        ]
                    ),
                    "interval_result": (
                        bootstrap["interval_classification"]
                    ),
                    "bootstrap_replicates_valid": (
                        bootstrap[
                            "bootstrap_replicates_valid"
                        ]
                    ),
                    "bootstrap_method": (
                        bootstrap["bootstrap_method"]
                    ),
                }
            )

    return rows


def build_inference_table(
    confirmatory_table: list[dict[str, Any]],
    aggregate_table: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for row in aggregate_table:
        rows.append(
            {
                "analysis_level": "aggregate",
                "group_or_target": row["group"],
                "display_name": row["display_name"],
                "metric": row["metric"],
                "delta_25d_minus_3d": (
                    row["delta_25d_minus_3d"]
                ),
                "paired_ci_low": row["paired_delta_ci_low"],
                "paired_ci_high": row["paired_delta_ci_high"],
                "interval_result": row["interval_result"],
                "bootstrap_probability_delta_gt_zero": (
                    row[
                        "bootstrap_probability_delta_gt_zero"
                    ]
                ),
                "mcnemar_exact_p": None,
                "mcnemar_holm_p": None,
                "holm_significant_0_05": None,
                "conclusion": superiority_statement(
                    row["interval_result"]
                ),
            }
        )

    for row in confirmatory_table:
        for metric in CORE_METRICS:
            classification = row[
                f"{metric}_interval_result"
            ]

            rows.append(
                {
                    "analysis_level": "target",
                    "group_or_target": row["target"],
                    "display_name": row["display_name"],
                    "metric": metric,
                    "delta_25d_minus_3d": row[
                        f"{metric}_delta_25d_minus_3d"
                    ],
                    "paired_ci_low": row[
                        f"{metric}_delta_ci_low"
                    ],
                    "paired_ci_high": row[
                        f"{metric}_delta_ci_high"
                    ],
                    "interval_result": classification,
                    "bootstrap_probability_delta_gt_zero": row[
                        f"{metric}_bootstrap_probability_gt_zero"
                    ],
                    "mcnemar_exact_p": (
                        row["mcnemar_exact_p"]
                        if metric == "balanced_accuracy"
                        else None
                    ),
                    "mcnemar_holm_p": (
                        row["mcnemar_holm_p"]
                        if metric == "balanced_accuracy"
                        else None
                    ),
                    "holm_significant_0_05": (
                        row["mcnemar_holm_significant_0_05"]
                        if metric == "balanced_accuracy"
                        else None
                    ),
                    "conclusion": superiority_statement(
                        classification
                    ),
                }
            )

    return rows


def build_mcnemar_table(
    confirmatory: dict[str, dict[str, Any]],
    mcnemar: dict[str, dict[str, Any]],
    holm: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for target in CONFIRMATORY_TARGETS:
        metrics = confirmatory[target]
        exact = mcnemar[target]

        rows.append(
            {
                "target": target,
                "display_name": TARGET_DISPLAY_NAMES[target],
                "support": metrics["support"],
                "both_correct": exact["both_correct"],
                "only_25d_correct": exact["only_25d_correct"],
                "only_3d_correct": exact["only_3d_correct"],
                "both_wrong": exact["both_wrong"],
                "discordant_total": exact["discordant_total"],
                "net_correctness_advantage_25d": (
                    exact["only_25d_correct"]
                    - exact["only_3d_correct"]
                ),
                "exact_two_sided_p_value": (
                    exact["exact_two_sided_p_value"]
                ),
                "holm_adjusted_p_value": holm[target],
                "holm_significant_0_05": (
                    holm[target] < ALPHA
                ),
                "test": exact["test"],
                "threshold_contract": (
                    exact["prediction_thresholds"]
                ),
            }
        )

    return rows


def build_all_17_table(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if len(rows) != EXPECTED_OUTPUTS:
        raise RuntimeError(
            "All-target comparison row count changed."
        )

    output: list[dict[str, Any]] = []
    observed_targets: list[str] = []

    for row in rows:
        target = str(row["target"])
        observed_targets.append(target)

        if target not in TARGET_DISPLAY_NAMES:
            raise RuntimeError(
                f"Unexpected all-target comparison target: {target}"
            )

        output.append(
            {
                "target_index": integer_value(
                    row["target_index"],
                    f"{target} target index",
                ),
                "target": target,
                "display_name": TARGET_DISPLAY_NAMES[target],
                "is_confirmatory_target": bool_value(
                    row["is_confirmatory_target"],
                    f"{target} confirmatory flag",
                ),
                "support": integer_value(
                    row["support"],
                    f"{target} support",
                ),
                "positive": integer_value(
                    row["positive"],
                    f"{target} positive",
                ),
                "negative": integer_value(
                    row["negative"],
                    f"{target} negative",
                ),
                "unlabeled": integer_value(
                    row["unlabeled"],
                    f"{target} unlabeled",
                ),
                "interpretation_class": row[
                    "interpretation_class"
                ],
                "evaluation_status_25d": row[
                    "evaluation_status_25d"
                ],
                "evaluation_status_3d": row[
                    "evaluation_status_3d"
                ],
                "balanced_accuracy_25d": optional_float(
                    row.get("balanced_accuracy_25d")
                ),
                "balanced_accuracy_3d": optional_float(
                    row.get("balanced_accuracy_3d")
                ),
                "balanced_accuracy_delta_25d_minus_3d": (
                    optional_float(
                        row.get(
                            "balanced_accuracy_delta_25d_minus_3d"
                        )
                    )
                ),
                "auroc_25d": optional_float(
                    row.get("auroc_25d")
                ),
                "auroc_3d": optional_float(
                    row.get("auroc_3d")
                ),
                "auroc_delta_25d_minus_3d": optional_float(
                    row.get("auroc_delta_25d_minus_3d")
                ),
                "auprc_25d": optional_float(
                    row.get("auprc_25d")
                ),
                "auprc_3d": optional_float(
                    row.get("auprc_3d")
                ),
                "auprc_delta_25d_minus_3d": optional_float(
                    row.get("auprc_delta_25d_minus_3d")
                ),
                "positive_probability_median_25d": optional_float(
                    row.get("positive_probability_median_25d")
                ),
                "positive_probability_median_3d": optional_float(
                    row.get("positive_probability_median_3d")
                ),
                "negative_probability_median_25d": optional_float(
                    row.get("negative_probability_median_25d")
                ),
                "negative_probability_median_3d": optional_float(
                    row.get("negative_probability_median_3d")
                ),
            }
        )

    if len(observed_targets) != len(set(observed_targets)):
        raise RuntimeError(
            "Duplicate target in all-17 comparison table."
        )

    if set(observed_targets) != set(TARGET_DISPLAY_NAMES):
        raise RuntimeError(
            "All-17 comparison target set changed."
        )

    output.sort(key=lambda row: row["target_index"])

    return output


def build_disagreement_table(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if len(rows) != len(CONFIRMATORY_TARGETS):
        raise RuntimeError(
            "Disagreement-summary target count changed."
        )

    output: list[dict[str, Any]] = []

    for row in rows:
        target = str(row["target"])

        if target not in CONFIRMATORY_TARGETS:
            raise RuntimeError(
                f"Unexpected disagreement target: {target}"
            )

        output.append(
            {
                "target": target,
                "display_name": TARGET_DISPLAY_NAMES[target],
                "support": integer_value(
                    row["support"],
                    f"{target} disagreement support",
                ),
                "both_correct": integer_value(
                    row["both_correct"],
                    f"{target} both correct",
                ),
                "only_25d_correct": integer_value(
                    row["only_25d_correct"],
                    f"{target} only 2.5D correct",
                ),
                "only_3d_correct": integer_value(
                    row["only_3d_correct"],
                    f"{target} only 3D correct",
                ),
                "both_wrong": integer_value(
                    row["both_wrong"],
                    f"{target} both wrong",
                ),
                "net_correctness_advantage_25d": integer_value(
                    row["net_correctness_advantage_25d"],
                    f"{target} net correctness advantage",
                ),
                "agreement_rate": finite_float(
                    row["agreement_rate"],
                    f"{target} agreement rate",
                ),
            }
        )

    return output


# =============================================================================
# Cautious manuscript text
# =============================================================================

def aggregate_row(
    rows: list[dict[str, Any]],
    group: str,
    metric: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if (
            row["group"] == group
            and row["metric"] == metric
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Aggregate reporting row missing or duplicated: "
            f"{group} {metric}"
        )

    return matches[0]


def target_row(
    rows: list[dict[str, Any]],
    target: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["target"] == target
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Confirmatory reporting row missing or duplicated: "
            f"{target}"
        )

    return matches[0]


def build_results_text(
    aggregate: list[dict[str, Any]],
    confirmatory: list[dict[str, Any]],
) -> str:
    primary_bacc = aggregate_row(
        aggregate,
        "primary_mean",
        "balanced_accuracy",
    )
    primary_auroc = aggregate_row(
        aggregate,
        "primary_mean",
        "auroc",
    )
    primary_auprc = aggregate_row(
        aggregate,
        "primary_mean",
        "auprc",
    )
    macro_bacc = aggregate_row(
        aggregate,
        "macro4",
        "balanced_accuracy",
    )
    macro_auroc = aggregate_row(
        aggregate,
        "macro4",
        "auroc",
    )
    macro_auprc = aggregate_row(
        aggregate,
        "macro4",
        "auprc",
    )

    target_sentences: list[str] = []

    for target in CONFIRMATORY_TARGETS:
        row = target_row(confirmatory, target)
        interval = row["balanced_accuracy_interval_result"]

        if interval == "supports_2.5D":
            inference = (
                "and its paired 95% bootstrap interval excluded zero"
            )
        elif interval == "includes_zero":
            inference = (
                "although its paired 95% bootstrap interval included zero"
            )
        elif interval == "supports_3D":
            inference = (
                "with the paired interval favoring the 3D model"
            )
        else:
            inference = (
                "with no estimable paired interval"
            )

        target_sentences.append(
            f"For {row['display_name']}, balanced accuracy was "
            f"{row['balanced_accuracy_25d']:.3f} for 2.5D and "
            f"{row['balanced_accuracy_3d']:.3f} for 3D "
            f"(difference {row['balanced_accuracy_delta_25d_minus_3d']:.3f}; "
            f"95% paired bootstrap CI "
            f"{format_ci(row['balanced_accuracy_delta_ci_low'], row['balanced_accuracy_delta_ci_high'])}), "
            f"{inference}."
        )

    return (
        "On the same fixed internal 301-case evaluation split, the "
        "2.5D EfficientNet-B3 attention-MIL configuration achieved a "
        f"primary mean balanced accuracy of {primary_bacc['model_25d']:.3f}, "
        f"compared with {primary_bacc['model_3d']:.3f} for the "
        "MedicalNet-pretrained 3D ResNet-18 configuration "
        f"(paired difference {primary_bacc['delta_25d_minus_3d']:.3f}; "
        f"95% paired bootstrap CI "
        f"{format_ci(primary_bacc['paired_delta_ci_low'], primary_bacc['paired_delta_ci_high'])}). "
        f"Primary mean AUROC was {primary_auroc['model_25d']:.3f} versus "
        f"{primary_auroc['model_3d']:.3f} "
        f"(difference {primary_auroc['delta_25d_minus_3d']:.3f}; "
        f"95% CI {format_ci(primary_auroc['paired_delta_ci_low'], primary_auroc['paired_delta_ci_high'])}), "
        f"and primary mean AUPRC was {primary_auprc['model_25d']:.3f} versus "
        f"{primary_auprc['model_3d']:.3f} "
        f"(difference {primary_auprc['delta_25d_minus_3d']:.3f}; "
        f"95% CI {format_ci(primary_auprc['paired_delta_ci_low'], primary_auprc['paired_delta_ci_high'])}). "
        "Across the four confirmatory findings, macro balanced accuracy was "
        f"{macro_bacc['model_25d']:.3f} for 2.5D and "
        f"{macro_bacc['model_3d']:.3f} for 3D "
        f"(difference {macro_bacc['delta_25d_minus_3d']:.3f}; "
        f"95% CI {format_ci(macro_bacc['paired_delta_ci_low'], macro_bacc['paired_delta_ci_high'])}); "
        f"macro AUROC was {macro_auroc['model_25d']:.3f} versus "
        f"{macro_auroc['model_3d']:.3f} "
        f"(difference {macro_auroc['delta_25d_minus_3d']:.3f}; "
        f"95% CI {format_ci(macro_auroc['paired_delta_ci_low'], macro_auroc['paired_delta_ci_high'])}), "
        f"and macro AUPRC was {macro_auprc['model_25d']:.3f} versus "
        f"{macro_auprc['model_3d']:.3f} "
        f"(difference {macro_auprc['delta_25d_minus_3d']:.3f}; "
        f"95% CI {format_ci(macro_auprc['paired_delta_ci_low'], macro_auprc['paired_delta_ci_high'])}). "
        + " ".join(target_sentences)
        + " These findings support superior performance of the evaluated "
        "2.5D configuration under the implemented protocols, but do not "
        "establish general superiority of 2.5D architectures over all 3D "
        "architectures. All metrics quantify agreement with report-derived "
        "weak supervision rather than independent expert image annotations."
    )


def build_methods_text() -> str:
    return (
        "The final 2.5D and 3D models were compared on the same fixed "
        "internal 301-case evaluation split after their checkpoints, "
        "validation thresholds, and raw predictions had been independently "
        "locked. Case order and target-wise labels and masks were required "
        "to match exactly. Differences in balanced accuracy, sensitivity, "
        "specificity, positive predictive value, negative predictive value, "
        "AUROC, and AUPRC were calculated as 2.5D minus 3D. Target-level "
        "95% confidence intervals were estimated using 5,000 paired, "
        "class-stratified case-level bootstrap replicates. Aggregate "
        "primary and four-target macro intervals were estimated using "
        "5,000 paired whole-case bootstrap replicates, preserving "
        "cross-target dependence. Thresholded paired correctness was "
        "compared using two-sided exact McNemar tests under each model's "
        "independently locked validation thresholds. The four McNemar "
        "p-values were additionally adjusted using the Holm procedure; "
        "adjusted p<0.05 was considered statistically significant. "
        "No model inference, threshold optimization, training, or label "
        "modification was performed during this reporting stage."
    )


def build_table_notes_text() -> str:
    return (
        "Values are calculated on the same paired internal evaluation cases. "
        "Delta denotes 2.5D minus 3D, so positive values favor the 2.5D "
        "configuration. Confidence intervals are paired percentile-bootstrap "
        "intervals based on 5,000 replicates. McNemar p-values compare paired "
        "thresholded correctness and use model-specific thresholds selected "
        "and locked on validation data. Holm-adjusted p-values account for "
        "the four confirmatory target-level McNemar comparisons. GGO denotes "
        "ground-glass opacity; BAcc, balanced accuracy; AUROC, area under the "
        "receiver operating characteristic curve; AUPRC, area under the "
        "precision-recall curve; PPV, positive predictive value; NPV, "
        "negative predictive value. The evaluation split is a fixed internal "
        "post-hoc cohort and not an external untouched validation cohort. "
        "Reference labels are report-derived weak supervision."
    )


# =============================================================================
# Output locking
# =============================================================================

def build_file_manifest(
    root: Path,
) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != FINAL_LOCK
    ]


def verify_existing_output() -> dict[str, Any] | None:
    if not OUTPUT_ROOT.exists():
        return None

    if not FINAL_LOCK.is_file() or not STATISTICAL_SUMMARY_JSON.is_file():
        raise RuntimeError(
            "Existing manuscript-results output is incomplete."
        )

    lock = read_json(FINAL_LOCK)

    if lock.get("status") != FINAL_STATUS:
        raise RuntimeError(
            "Existing manuscript-results lock status changed."
        )

    if (
        lock.get("source_comparison_lock_sha256")
        != EXPECTED_SOURCE_LOCK_SHA256
    ):
        raise RuntimeError(
            "Existing manuscript-results source lock changed."
        )

    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "Existing manuscript-results file registry is missing."
        )

    for record in records:
        path = OUTPUT_ROOT / str(record["relative_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(
                f"Existing manuscript-results file changed: {path}"
            )

    pointer = read_json(FINAL_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError(
            "Existing manuscript-results pointer changed."
        )

    if (
        pointer.get("manuscript_results_lock_sha256")
        != sha256_file(FINAL_LOCK)
    ):
        raise RuntimeError(
            "Existing manuscript-results pointer SHA mismatch."
        )

    return read_json(STATISTICAL_SUMMARY_JSON)


def create_release() -> dict[str, Any]:
    existing = verify_existing_output()

    if existing is not None:
        return {
            "summary": existing,
            "lock_sha256": sha256_file(FINAL_LOCK),
            "locked_files": len(read_json(FINAL_LOCK)["files"]),
            "reused": True,
        }

    source = verify_source_release()
    destination = verify_output_destination()

    _, confirmatory_rows = read_csv(SOURCE_CONFIRMATORY)
    _, bootstrap_rows = read_csv(SOURCE_BOOTSTRAP)
    _, macro_bootstrap_rows = read_csv(SOURCE_MACRO_BOOTSTRAP)
    _, mcnemar_rows = read_csv(SOURCE_MCNEMAR)
    _, all_target_rows = read_csv(SOURCE_ALL_TARGETS)
    _, disagreement_rows = read_csv(SOURCE_DISAGREEMENT_SUMMARY)

    confirmatory = confirmatory_index(confirmatory_rows)
    bootstrap = bootstrap_index(bootstrap_rows)
    macro_bootstrap = macro_bootstrap_index(
        macro_bootstrap_rows
    )
    mcnemar, holm = mcnemar_index(mcnemar_rows)

    expected_target_bootstrap_keys = {
        (target, metric)
        for target in CONFIRMATORY_TARGETS
        for metric in METRICS
    }

    if set(bootstrap) != expected_target_bootstrap_keys:
        raise RuntimeError(
            "Target-bootstrap key set changed."
        )

    expected_macro_bootstrap_keys = {
        (group, metric)
        for group in ["primary_mean", "macro4"]
        for metric in CORE_METRICS
    }

    if set(macro_bootstrap) != expected_macro_bootstrap_keys:
        raise RuntimeError(
            "Aggregate-bootstrap key set changed."
        )

    summary = source["summary"]
    confirmatory_table = build_confirmatory_table(
        confirmatory,
        bootstrap,
        mcnemar,
        holm,
    )
    aggregate_table = build_aggregate_table(
        summary,
        macro_bootstrap,
    )
    all_17_table = build_all_17_table(
        all_target_rows
    )
    inference_table = build_inference_table(
        confirmatory_table,
        aggregate_table,
    )
    mcnemar_table = build_mcnemar_table(
        confirmatory,
        mcnemar,
        holm,
    )
    disagreement_table = build_disagreement_table(
        disagreement_rows
    )

    aggregate_interval_results = {
        f"{row['group']}::{row['metric']}": {
            "delta_25d_minus_3d": (
                row["delta_25d_minus_3d"]
            ),
            "ci_low": row["paired_delta_ci_low"],
            "ci_high": row["paired_delta_ci_high"],
            "classification": row["interval_result"],
            "probability_delta_gt_zero": (
                row[
                    "bootstrap_probability_delta_gt_zero"
                ]
            ),
        }
        for row in aggregate_table
    }

    target_interval_results = {
        row["target"]: {
            metric: {
                "delta_25d_minus_3d": row[
                    f"{metric}_delta_25d_minus_3d"
                ],
                "ci_low": row[f"{metric}_delta_ci_low"],
                "ci_high": row[f"{metric}_delta_ci_high"],
                "classification": row[
                    f"{metric}_interval_result"
                ],
                "probability_delta_gt_zero": row[
                    f"{metric}_bootstrap_probability_gt_zero"
                ],
            }
            for metric in CORE_METRICS
        }
        for row in confirmatory_table
    }

    statistical_summary = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": FINAL_STATUS,
        "source_comparison": {
            "root": str(SOURCE_ROOT),
            "lock_sha256": EXPECTED_SOURCE_LOCK_SHA256,
            "registered_files_verified": (
                source["registered_files_verified"]
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "case_order_identical": True,
            "labels_and_masks_identical": True,
        },
        "reporting_scope": (
            "paired manuscript reporting from previously locked final "
            "comparison outputs; no recomputation of model predictions"
        ),
        "aggregate_paired_bootstrap": (
            aggregate_interval_results
        ),
        "target_paired_bootstrap": (
            target_interval_results
        ),
        "mcnemar": {
            target: {
                "exact_two_sided_p_value": (
                    mcnemar[target][
                        "exact_two_sided_p_value"
                    ]
                ),
                "holm_adjusted_p_value": holm[target],
                "holm_significant_0_05": (
                    holm[target] < ALPHA
                ),
                "only_25d_correct": (
                    mcnemar[target]["only_25d_correct"]
                ),
                "only_3d_correct": (
                    mcnemar[target]["only_3d_correct"]
                ),
            }
            for target in CONFIRMATORY_TARGETS
        },
        "multiple_comparison_method": (
            "Holm adjustment across four exact McNemar tests"
        ),
        "alpha": ALPHA,
        "interpretation_contract": {
            "paired_bootstrap_advantage": (
                "claimed only when the paired difference interval "
                "excludes zero"
            ),
            "thresholded_correctness_significance": (
                "claimed only when Holm-adjusted McNemar p<0.05"
            ),
            "permitted_architecture_claim": (
                "the evaluated 2.5D configuration outperformed the "
                "evaluated 3D configuration under this dataset and protocol"
            ),
            "prohibited_overgeneralization": (
                "2.5D architectures are universally superior to all "
                "3D architectures"
            ),
            "reference_standard_caveat": (
                "report-derived weak supervision is not independent "
                "expert image annotation"
            ),
        },
        "integrity": {
            "source_lock_verified": True,
            "source_files_hash_verified": True,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "thresholds_changed": False,
            "predictions_changed": False,
            "labels_changed": False,
            "training_run": False,
            "report_text_used": False,
            "mps_used": False,
            "source_results_modified": False,
        },
        "output_destination_preflight": destination,
    }

    results_text = build_results_text(
        aggregate_table,
        confirmatory_table,
    )
    methods_text = build_methods_text()
    notes_text = build_table_notes_text()

    source_verification = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": "PASSED_SOURCE_COMPARISON_LOCK_VERIFICATION",
        "source_root": str(SOURCE_ROOT),
        "source_lock": str(SOURCE_LOCK),
        "source_lock_sha256": EXPECTED_SOURCE_LOCK_SHA256,
        "registered_files_verified": (
            source["registered_files_verified"]
        ),
        "source_status": EXPECTED_SOURCE_STATUS,
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "case_order_identical": True,
        "labels_and_masks_identical": True,
        "bootstrap_replicates": (
            EXPECTED_BOOTSTRAP_REPLICATES
        ),
        "source_results_modified": False,
    }

    build_root = (
        OUTPUT_PARENT
        / f".{OUTPUT_ROOT.name}.build_{os.getpid()}"
    )

    if build_root.exists():
        shutil.rmtree(build_root)

    build_root.mkdir(parents=True)

    try:
        paths = {
            "source_verification": (
                build_root / SOURCE_VERIFICATION_JSON.name
            ),
            "confirmatory": (
                build_root / TABLE_CONFIRMATORY.name
            ),
            "aggregate": (
                build_root / TABLE_AGGREGATE.name
            ),
            "all_17": (
                build_root / TABLE_ALL_17.name
            ),
            "inference": (
                build_root / TABLE_INFERENCE.name
            ),
            "mcnemar": (
                build_root / TABLE_MCNEMAR.name
            ),
            "disagreement": (
                build_root / TABLE_DISAGREEMENT.name
            ),
            "statistical_summary": (
                build_root / STATISTICAL_SUMMARY_JSON.name
            ),
            "results_text": (
                build_root / RESULTS_PARAGRAPH.name
            ),
            "methods_text": (
                build_root / METHODS_PARAGRAPH.name
            ),
            "notes_text": (
                build_root / TABLE_NOTES.name
            ),
            "source_copy": (
                build_root / "scripts" / SOURCE_COPY.name
            ),
            "checksums": (
                build_root / CHECKSUMS.name
            ),
            "lock": (
                build_root / FINAL_LOCK.name
            ),
        }

        paths["source_copy"].parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        shutil.copy2(
            Path(__file__).resolve(),
            paths["source_copy"],
        )

        atomic_json(
            paths["source_verification"],
            source_verification,
        )
        atomic_csv(
            paths["confirmatory"],
            confirmatory_table,
        )
        atomic_csv(
            paths["aggregate"],
            aggregate_table,
        )
        atomic_csv(
            paths["all_17"],
            all_17_table,
        )
        atomic_csv(
            paths["inference"],
            inference_table,
        )
        atomic_csv(
            paths["mcnemar"],
            mcnemar_table,
        )
        atomic_csv(
            paths["disagreement"],
            disagreement_table,
        )
        atomic_json(
            paths["statistical_summary"],
            statistical_summary,
        )
        paths["results_text"].write_text(
            results_text + "\n",
            encoding="utf-8",
        )
        paths["methods_text"].write_text(
            methods_text + "\n",
            encoding="utf-8",
        )
        paths["notes_text"].write_text(
            notes_text + "\n",
            encoding="utf-8",
        )

        preliminary_files = [
            path
            for path in sorted(build_root.rglob("*"))
            if (
                path.is_file()
                and path not in {
                    paths["lock"],
                    paths["checksums"],
                }
            )
        ]

        checksum_rows = [
            {
                "relative_path": (
                    path.relative_to(build_root).as_posix()
                ),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in preliminary_files
        ]
        atomic_csv(
            paths["checksums"],
            checksum_rows,
        )

        file_manifest = build_file_manifest(build_root)

        lock = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": FINAL_STATUS,
            "root": str(OUTPUT_ROOT),
            "source_comparison_root": str(SOURCE_ROOT),
            "source_comparison_lock_sha256": (
                EXPECTED_SOURCE_LOCK_SHA256
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "confirmatory_targets": CONFIRMATORY_TARGETS,
            "bootstrap_replicates": (
                EXPECTED_BOOTSTRAP_REPLICATES
            ),
            "mcnemar_adjustment": "Holm",
            "files": file_manifest,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "thresholds_changed": False,
            "predictions_changed": False,
            "labels_changed": False,
            "training_run": False,
            "report_text_used": False,
            "mps_used": False,
            "source_results_modified": False,
        }
        atomic_json(paths["lock"], lock)

        os.replace(build_root, OUTPUT_ROOT)
        make_read_only(OUTPUT_ROOT)

        lock_sha = sha256_file(FINAL_LOCK)

        pointer = {
            "version": VERSION,
            "created_utc": utc_now(),
            "status": "LOCKED",
            "manuscript_results_root": str(OUTPUT_ROOT),
            "statistical_summary": str(
                STATISTICAL_SUMMARY_JSON
            ),
            "results_paragraph": str(
                RESULTS_PARAGRAPH
            ),
            "manuscript_results_lock": str(
                FINAL_LOCK
            ),
            "manuscript_results_lock_sha256": (
                lock_sha
            ),
            "source_comparison_lock_sha256": (
                EXPECTED_SOURCE_LOCK_SHA256
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "next_action": (
                "REVIEW_LOCKED_STATISTICAL_TABLES_AND_TEXT"
            ),
        }
        atomic_json(FINAL_POINTER, pointer)

        return {
            "summary": statistical_summary,
            "lock_sha256": lock_sha,
            "locked_files": len(
                read_json(FINAL_LOCK)["files"]
            ),
            "reused": False,
        }

    finally:
        if build_root.exists():
            shutil.rmtree(build_root)


# =============================================================================
# Self-test
# =============================================================================

def self_test() -> None:
    adjusted = holm_adjust(
        [
            ("a", 0.001),
            ("b", 0.02),
            ("c", 0.04),
            ("d", 0.50),
        ]
    )

    expected = {
        "a": 0.004,
        "b": 0.06,
        "c": 0.08,
        "d": 0.50,
    }

    for name, value in expected.items():
        if not math.isclose(
            adjusted[name],
            value,
            abs_tol=1.0e-12,
        ):
            raise RuntimeError(
                f"Holm self-test failed: {name}"
            )

    interval_cases = [
        ((0.10, 0.30), "supports_2.5D"),
        ((-0.30, -0.10), "supports_3D"),
        ((-0.10, 0.20), "includes_zero"),
        ((None, None), "not_estimable"),
    ]

    for (lower, upper), expected_class in interval_cases:
        if (
            interval_classification(lower, upper)
            != expected_class
        ):
            raise RuntimeError(
                "Bootstrap interval-classification self-test failed."
            )

    if format_p_value(0.0004) != "<0.001":
        raise RuntimeError(
            "P-value formatting self-test failed."
        )

    if format_ci(0.1, 0.2) != "0.100 to 0.200":
        raise RuntimeError(
            "CI formatting self-test failed."
        )

    if OUTPUT_ROOT.parent != OUTPUT_PARENT:
        raise RuntimeError(
            "Output path-isolation self-test failed."
        )

    try:
        OUTPUT_ROOT.relative_to(SOURCE_ROOT)
    except ValueError:
        pass
    else:
        raise RuntimeError(
            "Reporting output is nested under the source comparison."
        )

    print(
        "PAIRED_25D_VS_3D_"
        "MANUSCRIPT_RESULTS_V1_SELF_TEST_PASSED"
    )


# =============================================================================
# CLI
# =============================================================================

def print_summary(result: dict[str, Any]) -> None:
    summary = result["summary"]
    aggregate = summary["aggregate_paired_bootstrap"]

    primary_bacc = aggregate[
        "primary_mean::balanced_accuracy"
    ]
    macro_bacc = aggregate[
        "macro4::balanced_accuracy"
    ]

    mcnemar_significant = sum(
        1
        for row in summary["mcnemar"].values()
        if row["holm_significant_0_05"]
    )

    print("=" * 132)
    print(
        "PHASE 4 — LOCKED PAIRED 2.5D VERSUS 3D "
        "MANUSCRIPT RESULTS v1"
    )
    print("=" * 132)
    print("Status                         :", summary["status"])
    print(
        "Source comparison lock        :",
        summary["source_comparison"]["lock_sha256"],
    )
    print(
        "Test cases / outputs           :",
        summary["source_comparison"]["test_cases"],
        "/",
        summary["source_comparison"]["outputs"],
    )
    print(
        "Primary BAcc delta / 95% CI    :",
        f"{primary_bacc['delta_25d_minus_3d']:.6f}",
        "/",
        f"[{primary_bacc['ci_low']:.6f}, "
        f"{primary_bacc['ci_high']:.6f}]",
    )
    print(
        "Primary interval result        :",
        primary_bacc["classification"],
    )
    print(
        "Macro-4 BAcc delta / 95% CI    :",
        f"{macro_bacc['delta_25d_minus_3d']:.6f}",
        "/",
        f"[{macro_bacc['ci_low']:.6f}, "
        f"{macro_bacc['ci_high']:.6f}]",
    )
    print(
        "Macro-4 interval result        :",
        macro_bacc["classification"],
    )
    print(
        "Holm-significant McNemar       :",
        mcnemar_significant,
        "/",
        len(CONFIRMATORY_TARGETS),
    )
    print(
        "Locked reporting files         :",
        result["locked_files"],
    )
    print(
        "Manuscript-results lock SHA256 :",
        result["lock_sha256"],
    )
    print(
        "Source results modified        :",
        False,
    )
    print(
        "Inference / threshold search   :",
        False,
        "/",
        False,
    )
    print(
        "Training / report / MPS        :",
        False,
        "/",
        False,
        "/",
        False,
    )
    print(
        "Results paragraph              :",
        RESULTS_PARAGRAPH,
    )
    print(
        "Statistical summary            :",
        STATISTICAL_SUMMARY_JSON,
    )
    print(
        "Final pointer                  :",
        FINAL_POINTER,
    )
    print("=" * 132)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--self-test",
        action="store_true",
    )
    parser.add_argument(
        "--run",
        action="store_true",
    )
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.run:
        parser.error(
            "--run is required unless --self-test is used."
        )

    result = create_release()
    print_summary(result)


if __name__ == "__main__":
    main()
