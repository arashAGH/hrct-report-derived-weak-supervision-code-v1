#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Locked paired 2.5D versus 3D manuscript integration v1.

This CPU-only reporting/formatting stage reads the already locked statistical
reporting release and creates manuscript-ready English prose and tables in CSV,
Markdown and LaTeX formats.

It does not:
- read HRCT images or report text;
- instantiate or run either model;
- recompute model predictions, metrics, bootstrap intervals or McNemar tests;
- change thresholds, labels, source results or checkpoints;
- train or use MPS.

Every source reporting file is SHA256-verified against the locked manifest
before any output is created.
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
# Immutable locked source
# =============================================================================

PROJECT_ROOT = project_root()
MODELING_ROOT = (
    PROJECT_ROOT
    / "phaze4"
    / "05_modeling_17active_v2"
)

SOURCE_PARENT = MODELING_ROOT / "11_manuscript_results"
SOURCE_ROOT = (
    SOURCE_PARENT
    / "paired_25d_vs_3d_statistical_reporting_v1"
)
SOURCE_POINTER = (
    SOURCE_PARENT
    / "CURRENT_LOCKED_PAIRED_25D_VS_3D_MANUSCRIPT_RESULTS.json"
)
SOURCE_LOCK = (
    SOURCE_ROOT
    / "PAIRED_25D_VS_3D_MANUSCRIPT_RESULTS_LOCK_MANIFEST_V1.json"
)

SOURCE_CONFIRMATORY = (
    SOURCE_ROOT
    / "table_confirmatory_paired_model_comparison_v1.csv"
)
SOURCE_AGGREGATE = (
    SOURCE_ROOT
    / "table_aggregate_paired_model_comparison_v1.csv"
)
SOURCE_ALL_17 = (
    SOURCE_ROOT
    / "table_supplementary_all_17_targets_v1.csv"
)
SOURCE_MCNEMAR = (
    SOURCE_ROOT
    / "table_mcnemar_exact_holm_v1.csv"
)
SOURCE_DISAGREEMENT = (
    SOURCE_ROOT
    / "table_paired_error_disagreement_v1.csv"
)
SOURCE_STATISTICAL_SUMMARY = (
    SOURCE_ROOT
    / "statistical_significance_summary_v1.json"
)
SOURCE_RESULTS_TEXT = (
    SOURCE_ROOT
    / "manuscript_results_paragraph_v1.txt"
)
SOURCE_METHODS_TEXT = (
    SOURCE_ROOT
    / "manuscript_statistical_methods_v1.txt"
)
SOURCE_TABLE_NOTES = (
    SOURCE_ROOT
    / "manuscript_table_notes_v1.txt"
)

EXPECTED_SOURCE_LOCK_SHA256 = (
    "dd9658c2319ba4e7ca91b3cf7c8be8a65155ebc8becd879cb9c2f75937591713"
)
EXPECTED_SOURCE_STATUS = (
    "LOCKED_PAIRED_25D_VS_3D_MANUSCRIPT_RESULTS_V1"
)
EXPECTED_COMPARISON_LOCK_SHA256 = (
    "11e5413e096d501c998a698fe75bfcd05eb4962d435c78ff5ae273dff062bc74"
)
EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17
EXPECTED_CONFIRMATORY = 4
EXPECTED_BOOTSTRAP_REPLICATES = 5000
EXPECTED_REGISTERED_FILES = 13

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

METRIC_DISPLAY = {
    "balanced_accuracy": "Balanced accuracy",
    "auroc": "AUROC",
    "auprc": "AUPRC",
}

INTERPRETATION_DISPLAY = {
    "confirmatory_paired": "Confirmatory paired",
    "exploratory_two_class": "Exploratory two-class",
    "positive_only_score_distribution": "Positive-only exploratory",
    "negative_only_score_distribution": "Negative-only exploratory",
    "no_supervised_test_comparison": "No supervised Test cases",
}


# =============================================================================
# Independent integration release
# =============================================================================

OUTPUT_PARENT = MODELING_ROOT / "12_manuscript_integration"
OUTPUT_ROOT = (
    OUTPUT_PARENT
    / "paired_25d_vs_3d_manuscript_integration_v1"
)

SOURCE_AUDIT_JSON = (
    OUTPUT_ROOT
    / "source_statistical_release_audit_v1.json"
)
RESULTS_FINAL_TXT = (
    OUTPUT_ROOT
    / "results_section_paired_25d_vs_3d_final_v1.txt"
)
RESULTS_FINAL_MD = (
    OUTPUT_ROOT
    / "results_section_paired_25d_vs_3d_final_v1.md"
)
METHODS_FINAL_TXT = (
    OUTPUT_ROOT
    / "statistical_analysis_methods_final_v1.txt"
)
INTEGRATION_MAP_TXT = (
    OUTPUT_ROOT
    / "manuscript_integration_map_v1.txt"
)
CLAIM_BOUNDARIES_TXT = (
    OUTPUT_ROOT
    / "scientific_claim_boundaries_v1.txt"
)
TABLE_NOTES_FINAL_TXT = (
    OUTPUT_ROOT
    / "table_notes_and_abbreviations_final_v1.txt"
)

TABLE_MAIN_CSV = (
    OUTPUT_ROOT
    / "table_main_aggregate_paired_comparison_v1.csv"
)
TABLE_MAIN_MD = (
    OUTPUT_ROOT
    / "table_main_aggregate_paired_comparison_v1.md"
)
TABLE_MAIN_TEX = (
    OUTPUT_ROOT
    / "table_main_aggregate_paired_comparison_v1.tex"
)

TABLE_CONFIRMATORY_CSV = (
    OUTPUT_ROOT
    / "table_confirmatory_target_comparison_v1.csv"
)
TABLE_CONFIRMATORY_MD = (
    OUTPUT_ROOT
    / "table_confirmatory_target_comparison_v1.md"
)
TABLE_CONFIRMATORY_TEX = (
    OUTPUT_ROOT
    / "table_confirmatory_target_comparison_v1.tex"
)

TABLE_MCNEMAR_CSV = (
    OUTPUT_ROOT
    / "table_paired_correctness_mcnemar_v1.csv"
)
TABLE_MCNEMAR_MD = (
    OUTPUT_ROOT
    / "table_paired_correctness_mcnemar_v1.md"
)
TABLE_MCNEMAR_TEX = (
    OUTPUT_ROOT
    / "table_paired_correctness_mcnemar_v1.tex"
)

TABLE_SUPPLEMENTARY_CSV = (
    OUTPUT_ROOT
    / "supplementary_table_all_17_outputs_v1.csv"
)
TABLE_SUPPLEMENTARY_MD = (
    OUTPUT_ROOT
    / "supplementary_table_all_17_outputs_v1.md"
)
TABLE_SUPPLEMENTARY_TEX = (
    OUTPUT_ROOT
    / "supplementary_table_all_17_outputs_v1.tex"
)

INTEGRATION_SUMMARY_JSON = (
    OUTPUT_ROOT
    / "manuscript_integration_summary_v1.json"
)
SOURCE_COPY = (
    OUTPUT_ROOT
    / "scripts"
    / Path(__file__).name
)
CHECKSUMS_CSV = (
    OUTPUT_ROOT
    / "manuscript_integration_sha256_v1.csv"
)
FINAL_LOCK = (
    OUTPUT_ROOT
    / "PAIRED_25D_VS_3D_MANUSCRIPT_INTEGRATION_LOCK_MANIFEST_V1.json"
)
FINAL_POINTER = (
    OUTPUT_PARENT
    / "CURRENT_LOCKED_PAIRED_25D_VS_3D_MANUSCRIPT_INTEGRATION.json"
)

VERSION = (
    "phase4_locked_paired_25d_vs_3d_"
    "manuscript_integration_v1"
)
FINAL_STATUS = (
    "LOCKED_PAIRED_25D_VS_3D_MANUSCRIPT_INTEGRATION_V1"
)

TOLERANCE = 5.0e-6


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
            f"Non-finite value for {label}: {result}"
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
            f"Non-integer value for {label}: {value!r}"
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

    raise RuntimeError(
        f"Invalid Boolean for {label}: {value!r}"
    )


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
                value,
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
        raise RuntimeError(f"Cannot write empty CSV: {path}")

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


def format_metric(
    value: float | None,
    digits: int = 3,
) -> str:
    if value is None:
        return "—"

    return f"{value:.{digits}f}"


def format_ci(
    lower: float | None,
    upper: float | None,
    digits: int = 3,
) -> str:
    if lower is None or upper is None:
        return "—"

    return (
        f"{lower:.{digits}f}–"
        f"{upper:.{digits}f}"
    )


def format_p(value: float | None) -> str:
    if value is None:
        return "—"

    if value < 0.001:
        return "<0.001"

    return f"{value:.3f}"


def escape_markdown(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def escape_latex(value: Any) -> str:
    text = str(value)

    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]

    for old, new in replacements:
        text = text.replace(old, new)

    return text


def markdown_table(
    headers: list[str],
    rows: list[list[Any]],
) -> str:
    header_line = "| " + " | ".join(
        escape_markdown(header)
        for header in headers
    ) + " |"
    separator = "| " + " | ".join(
        "---"
        for _ in headers
    ) + " |"
    body = [
        "| " + " | ".join(
            escape_markdown(value)
            for value in row
        ) + " |"
        for row in rows
    ]

    return "\n".join(
        [header_line, separator, *body]
    ) + "\n"


def latex_table(
    headers: list[str],
    rows: list[list[Any]],
    alignment: str,
    caption: str,
    label: str,
    footnote: str,
) -> str:
    if len(alignment) != len(headers):
        raise RuntimeError(
            "LaTeX alignment length differs from header count."
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + escape_latex(caption) + "}",
        r"\label{" + escape_latex(label) + "}",
        r"\begin{tabular}{" + alignment + "}",
        r"\hline",
        " & ".join(
            escape_latex(header)
            for header in headers
        ) + r" \\",
        r"\hline",
    ]

    for row in rows:
        lines.append(
            " & ".join(
                escape_latex(value)
                for value in row
            )
            + r" \\"
        )

    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\vspace{1mm}",
            r"\begin{minipage}{0.98\textwidth}",
            r"\footnotesize "
            + escape_latex(footnote),
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )

    return "\n".join(lines)


# =============================================================================
# Source verification
# =============================================================================

def verify_registered_source_files(
    lock: dict[str, Any],
) -> list[dict[str, Any]]:
    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "Source reporting file registry is missing."
        )

    if len(records) != EXPECTED_REGISTERED_FILES:
        raise RuntimeError(
            "Source reporting file count changed: "
            f"{len(records)} != {EXPECTED_REGISTERED_FILES}"
        )

    registered_paths: list[str] = []
    normalized: list[dict[str, Any]] = []

    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError(
                "Invalid source reporting file record."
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
                f"Unsafe source reporting file record: {record}"
            )

        path = SOURCE_ROOT / relative

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size

        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Locked source reporting file changed: "
                f"{relative_path}"
            )

        if (
            expected_bytes is not None
            and int(expected_bytes) != actual_bytes
        ):
            raise RuntimeError(
                f"Locked source reporting byte count changed: "
                f"{relative_path}"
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
            "Duplicate path in source reporting registry."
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
            "Source reporting registry differs from filesystem. "
            f"Missing={sorted(set(registered_paths) - actual_files)[:5]}; "
            f"unregistered={sorted(actual_files - set(registered_paths))[:5]}"
        )

    return normalized


def verify_source_release() -> dict[str, Any]:
    actual_lock_sha = sha256_file(SOURCE_LOCK)

    if actual_lock_sha != EXPECTED_SOURCE_LOCK_SHA256:
        raise RuntimeError(
            "Source manuscript-results lock SHA256 changed."
        )

    pointer = read_json(SOURCE_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError(
            "Source manuscript-results pointer is not LOCKED."
        )

    if (
        Path(
            str(
                pointer.get(
                    "manuscript_results_root",
                    "",
                )
            )
        )
        != SOURCE_ROOT
    ):
        raise RuntimeError(
            "Source manuscript-results root pointer changed."
        )

    if (
        Path(
            str(
                pointer.get(
                    "manuscript_results_lock",
                    "",
                )
            )
        )
        != SOURCE_LOCK
    ):
        raise RuntimeError(
            "Source manuscript-results lock path changed."
        )

    if (
        pointer.get(
            "manuscript_results_lock_sha256"
        )
        != EXPECTED_SOURCE_LOCK_SHA256
    ):
        raise RuntimeError(
            "Source manuscript-results pointer SHA changed."
        )

    lock = read_json(SOURCE_LOCK)

    expected_lock = {
        "status": EXPECTED_SOURCE_STATUS,
        "root": str(SOURCE_ROOT),
        "source_comparison_lock_sha256": (
            EXPECTED_COMPARISON_LOCK_SHA256
        ),
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "confirmatory_targets": CONFIRMATORY_TARGETS,
        "bootstrap_replicates": (
            EXPECTED_BOOTSTRAP_REPLICATES
        ),
        "mcnemar_adjustment": "Holm",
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

    for key, expected_value in expected_lock.items():
        if lock.get(key) != expected_value:
            raise RuntimeError(
                f"Source manuscript-results lock changed: {key}"
            )

    verified_files = verify_registered_source_files(lock)
    statistical_summary = read_json(
        SOURCE_STATISTICAL_SUMMARY
    )

    if (
        statistical_summary.get("status")
        != EXPECTED_SOURCE_STATUS
    ):
        raise RuntimeError(
            "Source statistical summary status changed."
        )

    source_comparison = statistical_summary.get(
        "source_comparison",
        {},
    )

    expected_source_comparison = {
        "lock_sha256": EXPECTED_COMPARISON_LOCK_SHA256,
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "case_order_identical": True,
        "labels_and_masks_identical": True,
    }

    for key, expected_value in expected_source_comparison.items():
        if source_comparison.get(key) != expected_value:
            raise RuntimeError(
                f"Source statistical comparison changed: {key}"
            )

    integrity = statistical_summary.get("integrity", {})

    expected_integrity = {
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
    }

    for key, expected_value in expected_integrity.items():
        if integrity.get(key) != expected_value:
            raise RuntimeError(
                f"Source statistical integrity changed: {key}"
            )

    return {
        "pointer": pointer,
        "lock": lock,
        "statistical_summary": statistical_summary,
        "source_lock_sha256": actual_lock_sha,
        "registered_files_verified": len(verified_files),
        "registered_files": verified_files,
    }


def verify_output_destination() -> dict[str, Any]:
    if OUTPUT_ROOT.exists():
        if (
            FINAL_LOCK.is_file()
            and INTEGRATION_SUMMARY_JSON.is_file()
        ):
            return {
                "status": (
                    "EXISTING_LOCKED_INTEGRATION_WILL_BE_VERIFIED"
                ),
                "output_root": str(OUTPUT_ROOT),
                "write_probe_created": False,
                "write_probe_removed": False,
            }

        raise RuntimeError(
            "An incomplete integration output exists and will not "
            f"be overwritten: {OUTPUT_ROOT}"
        )

    OUTPUT_PARENT.mkdir(parents=True, exist_ok=True)

    probe_root = OUTPUT_PARENT / (
        f".manuscript_integration_write_probe_{os.getpid()}"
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
            "manuscript-integration-write-probe\n",
            encoding="utf-8",
        )

        if (
            probe_file.read_text(encoding="utf-8")
            != "manuscript-integration-write-probe\n"
        ):
            raise RuntimeError(
                "Integration write-probe read-back failed."
            )
    finally:
        if probe_root.exists():
            shutil.rmtree(probe_root)
            removed = True

    if not created or not removed:
        raise RuntimeError(
            "Integration output write preflight failed."
        )

    return {
        "status": (
            "PASSED_MANUSCRIPT_INTEGRATION_OUTPUT_WRITE_PREFLIGHT"
        ),
        "output_root": str(OUTPUT_ROOT),
        "write_probe_created": True,
        "write_probe_removed": True,
    }


# =============================================================================
# Locked data normalization
# =============================================================================

def normalize_aggregate(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    expected_keys = {
        ("primary_mean", "balanced_accuracy"),
        ("primary_mean", "auroc"),
        ("primary_mean", "auprc"),
        ("macro4", "balanced_accuracy"),
        ("macro4", "auroc"),
        ("macro4", "auprc"),
    }
    normalized: list[dict[str, Any]] = []
    observed: set[tuple[str, str]] = set()

    for row in rows:
        group = str(row["group"])
        metric = str(row["metric"])
        key = (group, metric)

        if key in observed:
            raise RuntimeError(
                f"Duplicate aggregate row: {key}"
            )

        observed.add(key)

        model_25d = finite_float(
            row["model_25d"],
            f"{key} 2.5D",
        )
        model_3d = finite_float(
            row["model_3d"],
            f"{key} 3D",
        )
        delta = finite_float(
            row["delta_25d_minus_3d"],
            f"{key} delta",
        )
        ci_low = finite_float(
            row["paired_delta_ci_low"],
            f"{key} CI low",
        )
        ci_high = finite_float(
            row["paired_delta_ci_high"],
            f"{key} CI high",
        )
        valid_replicates = integer_value(
            row["bootstrap_replicates_valid"],
            f"{key} valid bootstrap",
        )

        if abs((model_25d - model_3d) - delta) > TOLERANCE:
            raise RuntimeError(
                f"Aggregate delta parity failed: {key}"
            )

        if ci_low > ci_high:
            raise RuntimeError(
                f"Aggregate CI order failed: {key}"
            )

        if valid_replicates <= 0:
            raise RuntimeError(
                f"Aggregate bootstrap count failed: {key}"
            )

        interval_result = str(row["interval_result"])

        if (
            interval_result == "supports_2.5D"
            and not ci_low > 0
        ):
            raise RuntimeError(
                f"Aggregate interval classification failed: {key}"
            )

        normalized.append(
            {
                "group": group,
                "display_name": row["display_name"],
                "targets": row["targets"],
                "metric": metric,
                "model_25d": model_25d,
                "model_3d": model_3d,
                "delta_25d_minus_3d": delta,
                "paired_delta_ci_low": ci_low,
                "paired_delta_ci_high": ci_high,
                "bootstrap_probability_delta_gt_zero": (
                    finite_float(
                        row[
                            "bootstrap_probability_delta_gt_zero"
                        ],
                        f"{key} bootstrap probability",
                    )
                ),
                "interval_result": interval_result,
                "bootstrap_replicates_valid": valid_replicates,
                "bootstrap_method": row["bootstrap_method"],
            }
        )

    if observed != expected_keys:
        raise RuntimeError(
            "Aggregate metric set changed."
        )

    group_order = {"primary_mean": 0, "macro4": 1}
    metric_order = {
        "balanced_accuracy": 0,
        "auroc": 1,
        "auprc": 2,
    }
    normalized.sort(
        key=lambda row: (
            group_order[row["group"]],
            metric_order[row["metric"]],
        )
    )

    return normalized


def normalize_confirmatory(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if len(rows) != EXPECTED_CONFIRMATORY:
        raise RuntimeError(
            "Confirmatory table row count changed."
        )

    normalized: list[dict[str, Any]] = []
    observed: set[str] = set()

    for row in rows:
        target = str(row["target"])

        if target not in CONFIRMATORY_TARGETS:
            raise RuntimeError(
                f"Unexpected confirmatory target: {target}"
            )

        if target in observed:
            raise RuntimeError(
                f"Duplicate confirmatory target: {target}"
            )

        observed.add(target)

        support = integer_value(
            row["support"],
            f"{target} support",
        )
        positive = integer_value(
            row["positive"],
            f"{target} positive",
        )
        negative = integer_value(
            row["negative"],
            f"{target} negative",
        )

        if positive + negative != support:
            raise RuntimeError(
                f"Confirmatory support identity failed: {target}"
            )

        record: dict[str, Any] = {
            "target": target,
            "display_name": row["display_name"],
            "support": support,
            "positive": positive,
            "negative": negative,
            "threshold_25d": finite_float(
                row["threshold_25d"],
                f"{target} 2.5D threshold",
            ),
            "threshold_3d": finite_float(
                row["threshold_3d"],
                f"{target} 3D threshold",
            ),
            "only_25d_correct": integer_value(
                row["only_25d_correct"],
                f"{target} only 2.5D correct",
            ),
            "only_3d_correct": integer_value(
                row["only_3d_correct"],
                f"{target} only 3D correct",
            ),
            "mcnemar_exact_p": finite_float(
                row["mcnemar_exact_p"],
                f"{target} exact McNemar p",
            ),
            "mcnemar_holm_p": finite_float(
                row["mcnemar_holm_p"],
                f"{target} Holm p",
            ),
            "mcnemar_holm_significant_0_05": (
                bool_value(
                    row["mcnemar_holm_significant_0_05"],
                    f"{target} Holm significance",
                )
            ),
        }

        for metric in [
            "balanced_accuracy",
            "auroc",
            "auprc",
        ]:
            model_25d = finite_float(
                row[f"{metric}_25d"],
                f"{target} 2.5D {metric}",
            )
            model_3d = finite_float(
                row[f"{metric}_3d"],
                f"{target} 3D {metric}",
            )
            delta = finite_float(
                row[
                    f"{metric}_delta_25d_minus_3d"
                ],
                f"{target} {metric} delta",
            )
            ci_low = finite_float(
                row[f"{metric}_delta_ci_low"],
                f"{target} {metric} CI low",
            )
            ci_high = finite_float(
                row[f"{metric}_delta_ci_high"],
                f"{target} {metric} CI high",
            )

            if abs((model_25d - model_3d) - delta) > TOLERANCE:
                raise RuntimeError(
                    f"Confirmatory delta parity failed: "
                    f"{target} {metric}"
                )

            if ci_low > ci_high:
                raise RuntimeError(
                    f"Confirmatory CI order failed: "
                    f"{target} {metric}"
                )

            interval_result = str(
                row[f"{metric}_interval_result"]
            )

            if (
                interval_result == "supports_2.5D"
                and not ci_low > 0
            ):
                raise RuntimeError(
                    f"Confirmatory interval classification failed: "
                    f"{target} {metric}"
                )

            record[f"{metric}_25d"] = model_25d
            record[f"{metric}_3d"] = model_3d
            record[
                f"{metric}_delta_25d_minus_3d"
            ] = delta
            record[f"{metric}_delta_ci_low"] = ci_low
            record[f"{metric}_delta_ci_high"] = ci_high
            record[f"{metric}_interval_result"] = (
                interval_result
            )

        normalized.append(record)

    if observed != set(CONFIRMATORY_TARGETS):
        raise RuntimeError(
            "Confirmatory target set changed."
        )

    target_order = {
        target: index
        for index, target in enumerate(CONFIRMATORY_TARGETS)
    }
    normalized.sort(
        key=lambda row: target_order[row["target"]]
    )

    return normalized


def normalize_all_17(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if len(rows) != EXPECTED_OUTPUTS:
        raise RuntimeError(
            "All-17 output row count changed."
        )

    normalized: list[dict[str, Any]] = []
    observed: set[str] = set()

    for row in rows:
        target = str(row["target"])

        if target not in TARGET_DISPLAY_NAMES:
            raise RuntimeError(
                f"Unexpected output target: {target}"
            )

        if target in observed:
            raise RuntimeError(
                f"Duplicate output target: {target}"
            )

        observed.add(target)

        record = {
            "target_index": integer_value(
                row["target_index"],
                f"{target} target index",
            ),
            "target": target,
            "display_name": row["display_name"],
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

        if (
            record["positive"]
            + record["negative"]
            + record["unlabeled"]
            != EXPECTED_CASES
        ):
            raise RuntimeError(
                f"All-17 case accounting failed: {target}"
            )

        normalized.append(record)

    if observed != set(TARGET_DISPLAY_NAMES):
        raise RuntimeError(
            "All-17 target set changed."
        )

    normalized.sort(
        key=lambda row: row["target_index"]
    )

    return normalized


# =============================================================================
# Publication tables and prose
# =============================================================================

def aggregate_main_rows(
    aggregate: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for row in aggregate:
        output.append(
            {
                "analysis_group": row["display_name"],
                "metric": METRIC_DISPLAY[row["metric"]],
                "model_25d": row["model_25d"],
                "model_3d": row["model_3d"],
                "delta_25d_minus_3d": (
                    row["delta_25d_minus_3d"]
                ),
                "paired_95_ci_low": (
                    row["paired_delta_ci_low"]
                ),
                "paired_95_ci_high": (
                    row["paired_delta_ci_high"]
                ),
                "bootstrap_probability_delta_gt_zero": (
                    row[
                        "bootstrap_probability_delta_gt_zero"
                    ]
                ),
                "interval_result": row["interval_result"],
                "bootstrap_replicates": (
                    row["bootstrap_replicates_valid"]
                ),
            }
        )

    return output


def confirmatory_publication_rows(
    confirmatory: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for row in confirmatory:
        output.append(
            {
                "finding": row["display_name"],
                "support": row["support"],
                "positive": row["positive"],
                "negative": row["negative"],
                "bacc_25d": row["balanced_accuracy_25d"],
                "bacc_3d": row["balanced_accuracy_3d"],
                "bacc_delta": (
                    row[
                        "balanced_accuracy_delta_25d_minus_3d"
                    ]
                ),
                "bacc_delta_95_ci_low": (
                    row[
                        "balanced_accuracy_delta_ci_low"
                    ]
                ),
                "bacc_delta_95_ci_high": (
                    row[
                        "balanced_accuracy_delta_ci_high"
                    ]
                ),
                "auroc_25d": row["auroc_25d"],
                "auroc_3d": row["auroc_3d"],
                "auroc_delta": (
                    row["auroc_delta_25d_minus_3d"]
                ),
                "auroc_delta_95_ci_low": (
                    row["auroc_delta_ci_low"]
                ),
                "auroc_delta_95_ci_high": (
                    row["auroc_delta_ci_high"]
                ),
                "auprc_25d": row["auprc_25d"],
                "auprc_3d": row["auprc_3d"],
                "auprc_delta": (
                    row["auprc_delta_25d_minus_3d"]
                ),
                "auprc_delta_95_ci_low": (
                    row["auprc_delta_ci_low"]
                ),
                "auprc_delta_95_ci_high": (
                    row["auprc_delta_ci_high"]
                ),
                "mcnemar_holm_p": row["mcnemar_holm_p"],
                "holm_significant_0_05": (
                    row["mcnemar_holm_significant_0_05"]
                ),
            }
        )

    return output


def mcnemar_publication_rows(
    confirmatory: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "finding": row["display_name"],
            "support": row["support"],
            "only_25d_correct": row["only_25d_correct"],
            "only_3d_correct": row["only_3d_correct"],
            "net_correctness_advantage_25d": (
                row["only_25d_correct"]
                - row["only_3d_correct"]
            ),
            "mcnemar_exact_p": row["mcnemar_exact_p"],
            "mcnemar_holm_p": row["mcnemar_holm_p"],
            "holm_significant_0_05": (
                row["mcnemar_holm_significant_0_05"]
            ),
        }
        for row in confirmatory
    ]


def supplementary_publication_rows(
    all_17: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for row in all_17:
        output.append(
            {
                "finding": row["display_name"],
                "reporting_category": (
                    INTERPRETATION_DISPLAY.get(
                        row["interpretation_class"],
                        row["interpretation_class"],
                    )
                ),
                "support": row["support"],
                "positive": row["positive"],
                "negative": row["negative"],
                "unlabeled": row["unlabeled"],
                "bacc_25d": row["balanced_accuracy_25d"],
                "bacc_3d": row["balanced_accuracy_3d"],
                "bacc_delta": (
                    row[
                        "balanced_accuracy_delta_25d_minus_3d"
                    ]
                ),
                "auroc_25d": row["auroc_25d"],
                "auroc_3d": row["auroc_3d"],
                "auroc_delta": (
                    row["auroc_delta_25d_minus_3d"]
                ),
                "auprc_25d": row["auprc_25d"],
                "auprc_3d": row["auprc_3d"],
                "auprc_delta": (
                    row["auprc_delta_25d_minus_3d"]
                ),
                "positive_score_median_25d": (
                    row["positive_probability_median_25d"]
                ),
                "positive_score_median_3d": (
                    row["positive_probability_median_3d"]
                ),
                "negative_score_median_25d": (
                    row["negative_probability_median_25d"]
                ),
                "negative_score_median_3d": (
                    row["negative_probability_median_3d"]
                ),
            }
        )

    return output


def build_main_markdown(
    rows: list[dict[str, Any]],
) -> str:
    headers = [
        "Analysis group",
        "Metric",
        "2.5D",
        "3D",
        "Difference",
        "Paired 95% CI",
    ]
    body = [
        [
            row["analysis_group"],
            row["metric"],
            format_metric(row["model_25d"]),
            format_metric(row["model_3d"]),
            format_metric(row["delta_25d_minus_3d"]),
            format_ci(
                row["paired_95_ci_low"],
                row["paired_95_ci_high"],
            ),
        ]
        for row in rows
    ]

    return markdown_table(headers, body)


def build_confirmatory_markdown(
    rows: list[dict[str, Any]],
) -> str:
    headers = [
        "Finding",
        "Support (+/−)",
        "BAcc 2.5D",
        "BAcc 3D",
        "BAcc difference (95% CI)",
        "AUROC 2.5D",
        "AUROC 3D",
        "AUPRC 2.5D",
        "AUPRC 3D",
        "Holm p",
    ]
    body = [
        [
            row["finding"],
            (
                f"{row['support']} "
                f"({row['positive']}/{row['negative']})"
            ),
            format_metric(row["bacc_25d"]),
            format_metric(row["bacc_3d"]),
            (
                f"{format_metric(row['bacc_delta'])} "
                f"({format_ci(row['bacc_delta_95_ci_low'], row['bacc_delta_95_ci_high'])})"
            ),
            format_metric(row["auroc_25d"]),
            format_metric(row["auroc_3d"]),
            format_metric(row["auprc_25d"]),
            format_metric(row["auprc_3d"]),
            format_p(row["mcnemar_holm_p"]),
        ]
        for row in rows
    ]

    return markdown_table(headers, body)


def build_mcnemar_markdown(
    rows: list[dict[str, Any]],
) -> str:
    headers = [
        "Finding",
        "Only 2.5D correct",
        "Only 3D correct",
        "Net advantage",
        "Exact p",
        "Holm p",
    ]
    body = [
        [
            row["finding"],
            row["only_25d_correct"],
            row["only_3d_correct"],
            row["net_correctness_advantage_25d"],
            format_p(row["mcnemar_exact_p"]),
            format_p(row["mcnemar_holm_p"]),
        ]
        for row in rows
    ]

    return markdown_table(headers, body)


def build_supplementary_markdown(
    rows: list[dict[str, Any]],
) -> str:
    headers = [
        "Finding",
        "Reporting category",
        "Support",
        "Positive",
        "Negative",
        "Unlabeled",
        "BAcc 2.5D",
        "BAcc 3D",
        "AUROC 2.5D",
        "AUROC 3D",
        "AUPRC 2.5D",
        "AUPRC 3D",
    ]
    body = [
        [
            row["finding"],
            row["reporting_category"],
            row["support"],
            row["positive"],
            row["negative"],
            row["unlabeled"],
            format_metric(row["bacc_25d"]),
            format_metric(row["bacc_3d"]),
            format_metric(row["auroc_25d"]),
            format_metric(row["auroc_3d"]),
            format_metric(row["auprc_25d"]),
            format_metric(row["auprc_3d"]),
        ]
        for row in rows
    ]

    return markdown_table(headers, body)


def lookup_aggregate(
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
            f"Aggregate row missing or duplicated: "
            f"{group} {metric}"
        )

    return matches[0]


def lookup_confirmatory(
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
            f"Confirmatory row missing or duplicated: {target}"
        )

    return matches[0]


def build_results_section(
    aggregate: list[dict[str, Any]],
    confirmatory: list[dict[str, Any]],
) -> str:
    primary_bacc = lookup_aggregate(
        aggregate,
        "primary_mean",
        "balanced_accuracy",
    )
    primary_auroc = lookup_aggregate(
        aggregate,
        "primary_mean",
        "auroc",
    )
    primary_auprc = lookup_aggregate(
        aggregate,
        "primary_mean",
        "auprc",
    )
    macro_bacc = lookup_aggregate(
        aggregate,
        "macro4",
        "balanced_accuracy",
    )
    macro_auroc = lookup_aggregate(
        aggregate,
        "macro4",
        "auroc",
    )
    macro_auprc = lookup_aggregate(
        aggregate,
        "macro4",
        "auprc",
    )

    all_holm_significant = all(
        row["mcnemar_holm_significant_0_05"]
        for row in confirmatory
    )

    target_sentences: list[str] = []

    for target in CONFIRMATORY_TARGETS:
        row = lookup_confirmatory(
            confirmatory,
            target,
        )
        target_sentences.append(
            f"For {row['display_name']}, balanced accuracy was "
            f"{row['balanced_accuracy_25d']:.3f} for the 2.5D model and "
            f"{row['balanced_accuracy_3d']:.3f} for the 3D model "
            f"(paired difference, "
            f"{row['balanced_accuracy_delta_25d_minus_3d']:.3f}; "
            f"95% CI, "
            f"{row['balanced_accuracy_delta_ci_low']:.3f}–"
            f"{row['balanced_accuracy_delta_ci_high']:.3f})."
        )

    statistical_sentence = (
        "Paired thresholded correctness differed significantly for all "
        "four confirmatory findings after Holm adjustment."
        if all_holm_significant
        else (
            "Paired thresholded correctness was not significant for every "
            "confirmatory finding after Holm adjustment."
        )
    )

    return (
        "A. Paired Comparison of the Final 2.5D and 3D Models\n\n"
        "The two final models were evaluated on the same fixed internal "
        "301-case split with identical case order and target-wise "
        "report-derived supervision. For the two primary findings, the "
        f"2.5D model achieved a mean balanced accuracy of "
        f"{primary_bacc['model_25d']:.3f}, compared with "
        f"{primary_bacc['model_3d']:.3f} for the MedicalNet-pretrained "
        f"3D model (paired difference, "
        f"{primary_bacc['delta_25d_minus_3d']:.3f}; 95% paired bootstrap "
        f"CI, {primary_bacc['paired_delta_ci_low']:.3f}–"
        f"{primary_bacc['paired_delta_ci_high']:.3f}). Primary mean AUROC "
        f"was {primary_auroc['model_25d']:.3f} versus "
        f"{primary_auroc['model_3d']:.3f} (difference, "
        f"{primary_auroc['delta_25d_minus_3d']:.3f}; 95% CI, "
        f"{primary_auroc['paired_delta_ci_low']:.3f}–"
        f"{primary_auroc['paired_delta_ci_high']:.3f}), and primary mean "
        f"AUPRC was {primary_auprc['model_25d']:.3f} versus "
        f"{primary_auprc['model_3d']:.3f} (difference, "
        f"{primary_auprc['delta_25d_minus_3d']:.3f}; 95% CI, "
        f"{primary_auprc['paired_delta_ci_low']:.3f}–"
        f"{primary_auprc['paired_delta_ci_high']:.3f}).\n\n"
        "Across the four confirmatory findings, macro balanced accuracy "
        f"was {macro_bacc['model_25d']:.3f} for the 2.5D model and "
        f"{macro_bacc['model_3d']:.3f} for the 3D model (paired "
        f"difference, {macro_bacc['delta_25d_minus_3d']:.3f}; 95% CI, "
        f"{macro_bacc['paired_delta_ci_low']:.3f}–"
        f"{macro_bacc['paired_delta_ci_high']:.3f}). Macro AUROC was "
        f"{macro_auroc['model_25d']:.3f} versus "
        f"{macro_auroc['model_3d']:.3f} (difference, "
        f"{macro_auroc['delta_25d_minus_3d']:.3f}; 95% CI, "
        f"{macro_auroc['paired_delta_ci_low']:.3f}–"
        f"{macro_auroc['paired_delta_ci_high']:.3f}), and macro AUPRC "
        f"was {macro_auprc['model_25d']:.3f} versus "
        f"{macro_auprc['model_3d']:.3f} (difference, "
        f"{macro_auprc['delta_25d_minus_3d']:.3f}; 95% CI, "
        f"{macro_auprc['paired_delta_ci_low']:.3f}–"
        f"{macro_auprc['paired_delta_ci_high']:.3f}).\n\n"
        + " ".join(target_sentences)
        + " "
        + statistical_sentence
        + " These results demonstrate superior performance of the "
        "evaluated 2.5D configuration under the implemented dataset and "
        "protocol. They do not establish that 2.5D architectures are "
        "universally superior to all 3D approaches, because the evaluated "
        "models differed in backbone, input resolution, spatial sampling, "
        "and pretraining. In addition, the reference labels were derived "
        "from radiology reports and therefore quantify agreement with weak "
        "supervision rather than independent expert image annotations.\n"
    )


def build_methods_section(
    locked_methods_text: str,
) -> str:
    locked = locked_methods_text.strip()

    if not locked:
        raise RuntimeError(
            "Locked statistical methods text is empty."
        )

    return (
        "Paired Statistical Analysis\n\n"
        + locked
        + "\n"
    )


def build_integration_map() -> str:
    return (
        "MANUSCRIPT INTEGRATION MAP\n"
        "==========================\n\n"
        "1. Methods — Statistical Analysis\n"
        "   Insert: statistical_analysis_methods_final_v1.txt\n"
        "   Placement: at the end of the evaluation/statistical analysis "
        "subsection, after the definitions of BAcc, AUROC and AUPRC.\n\n"
        "2. Results — Paired Comparison of Final Models\n"
        "   Insert: results_section_paired_25d_vs_3d_final_v1.txt\n"
        "   Placement: after the separate final Test results of the 2.5D "
        "and 3D models. Do not repeat their individual confusion matrices "
        "inside this subsection.\n\n"
        "3. Main table\n"
        "   Use: table_main_aggregate_paired_comparison_v1.*\n"
        "   Purpose: primary and macro-4 paired Test comparison.\n\n"
        "4. Confirmatory target table\n"
        "   Use: table_confirmatory_target_comparison_v1.*\n"
        "   Purpose: target-level paired BAcc, AUROC, AUPRC and Holm p-values.\n\n"
        "5. Paired correctness table\n"
        "   Use: table_paired_correctness_mcnemar_v1.*\n"
        "   Preferred placement: supplementary material unless the target "
        "journal permits an additional main table.\n\n"
        "6. Supplementary all-17-output table\n"
        "   Use: supplementary_table_all_17_outputs_v1.*\n"
        "   Required interpretation: confirmatory results for four targets; "
        "all remaining outputs reported according to support and evaluation "
        "category without manufacturing unavailable metrics.\n\n"
        "7. Table notes\n"
        "   Use: table_notes_and_abbreviations_final_v1.txt\n\n"
        "8. Do not describe the 301 cases as an external untouched cohort.\n"
        "   Required wording: fixed internal post-hoc evaluation split.\n"
    )


def build_claim_boundaries() -> str:
    return (
        "SCIENTIFIC CLAIM BOUNDARIES\n"
        "===========================\n\n"
        "Permitted claim:\n"
        "Under the evaluated configurations and on the same fixed internal "
        "evaluation cases, the 2.5D EfficientNet-B3 attention-MIL model "
        "outperformed the MedicalNet-pretrained 3D ResNet-18 model.\n\n"
        "Statistical support:\n"
        "- Primary and macro-4 paired bootstrap confidence intervals exclude "
        "zero in favor of 2.5D.\n"
        "- Exact McNemar comparisons remain significant after Holm adjustment "
        "for all four confirmatory findings.\n\n"
        "Required limitations:\n"
        "- This is a comparison of the implemented configurations, not proof "
        "that all 2.5D models are superior to all 3D models.\n"
        "- The architectures differ in backbone, resolution, spatial sampling "
        "and pretraining.\n"
        "- The evaluation split is fixed and internal, not external untouched "
        "validation.\n"
        "- The reference standard is report-derived weak supervision rather "
        "than independent expert image annotation.\n\n"
        "Prohibited claims:\n"
        "- 2.5D models are inherently or universally superior to 3D models.\n"
        "- The results establish definitive clinical diagnostic accuracy.\n"
        "- Metrics for positive-only or single-class targets represent "
        "balanced diagnostic performance.\n"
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

    if (
        not FINAL_LOCK.is_file()
        or not INTEGRATION_SUMMARY_JSON.is_file()
    ):
        raise RuntimeError(
            "Existing manuscript integration output is incomplete."
        )

    lock = read_json(FINAL_LOCK)

    if lock.get("status") != FINAL_STATUS:
        raise RuntimeError(
            "Existing integration lock status changed."
        )

    if (
        lock.get("source_manuscript_results_lock_sha256")
        != EXPECTED_SOURCE_LOCK_SHA256
    ):
        raise RuntimeError(
            "Existing integration source lock changed."
        )

    records = lock.get("files")

    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "Existing integration file registry is missing."
        )

    for record in records:
        path = OUTPUT_ROOT / str(record["relative_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(
                f"Existing integration file changed: {path}"
            )

    pointer = read_json(FINAL_POINTER)

    if pointer.get("status") != "LOCKED":
        raise RuntimeError(
            "Existing integration pointer changed."
        )

    if (
        pointer.get("integration_lock_sha256")
        != sha256_file(FINAL_LOCK)
    ):
        raise RuntimeError(
            "Existing integration pointer SHA mismatch."
        )

    return read_json(INTEGRATION_SUMMARY_JSON)


def create_release() -> dict[str, Any]:
    existing = verify_existing_output()

    if existing is not None:
        return {
            "summary": existing,
            "lock_sha256": sha256_file(FINAL_LOCK),
            "locked_files": len(
                read_json(FINAL_LOCK)["files"]
            ),
            "reused": True,
        }

    source = verify_source_release()
    destination = verify_output_destination()

    _, aggregate_rows_raw = read_csv(SOURCE_AGGREGATE)
    _, confirmatory_rows_raw = read_csv(SOURCE_CONFIRMATORY)
    _, all_17_rows_raw = read_csv(SOURCE_ALL_17)
    _, mcnemar_rows_raw = read_csv(SOURCE_MCNEMAR)
    _, disagreement_rows_raw = read_csv(
        SOURCE_DISAGREEMENT
    )

    if len(mcnemar_rows_raw) != EXPECTED_CONFIRMATORY:
        raise RuntimeError(
            "Locked McNemar table row count changed."
        )

    if len(disagreement_rows_raw) != EXPECTED_CONFIRMATORY:
        raise RuntimeError(
            "Locked disagreement table row count changed."
        )

    aggregate = normalize_aggregate(aggregate_rows_raw)
    confirmatory = normalize_confirmatory(
        confirmatory_rows_raw
    )
    all_17 = normalize_all_17(all_17_rows_raw)

    if not all(
        row["mcnemar_holm_significant_0_05"]
        for row in confirmatory
    ):
        raise RuntimeError(
            "Expected four Holm-significant confirmatory targets."
        )

    primary_bacc = lookup_aggregate(
        aggregate,
        "primary_mean",
        "balanced_accuracy",
    )
    macro_bacc = lookup_aggregate(
        aggregate,
        "macro4",
        "balanced_accuracy",
    )

    expected_key_values = [
        (
            primary_bacc["delta_25d_minus_3d"],
            0.265163,
            "primary BAcc delta",
        ),
        (
            primary_bacc["paired_delta_ci_low"],
            0.205689,
            "primary BAcc CI low",
        ),
        (
            primary_bacc["paired_delta_ci_high"],
            0.324304,
            "primary BAcc CI high",
        ),
        (
            macro_bacc["delta_25d_minus_3d"],
            0.268561,
            "macro-4 BAcc delta",
        ),
        (
            macro_bacc["paired_delta_ci_low"],
            0.198635,
            "macro-4 BAcc CI low",
        ),
        (
            macro_bacc["paired_delta_ci_high"],
            0.338144,
            "macro-4 BAcc CI high",
        ),
    ]

    for actual, expected, label in expected_key_values:
        if abs(actual - expected) > TOLERANCE:
            raise RuntimeError(
                f"Locked headline statistic changed: "
                f"{label}: {actual} != {expected}"
            )

    locked_results_text = SOURCE_RESULTS_TEXT.read_text(
        encoding="utf-8"
    ).strip()
    locked_methods_text = SOURCE_METHODS_TEXT.read_text(
        encoding="utf-8"
    ).strip()
    locked_table_notes = SOURCE_TABLE_NOTES.read_text(
        encoding="utf-8"
    ).strip()

    if (
        not locked_results_text
        or not locked_methods_text
        or not locked_table_notes
    ):
        raise RuntimeError(
            "One or more locked manuscript text files are empty."
        )

    main_rows = aggregate_main_rows(aggregate)
    confirmatory_rows = confirmatory_publication_rows(
        confirmatory
    )
    mcnemar_rows = mcnemar_publication_rows(
        confirmatory
    )
    supplementary_rows = supplementary_publication_rows(
        all_17
    )

    main_md = build_main_markdown(main_rows)
    confirmatory_md = build_confirmatory_markdown(
        confirmatory_rows
    )
    mcnemar_md = build_mcnemar_markdown(mcnemar_rows)
    supplementary_md = build_supplementary_markdown(
        supplementary_rows
    )

    main_headers = [
        "Analysis group",
        "Metric",
        "2.5D",
        "3D",
        "Difference",
        "Paired 95% CI",
    ]
    main_body = [
        [
            row["analysis_group"],
            row["metric"],
            format_metric(row["model_25d"]),
            format_metric(row["model_3d"]),
            format_metric(
                row["delta_25d_minus_3d"]
            ),
            format_ci(
                row["paired_95_ci_low"],
                row["paired_95_ci_high"],
            ),
        ]
        for row in main_rows
    ]

    confirmatory_headers = [
        "Finding",
        "Support (+/-)",
        "BAcc 2.5D",
        "BAcc 3D",
        "BAcc difference (95% CI)",
        "AUROC 2.5D",
        "AUROC 3D",
        "AUPRC 2.5D",
        "AUPRC 3D",
        "Holm p",
    ]
    confirmatory_body = [
        [
            row["finding"],
            (
                f"{row['support']} "
                f"({row['positive']}/{row['negative']})"
            ),
            format_metric(row["bacc_25d"]),
            format_metric(row["bacc_3d"]),
            (
                f"{format_metric(row['bacc_delta'])} "
                f"({format_ci(row['bacc_delta_95_ci_low'], row['bacc_delta_95_ci_high'])})"
            ),
            format_metric(row["auroc_25d"]),
            format_metric(row["auroc_3d"]),
            format_metric(row["auprc_25d"]),
            format_metric(row["auprc_3d"]),
            format_p(row["mcnemar_holm_p"]),
        ]
        for row in confirmatory_rows
    ]

    mcnemar_headers = [
        "Finding",
        "Only 2.5D correct",
        "Only 3D correct",
        "Net advantage",
        "Exact p",
        "Holm p",
    ]
    mcnemar_body = [
        [
            row["finding"],
            row["only_25d_correct"],
            row["only_3d_correct"],
            row["net_correctness_advantage_25d"],
            format_p(row["mcnemar_exact_p"]),
            format_p(row["mcnemar_holm_p"]),
        ]
        for row in mcnemar_rows
    ]

    supplementary_headers = [
        "Finding",
        "Category",
        "Support",
        "Positive",
        "Negative",
        "Unlabeled",
        "BAcc 2.5D",
        "BAcc 3D",
        "AUROC 2.5D",
        "AUROC 3D",
        "AUPRC 2.5D",
        "AUPRC 3D",
    ]
    supplementary_body = [
        [
            row["finding"],
            row["reporting_category"],
            row["support"],
            row["positive"],
            row["negative"],
            row["unlabeled"],
            format_metric(row["bacc_25d"]),
            format_metric(row["bacc_3d"]),
            format_metric(row["auroc_25d"]),
            format_metric(row["auroc_3d"]),
            format_metric(row["auprc_25d"]),
            format_metric(row["auprc_3d"]),
        ]
        for row in supplementary_rows
    ]

    table_footnote = (
        "Values were calculated on identical paired internal evaluation cases. "
        "Difference denotes 2.5D minus 3D. Confidence intervals were obtained "
        "from 5,000 paired bootstrap replicates. Thresholded correctness was "
        "compared using exact McNemar tests; Holm-adjusted p-values account "
        "for four confirmatory comparisons. Reference labels were derived "
        "from radiology reports."
    )

    results_section = build_results_section(
        aggregate,
        confirmatory,
    )
    methods_section = build_methods_section(
        locked_methods_text
    )
    integration_map = build_integration_map()
    claim_boundaries = build_claim_boundaries()

    results_markdown = (
        "# Paired Comparison of the Final 2.5D and 3D Models\n\n"
        + results_section.split("\n\n", 1)[1]
        + "\n\n## Main paired comparison\n\n"
        + main_md
        + "\n## Confirmatory findings\n\n"
        + confirmatory_md
        + "\n"
    )

    integration_summary = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": FINAL_STATUS,
        "source": {
            "root": str(SOURCE_ROOT),
            "lock_sha256": EXPECTED_SOURCE_LOCK_SHA256,
            "comparison_lock_sha256": (
                EXPECTED_COMPARISON_LOCK_SHA256
            ),
            "registered_files_verified": (
                source["registered_files_verified"]
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
        },
        "headline_results": {
            "primary_balanced_accuracy_delta_25d_minus_3d": (
                primary_bacc["delta_25d_minus_3d"]
            ),
            "primary_balanced_accuracy_paired_95_ci": [
                primary_bacc["paired_delta_ci_low"],
                primary_bacc["paired_delta_ci_high"],
            ],
            "macro4_balanced_accuracy_delta_25d_minus_3d": (
                macro_bacc["delta_25d_minus_3d"]
            ),
            "macro4_balanced_accuracy_paired_95_ci": [
                macro_bacc["paired_delta_ci_low"],
                macro_bacc["paired_delta_ci_high"],
            ],
            "holm_significant_mcnemar": (
                sum(
                    1
                    for row in confirmatory
                    if row[
                        "mcnemar_holm_significant_0_05"
                    ]
                )
            ),
            "confirmatory_targets": EXPECTED_CONFIRMATORY,
        },
        "outputs": {
            "results_text": str(RESULTS_FINAL_TXT),
            "results_markdown": str(RESULTS_FINAL_MD),
            "methods_text": str(METHODS_FINAL_TXT),
            "integration_map": str(INTEGRATION_MAP_TXT),
            "claim_boundaries": str(CLAIM_BOUNDARIES_TXT),
            "main_table_csv": str(TABLE_MAIN_CSV),
            "main_table_markdown": str(TABLE_MAIN_MD),
            "main_table_latex": str(TABLE_MAIN_TEX),
            "confirmatory_table_csv": str(
                TABLE_CONFIRMATORY_CSV
            ),
            "confirmatory_table_markdown": str(
                TABLE_CONFIRMATORY_MD
            ),
            "confirmatory_table_latex": str(
                TABLE_CONFIRMATORY_TEX
            ),
            "mcnemar_table_csv": str(TABLE_MCNEMAR_CSV),
            "supplementary_table_csv": str(
                TABLE_SUPPLEMENTARY_CSV
            ),
        },
        "formatting_contract": {
            "source_metrics_recomputed": False,
            "source_bootstrap_recomputed": False,
            "source_mcnemar_recomputed": False,
            "source_text_hash_verified": True,
            "markdown_tables_created": True,
            "latex_tables_created": True,
            "csv_tables_created": True,
        },
        "scientific_contract": {
            "permitted_claim_limited_to_evaluated_configurations": True,
            "external_untouched_claim": False,
            "weak_supervision_caveat_required": True,
            "universal_25d_superiority_claim_prohibited": True,
        },
        "integrity": {
            "source_files_hash_verified": True,
            "model_inference_run": False,
            "threshold_search_on_test": False,
            "metrics_recomputed": False,
            "bootstrap_recomputed": False,
            "mcnemar_recomputed": False,
            "predictions_changed": False,
            "labels_changed": False,
            "training_run": False,
            "report_text_used": False,
            "mps_used": False,
            "source_results_modified": False,
        },
        "output_destination_preflight": destination,
    }

    source_audit = {
        "version": VERSION,
        "created_utc": utc_now(),
        "status": (
            "PASSED_LOCKED_STATISTICAL_RELEASE_READ_ONLY_AUDIT"
        ),
        "source_root": str(SOURCE_ROOT),
        "source_lock": str(SOURCE_LOCK),
        "source_lock_sha256": EXPECTED_SOURCE_LOCK_SHA256,
        "comparison_lock_sha256": (
            EXPECTED_COMPARISON_LOCK_SHA256
        ),
        "registered_files_verified": (
            source["registered_files_verified"]
        ),
        "test_cases": EXPECTED_CASES,
        "outputs": EXPECTED_OUTPUTS,
        "confirmatory_targets": EXPECTED_CONFIRMATORY,
        "bootstrap_replicates": (
            EXPECTED_BOOTSTRAP_REPLICATES
        ),
        "holm_significant_mcnemar": EXPECTED_CONFIRMATORY,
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
            "source_audit": (
                build_root / SOURCE_AUDIT_JSON.name
            ),
            "results_txt": (
                build_root / RESULTS_FINAL_TXT.name
            ),
            "results_md": (
                build_root / RESULTS_FINAL_MD.name
            ),
            "methods_txt": (
                build_root / METHODS_FINAL_TXT.name
            ),
            "integration_map": (
                build_root / INTEGRATION_MAP_TXT.name
            ),
            "claim_boundaries": (
                build_root / CLAIM_BOUNDARIES_TXT.name
            ),
            "table_notes": (
                build_root / TABLE_NOTES_FINAL_TXT.name
            ),
            "main_csv": (
                build_root / TABLE_MAIN_CSV.name
            ),
            "main_md": (
                build_root / TABLE_MAIN_MD.name
            ),
            "main_tex": (
                build_root / TABLE_MAIN_TEX.name
            ),
            "confirmatory_csv": (
                build_root / TABLE_CONFIRMATORY_CSV.name
            ),
            "confirmatory_md": (
                build_root / TABLE_CONFIRMATORY_MD.name
            ),
            "confirmatory_tex": (
                build_root / TABLE_CONFIRMATORY_TEX.name
            ),
            "mcnemar_csv": (
                build_root / TABLE_MCNEMAR_CSV.name
            ),
            "mcnemar_md": (
                build_root / TABLE_MCNEMAR_MD.name
            ),
            "mcnemar_tex": (
                build_root / TABLE_MCNEMAR_TEX.name
            ),
            "supplementary_csv": (
                build_root / TABLE_SUPPLEMENTARY_CSV.name
            ),
            "supplementary_md": (
                build_root / TABLE_SUPPLEMENTARY_MD.name
            ),
            "supplementary_tex": (
                build_root / TABLE_SUPPLEMENTARY_TEX.name
            ),
            "summary": (
                build_root / INTEGRATION_SUMMARY_JSON.name
            ),
            "source_copy": (
                build_root / "scripts" / SOURCE_COPY.name
            ),
            "checksums": (
                build_root / CHECKSUMS_CSV.name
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

        atomic_json(paths["source_audit"], source_audit)
        paths["results_txt"].write_text(
            results_section,
            encoding="utf-8",
        )
        paths["results_md"].write_text(
            results_markdown,
            encoding="utf-8",
        )
        paths["methods_txt"].write_text(
            methods_section,
            encoding="utf-8",
        )
        paths["integration_map"].write_text(
            integration_map,
            encoding="utf-8",
        )
        paths["claim_boundaries"].write_text(
            claim_boundaries,
            encoding="utf-8",
        )
        paths["table_notes"].write_text(
            locked_table_notes + "\n",
            encoding="utf-8",
        )

        atomic_csv(paths["main_csv"], main_rows)
        paths["main_md"].write_text(
            main_md,
            encoding="utf-8",
        )
        paths["main_tex"].write_text(
            latex_table(
                main_headers,
                main_body,
                "llrrrr",
                (
                    "Paired comparison of the final 2.5D and "
                    "MedicalNet-pretrained 3D models."
                ),
                "tab:paired_aggregate_comparison",
                table_footnote,
            ),
            encoding="utf-8",
        )

        atomic_csv(
            paths["confirmatory_csv"],
            confirmatory_rows,
        )
        paths["confirmatory_md"].write_text(
            confirmatory_md,
            encoding="utf-8",
        )
        paths["confirmatory_tex"].write_text(
            latex_table(
                confirmatory_headers,
                confirmatory_body,
                "lrrrrrrrrr",
                (
                    "Target-level paired Test comparison for "
                    "the four confirmatory findings."
                ),
                "tab:paired_confirmatory_targets",
                table_footnote,
            ),
            encoding="utf-8",
        )

        atomic_csv(
            paths["mcnemar_csv"],
            mcnemar_rows,
        )
        paths["mcnemar_md"].write_text(
            mcnemar_md,
            encoding="utf-8",
        )
        paths["mcnemar_tex"].write_text(
            latex_table(
                mcnemar_headers,
                mcnemar_body,
                "lrrrrr",
                (
                    "Paired thresholded correctness and exact "
                    "McNemar comparisons."
                ),
                "tab:paired_mcnemar",
                table_footnote,
            ),
            encoding="utf-8",
        )

        atomic_csv(
            paths["supplementary_csv"],
            supplementary_rows,
        )
        paths["supplementary_md"].write_text(
            supplementary_md,
            encoding="utf-8",
        )
        paths["supplementary_tex"].write_text(
            latex_table(
                supplementary_headers,
                supplementary_body,
                "llrrrrrrrrrr",
                (
                    "Supplementary results for all 17 active "
                    "model outputs."
                ),
                "tab:supplementary_all_17_outputs",
                table_footnote,
            ),
            encoding="utf-8",
        )

        atomic_json(
            paths["summary"],
            integration_summary,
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
            "source_manuscript_results_root": str(
                SOURCE_ROOT
            ),
            "source_manuscript_results_lock_sha256": (
                EXPECTED_SOURCE_LOCK_SHA256
            ),
            "source_comparison_lock_sha256": (
                EXPECTED_COMPARISON_LOCK_SHA256
            ),
            "test_cases": EXPECTED_CASES,
            "outputs": EXPECTED_OUTPUTS,
            "confirmatory_targets": CONFIRMATORY_TARGETS,
            "files": file_manifest,
            "source_metrics_recomputed": False,
            "source_bootstrap_recomputed": False,
            "source_mcnemar_recomputed": False,
            "model_inference_run": False,
            "threshold_search_on_test": False,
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
            "integration_root": str(OUTPUT_ROOT),
            "integration_summary": str(
                INTEGRATION_SUMMARY_JSON
            ),
            "results_section": str(RESULTS_FINAL_TXT),
            "main_table": str(TABLE_MAIN_CSV),
            "confirmatory_table": str(
                TABLE_CONFIRMATORY_CSV
            ),
            "supplementary_table": str(
                TABLE_SUPPLEMENTARY_CSV
            ),
            "integration_lock": str(FINAL_LOCK),
            "integration_lock_sha256": lock_sha,
            "source_manuscript_results_lock_sha256": (
                EXPECTED_SOURCE_LOCK_SHA256
            ),
            "next_action": (
                "INSERT_LOCKED_TEXT_AND_TABLES_INTO_CURRENT_MANUSCRIPT"
            ),
        }
        atomic_json(FINAL_POINTER, pointer)

        return {
            "summary": integration_summary,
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
# Self-test and CLI
# =============================================================================

def self_test() -> None:
    markdown = markdown_table(
        ["A", "B"],
        [["x", 1], ["y", 2]],
    )

    if (
        "| A | B |" not in markdown
        or "| x | 1 |" not in markdown
    ):
        raise RuntimeError(
            "Markdown table self-test failed."
        )

    latex = latex_table(
        ["A", "B"],
        [["x", 1]],
        "lr",
        "Caption",
        "tab:test",
        "Note",
    )

    for marker in [
        r"\begin{table*}",
        r"\begin{tabular}{lr}",
        r"\label{tab:test}",
        r"\end{table*}",
    ]:
        if marker not in latex:
            raise RuntimeError(
                f"LaTeX table self-test failed: {marker}"
            )

    if format_metric(None) != "—":
        raise RuntimeError(
            "Missing-metric formatter self-test failed."
        )

    if format_ci(0.1, 0.2) != "0.100–0.200":
        raise RuntimeError(
            "Confidence interval formatter self-test failed."
        )

    if format_p(0.0004) != "<0.001":
        raise RuntimeError(
            "P-value formatter self-test failed."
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
            "Integration output is nested under source release."
        )

    print(
        "PAIRED_25D_VS_3D_MANUSCRIPT_"
        "INTEGRATION_V1_SELF_TEST_PASSED"
    )


def print_summary(result: dict[str, Any]) -> None:
    summary = result["summary"]
    headline = summary["headline_results"]

    primary_ci = headline[
        "primary_balanced_accuracy_paired_95_ci"
    ]
    macro_ci = headline[
        "macro4_balanced_accuracy_paired_95_ci"
    ]

    print("=" * 132)
    print(
        "PHASE 4 — LOCKED PAIRED 2.5D VERSUS 3D "
        "MANUSCRIPT INTEGRATION v1"
    )
    print("=" * 132)
    print("Status                         :", summary["status"])
    print(
        "Source statistical lock        :",
        summary["source"]["lock_sha256"],
    )
    print(
        "Verified source files           :",
        summary["source"]["registered_files_verified"],
        "/",
        EXPECTED_REGISTERED_FILES,
    )
    print(
        "Test cases / outputs            :",
        summary["source"]["test_cases"],
        "/",
        summary["source"]["outputs"],
    )
    print(
        "Primary BAcc delta / 95% CI     :",
        f"{headline['primary_balanced_accuracy_delta_25d_minus_3d']:.6f}",
        "/",
        f"[{primary_ci[0]:.6f}, {primary_ci[1]:.6f}]",
    )
    print(
        "Macro-4 BAcc delta / 95% CI     :",
        f"{headline['macro4_balanced_accuracy_delta_25d_minus_3d']:.6f}",
        "/",
        f"[{macro_ci[0]:.6f}, {macro_ci[1]:.6f}]",
    )
    print(
        "Holm-significant McNemar        :",
        headline["holm_significant_mcnemar"],
        "/",
        headline["confirmatory_targets"],
    )
    print(
        "Locked integration files        :",
        result["locked_files"],
    )
    print(
        "Integration lock SHA256         :",
        result["lock_sha256"],
    )
    print(
        "Metrics/bootstrap recomputed    :",
        False,
        "/",
        False,
    )
    print(
        "Inference / threshold search    :",
        False,
        "/",
        False,
    )
    print(
        "Source results modified         :",
        False,
    )
    print(
        "Results section                 :",
        RESULTS_FINAL_TXT,
    )
    print(
        "Main table                      :",
        TABLE_MAIN_CSV,
    )
    print(
        "Supplementary all-17 table      :",
        TABLE_SUPPLEMENTARY_CSV,
    )
    print(
        "Final pointer                   :",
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
