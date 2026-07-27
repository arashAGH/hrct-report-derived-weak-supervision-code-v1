#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import stat
import tempfile


PHASE4 = Path(
    str(phase4_root())
)

ROOT = (
    PHASE4
    / "03_weak_label_v2"
)

RELEASES_ROOT = (
    ROOT
    / "releases"
)

RELEASE_ROOT = (
    RELEASES_ROOT
    / "weak_label_v2_v6_canonical"
)

CURRENT_CANONICAL_POINTER = (
    RELEASES_ROOT
    / "CURRENT_CANONICAL_WEAK_LABELS.json"
)

FINAL_VALIDATION = (
    ROOT
    / "audits"
    / "weak_label_v2_v6_final_validation"
    / "weak_label_v2_v6_final_validation.json"
)

SCHEMA_PATH = (
    ROOT
    / "configs"
    / "weak_label_v2_schema_17_v6.json"
)

EXPECTED_CASES = 1992
EXPECTED_TARGETS = 17
EXPECTED_CASE_TARGET_ROWS = 33864
EXPECTED_MENTIONS = 9494

EXPECTED_STATUS_COUNTS = {
    "not_mentioned": 25038,
    "present": 4783,
    "absent": 4006,
    "uncertain": 33,
    "conflict": 4,
}

EXPECTED_CONFLICTS = {
    (
        "CASE_SYNTHETIC_001",
        "reticulation_or_fibrosis",
    ),
    (
        "CASE_SYNTHETIC_003",
        "reticulation_or_fibrosis",
    ),
    (
        "CASE_SYNTHETIC_004",
        "emphysema",
    ),
    (
        "CASE_SYNTHETIC_005",
        "emphysema",
    ),
}


CORE_ARTIFACTS = [
    # Configuration
    Path(
        "configs/"
        "weak_label_v2_schema_17_v6.json"
    ),

    # Reproducibility scripts
    Path(
        "scripts/"
        "phase4_build_weak_label_v2_v6.py"
    ),
    Path(
        "scripts/"
        "phase4_extract_weak_labels_v2_pilot_v6.py"
    ),
    Path(
        "scripts/"
        "phase4_audit_weak_label_v2_disagreements_v6.py"
    ),
    Path(
        "scripts/"
        "phase4_validate_weak_label_v2_v6_final.py"
    ),

    # Evidence
    Path(
        "evidence/"
        "canonical_report_manifest_v1.csv"
    ),
    Path(
        "evidence/"
        "weak_label_v2_mentions_pilot_v6.csv"
    ),

    # Official label outputs
    Path(
        "outputs/"
        "weak_label_v2_case_target_pilot_v6.csv"
    ),
    Path(
        "outputs/"
        "weak_label_v2_labels_17_pilot_v6.csv"
    ),
    Path(
        "outputs/"
        "weak_label_v2_status_17_pilot_v6.csv"
    ),
    Path(
        "outputs/"
        "weak_label_v2_target_mask_17_pilot_v6.csv"
    ),

    # Main audit files
    Path(
        "audits/"
        "weak_label_v2_patch_v6_summary.json"
    ),
    Path(
        "audits/"
        "weak_label_v2_schema_summary_v6.json"
    ),
    Path(
        "audits/"
        "weak_label_v2_extraction_summary_pilot_v6.json"
    ),
    Path(
        "audits/"
        "weak_label_v2_target_summary_pilot_v6.csv"
    ),
    Path(
        "audits/"
        "weak_label_v2_semantic_mention_adjustments_pilot_v6.csv"
    ),
    Path(
        "audits/"
        "weak_label_v2_vs_legacy_disagreements_pilot_v6.csv"
    ),
    Path(
        "audits/"
        "weak_label_v2_template_inconsistencies_pilot_v6.csv"
    ),

    # Decision-source provenance audit
    Path(
        "audits/"
        "decision_source_fix_v1/"
        "decision_source_fix_validation_v1.json"
    ),
    Path(
        "audits/"
        "decision_source_fix_v1/"
        "decision_source_changes_v1.csv"
    ),
]


AUDIT_DIRECTORIES = [
    Path(
        "audits/"
        "weak_label_v2_disagreement_audit_v6"
    ),
    Path(
        "audits/"
        "weak_label_v2_v6_final_validation"
    ),
]


OFFICIAL_TRAINING_INPUTS = {
    "schema": (
        "configs/"
        "weak_label_v2_schema_17_v6.json"
    ),
    "long_case_target_table": (
        "outputs/"
        "weak_label_v2_case_target_pilot_v6.csv"
    ),
    "labels_wide": (
        "outputs/"
        "weak_label_v2_labels_17_pilot_v6.csv"
    ),
    "status_wide": (
        "outputs/"
        "weak_label_v2_status_17_pilot_v6.csv"
    ),
    "target_mask_wide": (
        "outputs/"
        "weak_label_v2_target_mask_17_pilot_v6.csv"
    ),
    "mentions_for_audit_only": (
        "evidence/"
        "weak_label_v2_mentions_pilot_v6.csv"
    ),
}


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required JSON not found: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def sha256_file(path: Path):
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


def role_for_path(relative_path: Path):
    text = relative_path.as_posix()

    if text.startswith("configs/"):
        return "schema"

    if text.startswith("scripts/"):
        return "reproducibility_script"

    if text.startswith("evidence/"):
        if "mentions" in text:
            return "mention_evidence"

        return "source_manifest"

    if text.startswith("outputs/"):
        if "case_target" in text:
            return "official_long_labels"

        if "labels_17" in text:
            return "official_wide_labels"

        if "status_17" in text:
            return "official_wide_status"

        if "target_mask" in text:
            return "official_wide_mask"

        return "official_output"

    if "final_validation" in text:
        return "final_validation"

    if "decision_source_fix" in text:
        return "provenance_audit"

    if "disagreement" in text:
        return "disagreement_audit"

    return "audit"


def collect_artifacts():
    artifacts = set(
        CORE_ARTIFACTS
    )

    for relative_directory in (
        AUDIT_DIRECTORIES
    ):
        source_directory = (
            ROOT
            / relative_directory
        )

        if not source_directory.exists():
            raise FileNotFoundError(
                f"Required audit directory missing: "
                f"{source_directory}"
            )

        for path in source_directory.rglob("*"):
            if path.is_file():
                artifacts.add(
                    path.relative_to(
                        ROOT
                    )
                )

    return sorted(
        artifacts,
        key=lambda value: value.as_posix(),
    )


def validate_final_state():
    validation = read_json(
        FINAL_VALIDATION
    )

    if validation.get("status") != "PASSED":
        raise RuntimeError(
            "Final validation status is not PASSED."
        )

    issues = validation.get(
        "issues",
        [],
    )

    if issues:
        raise RuntimeError(
            "Final validation contains issues: "
            + " | ".join(
                str(issue)
                for issue in issues
            )
        )

    counts = validation[
        "counts"
    ]

    required_counts = {
        "cases": EXPECTED_CASES,
        "targets": EXPECTED_TARGETS,
        "case_target_rows": (
            EXPECTED_CASE_TARGET_ROWS
        ),
        "mentions": EXPECTED_MENTIONS,
        "semantic_adjustments": 7,
        "extra_pulmonary_mass_exclusions": 6,
        "post_negation_scope_corrections": 1,
        "decision_changes_v5_to_v6": 14,
        "conflict_flag_only_changes": 15,
        "any_changed_case_targets": 29,
        "conflicts": 4,
        "template_output_inconsistencies": 0,
    }

    count_issues = {}

    for key, expected in (
        required_counts.items()
    ):
        actual = counts.get(key)

        if actual != expected:
            count_issues[key] = {
                "expected": expected,
                "actual": actual,
            }

    if count_issues:
        raise RuntimeError(
            "Final validation count mismatch: "
            + json.dumps(
                count_issues,
                ensure_ascii=False,
            )
        )

    if (
        counts.get("status_counts")
        != EXPECTED_STATUS_COUNTS
    ):
        raise RuntimeError(
            "Unexpected final status counts."
        )

    exact = validation[
        "exact_comparisons"
    ]

    if (
        exact.get(
            "v6_vs_simulation_mismatches"
        )
        != 0
    ):
        raise RuntimeError(
            "v6 differs from final simulation."
        )

    if (
        exact.get(
            "v6_mentions_vs_simulation_mismatches"
        )
        != 0
    ):
        raise RuntimeError(
            "v6 mentions differ from simulation."
        )

    wide = validation[
        "wide_output_validation"
    ]

    for name in [
        "labels",
        "status",
        "mask",
    ]:
        if (
            wide[name]["mismatches"]
            != 0
        ):
            raise RuntimeError(
                f"{name} wide output has mismatches."
            )

        if wide[name]["missing_targets"]:
            raise RuntimeError(
                f"{name} wide output has missing targets."
            )

    actual_conflicts = {
        (
            row["case_key"],
            row["target"],
        )
        for row in validation[
            "conflict_case_targets"
        ]
    }

    if actual_conflicts != EXPECTED_CONFLICTS:
        raise RuntimeError(
            "Final conflict set is unexpected."
        )

    # Verify checksums already recorded by final validation.
    for relative_text, expected_hash in (
        validation.get(
            "sha256",
            {},
        ).items()
    ):
        source_path = (
            PHASE4
            / relative_text
        )

        if not source_path.exists():
            raise FileNotFoundError(
                f"Validated source file missing: "
                f"{source_path}"
            )

        actual_hash = sha256_file(
            source_path
        )

        if actual_hash != expected_hash:
            raise RuntimeError(
                "Source file changed after final "
                f"validation: {source_path}"
            )

    return validation


def validate_schema():
    schema = read_json(
        SCHEMA_PATH
    )

    active_targets = schema[
        "active_target_order"
    ]

    if len(active_targets) != 17:
        raise RuntimeError(
            "Schema does not contain 17 active targets."
        )

    term_count = sum(
        len(
            schema[
                "targets"
            ][target][
                "direct_terms"
            ]
        )
        for target in active_targets
    )

    if term_count != 305:
        raise RuntimeError(
            f"Unexpected schema term count: "
            f"{term_count}"
        )

    if (
        "semantic_policy_v6"
        not in schema
    ):
        raise RuntimeError(
            "semantic_policy_v6 missing from schema."
        )

    return (
        schema,
        active_targets,
        term_count,
    )


def copy_and_verify(
    artifacts,
    temporary_root,
):
    records = []

    for relative_path in artifacts:
        source = (
            ROOT
            / relative_path
        )

        if not source.exists():
            raise FileNotFoundError(
                f"Required artifact missing: {source}"
            )

        if not source.is_file():
            raise RuntimeError(
                f"Artifact is not a file: {source}"
            )

        destination = (
            temporary_root
            / relative_path
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        source_hash = sha256_file(
            source
        )

        shutil.copy2(
            source,
            destination,
        )

        destination_hash = sha256_file(
            destination
        )

        if source_hash != destination_hash:
            raise RuntimeError(
                "Checksum mismatch after copy: "
                f"{relative_path}"
            )

        records.append(
            {
                "relative_path": (
                    relative_path.as_posix()
                ),
                "role": role_for_path(
                    relative_path
                ),
                "size_bytes": int(
                    destination.stat().st_size
                ),
                "sha256": destination_hash,
                "source_path": str(
                    source
                ),
            }
        )

    return records


def write_json(
    path: Path,
    value,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def make_read_only(
    release_root: Path,
):
    # Files become read-only.
    for path in release_root.rglob("*"):
        if path.is_file():
            path.chmod(
                stat.S_IRUSR
                | stat.S_IRGRP
                | stat.S_IROTH
            )

    # Directories remain traversable but not writable.
    directories = [
        path
        for path in release_root.rglob("*")
        if path.is_dir()
    ]

    directories.sort(
        key=lambda path: len(
            path.parts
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

    release_root.chmod(
        stat.S_IRUSR
        | stat.S_IXUSR
        | stat.S_IRGRP
        | stat.S_IXGRP
        | stat.S_IROTH
        | stat.S_IXOTH
    )


def main():
    print()
    print("=" * 96)
    print(
        " Phase 4 Canonical Weak Label v2 v6 Lock"
    )
    print("=" * 96)

    if RELEASE_ROOT.exists():
        raise RuntimeError(
            "Canonical release already exists and "
            f"will not be overwritten: {RELEASE_ROOT}"
        )

    RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation = validate_final_state()

    schema, active_targets, term_count = (
        validate_schema()
    )

    artifacts = collect_artifacts()

    temporary_path = Path(
        tempfile.mkdtemp(
            prefix=(
                ".weak_label_v2_v6_canonical_"
            ),
            dir=str(
                RELEASES_ROOT
            ),
        )
    )

    try:
        records = copy_and_verify(
            artifacts=artifacts,
            temporary_root=temporary_path,
        )

        locked_utc = utc_now()

        canonical_inputs = {
            "version": (
                "phase4_weak_label_v2_v6"
            ),
            "release_status": "CANONICAL",
            "release_root": str(
                RELEASE_ROOT
            ),
            "training_inputs": (
                OFFICIAL_TRAINING_INPUTS
            ),
            "training_policy": {
                "present": {
                    "label": 1,
                    "mask": 1,
                },
                "absent": {
                    "label": 0,
                    "mask": 1,
                },
                "uncertain": {
                    "label": None,
                    "mask": 0,
                },
                "conflict": {
                    "label": None,
                    "mask": 0,
                },
                "not_mentioned": {
                    "label": None,
                    "mask": 0,
                },
                "report_text_used_at_inference": (
                    False
                ),
            },
            "target_order": active_targets,
        }

        write_json(
            temporary_path
            / "CANONICAL_INPUTS.json",
            canonical_inputs,
        )

        lock_manifest = {
            "release_name": (
                "weak_label_v2_v6_canonical"
            ),
            "version": (
                "phase4_weak_label_v2_v6"
            ),
            "release_status": "CANONICAL",
            "locked_utc": locked_utc,
            "source_root": str(ROOT),
            "release_root": str(
                RELEASE_ROOT
            ),
            "read_only_release": True,
            "overwrite_policy": (
                "forbidden"
            ),
            "validation_source": str(
                FINAL_VALIDATION
            ),
            "validation_status": (
                validation["status"]
            ),
            "schema": {
                "active_targets": int(
                    len(active_targets)
                ),
                "term_count": int(
                    term_count
                ),
                "target_order": (
                    active_targets
                ),
                "semantic_policy_v6": (
                    schema[
                        "semantic_policy_v6"
                    ]
                ),
            },
            "counts": (
                validation["counts"]
            ),
            "exact_comparisons": (
                validation[
                    "exact_comparisons"
                ]
            ),
            "wide_output_validation": (
                validation[
                    "wide_output_validation"
                ]
            ),
            "conflict_case_targets": (
                validation[
                    "conflict_case_targets"
                ]
            ),
            "official_training_inputs": (
                OFFICIAL_TRAINING_INPUTS
            ),
            "artifact_count": int(
                len(records)
            ),
            "artifacts": records,
        }

        write_json(
            temporary_path
            / "LOCK_MANIFEST.json",
            lock_manifest,
        )

        readme_lines = [
            "=" * 88,
            "CANONICAL WEAK LABEL RELEASE",
            "=" * 88,
            "",
            "Release: weak_label_v2_v6_canonical",
            "Version: phase4_weak_label_v2_v6",
            f"Locked UTC: {locked_utc}",
            "",
            "Dataset:",
            "- Cases: 1992",
            "- Active targets: 17",
            "- Case-target rows: 33864",
            "- Extracted mentions: 9494",
            "",
            "Final status counts:",
            "- present: 4783",
            "- absent: 4006",
            "- uncertain: 33",
            "- conflict: 4",
            "- not_mentioned: 25038",
            "",
            "Training policy:",
            "- present -> label 1, mask 1",
            "- absent -> label 0, mask 1",
            "- uncertain -> missing label, mask 0",
            "- conflict -> missing label, mask 0",
            "- not_mentioned -> missing label, mask 0",
            "",
            "Official training inputs:",
        ]

        for key, relative_path in (
            OFFICIAL_TRAINING_INPUTS.items()
        ):
            readme_lines.append(
                f"- {key}: {relative_path}"
            )

        readme_lines.extend(
            [
                "",
                "Report text is not a model input "
                "during validation, test or inference.",
                "",
                "This directory is a checksum-verified, "
                "read-only canonical release.",
                "Working files outside this directory "
                "are not part of the locked release.",
            ]
        )

        (
            temporary_path
            / "README_LOCK.txt"
        ).write_text(
            "\n".join(
                readme_lines
            )
            + "\n",
            encoding="utf-8",
        )

        # Create checksums for all release files except
        # SHA256SUMS.txt itself.
        checksum_rows = []

        for path in sorted(
            (
                item
                for item
                in temporary_path.rglob("*")
                if item.is_file()
            ),
            key=lambda value: (
                value.relative_to(
                    temporary_path
                ).as_posix()
            ),
        ):
            relative_path = path.relative_to(
                temporary_path
            )

            checksum_rows.append(
                f"{sha256_file(path)}  "
                f"{relative_path.as_posix()}"
            )

        (
            temporary_path
            / "SHA256SUMS.txt"
        ).write_text(
            "\n".join(
                checksum_rows
            )
            + "\n",
            encoding="utf-8",
        )

        # Final internal checksum verification.
        for record in records:
            copied_path = (
                temporary_path
                / record[
                    "relative_path"
                ]
            )

            if (
                sha256_file(
                    copied_path
                )
                != record["sha256"]
            ):
                raise RuntimeError(
                    "Release checksum changed before lock: "
                    + record[
                        "relative_path"
                    ]
                )

        # Atomic move to canonical path.
        os.rename(
            temporary_path,
            RELEASE_ROOT,
        )

        make_read_only(
            RELEASE_ROOT
        )

        release_manifest_hash = sha256_file(
            RELEASE_ROOT
            / "LOCK_MANIFEST.json"
        )

        pointer = {
            "version": (
                "phase4_weak_label_v2_v6"
            ),
            "release_name": (
                "weak_label_v2_v6_canonical"
            ),
            "release_root": str(
                RELEASE_ROOT
            ),
            "lock_manifest": str(
                RELEASE_ROOT
                / "LOCK_MANIFEST.json"
            ),
            "lock_manifest_sha256": (
                release_manifest_hash
            ),
            "locked_utc": locked_utc,
            "status": "CANONICAL",
        }

        write_json(
            CURRENT_CANONICAL_POINTER,
            pointer,
        )

    except Exception:
        if temporary_path.exists():
            shutil.rmtree(
                temporary_path,
                ignore_errors=True,
            )

        raise

    print()
    print("=" * 96)
    print(
        " Canonical Weak Label Release Summary"
    )
    print("=" * 96)
    print(
        "Status                  : CANONICAL"
    )
    print(
        f"Release root            : "
        f"{RELEASE_ROOT}"
    )
    print(
        f"Artifacts copied        : "
        f"{len(records)}"
    )
    print(
        f"Cases                    : "
        f"{EXPECTED_CASES}"
    )
    print(
        f"Targets                  : "
        f"{EXPECTED_TARGETS}"
    )
    print(
        f"Case-target rows         : "
        f"{EXPECTED_CASE_TARGET_ROWS}"
    )
    print(
        f"Mentions                 : "
        f"{EXPECTED_MENTIONS}"
    )
    print(
        "Final conflicts          : 4"
    )
    print(
        "Validation mismatches    : 0"
    )
    print(
        "Template inconsistencies : 0"
    )
    print(
        "Release permissions      : read-only"
    )
    print()
    print(
        f"Lock manifest: "
        f"{RELEASE_ROOT / 'LOCK_MANIFEST.json'}"
    )
    print(
        f"Checksums    : "
        f"{RELEASE_ROOT / 'SHA256SUMS.txt'}"
    )
    print(
        f"Inputs       : "
        f"{RELEASE_ROOT / 'CANONICAL_INPUTS.json'}"
    )
    print(
        f"Pointer      : "
        f"{CURRENT_CANONICAL_POINTER}"
    )
    print("=" * 96)


if __name__ == "__main__":
    main()
