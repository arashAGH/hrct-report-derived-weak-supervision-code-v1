#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

ROOT = PHASE4 / "03_weak_label_v2"

V5_DECISIONS = (
    ROOT
    / "outputs"
    / "weak_label_v2_case_target_pilot_v5.csv"
)

V6_DECISIONS = (
    ROOT
    / "outputs"
    / "weak_label_v2_case_target_pilot_v6.csv"
)

V6_MENTIONS = (
    ROOT
    / "evidence"
    / "weak_label_v2_mentions_pilot_v6.csv"
)

V6_LABELS_WIDE = (
    ROOT
    / "outputs"
    / "weak_label_v2_labels_17_pilot_v6.csv"
)

V6_STATUS_WIDE = (
    ROOT
    / "outputs"
    / "weak_label_v2_status_17_pilot_v6.csv"
)

V6_MASK_WIDE = (
    ROOT
    / "outputs"
    / "weak_label_v2_target_mask_17_pilot_v6.csv"
)

V5_SCHEMA = (
    ROOT
    / "configs"
    / "weak_label_v2_schema_17_v5.json"
)

V6_SCHEMA = (
    ROOT
    / "configs"
    / "weak_label_v2_schema_17_v6.json"
)

V6_ADJUSTMENTS = (
    ROOT
    / "audits"
    / "weak_label_v2_semantic_mention_adjustments_pilot_v6.csv"
)

V6_EXTRACTION_SUMMARY = (
    ROOT
    / "audits"
    / "weak_label_v2_extraction_summary_pilot_v6.json"
)

V6_TEMPLATE_INCONSISTENCIES = (
    ROOT
    / "audits"
    / "weak_label_v2_template_inconsistencies_pilot_v6.csv"
)

SIMULATION_DIR = (
    ROOT
    / "audits"
    / "v6_semantic_policy_simulation_v1"
)

SIMULATION_DECISIONS = (
    SIMULATION_DIR
    / "candidate_case_target_decisions_v1.csv"
)

SIMULATION_MENTIONS = (
    SIMULATION_DIR
    / "candidate_adjusted_mentions_v1.csv"
)

OUTPUT_DIR = (
    ROOT
    / "audits"
    / "weak_label_v2_v6_final_validation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_v6_final_validation.json"
)

DIFF_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_v5_to_v6_exact_diff.csv"
)

SIMULATION_MISMATCH_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_v6_vs_simulation_mismatches.csv"
)

MENTION_MISMATCH_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_v6_mentions_vs_simulation_mismatches.csv"
)

LOCK_CANDIDATE_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_v6_lock_candidate.txt"
)


EXPECTED_CASES = 1992
EXPECTED_TARGETS = 17
EXPECTED_ROWS = 33864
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


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def sha256_file(path):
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


def canonical_text(value):
    if pd.isna(value):
        return ""

    text = str(
        value
    ).strip()

    if text.lower() in {
        "",
        "nan",
        "none",
        "<na>",
    }:
        return ""

    return text


def canonical_numeric(value):
    text = canonical_text(
        value
    )

    if text == "":
        return ""

    try:
        numeric = float(
            text
        )

        if numeric.is_integer():
            return str(
                int(
                    numeric
                )
            )

        return str(
            numeric
        )
    except ValueError:
        return text


def compare_column(
    dataframe,
    left_column,
    right_column,
    numeric=False,
):
    normalizer = (
        canonical_numeric
        if numeric
        else canonical_text
    )

    return (
        dataframe[
            left_column
        ].map(
            normalizer
        )
        != dataframe[
            right_column
        ].map(
            normalizer
        )
    )


def empty_csv_rows(path):
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        dataframe = read_csv(
            path
        )

        return len(
            dataframe
        )
    except pd.errors.EmptyDataError:
        return 0


def validate_wide(
    long_data,
    wide_path,
    value_column,
    targets,
    numeric=False,
):
    wide = read_csv(
        wide_path
    )

    if (
        "case_key"
        not in wide.columns
    ):
        raise RuntimeError(
            f"case_key missing from {wide_path}"
        )

    if len(wide) != EXPECTED_CASES:
        return {
            "rows": int(
                len(wide)
            ),
            "mismatches": -1,
            "missing_targets": [
                target
                for target in targets
                if target not in wide.columns
            ],
        }

    missing_targets = [
        target
        for target in targets
        if target not in wide.columns
    ]

    if missing_targets:
        return {
            "rows": int(
                len(wide)
            ),
            "mismatches": -1,
            "missing_targets": (
                missing_targets
            ),
        }

    pivot = (
        long_data.pivot(
            index="case_key",
            columns="target",
            values=value_column,
        )
        .reindex(
            columns=targets
        )
        .reset_index()
    )

    comparison = wide[
        [
            "case_key",
            *targets,
        ]
    ].merge(
        pivot,
        on="case_key",
        suffixes=(
            "_wide",
            "_long",
        ),
        validate="one_to_one",
    )

    mismatch_count = 0

    for target in targets:
        mismatch_count += int(
            compare_column(
                comparison,
                f"{target}_wide",
                f"{target}_long",
                numeric=numeric,
            ).sum()
        )

    return {
        "rows": int(
            len(wide)
        ),
        "mismatches": int(
            mismatch_count
        ),
        "missing_targets": (
            missing_targets
        ),
    }


def main():
    print()
    print("=" * 94)
    print(
        " Phase 4 Weak Label v2 v6 Final Validation"
    )
    print("=" * 94)

    v5 = read_csv(
        V5_DECISIONS
    )

    v6 = read_csv(
        V6_DECISIONS
    )

    v6_mentions = read_csv(
        V6_MENTIONS
    )

    simulation = read_csv(
        SIMULATION_DECISIONS
    )

    simulation_mentions = read_csv(
        SIMULATION_MENTIONS
    )

    adjustments = read_csv(
        V6_ADJUSTMENTS
    )

    schema_v5 = read_json(
        V5_SCHEMA
    )

    schema_v6 = read_json(
        V6_SCHEMA
    )

    extraction_summary = read_json(
        V6_EXTRACTION_SUMMARY
    )

    active_targets = schema_v6[
        "active_target_order"
    ]

    issues = []

    # ---------------------------------------------------------
    # Basic row and key validation.
    # ---------------------------------------------------------

    for name, dataframe in [
        ("v5", v5),
        ("v6", v6),
        ("simulation", simulation),
    ]:
        if len(dataframe) != EXPECTED_ROWS:
            issues.append(
                f"{name}_row_count:"
                f"{len(dataframe)}"
            )

        duplicate_count = int(
            dataframe[
                [
                    "case_key",
                    "target",
                ]
            ].duplicated().sum()
        )

        if duplicate_count != 0:
            issues.append(
                f"{name}_duplicate_keys:"
                f"{duplicate_count}"
            )

    if v6[
        "case_key"
    ].nunique() != EXPECTED_CASES:
        issues.append(
            "v6_case_count_not_1992"
        )

    if v6[
        "target"
    ].nunique() != EXPECTED_TARGETS:
        issues.append(
            "v6_target_count_not_17"
        )

    # ---------------------------------------------------------
    # Exact official v6 versus simulation comparison.
    # ---------------------------------------------------------

    comparison_columns = [
        "status",
        "target_mask",
        "label_value",
        "positive_evidence_count",
        "negative_evidence_count",
        "uncertain_evidence_count",
        "evidence_count",
        "conflict_flag",
        "decision_source",
        "derived_from_children",
        "evidence_summary",
    ]

    numeric_columns = {
        "target_mask",
        "label_value",
        "positive_evidence_count",
        "negative_evidence_count",
        "uncertain_evidence_count",
        "evidence_count",
        "conflict_flag",
    }

    simulation_compare = v6[
        [
            "case_key",
            "target",
            *comparison_columns,
        ]
    ].merge(
        simulation[
            [
                "case_key",
                "target",
                *comparison_columns,
            ]
        ],
        on=[
            "case_key",
            "target",
        ],
        how="outer",
        suffixes=(
            "_v6",
            "_simulation",
        ),
        indicator=True,
        validate="one_to_one",
    )

    simulation_compare[
        "mismatch_fields"
    ] = ""

    simulation_mismatch_mask = (
        simulation_compare[
            "_merge"
        ]
        != "both"
    )

    for column in comparison_columns:
        mismatch = compare_column(
            simulation_compare,
            f"{column}_v6",
            f"{column}_simulation",
            numeric=(
                column
                in numeric_columns
            ),
        )

        simulation_mismatch_mask = (
            simulation_mismatch_mask
            | mismatch
        )

        simulation_compare.loc[
            mismatch,
            "mismatch_fields",
        ] = (
            simulation_compare.loc[
                mismatch,
                "mismatch_fields",
            ]
            + "|"
            + column
        )

    simulation_mismatches = (
        simulation_compare[
            simulation_mismatch_mask
        ].copy()
    )

    simulation_mismatches.to_csv(
        SIMULATION_MISMATCH_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    if len(
        simulation_mismatches
    ) != 0:
        issues.append(
            "official_v6_differs_from_simulation:"
            f"{len(simulation_mismatches)}"
        )

    # ---------------------------------------------------------
    # Exact mention comparison against simulation.
    # ---------------------------------------------------------

    simulation_mentions[
        "candidate_excluded_numeric"
    ] = pd.to_numeric(
        simulation_mentions[
            "candidate_excluded"
        ],
        errors="coerce",
    ).fillna(
        0
    ).astype(
        int
    )

    expected_mentions = (
        simulation_mentions[
            simulation_mentions[
                "candidate_excluded_numeric"
            ]
            == 0
        ]
        .copy()
    )

    expected_mentions[
        "expected_polarity"
    ] = expected_mentions[
        "candidate_polarity"
    ]

    mention_compare_columns = [
        "case_key",
        "split",
        "normalized_text_sha256",
        "segment_index",
        "target",
        "target_type",
        "matched_text",
        "segment_text",
        "mention_start",
        "mention_end",
        "boilerplate_flag",
    ]

    mention_numeric_columns = {
        "segment_index",
        "mention_start",
        "mention_end",
        "boilerplate_flag",
    }

    mention_compare = v6_mentions[
        [
            "mention_id",
            *mention_compare_columns,
            "polarity",
        ]
    ].merge(
        expected_mentions[
            [
                "mention_id",
                *mention_compare_columns,
                "expected_polarity",
            ]
        ],
        on="mention_id",
        how="outer",
        suffixes=(
            "_v6",
            "_expected",
        ),
        indicator=True,
        validate="one_to_one",
    )

    mention_compare[
        "mismatch_fields"
    ] = ""

    mention_mismatch_mask = (
        mention_compare[
            "_merge"
        ]
        != "both"
    )

    for column in mention_compare_columns:
        mismatch = compare_column(
            mention_compare,
            f"{column}_v6",
            f"{column}_expected",
            numeric=(
                column
                in mention_numeric_columns
            ),
        )

        mention_mismatch_mask = (
            mention_mismatch_mask
            | mismatch
        )

        mention_compare.loc[
            mismatch,
            "mismatch_fields",
        ] = (
            mention_compare.loc[
                mismatch,
                "mismatch_fields",
            ]
            + "|"
            + column
        )

    polarity_mismatch = compare_column(
        mention_compare,
        "polarity",
        "expected_polarity",
        numeric=False,
    )

    mention_mismatch_mask = (
        mention_mismatch_mask
        | polarity_mismatch
    )

    mention_compare.loc[
        polarity_mismatch,
        "mismatch_fields",
    ] = (
        mention_compare.loc[
            polarity_mismatch,
            "mismatch_fields",
        ]
        + "|polarity"
    )

    mention_mismatches = (
        mention_compare[
            mention_mismatch_mask
        ].copy()
    )

    mention_mismatches.to_csv(
        MENTION_MISMATCH_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    if len(
        mention_mismatches
    ) != 0:
        issues.append(
            "official_v6_mentions_differ_from_simulation:"
            f"{len(mention_mismatches)}"
        )

    if len(v6_mentions) != EXPECTED_MENTIONS:
        issues.append(
            "v6_mention_count:"
            f"{len(v6_mentions)}"
        )

    # ---------------------------------------------------------
    # v5 to v6 exact diff.
    # ---------------------------------------------------------

    diff_columns = [
        "status",
        "target_mask",
        "label_value",
        "positive_evidence_count",
        "negative_evidence_count",
        "uncertain_evidence_count",
        "evidence_count",
        "conflict_flag",
        "decision_source",
        "derived_from_children",
        "evidence_summary",
    ]

    diff = v5[
        [
            "case_key",
            "target",
            *diff_columns,
        ]
    ].merge(
        v6[
            [
                "case_key",
                "target",
                *diff_columns,
            ]
        ],
        on=[
            "case_key",
            "target",
        ],
        suffixes=(
            "_v5",
            "_v6",
        ),
        validate="one_to_one",
    )

    diff[
        "status_changed"
    ] = compare_column(
        diff,
        "status_v5",
        "status_v6",
    )

    diff[
        "mask_changed"
    ] = compare_column(
        diff,
        "target_mask_v5",
        "target_mask_v6",
        numeric=True,
    )

    diff[
        "label_changed"
    ] = compare_column(
        diff,
        "label_value_v5",
        "label_value_v6",
        numeric=True,
    )

    diff[
        "conflict_flag_changed"
    ] = compare_column(
        diff,
        "conflict_flag_v5",
        "conflict_flag_v6",
        numeric=True,
    )

    diff[
        "evidence_changed"
    ] = compare_column(
        diff,
        "evidence_summary_v5",
        "evidence_summary_v6",
    )

    diff[
        "decision_changed"
    ] = (
        diff[
            "status_changed"
        ]
        |
        diff[
            "mask_changed"
        ]
        |
        diff[
            "label_changed"
        ]
    )

    diff[
        "flag_only_changed"
    ] = (
        ~diff[
            "decision_changed"
        ]
        &
        diff[
            "conflict_flag_changed"
        ]
    )

    diff[
        "any_change"
    ] = (
        diff[
            "decision_changed"
        ]
        |
        diff[
            "conflict_flag_changed"
        ]
        |
        diff[
            "evidence_changed"
        ]
    )

    changed = diff[
        diff[
            "any_change"
        ]
    ].copy()

    changed.to_csv(
        DIFF_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    decision_change_count = int(
        diff[
            "decision_changed"
        ].sum()
    )

    flag_only_change_count = int(
        diff[
            "flag_only_changed"
        ].sum()
    )

    any_change_count = int(
        diff[
            "any_change"
        ].sum()
    )

    if decision_change_count != 14:
        issues.append(
            "decision_change_count:"
            f"{decision_change_count}"
        )

    if flag_only_change_count != 15:
        issues.append(
            "flag_only_change_count:"
            f"{flag_only_change_count}"
        )

    if any_change_count != 29:
        issues.append(
            "any_change_count:"
            f"{any_change_count}"
        )

    # ---------------------------------------------------------
    # Semantic adjustment validation.
    # ---------------------------------------------------------

    adjustment_count = len(
        adjustments
    )

    excluded_count = int(
        (
            pd.to_numeric(
                adjustments[
                    "excluded"
                ],
                errors="coerce",
            ).fillna(0)
            == 1
        ).sum()
    )

    post_negation_count = int(
        (
            adjustments[
                "semantic_adjustment"
            ]
            == "corrected_post_negation_scope"
        ).sum()
    )

    if adjustment_count != 7:
        issues.append(
            "semantic_adjustment_count:"
            f"{adjustment_count}"
        )

    if excluded_count != 6:
        issues.append(
            "semantic_exclusion_count:"
            f"{excluded_count}"
        )

    if post_negation_count != 1:
        issues.append(
            "post_negation_correction_count:"
            f"{post_negation_count}"
        )

    # ---------------------------------------------------------
    # Conflict validation.
    # ---------------------------------------------------------

    conflicts = v6[
        v6[
            "status"
        ]
        == "conflict"
    ].copy()

    actual_conflicts = {
        (
            row["case_key"],
            row["target"],
        )
        for _, row
        in conflicts.iterrows()
    }

    if actual_conflicts != EXPECTED_CONFLICTS:
        issues.append(
            "unexpected_conflict_set"
        )

    trainable_conflicts = conflicts[
        pd.to_numeric(
            conflicts[
                "target_mask"
            ],
            errors="coerce",
        ).fillna(
            -1
        ) != 0
    ]

    if len(
        trainable_conflicts
    ) != 0:
        issues.append(
            "trainable_conflicts:"
            f"{len(trainable_conflicts)}"
        )

    conflict_labels_present = conflicts[
        conflicts[
            "label_value"
        ].map(
            canonical_text
        )
        != ""
    ]

    if len(
        conflict_labels_present
    ) != 0:
        issues.append(
            "conflicts_with_label_values:"
            f"{len(conflict_labels_present)}"
        )

    # ---------------------------------------------------------
    # Status counts.
    # ---------------------------------------------------------

    status_counts = {
        str(key): int(value)
        for key, value
        in v6[
            "status"
        ].value_counts().items()
    }

    if status_counts != EXPECTED_STATUS_COUNTS:
        issues.append(
            "unexpected_status_counts"
        )

    # ---------------------------------------------------------
    # Schema validation.
    # ---------------------------------------------------------

    schema_terms_unchanged = True

    if (
        schema_v5[
            "active_target_order"
        ]
        != schema_v6[
            "active_target_order"
        ]
    ):
        schema_terms_unchanged = False

    for target in active_targets:
        if (
            schema_v5[
                "targets"
            ][
                target
            ][
                "direct_terms"
            ]
            != schema_v6[
                "targets"
            ][
                target
            ][
                "direct_terms"
            ]
        ):
            schema_terms_unchanged = False

    if not schema_terms_unchanged:
        issues.append(
            "schema_terms_changed"
        )

    term_count = sum(
        len(
            schema_v6[
                "targets"
            ][
                target
            ][
                "direct_terms"
            ]
        )
        for target
        in active_targets
    )

    if term_count != 305:
        issues.append(
            f"schema_term_count:{term_count}"
        )

    if (
        "semantic_policy_v6"
        not in schema_v6
    ):
        issues.append(
            "semantic_policy_v6_missing"
        )

    # ---------------------------------------------------------
    # Wide output consistency.
    # ---------------------------------------------------------

    labels_wide_validation = validate_wide(
        long_data=v6,
        wide_path=V6_LABELS_WIDE,
        value_column="label_value",
        targets=active_targets,
        numeric=True,
    )

    status_wide_validation = validate_wide(
        long_data=v6,
        wide_path=V6_STATUS_WIDE,
        value_column="status",
        targets=active_targets,
        numeric=False,
    )

    mask_wide_validation = validate_wide(
        long_data=v6,
        wide_path=V6_MASK_WIDE,
        value_column="target_mask",
        targets=active_targets,
        numeric=True,
    )

    for name, result in [
        (
            "labels_wide",
            labels_wide_validation,
        ),
        (
            "status_wide",
            status_wide_validation,
        ),
        (
            "mask_wide",
            mask_wide_validation,
        ),
    ]:
        if (
            result[
                "mismatches"
            ]
            != 0
        ):
            issues.append(
                f"{name}_mismatches:"
                f"{result['mismatches']}"
            )

        if result[
            "missing_targets"
        ]:
            issues.append(
                f"{name}_missing_targets"
            )

    # ---------------------------------------------------------
    # Template and extraction summary validation.
    # ---------------------------------------------------------

    template_inconsistency_rows = (
        empty_csv_rows(
            V6_TEMPLATE_INCONSISTENCIES
        )
    )

    if template_inconsistency_rows != 0:
        issues.append(
            "template_inconsistencies:"
            f"{template_inconsistency_rows}"
        )

    if (
        extraction_summary.get(
            "status"
        )
        != "PASSED"
    ):
        issues.append(
            "extraction_summary_not_passed"
        )

    if (
        extraction_summary[
            "counts"
        ][
            "template_output_inconsistencies"
        ]
        != 0
    ):
        issues.append(
            "summary_template_inconsistency"
        )

    # ---------------------------------------------------------
    # Final summary.
    # ---------------------------------------------------------

    validation_status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    file_checksums = {
        str(path.relative_to(PHASE4)): (
            sha256_file(
                path
            )
        )
        for path in [
            V6_SCHEMA,
            V6_DECISIONS,
            V6_MENTIONS,
            V6_LABELS_WIDE,
            V6_STATUS_WIDE,
            V6_MASK_WIDE,
            V6_ADJUSTMENTS,
            V6_EXTRACTION_SUMMARY,
        ]
    }

    summary = {
        "version": "phase4_weak_label_v2_v6",
        "generated_utc": utc_now(),
        "status": validation_status,
        "issues": issues,
        "official_v5_modified_by_validation": False,
        "official_v6_modified_by_validation": False,
        "counts": {
            "cases": int(
                v6[
                    "case_key"
                ].nunique()
            ),
            "targets": int(
                v6[
                    "target"
                ].nunique()
            ),
            "case_target_rows": int(
                len(v6)
            ),
            "mentions": int(
                len(v6_mentions)
            ),
            "semantic_adjustments": int(
                adjustment_count
            ),
            "extra_pulmonary_mass_exclusions": int(
                excluded_count
            ),
            "post_negation_scope_corrections": int(
                post_negation_count
            ),
            "decision_changes_v5_to_v6": int(
                decision_change_count
            ),
            "conflict_flag_only_changes": int(
                flag_only_change_count
            ),
            "any_changed_case_targets": int(
                any_change_count
            ),
            "conflicts": int(
                len(conflicts)
            ),
            "template_output_inconsistencies": int(
                template_inconsistency_rows
            ),
            "status_counts": status_counts,
        },
        "exact_comparisons": {
            "v6_vs_simulation_mismatches": int(
                len(
                    simulation_mismatches
                )
            ),
            "v6_mentions_vs_simulation_mismatches": int(
                len(
                    mention_mismatches
                )
            ),
        },
        "schema": {
            "active_targets": int(
                len(
                    active_targets
                )
            ),
            "term_count": int(
                term_count
            ),
            "terms_unchanged_from_v5": (
                schema_terms_unchanged
            ),
            "semantic_policy_present": (
                "semantic_policy_v6"
                in schema_v6
            ),
        },
        "wide_output_validation": {
            "labels": (
                labels_wide_validation
            ),
            "status": (
                status_wide_validation
            ),
            "mask": (
                mask_wide_validation
            ),
        },
        "conflict_case_targets": [
            {
                "case_key": case_key,
                "target": target,
            }
            for case_key, target
            in sorted(
                actual_conflicts
            )
        ],
        "sha256": file_checksums,
        "outputs": {
            "validation_summary": str(
                SUMMARY_OUTPUT
            ),
            "v5_v6_exact_diff": str(
                DIFF_OUTPUT
            ),
            "v6_vs_simulation_mismatches": str(
                SIMULATION_MISMATCH_OUTPUT
            ),
            "mention_mismatches": str(
                MENTION_MISMATCH_OUTPUT
            ),
            "lock_candidate": str(
                LOCK_CANDIDATE_OUTPUT
            ),
        },
    }

    SUMMARY_OUTPUT.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lock_lines = [
        "=" * 96,
        "WEAK LABEL V2 V6 LOCK CANDIDATE",
        "=" * 96,
        "",
        f"STATUS: {validation_status}",
        f"GENERATED UTC: {summary['generated_utc']}",
        "",
        f"Cases: {EXPECTED_CASES}",
        f"Targets: {EXPECTED_TARGETS}",
        f"Case-target rows: {len(v6)}",
        f"Mentions: {len(v6_mentions)}",
        f"Decision changes v5→v6: {decision_change_count}",
        f"Conflict-flag-only changes: {flag_only_change_count}",
        f"Final conflicts: {len(conflicts)}",
        f"Template inconsistencies: {template_inconsistency_rows}",
        "",
        "FINAL CONFLICT CASE-TARGETS:",
    ]

    for case_key, target in sorted(
        actual_conflicts
    ):
        lock_lines.append(
            f"- {case_key} :: {target}"
        )

    lock_lines.extend(
        [
            "",
            "STATUS COUNTS:",
            json.dumps(
                status_counts,
                ensure_ascii=False,
                indent=2,
            ),
            "",
            "ISSUES:",
            (
                "\n".join(
                    f"- {issue}"
                    for issue in issues
                )
                if issues
                else "- none"
            ),
            "",
            "This file is a lock candidate only.",
            "No files were modified by this validation.",
        ]
    )

    LOCK_CANDIDATE_OUTPUT.write_text(
        "\n".join(
            lock_lines
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 94)
    print(
        " Weak Label v2 v6 Final Validation Summary"
    )
    print("=" * 94)
    print(
        f"Status                           : "
        f"{validation_status}"
    )
    print(
        f"Case-target rows                 : "
        f"{len(v6)}"
    )
    print(
        f"Mentions                         : "
        f"{len(v6_mentions)}"
    )
    print(
        f"v6 vs simulation mismatches      : "
        f"{len(simulation_mismatches)}"
    )
    print(
        f"Mention simulation mismatches    : "
        f"{len(mention_mismatches)}"
    )
    print(
        f"Decision changes v5 -> v6        : "
        f"{decision_change_count}"
    )
    print(
        f"Conflict-flag-only changes       : "
        f"{flag_only_change_count}"
    )
    print(
        f"Any changed case-targets         : "
        f"{any_change_count}"
    )
    print(
        f"Final conflicts                  : "
        f"{len(conflicts)}"
    )
    print(
        f"Wide output mismatches           : "
        f"{labels_wide_validation['mismatches'] + status_wide_validation['mismatches'] + mask_wide_validation['mismatches']}"
    )
    print(
        f"Template inconsistencies         : "
        f"{template_inconsistency_rows}"
    )
    print()
    print(f"Summary : {SUMMARY_OUTPUT}")
    print(f"Diff    : {DIFF_OUTPUT}")
    print(f"Lock    : {LOCK_CANDIDATE_OUTPUT}")
    print("=" * 94)

    if validation_status != "PASSED":
        raise RuntimeError(
            "Final v6 validation failed: "
            + " | ".join(
                issues
            )
        )


if __name__ == "__main__":
    main()
