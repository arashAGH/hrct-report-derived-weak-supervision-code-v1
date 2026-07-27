#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

ROOT = PHASE4 / "03_weak_label_v2"

DECISIONS_PATH = (
    ROOT
    / "outputs"
    / "weak_label_v2_case_target_pilot_v5.csv"
)

MENTIONS_PATH = (
    ROOT
    / "evidence"
    / "weak_label_v2_mentions_pilot_v5.csv"
)

REPORT_MANIFEST_PATH = (
    ROOT
    / "evidence"
    / "canonical_report_manifest_v1.csv"
)

OUTPUT_DIR = (
    ROOT
    / "audits"
    / "global_conflicts_v1"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "global_conflict_audit_summary_v1.json"
)

TARGET_SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "global_conflict_target_summary_v1.csv"
)

ALL_MIXED_OUTPUT = (
    OUTPUT_DIR
    / "all_mixed_polarity_case_targets_v1.csv"
)

POSITIVE_NEGATIVE_OUTPUT = (
    OUTPUT_DIR
    / "positive_negative_conflicts_v1.csv"
)

POSITIVE_UNCERTAIN_OUTPUT = (
    OUTPUT_DIR
    / "positive_uncertain_mixed_v1.csv"
)

NEGATIVE_UNCERTAIN_OUTPUT = (
    OUTPUT_DIR
    / "negative_uncertain_mixed_v1.csv"
)

FLAG_MISMATCH_OUTPUT = (
    OUTPUT_DIR
    / "conflict_flag_mismatches_v1.csv"
)

COUNT_MISMATCH_OUTPUT = (
    OUTPUT_DIR
    / "decision_mention_count_mismatches_v1.csv"
)

V6_IMPACT_OUTPUT = (
    OUTPUT_DIR
    / "proposed_v6_conflict_impact_v1.csv"
)

REVIEW_OUTPUT = (
    OUTPUT_DIR
    / "global_conflict_priority_review_v1.txt"
)


EXPECTED_CASES = 1992
EXPECTED_TARGETS = 17
EXPECTED_ROWS = (
    EXPECTED_CASES
    * EXPECTED_TARGETS
)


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


def read_report(path_value):
    path = Path(
        str(path_value)
    )

    if not path.exists():
        return "[REPORT FILE MISSING]"

    return path.read_text(
        encoding="utf-8-sig"
    ).strip()


def numeric_series(
    dataframe,
    column,
):
    if column not in dataframe.columns:
        return pd.Series(
            0,
            index=dataframe.index,
            dtype="int64",
        )

    return (
        pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )


def unique_join(values):
    cleaned = sorted(
        {
            str(value).strip()
            for value in values
            if str(value).strip()
        }
    )

    return " || ".join(
        cleaned
    )


def classify_mixed_type(row):
    positive = (
        row["positive_mentions"]
        > 0
    )

    negative = (
        row["negative_mentions"]
        > 0
    )

    uncertain = (
        row["uncertain_mentions"]
        > 0
    )

    if positive and negative and uncertain:
        return (
            "positive_negative_uncertain"
        )

    if positive and negative:
        return "positive_negative"

    if positive and uncertain:
        return "positive_uncertain"

    if negative and uncertain:
        return "negative_uncertain"

    return ""


def bool_to_int(value):
    return int(
        bool(value)
    )


def main():
    print()
    print("=" * 90)
    print(
        " Phase 4 Global Conflict Audit v1"
    )
    print("=" * 90)

    decisions = read_csv(
        DECISIONS_PATH
    )

    mentions = read_csv(
        MENTIONS_PATH
    )

    reports = read_csv(
        REPORT_MANIFEST_PATH
    )

    keys = [
        "case_key",
        "target",
    ]

    if len(decisions) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Decision rows={len(decisions)}, "
            f"expected={EXPECTED_ROWS}"
        )

    if decisions[
        keys
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate case-target decisions."
        )

    if decisions[
        "case_key"
    ].nunique() != EXPECTED_CASES:
        raise RuntimeError(
            "Unexpected number of cases."
        )

    if decisions[
        "target"
    ].nunique() != EXPECTED_TARGETS:
        raise RuntimeError(
            "Unexpected number of targets."
        )

    required_mention_columns = {
        "case_key",
        "target",
        "polarity",
        "matched_text",
    }

    missing_mention_columns = (
        required_mention_columns
        - set(
            mentions.columns
        )
    )

    if missing_mention_columns:
        raise RuntimeError(
            "Missing mention columns: "
            + ", ".join(
                sorted(
                    missing_mention_columns
                )
            )
        )

    # ---------------------------------------------------------
    # Aggregate mention counts by case-target.
    # ---------------------------------------------------------

    polarity_counts = (
        mentions.groupby(
            keys
            + [
                "polarity",
            ],
            dropna=False,
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reset_index()
    )

    for polarity in [
        "present",
        "absent",
        "uncertain",
    ]:
        if polarity not in (
            polarity_counts.columns
        ):
            polarity_counts[
                polarity
            ] = 0

    polarity_counts = (
        polarity_counts.rename(
            columns={
                "present":
                    "positive_mentions",
                "absent":
                    "negative_mentions",
                "uncertain":
                    "uncertain_mentions",
            }
        )
    )

    term_summary = (
        mentions.groupby(
            keys
            + [
                "polarity",
            ],
            dropna=False,
        )[
            "matched_text"
        ]
        .agg(
            unique_join
        )
        .unstack(
            fill_value=""
        )
        .reset_index()
    )

    for polarity in [
        "present",
        "absent",
        "uncertain",
    ]:
        if polarity not in (
            term_summary.columns
        ):
            term_summary[
                polarity
            ] = ""

    term_summary = term_summary.rename(
        columns={
            "present":
                "positive_terms",
            "absent":
                "negative_terms",
            "uncertain":
                "uncertain_terms",
        }
    )

    audit = decisions.merge(
        polarity_counts,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    audit = audit.merge(
        term_summary,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    for column in [
        "positive_mentions",
        "negative_mentions",
        "uncertain_mentions",
    ]:
        audit[column] = (
            pd.to_numeric(
                audit[column],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

    for column in [
        "positive_terms",
        "negative_terms",
        "uncertain_terms",
    ]:
        audit[column] = (
            audit[column]
            .fillna("")
            .astype(str)
        )

    audit[
        "has_positive"
    ] = (
        audit[
            "positive_mentions"
        ]
        > 0
    )

    audit[
        "has_negative"
    ] = (
        audit[
            "negative_mentions"
        ]
        > 0
    )

    audit[
        "has_uncertain"
    ] = (
        audit[
            "uncertain_mentions"
        ]
        > 0
    )

    audit[
        "mixed_type"
    ] = audit.apply(
        classify_mixed_type,
        axis=1,
    )

    audit[
        "is_mixed_polarity"
    ] = (
        audit[
            "mixed_type"
        ]
        != ""
    )

    audit[
        "is_positive_negative_conflict"
    ] = (
        audit[
            "has_positive"
        ]
        &
        audit[
            "has_negative"
        ]
    )

    # ---------------------------------------------------------
    # Validate decision evidence counts.
    # ---------------------------------------------------------

    audit[
        "decision_positive_count"
    ] = numeric_series(
        audit,
        "positive_evidence_count",
    )

    audit[
        "decision_negative_count"
    ] = numeric_series(
        audit,
        "negative_evidence_count",
    )

    audit[
        "decision_uncertain_count"
    ] = numeric_series(
        audit,
        "uncertain_evidence_count",
    )

    audit[
        "decision_conflict_flag"
    ] = numeric_series(
        audit,
        "conflict_flag",
    )

    audit[
        "positive_count_mismatch"
    ] = (
        audit[
            "decision_positive_count"
        ]
        != audit[
            "positive_mentions"
        ]
    )

    audit[
        "negative_count_mismatch"
    ] = (
        audit[
            "decision_negative_count"
        ]
        != audit[
            "negative_mentions"
        ]
    )

    audit[
        "uncertain_count_mismatch"
    ] = (
        audit[
            "decision_uncertain_count"
        ]
        != audit[
            "uncertain_mentions"
        ]
    )

    count_mismatches = audit[
        audit[
            [
                "positive_count_mismatch",
                "negative_count_mismatch",
                "uncertain_count_mismatch",
            ]
        ].any(
            axis=1
        )
    ].copy()

    count_mismatches.to_csv(
        COUNT_MISMATCH_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    expected_conflict_flag = (
        audit[
            "is_positive_negative_conflict"
        ]
        .astype(int)
    )

    audit[
        "expected_conflict_flag"
    ] = expected_conflict_flag

    audit[
        "conflict_flag_matches_evidence"
    ] = (
        audit[
            "decision_conflict_flag"
        ]
        == audit[
            "expected_conflict_flag"
        ]
    )

    flag_mismatches = audit[
        ~audit[
            "conflict_flag_matches_evidence"
        ]
    ].copy()

    flag_mismatches.to_csv(
        FLAG_MISMATCH_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------
    # Simulate proposed v6 conflict policy.
    # ---------------------------------------------------------

    audit[
        "proposed_v6_status"
    ] = audit[
        "status"
    ]

    audit[
        "proposed_v6_target_mask"
    ] = audit[
        "target_mask"
    ]

    audit[
        "proposed_v6_label_value"
    ] = audit[
        "label_value"
    ]

    conflict_selector = audit[
        "is_positive_negative_conflict"
    ]

    audit.loc[
        conflict_selector,
        "proposed_v6_status",
    ] = "conflict"

    audit.loc[
        conflict_selector,
        "proposed_v6_target_mask",
    ] = "0"

    audit.loc[
        conflict_selector,
        "proposed_v6_label_value",
    ] = ""

    audit[
        "status_would_change"
    ] = (
        audit[
            "status"
        ]
        != audit[
            "proposed_v6_status"
        ]
    )

    audit[
        "mask_would_change"
    ] = (
        audit[
            "target_mask"
        ].astype(str)
        != audit[
            "proposed_v6_target_mask"
        ].astype(str)
    )

    audit[
        "label_would_change"
    ] = (
        audit[
            "label_value"
        ].astype(str)
        != audit[
            "proposed_v6_label_value"
        ].astype(str)
    )

    audit[
        "would_change_in_v6"
    ] = (
        audit[
            "status_would_change"
        ]
        |
        audit[
            "mask_would_change"
        ]
        |
        audit[
            "label_would_change"
        ]
    )

    # ---------------------------------------------------------
    # Add report paths and text only to relevant rows.
    # ---------------------------------------------------------

    report_info_columns = [
        "case_key",
        "report_absolute_path",
    ]

    for optional in [
        "normalized_text_sha256",
        "normalized_duplicate_group_size",
    ]:
        if optional in reports.columns:
            report_info_columns.append(
                optional
            )

    report_info = reports[
        report_info_columns
    ].drop_duplicates(
        "case_key"
    )

    relevant = audit[
        audit[
            "is_mixed_polarity"
        ]
        |
        audit[
            "would_change_in_v6"
        ]
        |
        ~audit[
            "conflict_flag_matches_evidence"
        ]
    ].copy()

    relevant = relevant.merge(
        report_info,
        on="case_key",
        how="left",
        validate="many_to_one",
    )

    relevant[
        "report_text"
    ] = relevant[
        "report_absolute_path"
    ].map(
        read_report
    )

    all_mixed = relevant[
        relevant[
            "is_mixed_polarity"
        ]
    ].copy()

    positive_negative = relevant[
        relevant[
            "is_positive_negative_conflict"
        ]
    ].copy()

    positive_uncertain = relevant[
        relevant[
            "mixed_type"
        ].isin(
            [
                "positive_uncertain",
                "positive_negative_uncertain",
            ]
        )
    ].copy()

    negative_uncertain = relevant[
        relevant[
            "mixed_type"
        ].isin(
            [
                "negative_uncertain",
                "positive_negative_uncertain",
            ]
        )
    ].copy()

    proposed_impact = relevant[
        relevant[
            "would_change_in_v6"
        ]
    ].copy()

    all_mixed.to_csv(
        ALL_MIXED_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    positive_negative.to_csv(
        POSITIVE_NEGATIVE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    positive_uncertain.to_csv(
        POSITIVE_UNCERTAIN_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    negative_uncertain.to_csv(
        NEGATIVE_UNCERTAIN_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    proposed_impact.to_csv(
        V6_IMPACT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------
    # Target-level summary.
    # ---------------------------------------------------------

    target_rows = []

    for target, group in audit.groupby(
        "target",
        sort=True,
    ):
        target_rows.append(
            {
                "target": target,
                "case_target_rows": int(
                    len(group)
                ),
                "positive_negative": int(
                    group[
                        "is_positive_negative_conflict"
                    ].sum()
                ),
                "positive_uncertain_only": int(
                    (
                        group["mixed_type"]
                        == "positive_uncertain"
                    ).sum()
                ),
                "negative_uncertain_only": int(
                    (
                        group["mixed_type"]
                        == "negative_uncertain"
                    ).sum()
                ),
                "triple_mixed": int(
                    (
                        group["mixed_type"]
                        == (
                            "positive_negative_uncertain"
                        )
                    ).sum()
                ),
                "current_conflict_flag": int(
                    (
                        group[
                            "decision_conflict_flag"
                        ]
                        == 1
                    ).sum()
                ),
                "currently_status_conflict": int(
                    (
                        group["status"]
                        == "conflict"
                    ).sum()
                ),
                "currently_trainable_conflicts": int(
                    (
                        group[
                            "is_positive_negative_conflict"
                        ]
                        &
                        (
                            group[
                                "target_mask"
                            ].astype(str)
                            == "1"
                        )
                    ).sum()
                ),
                "proposed_v6_changes": int(
                    group[
                        "would_change_in_v6"
                    ].sum()
                ),
            }
        )

    target_summary = pd.DataFrame(
        target_rows
    )

    target_summary.to_csv(
        TARGET_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------
    # Human-readable review.
    # ---------------------------------------------------------

    mixed_type_counts = {
        str(key): int(value)
        for key, value
        in all_mixed[
            "mixed_type"
        ].value_counts().items()
    }

    current_status_counts = {
        str(key): int(value)
        for key, value
        in positive_negative[
            "status"
        ].value_counts().items()
    }

    sections = [
        "=" * 116,
        "GLOBAL CONFLICT AUDIT",
        "=" * 116,
        "",
        f"DECISION ROWS: {len(decisions)}",
        f"MENTION ROWS: {len(mentions)}",
        (
            "MIXED-POLARITY CASE-TARGETS: "
            f"{len(all_mixed)}"
        ),
        (
            "POSITIVE + NEGATIVE CONFLICTS: "
            f"{len(positive_negative)}"
        ),
        (
            "PROPOSED V6 CHANGES: "
            f"{len(proposed_impact)}"
        ),
        (
            "CONFLICT-FLAG MISMATCHES: "
            f"{len(flag_mismatches)}"
        ),
        (
            "DECISION/MENTION COUNT MISMATCHES: "
            f"{len(count_mismatches)}"
        ),
        "",
        "MIXED-TYPE COUNTS:",
        json.dumps(
            mixed_type_counts,
            ensure_ascii=False,
            indent=2,
        ),
        "",
        (
            "CURRENT STATUS OF "
            "POSITIVE+NEGATIVE CONFLICTS:"
        ),
        json.dumps(
            current_status_counts,
            ensure_ascii=False,
            indent=2,
        ),
        "",
        "#" * 116,
        "TARGET SUMMARY",
        "#" * 116,
        target_summary.to_string(
            index=False
        ),
        "",
        "#" * 116,
        "POSITIVE + NEGATIVE CONFLICT CASES",
        "#" * 116,
        "",
    ]

    if len(positive_negative) == 0:
        sections.extend(
            [
                "[NO POSITIVE+NEGATIVE CASES]",
                "",
            ]
        )
    else:
        for _, row in (
            positive_negative.sort_values(
                [
                    "target",
                    "case_key",
                ]
            ).iterrows()
        ):
            sections.extend(
                [
                    "-" * 116,
                    f"CASE: {row['case_key']}",
                    f"SPLIT: {row['split']}",
                    f"TARGET: {row['target']}",
                    (
                        "CURRENT STATUS / MASK / LABEL: "
                        f"{row['status']} / "
                        f"{row['target_mask']} / "
                        f"{row['label_value']}"
                    ),
                    (
                        "PROPOSED V6 STATUS / MASK / LABEL: "
                        f"{row['proposed_v6_status']} / "
                        f"{row['proposed_v6_target_mask']} / "
                        f"{row['proposed_v6_label_value']}"
                    ),
                    (
                        "POSITIVE TERMS: "
                        f"{row['positive_terms']}"
                    ),
                    (
                        "NEGATIVE TERMS: "
                        f"{row['negative_terms']}"
                    ),
                    (
                        "UNCERTAIN TERMS: "
                        f"{row['uncertain_terms']}"
                    ),
                    (
                        "CURRENT CONFLICT FLAG: "
                        f"{row['decision_conflict_flag']}"
                    ),
                    (
                        "EVIDENCE SUMMARY: "
                        f"{row.get('evidence_summary', '')}"
                    ),
                    "-" * 116,
                    str(
                        row["report_text"]
                    )[:3500],
                    "",
                ]
            )

    sections.extend(
        [
            "#" * 116,
            "POSITIVE / UNCERTAIN OR NEGATIVE / UNCERTAIN MIXTURES",
            "#" * 116,
            "",
        ]
    )

    uncertain_mixed = all_mixed[
        all_mixed[
            "has_uncertain"
        ]
    ].copy()

    if len(uncertain_mixed) == 0:
        sections.extend(
            [
                "[NO UNCERTAINTY MIXTURES]",
                "",
            ]
        )
    else:
        for _, row in (
            uncertain_mixed.sort_values(
                [
                    "target",
                    "case_key",
                ]
            ).iterrows()
        ):
            sections.extend(
                [
                    "-" * 116,
                    f"CASE: {row['case_key']}",
                    f"TARGET: {row['target']}",
                    f"MIXED TYPE: {row['mixed_type']}",
                    (
                        "CURRENT STATUS / MASK: "
                        f"{row['status']} / "
                        f"{row['target_mask']}"
                    ),
                    (
                        "POSITIVE TERMS: "
                        f"{row['positive_terms']}"
                    ),
                    (
                        "NEGATIVE TERMS: "
                        f"{row['negative_terms']}"
                    ),
                    (
                        "UNCERTAIN TERMS: "
                        f"{row['uncertain_terms']}"
                    ),
                    "-" * 116,
                    str(
                        row["report_text"]
                    )[:2800],
                    "",
                ]
            )

    REVIEW_OUTPUT.write_text(
        "\n".join(sections),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Structural audit status.
    # ---------------------------------------------------------

    issues = []

    if len(count_mismatches) != 0:
        issues.append(
            "decision_mention_count_mismatch"
        )

    if len(flag_mismatches) != 0:
        issues.append(
            "conflict_flag_evidence_mismatch"
        )

    status = (
        "PASSED"
        if not issues
        else "REVIEW_REQUIRED"
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": status,
        "audit_only": True,
        "labels_modified": False,
        "schema_modified": False,
        "extractor_modified": False,
        "issues": issues,
        "counts": {
            "cases": EXPECTED_CASES,
            "targets": EXPECTED_TARGETS,
            "decision_rows": int(
                len(decisions)
            ),
            "mention_rows": int(
                len(mentions)
            ),
            "mixed_polarity_case_targets": int(
                len(all_mixed)
            ),
            "positive_negative_conflicts": int(
                len(positive_negative)
            ),
            "positive_uncertain_mixed": int(
                len(positive_uncertain)
            ),
            "negative_uncertain_mixed": int(
                len(negative_uncertain)
            ),
            "current_conflict_flags": int(
                (
                    audit[
                        "decision_conflict_flag"
                    ]
                    == 1
                ).sum()
            ),
            "current_status_conflict": int(
                (
                    audit["status"]
                    == "conflict"
                ).sum()
            ),
            "currently_trainable_positive_negative_conflicts": int(
                (
                    audit[
                        "is_positive_negative_conflict"
                    ]
                    &
                    (
                        audit[
                            "target_mask"
                        ].astype(str)
                        == "1"
                    )
                ).sum()
            ),
            "proposed_v6_changed_case_targets": int(
                len(proposed_impact)
            ),
            "conflict_flag_mismatches": int(
                len(flag_mismatches)
            ),
            "decision_mention_count_mismatches": int(
                len(count_mismatches)
            ),
            "mixed_type_counts": (
                mixed_type_counts
            ),
        },
        "proposed_v6_policy": {
            "condition": (
                "positive_evidence_count > 0 "
                "AND negative_evidence_count > 0"
            ),
            "status": "conflict",
            "target_mask": 0,
            "label_value": (
                "empty / non-trainable"
            ),
            "uncertainty_logic_changed": False,
            "schema_terms_changed": False,
        },
        "outputs": {
            "target_summary": str(
                TARGET_SUMMARY_OUTPUT
            ),
            "all_mixed": str(
                ALL_MIXED_OUTPUT
            ),
            "positive_negative": str(
                POSITIVE_NEGATIVE_OUTPUT
            ),
            "positive_uncertain": str(
                POSITIVE_UNCERTAIN_OUTPUT
            ),
            "negative_uncertain": str(
                NEGATIVE_UNCERTAIN_OUTPUT
            ),
            "flag_mismatches": str(
                FLAG_MISMATCH_OUTPUT
            ),
            "count_mismatches": str(
                COUNT_MISMATCH_OUTPUT
            ),
            "proposed_v6_impact": str(
                V6_IMPACT_OUTPUT
            ),
            "priority_review": str(
                REVIEW_OUTPUT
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

    print()
    print("=" * 90)
    print(
        " Global Conflict Audit Summary"
    )
    print("=" * 90)
    print(
        f"Status                              : "
        f"{status}"
    )
    print(
        f"Decision rows                       : "
        f"{len(decisions)}"
    )
    print(
        f"Mixed-polarity case-targets         : "
        f"{len(all_mixed)}"
    )
    print(
        f"Positive + negative conflicts       : "
        f"{len(positive_negative)}"
    )
    print(
        f"Currently trainable conflicts       : "
        f"{summary['counts']['currently_trainable_positive_negative_conflicts']}"
    )
    print(
        f"Proposed v6 changed case-targets    : "
        f"{len(proposed_impact)}"
    )
    print(
        f"Conflict-flag mismatches            : "
        f"{len(flag_mismatches)}"
    )
    print(
        f"Decision/mention count mismatches   : "
        f"{len(count_mismatches)}"
    )
    print()
    print(f"Summary: {SUMMARY_OUTPUT}")
    print(f"Review : {REVIEW_OUTPUT}")
    print("=" * 90)
    print()
    print(
        "Audit completed. No labels, schemas "
        "or extractor rules were modified."
    )


if __name__ == "__main__":
    main()
