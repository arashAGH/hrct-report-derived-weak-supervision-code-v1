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

WEAK_ROOT = (
    PHASE4
    / "03_weak_label_v2"
)

SCHEMA_PATH = (
    WEAK_ROOT
    / "configs"
    / "weak_label_v2_schema_17_v6.json"
)

MENTIONS_PATH = (
    WEAK_ROOT
    / "evidence"
    / "weak_label_v2_mentions_pilot_v6.csv"
)

DECISIONS_PATH = (
    WEAK_ROOT
    / "outputs"
    / "weak_label_v2_case_target_pilot_v6.csv"
)

REPORT_MANIFEST_PATH = (
    WEAK_ROOT
    / "evidence"
    / "canonical_report_manifest_v1.csv"
)

LEGACY_LABELS_PATH = (
    PHASE4
    / "01_canonical_dataset"
    / "metadata"
    / "labels_structured.csv"
)

AUDIT_DIR = (
    WEAK_ROOT
    / "audits"
    / "weak_label_v2_disagreement_audit_v6"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


SUMMARY_CSV = (
    AUDIT_DIR
    / "disagreement_target_summary_v6.csv"
)

ALL_CASES_CSV = (
    AUDIT_DIR
    / "disagreement_cases_v6.csv"
)

TERM_COUNTS_CSV = (
    AUDIT_DIR
    / "disagreement_positive_term_counts_v6.csv"
)

TEMPLATE_COUNTS_CSV = (
    AUDIT_DIR
    / "disagreement_template_clusters_v6.csv"
)

DECISION_SOURCE_CSV = (
    AUDIT_DIR
    / "decision_source_summary_v6.csv"
)

PRIORITY_REVIEW_TXT = (
    AUDIT_DIR
    / "priority_disagreement_review_v6.txt"
)

SUMMARY_JSON = (
    AUDIT_DIR
    / "disagreement_audit_summary_v6.json"
)


EXPECTED_CASES = 1992
EXPECTED_TARGETS = 17
EXPECTED_CASE_TARGETS = (
    EXPECTED_CASES
    * EXPECTED_TARGETS
)

PRIORITY_TARGETS = [
    "airway_abnormality",
    "bronchiectasis",
    "extra_pulmonary_report_abnormality",
    "attenuation_abnormality",
    "emphysema",
    "pleural_effusion",
    "lymphadenopathy",
    "atelectasis",
    "pleural_or_mediastinal_abnormality",
    "reticulation_or_fibrosis",
]

MAX_REVIEW_CASES_PER_CATEGORY = 12
MAX_REPORT_CHARACTERS = 1800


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
            f"Required JSON missing: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def numeric_series(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def discrepancy_category(row):
    legacy = row[
        "legacy_label_numeric"
    ]

    new_label = row[
        "new_label_numeric"
    ]

    status = row[
        "status"
    ]

    if pd.isna(legacy):
        return "legacy_missing"

    if status == "present":
        if int(legacy) == 1:
            return "agreement_positive"

        return "new_positive_legacy_negative"

    if status == "absent":
        if int(legacy) == 0:
            return "agreement_negative"

        return "new_negative_legacy_positive"

    if int(legacy) == 1:
        return "new_unresolved_legacy_positive"

    return "new_unresolved_legacy_negative"


def load_report_text(path_value):
    path = Path(
        str(path_value)
    )

    if not path.exists():
        return "[REPORT FILE MISSING]"

    return path.read_text(
        encoding="utf-8-sig"
    ).strip()


def main():
    print()
    print("=" * 82)
    print(
        " Phase 4 Weak Label v2 "
        "Disagreement Audit v6"
    )
    print("=" * 82)

    schema = read_json(
        SCHEMA_PATH
    )

    mentions = read_csv(
        MENTIONS_PATH
    )

    decisions = read_csv(
        DECISIONS_PATH
    )

    reports = read_csv(
        REPORT_MANIFEST_PATH
    )

    legacy = read_csv(
        LEGACY_LABELS_PATH
    )

    active_targets = schema[
        "active_target_order"
    ]

    if len(active_targets) != EXPECTED_TARGETS:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGETS} targets, "
            f"found {len(active_targets)}."
        )

    if len(decisions) != EXPECTED_CASE_TARGETS:
        raise RuntimeError(
            f"Expected {EXPECTED_CASE_TARGETS} "
            f"case-target rows, found {len(decisions)}."
        )

    if len(reports) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} reports, "
            f"found {len(reports)}."
        )

    if decisions[
        [
            "case_key",
            "target",
        ]
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate case-target decisions found."
        )

    for target in active_targets:
        if target not in legacy.columns:
            raise RuntimeError(
                f"Legacy target missing: {target}"
            )

    legacy_long = legacy[
        [
            "case_key",
            *active_targets,
        ]
    ].melt(
        id_vars=[
            "case_key",
        ],
        value_vars=active_targets,
        var_name="target",
        value_name="legacy_label",
    )

    comparison = decisions.merge(
        legacy_long,
        on=[
            "case_key",
            "target",
        ],
        how="left",
        validate="one_to_one",
    )

    comparison = comparison.merge(
        reports[
            [
                "case_key",
                "report_absolute_path",
                "report_txt_path",
                "normalized_text_sha256",
                "normalized_duplicate_group_size",
            ]
        ],
        on="case_key",
        how="left",
        suffixes=(
            "",
            "_report",
        ),
        validate="many_to_one",
    )

    comparison[
        "legacy_label_numeric"
    ] = numeric_series(
        comparison[
            "legacy_label"
        ]
    )

    comparison[
        "new_label_numeric"
    ] = numeric_series(
        comparison[
            "label_value"
        ]
    )

    comparison[
        "discrepancy_category"
    ] = comparison.apply(
        discrepancy_category,
        axis=1,
    )

    disagreement_categories = {
        "new_positive_legacy_negative",
        "new_negative_legacy_positive",
        "new_unresolved_legacy_positive",
    }

    disagreements = comparison[
        comparison[
            "discrepancy_category"
        ].isin(
            disagreement_categories
        )
    ].copy()

    print(
        f"All case-target rows : "
        f"{len(comparison)}"
    )

    print(
        f"Disagreement rows    : "
        f"{len(disagreements)}"
    )

    # ---------------------------------------------------------------
    # Add complete report text only to disagreement rows.
    # ---------------------------------------------------------------

    report_text_cache = {}

    for path_value in disagreements[
        "report_absolute_path"
    ].unique():
        report_text_cache[
            path_value
        ] = load_report_text(
            path_value
        )

    disagreements[
        "report_text"
    ] = disagreements[
        "report_absolute_path"
    ].map(
        report_text_cache
    )

    # ---------------------------------------------------------------
    # Mention-level evidence aggregation.
    # ---------------------------------------------------------------

    mention_summary = (
        mentions.groupby(
            [
                "case_key",
                "target",
            ],
            dropna=False,
        )
        .agg(
            matched_terms=(
                "matched_text",
                lambda values: (
                    " || ".join(
                        sorted(
                            set(
                                str(value)
                                for value
                                in values
                                if str(value)
                            )
                        )
                    )
                ),
            ),
            mention_polarities=(
                "polarity",
                lambda values: (
                    " || ".join(
                        sorted(
                            set(
                                str(value)
                                for value
                                in values
                                if str(value)
                            )
                        )
                    )
                ),
            ),
            negation_cues=(
                "negation_cue",
                lambda values: (
                    " || ".join(
                        sorted(
                            set(
                                str(value)
                                for value
                                in values
                                if str(value)
                            )
                        )
                    )
                ),
            ),
            uncertainty_cues=(
                "uncertainty_cue",
                lambda values: (
                    " || ".join(
                        sorted(
                            set(
                                str(value)
                                for value
                                in values
                                if str(value)
                            )
                        )
                    )
                ),
            ),
            evidence_segments=(
                "segment_text",
                lambda values: (
                    " || ".join(
                        sorted(
                            set(
                                str(value)
                                for value
                                in values
                                if str(value)
                            )
                        )
                    )
                ),
            ),
        )
        .reset_index()
    )

    disagreements = disagreements.merge(
        mention_summary,
        on=[
            "case_key",
            "target",
        ],
        how="left",
        validate="one_to_one",
    )

    fill_columns = [
        "matched_terms",
        "mention_polarities",
        "negation_cues",
        "uncertainty_cues",
        "evidence_segments",
    ]

    for column in fill_columns:
        disagreements[
            column
        ] = disagreements[
            column
        ].fillna(
            ""
        )

    output_columns = [
        "case_key",
        "split",
        "target",
        "discrepancy_category",
        "legacy_label",
        "status",
        "label_value",
        "target_mask",
        "decision_source",
        "derived_from_children",
        "positive_evidence_count",
        "negative_evidence_count",
        "uncertain_evidence_count",
        "conflict_flag",
        "matched_terms",
        "mention_polarities",
        "negation_cues",
        "uncertainty_cues",
        "evidence_summary",
        "evidence_segments",
        "normalized_text_sha256",
        "normalized_duplicate_group_size",
        "report_txt_path",
        "report_absolute_path",
        "report_text",
    ]

    disagreements[
        output_columns
    ].sort_values(
        [
            "target",
            "discrepancy_category",
            "case_key",
        ]
    ).to_csv(
        ALL_CASES_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------
    # Per-target summary.
    # ---------------------------------------------------------------

    target_summary_rows = []

    for target in active_targets:
        target_df = comparison[
            comparison[
                "target"
            ]
            == target
        ]

        category_counts = (
            target_df[
                "discrepancy_category"
            ]
            .value_counts()
            .to_dict()
        )

        legacy_positive = int(
            (
                target_df[
                    "legacy_label_numeric"
                ]
                == 1
            ).sum()
        )

        legacy_negative = int(
            (
                target_df[
                    "legacy_label_numeric"
                ]
                == 0
            ).sum()
        )

        new_present = int(
            (
                target_df[
                    "status"
                ]
                == "present"
            ).sum()
        )

        new_absent = int(
            (
                target_df[
                    "status"
                ]
                == "absent"
            ).sum()
        )

        new_unresolved = int(
            target_df[
                "status"
            ].isin(
                [
                    "not_mentioned",
                    "uncertain",
                    "conflict",
                ]
            ).sum()
        )

        resolved = target_df[
            target_df[
                "status"
            ].isin(
                [
                    "present",
                    "absent",
                ]
            )
        ]

        resolved_agreements = int(
            resolved[
                "discrepancy_category"
            ].isin(
                [
                    "agreement_positive",
                    "agreement_negative",
                ]
            ).sum()
        )

        resolved_count = int(
            len(resolved)
        )

        resolved_agreement_rate = (
            resolved_agreements
            / resolved_count
            if resolved_count
            else None
        )

        target_summary_rows.append(
            {
                "target": target,
                "legacy_positive": (
                    legacy_positive
                ),
                "legacy_negative": (
                    legacy_negative
                ),
                "new_present": (
                    new_present
                ),
                "new_absent": (
                    new_absent
                ),
                "new_unresolved": (
                    new_unresolved
                ),
                "new_positive_legacy_negative": int(
                    category_counts.get(
                        "new_positive_legacy_negative",
                        0,
                    )
                ),
                "new_negative_legacy_positive": int(
                    category_counts.get(
                        "new_negative_legacy_positive",
                        0,
                    )
                ),
                "new_unresolved_legacy_positive": int(
                    category_counts.get(
                        "new_unresolved_legacy_positive",
                        0,
                    )
                ),
                "resolved_agreement_rate": (
                    resolved_agreement_rate
                ),
            }
        )

    target_summary = pd.DataFrame(
        target_summary_rows
    )

    target_summary.to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------
    # Which positive terms generate New=1, Legacy=0?
    # ---------------------------------------------------------------

    positive_disagreement_keys = disagreements[
        disagreements[
            "discrepancy_category"
        ]
        == "new_positive_legacy_negative"
    ][
        [
            "case_key",
            "target",
        ]
    ]

    positive_mentions = mentions.merge(
        positive_disagreement_keys,
        on=[
            "case_key",
            "target",
        ],
        how="inner",
        validate="many_to_one",
    )

    positive_mentions = positive_mentions[
        positive_mentions[
            "polarity"
        ]
        == "present"
    ].copy()

    term_counts = (
        positive_mentions.groupby(
            [
                "target",
                "matched_text",
            ]
        )
        .agg(
            mention_count=(
                "mention_id",
                "count",
            ),
            case_count=(
                "case_key",
                "nunique",
            ),
            template_count=(
                "normalized_text_sha256",
                "nunique",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "target",
                "case_count",
                "matched_text",
            ],
            ascending=[
                True,
                False,
                True,
            ],
        )
    )

    term_counts.to_csv(
        TERM_COUNTS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------
    # Template amplification of disagreement.
    # ---------------------------------------------------------------

    template_counts = (
        disagreements.groupby(
            [
                "target",
                "discrepancy_category",
                "normalized_text_sha256",
            ],
            dropna=False,
        )
        .agg(
            disagreement_case_count=(
                "case_key",
                "nunique",
            ),
            split_count=(
                "split",
                "nunique",
            ),
            example_case_key=(
                "case_key",
                "first",
            ),
            example_evidence=(
                "evidence_summary",
                "first",
            ),
            example_report=(
                "report_text",
                "first",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "target",
                "disagreement_case_count",
            ],
            ascending=[
                True,
                False,
            ],
        )
    )

    template_counts.to_csv(
        TEMPLATE_COUNTS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------
    # Decision-source distribution.
    # ---------------------------------------------------------------

    decision_source_summary = (
        comparison.groupby(
            [
                "target",
                "status",
                "decision_source",
            ]
        )
        .size()
        .reset_index(
            name="case_count"
        )
        .sort_values(
            [
                "target",
                "status",
                "case_count",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
    )

    decision_source_summary.to_csv(
        DECISION_SOURCE_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------------
    # Readable priority review.
    # ---------------------------------------------------------------

    sections = []

    for target in PRIORITY_TARGETS:
        target_df = disagreements[
            disagreements[
                "target"
            ]
            == target
        ]

        sections.append(
            "\n".join(
                [
                    "",
                    "#" * 110,
                    f"TARGET: {target}",
                    (
                        f"TOTAL DISAGREEMENTS: "
                        f"{len(target_df)}"
                    ),
                    "#" * 110,
                    "",
                ]
            )
        )

        for category in [
            "new_positive_legacy_negative",
            "new_negative_legacy_positive",
            "new_unresolved_legacy_positive",
        ]:
            category_df = target_df[
                target_df[
                    "discrepancy_category"
                ]
                == category
            ].copy()

            sections.append(
                "\n".join(
                    [
                        "=" * 110,
                        f"CATEGORY: {category}",
                        (
                            f"COUNT: "
                            f"{len(category_df)}"
                        ),
                        "=" * 110,
                    ]
                )
            )

            if len(category_df) == 0:
                sections.append(
                    "[NO CASES]\n"
                )
                continue

            category_df = category_df.sort_values(
                [
                    "normalized_duplicate_group_size",
                    "case_key",
                ],
                ascending=[
                    False,
                    True,
                ],
            ).head(
                MAX_REVIEW_CASES_PER_CATEGORY
            )

            for _, row in (
                category_df.iterrows()
            ):
                report_text = str(
                    row[
                        "report_text"
                    ]
                )[
                    :MAX_REPORT_CHARACTERS
                ]

                sections.append(
                    "\n".join(
                        [
                            "",
                            "-" * 110,
                            (
                                f"CASE: "
                                f"{row['case_key']}"
                            ),
                            (
                                f"SPLIT: "
                                f"{row['split']}"
                            ),
                            (
                                f"LEGACY / NEW: "
                                f"{row['legacy_label']} / "
                                f"{row['label_value']}"
                            ),
                            (
                                f"NEW STATUS: "
                                f"{row['status']}"
                            ),
                            (
                                f"DECISION SOURCE: "
                                f"{row['decision_source']}"
                            ),
                            (
                                f"DERIVED FROM: "
                                f"{row['derived_from_children']}"
                            ),
                            (
                                f"TEMPLATE GROUP SIZE: "
                                f"{row['normalized_duplicate_group_size']}"
                            ),
                            (
                                f"MATCHED TERMS: "
                                f"{row['matched_terms']}"
                            ),
                            (
                                f"NEGATION CUES: "
                                f"{row['negation_cues']}"
                            ),
                            (
                                f"UNCERTAINTY CUES: "
                                f"{row['uncertainty_cues']}"
                            ),
                            (
                                f"EVIDENCE: "
                                f"{row['evidence_summary']}"
                            ),
                            "-" * 110,
                            report_text,
                            "",
                        ]
                    )
                )

    PRIORITY_REVIEW_TXT.write_text(
        "\n".join(
            sections
        ),
        encoding="utf-8",
    )

    category_counts = (
        disagreements[
            "discrepancy_category"
        ]
        .value_counts()
        .to_dict()
    )

    summary = {
        "version": "v6",
        "generated_utc": utc_now(),
        "status": "PASSED",
        "policy": {
            "audit_only": True,
            "labels_modified": False,
            "rules_modified": False,
            "ground_truth_modified": False,
        },
        "counts": {
            "cases": EXPECTED_CASES,
            "targets": EXPECTED_TARGETS,
            "case_target_rows": int(
                len(comparison)
            ),
            "disagreement_rows": int(
                len(disagreements)
            ),
            "disagreement_categories": {
                str(key): int(value)
                for key, value
                in category_counts.items()
            },
            "disagreement_cases": int(
                disagreements[
                    "case_key"
                ].nunique()
            ),
            "disagreement_templates": int(
                disagreements[
                    "normalized_text_sha256"
                ].nunique()
            ),
        },
        "outputs": {
            "target_summary": str(
                SUMMARY_CSV
            ),
            "all_disagreement_cases": str(
                ALL_CASES_CSV
            ),
            "positive_term_counts": str(
                TERM_COUNTS_CSV
            ),
            "template_clusters": str(
                TEMPLATE_COUNTS_CSV
            ),
            "decision_source_summary": str(
                DECISION_SOURCE_CSV
            ),
            "priority_review": str(
                PRIORITY_REVIEW_TXT
            ),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 82)
    print(
        " Phase 4 Weak Label v2 "
        "Disagreement Audit Summary"
    )
    print("=" * 82)
    print(
        f"Validation status       : PASSED"
    )
    print(
        f"Case-target rows        : "
        f"{len(comparison)}"
    )
    print(
        f"Disagreement rows       : "
        f"{len(disagreements)}"
    )
    print(
        f"Cases with disagreement : "
        f"{disagreements['case_key'].nunique()}"
    )
    print(
        f"Templates involved      : "
        f"{disagreements['normalized_text_sha256'].nunique()}"
    )
    print()
    print(
        f"Target summary : {SUMMARY_CSV}"
    )
    print(
        f"Term counts    : {TERM_COUNTS_CSV}"
    )
    print(
        f"Priority review: {PRIORITY_REVIEW_TXT}"
    )
    print(
        f"Summary JSON   : {SUMMARY_JSON}"
    )
    print("=" * 82)
    print()
    print(
        "Audit completed. No labels or rules "
        "were modified."
    )


if __name__ == "__main__":
    main()
