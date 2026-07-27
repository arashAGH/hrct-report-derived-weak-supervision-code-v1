#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import json
import re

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

GLOBAL_CONFLICT_DIR = (
    ROOT
    / "audits"
    / "global_conflicts_v1"
)

POSITIVE_NEGATIVE_PATH = (
    GLOBAL_CONFLICT_DIR
    / "positive_negative_conflicts_v1.csv"
)

FLAG_MISMATCH_PATH = (
    GLOBAL_CONFLICT_DIR
    / "conflict_flag_mismatches_v1.csv"
)

OUTPUT_DIR = (
    ROOT
    / "audits"
    / "semantic_conflict_scope_v1"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MASS_OCCURRENCES_OUTPUT = (
    OUTPUT_DIR
    / "mass_nodule_occurrences_v1.csv"
)

MASS_CASE_SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "mass_nodule_case_summary_v1.csv"
)

MASS_FALSE_POSITIVE_OUTPUT = (
    OUTPUT_DIR
    / "suspected_extra_pulmonary_mass_false_positives_v1.csv"
)

FIBROSIS_SENTENCES_OUTPUT = (
    OUTPUT_DIR
    / "fibrosis_conflict_sentences_v1.csv"
)

FIBROSIS_MENTIONS_OUTPUT = (
    OUTPUT_DIR
    / "fibrosis_conflict_mentions_v1.csv"
)

FLAG_MISMATCH_OUTPUT = (
    OUTPUT_DIR
    / "conflict_flag_mismatch_analysis_v1.csv"
)

MISMATCH_ALL_TARGETS_OUTPUT = (
    OUTPUT_DIR
    / "mismatch_cases_all_target_decisions_v1.csv"
)

MISMATCH_MENTIONS_OUTPUT = (
    OUTPUT_DIR
    / "mismatch_cases_all_mentions_v1.csv"
)

REVIEW_OUTPUT = (
    OUTPUT_DIR
    / "semantic_conflict_priority_review_v1.txt"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "semantic_conflict_audit_summary_v1.json"
)


MASS_PATTERN = re.compile(
    r"\b(?:mass|masses|mass lesion|"
    r"nodule|nodules|nodularity)\b",
    flags=re.IGNORECASE,
)

FIBROSIS_PATTERN = re.compile(
    r"\b(?:fibro\w*|reticul\w*|"
    r"interlobular\s+septal\s+thickening|"
    r"honeycomb\w*|tractional?\s+bronchiect\w*)\b",
    flags=re.IGNORECASE,
)

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|without|absent|absence|"
    r"neither|nor|negative\s+for|"
    r"no\s+evidence\s+of|no\s+sign\s+of)\b",
    flags=re.IGNORECASE,
)

UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:may|maybe|might|could|possible|"
    r"possibly|probable|suggest|suggestive|"
    r"less\s+likely|cannot\s+exclude|"
    r"considered?)\b|\?",
    flags=re.IGNORECASE,
)

PULMONARY_TERMS = re.compile(
    r"\b(?:lung|lungs|pulmonary|intrapulmonary|"
    r"subpleural|pleural[\s-]?based|"
    r"perihilar|hilar|bronch\w*|"
    r"RUL|RML|RLL|LUL|LLL|lingula|"
    r"apical|basal|posterobasal|"
    r"upper\s+lobe|middle\s+lobe|lower\s+lobe)\b",
    flags=re.IGNORECASE,
)

EXTRA_PULMONARY_TERMS = re.compile(
    r"\b(?:liver|hepatic|hemiliver|kidney|renal|"
    r"pancreas|pancreatic|spleen|splenic|"
    r"adrenal|breast|thyroid|bowel|colon|"
    r"stomach|gastric|esophagus|oesophagus|"
    r"vertebra\w*|bone|osseous|pelvis)\b",
    flags=re.IGNORECASE,
)

THORACIC_NONPULMONARY_TERMS = re.compile(
    r"\b(?:mediastin\w*|thymus|thymic|"
    r"chest\s+wall|axillary|pericard\w*|"
    r"cardiac|heart|aorta|aortic)\b",
    flags=re.IGNORECASE,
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


def split_segments(text):
    text = str(text).replace(
        "\r",
        "\n",
    )

    raw_segments = re.split(
        r"\n+|(?<=[.!?])\s+",
        text,
    )

    segments = []

    for segment in raw_segments:
        segment = re.sub(
            r"\s+",
            " ",
            segment,
        ).strip(" ●-\t")

        if segment:
            segments.append(
                segment
            )

    return segments


def local_context(text, start, end, radius=150):
    left = max(
        0,
        start - radius,
    )

    right = min(
        len(text),
        end + radius,
    )

    return re.sub(
        r"\s+",
        " ",
        text[left:right],
    ).strip()


def detect_polarity(segment, match_start):
    before = segment[
        max(0, match_start - 90):
        match_start
    ]

    if NEGATION_PATTERN.search(
        before
    ):
        return "absent"

    if UNCERTAINTY_PATTERN.search(
        segment
    ):
        return "uncertain"

    return "present"


def classify_anatomy(segment, context):
    combined = (
        f"{segment} {context}"
    )

    pulmonary = bool(
        PULMONARY_TERMS.search(
            combined
        )
    )

    extra = bool(
        EXTRA_PULMONARY_TERMS.search(
            combined
        )
    )

    thoracic_nonpulmonary = bool(
        THORACIC_NONPULMONARY_TERMS.search(
            combined
        )
    )

    if pulmonary and extra:
        return "mixed_pulmonary_extra"

    if pulmonary:
        return "pulmonary_or_pleural"

    if extra:
        return "extra_pulmonary"

    if thoracic_nonpulmonary:
        return "thoracic_nonpulmonary"

    return "unresolved_anatomy"


def classify_fibrosis_segment(segment):
    lower = segment.lower()

    negative = bool(
        NEGATION_PATTERN.search(
            lower
        )
    )

    uncertain = bool(
        UNCERTAINTY_PATTERN.search(
            lower
        )
    )

    if negative and uncertain:
        return "negative_and_uncertain"

    if negative:
        return "absent"

    if uncertain:
        return "uncertain"

    return "present"


def numeric(dataframe, column):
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


def main():
    print()
    print("=" * 94)
    print(
        " Phase 4 Semantic Conflict Scope Audit v1"
    )
    print("=" * 94)

    decisions = read_csv(
        DECISIONS_PATH
    )

    mentions = read_csv(
        MENTIONS_PATH
    )

    reports = read_csv(
        REPORT_MANIFEST_PATH
    )

    positive_negative = read_csv(
        POSITIVE_NEGATIVE_PATH
    )

    flag_mismatches = read_csv(
        FLAG_MISMATCH_PATH
    )

    if len(decisions) != 33864:
        raise RuntimeError(
            f"Unexpected decision rows: {len(decisions)}"
        )

    report_info = reports[
        [
            column
            for column in [
                "case_key",
                "split",
                "normalized_text_sha256",
                "normalized_duplicate_group_size",
                "report_absolute_path",
            ]
            if column in reports.columns
        ]
    ].drop_duplicates(
        "case_key"
    )

    report_text_map = {}

    for _, row in report_info.iterrows():
        report_text_map[
            row["case_key"]
        ] = read_report(
            row[
                "report_absolute_path"
            ]
        )

    # =========================================================
    # A. MASS / NODULE CONTEXT AUDIT
    # =========================================================

    mass_rows = []

    for _, row in report_info.iterrows():
        case_key = row[
            "case_key"
        ]

        text = report_text_map[
            case_key
        ]

        segments = split_segments(
            text
        )

        occurrence_index = 0

        for segment_index, segment in enumerate(
            segments,
            start=1,
        ):
            for match in MASS_PATTERN.finditer(
                segment
            ):
                occurrence_index += 1

                matched_text = match.group(
                    0
                )

                context = local_context(
                    segment,
                    match.start(),
                    match.end(),
                    radius=120,
                )

                polarity = detect_polarity(
                    segment,
                    match.start(),
                )

                anatomy = classify_anatomy(
                    segment,
                    context,
                )

                mass_rows.append(
                    {
                        "case_key": case_key,
                        "split": row.get(
                            "split",
                            "",
                        ),
                        "occurrence_index": (
                            occurrence_index
                        ),
                        "segment_index": (
                            segment_index
                        ),
                        "matched_text": (
                            matched_text
                        ),
                        "polarity_heuristic": (
                            polarity
                        ),
                        "anatomy_class": (
                            anatomy
                        ),
                        "segment": segment,
                        "context": context,
                        "normalized_text_sha256": (
                            row.get(
                                "normalized_text_sha256",
                                "",
                            )
                        ),
                        "report_absolute_path": (
                            row[
                                "report_absolute_path"
                            ]
                        ),
                    }
                )

    mass_occurrences = pd.DataFrame(
        mass_rows
    )

    if len(mass_occurrences) == 0:
        raise RuntimeError(
            "No mass/nodule occurrences found."
        )

    mass_occurrences.to_csv(
        MASS_OCCURRENCES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    nodule_decisions = decisions[
        decisions["target"]
        == "nodule_or_mass"
    ][
        [
            "case_key",
            "status",
            "target_mask",
            "label_value",
            "evidence_summary",
            "conflict_flag",
        ]
    ].rename(
        columns={
            "status":
                "nodule_mass_status",
            "target_mask":
                "nodule_mass_mask",
            "label_value":
                "nodule_mass_label",
            "evidence_summary":
                "nodule_mass_evidence",
            "conflict_flag":
                "nodule_mass_conflict_flag",
        }
    )

    mass_case_rows = []

    for case_key, group in (
        mass_occurrences.groupby(
            "case_key"
        )
    ):
        positive = group[
            group[
                "polarity_heuristic"
            ]
            == "present"
        ]

        negative = group[
            group[
                "polarity_heuristic"
            ]
            == "absent"
        ]

        uncertain = group[
            group[
                "polarity_heuristic"
            ]
            == "uncertain"
        ]

        pulmonary_positive = positive[
            positive[
                "anatomy_class"
            ].isin(
                [
                    "pulmonary_or_pleural",
                    "mixed_pulmonary_extra",
                ]
            )
        ]

        extra_positive = positive[
            positive[
                "anatomy_class"
            ]
            == "extra_pulmonary"
        ]

        thoracic_nonpulmonary_positive = (
            positive[
                positive[
                    "anatomy_class"
                ]
                == "thoracic_nonpulmonary"
            ]
        )

        unresolved_positive = positive[
            positive[
                "anatomy_class"
            ]
            == "unresolved_anatomy"
        ]

        mass_case_rows.append(
            {
                "case_key": case_key,
                "occurrence_count": int(
                    len(group)
                ),
                "positive_count": int(
                    len(positive)
                ),
                "negative_count": int(
                    len(negative)
                ),
                "uncertain_count": int(
                    len(uncertain)
                ),
                "pulmonary_positive_count": int(
                    len(
                        pulmonary_positive
                    )
                ),
                "extra_pulmonary_positive_count": int(
                    len(
                        extra_positive
                    )
                ),
                "thoracic_nonpulmonary_positive_count": int(
                    len(
                        thoracic_nonpulmonary_positive
                    )
                ),
                "unresolved_positive_count": int(
                    len(
                        unresolved_positive
                    )
                ),
                "positive_terms": unique_join(
                    positive[
                        "matched_text"
                    ]
                ),
                "negative_terms": unique_join(
                    negative[
                        "matched_text"
                    ]
                ),
                "positive_anatomy_classes": unique_join(
                    positive[
                        "anatomy_class"
                    ]
                ),
            }
        )

    mass_case_summary = pd.DataFrame(
        mass_case_rows
    )

    mass_case_summary = (
        mass_case_summary.merge(
            nodule_decisions,
            on="case_key",
            how="left",
            validate="one_to_one",
        )
    )

    mass_case_summary[
        "suspected_extra_pulmonary_false_positive"
    ] = (
        (
            mass_case_summary[
                "nodule_mass_status"
            ]
            == "present"
        )
        &
        (
            mass_case_summary[
                "extra_pulmonary_positive_count"
            ]
            > 0
        )
        &
        (
            mass_case_summary[
                "pulmonary_positive_count"
            ]
            == 0
        )
        &
        (
            mass_case_summary[
                "unresolved_positive_count"
            ]
            == 0
        )
    )

    mass_case_summary.to_csv(
        MASS_CASE_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    suspected_mass_false_positive = (
        mass_case_summary[
            mass_case_summary[
                "suspected_extra_pulmonary_false_positive"
            ]
        ].copy()
    )

    suspected_mass_false_positive = (
        suspected_mass_false_positive.merge(
            report_info,
            on="case_key",
            how="left",
            validate="one_to_one",
        )
    )

    suspected_mass_false_positive[
        "report_text"
    ] = suspected_mass_false_positive[
        "case_key"
    ].map(
        report_text_map
    )

    suspected_mass_false_positive.to_csv(
        MASS_FALSE_POSITIVE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # =========================================================
    # B. FIBROSIS CONFLICT SCOPE AUDIT
    # =========================================================

    fibrosis_conflicts = positive_negative[
        positive_negative[
            "target"
        ]
        == "reticulation_or_fibrosis"
    ].copy()

    fibrosis_cases = sorted(
        fibrosis_conflicts[
            "case_key"
        ].unique()
    )

    fibrosis_sentence_rows = []

    for case_key in fibrosis_cases:
        text = report_text_map.get(
            case_key,
            "",
        )

        segments = split_segments(
            text
        )

        for segment_index, segment in enumerate(
            segments,
            start=1,
        ):
            if not FIBROSIS_PATTERN.search(
                segment
            ):
                continue

            matched_terms = [
                match.group(0)
                for match
                in FIBROSIS_PATTERN.finditer(
                    segment
                )
            ]

            fibrosis_sentence_rows.append(
                {
                    "case_key": case_key,
                    "segment_index": (
                        segment_index
                    ),
                    "polarity_heuristic": (
                        classify_fibrosis_segment(
                            segment
                        )
                    ),
                    "matched_terms": (
                        " || ".join(
                            matched_terms
                        )
                    ),
                    "has_negation_cue": int(
                        bool(
                            NEGATION_PATTERN.search(
                                segment
                            )
                        )
                    ),
                    "has_uncertainty_cue": int(
                        bool(
                            UNCERTAINTY_PATTERN.search(
                                segment
                            )
                        )
                    ),
                    "segment": segment,
                }
            )

    fibrosis_sentences = pd.DataFrame(
        fibrosis_sentence_rows
    )

    fibrosis_sentences.to_csv(
        FIBROSIS_SENTENCES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    fibrosis_mentions = mentions[
        (
            mentions["case_key"].isin(
                fibrosis_cases
            )
        )
        &
        (
            mentions["target"]
            == "reticulation_or_fibrosis"
        )
    ].copy()

    fibrosis_mentions.to_csv(
        FIBROSIS_MENTIONS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # =========================================================
    # C. CONFLICT FLAG MISMATCH AUDIT
    # =========================================================

    mismatch_cases = sorted(
        flag_mismatches[
            "case_key"
        ].unique()
    )

    mismatch_all_targets = decisions[
        decisions[
            "case_key"
        ].isin(
            mismatch_cases
        )
    ].copy()

    mismatch_all_mentions = mentions[
        mentions[
            "case_key"
        ].isin(
            mismatch_cases
        )
    ].copy()

    mismatch_all_targets.to_csv(
        MISMATCH_ALL_TARGETS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    mismatch_all_mentions.to_csv(
        MISMATCH_MENTIONS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    direct_polarity = (
        mentions.groupby(
            [
                "case_key",
                "target",
                "polarity",
            ]
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reset_index()
    )

    for column in [
        "present",
        "absent",
        "uncertain",
    ]:
        if column not in (
            direct_polarity.columns
        ):
            direct_polarity[
                column
            ] = 0

    direct_polarity = direct_polarity.rename(
        columns={
            "present":
                "direct_positive",
            "absent":
                "direct_negative",
            "uncertain":
                "direct_uncertain",
        }
    )

    mismatch_analysis = (
        flag_mismatches.drop(
            columns=[
                column
                for column in [
                    "report_text",
                    "report_absolute_path",
                ]
                if column
                in flag_mismatches.columns
            ]
        )
        .merge(
            direct_polarity,
            on=[
                "case_key",
                "target",
            ],
            how="left",
        )
    )

    for column in [
        "direct_positive",
        "direct_negative",
        "direct_uncertain",
    ]:
        mismatch_analysis[
            column
        ] = (
            pd.to_numeric(
                mismatch_analysis[
                    column
                ],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

    child_conflict_targets = {}

    for case_key in mismatch_cases:
        case_decisions = (
            mismatch_all_targets[
                mismatch_all_targets[
                    "case_key"
                ]
                == case_key
            ]
        )

        conflicting_targets = (
            case_decisions[
                numeric(
                    case_decisions,
                    "conflict_flag",
                )
                == 1
            ][
                "target"
            ]
            .astype(str)
            .tolist()
        )

        child_conflict_targets[
            case_key
        ] = " || ".join(
            sorted(
                conflicting_targets
            )
        )

    mismatch_analysis[
        "same_case_conflict_targets"
    ] = mismatch_analysis[
        "case_key"
    ].map(
        child_conflict_targets
    )

    def mismatch_reason(row):
        current_flag = int(
            float(
                row.get(
                    "decision_conflict_flag",
                    row.get(
                        "conflict_flag",
                        0,
                    ),
                )
                or 0
            )
        )

        direct_positive = int(
            row[
                "direct_positive"
            ]
        )

        direct_negative = int(
            row[
                "direct_negative"
            ]
        )

        if (
            current_flag == 1
            and not (
                direct_positive > 0
                and direct_negative > 0
            )
        ):
            same_case = str(
                row[
                    "same_case_conflict_targets"
                ]
            )

            if (
                same_case
                and same_case
                != str(
                    row["target"]
                )
            ):
                return (
                    "likely_inherited_or_parent_conflict_flag"
                )

            return (
                "flag_without_direct_mixed_evidence"
            )

        if (
            current_flag == 0
            and direct_positive > 0
            and direct_negative > 0
        ):
            return (
                "missing_conflict_flag"
            )

        return "other_mismatch"

    mismatch_analysis[
        "mismatch_reason"
    ] = mismatch_analysis.apply(
        mismatch_reason,
        axis=1,
    )

    mismatch_analysis[
        "report_text"
    ] = mismatch_analysis[
        "case_key"
    ].map(
        report_text_map
    )

    mismatch_analysis.to_csv(
        FLAG_MISMATCH_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # =========================================================
    # D. READABLE REVIEW
    # =========================================================

    sections = [
        "=" * 118,
        "SEMANTIC CONFLICT SCOPE AUDIT",
        "=" * 118,
        "",
        (
            "MASS/NODULE OCCURRENCES: "
            f"{len(mass_occurrences)}"
        ),
        (
            "SUSPECTED EXTRA-PULMONARY MASS "
            "FALSE POSITIVES: "
            f"{len(suspected_mass_false_positive)}"
        ),
        (
            "FIBROSIS POSITIVE+NEGATIVE CASES: "
            f"{len(fibrosis_cases)}"
        ),
        (
            "CONFLICT-FLAG MISMATCH ROWS: "
            f"{len(mismatch_analysis)}"
        ),
        "",
        "#" * 118,
        "SUSPECTED EXTRA-PULMONARY MASS FALSE POSITIVES",
        "#" * 118,
        "",
    ]

    if len(
        suspected_mass_false_positive
    ) == 0:
        sections.extend(
            [
                "[NO SUSPECTED CASES]",
                "",
            ]
        )
    else:
        for _, row in (
            suspected_mass_false_positive
            .sort_values(
                "case_key"
            )
            .iterrows()
        ):
            case_occurrences = (
                mass_occurrences[
                    mass_occurrences[
                        "case_key"
                    ]
                    == row[
                        "case_key"
                    ]
                ]
            )

            sections.extend(
                [
                    "-" * 118,
                    f"CASE: {row['case_key']}",
                    (
                        "CURRENT NODULE_OR_MASS: "
                        f"{row['nodule_mass_status']} / "
                        f"mask={row['nodule_mass_mask']} / "
                        f"label={row['nodule_mass_label']}"
                    ),
                    (
                        "EVIDENCE: "
                        f"{row['nodule_mass_evidence']}"
                    ),
                    (
                        "POSITIVE ANATOMY CLASSES: "
                        f"{row['positive_anatomy_classes']}"
                    ),
                    "-" * 118,
                    case_occurrences[
                        [
                            "matched_text",
                            "polarity_heuristic",
                            "anatomy_class",
                            "segment",
                        ]
                    ].to_string(
                        index=False
                    ),
                    "",
                    str(
                        row["report_text"]
                    )[:3500],
                    "",
                ]
            )

    sections.extend(
        [
            "#" * 118,
            "FIBROSIS CONFLICT SCOPE",
            "#" * 118,
            "",
        ]
    )

    for case_key in fibrosis_cases:
        conflict_row = (
            fibrosis_conflicts[
                fibrosis_conflicts[
                    "case_key"
                ]
                == case_key
            ]
            .iloc[0]
        )

        case_sentences = (
            fibrosis_sentences[
                fibrosis_sentences[
                    "case_key"
                ]
                == case_key
            ]
        )

        case_mentions = (
            fibrosis_mentions[
                fibrosis_mentions[
                    "case_key"
                ]
                == case_key
            ]
        )

        preferred_columns = [
            column
            for column in [
                "matched_text",
                "polarity",
                "negation_cue",
                "negation_cues",
                "uncertainty_cue",
                "uncertainty_cues",
                "sentence_text",
                "sentence",
                "context",
                "mention_start",
                "mention_end",
            ]
            if column
            in case_mentions.columns
        ]

        sections.extend(
            [
                "-" * 118,
                f"CASE: {case_key}",
                (
                    "CURRENT EVIDENCE: "
                    f"{conflict_row.get('evidence_summary', '')}"
                ),
                (
                    "POSITIVE TERMS: "
                    f"{conflict_row.get('positive_terms', '')}"
                ),
                (
                    "NEGATIVE TERMS: "
                    f"{conflict_row.get('negative_terms', '')}"
                ),
                "-" * 118,
                "REPORT SEGMENTS:",
                case_sentences[
                    [
                        "segment_index",
                        "polarity_heuristic",
                        "matched_terms",
                        "segment",
                    ]
                ].to_string(
                    index=False
                ),
                "",
                "EXTRACTOR MENTION ROWS:",
                (
                    case_mentions[
                        preferred_columns
                    ].to_string(
                        index=False
                    )
                    if preferred_columns
                    else case_mentions.to_string(
                        index=False
                    )
                ),
                "",
                str(
                    report_text_map[
                        case_key
                    ]
                )[:3800],
                "",
            ]
        )

    sections.extend(
        [
            "#" * 118,
            "CONFLICT-FLAG MISMATCHES",
            "#" * 118,
            "",
        ]
    )

    for _, row in (
        mismatch_analysis.sort_values(
            [
                "target",
                "case_key",
            ]
        ).iterrows()
    ):
        case_decisions = (
            mismatch_all_targets[
                mismatch_all_targets[
                    "case_key"
                ]
                == row[
                    "case_key"
                ]
            ]
        )

        decision_columns = [
            column
            for column in [
                "target",
                "status",
                "target_mask",
                "label_value",
                "conflict_flag",
                "decision_source",
                "derived_from_children",
                "evidence_summary",
            ]
            if column
            in case_decisions.columns
        ]

        sections.extend(
            [
                "-" * 118,
                f"CASE: {row['case_key']}",
                f"TARGET: {row['target']}",
                (
                    "REASON: "
                    f"{row['mismatch_reason']}"
                ),
                (
                    "DIRECT POS / NEG / UNCERTAIN: "
                    f"{row['direct_positive']} / "
                    f"{row['direct_negative']} / "
                    f"{row['direct_uncertain']}"
                ),
                (
                    "SAME-CASE CONFLICT TARGETS: "
                    f"{row['same_case_conflict_targets']}"
                ),
                "-" * 118,
                case_decisions[
                    decision_columns
                ].to_string(
                    index=False
                ),
                "",
                str(
                    row["report_text"]
                )[:3300],
                "",
            ]
        )

    REVIEW_OUTPUT.write_text(
        "\n".join(
            sections
        ),
        encoding="utf-8",
    )

    mismatch_reason_counts = {
        str(key): int(value)
        for key, value
        in mismatch_analysis[
            "mismatch_reason"
        ].value_counts().items()
    }

    mass_anatomy_counts = {
        str(key): int(value)
        for key, value
        in mass_occurrences[
            "anatomy_class"
        ].value_counts().items()
    }

    fibrosis_segment_polarities = {
        str(key): int(value)
        for key, value
        in fibrosis_sentences[
            "polarity_heuristic"
        ].value_counts().items()
    }

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": "PASSED",
        "audit_only": True,
        "labels_modified": False,
        "schema_modified": False,
        "extractor_modified": False,
        "counts": {
            "mass_nodule_occurrences": int(
                len(
                    mass_occurrences
                )
            ),
            "mass_nodule_cases": int(
                mass_occurrences[
                    "case_key"
                ].nunique()
            ),
            "mass_anatomy_counts": (
                mass_anatomy_counts
            ),
            "suspected_extra_pulmonary_mass_false_positives": int(
                len(
                    suspected_mass_false_positive
                )
            ),
            "fibrosis_positive_negative_cases": int(
                len(
                    fibrosis_cases
                )
            ),
            "fibrosis_scope_segments": int(
                len(
                    fibrosis_sentences
                )
            ),
            "fibrosis_segment_polarities": (
                fibrosis_segment_polarities
            ),
            "conflict_flag_mismatch_rows": int(
                len(
                    mismatch_analysis
                )
            ),
            "conflict_flag_mismatch_reasons": (
                mismatch_reason_counts
            ),
        },
        "outputs": {
            "mass_occurrences": str(
                MASS_OCCURRENCES_OUTPUT
            ),
            "mass_case_summary": str(
                MASS_CASE_SUMMARY_OUTPUT
            ),
            "mass_false_positives": str(
                MASS_FALSE_POSITIVE_OUTPUT
            ),
            "fibrosis_sentences": str(
                FIBROSIS_SENTENCES_OUTPUT
            ),
            "fibrosis_mentions": str(
                FIBROSIS_MENTIONS_OUTPUT
            ),
            "flag_mismatch_analysis": str(
                FLAG_MISMATCH_OUTPUT
            ),
            "mismatch_all_targets": str(
                MISMATCH_ALL_TARGETS_OUTPUT
            ),
            "mismatch_all_mentions": str(
                MISMATCH_MENTIONS_OUTPUT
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
    print("=" * 94)
    print(
        " Semantic Conflict Scope Audit Summary"
    )
    print("=" * 94)
    print("Status                              : PASSED")
    print(
        f"Mass/nodule occurrences             : "
        f"{len(mass_occurrences)}"
    )
    print(
        f"Suspected extra-pulmonary mass FP   : "
        f"{len(suspected_mass_false_positive)}"
    )
    print(
        f"Fibrosis positive+negative cases    : "
        f"{len(fibrosis_cases)}"
    )
    print(
        f"Conflict-flag mismatch rows         : "
        f"{len(mismatch_analysis)}"
    )
    print()
    print(f"Summary: {SUMMARY_OUTPUT}")
    print(f"Review : {REVIEW_OUTPUT}")
    print("=" * 94)
    print()
    print(
        "Audit completed. No labels, schemas, "
        "masks or extractor rules were modified."
    )


if __name__ == "__main__":
    main()
