#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import importlib.util
import json
import re

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

ROOT = PHASE4 / "03_weak_label_v2"

EXTRACTOR_V5 = (
    ROOT
    / "scripts"
    / "phase4_extract_weak_labels_v2_pilot_v5.py"
)

SCHEMA_PATH = (
    ROOT
    / "configs"
    / "weak_label_v2_schema_17_v5.json"
)

MENTIONS_PATH = (
    ROOT
    / "evidence"
    / "weak_label_v2_mentions_pilot_v5.csv"
)

DECISIONS_PATH = (
    ROOT
    / "outputs"
    / "weak_label_v2_case_target_pilot_v5.csv"
)

REPORT_MANIFEST_PATH = (
    ROOT
    / "evidence"
    / "canonical_report_manifest_v1.csv"
)

OUTPUT_DIR = (
    ROOT
    / "audits"
    / "v6_semantic_policy_simulation_v1"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ADJUSTED_MENTIONS_OUTPUT = (
    OUTPUT_DIR
    / "candidate_adjusted_mentions_v1.csv"
)

MENTION_ADJUSTMENTS_OUTPUT = (
    OUTPUT_DIR
    / "candidate_mention_adjustments_v1.csv"
)

CANDIDATE_DECISIONS_OUTPUT = (
    OUTPUT_DIR
    / "candidate_case_target_decisions_v1.csv"
)

DECISION_CHANGES_OUTPUT = (
    OUTPUT_DIR
    / "candidate_decision_changes_v5_to_v6_v1.csv"
)

STATUS_CHANGES_OUTPUT = (
    OUTPUT_DIR
    / "candidate_status_mask_changes_v1.csv"
)

FLAG_ONLY_CHANGES_OUTPUT = (
    OUTPUT_DIR
    / "candidate_conflict_flag_only_changes_v1.csv"
)

TARGET_SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "candidate_target_change_summary_v1.csv"
)

CONFLICT_CASES_OUTPUT = (
    OUTPUT_DIR
    / "candidate_conflict_case_targets_v1.csv"
)

MASS_EXCLUSIONS_OUTPUT = (
    OUTPUT_DIR
    / "candidate_extra_pulmonary_mass_exclusions_v1.csv"
)

POST_NEGATION_OUTPUT = (
    OUTPUT_DIR
    / "candidate_post_negation_scope_corrections_v1.csv"
)

VALIDATION_OUTPUT = (
    OUTPUT_DIR
    / "candidate_validation_v1.json"
)

REVIEW_OUTPUT = (
    OUTPUT_DIR
    / "candidate_priority_review_v1.txt"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "v6_semantic_policy_simulation_summary_v1.json"
)


EXPECTED_CASES = 1992
EXPECTED_TARGETS = 17
EXPECTED_ROWS = (
    EXPECTED_CASES
    * EXPECTED_TARGETS
)


GENERIC_MASS_TERMS = {
    "mass",
    "masses",
    "mass lesion",
    "mass lesions",
}


EXTRA_PULMONARY_PATTERN = re.compile(
    r"\b(?:"
    r"liver|hepatic|hemiliver|"
    r"adrenal|suprarenal|"
    r"thyroid|"
    r"kidney|renal|"
    r"pancreas|pancreatic|"
    r"spleen|splenic|"
    r"bowel|colon|intestinal|"
    r"stomach|gastric|"
    r"esophagus|oesophagus|"
    r"vertebra\w*|osseous|bone|"
    r"breast|pelvis"
    r")\b",
    flags=re.IGNORECASE,
)


PULMONARY_MASS_CONTEXT_PATTERN = re.compile(
    r"\b(?:"
    r"lung|lungs|pulmonary|intrapulmonary|"
    r"pleural[\s-]?based|subpleural|"
    r"RUL|RML|RLL|LUL|LLL|"
    r"upper\s+lobe|middle\s+lobe|lower\s+lobe|"
    r"apical|posterobasal|basal|lingula|"
    r"perihilar|hilar|bronch\w*"
    r")\b",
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
    )


def load_extractor_module():
    specification = (
        importlib.util.spec_from_file_location(
            "phase4_extractor_v5",
            EXTRACTOR_V5,
        )
    )

    if (
        specification is None
        or specification.loader is None
    ):
        raise RuntimeError(
            "Could not load extractor v5."
        )

    module = (
        importlib.util.module_from_spec(
            specification
        )
    )

    specification.loader.exec_module(
        module
    )

    return module


def normalize_value(module, value):
    return module.normalize_text(
        str(value)
    )


def label_value_for_status(status):
    if status == "present":
        return 1

    if status == "absent":
        return 0

    return pd.NA


def mask_for_status(status):
    return int(
        status in {
            "present",
            "absent",
        }
    )


def generic_aggregate(
    positive_count,
    negative_count,
    uncertain_count,
):
    if (
        positive_count > 0
        and negative_count > 0
    ):
        return (
            "conflict",
            1,
        )

    if positive_count > 0:
        return (
            "present",
            0,
        )

    if (
        negative_count > 0
        and uncertain_count > 0
    ):
        return (
            "conflict",
            1,
        )

    if negative_count > 0:
        return (
            "absent",
            0,
        )

    if uncertain_count > 0:
        return (
            "uncertain",
            0,
        )

    return (
        "not_mentioned",
        0,
    )


def concept_component(
    target,
    matched_text,
):
    term = str(
        matched_text
    ).lower()

    if target == "nodule_or_mass":
        if (
            "nodule" in term
            or "nodul" in term
            or "ندول" in term
            or "نودول" in term
            or "ندولار" in term
        ):
            return "nodule"

        return "mass"

    if target == "reticulation_or_fibrosis":
        reticulation_tokens = [
            "reticul",
            "septal thickening",
            "interstitial thickening",
            "architectural distortion",
            "رتیکول",
            "ضخیم شدگی سپتا",
            "ضخیم شدن سپتا",
        ]

        if any(
            token in term
            for token in reticulation_tokens
        ):
            return "reticulation"

        return "fibrosis"

    return target


def component_aware_aggregate(
    target,
    group,
):
    positive_count = int(
        (
            group["candidate_polarity"]
            == "present"
        ).sum()
    )

    negative_count = int(
        (
            group["candidate_polarity"]
            == "absent"
        ).sum()
    )

    uncertain_count = int(
        (
            group["candidate_polarity"]
            == "uncertain"
        ).sum()
    )

    if target not in {
        "nodule_or_mass",
        "reticulation_or_fibrosis",
    }:
        return generic_aggregate(
            positive_count,
            negative_count,
            uncertain_count,
        )

    component_rows = []

    for component, component_group in (
        group.groupby(
            "candidate_component"
        )
    ):
        component_rows.append(
            {
                "component": component,
                "positive": int(
                    (
                        component_group[
                            "candidate_polarity"
                        ]
                        == "present"
                    ).sum()
                ),
                "negative": int(
                    (
                        component_group[
                            "candidate_polarity"
                        ]
                        == "absent"
                    ).sum()
                ),
                "uncertain": int(
                    (
                        component_group[
                            "candidate_polarity"
                        ]
                        == "uncertain"
                    ).sum()
                ),
            }
        )

    clean_positive_components = [
        row
        for row in component_rows
        if (
            row["positive"] > 0
            and row["negative"] == 0
        )
    ]

    conflicting_components = [
        row
        for row in component_rows
        if (
            row["positive"] > 0
            and row["negative"] > 0
        )
    ]

    if clean_positive_components:
        return (
            "present",
            0,
        )

    if conflicting_components:
        return (
            "conflict",
            1,
        )

    return generic_aggregate(
        positive_count,
        negative_count,
        uncertain_count,
    )


def blank_safe(value):
    if pd.isna(value):
        return ""

    return str(value)


def find_line_indices(
    module,
    lines,
    phrase,
):
    phrase_normalized = (
        normalize_value(
            module,
            phrase,
        )
    )

    if not phrase_normalized:
        return []

    indices = []

    for index, line in enumerate(
        lines
    ):
        line_normalized = (
            normalize_value(
                module,
                line,
            )
        )

        if (
            phrase_normalized
            in line_normalized
        ):
            indices.append(
                index
            )

    return indices


def detect_post_negation_shadow(
    module,
    row,
    same_segment_mentions,
    report_text,
):
    if (
        row["polarity"]
        != "absent"
    ):
        return False

    cue = str(
        row["negation_cue"]
    ).strip()

    if not cue:
        return False

    normalized_post_cues = {
        normalize_value(
            module,
            value,
        )
        for value
        in module.POST_NEGATION_CUES
    }

    if (
        normalize_value(
            module,
            cue,
        )
        not in normalized_post_cues
    ):
        return False

    raw_lines = str(
        report_text
    ).replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    ).split(
        "\n"
    )

    term_lines = find_line_indices(
        module,
        raw_lines,
        row["matched_text"],
    )

    cue_lines = find_line_indices(
        module,
        raw_lines,
        cue,
    )

    if (
        not term_lines
        or not cue_lines
    ):
        return False

    for term_line in term_lines:
        for cue_line in cue_lines:
            if cue_line <= term_line:
                continue

            cue_line_text = raw_lines[
                cue_line
            ]

            cue_line_normalized = (
                normalize_value(
                    module,
                    cue_line_text,
                )
            )

            cue_position = (
                cue_line_normalized.find(
                    normalize_value(
                        module,
                        cue,
                    )
                )
            )

            if cue_position < 0:
                continue

            for _, other in (
                same_segment_mentions.iterrows()
            ):
                if (
                    str(
                        other["mention_id"]
                    )
                    == str(
                        row["mention_id"]
                    )
                ):
                    continue

                other_term = (
                    normalize_value(
                        module,
                        other[
                            "matched_text"
                        ],
                    )
                )

                if not other_term:
                    continue

                other_position = (
                    cue_line_normalized.find(
                        other_term
                    )
                )

                if (
                    other_position >= 0
                    and other_position
                    < cue_position
                ):
                    return True

    return False


def main():
    print()
    print("=" * 96)
    print(
        " Phase 4 v6 Semantic Policy Simulation v1"
    )
    print("=" * 96)

    extractor = load_extractor_module()

    schema = json.loads(
        SCHEMA_PATH.read_text(
            encoding="utf-8"
        )
    )

    mentions = read_csv(
        MENTIONS_PATH
    )

    decisions_v5 = read_csv(
        DECISIONS_PATH
    )

    reports = read_csv(
        REPORT_MANIFEST_PATH
    )

    if len(decisions_v5) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Unexpected v5 rows: "
            f"{len(decisions_v5)}"
        )

    active_targets = schema[
        "active_target_order"
    ]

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

    report_text_map = {
        row["case_key"]: read_report(
            row[
                "report_absolute_path"
            ]
        )
        for _, row
        in report_info.iterrows()
    }

    adjusted = mentions.copy()

    adjusted[
        "candidate_polarity"
    ] = adjusted[
        "polarity"
    ]

    adjusted[
        "candidate_excluded"
    ] = 0

    adjusted[
        "candidate_adjustment_reason"
    ] = ""

    adjusted[
        "candidate_component"
    ] = adjusted.apply(
        lambda row: concept_component(
            row["target"],
            row["matched_text"],
        ),
        axis=1,
    )

    mention_segment_groups = {
        key: group.copy()
        for key, group
        in adjusted.groupby(
            [
                "case_key",
                "segment_index",
            ],
            sort=False,
        )
    }

    # ---------------------------------------------------------
    # A. Candidate correction for post-negation scope.
    # ---------------------------------------------------------

    post_scope_indices = []

    for index, row in adjusted.iterrows():
        group_key = (
            row["case_key"],
            row["segment_index"],
        )

        same_segment = (
            mention_segment_groups[
                group_key
            ]
        )

        report_text = (
            report_text_map[
                row["case_key"]
            ]
        )

        shadowed = (
            detect_post_negation_shadow(
                module=extractor,
                row=row,
                same_segment_mentions=(
                    same_segment
                ),
                report_text=report_text,
            )
        )

        if not shadowed:
            continue

        post_scope_indices.append(
            index
        )

        if str(
            row[
                "uncertainty_cue"
            ]
        ).strip():
            new_polarity = (
                "uncertain"
            )
        else:
            new_polarity = (
                "present"
            )

        adjusted.at[
            index,
            "candidate_polarity",
        ] = new_polarity

        adjusted.at[
            index,
            "candidate_adjustment_reason",
        ] = (
            "post_negation_shadowed_by_"
            "later_mention_on_cue_line"
        )

    # ---------------------------------------------------------
    # B. Exclude generic extra-pulmonary mass evidence.
    # ---------------------------------------------------------

    mass_exclusion_indices = []

    for index, row in adjusted.iterrows():
        if (
            row["target"]
            != "nodule_or_mass"
        ):
            continue

        term = normalize_value(
            extractor,
            row["matched_text"],
        )

        if (
            term
            not in GENERIC_MASS_TERMS
        ):
            continue

        if (
            row[
                "candidate_polarity"
            ]
            != "present"
        ):
            continue

        segment = str(
            row["segment_text"]
        )

        has_extra = bool(
            EXTRA_PULMONARY_PATTERN.search(
                segment
            )
        )

        has_pulmonary = bool(
            PULMONARY_MASS_CONTEXT_PATTERN.search(
                segment
            )
        )

        if (
            has_extra
            and not has_pulmonary
        ):
            mass_exclusion_indices.append(
                index
            )

            adjusted.at[
                index,
                "candidate_excluded",
            ] = 1

            previous_reason = str(
                adjusted.at[
                    index,
                    "candidate_adjustment_reason",
                ]
            ).strip()

            new_reason = (
                "extra_pulmonary_generic_mass"
            )

            adjusted.at[
                index,
                "candidate_adjustment_reason",
            ] = (
                (
                    previous_reason
                    + " || "
                    + new_reason
                )
                if previous_reason
                else new_reason
            )

    adjusted.to_csv(
        ADJUSTED_MENTIONS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    mention_adjustments = adjusted[
        (
            adjusted[
                "candidate_polarity"
            ]
            != adjusted[
                "polarity"
            ]
        )
        |
        (
            adjusted[
                "candidate_excluded"
            ]
            == 1
        )
    ].copy()

    mention_adjustments.to_csv(
        MENTION_ADJUSTMENTS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    adjusted.loc[
        post_scope_indices
    ].to_csv(
        POST_NEGATION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    adjusted.loc[
        mass_exclusion_indices
    ].to_csv(
        MASS_EXCLUSIONS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    included_mentions = adjusted[
        adjusted[
            "candidate_excluded"
        ]
        == 0
    ].copy()

    mention_lookup = {
        key: group.copy()
        for key, group
        in included_mentions.groupby(
            [
                "case_key",
                "target",
            ],
            sort=False,
        )
    }

    # ---------------------------------------------------------
    # C. Rebuild direct candidate decisions.
    # ---------------------------------------------------------

    base_case_info = {
        row["case_key"]: row
        for _, row
        in report_info.iterrows()
    }

    candidate_lookup = {}

    for case_key in sorted(
        base_case_info.keys()
    ):
        case_info = (
            base_case_info[
                case_key
            ]
        )

        for target in active_targets:
            group = mention_lookup.get(
                (
                    case_key,
                    target,
                )
            )

            if (
                group is None
                or len(group) == 0
            ):
                positive_count = 0
                negative_count = 0
                uncertain_count = 0
                evidence_count = 0
                evidence_summary = ""
                status = "not_mentioned"
                conflict_flag = 0
            else:
                positive_count = int(
                    (
                        group[
                            "candidate_polarity"
                        ]
                        == "present"
                    ).sum()
                )

                negative_count = int(
                    (
                        group[
                            "candidate_polarity"
                        ]
                        == "absent"
                    ).sum()
                )

                uncertain_count = int(
                    (
                        group[
                            "candidate_polarity"
                        ]
                        == "uncertain"
                    ).sum()
                )

                evidence_count = int(
                    len(group)
                )

                evidence_summary = " || ".join(
                    (
                        group[
                            [
                                "matched_text",
                                "candidate_polarity",
                            ]
                        ]
                        .drop_duplicates()
                        .apply(
                            lambda row: (
                                f"{row['matched_text']}"
                                f"[{row['candidate_polarity']}]"
                            ),
                            axis=1,
                        )
                        .tolist()
                    )
                )

                status, conflict_flag = (
                    component_aware_aggregate(
                        target=target,
                        group=group,
                    )
                )

            candidate_lookup[
                (
                    case_key,
                    target,
                )
            ] = {
                "case_key": case_key,
                "split": case_info.get(
                    "split",
                    "",
                ),
                "normalized_text_sha256": (
                    case_info.get(
                        "normalized_text_sha256",
                        "",
                    )
                ),
                "target": target,
                "target_type": schema[
                    "targets"
                ][
                    target
                ][
                    "target_type"
                ],
                "status": status,
                "target_mask": (
                    mask_for_status(
                        status
                    )
                ),
                "label_value": (
                    label_value_for_status(
                        status
                    )
                ),
                "positive_evidence_count": (
                    positive_count
                ),
                "negative_evidence_count": (
                    negative_count
                ),
                "uncertain_evidence_count": (
                    uncertain_count
                ),
                "evidence_count": (
                    evidence_count
                ),
                "conflict_flag": int(
                    conflict_flag
                ),
                "decision_source": "direct",
                "derived_from_children": "",
                "evidence_summary": (
                    evidence_summary
                ),
            }

    # ---------------------------------------------------------
    # D. Apply hierarchy with OR semantics.
    # ---------------------------------------------------------

    hierarchy = schema[
        "hierarchy"
    ]

    for case_key in sorted(
        base_case_info.keys()
    ):
        for parent_target, child_targets in (
            hierarchy.items()
        ):
            if not child_targets:
                continue

            parent = candidate_lookup[
                (
                    case_key,
                    parent_target,
                )
            ]

            child_rows = [
                candidate_lookup[
                    (
                        case_key,
                        child,
                    )
                ]
                for child in child_targets
            ]

            positive_children = [
                row["target"]
                for row in child_rows
                if row["status"]
                == "present"
            ]

            uncertain_children = [
                row["target"]
                for row in child_rows
                if row["status"]
                in {
                    "uncertain",
                    "conflict",
                }
            ]

            if positive_children:
                parent[
                    "status"
                ] = "present"

                parent[
                    "target_mask"
                ] = 1

                parent[
                    "label_value"
                ] = 1

                # A positive child proves an OR parent positive.
                parent[
                    "conflict_flag"
                ] = 0

                parent[
                    "derived_from_children"
                ] = "|".join(
                    positive_children
                )

                parent[
                    "decision_source"
                ] = (
                    "direct_or_hierarchy"
                    if parent[
                        "evidence_count"
                    ] > 0
                    else "hierarchy"
                )

            elif uncertain_children:
                if (
                    parent["status"]
                    == "not_mentioned"
                ):
                    parent[
                        "status"
                    ] = "uncertain"

                    parent[
                        "target_mask"
                    ] = 0

                    parent[
                        "label_value"
                    ] = pd.NA

                    parent[
                        "conflict_flag"
                    ] = 0

                    parent[
                        "decision_source"
                    ] = "hierarchy"

                    parent[
                        "derived_from_children"
                    ] = "|".join(
                        uncertain_children
                    )

                elif (
                    parent["status"]
                    == "absent"
                ):
                    parent[
                        "status"
                    ] = "conflict"

                    parent[
                        "target_mask"
                    ] = 0

                    parent[
                        "label_value"
                    ] = pd.NA

                    parent[
                        "conflict_flag"
                    ] = 1

                    parent[
                        "decision_source"
                    ] = (
                        "direct_vs_hierarchy"
                    )

                    parent[
                        "derived_from_children"
                    ] = "|".join(
                        uncertain_children
                    )

    candidate = pd.DataFrame(
        list(
            candidate_lookup.values()
        )
    ).sort_values(
        [
            "case_key",
            "target",
        ]
    ).reset_index(
        drop=True
    )

    candidate.to_csv(
        CANDIDATE_DECISIONS_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------
    # E. Compare candidate v6 with official v5.
    # ---------------------------------------------------------

    compare_columns = [
        "case_key",
        "target",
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

    comparison = decisions_v5[
        compare_columns
    ].merge(
        candidate[
            compare_columns
        ],
        on=[
            "case_key",
            "target",
        ],
        how="outer",
        suffixes=(
            "_v5",
            "_candidate",
        ),
        validate="one_to_one",
        indicator=True,
    )

    if not (
        comparison["_merge"]
        == "both"
    ).all():
        raise RuntimeError(
            "Candidate and v5 key sets differ."
        )

    comparison[
        "status_changed"
    ] = (
        comparison["status_v5"]
        != comparison[
            "status_candidate"
        ]
    )

    comparison[
        "mask_changed"
    ] = (
        comparison[
            "target_mask_v5"
        ].astype(str)
        != comparison[
            "target_mask_candidate"
        ].astype(str)
    )

    comparison[
        "label_changed"
    ] = (
        comparison[
            "label_value_v5"
        ].map(
            blank_safe
        )
        != comparison[
            "label_value_candidate"
        ].map(
            blank_safe
        )
    )

    comparison[
        "conflict_flag_changed"
    ] = (
        comparison[
            "conflict_flag_v5"
        ].astype(str)
        != comparison[
            "conflict_flag_candidate"
        ].astype(str)
    )

    comparison[
        "evidence_changed"
    ] = (
        comparison[
            "evidence_summary_v5"
        ].astype(str)
        != comparison[
            "evidence_summary_candidate"
        ].astype(str)
    )

    comparison[
        "decision_changed"
    ] = (
        comparison[
            "status_changed"
        ]
        |
        comparison[
            "mask_changed"
        ]
        |
        comparison[
            "label_changed"
        ]
    )

    comparison[
        "any_change"
    ] = (
        comparison[
            "decision_changed"
        ]
        |
        comparison[
            "conflict_flag_changed"
        ]
        |
        comparison[
            "evidence_changed"
        ]
    )

    changed = comparison[
        comparison[
            "any_change"
        ]
    ].copy()

    decision_changes = comparison[
        comparison[
            "decision_changed"
        ]
    ].copy()

    flag_only_changes = comparison[
        (
            ~comparison[
                "decision_changed"
            ]
        )
        &
        (
            comparison[
                "conflict_flag_changed"
            ]
        )
    ].copy()

    report_path_map = {
        row["case_key"]: row[
            "report_absolute_path"
        ]
        for _, row
        in report_info.iterrows()
    }

    for dataframe in [
        changed,
        decision_changes,
        flag_only_changes,
    ]:
        dataframe[
            "report_absolute_path"
        ] = dataframe[
            "case_key"
        ].map(
            report_path_map
        )

    changed.to_csv(
        DECISION_CHANGES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    decision_changes.to_csv(
        STATUS_CHANGES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    flag_only_changes.to_csv(
        FLAG_ONLY_CHANGES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    candidate_conflicts = candidate[
        candidate[
            "status"
        ]
        == "conflict"
    ].copy()

    candidate_conflicts.to_csv(
        CONFLICT_CASES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    target_rows = []

    for target in active_targets:
        target_comparison = (
            comparison[
                comparison[
                    "target"
                ]
                == target
            ]
        )

        target_candidate = (
            candidate[
                candidate[
                    "target"
                ]
                == target
            ]
        )

        target_rows.append(
            {
                "target": target,
                "decision_changes": int(
                    target_comparison[
                        "decision_changed"
                    ].sum()
                ),
                "conflict_flag_changes": int(
                    target_comparison[
                        "conflict_flag_changed"
                    ].sum()
                ),
                "evidence_changes": int(
                    target_comparison[
                        "evidence_changed"
                    ].sum()
                ),
                "candidate_present": int(
                    (
                        target_candidate[
                            "status"
                        ]
                        == "present"
                    ).sum()
                ),
                "candidate_absent": int(
                    (
                        target_candidate[
                            "status"
                        ]
                        == "absent"
                    ).sum()
                ),
                "candidate_uncertain": int(
                    (
                        target_candidate[
                            "status"
                        ]
                        == "uncertain"
                    ).sum()
                ),
                "candidate_conflict": int(
                    (
                        target_candidate[
                            "status"
                        ]
                        == "conflict"
                    ).sum()
                ),
                "candidate_not_mentioned": int(
                    (
                        target_candidate[
                            "status"
                        ]
                        == "not_mentioned"
                    ).sum()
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
    # F. Structural validation.
    # ---------------------------------------------------------

    issues = []

    if len(candidate) != EXPECTED_ROWS:
        issues.append(
            "candidate_row_count_mismatch"
        )

    if candidate[
        [
            "case_key",
            "target",
        ]
    ].duplicated().any():
        issues.append(
            "duplicate_candidate_keys"
        )

    invalid_conflict_masks = candidate[
        (
            candidate["status"]
            == "conflict"
        )
        &
        (
            candidate[
                "target_mask"
            ]
            != 0
        )
    ]

    if len(
        invalid_conflict_masks
    ) != 0:
        issues.append(
            "trainable_conflict_detected"
        )

    invalid_uncertain_masks = candidate[
        (
            candidate["status"]
            == "uncertain"
        )
        &
        (
            candidate[
                "target_mask"
            ]
            != 0
        )
    ]

    if len(
        invalid_uncertain_masks
    ) != 0:
        issues.append(
            "trainable_uncertain_detected"
        )

    invalid_resolved_masks = candidate[
        (
            candidate["status"].isin(
                [
                    "present",
                    "absent",
                ]
            )
        )
        &
        (
            candidate[
                "target_mask"
            ]
            != 1
        )
    ]

    if len(
        invalid_resolved_masks
    ) != 0:
        issues.append(
            "resolved_target_mask_error"
        )

    hierarchy_violations = []

    for parent, children in (
        hierarchy.items()
    ):
        parent_rows = candidate[
            candidate["target"]
            == parent
        ][
            [
                "case_key",
                "status",
            ]
        ].rename(
            columns={
                "status":
                    "parent_status",
            }
        )

        child_rows = candidate[
            candidate["target"].isin(
                children
            )
        ]

        positive_child_cases = set(
            child_rows[
                child_rows["status"]
                == "present"
            ][
                "case_key"
            ]
        )

        bad_parent_cases = (
            parent_rows[
                parent_rows[
                    "case_key"
                ].isin(
                    positive_child_cases
                )
                &
                (
                    parent_rows[
                        "parent_status"
                    ]
                    != "present"
                )
            ][
                "case_key"
            ]
            .tolist()
        )

        for case_key in bad_parent_cases:
            hierarchy_violations.append(
                {
                    "case_key": case_key,
                    "parent": parent,
                }
            )

    if hierarchy_violations:
        issues.append(
            "positive_child_parent_violation"
        )

    validation_status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    validation = {
        "generated_utc": utc_now(),
        "status": validation_status,
        "issues": issues,
        "candidate_rows": int(
            len(candidate)
        ),
        "duplicate_keys": int(
            candidate[
                [
                    "case_key",
                    "target",
                ]
            ].duplicated().sum()
        ),
        "invalid_conflict_masks": int(
            len(
                invalid_conflict_masks
            )
        ),
        "invalid_uncertain_masks": int(
            len(
                invalid_uncertain_masks
            )
        ),
        "invalid_resolved_masks": int(
            len(
                invalid_resolved_masks
            )
        ),
        "hierarchy_violations": int(
            len(
                hierarchy_violations
            )
        ),
    }

    VALIDATION_OUTPUT.write_text(
        json.dumps(
            validation,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # G. Human-readable review.
    # ---------------------------------------------------------

    sections = [
        "=" * 118,
        "V6 SEMANTIC POLICY SIMULATION",
        "=" * 118,
        "",
        (
            "OFFICIAL V5 ROWS: "
            f"{len(decisions_v5)}"
        ),
        (
            "CANDIDATE ROWS: "
            f"{len(candidate)}"
        ),
        (
            "MENTION ADJUSTMENTS: "
            f"{len(mention_adjustments)}"
        ),
        (
            "EXTRA-PULMONARY MASS EXCLUSIONS: "
            f"{len(mass_exclusion_indices)}"
        ),
        (
            "POST-NEGATION SCOPE CORRECTIONS: "
            f"{len(post_scope_indices)}"
        ),
        (
            "DECISION CHANGES: "
            f"{len(decision_changes)}"
        ),
        (
            "FLAG-ONLY CHANGES: "
            f"{len(flag_only_changes)}"
        ),
        (
            "CANDIDATE CONFLICTS: "
            f"{len(candidate_conflicts)}"
        ),
        (
            "VALIDATION: "
            f"{validation_status}"
        ),
        "",
        "#" * 118,
        "TARGET CHANGE SUMMARY",
        "#" * 118,
        target_summary.to_string(
            index=False
        ),
        "",
        "#" * 118,
        "MENTION ADJUSTMENTS",
        "#" * 118,
        "",
    ]

    if len(
        mention_adjustments
    ) == 0:
        sections.extend(
            [
                "[NO MENTION ADJUSTMENTS]",
                "",
            ]
        )
    else:
        adjustment_columns = [
            "case_key",
            "target",
            "matched_text",
            "polarity",
            "candidate_polarity",
            "candidate_excluded",
            "candidate_adjustment_reason",
            "segment_text",
        ]

        sections.extend(
            [
                mention_adjustments[
                    adjustment_columns
                ].to_string(
                    index=False
                ),
                "",
            ]
        )

    sections.extend(
        [
            "#" * 118,
            "DECISION CHANGES",
            "#" * 118,
            "",
        ]
    )

    for _, row in (
        decision_changes.sort_values(
            [
                "target",
                "case_key",
            ]
        ).iterrows()
    ):
        report_text = report_text_map[
            row["case_key"]
        ]

        sections.extend(
            [
                "-" * 118,
                f"CASE: {row['case_key']}",
                f"TARGET: {row['target']}",
                (
                    "V5 STATUS / MASK / LABEL: "
                    f"{row['status_v5']} / "
                    f"{row['target_mask_v5']} / "
                    f"{row['label_value_v5']}"
                ),
                (
                    "CANDIDATE STATUS / MASK / LABEL: "
                    f"{row['status_candidate']} / "
                    f"{row['target_mask_candidate']} / "
                    f"{row['label_value_candidate']}"
                ),
                (
                    "V5 CONFLICT FLAG: "
                    f"{row['conflict_flag_v5']}"
                ),
                (
                    "CANDIDATE CONFLICT FLAG: "
                    f"{row['conflict_flag_candidate']}"
                ),
                (
                    "V5 EVIDENCE: "
                    f"{row['evidence_summary_v5']}"
                ),
                (
                    "CANDIDATE EVIDENCE: "
                    f"{row['evidence_summary_candidate']}"
                ),
                "-" * 118,
                str(
                    report_text
                )[:3600],
                "",
            ]
        )

    sections.extend(
        [
            "#" * 118,
            "CANDIDATE CONFLICT CASE-TARGETS",
            "#" * 118,
            "",
        ]
    )

    if len(
        candidate_conflicts
    ) == 0:
        sections.extend(
            [
                "[NO CANDIDATE CONFLICTS]",
                "",
            ]
        )
    else:
        for _, row in (
            candidate_conflicts.sort_values(
                [
                    "target",
                    "case_key",
                ]
            ).iterrows()
        ):
            sections.extend(
                [
                    "-" * 118,
                    f"CASE: {row['case_key']}",
                    f"TARGET: {row['target']}",
                    (
                        "EVIDENCE: "
                        f"{row['evidence_summary']}"
                    ),
                    (
                        "MASK / LABEL: "
                        f"{row['target_mask']} / "
                        f"{row['label_value']}"
                    ),
                    "-" * 118,
                    str(
                        report_text_map[
                            row["case_key"]
                        ]
                    )[:3400],
                    "",
                ]
            )

    REVIEW_OUTPUT.write_text(
        "\n".join(
            sections
        ),
        encoding="utf-8",
    )

    current_status_counts = {
        str(key): int(value)
        for key, value
        in candidate[
            "status"
        ].value_counts().items()
    }

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": (
            validation_status
        ),
        "simulation_only": True,
        "official_v5_modified": False,
        "schema_modified": False,
        "extractor_modified": False,
        "policies_simulated": {
            "generic_extra_pulmonary_mass_exclusion": (
                True
            ),
            "post_negation_nearest_line_scope": (
                True
            ),
            "component_aware_or_resolution": [
                "nodule_or_mass",
                "reticulation_or_fibrosis",
            ],
            "atomic_positive_negative_conflict": (
                True
            ),
            "positive_child_resolves_or_parent": (
                True
            ),
        },
        "counts": {
            "official_v5_rows": int(
                len(
                    decisions_v5
                )
            ),
            "candidate_rows": int(
                len(
                    candidate
                )
            ),
            "original_mentions": int(
                len(
                    mentions
                )
            ),
            "candidate_included_mentions": int(
                len(
                    included_mentions
                )
            ),
            "mention_adjustments": int(
                len(
                    mention_adjustments
                )
            ),
            "extra_pulmonary_mass_exclusions": int(
                len(
                    mass_exclusion_indices
                )
            ),
            "post_negation_scope_corrections": int(
                len(
                    post_scope_indices
                )
            ),
            "any_changed_case_targets": int(
                len(
                    changed
                )
            ),
            "decision_changed_case_targets": int(
                len(
                    decision_changes
                )
            ),
            "conflict_flag_only_changes": int(
                len(
                    flag_only_changes
                )
            ),
            "candidate_conflict_case_targets": int(
                len(
                    candidate_conflicts
                )
            ),
            "candidate_status_counts": (
                current_status_counts
            ),
        },
        "validation": validation,
        "outputs": {
            "adjusted_mentions": str(
                ADJUSTED_MENTIONS_OUTPUT
            ),
            "mention_adjustments": str(
                MENTION_ADJUSTMENTS_OUTPUT
            ),
            "candidate_decisions": str(
                CANDIDATE_DECISIONS_OUTPUT
            ),
            "all_changes": str(
                DECISION_CHANGES_OUTPUT
            ),
            "decision_changes": str(
                STATUS_CHANGES_OUTPUT
            ),
            "flag_only_changes": str(
                FLAG_ONLY_CHANGES_OUTPUT
            ),
            "target_summary": str(
                TARGET_SUMMARY_OUTPUT
            ),
            "candidate_conflicts": str(
                CONFLICT_CASES_OUTPUT
            ),
            "mass_exclusions": str(
                MASS_EXCLUSIONS_OUTPUT
            ),
            "post_negation_corrections": str(
                POST_NEGATION_OUTPUT
            ),
            "validation": str(
                VALIDATION_OUTPUT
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
    print("=" * 96)
    print(
        " v6 Semantic Policy Simulation Summary"
    )
    print("=" * 96)
    print(
        f"Validation status                 : "
        f"{validation_status}"
    )
    print(
        f"Official v5 rows                  : "
        f"{len(decisions_v5)}"
    )
    print(
        f"Candidate rows                    : "
        f"{len(candidate)}"
    )
    print(
        f"Mention adjustments               : "
        f"{len(mention_adjustments)}"
    )
    print(
        f"Extra-pulmonary mass exclusions   : "
        f"{len(mass_exclusion_indices)}"
    )
    print(
        f"Post-negation scope corrections   : "
        f"{len(post_scope_indices)}"
    )
    print(
        f"Decision changes                  : "
        f"{len(decision_changes)}"
    )
    print(
        f"Conflict-flag-only changes        : "
        f"{len(flag_only_changes)}"
    )
    print(
        f"Candidate conflict case-targets   : "
        f"{len(candidate_conflicts)}"
    )
    print()
    print(f"Summary: {SUMMARY_OUTPUT}")
    print(f"Review : {REVIEW_OUTPUT}")
    print("=" * 96)
    print()
    print(
        "Simulation completed. Official v5 files "
        "were not modified."
    )


if __name__ == "__main__":
    main()
