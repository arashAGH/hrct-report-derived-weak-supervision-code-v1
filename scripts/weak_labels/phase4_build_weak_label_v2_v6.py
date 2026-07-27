#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import json
import py_compile
import re


PHASE4 = Path(
    str(phase4_root())
)

ROOT = PHASE4 / "03_weak_label_v2"

SCHEMA_V5 = (
    ROOT
    / "configs"
    / "weak_label_v2_schema_17_v5.json"
)

SCHEMA_V6 = (
    ROOT
    / "configs"
    / "weak_label_v2_schema_17_v6.json"
)

EXTRACTOR_V5 = (
    ROOT
    / "scripts"
    / "phase4_extract_weak_labels_v2_pilot_v5.py"
)

EXTRACTOR_V6 = (
    ROOT
    / "scripts"
    / "phase4_extract_weak_labels_v2_pilot_v6.py"
)

AUDITOR_V5 = (
    ROOT
    / "scripts"
    / "phase4_audit_weak_label_v2_disagreements_v5.py"
)

AUDITOR_V6 = (
    ROOT
    / "scripts"
    / "phase4_audit_weak_label_v2_disagreements_v6.py"
)

PATCH_SUMMARY = (
    ROOT
    / "audits"
    / "weak_label_v2_patch_v6_summary.json"
)

SCHEMA_SUMMARY = (
    ROOT
    / "audits"
    / "weak_label_v2_schema_summary_v6.json"
)


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_text(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return path.read_text(
        encoding="utf-8"
    )


def replace_once(
    text,
    old,
    new,
    label,
):
    count = text.count(
        old
    )

    if count != 1:
        raise RuntimeError(
            f"{label}: expected one occurrence, "
            f"found {count}"
        )

    return text.replace(
        old,
        new,
        1,
    )


def replace_function(
    source,
    function_name,
    replacement,
):
    pattern = re.compile(
        rf"(?ms)^def {re.escape(function_name)}"
        rf"\(.*?(?=^def |\Z)"
    )

    match = pattern.search(
        source
    )

    if match is None:
        raise RuntimeError(
            f"Function not found: {function_name}"
        )

    return (
        source[
            :match.start()
        ]
        + replacement.rstrip()
        + "\n\n\n"
        + source[
            match.end():
        ]
    )


def term_collisions(schema):
    ownership = {}

    for target in schema[
        "active_target_order"
    ]:
        for term in schema[
            "targets"
        ][
            target
        ][
            "direct_terms"
        ]:
            normalized = re.sub(
                r"\s+",
                " ",
                str(term).strip().lower(),
            )

            ownership.setdefault(
                normalized,
                [],
            ).append(
                target
            )

    return {
        term: targets
        for term, targets
        in ownership.items()
        if len(
            set(targets)
        ) > 1
    }


SEMANTIC_FUNCTION_BLOCK = r'''
GENERIC_MASS_TERMS = {
    "mass",
    "masses",
    "mass lesion",
    "mass lesions",
}


EXTRA_PULMONARY_MASS_PATTERN = re.compile(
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


SEMANTIC_ADJUSTMENT_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_semantic_mention_adjustments_pilot_v6.csv"
)


def concept_component(
    target_name: str,
    matched_text: str,
) -> str:
    term = normalize_text(
        str(
            matched_text
        )
    )

    if target_name == "nodule_or_mass":
        nodule_tokens = [
            "nodule",
            "nodul",
            "ندول",
            "نودول",
            "ندولار",
            "ضایعه ندولار",
        ]

        if any(
            token in term
            for token in nodule_tokens
        ):
            return "nodule"

        return "mass"

    if (
        target_name
        == "reticulation_or_fibrosis"
    ):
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

    return target_name


def apply_semantic_mention_adjustments(
    mentions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    adjusted = mentions.copy()

    adjusted[
        "semantic_adjustment"
    ] = ""

    adjustment_rows = []
    drop_indices = set()

    # -----------------------------------------------------
    # Exclude generic mass evidence when the same segment
    # explicitly identifies an extra-pulmonary organ and
    # contains no pulmonary location.
    # -----------------------------------------------------

    for index, row in adjusted.iterrows():
        if (
            row["target"]
            != "nodule_or_mass"
        ):
            continue

        if row["polarity"] != "present":
            continue

        matched = normalize_text(
            row["matched_text"]
        )

        if matched not in GENERIC_MASS_TERMS:
            continue

        segment = str(
            row["segment_text"]
        )

        has_extra_pulmonary = bool(
            EXTRA_PULMONARY_MASS_PATTERN.search(
                segment
            )
        )

        has_pulmonary = bool(
            PULMONARY_MASS_CONTEXT_PATTERN.search(
                segment
            )
        )

        if (
            has_extra_pulmonary
            and not has_pulmonary
        ):
            drop_indices.add(
                index
            )

            adjustment = (
                "excluded_extra_pulmonary_generic_mass"
            )

            adjusted.at[
                index,
                "semantic_adjustment",
            ] = adjustment

            record = row.to_dict()
            record[
                "original_polarity"
            ] = row["polarity"]
            record[
                "adjusted_polarity"
            ] = row["polarity"]
            record[
                "excluded"
            ] = 1
            record[
                "semantic_adjustment"
            ] = adjustment

            adjustment_rows.append(
                record
            )

    # -----------------------------------------------------
    # Correct a post-negation cue when another extracted
    # finding is located between the current mention and
    # that cue and carries the same post-negation cue.
    # -----------------------------------------------------

    normalized_post_cues = {
        normalize_text(
            cue
        )
        for cue
        in POST_NEGATION_CUES
    }

    for _, group in adjusted.groupby(
        [
            "case_key",
            "segment_index",
        ],
        sort=False,
    ):
        for index, row in group.iterrows():
            if index in drop_indices:
                continue

            if row["polarity"] != "absent":
                continue

            cue = normalize_text(
                row["negation_cue"]
            )

            if (
                not cue
                or cue
                not in normalized_post_cues
            ):
                continue

            segment_normalized = normalize_text(
                row["segment_text"]
            )

            mention_end = int(
                row["mention_end"]
            )

            cue_position = (
                segment_normalized.find(
                    cue,
                    mention_end,
                )
            )

            if cue_position < 0:
                continue

            later = group[
                (
                    pd.to_numeric(
                        group["mention_start"],
                        errors="coerce",
                    )
                    > mention_end
                )
                &
                (
                    pd.to_numeric(
                        group["mention_end"],
                        errors="coerce",
                    )
                    <= cue_position
                )
                &
                (
                    group["polarity"]
                    == "absent"
                )
                &
                (
                    group["negation_cue"]
                    .map(
                        normalize_text
                    )
                    == cue
                )
            ]

            later = later[
                ~later.index.isin(
                    drop_indices
                )
            ]

            if len(later) == 0:
                continue

            new_polarity = (
                "uncertain"
                if str(
                    row["uncertainty_cue"]
                ).strip()
                else "present"
            )

            adjustment = (
                "corrected_post_negation_scope"
            )

            adjusted.at[
                index,
                "polarity",
            ] = new_polarity

            adjusted.at[
                index,
                "negation_cue",
            ] = ""

            adjusted.at[
                index,
                "semantic_adjustment",
            ] = adjustment

            record = row.to_dict()
            record[
                "original_polarity"
            ] = row["polarity"]
            record[
                "adjusted_polarity"
            ] = new_polarity
            record[
                "excluded"
            ] = 0
            record[
                "semantic_adjustment"
            ] = adjustment

            adjustment_rows.append(
                record
            )

    adjusted = adjusted.drop(
        index=list(
            drop_indices
        )
    ).reset_index(
        drop=True
    )

    adjustments = pd.DataFrame(
        adjustment_rows
    )

    return (
        adjusted,
        adjustments,
    )


def aggregate_direct_status(
    target_name: str,
    group,
    positive_count: int,
    negative_count: int,
    uncertain_count: int,
) -> tuple[str, int]:
    composite_targets = {
        "nodule_or_mass",
        "reticulation_or_fibrosis",
    }

    if (
        target_name
        in composite_targets
        and group is not None
        and len(group) > 0
    ):
        component_rows = []

        working = group.copy()

        working[
            "_semantic_component"
        ] = working[
            "matched_text"
        ].map(
            lambda value: (
                concept_component(
                    target_name,
                    value,
                )
            )
        )

        for _, component_group in (
            working.groupby(
                "_semantic_component"
            )
        ):
            component_rows.append(
                {
                    "positive": int(
                        (
                            component_group[
                                "polarity"
                            ]
                            == "present"
                        ).sum()
                    ),
                    "negative": int(
                        (
                            component_group[
                                "polarity"
                            ]
                            == "absent"
                        ).sum()
                    ),
                    "uncertain": int(
                        (
                            component_group[
                                "polarity"
                            ]
                            == "uncertain"
                        ).sum()
                    ),
                }
            )

        clean_positive = any(
            row["positive"] > 0
            and row["negative"] == 0
            for row in component_rows
        )

        conflicting_component = any(
            row["positive"] > 0
            and row["negative"] > 0
            for row in component_rows
        )

        if clean_positive:
            return (
                "present",
                0,
            )

        if conflicting_component:
            return (
                "conflict",
                1,
            )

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
'''


def main():
    print()
    print("=" * 88)
    print(
        " Phase 4 Weak Label v2 Builder v6"
    )
    print("=" * 88)

    schema = json.loads(
        SCHEMA_V5.read_text(
            encoding="utf-8"
        )
    )

    schema[
        "version"
    ] = "phase4_v2_schema_v6"

    schema[
        "parent_schema"
    ] = str(
        SCHEMA_V5
    )

    schema[
        "semantic_policy_v6"
    ] = {
        "generic_extra_pulmonary_mass_exclusion": True,
        "post_negation_scope_correction": True,
        "component_aware_or_targets": [
            "nodule_or_mass",
            "reticulation_or_fibrosis",
        ],
        "atomic_positive_negative_status": (
            "conflict"
        ),
        "conflict_target_mask": 0,
        "positive_child_resolves_or_parent": True,
    }

    collisions = term_collisions(
        schema
    )

    term_count = sum(
        len(
            schema[
                "targets"
            ][
                target
            ][
                "direct_terms"
            ]
        )
        for target
        in schema[
            "active_target_order"
        ]
    )

    schema_issues = []

    if len(
        schema[
            "active_target_order"
        ]
    ) != 17:
        schema_issues.append(
            "active_target_count_not_17"
        )

    if collisions:
        schema_issues.append(
            "cross_target_term_collisions"
        )

    schema_status = (
        "PASSED"
        if not schema_issues
        else "FAILED"
    )

    SCHEMA_V6.write_text(
        json.dumps(
            schema,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    schema_summary = {
        "generated_utc": utc_now(),
        "status": schema_status,
        "issues": schema_issues,
        "active_target_count": len(
            schema[
                "active_target_order"
            ]
        ),
        "term_count": term_count,
        "cross_target_term_collision_count": len(
            collisions
        ),
        "cross_target_term_collisions": collisions,
        "source_schema": str(
            SCHEMA_V5
        ),
        "new_schema": str(
            SCHEMA_V6
        ),
    }

    SCHEMA_SUMMARY.write_text(
        json.dumps(
            schema_summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if schema_status != "PASSED":
        raise RuntimeError(
            "Schema v6 validation failed: "
            + ", ".join(
                schema_issues
            )
        )

    extractor = read_text(
        EXTRACTOR_V5
    )

    extractor = replace_function(
        extractor,
        "aggregate_direct_status",
        SEMANTIC_FUNCTION_BLOCK,
    )

    old_adjustment_point = '''    mentions.to_csv(
        MENTIONS_OUTPUT,
'''

    new_adjustment_point = '''    mentions, semantic_adjustments = (
        apply_semantic_mention_adjustments(
            mentions
        )
    )

    semantic_adjustments.to_csv(
        SEMANTIC_ADJUSTMENT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    mentions.to_csv(
        MENTIONS_OUTPUT,
'''

    extractor = replace_once(
        extractor,
        old_adjustment_point,
        new_adjustment_point,
        "semantic mention adjustment insertion",
    )

    old_aggregate_call = '''            status, conflict_flag = (
                aggregate_direct_status(
                    positive_count=(
                        positive_count
                    ),
                    negative_count=(
                        negative_count
                    ),
                    uncertain_count=(
                        uncertain_count
                    ),
                )
            )
'''

    new_aggregate_call = '''            status, conflict_flag = (
                aggregate_direct_status(
                    target_name=(
                        target_name
                    ),
                    group=group,
                    positive_count=(
                        positive_count
                    ),
                    negative_count=(
                        negative_count
                    ),
                    uncertain_count=(
                        uncertain_count
                    ),
                )
            )
'''

    extractor = replace_once(
        extractor,
        old_aggregate_call,
        new_aggregate_call,
        "aggregate call update",
    )

    old_parent_conflict = '''            if positive_children:
                if parent[
                    "status"
                ] in {
                    "absent",
                    "conflict",
                }:
                    parent[
                        "conflict_flag"
                    ] = 1

                parent[
                    "status"
                ] = "present"
'''

    new_parent_conflict = '''            if positive_children:
                parent[
                    "conflict_flag"
                ] = 0

                parent[
                    "status"
                ] = "present"
'''

    extractor = replace_once(
        extractor,
        old_parent_conflict,
        new_parent_conflict,
        "positive-child parent resolution",
    )

    old_parent_decision_source = """                if parent[
                    "decision_source"
                ] == "direct":
                    parent[
                        "decision_source"
                    ] = (
                        "direct_or_hierarchy"
                    )
"""

    new_parent_decision_source = """                parent[
                    "decision_source"
                ] = (
                    "direct_or_hierarchy"
                    if parent[
                        "evidence_count"
                    ] > 0
                    else "hierarchy"
                )
"""

    extractor = replace_once(
        extractor,
        old_parent_decision_source,
        new_parent_decision_source,
        "parent decision-source provenance",
    )

    extractor = extractor.replace(
        "v5",
        "v6",
    ).replace(
        "V5",
        "V6",
    )

    EXTRACTOR_V6.write_text(
        extractor,
        encoding="utf-8",
    )

    auditor = read_text(
        AUDITOR_V5
    )

    auditor = auditor.replace(
        "v5",
        "v6",
    ).replace(
        "V5",
        "V6",
    )

    AUDITOR_V6.write_text(
        auditor,
        encoding="utf-8",
    )

    py_compile.compile(
        str(
            EXTRACTOR_V6
        ),
        doraise=True,
    )

    py_compile.compile(
        str(
            AUDITOR_V6
        ),
        doraise=True,
    )

    patch_summary = {
        "generated_utc": utc_now(),
        "status": "PASSED",
        "source_schema": str(
            SCHEMA_V5
        ),
        "new_schema": str(
            SCHEMA_V6
        ),
        "source_extractor": str(
            EXTRACTOR_V5
        ),
        "new_extractor": str(
            EXTRACTOR_V6
        ),
        "new_auditor": str(
            AUDITOR_V6
        ),
        "logic_changes": {
            "mass_anatomy_filter": True,
            "post_negation_scope": True,
            "component_aware_resolution": True,
            "atomic_conflict_masking": True,
            "parent_or_semantics": True,
        },
        "schema_terms_changed": False,
        "schema_validation": (
            schema_summary
        ),
    }

    PATCH_SUMMARY.write_text(
        json.dumps(
            patch_summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"Schema v6    : {SCHEMA_V6}"
    )
    print(
        f"Extractor v6 : {EXTRACTOR_V6}"
    )
    print(
        f"Auditor v6   : {AUDITOR_V6}"
    )
    print(
        f"Summary      : {PATCH_SUMMARY}"
    )
    print()
    print(
        f"Active targets : "
        f"{len(schema['active_target_order'])}"
    )
    print(
        f"Terms          : {term_count}"
    )
    print(
        f"Collisions     : {len(collisions)}"
    )
    print("=" * 88)
    print(
        "Controlled v6 files created successfully."
    )


if __name__ == "__main__":
    main()
