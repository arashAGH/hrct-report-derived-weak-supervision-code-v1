#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import unicodedata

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

EVIDENCE_DIR = (
    WEAK_ROOT
    / "evidence"
)

OUTPUT_DIR = (
    WEAK_ROOT
    / "outputs"
)

AUDIT_DIR = (
    WEAK_ROOT
    / "audits"
)

for directory in [
    EVIDENCE_DIR,
    OUTPUT_DIR,
    AUDIT_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


MENTIONS_OUTPUT = (
    EVIDENCE_DIR
    / "weak_label_v2_mentions_pilot_v6.csv"
)

CASE_TARGET_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_case_target_pilot_v6.csv"
)

LABELS_WIDE_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_labels_17_pilot_v6.csv"
)

STATUS_WIDE_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_status_17_pilot_v6.csv"
)

MASK_WIDE_OUTPUT = (
    OUTPUT_DIR
    / "weak_label_v2_target_mask_17_pilot_v6.csv"
)

DISAGREEMENT_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_vs_legacy_disagreements_pilot_v6.csv"
)

TARGET_SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_target_summary_pilot_v6.csv"
)

TEMPLATE_INCONSISTENCY_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_template_inconsistencies_pilot_v6.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "weak_label_v2_extraction_summary_pilot_v6.json"
)


EXPECTED_CASES = 1992
EXPECTED_TARGETS = 17
EXPECTED_CASE_TARGET_ROWS = (
    EXPECTED_CASES
    * EXPECTED_TARGETS
)


POST_NEGATION_CUES = [
    "was not seen",
    "were not seen",
    "is not seen",
    "are not seen",
    "not seen",
    "was not identified",
    "were not identified",
    "not identified",
    "was not detected",
    "were not detected",
    "not detected",
    "is absent",
    "are absent",
]

POST_UNCERTAINTY_CUES = [
    "cannot be excluded",
    "could not be excluded",
    "is not excluded",
    "are not excluded",
]


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_csv(
    path: Path,
) -> pd.DataFrame:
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


def read_json(
    path: Path,
) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def normalize_text(
    text: str,
) -> str:
    text = unicodedata.normalize(
        "NFKC",
        str(text),
    )

    text = text.lower()

    text = text.replace(
        "–",
        "-",
    ).replace(
        "—",
        "-",
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def clean_report(
    text: str,
) -> str:
    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )

    text = re.sub(
        r"(?im)^\s*\[redacted_header_line\]\s*$",
        "\n",
        text,
    )

    text = re.sub(
        r"[●•▪◦]",
        ". ",
        text,
    )

    text = re.sub(
        r"(?m)^\s*[-–—]\s+",
        ". ",
        text,
    )

    text = re.sub(
        r"(?i)\s*/\s*[kmch]\s*$",
        "",
        text.strip(),
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    boundary_phrases = [
        r"obtained images reveal\s*:?",
        r"stage\s*:",
        r"co[\s-]*rads\s*:",
        r"correlation with clinical",
        r"based on the dutch association",
    ]

    for phrase in boundary_phrases:
        text = re.sub(
            rf"\s+(?={phrase})",
            ". ",
            text,
            flags=re.IGNORECASE,
        )

    text = re.sub(
        r"\.{2,}",
        ".",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def split_segments(
    text: str,
) -> list[str]:
    cleaned = clean_report(
        text
    )

    segments = re.split(
        r"(?<=[.!?;])\s+",
        cleaned,
    )

    output = []

    for segment in segments:
        segment = segment.strip(
            " \t\n.;"
        )

        if segment:
            output.append(
                segment
            )

    return output


def flexible_literal(
    value: str,
) -> str:
    escaped = re.escape(
        normalize_text(
            value
        )
    )

    escaped = escaped.replace(
        r"\ ",
        r"\s+",
    )

    return escaped


def compile_target_patterns(
    schema: dict,
) -> dict[str, re.Pattern]:
    patterns = {}

    for target_name in (
        schema[
            "active_target_order"
        ]
    ):
        terms = schema[
            "targets"
        ][
            target_name
        ][
            "direct_terms"
        ]

        normalized_terms = sorted(
            {
                normalize_text(
                    term
                )
                for term in terms
                if normalize_text(
                    term
                )
            },
            key=lambda item: (
                len(item),
                item,
            ),
            reverse=True,
        )

        alternatives = [
            flexible_literal(
                term
            )
            for term in normalized_terms
        ]

        pattern = (
            r"(?<!\w)(?:"
            + "|".join(
                alternatives
            )
            + r")(?!\w)"
        )

        patterns[
            target_name
        ] = re.compile(
            pattern,
            flags=re.IGNORECASE,
        )

    return patterns


def compile_cue_patterns(
    cues: list[str],
) -> list[tuple[str, re.Pattern]]:
    output = []

    for cue in sorted(
        {
            normalize_text(
                item
            )
            for item in cues
            if normalize_text(
                item
            )
        },
        key=len,
        reverse=True,
    ):
        output.append(
            (
                cue,
                re.compile(
                    r"(?<!\w)"
                    + flexible_literal(
                        cue
                    )
                    + r"(?!\w)",
                    flags=re.IGNORECASE,
                ),
            )
        )

    return output


def context_after_last_contrast(
    text: str,
) -> str:
    matches = list(
        re.finditer(
            r"\b(?:but|however|although|except)\b",
            text,
            flags=re.IGNORECASE,
        )
    )

    if not matches:
        return text

    return text[
        matches[-1].end():
    ]


def last_matching_cue(
    text: str,
    cue_patterns: list[
        tuple[str, re.Pattern]
    ],
) -> str:
    best_cue = ""
    best_end = -1

    for cue, pattern in cue_patterns:
        for match in pattern.finditer(
            text
        ):
            if match.end() > best_end:
                best_end = match.end()
                best_cue = cue

    return best_cue


def first_matching_cue(
    text: str,
    cues: list[str],
) -> str:
    normalized = normalize_text(
        text
    )

    best = ""
    best_start = None

    for cue in cues:
        cue_normalized = normalize_text(
            cue
        )

        match = re.search(
            r"(?<!\w)"
            + flexible_literal(
                cue_normalized
            )
            + r"(?!\w)",
            normalized,
            flags=re.IGNORECASE,
        )

        if match is None:
            continue

        if (
            best_start is None
            or match.start()
            < best_start
        ):
            best_start = match.start()
            best = cue_normalized

    return best


def classify_mention(
    segment_normalized: str,
    start: int,
    end: int,
    negation_patterns,
    uncertainty_patterns,
) -> tuple[str, str, str]:
    prefix = segment_normalized[
        max(
            0,
            start - 130,
        ):
        start
    ]

    suffix = segment_normalized[
        end:
        min(
            len(
                segment_normalized
            ),
            end + 70,
        )
    ]

    prefix = context_after_last_contrast(
        prefix
    )

    negation_cue = last_matching_cue(
        prefix,
        negation_patterns,
    )

    if not negation_cue:
        negation_cue = first_matching_cue(
            suffix,
            POST_NEGATION_CUES,
        )

    if negation_cue:
        return (
            "absent",
            negation_cue,
            "",
        )

    uncertainty_cue = (
        last_matching_cue(
            prefix[
                -100:
            ],
            uncertainty_patterns,
        )
    )

    if not uncertainty_cue:
        uncertainty_cue = (
            first_matching_cue(
                suffix,
                POST_UNCERTAINTY_CUES,
            )
        )

    if uncertainty_cue:
        return (
            "uncertain",
            "",
            uncertainty_cue,
        )

    return (
        "present",
        "",
        "",
    )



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


def status_to_label(
    status: str,
):
    if status == "present":
        return 1

    if status == "absent":
        return 0

    return pd.NA


def status_to_mask(
    status: str,
) -> int:
    return int(
        status
        in {
            "present",
            "absent",
        }
    )


def main() -> None:
    print()
    print("=" * 80)
    print(
        " Phase 4 Weak Label v2 "
        "Mention Extractor Pilot v6"
    )
    print("=" * 80)

    schema = read_json(
        SCHEMA_PATH
    )

    report_manifest = read_csv(
        REPORT_MANIFEST_PATH
    )

    legacy_labels = read_csv(
        LEGACY_LABELS_PATH
    )

    active_targets = schema[
        "active_target_order"
    ]

    if len(active_targets) != EXPECTED_TARGETS:
        raise RuntimeError(
            f"Active target count="
            f"{len(active_targets)}, "
            f"expected={EXPECTED_TARGETS}"
        )

    if len(report_manifest) != EXPECTED_CASES:
        raise RuntimeError(
            f"Report count="
            f"{len(report_manifest)}, "
            f"expected={EXPECTED_CASES}"
        )

    if report_manifest[
        "case_key"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate case_key in report manifest."
        )

    if legacy_labels[
        "case_key"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate case_key in legacy labels."
        )

    report_cases = set(
        report_manifest[
            "case_key"
        ]
    )

    legacy_cases = set(
        legacy_labels[
            "case_key"
        ]
    )

    if report_cases != legacy_cases:
        raise RuntimeError(
            "Case sets differ between reports "
            "and legacy labels."
        )

    target_patterns = (
        compile_target_patterns(
            schema
        )
    )

    negation_patterns = (
        compile_cue_patterns(
            schema[
                "negation_cues"
            ]
        )
    )

    uncertainty_patterns = (
        compile_cue_patterns(
            schema[
                "uncertainty_cues"
            ]
        )
    )

    boilerplate_patterns = [
        normalize_text(
            item
        )
        for item in schema[
            "diagnostic_boilerplate_patterns"
        ]
    ]

    mention_rows = []

    sorted_reports = (
        report_manifest
        .sort_values(
            "case_key"
        )
        .reset_index(
            drop=True
        )
    )

    for report_index, report_row in (
        sorted_reports.iterrows()
    ):
        case_key = str(
            report_row[
                "case_key"
            ]
        )

        split = str(
            report_row[
                "split"
            ]
        )

        report_path = Path(
            report_row[
                "report_absolute_path"
            ]
        )

        report_text = report_path.read_text(
            encoding="utf-8-sig"
        )

        segments = split_segments(
            report_text
        )

        for segment_index, segment in enumerate(
            segments
        ):
            segment_normalized = (
                normalize_text(
                    segment
                )
            )

            boilerplate_flag = int(
                any(
                    pattern
                    in segment_normalized
                    for pattern
                    in boilerplate_patterns
                )
            )

            for target_name in (
                active_targets
            ):
                target_pattern = (
                    target_patterns[
                        target_name
                    ]
                )

                for match in (
                    target_pattern.finditer(
                        segment_normalized
                    )
                ):
                    polarity, negation_cue, uncertainty_cue = (
                        classify_mention(
                            segment_normalized=(
                                segment_normalized
                            ),
                            start=match.start(),
                            end=match.end(),
                            negation_patterns=(
                                negation_patterns
                            ),
                            uncertainty_patterns=(
                                uncertainty_patterns
                            ),
                        )
                    )

                    matched_text = (
                        match.group(0)
                    )

                    mention_id_source = (
                        f"{case_key}|"
                        f"{segment_index}|"
                        f"{target_name}|"
                        f"{match.start()}|"
                        f"{match.end()}|"
                        f"{matched_text}"
                    )

                    mention_id = hashlib.sha1(
                        mention_id_source.encode(
                            "utf-8"
                        )
                    ).hexdigest()[
                        :16
                    ]

                    mention_rows.append(
                        {
                            "mention_id": (
                                mention_id
                            ),
                            "case_key": (
                                case_key
                            ),
                            "split": (
                                split
                            ),
                            "normalized_text_sha256": (
                                report_row[
                                    "normalized_text_sha256"
                                ]
                            ),
                            "segment_index": int(
                                segment_index
                            ),
                            "target": (
                                target_name
                            ),
                            "target_type": (
                                schema[
                                    "targets"
                                ][
                                    target_name
                                ][
                                    "target_type"
                                ]
                            ),
                            "matched_text": (
                                matched_text
                            ),
                            "segment_text": (
                                segment
                            ),
                            "mention_start": int(
                                match.start()
                            ),
                            "mention_end": int(
                                match.end()
                            ),
                            "polarity": (
                                polarity
                            ),
                            "negation_cue": (
                                negation_cue
                            ),
                            "uncertainty_cue": (
                                uncertainty_cue
                            ),
                            "boilerplate_flag": (
                                boilerplate_flag
                            ),
                            "extractor_version": (
                                "phase4_v2_pilot_v6"
                            ),
                        }
                    )

        processed = (
            report_index + 1
        )

        if (
            processed % 250 == 0
            or processed
            == EXPECTED_CASES
        ):
            print(
                f"Processed reports: "
                f"{processed}/{EXPECTED_CASES}"
            )

    mentions = pd.DataFrame(
        mention_rows
    )

    if len(mentions) == 0:
        raise RuntimeError(
            "No mentions were extracted."
        )

    mentions = mentions.sort_values(
        [
            "case_key",
            "segment_index",
            "target",
            "mention_start",
        ]
    ).reset_index(
        drop=True
    )

    mentions, semantic_adjustments = (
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
        index=False,
        encoding="utf-8-sig",
    )

    mention_groups = {
        (
            case_key,
            target_name,
        ): group
        for (
            case_key,
            target_name,
        ), group in mentions.groupby(
            [
                "case_key",
                "target",
            ],
            sort=False,
        )
    }

    report_lookup = (
        report_manifest
        .set_index(
            "case_key"
        )
        .to_dict(
            orient="index"
        )
    )

    decision_lookup = {}

    for case_key in sorted(
        report_cases
    ):
        for target_name in (
            active_targets
        ):
            group = mention_groups.get(
                (
                    case_key,
                    target_name,
                )
            )

            if group is None:
                positive_count = 0
                negative_count = 0
                uncertain_count = 0
                evidence_count = 0
                evidence_summary = ""
            else:
                polarity_counts = (
                    group[
                        "polarity"
                    ]
                    .value_counts()
                    .to_dict()
                )

                positive_count = int(
                    polarity_counts.get(
                        "present",
                        0,
                    )
                )

                negative_count = int(
                    polarity_counts.get(
                        "absent",
                        0,
                    )
                )

                uncertain_count = int(
                    polarity_counts.get(
                        "uncertain",
                        0,
                    )
                )

                evidence_count = int(
                    len(group)
                )

                evidence_summary = " || ".join(
                    (
                        group[
                            [
                                "matched_text",
                                "polarity",
                            ]
                        ]
                        .drop_duplicates()
                        .apply(
                            lambda row: (
                                f"{row['matched_text']}"
                                f"[{row['polarity']}]"
                            ),
                            axis=1,
                        )
                        .tolist()
                    )
                )

            status, conflict_flag = (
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

            decision_lookup[
                (
                    case_key,
                    target_name,
                )
            ] = {
                "case_key": (
                    case_key
                ),
                "split": (
                    report_lookup[
                        case_key
                    ][
                        "split"
                    ]
                ),
                "normalized_text_sha256": (
                    report_lookup[
                        case_key
                    ][
                        "normalized_text_sha256"
                    ]
                ),
                "target": (
                    target_name
                ),
                "target_type": (
                    schema[
                        "targets"
                    ][
                        target_name
                    ][
                        "target_type"
                    ]
                ),
                "status": (
                    status
                ),
                "target_mask": (
                    status_to_mask(
                        status
                    )
                ),
                "label_value": (
                    status_to_label(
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
                "decision_source": (
                    "direct"
                ),
                "derived_from_children": "",
                "evidence_summary": (
                    evidence_summary
                ),
            }

    hierarchy = schema[
        "hierarchy"
    ]

    for case_key in sorted(
        report_cases
    ):
        for parent_target, child_targets in (
            hierarchy.items()
        ):
            if not child_targets:
                continue

            parent = decision_lookup[
                (
                    case_key,
                    parent_target,
                )
            ]

            child_rows = [
                decision_lookup[
                    (
                        case_key,
                        child_target,
                    )
                ]
                for child_target
                in child_targets
            ]

            positive_children = [
                child[
                    "target"
                ]
                for child in child_rows
                if child[
                    "status"
                ]
                == "present"
            ]

            uncertain_children = [
                child[
                    "target"
                ]
                for child in child_rows
                if child[
                    "status"
                ]
                in {
                    "uncertain",
                    "conflict",
                }
            ]

            if positive_children:
                parent[
                    "conflict_flag"
                ] = 0

                parent[
                    "status"
                ] = "present"

                parent[
                    "target_mask"
                ] = 1

                parent[
                    "label_value"
                ] = 1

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
                if parent[
                    "status"
                ] == "not_mentioned":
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
                        "decision_source"
                    ] = "hierarchy"

                    parent[
                        "derived_from_children"
                    ] = "|".join(
                        uncertain_children
                    )

                elif parent[
                    "status"
                ] == "absent":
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

    case_target = pd.DataFrame(
        list(
            decision_lookup.values()
        )
    )

    case_target = case_target.sort_values(
        [
            "case_key",
            "target",
        ]
    ).reset_index(
        drop=True
    )

    if len(
        case_target
    ) != EXPECTED_CASE_TARGET_ROWS:
        raise RuntimeError(
            f"Case-target rows="
            f"{len(case_target)}, "
            f"expected="
            f"{EXPECTED_CASE_TARGET_ROWS}"
        )

    case_target.to_csv(
        CASE_TARGET_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    base_columns = (
        report_manifest[
            [
                "case_key",
                "split",
            ]
        ]
        .sort_values(
            "case_key"
        )
        .reset_index(
            drop=True
        )
    )

    labels_wide = (
        case_target.pivot(
            index="case_key",
            columns="target",
            values="label_value",
        )
        .reindex(
            columns=active_targets
        )
        .reset_index()
    )

    labels_wide = base_columns.merge(
        labels_wide,
        on="case_key",
        how="left",
        validate="one_to_one",
    )

    labels_wide.to_csv(
        LABELS_WIDE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
        na_rep="",
    )

    status_wide = (
        case_target.pivot(
            index="case_key",
            columns="target",
            values="status",
        )
        .reindex(
            columns=active_targets
        )
        .reset_index()
    )

    status_wide = base_columns.merge(
        status_wide,
        on="case_key",
        how="left",
        validate="one_to_one",
    )

    status_wide.to_csv(
        STATUS_WIDE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    mask_wide = (
        case_target.pivot(
            index="case_key",
            columns="target",
            values="target_mask",
        )
        .reindex(
            columns=active_targets
        )
        .reset_index()
    )

    mask_wide = base_columns.merge(
        mask_wide,
        on="case_key",
        how="left",
        validate="one_to_one",
    )

    mask_wide.to_csv(
        MASK_WIDE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    legacy_long = legacy_labels[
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

    comparison = case_target.merge(
        legacy_long,
        on=[
            "case_key",
            "target",
        ],
        how="left",
        validate="one_to_one",
    )

    comparison[
        "legacy_label"
    ] = pd.to_numeric(
        comparison[
            "legacy_label"
        ],
        errors="coerce",
    )

    comparison[
        "new_label_numeric"
    ] = pd.to_numeric(
        comparison[
            "label_value"
        ],
        errors="coerce",
    )

    resolved_comparison = comparison[
        comparison[
            "target_mask"
        ]
        == 1
    ].copy()

    disagreement = resolved_comparison[
        resolved_comparison[
            "legacy_label"
        ]
        != resolved_comparison[
            "new_label_numeric"
        ]
    ].copy()

    disagreement.to_csv(
        DISAGREEMENT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    target_summary_rows = []

    for target_name in (
        active_targets
    ):
        target_df = case_target[
            case_target[
                "target"
            ]
            == target_name
        ]

        status_counts = (
            target_df[
                "status"
            ]
            .value_counts()
            .to_dict()
        )

        target_comparison = (
            resolved_comparison[
                resolved_comparison[
                    "target"
                ]
                == target_name
            ]
        )

        target_disagreement = (
            disagreement[
                disagreement[
                    "target"
                ]
                == target_name
            ]
        )

        resolved_count = int(
            len(
                target_comparison
            )
        )

        disagreement_count = int(
            len(
                target_disagreement
            )
        )

        agreement_rate = (
            (
                resolved_count
                - disagreement_count
            )
            / resolved_count
            if resolved_count
            else None
        )

        target_summary_rows.append(
            {
                "target": (
                    target_name
                ),
                "present": int(
                    status_counts.get(
                        "present",
                        0,
                    )
                ),
                "absent": int(
                    status_counts.get(
                        "absent",
                        0,
                    )
                ),
                "uncertain": int(
                    status_counts.get(
                        "uncertain",
                        0,
                    )
                ),
                "not_mentioned": int(
                    status_counts.get(
                        "not_mentioned",
                        0,
                    )
                ),
                "conflict": int(
                    status_counts.get(
                        "conflict",
                        0,
                    )
                ),
                "resolved_for_comparison": (
                    resolved_count
                ),
                "legacy_disagreements": (
                    disagreement_count
                ),
                "legacy_agreement_rate": (
                    agreement_rate
                ),
            }
        )

    target_summary = pd.DataFrame(
        target_summary_rows
    )

    target_summary.to_csv(
        TARGET_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    template_status_counts = (
        case_target.groupby(
            [
                "normalized_text_sha256",
                "target",
            ]
        )[
            "status"
        ]
        .nunique()
        .reset_index(
            name="unique_status_count"
        )
    )

    template_inconsistency = (
        template_status_counts[
            template_status_counts[
                "unique_status_count"
            ]
            > 1
        ]
    )

    template_inconsistency.to_csv(
        TEMPLATE_INCONSISTENCY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    mention_polarity_counts = (
        mentions[
            "polarity"
        ]
        .value_counts()
        .to_dict()
    )

    global_status_counts = (
        case_target[
            "status"
        ]
        .value_counts()
        .to_dict()
    )

    summary = {
        "version": (
            "phase4_v2_pilot_v6"
        ),
        "generated_utc": utc_now(),
        "status": (
            "PASSED"
            if len(
                template_inconsistency
            )
            == 0
            else "FAILED"
        ),
        "counts": {
            "reports": int(
                len(
                    report_manifest
                )
            ),
            "active_targets": int(
                len(
                    active_targets
                )
            ),
            "case_target_rows": int(
                len(
                    case_target
                )
            ),
            "mentions": int(
                len(
                    mentions
                )
            ),
            "mention_polarity_counts": {
                str(key): int(
                    value
                )
                for key, value
                in mention_polarity_counts.items()
            },
            "case_target_status_counts": {
                str(key): int(
                    value
                )
                for key, value
                in global_status_counts.items()
            },
            "resolved_case_targets": int(
                len(
                    resolved_comparison
                )
            ),
            "legacy_disagreements": int(
                len(
                    disagreement
                )
            ),
            "template_output_inconsistencies": int(
                len(
                    template_inconsistency
                )
            ),
        },
        "important_policy": {
            "not_mentioned_is_negative": False,
            "uncertain_is_trainable": False,
            "conflict_is_trainable": False,
            "report_text_is_model_input": False,
            "supervision_source": (
                "structured labels derived from "
                "expert-approved reports"
            ),
        },
        "outputs": {
            "mentions": str(
                MENTIONS_OUTPUT
            ),
            "case_target": str(
                CASE_TARGET_OUTPUT
            ),
            "labels_wide": str(
                LABELS_WIDE_OUTPUT
            ),
            "status_wide": str(
                STATUS_WIDE_OUTPUT
            ),
            "mask_wide": str(
                MASK_WIDE_OUTPUT
            ),
            "target_summary": str(
                TARGET_SUMMARY_OUTPUT
            ),
            "legacy_disagreements": str(
                DISAGREEMENT_OUTPUT
            ),
            "template_inconsistencies": str(
                TEMPLATE_INCONSISTENCY_OUTPUT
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
    print("=" * 80)
    print(
        " Phase 4 Weak Label v2 "
        "Extraction Pilot Summary"
    )
    print("=" * 80)
    print(
        f"Validation status              : "
        f"{summary['status']}"
    )
    print(
        f"Reports processed              : "
        f"{len(report_manifest)}"
    )
    print(
        f"Active targets                 : "
        f"{len(active_targets)}"
    )
    print(
        f"Case-target rows               : "
        f"{len(case_target)}"
    )
    print(
        f"Extracted mentions             : "
        f"{len(mentions)}"
    )
    print(
        f"Resolved case-targets          : "
        f"{len(resolved_comparison)}"
    )
    print(
        f"Legacy disagreements           : "
        f"{len(disagreement)}"
    )
    print(
        f"Template output inconsistencies: "
        f"{len(template_inconsistency)}"
    )
    print()
    print(
        f"Mentions : {MENTIONS_OUTPUT}"
    )
    print(
        f"Decisions: {CASE_TARGET_OUTPUT}"
    )
    print(
        f"Summary  : {SUMMARY_OUTPUT}"
    )
    print("=" * 80)

    if len(
        template_inconsistency
    ) > 0:
        raise RuntimeError(
            "Identical normalized reports produced "
            "different structured outputs."
        )

    print()
    print(
        "Phase 4 Weak Label v2 pilot "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
