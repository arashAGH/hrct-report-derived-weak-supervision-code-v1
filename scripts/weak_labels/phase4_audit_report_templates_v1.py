#!/usr/bin/env python3

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import json
import re

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

REPORT_MANIFEST = (
    PHASE4
    / "03_weak_label_v2"
    / "evidence"
    / "canonical_report_manifest_v1.csv"
)

LABELS_FILE = (
    PHASE4
    / "01_canonical_dataset"
    / "metadata"
    / "labels_structured.csv"
)

AUDIT_DIR = (
    PHASE4
    / "03_weak_label_v2"
    / "audits"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

GROUP_OUTPUT = (
    AUDIT_DIR
    / "report_template_groups_v1.csv"
)

CROSS_SPLIT_OUTPUT = (
    AUDIT_DIR
    / "report_template_cross_split_groups_v1.csv"
)

INCONSISTENCY_OUTPUT = (
    AUDIT_DIR
    / "report_template_label_inconsistencies_v1.csv"
)

TOP_EXAMPLES_OUTPUT = (
    AUDIT_DIR
    / "report_template_top_examples_v1.txt"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "report_template_audit_summary_v1.json"
)

EXPECTED_CASES = 1992
TOP_EXAMPLE_COUNT = 30


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def normalize_preview(text):
    text = text.replace(
        "\r",
        "\n",
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()[:700]


def main():
    print()
    print("=" * 76)
    print(
        " Phase 4 Report Template Audit v1"
    )
    print("=" * 76)

    reports = read_csv(
        REPORT_MANIFEST
    )

    labels = read_csv(
        LABELS_FILE
    )

    if len(reports) != EXPECTED_CASES:
        raise RuntimeError(
            f"Reports={len(reports)}, "
            f"expected={EXPECTED_CASES}"
        )

    if len(labels) != EXPECTED_CASES:
        raise RuntimeError(
            f"Labels={len(labels)}, "
            f"expected={EXPECTED_CASES}"
        )

    if reports["case_key"].duplicated().any():
        raise RuntimeError(
            "Duplicate case_key in report manifest."
        )

    if labels["case_key"].duplicated().any():
        raise RuntimeError(
            "Duplicate case_key in labels file."
        )

    label_columns = [
        column
        for column in labels.columns
        if column != "case_key"
    ]

    merged = reports.merge(
        labels,
        on="case_key",
        how="left",
        validate="one_to_one",
    )

    if merged[
        label_columns
    ].isna().any().any():
        raise RuntimeError(
            "Some report cases have no labels."
        )

    hash_column = (
        "normalized_text_sha256"
    )

    group_rows = []
    inconsistency_rows = []

    grouped = merged.groupby(
        hash_column,
        sort=False,
    )

    for group_number, (
        hash_value,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):
        split_counts = (
            group["split"]
            .value_counts()
            .to_dict()
        )

        inconsistent_labels = []

        for label in label_columns:
            unique_values = sorted(
                set(
                    group[label]
                    .astype(str)
                    .str.strip()
                )
            )

            if len(unique_values) > 1:
                inconsistent_labels.append(
                    label
                )

                inconsistency_rows.append(
                    {
                        "template_id": (
                            f"TEMPLATE_{group_number:04d}"
                        ),
                        "normalized_text_sha256": (
                            hash_value
                        ),
                        "group_size": int(
                            len(group)
                        ),
                        "label": label,
                        "observed_values": "|".join(
                            unique_values
                        ),
                        "case_keys": "|".join(
                            sorted(
                                group[
                                    "case_key"
                                ].astype(str)
                            )
                        ),
                    }
                )

        group_rows.append(
            {
                "template_id": (
                    f"TEMPLATE_{group_number:04d}"
                ),
                "normalized_text_sha256": (
                    hash_value
                ),
                "group_size": int(
                    len(group)
                ),
                "split_count": int(
                    group["split"].nunique()
                ),
                "train_cases": int(
                    split_counts.get(
                        "train",
                        0,
                    )
                ),
                "val_cases": int(
                    split_counts.get(
                        "val",
                        0,
                    )
                ),
                "test_cases": int(
                    split_counts.get(
                        "test",
                        0,
                    )
                ),
                "cross_split": bool(
                    group["split"].nunique()
                    > 1
                ),
                "label_consistent": bool(
                    len(
                        inconsistent_labels
                    )
                    == 0
                ),
                "inconsistent_label_count": int(
                    len(
                        inconsistent_labels
                    )
                ),
                "inconsistent_labels": "|".join(
                    inconsistent_labels
                ),
                "example_case_key": str(
                    group.iloc[0][
                        "case_key"
                    ]
                ),
                "example_report_path": str(
                    group.iloc[0][
                        "report_absolute_path"
                    ]
                ),
            }
        )

    groups = pd.DataFrame(
        group_rows
    ).sort_values(
        [
            "group_size",
            "template_id",
        ],
        ascending=[
            False,
            True,
        ],
    )

    inconsistencies = pd.DataFrame(
        inconsistency_rows,
        columns=[
            "template_id",
            "normalized_text_sha256",
            "group_size",
            "label",
            "observed_values",
            "case_keys",
        ],
    )

    cross_split = groups[
        groups["cross_split"]
    ].copy()

    groups.to_csv(
        GROUP_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    cross_split.to_csv(
        CROSS_SPLIT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    inconsistencies.to_csv(
        INCONSISTENCY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    example_sections = []

    for _, row in groups.head(
        TOP_EXAMPLE_COUNT
    ).iterrows():
        report_path = Path(
            row[
                "example_report_path"
            ]
        )

        text = report_path.read_text(
            encoding="utf-8-sig"
        )

        example_sections.append(
            "\n".join(
                [
                    "=" * 90,
                    (
                        f"TEMPLATE: "
                        f"{row['template_id']}"
                    ),
                    (
                        f"SIZE: "
                        f"{row['group_size']}"
                    ),
                    (
                        f"TRAIN/VAL/TEST: "
                        f"{row['train_cases']}/"
                        f"{row['val_cases']}/"
                        f"{row['test_cases']}"
                    ),
                    (
                        f"CROSS SPLIT: "
                        f"{row['cross_split']}"
                    ),
                    (
                        f"LABEL CONSISTENT: "
                        f"{row['label_consistent']}"
                    ),
                    (
                        f"INCONSISTENT LABELS: "
                        f"{row['inconsistent_labels']}"
                    ),
                    (
                        f"EXAMPLE CASE: "
                        f"{row['example_case_key']}"
                    ),
                    "-" * 90,
                    normalize_preview(
                        text
                    ),
                    "",
                ]
            )
        )

    TOP_EXAMPLES_OUTPUT.write_text(
        "\n".join(
            example_sections
        ),
        encoding="utf-8",
    )

    total_templates = int(
        len(groups)
    )

    singleton_templates = int(
        (
            groups["group_size"]
            == 1
        ).sum()
    )

    repeated_templates = int(
        (
            groups["group_size"]
            > 1
        ).sum()
    )

    cases_in_repeated_templates = int(
        groups.loc[
            groups["group_size"] > 1,
            "group_size",
        ].sum()
    )

    cross_split_templates = int(
        len(cross_split)
    )

    cases_in_cross_split_templates = int(
        cross_split[
            "group_size"
        ].sum()
    )

    inconsistent_templates = int(
        (
            ~groups[
                "label_consistent"
            ]
        ).sum()
    )

    largest_template_size = int(
        groups[
            "group_size"
        ].max()
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": "PASSED",
        "counts": {
            "reports": int(
                len(reports)
            ),
            "normalized_unique_templates": (
                total_templates
            ),
            "singleton_templates": (
                singleton_templates
            ),
            "repeated_templates": (
                repeated_templates
            ),
            "cases_in_repeated_templates": (
                cases_in_repeated_templates
            ),
            "cross_split_templates": (
                cross_split_templates
            ),
            "cases_in_cross_split_templates": (
                cases_in_cross_split_templates
            ),
            "templates_with_label_inconsistency": (
                inconsistent_templates
            ),
            "label_inconsistency_records": int(
                len(inconsistencies)
            ),
            "largest_template_size": (
                largest_template_size
            ),
        },
        "largest_templates": (
            groups.head(20)[
                [
                    "template_id",
                    "group_size",
                    "train_cases",
                    "val_cases",
                    "test_cases",
                    "cross_split",
                    "label_consistent",
                    "inconsistent_labels",
                ]
            ].to_dict(
                orient="records"
            )
        ),
        "outputs": {
            "template_groups": str(
                GROUP_OUTPUT
            ),
            "cross_split_groups": str(
                CROSS_SPLIT_OUTPUT
            ),
            "label_inconsistencies": str(
                INCONSISTENCY_OUTPUT
            ),
            "top_examples": str(
                TOP_EXAMPLES_OUTPUT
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
    print("=" * 76)
    print(
        " Phase 4 Report Template Audit Summary"
    )
    print("=" * 76)
    print(
        f"Reports                         : "
        f"{len(reports)}"
    )
    print(
        f"Normalized unique templates     : "
        f"{total_templates}"
    )
    print(
        f"Singleton templates             : "
        f"{singleton_templates}"
    )
    print(
        f"Repeated templates              : "
        f"{repeated_templates}"
    )
    print(
        f"Cases in repeated templates     : "
        f"{cases_in_repeated_templates}"
    )
    print(
        f"Cross-split templates           : "
        f"{cross_split_templates}"
    )
    print(
        f"Cases in cross-split templates  : "
        f"{cases_in_cross_split_templates}"
    )
    print(
        f"Largest template size           : "
        f"{largest_template_size}"
    )
    print(
        f"Inconsistent label templates    : "
        f"{inconsistent_templates}"
    )
    print(
        f"Label inconsistency records     : "
        f"{len(inconsistencies)}"
    )
    print()
    print(
        f"Groups  : {GROUP_OUTPUT}"
    )
    print(
        f"Examples: {TOP_EXAMPLES_OUTPUT}"
    )
    print(
        f"Summary : {SUMMARY_OUTPUT}"
    )
    print("=" * 76)
    print()
    print(
        "Phase 4 report template audit "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
