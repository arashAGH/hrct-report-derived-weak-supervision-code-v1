#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import json
import os

import pandas as pd


EXPECTED_UNITS = 411
EXPECTED_SOURCE_CASES = 410
EXPECTED_TARGETS = 17


TARGETS = [
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
    "parenchymal_abnormality",
    "airway_abnormality",
    "attenuation_abnormality",
    "nodular_abnormality",
    "pleural_or_mediastinal_abnormality",
    "extra_pulmonary_report_abnormality",
    "honeycombing",
    "consolidation",
    "bronchiectasis",
    "emphysema",
    "nodule_or_mass",
    "pleural_effusion",
    "lymphadenopathy",
    "atelectasis",
    "mosaic_attenuation",
]


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def require_env(name):

    value = os.environ.get(name)

    if not value:
        raise RuntimeError(
            f"Required environment variable missing: {name}"
        )

    return Path(value)


def main():

    label_source = require_env(
        "HRCT_EV1_LABEL_SOURCE"
    )


    output_root = require_env(
        "HRCT_EV1_OUTPUT_ROOT"
    )


    output_root.mkdir(
        parents=True,
        exist_ok=True
    )


    print("=" * 100)
    print("EV1 STANDARDIZED WEAK LABEL BUILDER")
    print("=" * 100)

    print("Input:")
    print(label_source)

    print()
    print("Output:")
    print(output_root)


    df = pd.read_csv(
        label_source,
        encoding="utf-8-sig"
    )


    required_columns = [
        "output_unit_key",
        "source_case_key",
        "target",
        "label_value",
        "status",
        "decision_source",
    ]


    missing = [
        c
        for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}"
        )


    units = df.output_unit_key.nunique()
    cases = df.source_case_key.nunique()
    targets = df.target.nunique()


    print()
    print("UNITS:", units)
    print("SOURCE CASES:", cases)
    print("TARGETS:", targets)


    if units != EXPECTED_UNITS:
        raise RuntimeError(
            f"Expected {EXPECTED_UNITS} units, got {units}"
        )

    if cases != EXPECTED_SOURCE_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_SOURCE_CASES} cases, got {cases}"
        )

    if targets != EXPECTED_TARGETS:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGETS} targets, got {targets}"
        )


    observed_targets = sorted(
        df.target.unique()
    )

    if observed_targets != sorted(TARGETS):
        raise RuntimeError(
            "Target ontology mismatch"
        )


    labels_out = (
        output_root
        /
        "EV1_labels_17_standardized_v1.csv"
    )


    status_out = (
        output_root
        /
        "EV1_label_status_17_standardized_v1.csv"
    )


    df.to_csv(
        labels_out,
        index=False
    )


    df[
        [
            "output_unit_key",
            "source_case_key",
            "target",
            "status",
            "decision_source",
        ]
    ].to_csv(
        status_out,
        index=False
    )


    summary = {

        "created": utc_now(),

        "input":
            str(label_source),

        "analytic_units":
            int(units),

        "source_cases":
            int(cases),

        "targets":
            int(targets),

        "target_schema":
            TARGETS,

        "outputs":[
            str(labels_out),
            str(status_out),
        ],

        "validation":
        {
            "unit_count":
                True,

            "case_count":
                True,

            "target_count":
                True,

            "ontology_match":
                True
        }
    }


    summary_path = (
        output_root
        /
        "EV1_standardized_weak_label_summary_v1.json"
    )


    summary_path.write_text(
        json.dumps(
            summary,
            indent=2
        ),
        encoding="utf-8"
    )


    print()
    print("=" * 100)
    print("PASS: EV1 STANDARDIZED WEAK LABEL BUILD COMPLETE")
    print("=" * 100)

    print(summary_path)


if __name__ == "__main__":
    main()
