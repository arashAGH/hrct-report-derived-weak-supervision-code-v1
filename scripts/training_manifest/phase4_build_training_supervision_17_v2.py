#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import tempfile

import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

MANIFEST_ROOT = (
    PHASE4
    / "04_training_manifest"
)

INPUT_CSV = (
    MANIFEST_ROOT
    / "phase4_training_manifest_17_v1.csv"
)

INPUT_JSONL = (
    MANIFEST_ROOT
    / "phase4_training_manifest_17_v1.jsonl"
)

INPUT_VALIDATION = (
    MANIFEST_ROOT
    / "phase4_training_manifest_validation_v1.json"
)

INPUT_CHECKSUMS = (
    MANIFEST_ROOT
    / "phase4_training_manifest_sha256_v1.csv"
)

OUTPUT_ROOT = (
    MANIFEST_ROOT
    / "supervision_v2"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_CSV = (
    OUTPUT_ROOT
    / "phase4_training_supervision_17_v2.csv"
)

OUTPUT_JSONL = (
    OUTPUT_ROOT
    / "phase4_training_supervision_17_v2.jsonl"
)

ADJUSTMENTS_CSV = (
    OUTPUT_ROOT
    / "phase4_training_supervision_adjustments_v2.csv"
)

TARGET_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "phase4_training_supervision_target_summary_v2.csv"
)

POLICY_CSV = (
    OUTPUT_ROOT
    / "phase4_training_supervision_policy_v2.csv"
)

VALIDATION_JSON = (
    OUTPUT_ROOT
    / "phase4_training_supervision_validation_v2.json"
)

CHECKSUM_CSV = (
    OUTPUT_ROOT
    / "phase4_training_supervision_sha256_v2.csv"
)

CURRENT_POINTER = (
    OUTPUT_ROOT
    / "CURRENT_TRAINING_SUPERVISION_17.json"
)


EXPECTED_CASES = 1992

EXPECTED_SPLITS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

PARENT_ABSENCE_RULES = {
    "parenchymal_abnormality": [
        "ground_glass_opacity",
        "reticulation_or_fibrosis",
        "honeycombing",
        "consolidation",
        "atelectasis",
    ],
}

PRIMARY_TARGETS = {
    "ground_glass_opacity",
    "reticulation_or_fibrosis",
}


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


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


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def atomic_write_text(
    path: Path,
    text: str,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )

        temporary_file.write(
            text
        )

    os.replace(
        temporary_path,
        path,
    )


def atomic_write_json(
    path: Path,
    value,
):
    atomic_write_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )


def canonical_text(value):
    if pd.isna(value):
        return ""

    value = str(
        value
    ).strip()

    if value.lower() in {
        "",
        "nan",
        "none",
        "<na>",
        "null",
    }:
        return ""

    return value


def canonical_int_or_none(value):
    value = canonical_text(
        value
    )

    if value == "":
        return None

    numeric = float(
        value
    )

    if not numeric.is_integer():
        raise ValueError(
            f"Expected integer-like value: {value}"
        )

    return int(
        numeric
    )


def verify_input_checksums():
    checksums = read_csv(
        INPUT_CHECKSUMS
    )

    expected = {
        row["filename"]: row["sha256"]
        for _, row in checksums.iterrows()
    }

    for path in [
        INPUT_CSV,
        INPUT_JSONL,
        INPUT_VALIDATION,
    ]:
        if path.name not in expected:
            raise RuntimeError(
                f"Missing checksum record: {path.name}"
            )

        actual = sha256_file(
            path
        )

        if actual != expected[
            path.name
        ]:
            raise RuntimeError(
                f"Input file checksum mismatch: {path}"
            )


def make_source(
    status,
    mask,
):
    mask_value = canonical_int_or_none(
        mask
    )

    status = canonical_text(
        status
    )

    if mask_value == 1:
        return "canonical_v6"

    return (
        "canonical_masked:"
        + status
    )


def make_target_summary(
    data,
    target_order,
):
    rows = []

    for target in target_order:
        for split in [
            "all",
            "train",
            "val",
            "test",
        ]:
            if split == "all":
                subset = data
            else:
                subset = data[
                    data["split"]
                    == split
                ]

            label_column = (
                f"train_label__{target}"
            )

            mask_column = (
                f"train_mask__{target}"
            )

            status_column = (
                f"train_status__{target}"
            )

            labels = pd.to_numeric(
                subset[
                    label_column
                ],
                errors="coerce",
            )

            masks = pd.to_numeric(
                subset[
                    mask_column
                ],
                errors="raise",
            )

            trainable = (
                masks == 1
            )

            positives = int(
                (
                    trainable
                    & (
                        labels == 1
                    )
                ).sum()
            )

            negatives = int(
                (
                    trainable
                    & (
                        labels == 0
                    )
                ).sum()
            )

            status_counts = (
                subset[
                    status_column
                ]
                .value_counts()
                .to_dict()
            )

            rows.append(
                {
                    "target": target,
                    "split": split,
                    "cases": int(
                        len(subset)
                    ),
                    "trainable_positive": positives,
                    "trainable_negative": negatives,
                    "trainable_total": (
                        positives
                        + negatives
                    ),
                    "masked": int(
                        (
                            masks == 0
                        ).sum()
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
                    "conflict": int(
                        status_counts.get(
                            "conflict",
                            0,
                        )
                    ),
                    "not_mentioned": int(
                        status_counts.get(
                            "not_mentioned",
                            0,
                        )
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


def make_policy(
    target_summary,
    target_order,
):
    summaries = {}

    for split in [
        "all",
        "train",
        "val",
        "test",
    ]:
        summaries[
            split
        ] = (
            target_summary[
                target_summary["split"]
                == split
            ]
            .set_index(
                "target"
            )
        )

    rows = []

    for target in target_order:
        counts = {}

        for split in [
            "all",
            "train",
            "val",
            "test",
        ]:
            counts[
                f"{split}_positive"
            ] = int(
                summaries[
                    split
                ].loc[
                    target,
                    "trainable_positive",
                ]
            )

            counts[
                f"{split}_negative"
            ] = int(
                summaries[
                    split
                ].loc[
                    target,
                    "trainable_negative",
                ]
            )

        train_positive = counts[
            "train_positive"
        ]

        train_negative = counts[
            "train_negative"
        ]

        val_positive = counts[
            "val_positive"
        ]

        val_negative = counts[
            "val_negative"
        ]

        test_positive = counts[
            "test_positive"
        ]

        test_negative = counts[
            "test_negative"
        ]

        if (
            train_positive > 0
            and train_negative > 0
        ):
            loss_mode = "masked_bce"

        elif (
            train_positive > 0
            and train_negative == 0
        ):
            loss_mode = "positive_unlabeled"

        else:
            loss_mode = "inactive"

        if target in PRIMARY_TARGETS:
            evaluation_role = "primary"

        elif counts[
            "all_positive"
        ] < 10:
            evaluation_role = (
                "very_low_prevalence_exploratory"
            )

        else:
            evaluation_role = "secondary"

        validation_calibration_allowed = int(
            loss_mode == "masked_bce"
            and val_positive > 0
            and val_negative > 0
        )

        test_metric_allowed = int(
            test_positive > 0
            and test_negative > 0
        )

        rows.append(
            {
                "target": target,
                **counts,
                "loss_mode": loss_mode,
                "evaluation_role": (
                    evaluation_role
                ),
                "validation_calibration_allowed": (
                    validation_calibration_allowed
                ),
                "test_metric_allowed": (
                    test_metric_allowed
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def main():
    print()
    print("=" * 100)
    print(
        " Phase 4 Training Supervision 17-Target v2"
    )
    print("=" * 100)

    generated_utc = utc_now()

    verify_input_checksums()

    validation_v1 = read_json(
        INPUT_VALIDATION
    )

    if (
        validation_v1.get("status")
        != "PASSED"
    ):
        raise RuntimeError(
            "Input training manifest is not PASSED."
        )

    target_order = validation_v1[
        "target_order"
    ]

    data = read_csv(
        INPUT_CSV
    )

    original_columns = list(
        data.columns
    )

    if len(data) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} cases; "
            f"found {len(data)}"
        )

    split_counts = (
        data[
            "split"
        ]
        .value_counts()
        .to_dict()
    )

    if split_counts != EXPECTED_SPLITS:
        raise RuntimeError(
            f"Unexpected split counts: {split_counts}"
        )

    for target in target_order:
        required_columns = [
            f"label__{target}",
            f"mask__{target}",
            f"status__{target}",
        ]

        missing = [
            column
            for column in required_columns
            if column not in data.columns
        ]

        if missing:
            raise RuntimeError(
                f"Missing canonical columns for "
                f"{target}: {missing}"
            )

        data[
            f"train_label__{target}"
        ] = data[
            f"label__{target}"
        ]

        data[
            f"train_mask__{target}"
        ] = data[
            f"mask__{target}"
        ]

        data[
            f"train_status__{target}"
        ] = data[
            f"status__{target}"
        ]

        data[
            f"train_source__{target}"
        ] = [
            make_source(
                status=status,
                mask=mask,
            )
            for status, mask in zip(
                data[
                    f"status__{target}"
                ],
                data[
                    f"mask__{target}"
                ],
            )
        ]

    adjustments = []
    contradictions = []

    for parent, children in (
        PARENT_ABSENCE_RULES.items()
    ):
        parent_status_column = (
            f"status__{parent}"
        )

        parent_absent = (
            data[
                parent_status_column
            ]
            == "absent"
        )

        for child in children:
            child_status_column = (
                f"status__{child}"
            )

            unsafe = (
                parent_absent
                & data[
                    child_status_column
                ].isin(
                    [
                        "present",
                        "uncertain",
                        "conflict",
                    ]
                )
            )

            for index in data[
                unsafe
            ].index:
                contradictions.append(
                    {
                        "case_key": data.at[
                            index,
                            "case_key",
                        ],
                        "parent": parent,
                        "parent_status": "absent",
                        "child": child,
                        "child_status": data.at[
                            index,
                            child_status_column,
                        ],
                    }
                )

            derive_mask = (
                parent_absent
                & (
                    data[
                        child_status_column
                    ]
                    == "not_mentioned"
                )
            )

            for index in data[
                derive_mask
            ].index:
                adjustments.append(
                    {
                        "case_key": data.at[
                            index,
                            "case_key",
                        ],
                        "split": data.at[
                            index,
                            "split",
                        ],
                        "target": child,
                        "old_status": data.at[
                            index,
                            child_status_column,
                        ],
                        "old_label": data.at[
                            index,
                            f"label__{child}",
                        ],
                        "old_mask": data.at[
                            index,
                            f"mask__{child}",
                        ],
                        "new_status": "absent",
                        "new_label": 0,
                        "new_mask": 1,
                        "source_parent": parent,
                        "rule": (
                            "child_absent_when_parent_absent"
                        ),
                    }
                )

            data.loc[
                derive_mask,
                f"train_label__{child}",
            ] = "0"

            data.loc[
                derive_mask,
                f"train_mask__{child}",
            ] = "1"

            data.loc[
                derive_mask,
                f"train_status__{child}",
            ] = "absent"

            data.loc[
                derive_mask,
                f"train_source__{child}",
            ] = (
                "derived_parent_absent:"
                + parent
            )

    if contradictions:
        raise RuntimeError(
            "Parent-absence contradictions detected: "
            + json.dumps(
                contradictions[:20],
                ensure_ascii=False,
            )
        )

    canonical_after = data[
        original_columns
    ]

    canonical_before = read_csv(
        INPUT_CSV
    )[
        original_columns
    ]

    if not canonical_after.equals(
        canonical_before
    ):
        raise RuntimeError(
            "Canonical manifest columns were modified."
        )

    adjustment_data = pd.DataFrame(
        adjustments
    )

    data.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    adjustment_data.to_csv(
        ADJUSTMENTS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    target_summary = make_target_summary(
        data=data,
        target_order=target_order,
    )

    target_summary.to_csv(
        TARGET_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    policy = make_policy(
        target_summary=target_summary,
        target_order=target_order,
    )

    policy.to_csv(
        POLICY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    row_lookup = data.set_index(
        "case_key"
    )

    jsonl_lines = []
    input_jsonl_cases = []

    with INPUT_JSONL.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line in file_object:
            if not line.strip():
                continue

            record = json.loads(
                line
            )

            case_key = record[
                "case_key"
            ]

            input_jsonl_cases.append(
                case_key
            )

            row = row_lookup.loc[
                case_key
            ]

            labels = {}
            masks = {}
            statuses = {}
            sources = {}

            for target in target_order:
                label = canonical_int_or_none(
                    row[
                        f"train_label__{target}"
                    ]
                )

                mask = canonical_int_or_none(
                    row[
                        f"train_mask__{target}"
                    ]
                )

                if mask not in {
                    0,
                    1,
                }:
                    raise RuntimeError(
                        f"Invalid mask for "
                        f"{case_key}/{target}: {mask}"
                    )

                if (
                    mask == 0
                    and label is not None
                ):
                    raise RuntimeError(
                        f"Masked label is not empty for "
                        f"{case_key}/{target}"
                    )

                labels[
                    target
                ] = label

                masks[
                    target
                ] = mask

                statuses[
                    target
                ] = canonical_text(
                    row[
                        f"train_status__{target}"
                    ]
                )

                sources[
                    target
                ] = canonical_text(
                    row[
                        f"train_source__{target}"
                    ]
                )

            record[
                "training_supervision"
            ] = {
                "version": (
                    "phase4_training_supervision_17_v2"
                ),
                "target_order": target_order,
                "labels": labels,
                "masks": masks,
                "statuses": statuses,
                "sources": sources,
            }

            jsonl_lines.append(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(
                        ",",
                        ":",
                    ),
                )
            )

    if len(input_jsonl_cases) != EXPECTED_CASES:
        raise RuntimeError(
            "Unexpected JSONL case count."
        )

    if input_jsonl_cases != data[
        "case_key"
    ].tolist():
        raise RuntimeError(
            "CSV/JSONL case order mismatch."
        )

    atomic_write_text(
        OUTPUT_JSONL,
        "\n".join(
            jsonl_lines
        )
        + "\n",
    )

    all_summary = target_summary[
        target_summary["split"]
        == "all"
    ].set_index(
        "target"
    )

    ggo_negative = int(
        all_summary.loc[
            "ground_glass_opacity",
            "trainable_negative",
        ]
    )

    ggo_positive = int(
        all_summary.loc[
            "ground_glass_opacity",
            "trainable_positive",
        ]
    )

    retic_negative = int(
        all_summary.loc[
            "reticulation_or_fibrosis",
            "trainable_negative",
        ]
    )

    if ggo_positive != 1020:
        raise RuntimeError(
            f"Unexpected GGO positive count: "
            f"{ggo_positive}"
        )

    if ggo_negative <= 0:
        raise RuntimeError(
            "GGO still has no training negatives."
        )

    if retic_negative <= 2:
        raise RuntimeError(
            "Reticulation/fibrosis negative "
            "propagation did not occur."
        )

    policy_lookup = policy.set_index(
        "target"
    )

    for primary_target in (
        PRIMARY_TARGETS
    ):
        if (
            policy_lookup.loc[
                primary_target,
                "loss_mode",
            ]
            != "masked_bce"
        ):
            raise RuntimeError(
                f"Primary target is not BCE-trainable: "
                f"{primary_target}"
            )

    output_files = [
        OUTPUT_CSV,
        OUTPUT_JSONL,
        ADJUSTMENTS_CSV,
        TARGET_SUMMARY_CSV,
        POLICY_CSV,
    ]

    output_hashes = {
        path.name: sha256_file(
            path
        )
        for path in output_files
    }

    validation = {
        "version": (
            "phase4_training_supervision_17_v2"
        ),
        "generated_utc": generated_utc,
        "status": "PASSED",
        "issues": [],
        "canonical_manifest_modified": False,
        "counts": {
            "cases": int(
                len(data)
            ),
            "targets": int(
                len(target_order)
            ),
            "adjustments": int(
                len(adjustment_data)
            ),
            "contradictions": int(
                len(contradictions)
            ),
            "split_counts": {
                key: int(value)
                for key, value
                in split_counts.items()
            },
            "ggo_positive": ggo_positive,
            "ggo_negative": ggo_negative,
            "reticulation_or_fibrosis_negative": (
                retic_negative
            ),
        },
        "safe_parent_absence_rules": (
            PARENT_ABSENCE_RULES
        ),
        "target_order": target_order,
        "training_policy": {
            row["target"]: {
                "loss_mode": row[
                    "loss_mode"
                ],
                "evaluation_role": row[
                    "evaluation_role"
                ],
                "all_positive": int(
                    row[
                        "all_positive"
                    ]
                ),
                "all_negative": int(
                    row[
                        "all_negative"
                    ]
                ),
                "train_positive": int(
                    row[
                        "train_positive"
                    ]
                ),
                "train_negative": int(
                    row[
                        "train_negative"
                    ]
                ),
                "val_positive": int(
                    row[
                        "val_positive"
                    ]
                ),
                "val_negative": int(
                    row[
                        "val_negative"
                    ]
                ),
                "test_positive": int(
                    row[
                        "test_positive"
                    ]
                ),
                "test_negative": int(
                    row[
                        "test_negative"
                    ]
                ),
                "validation_calibration_allowed": bool(
                    int(
                        row[
                            "validation_calibration_allowed"
                        ]
                    )
                ),
                "test_metric_allowed": bool(
                    int(
                        row[
                            "test_metric_allowed"
                        ]
                    )
                ),
            }
            for _, row in policy.iterrows()
        },
        "outputs": {
            "csv": str(
                OUTPUT_CSV
            ),
            "jsonl": str(
                OUTPUT_JSONL
            ),
            "adjustments": str(
                ADJUSTMENTS_CSV
            ),
            "target_summary": str(
                TARGET_SUMMARY_CSV
            ),
            "policy": str(
                POLICY_CSV
            ),
        },
        "sha256": output_hashes,
    }

    atomic_write_json(
        VALIDATION_JSON,
        validation,
    )

    checksum_paths = [
        *output_files,
        VALIDATION_JSON,
    ]

    checksum_rows = []

    for path in checksum_paths:
        checksum_rows.append(
            {
                "filename": path.name,
                "absolute_path": str(
                    path
                ),
                "size_bytes": int(
                    path.stat().st_size
                ),
                "sha256": sha256_file(
                    path
                ),
            }
        )

    pd.DataFrame(
        checksum_rows
    ).to_csv(
        CHECKSUM_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    pointer = {
        "version": (
            "phase4_training_supervision_17_v2"
        ),
        "status": "PASSED",
        "generated_utc": generated_utc,
        "csv": str(
            OUTPUT_CSV
        ),
        "jsonl": str(
            OUTPUT_JSONL
        ),
        "validation": str(
            VALIDATION_JSON
        ),
        "policy": str(
            POLICY_CSV
        ),
        "canonical_training_manifest": str(
            INPUT_CSV
        ),
    }

    atomic_write_json(
        CURRENT_POINTER,
        pointer,
    )

    print()
    print("=" * 100)
    print(
        " Training Supervision v2 Summary"
    )
    print("=" * 100)
    print(
        "Validation status                  : PASSED"
    )
    print(
        f"Cases                              : "
        f"{len(data)}"
    )
    print(
        f"Targets                            : "
        f"{len(target_order)}"
    )
    print(
        f"Safe derived-negative adjustments  : "
        f"{len(adjustment_data)}"
    )
    print(
        f"Parent/child contradictions        : "
        f"{len(contradictions)}"
    )
    print(
        f"GGO trainable positive             : "
        f"{ggo_positive}"
    )
    print(
        f"GGO trainable negative             : "
        f"{ggo_negative}"
    )
    print(
        f"Reticulation/fibrosis negatives    : "
        f"{retic_negative}"
    )
    print(
        "Canonical v1 columns modified      : 0"
    )
    print()
    print(f"CSV        : {OUTPUT_CSV}")
    print(f"JSONL      : {OUTPUT_JSONL}")
    print(f"Adjustments: {ADJUSTMENTS_CSV}")
    print(f"Summary    : {TARGET_SUMMARY_CSV}")
    print(f"Policy     : {POLICY_CSV}")
    print(f"Validation : {VALIDATION_JSON}")
    print(f"Checksums  : {CHECKSUM_CSV}")
    print(f"Pointer    : {CURRENT_POINTER}")
    print("=" * 100)


if __name__ == "__main__":
    main()
