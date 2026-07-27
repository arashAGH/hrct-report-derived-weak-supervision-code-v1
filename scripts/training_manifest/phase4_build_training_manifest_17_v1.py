#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
import tempfile

import numpy as np
import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

WEAK_LABEL_ROOT = (
    PHASE4
    / "03_weak_label_v2"
)

RELEASE_POINTER = (
    WEAK_LABEL_ROOT
    / "releases"
    / "CURRENT_CANONICAL_WEAK_LABELS.json"
)

IMAGE_CACHE_ROOT = (
    PHASE4
    / "02_trainready_dataset"
    / "hu_slices_384"
    / "cases"
)

IMAGE_BUILD_SUMMARY = (
    PHASE4
    / "02_trainready_dataset"
    / "audits"
    / "hu384_full_v1"
    / "hu384_full_build_summary_v1.json"
)

OUTPUT_ROOT = (
    PHASE4
    / "04_training_manifest"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

MANIFEST_CSV = (
    OUTPUT_ROOT
    / "phase4_training_manifest_17_v1.csv"
)

MANIFEST_JSONL = (
    OUTPUT_ROOT
    / "phase4_training_manifest_17_v1.jsonl"
)

TARGET_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "phase4_training_manifest_target_summary_v1.csv"
)

SPLIT_SUMMARY_CSV = (
    OUTPUT_ROOT
    / "phase4_training_manifest_split_summary_v1.csv"
)

CASE_INVENTORY_CSV = (
    OUTPUT_ROOT
    / "phase4_training_manifest_case_inventory_v1.csv"
)

VALIDATION_JSON = (
    OUTPUT_ROOT
    / "phase4_training_manifest_validation_v1.json"
)

CHECKSUM_CSV = (
    OUTPUT_ROOT
    / "phase4_training_manifest_sha256_v1.csv"
)

CURRENT_POINTER = (
    OUTPUT_ROOT
    / "CURRENT_TRAINING_MANIFEST_17.json"
)


EXPECTED_CASES = 1992

EXPECTED_SPLITS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_TARGETS = 17
EXPECTED_SLICES = 77756
EXPECTED_HEIGHT = 384
EXPECTED_WIDTH = 384
EXPECTED_DTYPE = "int16"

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

SUPPORTED_IMAGE_EXTENSIONS = {
    ".npy",
    ".npz",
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
            f"Required JSON does not exist: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required CSV does not exist: {path}"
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


def canonical_numeric(value):
    text = canonical_text(
        value
    )

    if text == "":
        return None

    numeric = float(
        text
    )

    if numeric.is_integer():
        return int(
            numeric
        )

    return numeric


def natural_sort_key(path: Path):
    pieces = re.split(
        r"(\d+)",
        path.name.lower(),
    )

    output = []

    for piece in pieces:
        if piece.isdigit():
            output.append(
                (
                    0,
                    int(piece),
                )
            )
        else:
            output.append(
                (
                    1,
                    piece,
                )
            )

    return output


def relative_or_absolute(
    path: Path,
    root: Path,
):
    try:
        return path.relative_to(
            root
        ).as_posix()
    except ValueError:
        return str(
            path
        )


def verify_release_checksums(
    release_root: Path,
):
    checksum_file = (
        release_root
        / "SHA256SUMS.txt"
    )

    if not checksum_file.exists():
        raise FileNotFoundError(
            checksum_file
        )

    issues = []

    checked = 0

    for line in checksum_file.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        expected, relative = line.split(
            "  ",
            1,
        )

        path = (
            release_root
            / relative
        )

        if not path.exists():
            issues.append(
                f"missing:{relative}"
            )

            continue

        actual = sha256_file(
            path
        )

        checked += 1

        if actual != expected:
            issues.append(
                f"checksum:{relative}"
            )

    if issues:
        raise RuntimeError(
            "Canonical release checksum failure: "
            + " | ".join(
                issues
            )
        )

    return checked


def resolve_canonical_release():
    pointer = read_json(
        RELEASE_POINTER
    )

    if (
        pointer.get("status")
        != "CANONICAL"
    ):
        raise RuntimeError(
            "Weak-label pointer is not CANONICAL."
        )

    release_root = Path(
        pointer[
            "release_root"
        ]
    )

    if not release_root.exists():
        raise FileNotFoundError(
            release_root
        )

    lock_manifest_path = Path(
        pointer[
            "lock_manifest"
        ]
    )

    if not lock_manifest_path.exists():
        raise FileNotFoundError(
            lock_manifest_path
        )

    actual_lock_hash = sha256_file(
        lock_manifest_path
    )

    expected_lock_hash = pointer[
        "lock_manifest_sha256"
    ]

    if (
        actual_lock_hash
        != expected_lock_hash
    ):
        raise RuntimeError(
            "LOCK_MANIFEST hash does not match "
            "the canonical pointer."
        )

    checked_release_files = (
        verify_release_checksums(
            release_root
        )
    )

    lock_manifest = read_json(
        lock_manifest_path
    )

    canonical_inputs = read_json(
        release_root
        / "CANONICAL_INPUTS.json"
    )

    if (
        lock_manifest.get(
            "release_status"
        )
        != "CANONICAL"
    ):
        raise RuntimeError(
            "LOCK_MANIFEST is not CANONICAL."
        )

    if (
        canonical_inputs.get(
            "release_status"
        )
        != "CANONICAL"
    ):
        raise RuntimeError(
            "CANONICAL_INPUTS is not CANONICAL."
        )

    return {
        "pointer": pointer,
        "release_root": release_root,
        "lock_manifest": lock_manifest,
        "canonical_inputs": canonical_inputs,
        "release_files_checked": (
            checked_release_files
        ),
    }


def recursive_values(
    value,
    prefix="",
):
    output = []

    if isinstance(
        value,
        dict,
    ):
        for key, child in value.items():
            child_prefix = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            output.extend(
                recursive_values(
                    child,
                    child_prefix,
                )
            )

    elif isinstance(
        value,
        list,
    ):
        for index, child in enumerate(
            value
        ):
            child_prefix = (
                f"{prefix}[{index}]"
            )

            output.extend(
                recursive_values(
                    child,
                    child_prefix,
                )
            )

    else:
        output.append(
            (
                prefix,
                value,
            )
        )

    return output


def find_summary_value(
    summary,
    key_fragments,
):
    key_fragments = [
        fragment.lower()
        for fragment in key_fragments
    ]

    for key, value in recursive_values(
        summary
    ):
        lowered = key.lower()

        if all(
            fragment in lowered
            for fragment
            in key_fragments
        ):
            return value

    return None


def validate_image_build_summary():
    summary = read_json(
        IMAGE_BUILD_SUMMARY
    )

    status = find_summary_value(
        summary,
        [
            "status",
        ],
    )

    if status is None:
        status = find_summary_value(
            summary,
            [
                "build",
                "status",
            ],
        )

    status_text = str(
        status
    ).upper()

    if (
        "PASS" not in status_text
        and status is not True
    ):
        raise RuntimeError(
            "HU 384 full-build summary is not PASSED."
        )

    successful_cases = find_summary_value(
        summary,
        [
            "successful",
            "cases",
        ],
    )

    successful_slices = find_summary_value(
        summary,
        [
            "successful",
            "real",
            "slices",
        ],
    )

    if successful_cases is not None:
        if int(
            successful_cases
        ) != EXPECTED_CASES:
            raise RuntimeError(
                "Unexpected successful case count in "
                "HU 384 build summary."
            )

    if successful_slices is not None:
        if int(
            successful_slices
        ) != EXPECTED_SLICES:
            raise RuntimeError(
                "Unexpected successful slice count in "
                "HU 384 build summary."
            )

    return summary


def find_image_files(
    case_directory: Path,
):
    files = [
        path
        for path in case_directory.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_IMAGE_EXTENSIONS
        )
    ]

    return sorted(
        files,
        key=natural_sort_key,
    )


def inspect_npy_file(
    path: Path,
):
    array = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    return {
        "shape": tuple(
            int(value)
            for value in array.shape
        ),
        "dtype": str(
            array.dtype
        ),
    }


def inspect_npz_file(
    path: Path,
):
    with np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    ) as archive:
        candidate_keys = []

        for key in archive.files:
            array = archive[
                key
            ]

            if (
                array.ndim == 2
                and tuple(
                    array.shape
                )
                == (
                    EXPECTED_HEIGHT,
                    EXPECTED_WIDTH,
                )
            ):
                candidate_keys.append(
                    key
                )

        if len(candidate_keys) != 1:
            raise RuntimeError(
                f"Expected exactly one 384x384 array "
                f"inside {path}; found "
                f"{candidate_keys}"
            )

        key = candidate_keys[0]
        array = archive[key]

        return {
            "shape": tuple(
                int(value)
                for value in array.shape
            ),
            "dtype": str(
                array.dtype
            ),
            "npz_key": key,
        }


def inspect_image_file(
    path: Path,
):
    suffix = path.suffix.lower()

    if suffix == ".npy":
        return inspect_npy_file(
            path
        )

    if suffix == ".npz":
        return inspect_npz_file(
            path
        )

    raise RuntimeError(
        f"Unsupported image extension: {path}"
    )


def inspect_case_images(
    case_key: str,
    split: str,
):
    if split not in EXPECTED_SPLITS:
        raise RuntimeError(
            f"Unexpected split for {case_key}: {split}"
        )

    volume_path = (
        IMAGE_CACHE_ROOT
        / split
        / f"{case_key}.npy"
    )

    metadata_path = (
        IMAGE_CACHE_ROOT.parent
        / "metadata"
        / split
        / f"{case_key}.json"
    )

    if not volume_path.exists():
        raise FileNotFoundError(
            f"Image volume missing: {volume_path}"
        )

    if not volume_path.is_file():
        raise RuntimeError(
            f"Expected image volume file: {volume_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Image metadata missing: {metadata_path}"
        )

    array = np.load(
        volume_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    shape = tuple(
        int(value)
        for value in array.shape
    )

    dtype = str(
        array.dtype
    )

    if array.ndim != 3:
        raise RuntimeError(
            f"Expected a 3D [D,H,W] array for "
            f"{case_key}; found shape={shape}"
        )

    if shape[0] <= 0:
        raise RuntimeError(
            f"Zero-depth image volume: {case_key}"
        )

    if shape[1:] != (
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
    ):
        raise RuntimeError(
            f"Unexpected image shape for {case_key}: "
            f"{shape}"
        )

    if dtype != EXPECTED_DTYPE:
        raise RuntimeError(
            f"Unexpected dtype for {case_key}: "
            f"{dtype}"
        )

    return {
        "case_key": case_key,
        "image_storage_mode": "volume_npy",
        "image_volume_path": str(
            volume_path
        ),
        "slice_count": int(
            shape[0]
        ),
        "image_depth": int(
            shape[0]
        ),
        "image_height": int(
            shape[1]
        ),
        "image_width": int(
            shape[2]
        ),
        "image_dtype": dtype,
        "image_extension": (
            volume_path.suffix.lower()
        ),
        "volume_size_bytes": int(
            volume_path.stat().st_size
        ),
        "metadata_path": str(
            metadata_path
        ),
    }


def status_label_mask_consistent(
    status,
    label,
    mask,
):
    status = canonical_text(
        status
    )

    label = canonical_numeric(
        label
    )

    mask = canonical_numeric(
        mask
    )

    if status == "present":
        return (
            label == 1
            and mask == 1
        )

    if status == "absent":
        return (
            label == 0
            and mask == 1
        )

    if status in {
        "uncertain",
        "conflict",
        "not_mentioned",
    }:
        return (
            label is None
            and mask == 0
        )

    return False


def json_safe_label(value):
    value = canonical_numeric(
        value
    )

    if value is None:
        return None

    return int(
        value
    )


def json_safe_mask(value):
    value = canonical_numeric(
        value
    )

    if value is None:
        raise RuntimeError(
            "Target mask cannot be missing."
        )

    return int(
        value
    )


def make_target_summary(
    manifest,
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
                subset = manifest
            else:
                subset = manifest[
                    manifest["split"]
                    == split
                ]

            status_column = (
                f"status__{target}"
            )

            label_column = (
                f"label__{target}"
            )

            mask_column = (
                f"mask__{target}"
            )

            status_counts = (
                subset[
                    status_column
                ]
                .value_counts()
                .to_dict()
            )

            trainable = subset[
                pd.to_numeric(
                    subset[
                        mask_column
                    ],
                    errors="coerce",
                )
                == 1
            ]

            trainable_labels = (
                pd.to_numeric(
                    trainable[
                        label_column
                    ],
                    errors="coerce",
                )
            )

            positives = int(
                (
                    trainable_labels
                    == 1
                ).sum()
            )

            negatives = int(
                (
                    trainable_labels
                    == 0
                ).sum()
            )

            trainable_count = (
                positives
                + negatives
            )

            prevalence = (
                positives
                / trainable_count
                if trainable_count
                else math.nan
            )

            rows.append(
                {
                    "target": target,
                    "split": split,
                    "cases": int(
                        len(subset)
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
                    "trainable_count": int(
                        trainable_count
                    ),
                    "trainable_positive": int(
                        positives
                    ),
                    "trainable_negative": int(
                        negatives
                    ),
                    "trainable_prevalence": (
                        prevalence
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


def make_split_summary(
    manifest,
    target_order,
):
    rows = []

    for split in [
        "train",
        "val",
        "test",
        "all",
    ]:
        if split == "all":
            subset = manifest
        else:
            subset = manifest[
                manifest["split"]
                == split
            ]

        slice_counts = pd.to_numeric(
            subset[
                "slice_count"
            ],
            errors="raise",
        )

        mask_columns = [
            f"mask__{target}"
            for target in target_order
        ]

        mask_matrix = (
            subset[
                mask_columns
            ]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
        )

        rows.append(
            {
                "split": split,
                "cases": int(
                    len(subset)
                ),
                "total_slices": int(
                    slice_counts.sum()
                ),
                "min_slices_per_case": int(
                    slice_counts.min()
                ),
                "median_slices_per_case": float(
                    slice_counts.median()
                ),
                "mean_slices_per_case": float(
                    slice_counts.mean()
                ),
                "max_slices_per_case": int(
                    slice_counts.max()
                ),
                "trainable_case_target_cells": int(
                    mask_matrix.to_numpy().sum()
                ),
                "masked_case_target_cells": int(
                    (
                        mask_matrix.size
                        - mask_matrix.to_numpy().sum()
                    )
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
        " Phase 4 Training Manifest 17-Target Builder v1"
    )
    print("=" * 100)

    issues = []
    generated_utc = utc_now()

    canonical = resolve_canonical_release()

    release_root = canonical[
        "release_root"
    ]

    canonical_inputs = canonical[
        "canonical_inputs"
    ]

    lock_manifest = canonical[
        "lock_manifest"
    ]

    validate_image_build_summary()

    if not IMAGE_CACHE_ROOT.exists():
        raise FileNotFoundError(
            IMAGE_CACHE_ROOT
        )

    target_order = canonical_inputs[
        "target_order"
    ]

    if len(target_order) != EXPECTED_TARGETS:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGETS} targets; "
            f"found {len(target_order)}"
        )

    training_inputs = (
        canonical_inputs[
            "training_inputs"
        ]
    )

    long_path = (
        release_root
        / training_inputs[
            "long_case_target_table"
        ]
    )

    labels_path = (
        release_root
        / training_inputs[
            "labels_wide"
        ]
    )

    status_path = (
        release_root
        / training_inputs[
            "status_wide"
        ]
    )

    mask_path = (
        release_root
        / training_inputs[
            "target_mask_wide"
        ]
    )

    long_table = read_csv(
        long_path
    )

    labels_wide = read_csv(
        labels_path
    )

    status_wide = read_csv(
        status_path
    )

    mask_wide = read_csv(
        mask_path
    )

    if len(long_table) != (
        EXPECTED_CASES
        * EXPECTED_TARGETS
    ):
        raise RuntimeError(
            "Unexpected long case-target row count."
        )

    if long_table[
        [
            "case_key",
            "target",
        ]
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate case-target rows found."
        )

    base_case = (
        long_table[
            [
                "case_key",
                "split",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            "case_key"
        )
        .reset_index(
            drop=True
        )
    )

    if len(base_case) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} cases; "
            f"found {len(base_case)}"
        )

    split_counts = (
        base_case[
            "split"
        ]
        .value_counts()
        .to_dict()
    )

    if split_counts != EXPECTED_SPLITS:
        raise RuntimeError(
            "Fixed split counts changed: "
            f"{split_counts}"
        )

    for dataframe_name, dataframe in [
        (
            "labels_wide",
            labels_wide,
        ),
        (
            "status_wide",
            status_wide,
        ),
        (
            "mask_wide",
            mask_wide,
        ),
    ]:
        if len(dataframe) != EXPECTED_CASES:
            raise RuntimeError(
                f"{dataframe_name} has "
                f"{len(dataframe)} rows."
            )

        if dataframe[
            "case_key"
        ].duplicated().any():
            raise RuntimeError(
                f"{dataframe_name} has duplicate "
                "case keys."
            )

        missing_targets = [
            target
            for target in target_order
            if target not in dataframe.columns
        ]

        if missing_targets:
            raise RuntimeError(
                f"{dataframe_name} missing targets: "
                f"{missing_targets}"
            )

    case_sets = {
        "base": set(
            base_case["case_key"]
        ),
        "labels": set(
            labels_wide["case_key"]
        ),
        "status": set(
            status_wide["case_key"]
        ),
        "mask": set(
            mask_wide["case_key"]
        ),
    }

    if len(
        {
            frozenset(value)
            for value in case_sets.values()
        }
    ) != 1:
        raise RuntimeError(
            "Case sets differ across canonical files."
        )

    labels_selected = labels_wide[
        [
            "case_key",
            *target_order,
        ]
    ].rename(
        columns={
            target: f"label__{target}"
            for target in target_order
        }
    )

    status_selected = status_wide[
        [
            "case_key",
            *target_order,
        ]
    ].rename(
        columns={
            target: f"status__{target}"
            for target in target_order
        }
    )

    mask_selected = mask_wide[
        [
            "case_key",
            *target_order,
        ]
    ].rename(
        columns={
            target: f"mask__{target}"
            for target in target_order
        }
    )

    label_manifest = (
        base_case
        .merge(
            labels_selected,
            on="case_key",
            validate="one_to_one",
        )
        .merge(
            status_selected,
            on="case_key",
            validate="one_to_one",
        )
        .merge(
            mask_selected,
            on="case_key",
            validate="one_to_one",
        )
    )

    consistency_errors = []

    for _, row in label_manifest.iterrows():
        case_key = row[
            "case_key"
        ]

        for target in target_order:
            status = row[
                f"status__{target}"
            ]

            label = row[
                f"label__{target}"
            ]

            mask = row[
                f"mask__{target}"
            ]

            if not status_label_mask_consistent(
                status,
                label,
                mask,
            ):
                consistency_errors.append(
                    {
                        "case_key": case_key,
                        "target": target,
                        "status": status,
                        "label": label,
                        "mask": mask,
                    }
                )

    if consistency_errors:
        raise RuntimeError(
            "Label/status/mask inconsistency detected: "
            + json.dumps(
                consistency_errors[:10],
                ensure_ascii=False,
            )
        )

    print(
        "Canonical release verified."
    )

    print(
        f"Release files checked : "
        f"{canonical['release_files_checked']}"
    )

    print(
        f"Cases to inventory    : "
        f"{len(label_manifest)}"
    )

    case_records = []

    total_slices = 0

    split_lookup = (
        label_manifest
        .set_index("case_key")[
            "split"
        ]
        .to_dict()
    )

    for index, case_key in enumerate(
        label_manifest[
            "case_key"
        ].tolist(),
        start=1,
    ):
        image_record = inspect_case_images(
            case_key=case_key,
            split=split_lookup[
                case_key
            ],
        )

        case_records.append(
            image_record
        )

        total_slices += image_record[
            "slice_count"
        ]

        if (
            index % 100 == 0
            or index == EXPECTED_CASES
        ):
            print(
                f"Image cases inventoried: "
                f"{index}/{EXPECTED_CASES} | "
                f"slices={total_slices}"
            )

    case_inventory = pd.DataFrame(
        [
            {
                key: value
                for key, value
                in record.items()
                if key != "slice_paths"
            }
            for record in case_records
        ]
    )

    if len(case_inventory) != EXPECTED_CASES:
        raise RuntimeError(
            "Unexpected image case inventory count."
        )

    if case_inventory[
        "case_key"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate image case inventory rows."
        )

    if int(
        pd.to_numeric(
            case_inventory[
                "slice_count"
            ],
            errors="raise",
        ).sum()
    ) != EXPECTED_SLICES:
        raise RuntimeError(
            "Total image slice count is not 77,756."
        )

    image_case_set = set(
        case_inventory[
            "case_key"
        ]
    )

    label_case_set = set(
        label_manifest[
            "case_key"
        ]
    )

    if image_case_set != label_case_set:
        raise RuntimeError(
            "Image and label case sets differ."
        )

    manifest = (
        case_inventory
        .merge(
            label_manifest,
            on="case_key",
            validate="one_to_one",
        )
        .sort_values(
            [
                "split",
                "case_key",
            ],
            key=lambda series: (
                series.map(
                    {
                        "train": 0,
                        "val": 1,
                        "test": 2,
                    }
                )
                if series.name
                == "split"
                else series
            ),
        )
        .reset_index(
            drop=True
        )
    )

    manifest.insert(
        2,
        "manifest_version",
        "phase4_training_manifest_17_v1",
    )

    manifest.insert(
        3,
        "label_release_version",
        canonical_inputs[
            "version"
        ],
    )

    manifest.insert(
        4,
        "label_release_status",
        canonical_inputs[
            "release_status"
        ],
    )

    manifest.insert(
        5,
        "image_cache_version",
        "phase4_hu_slices_384_full_v1",
    )

    allowed_supervision_columns = {
        f"{prefix}__{target}"
        for prefix in [
            "label",
            "status",
            "mask",
        ]
        for target in target_order
    }

    forbidden_exact_columns = {
        "report",
        "report_text",
        "normalized_report_text",
        "deidentified_report_text",
        "report_path",
        "report_absolute_path",
        "report_relative_path",
        "report_filename",
        "report_file",
        "evidence",
        "evidence_text",
        "evidence_summary",
        "mention",
        "mention_text",
        "sentence",
        "sentence_text",
        "segment_text",
    }

    forbidden_column_fragments = [
        "report_text",
        "report_path",
        "report_filename",
        "report_file",
        "evidence_text",
        "evidence_summary",
        "mention_text",
        "sentence_text",
        "segment_text",
    ]

    report_like_columns = []

    for column in manifest.columns:
        if column in allowed_supervision_columns:
            continue

        lowered = column.lower()

        if (
            lowered in forbidden_exact_columns
            or any(
                fragment in lowered
                for fragment
                in forbidden_column_fragments
            )
        ):
            report_like_columns.append(
                column
            )

    if report_like_columns:
        raise RuntimeError(
            "Report-derived columns leaked into "
            f"training manifest: {report_like_columns}"
        )

    conflicts = set()

    for _, row in manifest.iterrows():
        for target in target_order:
            if (
                row[
                    f"status__{target}"
                ]
                == "conflict"
            ):
                conflicts.add(
                    (
                        row["case_key"],
                        target,
                    )
                )

    if conflicts != EXPECTED_CONFLICTS:
        raise RuntimeError(
            "Unexpected final conflict set."
        )

    manifest.to_csv(
        MANIFEST_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    case_record_lookup = {
        record["case_key"]: record
        for record in case_records
    }

    jsonl_lines = []

    for _, row in manifest.iterrows():
        case_key = row[
            "case_key"
        ]

        image_record = (
            case_record_lookup[
                case_key
            ]
        )

        labels = {
            target: json_safe_label(
                row[
                    f"label__{target}"
                ]
            )
            for target in target_order
        }

        masks = {
            target: json_safe_mask(
                row[
                    f"mask__{target}"
                ]
            )
            for target in target_order
        }

        statuses = {
            target: canonical_text(
                row[
                    f"status__{target}"
                ]
            )
            for target in target_order
        }

        record = {
            "manifest_version": (
                "phase4_training_manifest_17_v1"
            ),
            "case_key": case_key,
            "split": row["split"],
            "image": {
                "cache_version": (
                    "phase4_hu_slices_384_full_v1"
                ),
                "storage_mode": (
                    image_record[
                        "image_storage_mode"
                    ]
                ),
                "volume_path": (
                    image_record[
                        "image_volume_path"
                    ]
                ),
                "metadata_path": (
                    image_record[
                        "metadata_path"
                    ]
                ),
                "shape": [
                    int(
                        image_record[
                            "image_depth"
                        ]
                    ),
                    int(
                        image_record[
                            "image_height"
                        ]
                    ),
                    int(
                        image_record[
                            "image_width"
                        ]
                    ),
                ],
                "slice_count": int(
                    image_record[
                        "slice_count"
                    ]
                ),
                "dtype": (
                    image_record[
                        "image_dtype"
                    ]
                ),
                "extension": (
                    image_record[
                        "image_extension"
                    ]
                ),
                "size_bytes": int(
                    image_record[
                        "volume_size_bytes"
                    ]
                ),
            },
            "supervision": {
                "release_version": (
                    canonical_inputs[
                        "version"
                    ]
                ),
                "release_status": (
                    canonical_inputs[
                        "release_status"
                    ]
                ),
                "target_order": (
                    target_order
                ),
                "labels": labels,
                "masks": masks,
                "statuses": statuses,
            },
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

    atomic_write_text(
        MANIFEST_JSONL,
        "\n".join(
            jsonl_lines
        )
        + "\n",
    )

    case_inventory.to_csv(
        CASE_INVENTORY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    target_summary = make_target_summary(
        manifest=manifest,
        target_order=target_order,
    )

    target_summary.to_csv(
        TARGET_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    split_summary = make_split_summary(
        manifest=manifest,
        target_order=target_order,
    )

    split_summary.to_csv(
        SPLIT_SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    output_files_before_validation = [
        MANIFEST_CSV,
        MANIFEST_JSONL,
        TARGET_SUMMARY_CSV,
        SPLIT_SUMMARY_CSV,
        CASE_INVENTORY_CSV,
    ]

    output_checksums = {
        path.name: sha256_file(
            path
        )
        for path in output_files_before_validation
    }

    actual_split_counts = (
        manifest[
            "split"
        ]
        .value_counts()
        .to_dict()
    )

    manifest_total_slices = int(
        pd.to_numeric(
            manifest[
                "slice_count"
            ],
            errors="raise",
        ).sum()
    )

    csv_case_order = manifest[
        "case_key"
    ].tolist()

    jsonl_case_order = []

    with MANIFEST_JSONL.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line in file_object:
            if not line.strip():
                continue

            record = json.loads(
                line
            )

            jsonl_case_order.append(
                record[
                    "case_key"
                ]
            )

    if csv_case_order != jsonl_case_order:
        issues.append(
            "csv_jsonl_case_order_mismatch"
        )

    if len(jsonl_case_order) != EXPECTED_CASES:
        issues.append(
            "jsonl_case_count_mismatch"
        )

    if actual_split_counts != EXPECTED_SPLITS:
        issues.append(
            "split_count_mismatch"
        )

    if manifest_total_slices != EXPECTED_SLICES:
        issues.append(
            "slice_count_mismatch"
        )

    if manifest[
        "case_key"
    ].duplicated().any():
        issues.append(
            "duplicate_case_keys"
        )

    if len(manifest) != EXPECTED_CASES:
        issues.append(
            "manifest_case_count_mismatch"
        )

    validation_status = (
        "PASSED"
        if not issues
        else "FAILED"
    )

    validation = {
        "version": (
            "phase4_training_manifest_17_v1"
        ),
        "generated_utc": generated_utc,
        "status": validation_status,
        "issues": issues,
        "inputs": {
            "canonical_pointer": str(
                RELEASE_POINTER
            ),
            "canonical_release_root": str(
                release_root
            ),
            "canonical_lock_manifest_sha256": (
                canonical[
                    "pointer"
                ][
                    "lock_manifest_sha256"
                ]
            ),
            "image_cache_root": str(
                IMAGE_CACHE_ROOT
            ),
            "image_build_summary": str(
                IMAGE_BUILD_SUMMARY
            ),
        },
        "counts": {
            "cases": int(
                len(manifest)
            ),
            "targets": int(
                len(target_order)
            ),
            "total_slices": (
                manifest_total_slices
            ),
            "release_files_checksum_verified": int(
                canonical[
                    "release_files_checked"
                ]
            ),
            "conflict_case_targets": int(
                len(conflicts)
            ),
            "split_counts": {
                str(key): int(value)
                for key, value
                in actual_split_counts.items()
            },
        },
        "image_format": {
            "height": EXPECTED_HEIGHT,
            "width": EXPECTED_WIDTH,
            "dtype": EXPECTED_DTYPE,
            "extensions": sorted(
                manifest[
                    "image_extension"
                ].unique().tolist()
            ),
            "sampled_header_validation": (
                "full_volume_header_per_case"
            ),
        },
        "privacy_and_model_input_policy": {
            "report_text_in_manifest": False,
            "report_path_in_manifest": False,
            "report_text_used_at_inference": False,
            "image_input_only": True,
            "labels_from_canonical_report_derived_release": (
                True
            ),
        },
        "target_order": target_order,
        "conflict_case_targets": [
            {
                "case_key": case_key,
                "target": target,
            }
            for case_key, target
            in sorted(
                conflicts
            )
        ],
        "output_sha256": output_checksums,
        "outputs": {
            "manifest_csv": str(
                MANIFEST_CSV
            ),
            "manifest_jsonl": str(
                MANIFEST_JSONL
            ),
            "case_inventory": str(
                CASE_INVENTORY_CSV
            ),
            "target_summary": str(
                TARGET_SUMMARY_CSV
            ),
            "split_summary": str(
                SPLIT_SUMMARY_CSV
            ),
            "checksum_csv": str(
                CHECKSUM_CSV
            ),
        },
    }

    atomic_write_json(
        VALIDATION_JSON,
        validation,
    )

    checksum_paths = [
        MANIFEST_CSV,
        MANIFEST_JSONL,
        CASE_INVENTORY_CSV,
        TARGET_SUMMARY_CSV,
        SPLIT_SUMMARY_CSV,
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
            "phase4_training_manifest_17_v1"
        ),
        "status": validation_status,
        "generated_utc": generated_utc,
        "manifest_csv": str(
            MANIFEST_CSV
        ),
        "manifest_jsonl": str(
            MANIFEST_JSONL
        ),
        "validation": str(
            VALIDATION_JSON
        ),
        "canonical_weak_label_release": str(
            release_root
        ),
        "image_cache_root": str(
            IMAGE_CACHE_ROOT
        ),
        "target_count": int(
            len(target_order)
        ),
        "case_count": int(
            len(manifest)
        ),
    }

    atomic_write_json(
        CURRENT_POINTER,
        pointer,
    )

    print()
    print("=" * 100)
    print(
        " Phase 4 Training Manifest 17-Target Summary"
    )
    print("=" * 100)
    print(
        f"Validation status            : "
        f"{validation_status}"
    )
    print(
        f"Cases                        : "
        f"{len(manifest)}"
    )
    print(
        f"Targets                      : "
        f"{len(target_order)}"
    )
    print(
        f"Total cached slices          : "
        f"{manifest_total_slices}"
    )
    print(
        f"Split counts                 : "
        f"{actual_split_counts}"
    )
    print(
        f"Conflict case-targets        : "
        f"{len(conflicts)}"
    )
    print(
        "Report columns in manifest   : 0"
    )
    print(
        "CSV/JSONL case-order mismatch: "
        f"{int(csv_case_order != jsonl_case_order)}"
    )
    print()
    print(f"CSV        : {MANIFEST_CSV}")
    print(f"JSONL      : {MANIFEST_JSONL}")
    print(f"Inventory  : {CASE_INVENTORY_CSV}")
    print(f"Targets    : {TARGET_SUMMARY_CSV}")
    print(f"Splits     : {SPLIT_SUMMARY_CSV}")
    print(f"Validation : {VALIDATION_JSON}")
    print(f"Checksums  : {CHECKSUM_CSV}")
    print(f"Pointer    : {CURRENT_POINTER}")
    print("=" * 100)

    if validation_status != "PASSED":
        raise RuntimeError(
            "Training manifest validation failed: "
            + " | ".join(
                issues
            )
        )


if __name__ == "__main__":
    main()
