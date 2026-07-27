#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from torch import nn


PHASE4 = Path(
    str(phase4_root())
)

E2E_ROOT = (
    PHASE4
    / "05_modeling_25d_e2e_v1"
)

CASE_MANIFEST = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_case_manifest_17_v1.jsonl"
)

VALID_TRIPLETS = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_valid_triplets_v1.csv"
)

TRAINING_MANIFEST_VALIDATION = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "final_v1"
    / "phase4_25d_training_manifest_validation_v1.json"
)

MASK_CACHE_ROOT = (
    E2E_ROOT
    / "01_data"
    / "lung_mask_cache_r231_2d_r5_v1"
)

MASK_CACHE_MANIFEST = (
    MASK_CACHE_ROOT
    / "mask_cache_manifest.csv"
)

MASK_CACHE_SUMMARY = (
    MASK_CACHE_ROOT
    / "mask_cache_summary.json"
)

MASK_CACHE_VALIDATION = (
    MASK_CACHE_ROOT
    / "mask_cache_validation.json"
)

MASK_QC_ROOT = (
    E2E_ROOT
    / "01_data"
    / "lung_mask_full_cache_qc_audit_v1"
)

MASK_QC_VALIDATION = (
    MASK_QC_ROOT
    / "audit_validation.json"
)

OUTPUT_ROOT = (
    E2E_ROOT
    / "04_tests"
    / "hu_mask_6ch_loader_smoke_v3"
)

SUMMARY_PATH = (
    OUTPUT_ROOT
    / "smoke_summary.json"
)

SCRIPT_COPY_ROOT = (
    OUTPUT_ROOT
    / "scripts"
)

VERSION = (
    "phase4_hu_mask_6ch_loader_smoke_v3"
)

TARGET_ORDER = [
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

EXPECTED_CASE_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

EXPECTED_TRIPLET_COUNTS = {
    "train": 51646,
    "val": 11031,
    "test": 11079,
}

EXPECTED_TOTAL_TRIPLETS = sum(
    EXPECTED_TRIPLET_COUNTS.values()
)

EXPECTED_MASK_CASE_COUNTS = {
    "train": 1393,
    "val": 298,
}

EXPECTED_VALID_TRIPLETS_SHA256 = (
    "ff931fd02bf6107da74a98cafec1f5e94"
    "a50cb95106f8aa60b65e596cae24a0c"
)

EXPECTED_CASE_MANIFEST_SHA256 = (
    "b5fc879b2abdb85720ab33a61842e0b2"
    "db24de67e3607c258bb35314a8b65480"
)

REQUIRED_TRIPLET_COLUMNS = [
    "case_key",
    "split",
    "triplet_index",
    "previous_slice_index",
    "center_slice_index",
    "next_slice_index",
    "image_volume_path",
    "cache_slice_count",
]

REQUIRED_MASK_COLUMNS = [
    "split",
    "case_key",
    "source_volume_path",
    "mask_relative_path",
    "metadata_relative_path",
    "z_leakage_count",
]

REQUESTED_WINDOWS = 32
IMAGE_HEIGHT = 384
IMAGE_WIDTH = 384

HU_LOW = -1000.0
HU_HIGH = 400.0

RANDOM_SEED = 42017

IMAGENET_MEAN = (
    0.485,
    0.456,
    0.406,
)

IMAGENET_STD = (
    0.229,
    0.224,
    0.225,
)

EQUIVALENCE_TOLERANCE = 2.0e-5


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
) -> str:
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


def read_json(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)

    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        value,
        dict,
    ):
        raise RuntimeError(
            f"JSON is not an object: {path}"
        )

    return value


def write_json(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        path.parent
        / f".{path.name}.{os.getpid()}.tmp"
    )

    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    os.replace(
        temporary,
        path,
    )


def read_csv(
    path: Path,
) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        return list(
            csv.DictReader(
                file_object
            )
        )


def read_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file_object:
        for line_number, line in enumerate(
            file_object,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            value = json.loads(line)

            if not isinstance(
                value,
                dict,
            ):
                raise RuntimeError(
                    "JSONL row is not an "
                    f"object at line {line_number}."
                )

            records.append(value)

    return records


def safe_case_key(
    value: Any,
) -> str:
    case_key = str(value)

    if not case_key.startswith(
        "CASE_"
    ):
        raise RuntimeError(
            f"Unsafe case key: {case_key}"
        )

    if (
        "/" in case_key
        or "\\" in case_key
    ):
        raise RuntimeError(
            f"Invalid case key: {case_key}"
        )

    return case_key


def require_columns(
    rows: list[dict[str, str]],
    required: list[str],
    name: str,
) -> None:
    if not rows:
        raise RuntimeError(
            f"{name} is empty."
        )

    missing = [
        column
        for column in required
        if column not in rows[0]
    ]

    if missing:
        raise RuntimeError(
            f"{name} columns missing: "
            f"{missing}; available="
            f"{list(rows[0].keys())}"
        )


def parse_int(
    value: Any,
    name: str,
) -> int:
    try:
        parsed = int(value)

    except Exception as exc:
        raise RuntimeError(
            f"Invalid integer for {name}: "
            f"{value!r}"
        ) from exc

    return parsed


def parse_split(
    value: Any,
) -> str:
    split = str(
        value
    ).strip().lower()

    if split not in {
        "train",
        "val",
        "test",
    }:
        raise RuntimeError(
            f"Unexpected split: {split}"
        )

    return split


def resolve_supervision(
    record: dict[str, Any],
) -> tuple[
    list[int],
    list[int],
    int,
]:
    supervision = record.get(
        "training_supervision"
    )

    if not isinstance(
        supervision,
        dict,
    ):
        supervision = record.get(
            "supervision"
        )

    if not isinstance(
        supervision,
        dict,
    ):
        raise RuntimeError(
            "Supervision object was not found "
            f"for {record.get('case_key')}."
        )

    target_order = supervision.get(
        "target_order"
    )

    if target_order is not None and list(
        target_order
    ) != TARGET_ORDER:
        raise RuntimeError(
            "Supervision target order changed "
            f"for {record.get('case_key')}."
        )

    labels_value = supervision.get(
        "labels"
    )

    masks_value = supervision.get(
        "masks"
    )

    if not isinstance(
        labels_value,
        dict,
    ):
        raise RuntimeError(
            "Supervision labels are not "
            "target-keyed."
        )

    if not isinstance(
        masks_value,
        dict,
    ):
        raise RuntimeError(
            "Supervision masks are not "
            "target-keyed."
        )

    labels = []
    masks = []
    null_labels = 0

    for target in TARGET_ORDER:
        mask_value = masks_value.get(
            target
        )

        if mask_value is None:
            raise RuntimeError(
                f"Missing mask for {target}."
            )

        mask = int(mask_value)

        if mask not in {
            0,
            1,
        }:
            raise RuntimeError(
                f"Non-binary mask for "
                f"{target}: {mask}"
            )

        label_value = labels_value.get(
            target
        )

        if label_value is None:
            null_labels += 1

            if mask != 0:
                raise RuntimeError(
                    "Null label has active mask "
                    f"for target={target}."
                )

            label = 0

        else:
            label = int(
                label_value
            )

            if label not in {
                0,
                1,
            }:
                raise RuntimeError(
                    f"Non-binary label for "
                    f"{target}: {label}"
                )

        labels.append(label)
        masks.append(mask)

    return (
        labels,
        masks,
        null_labels,
    )


def load_case_records() -> dict[
    str,
    dict[str, Any],
]:
    rows = read_jsonl(
        CASE_MANIFEST
    )

    records = {}

    split_counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    for row in rows:
        case_key = safe_case_key(
            row.get(
                "case_key"
            )
        )

        split = parse_split(
            row.get(
                "split"
            )
        )

        if case_key in records:
            raise RuntimeError(
                f"Duplicate case record: "
                f"{case_key}"
            )

        records[
            case_key
        ] = {
            "record": row,
            "split": split,
        }

        split_counts[
            split
        ] += 1

    if split_counts != (
        EXPECTED_CASE_COUNTS
    ):
        raise RuntimeError(
            "Case-manifest split counts "
            f"changed: {split_counts}"
        )

    return records


def load_triplet_groups() -> tuple[
    dict[
        tuple[str, str],
        list[dict[str, Any]],
    ],
    dict[str, int],
]:
    rows = read_csv(
        VALID_TRIPLETS
    )

    require_columns(
        rows,
        REQUIRED_TRIPLET_COLUMNS,
        "Valid-triplet manifest",
    )

    if len(rows) != (
        EXPECTED_TOTAL_TRIPLETS
    ):
        raise RuntimeError(
            "Valid-triplet row count changed: "
            f"{len(rows)}"
        )

    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = {}

    split_counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    seen_triplets = set()

    for row in rows:
        case_key = safe_case_key(
            row[
                "case_key"
            ]
        )

        split = parse_split(
            row[
                "split"
            ]
        )

        triplet_index = parse_int(
            row[
                "triplet_index"
            ],
            "triplet_index",
        )

        previous_index = parse_int(
            row[
                "previous_slice_index"
            ],
            "previous_slice_index",
        )

        center_index = parse_int(
            row[
                "center_slice_index"
            ],
            "center_slice_index",
        )

        next_index = parse_int(
            row[
                "next_slice_index"
            ],
            "next_slice_index",
        )

        depth = parse_int(
            row[
                "cache_slice_count"
            ],
            "cache_slice_count",
        )

        if not (
            0
            <= previous_index
            < center_index
            < next_index
            < depth
        ):
            raise RuntimeError(
                "Invalid triplet ordering for "
                f"{case_key}: "
                f"{previous_index},"
                f"{center_index},"
                f"{next_index}; depth={depth}"
            )

        unique_key = (
            case_key,
            triplet_index,
            previous_index,
            center_index,
            next_index,
        )

        if unique_key in seen_triplets:
            raise RuntimeError(
                "Duplicate valid triplet: "
                f"{unique_key}"
            )

        seen_triplets.add(
            unique_key
        )

        parsed = {
            "case_key": case_key,
            "split": split,
            "triplet_index": (
                triplet_index
            ),
            "indices": (
                previous_index,
                center_index,
                next_index,
            ),
            "depth": depth,
            "volume_path": Path(
                row[
                    "image_volume_path"
                ]
            ),
        }

        groups.setdefault(
            (
                split,
                case_key,
            ),
            [],
        ).append(
            parsed
        )

        split_counts[
            split
        ] += 1

    if split_counts != (
        EXPECTED_TRIPLET_COUNTS
    ):
        raise RuntimeError(
            "Triplet split counts changed: "
            f"{split_counts}"
        )

    for group in groups.values():
        group.sort(
            key=lambda item: (
                item[
                    "triplet_index"
                ],
                item[
                    "indices"
                ],
            )
        )

    return (
        groups,
        split_counts,
    )


def load_mask_rows() -> dict[
    tuple[str, str],
    dict[str, Any],
]:
    rows = read_csv(
        MASK_CACHE_MANIFEST
    )

    require_columns(
        rows,
        REQUIRED_MASK_COLUMNS,
        "Mask-cache manifest",
    )

    expected_total = sum(
        EXPECTED_MASK_CASE_COUNTS.values()
    )

    if len(rows) != expected_total:
        raise RuntimeError(
            "Mask-cache row count changed: "
            f"{len(rows)}"
        )

    mapping = {}

    split_counts = {
        "train": 0,
        "val": 0,
    }

    for row in rows:
        split = parse_split(
            row[
                "split"
            ]
        )

        if split == "test":
            raise RuntimeError(
                "Test mask entered development "
                "mask cache."
            )

        case_key = safe_case_key(
            row[
                "case_key"
            ]
        )

        key = (
            split,
            case_key,
        )

        if key in mapping:
            raise RuntimeError(
                f"Duplicate mask case: {key}"
            )

        if parse_int(
            row[
                "z_leakage_count"
            ],
            "z_leakage_count",
        ) != 0:
            raise RuntimeError(
                f"Mask cache has z leakage: "
                f"{case_key}"
            )

        mask_path = (
            MASK_CACHE_ROOT
            / row[
                "mask_relative_path"
            ]
        ).resolve()

        metadata_path = (
            MASK_CACHE_ROOT
            / row[
                "metadata_relative_path"
            ]
        ).resolve()

        mapping[key] = {
            "mask_path": mask_path,
            "metadata_path": (
                metadata_path
            ),
            "volume_path": Path(
                row[
                    "source_volume_path"
                ]
            ),
        }

        split_counts[
            split
        ] += 1

    if split_counts != (
        EXPECTED_MASK_CASE_COUNTS
    ):
        raise RuntimeError(
            "Mask-cache split counts changed: "
            f"{split_counts}"
        )

    return mapping


def deterministic_even_indices(
    count: int,
    requested: int,
) -> list[int]:
    if count <= 0:
        raise ValueError(
            "count must be positive."
        )

    selected_count = min(
        count,
        requested,
    )

    if selected_count == 1:
        return [0]

    positions = [
        math.floor(
            index
            * (count - 1)
            / (selected_count - 1)
        )
        for index in range(
            selected_count
        )
    ]

    if len(
        set(positions)
    ) != selected_count:
        raise RuntimeError(
            "Deterministic selection produced "
            "duplicate positions."
        )

    if positions != sorted(
        positions
    ):
        raise RuntimeError(
            "Deterministic selection is not "
            "ordered."
        )

    return positions


def select_smoke_cases(
    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ],
) -> list[
    tuple[str, str]
]:
    train_items = [
        (
            case_key,
            len(rows),
        )
        for (
            split,
            case_key,
        ), rows in groups.items()
        if split == "train"
    ]

    val_items = [
        (
            case_key,
            len(rows),
        )
        for (
            split,
            case_key,
        ), rows in groups.items()
        if split == "val"
    ]

    if not train_items or not val_items:
        raise RuntimeError(
            "Train/validation triplet groups "
            "were not found."
        )

    shortest_train = sorted(
        train_items,
        key=lambda item: (
            item[1],
            item[0],
        ),
    )[0]

    full_val_candidates = sorted(
        [
            item
            for item in val_items
            if item[1] >= (
                REQUESTED_WINDOWS
            )
        ],
        key=lambda item: (
            item[1],
            item[0],
        ),
    )

    if not full_val_candidates:
        raise RuntimeError(
            "No validation case has at least "
            f"{REQUESTED_WINDOWS} triplets."
        )

    full_val = (
        full_val_candidates[0]
    )

    selected = [
        (
            "train",
            shortest_train[0],
        ),
        (
            "val",
            full_val[0],
        ),
    ]

    if len(
        set(selected)
    ) != 2:
        raise RuntimeError(
            "Smoke case selection is not "
            "unique."
        )

    return selected


def normalize_hu(
    volume_triplet: np.ndarray,
) -> np.ndarray:
    clipped = np.clip(
        volume_triplet.astype(
            np.float32,
            copy=False,
        ),
        HU_LOW,
        HU_HIGH,
    )

    return (
        clipped - HU_LOW
    ) / (
        HU_HIGH - HU_LOW
    )


def load_hu_volume(
    path: Path,
) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)

    volume = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    volume = np.asarray(
        volume
    )

    if volume.ndim != 3:
        raise RuntimeError(
            f"HU volume is not 3D: {path}"
        )

    if str(
        volume.dtype
    ) != "int16":
        raise RuntimeError(
            f"HU volume dtype changed: "
            f"{volume.dtype}"
        )

    if tuple(
        volume.shape[1:]
    ) != (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    ):
        raise RuntimeError(
            f"HU volume matrix changed: "
            f"{volume.shape}"
        )

    return volume


def load_r5_mask(
    path: Path,
) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(
        path,
        allow_pickle=False,
    ) as archive:
        if "dilated_2d_r5" not in (
            archive.files
        ):
            raise RuntimeError(
                "dilated_2d_r5 missing in "
                f"{path}."
            )

        mask = np.asarray(
            archive[
                "dilated_2d_r5"
            ]
        )

    if mask.ndim != 3:
        raise RuntimeError(
            f"Mask is not 3D: {path}"
        )

    if not np.issubdtype(
        mask.dtype,
        np.integer,
    ):
        raise RuntimeError(
            f"Mask dtype is not integer: "
            f"{mask.dtype}"
        )

    unique_values = set(
        np.unique(
            mask
        ).tolist()
    )

    if not unique_values.issubset(
        {
            0,
            1,
        }
    ):
        raise RuntimeError(
            f"Mask is not binary: "
            f"{unique_values}"
        )

    return mask.astype(
        np.float32,
        copy=False,
    )


def build_sample(
    split: str,
    case_key: str,
    triplet_rows: list[
        dict[str, Any]
    ],
    mask_row: dict[str, Any],
    case_record: dict[str, Any],
) -> dict[str, Any]:
    selection_positions = (
        deterministic_even_indices(
            len(triplet_rows),
            REQUESTED_WINDOWS,
        )
    )

    selected_rows = [
        triplet_rows[position]
        for position in (
            selection_positions
        )
    ]

    selected_triplet_indices = [
        row[
            "triplet_index"
        ]
        for row in selected_rows
    ]

    if len(
        selected_triplet_indices
    ) != len(
        set(
            selected_triplet_indices
        )
    ):
        raise RuntimeError(
            f"Triplet duplication for "
            f"{case_key}."
        )

    volume_paths = {
        str(
            row[
                "volume_path"
            ]
        )
        for row in selected_rows
    }

    if len(volume_paths) != 1:
        raise RuntimeError(
            f"Multiple volume paths for "
            f"{case_key}: {volume_paths}"
        )

    volume_path = Path(
        next(
            iter(
                volume_paths
            )
        )
    )

    if volume_path.resolve() != (
        mask_row[
            "volume_path"
        ].resolve()
    ):
        raise RuntimeError(
            "Triplet and mask-cache volume "
            f"paths differ for {case_key}."
        )

    volume = load_hu_volume(
        volume_path
    )

    mask = load_r5_mask(
        mask_row[
            "mask_path"
        ]
    )

    if volume.shape != mask.shape:
        raise RuntimeError(
            f"HU/mask shape mismatch for "
            f"{case_key}: "
            f"{volume.shape} vs {mask.shape}"
        )

    images = np.empty(
        (
            len(selected_rows),
            6,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        ),
        dtype=np.float32,
    )

    selected_slice_indices = []

    for window_index, row in enumerate(
        selected_rows
    ):
        indices = tuple(
            int(value)
            for value in row[
                "indices"
            ]
        )

        if not all(
            0
            <= value
            < volume.shape[0]
            for value in indices
        ):
            raise RuntimeError(
                f"Triplet out of bounds for "
                f"{case_key}: {indices}"
            )

        hu_triplet = normalize_hu(
            volume[
                list(indices)
            ]
        )

        mask_triplet = mask[
            list(indices)
        ]

        if hu_triplet.shape != (
            3,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        ):
            raise RuntimeError(
                "Unexpected HU triplet shape."
            )

        if mask_triplet.shape != (
            3,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        ):
            raise RuntimeError(
                "Unexpected mask triplet shape."
            )

        images[
            window_index,
            :3,
        ] = hu_triplet

        images[
            window_index,
            3:,
        ] = mask_triplet

        selected_slice_indices.append(
            list(indices)
        )

    labels, supervision_masks, (
        null_labels
    ) = resolve_supervision(
        case_record
    )

    if parse_split(
        case_record.get(
            "split"
        )
    ) != split:
        raise RuntimeError(
            f"Case-manifest split mismatch "
            f"for {case_key}."
        )

    tensor = torch.from_numpy(
        images
    )

    if not torch.isfinite(
        tensor
    ).all():
        raise RuntimeError(
            f"Non-finite loader tensor: "
            f"{case_key}"
        )

    hu_min = float(
        tensor[
            :,
            :3,
        ].min().item()
    )

    hu_max = float(
        tensor[
            :,
            :3,
        ].max().item()
    )

    mask_unique = set(
        torch.unique(
            tensor[
                :,
                3:,
            ]
        ).tolist()
    )

    if not (
        0.0
        <= hu_min
        <= hu_max
        <= 1.0
    ):
        raise RuntimeError(
            f"HU normalization failed for "
            f"{case_key}: {hu_min},{hu_max}"
        )

    if not mask_unique.issubset(
        {
            0.0,
            1.0,
        }
    ):
        raise RuntimeError(
            f"Mask channels are not binary "
            f"for {case_key}: {mask_unique}"
        )

    return {
        "case_key": case_key,
        "split": split,
        "images6": tensor,
        "window_count": int(
            tensor.shape[0]
        ),
        "selected_triplet_indices": (
            selected_triplet_indices
        ),
        "selected_slice_indices": (
            selected_slice_indices
        ),
        "labels": torch.tensor(
            labels,
            dtype=torch.float32,
        ),
        "supervision_masks": (
            torch.tensor(
                supervision_masks,
                dtype=torch.float32,
            )
        ),
        "null_label_count": (
            null_labels
        ),
        "hu_min": hu_min,
        "hu_max": hu_max,
        "mask_unique": sorted(
            float(value)
            for value in mask_unique
        ),
        "volume_path": str(
            volume_path
        ),
        "mask_path": str(
            mask_row[
                "mask_path"
            ]
        ),
    }


def collate_samples(
    samples: list[
        dict[str, Any]
    ],
) -> dict[str, Any]:
    if not samples:
        raise RuntimeError(
            "No samples to collate."
        )

    batch_size = len(samples)

    maximum_windows = max(
        sample[
            "window_count"
        ]
        for sample in samples
    )

    images6 = torch.zeros(
        (
            batch_size,
            maximum_windows,
            6,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        ),
        dtype=torch.float32,
    )

    bag_mask = torch.zeros(
        (
            batch_size,
            maximum_windows,
        ),
        dtype=torch.bool,
    )

    labels = torch.stack(
        [
            sample[
                "labels"
            ]
            for sample in samples
        ],
        dim=0,
    )

    supervision_masks = (
        torch.stack(
            [
                sample[
                    "supervision_masks"
                ]
                for sample in samples
            ],
            dim=0,
        )
    )

    for batch_index, sample in enumerate(
        samples
    ):
        count = sample[
            "window_count"
        ]

        images6[
            batch_index,
            :count,
        ] = sample[
            "images6"
        ]

        bag_mask[
            batch_index,
            :count,
        ] = True

    if images6.shape[2:] != (
        6,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    ):
        raise RuntimeError(
            f"Unexpected batch shape: "
            f"{tuple(images6.shape)}"
        )

    if labels.shape != (
        batch_size,
        len(
            TARGET_ORDER
        ),
    ):
        raise RuntimeError(
            f"Unexpected labels shape: "
            f"{tuple(labels.shape)}"
        )

    if supervision_masks.shape != (
        batch_size,
        len(
            TARGET_ORDER
        ),
    ):
        raise RuntimeError(
            "Unexpected supervision-mask "
            f"shape: "
            f"{tuple(supervision_masks.shape)}"
        )

    real_windows = int(
        bag_mask.sum().item()
    )

    expected_real_windows = sum(
        sample[
            "window_count"
        ]
        for sample in samples
    )

    if real_windows != (
        expected_real_windows
    ):
        raise RuntimeError(
            "Bag mask real-window count "
            "mismatch."
        )

    return {
        "images6": images6,
        "images3": images6[
            :,
            :,
            :3,
        ],
        "mask_channels": images6[
            :,
            :,
            3:,
        ],
        "bag_mask": bag_mask,
        "labels": labels,
        "supervision_masks": (
            supervision_masks
        ),
        "case_keys": [
            sample[
                "case_key"
            ]
            for sample in samples
        ],
        "splits": [
            sample[
                "split"
            ]
            for sample in samples
        ],
        "window_counts": [
            sample[
                "window_count"
            ]
            for sample in samples
        ],
        "padding_windows": (
            batch_size
            * maximum_windows
            - real_windows
        ),
    }


def choose_device() -> torch.device:
    if (
        hasattr(
            torch.backends,
            "mps",
        )
        and torch.backends.mps.is_available()
    ):
        return torch.device(
            "mps"
        )

    if torch.cuda.is_available():
        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
    )


def synchronize(
    device: torch.device,
) -> None:
    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def normalize_hu_tensor(
    images3: torch.Tensor,
) -> torch.Tensor:
    mean = torch.tensor(
        IMAGENET_MEAN,
        dtype=images3.dtype,
        device=images3.device,
    ).reshape(
        1,
        3,
        1,
        1,
    )

    std = torch.tensor(
        IMAGENET_STD,
        dtype=images3.dtype,
        device=images3.device,
    ).reshape(
        1,
        3,
        1,
        1,
    )

    return (
        images3 - mean
    ) / std


def normalize_six_channel_tensor(
    images6: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            normalize_hu_tensor(
                images6[
                    :,
                    :3,
                ]
            ),
            images6[
                :,
                3:,
            ],
        ],
        dim=1,
    )


def find_first_rgb_conv(
    model: nn.Module,
) -> tuple[
    str,
    nn.Conv2d,
]:
    for name, module in (
        model.named_modules()
    ):
        if (
            isinstance(
                module,
                nn.Conv2d,
            )
            and module.in_channels == 3
        ):
            return name, module

    raise RuntimeError(
        "No RGB Conv2d layer was found."
    )


def replace_submodule(
    model: nn.Module,
    dotted_name: str,
    replacement: nn.Module,
) -> None:
    parts = dotted_name.split(
        "."
    )

    parent = model

    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[
                int(part)
            ]
        else:
            parent = getattr(
                parent,
                part,
            )

    final = parts[-1]

    if final.isdigit():
        parent[
            int(final)
        ] = replacement
    else:
        setattr(
            parent,
            final,
            replacement,
        )


def make_six_channel_model(
    baseline: nn.Module,
) -> tuple[
    nn.Module,
    str,
]:
    model = copy.deepcopy(
        baseline
    )

    conv_name, old_conv = (
        find_first_rgb_conv(
            model
        )
    )

    if old_conv.groups != 1:
        raise RuntimeError(
            "First RGB convolution is grouped; "
            "safe 3-to-6 conversion was not "
            "defined."
        )

    new_conv = nn.Conv2d(
        in_channels=6,
        out_channels=(
            old_conv.out_channels
        ),
        kernel_size=(
            old_conv.kernel_size
        ),
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(
            old_conv.bias
            is not None
        ),
        padding_mode=(
            old_conv.padding_mode
        ),
    )

    with torch.no_grad():
        new_conv.weight.zero_()

        new_conv.weight[
            :,
            :3,
        ].copy_(
            old_conv.weight
        )

        if old_conv.bias is not None:
            new_conv.bias.copy_(
                old_conv.bias
            )

    replace_submodule(
        model,
        conv_name,
        new_conv,
    )

    return model, conv_name


def encode_features(
    model: nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    features = model.features(
        images
    )

    pooled = model.avgpool(
        features
    )

    return torch.flatten(
        pooled,
        1,
    )


class GatedAttentionSmoke(
    nn.Module):
    def __init__(
        self,
        feature_dim: int = 1536,
        hidden_dim: int = 64,
        output_dim: int = 17,
    ) -> None:
        super().__init__()

        self.projection = nn.Linear(
            feature_dim,
            hidden_dim,
        )

        self.attention_v = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.attention_u = nn.Linear(
            hidden_dim,
            hidden_dim,
        )

        self.attention_w = nn.Linear(
            hidden_dim,
            1,
        )

        self.head = nn.Linear(
            hidden_dim,
            output_dim,
        )

    def forward(
        self,
        features: torch.Tensor,
        bag_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        projected = torch.relu(
            self.projection(
                features
            )
        )

        logits = self.attention_w(
            torch.tanh(
                self.attention_v(
                    projected
                )
            )
            * torch.sigmoid(
                self.attention_u(
                    projected
                )
            )
        ).squeeze(
            -1
        )

        logits = logits.masked_fill(
            ~bag_mask,
            torch.finfo(
                logits.dtype
            ).min,
        )

        weights = torch.softmax(
            logits,
            dim=1,
        )

        pooled = torch.sum(
            weights.unsqueeze(
                -1
            )
            * projected,
            dim=1,
        )

        return (
            self.head(
                pooled
            ),
            weights,
        )


def run_preflight() -> dict[str, Any]:
    training_validation = read_json(
        TRAINING_MANIFEST_VALIDATION
    )

    mask_summary = read_json(
        MASK_CACHE_SUMMARY
    )

    mask_validation = read_json(
        MASK_CACHE_VALIDATION
    )

    qc_validation = read_json(
        MASK_QC_VALIDATION
    )

    if training_validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "2.5D training-manifest "
            "validation is not PASSED."
        )

    if mask_summary.get(
        "status"
    ) != (
        "COMPLETED_AWAITING_MODEL_ABLATION"
    ):
        raise RuntimeError(
            "Unexpected mask-cache status: "
            f"{mask_summary.get('status')}"
        )

    if mask_validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Mask-cache validation is not "
            "PASSED."
        )

    if qc_validation.get(
        "status"
    ) != "PASSED":
        raise RuntimeError(
            "Mask-cache QC validation is not "
            "PASSED."
        )

    valid_triplets_hash = (
        sha256_file(
            VALID_TRIPLETS
        )
    )

    case_manifest_hash = (
        sha256_file(
            CASE_MANIFEST
        )
    )

    if valid_triplets_hash != (
        EXPECTED_VALID_TRIPLETS_SHA256
    ):
        raise RuntimeError(
            "Valid-triplet manifest hash "
            "changed."
        )

    if case_manifest_hash != (
        EXPECTED_CASE_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "Case manifest hash changed."
        )

    case_records = (
        load_case_records()
    )

    triplet_groups, (
        triplet_split_counts
    ) = load_triplet_groups()

    mask_rows = load_mask_rows()

    development_triplet_keys = {
        (
            split,
            case_key,
        )
        for (
            split,
            case_key,
        ) in triplet_groups
        if split in {
            "train",
            "val",
        }
    }

    if development_triplet_keys != set(
        mask_rows
    ):
        missing_masks = sorted(
            development_triplet_keys
            - set(
                mask_rows
            )
        )

        extra_masks = sorted(
            set(
                mask_rows
            )
            - development_triplet_keys
        )

        raise RuntimeError(
            "Triplet/mask case sets differ. "
            f"missing_masks={missing_masks[:5]} "
            f"extra_masks={extra_masks[:5]}"
        )

    for (
        split,
        case_key,
    ) in development_triplet_keys:
        case_entry = case_records.get(
            case_key
        )

        if case_entry is None:
            raise RuntimeError(
                f"Case record missing: "
                f"{case_key}"
            )

        if case_entry[
            "split"
        ] != split:
            raise RuntimeError(
                f"Case split mismatch: "
                f"{case_key}"
            )

    selected_keys = select_smoke_cases(
        triplet_groups
    )

    selected_details = []

    for split, case_key in (
        selected_keys
    ):
        group = triplet_groups[
            (
                split,
                case_key,
            )
        ]

        mask_row = mask_rows[
            (
                split,
                case_key,
            )
        ]

        volume_paths = {
            str(
                row[
                    "volume_path"
                ]
            )
            for row in group
        }

        if len(volume_paths) != 1:
            raise RuntimeError(
                f"Multiple volume paths for "
                f"{case_key}."
            )

        volume_path = Path(
            next(
                iter(
                    volume_paths
                )
            )
        )

        required_paths = [
            volume_path,
            mask_row[
                "mask_path"
            ],
            mask_row[
                "metadata_path"
            ],
        ]

        missing = [
            str(path)
            for path in required_paths
            if not path.exists()
        ]

        if missing:
            raise RuntimeError(
                "Selected smoke paths missing: "
                + " | ".join(
                    missing
                )
            )

        labels, masks, null_count = (
            resolve_supervision(
                case_records[
                    case_key
                ][
                    "record"
                ]
            )
        )

        selected_details.append(
            {
                "case_key": case_key,
                "split": split,
                "valid_triplets": len(
                    group
                ),
                "selected_windows": min(
                    REQUESTED_WINDOWS,
                    len(group),
                ),
                "padding_if_batched_to_32": (
                    REQUESTED_WINDOWS
                    - min(
                        REQUESTED_WINDOWS,
                        len(group),
                    )
                ),
                "active_supervision_masks": (
                    sum(masks)
                ),
                "null_labels": (
                    null_count
                ),
                "volume_path": str(
                    volume_path
                ),
                "mask_path": str(
                    mask_row[
                        "mask_path"
                    ]
                ),
            }
        )

    print()
    print("=" * 118)
    print(
        " Phase 4 HU + Auxiliary Mask "
        "6-Channel Loader Smoke "
        "Preflight v2"
    )
    print("=" * 118)
    print(
        f"Case manifest records       : "
        f"{len(case_records)}"
    )
    print(
        f"Triplet rows                : "
        f"{sum(triplet_split_counts.values())}"
    )
    print(
        f"Triplets Train/Val/Test     : "
        f"{triplet_split_counts['train']} / "
        f"{triplet_split_counts['val']} / "
        f"{triplet_split_counts['test']}"
    )
    print(
        f"Development mask cases     : "
        f"{len(mask_rows)}"
    )
    print(
        f"Mask cases Train/Val       : "
        f"{EXPECTED_MASK_CASE_COUNTS['train']} / "
        f"{EXPECTED_MASK_CASE_COUNTS['val']}"
    )
    print(
        f"Triplet columns            : "
        f"{REQUIRED_TRIPLET_COLUMNS}"
    )
    print(
        f"Requested windows          : "
        f"{REQUESTED_WINDOWS}"
    )
    print(
        "Selection rule             : "
        "deterministic_even_without_duplication"
    )
    print(
        "Input channels             : "
        "HU(z-1,z,z+1) + Mask(z-1,z,z+1)"
    )
    print(
        "Test used in smoke         : false"
    )
    print(
        "Report text used           : false"
    )
    print("-" * 118)

    for detail in selected_details:
        print(
            f"{detail['split']:5s} "
            f"{detail['case_key']} | "
            f"valid={detail['valid_triplets']} | "
            f"selected={detail['selected_windows']} | "
            f"padding={detail['padding_if_batched_to_32']} | "
            f"active_masks="
            f"{detail['active_supervision_masks']} | "
            f"null_labels="
            f"{detail['null_labels']}"
        )

    print("-" * 118)
    print(
        "Preflight status           : PASSED"
    )
    print("=" * 118)

    return {
        "case_records": (
            case_records
        ),
        "triplet_groups": (
            triplet_groups
        ),
        "triplet_split_counts": (
            triplet_split_counts
        ),
        "mask_rows": mask_rows,
        "selected_keys": (
            selected_keys
        ),
        "selected_details": (
            selected_details
        ),
        "valid_triplets_sha256": (
            valid_triplets_hash
        ),
        "case_manifest_sha256": (
            case_manifest_hash
        ),
    }


def run_smoke(
    preflight_state: dict[str, Any],
    weights_mode: str,
) -> None:
    started = time.perf_counter()

    if OUTPUT_ROOT.exists():
        raise RuntimeError(
            "Smoke output already exists and "
            "was not overwritten: "
            f"{OUTPUT_ROOT}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    SCRIPT_COPY_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        Path(__file__),
        SCRIPT_COPY_ROOT
        / Path(__file__).name,
    )

    torch.manual_seed(
        RANDOM_SEED
    )

    np.random.seed(
        RANDOM_SEED
    )

    random.seed(
        RANDOM_SEED
    )

    case_records = preflight_state[
        "case_records"
    ]

    triplet_groups = preflight_state[
        "triplet_groups"
    ]

    mask_rows = preflight_state[
        "mask_rows"
    ]

    selected_keys = preflight_state[
        "selected_keys"
    ]

    samples = []

    for split, case_key in (
        selected_keys
    ):
        samples.append(
            build_sample(
                split=split,
                case_key=case_key,
                triplet_rows=(
                    triplet_groups[
                        (
                            split,
                            case_key,
                        )
                    ]
                ),
                mask_row=(
                    mask_rows[
                        (
                            split,
                            case_key,
                        )
                    ]
                ),
                case_record=(
                    case_records[
                        case_key
                    ][
                        "record"
                    ]
                ),
            )
        )

    repeated_sample = build_sample(
        split=samples[0][
            "split"
        ],
        case_key=samples[0][
            "case_key"
        ],
        triplet_rows=(
            triplet_groups[
                (
                    samples[0][
                        "split"
                    ],
                    samples[0][
                        "case_key"
                    ],
                )
            ]
        ),
        mask_row=(
            mask_rows[
                (
                    samples[0][
                        "split"
                    ],
                    samples[0][
                        "case_key"
                    ],
                )
            ]
        ),
        case_record=(
            case_records[
                samples[0][
                    "case_key"
                ]
            ][
                "record"
            ]
        ),
    )

    deterministic_indices_equal = (
        samples[0][
            "selected_triplet_indices"
        ]
        == repeated_sample[
            "selected_triplet_indices"
        ]
    )

    deterministic_tensor_max_diff = float(
        torch.max(
            torch.abs(
                samples[0][
                    "images6"
                ]
                - repeated_sample[
                    "images6"
                ]
            )
        ).item()
    )

    if not deterministic_indices_equal:
        raise RuntimeError(
            "Selected triplet indices are "
            "not deterministic."
        )

    if deterministic_tensor_max_diff != 0.0:
        raise RuntimeError(
            "Loader tensor is not "
            "deterministic."
        )

    batch = collate_samples(
        samples
    )

    if "test" in batch[
        "splits"
    ]:
        raise RuntimeError(
            "Test sample entered smoke batch."
        )

    # Verify bag-mask semantics with synthetic feature bags.
    torch.manual_seed(
        RANDOM_SEED + 1
    )

    synthetic_features = torch.randn(
        (
            len(samples),
            batch[
                "images6"
            ].shape[1],
            1536,
        ),
        dtype=torch.float32,
    )

    attention_model = (
        GatedAttentionSmoke()
    )

    attention_model.eval()

    with torch.inference_mode():
        original_logits, (
            original_weights
        ) = attention_model(
            synthetic_features,
            batch[
                "bag_mask"
            ],
        )

        perturbed_features = (
            synthetic_features.clone()
        )

        perturbed_features[
            ~batch[
                "bag_mask"
            ]
        ] = 1.0e6

        perturbed_logits, (
            perturbed_weights
        ) = attention_model(
            perturbed_features,
            batch[
                "bag_mask"
            ],
        )

    padded_attention_max = 0.0

    if (
        ~batch[
            "bag_mask"
        ]
    ).any():
        padded_attention_max = float(
            original_weights[
                ~batch[
                    "bag_mask"
                ]
            ].abs().max().item()
        )

    attention_output_max_diff = float(
        torch.max(
            torch.abs(
                original_logits
                - perturbed_logits
            )
        ).item()
    )

    if padded_attention_max != 0.0:
        raise RuntimeError(
            "Padded windows received "
            "attention weight."
        )

    if attention_output_max_diff > (
        1.0e-6
    ):
        raise RuntimeError(
            "Padded-window perturbation "
            "changed MIL output."
        )

    try:
        from torchvision.models import (
            EfficientNet_B3_Weights,
            efficientnet_b3,
        )

    except Exception as exc:
        raise RuntimeError(
            "torchvision EfficientNet-B3 "
            "could not be imported."
        ) from exc

    if weights_mode == "imagenet":
        weights = (
            EfficientNet_B3_Weights
            .IMAGENET1K_V1
        )
    elif weights_mode == "random":
        weights = None
    else:
        raise RuntimeError(
            f"Unknown weights mode: "
            f"{weights_mode}"
        )

    baseline_model = efficientnet_b3(
        weights=weights,
        progress=True,
    )

    baseline_model.eval()

    six_model, conv_name = (
        make_six_channel_model(
            baseline_model
        )
    )

    six_model.eval()

    _, baseline_conv = (
        find_first_rgb_conv(
            baseline_model
        )
    )

    six_conv = dict(
        six_model.named_modules()
    )[
        conv_name
    ]

    if not isinstance(
        six_conv,
        nn.Conv2d,
    ):
        raise RuntimeError(
            "Converted first layer is not "
            "Conv2d."
        )

    initial_hu_weight_diff = float(
        torch.max(
            torch.abs(
                six_conv.weight[
                    :,
                    :3,
                ]
                - baseline_conv.weight
            )
        ).item()
    )

    initial_mask_weight_max = float(
        six_conv.weight[
            :,
            3:,
        ].abs().max().item()
    )

    if initial_hu_weight_diff != 0.0:
        raise RuntimeError(
            "HU-channel weights were not "
            "copied exactly."
        )

    if initial_mask_weight_max != 0.0:
        raise RuntimeError(
            "Mask-channel weights were not "
            "zero-initialized."
        )

    # Select a real window containing the largest amount of
    # lung mask. The first deterministic window may be an
    # abdominal/neck edge slice with an all-zero mask, which
    # would correctly produce a zero gradient for mask-channel
    # convolution weights and make the smoke test invalid.
    mask_area_by_window = batch[
        "mask_channels"
    ].sum(
        dim=(
            2,
            3,
            4,
        )
    )

    mask_area_by_window = (
        mask_area_by_window.masked_fill(
            ~batch[
                "bag_mask"
            ],
            -1.0,
        )
    )

    flat_training_window_index = int(
        torch.argmax(
            mask_area_by_window
        ).item()
    )

    training_batch_index = (
        flat_training_window_index
        // mask_area_by_window.shape[1]
    )

    training_window_index = (
        flat_training_window_index
        % mask_area_by_window.shape[1]
    )

    selected_mask_sum = float(
        mask_area_by_window[
            training_batch_index,
            training_window_index,
        ].item()
    )

    if not (
        selected_mask_sum > 0.0
    ):
        raise RuntimeError(
            "No real smoke window contains "
            "a nonzero auxiliary mask."
        )

    selected_training_case_key = batch[
        "case_keys"
    ][
        training_batch_index
    ]

    first_window6 = batch[
        "images6"
    ][
        training_batch_index,
        training_window_index,
    ].unsqueeze(
        0
    )

    first_window3 = first_window6[
        :,
        :3,
    ]

    normalized3 = normalize_hu_tensor(
        first_window3
    )

    normalized6 = (
        normalize_six_channel_tensor(
            first_window6
        )
    )

    with torch.inference_mode():
        baseline_features = (
            encode_features(
                baseline_model,
                normalized3,
            )
        )

        six_features = encode_features(
            six_model,
            normalized6,
        )

    initial_feature_max_diff = float(
        torch.max(
            torch.abs(
                baseline_features
                - six_features
            )
        ).item()
    )

    if initial_feature_max_diff > (
        EQUIVALENCE_TOLERANCE
    ):
        raise RuntimeError(
            "3-channel and zero-initialized "
            "6-channel features are not "
            "equivalent: "
            f"{initial_feature_max_diff}"
        )

    device = choose_device()

    del baseline_model
    del baseline_features

    six_model = six_model.to(
        device
    )

    for parameter in (
        six_model.parameters()
    ):
        parameter.requires_grad = False

    six_conv = dict(
        six_model.named_modules()
    )[
        conv_name
    ]

    for parameter in (
        six_conv.parameters()
    ):
        parameter.requires_grad = True

    optimizer = torch.optim.SGD(
        six_conv.parameters(),
        lr=1.0e-2,
        momentum=0.0,
        weight_decay=0.0,
    )

    training_input = normalized6.to(
        device=device,
        dtype=torch.float32,
    )

    six_model.eval()

    before_hu_weights = (
        six_conv.weight[
            :,
            :3,
        ].detach().clone()
    )

    before_mask_weights = (
        six_conv.weight[
            :,
            3:,
        ].detach().clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    training_features = (
        encode_features(
            six_model,
            training_input,
        )
    )

    loss = (
        training_features
        .pow(2)
        .mean()
    )

    loss.backward()

    if six_conv.weight.grad is None:
        raise RuntimeError(
            "First-convolution gradient "
            "is missing."
        )

    mask_gradient_norm = float(
        six_conv.weight.grad[
            :,
            3:,
        ].norm().detach()
        .cpu().item()
    )

    hu_gradient_norm = float(
        six_conv.weight.grad[
            :,
            :3,
        ].norm().detach()
        .cpu().item()
    )

    if not (
        mask_gradient_norm > 0.0
    ):
        raise RuntimeError(
            "Mask-channel gradient is zero."
        )

    if not (
        hu_gradient_norm > 0.0
    ):
        raise RuntimeError(
            "HU-channel gradient is zero."
        )

    optimizer.step()

    synchronize(
        device
    )

    hu_weight_change = float(
        (
            six_conv.weight[
                :,
                :3,
            ]
            - before_hu_weights
        ).abs().max().detach()
        .cpu().item()
    )

    mask_weight_change = float(
        (
            six_conv.weight[
                :,
                3:,
            ]
            - before_mask_weights
        ).abs().max().detach()
        .cpu().item()
    )

    if not (
        hu_weight_change > 0.0
    ):
        raise RuntimeError(
            "HU-channel weights did not "
            "update."
        )

    if not (
        mask_weight_change > 0.0
    ):
        raise RuntimeError(
            "Mask-channel weights did not "
            "update."
        )

    issues = []

    checks = {
        "loader_deterministic": (
            deterministic_indices_equal
            and deterministic_tensor_max_diff
            == 0.0
        ),
        "no_triplet_duplication": all(
            len(
                sample[
                    "selected_triplet_indices"
                ]
            )
            == len(
                set(
                    sample[
                        "selected_triplet_indices"
                    ]
                )
            )
            for sample in samples
        ),
        "hu_range_valid": all(
            0.0
            <= sample[
                "hu_min"
            ]
            <= sample[
                "hu_max"
            ]
            <= 1.0
            for sample in samples
        ),
        "mask_binary": all(
            set(
                sample[
                    "mask_unique"
                ]
            ).issubset(
                {
                    0.0,
                    1.0,
                }
            )
            for sample in samples
        ),
        "padding_ignored_by_attention": (
            padded_attention_max == 0.0
            and attention_output_max_diff
            <= 1.0e-6
        ),
        "hu_weights_copied_exactly": (
            initial_hu_weight_diff
            == 0.0
        ),
        "mask_weights_zero_initialized": (
            initial_mask_weight_max
            == 0.0
        ),
        "initial_3ch_6ch_equivalence": (
            initial_feature_max_diff
            <= EQUIVALENCE_TOLERANCE
        ),
        "mask_gradient_nonzero": (
            mask_gradient_norm > 0.0
        ),
        "mask_weights_trainable": (
            mask_weight_change > 0.0
        ),
        "test_used": False,
        "report_text_used": False,
    }

    for name, passed in (
        checks.items()
    ):
        if name in {
            "test_used",
            "report_text_used",
        }:
            if passed is not False:
                issues.append(name)
        elif passed is not True:
            issues.append(name)

    summary = {
        "version": VERSION,
        "generated_utc": utc_now(),
        "status": (
            "PASSED"
            if not issues
            else "FAILED"
        ),
        "issues": issues,
        "device": str(device),
        "weights_mode": weights_mode,
        "requested_windows": (
            REQUESTED_WINDOWS
        ),
        "input_definition": {
            "hu_channels": [
                "z_minus_1",
                "z",
                "z_plus_1",
            ],
            "mask_channels": [
                "mask_z_minus_1",
                "mask_z",
                "mask_z_plus_1",
            ],
            "hu_clip": [
                HU_LOW,
                HU_HIGH,
            ],
            "hu_scale": "[0,1]",
            "mask_scale": "{0,1}",
        },
        "selected_cases": [
            {
                "case_key": sample[
                    "case_key"
                ],
                "split": sample[
                    "split"
                ],
                "window_count": sample[
                    "window_count"
                ],
                "selected_triplet_indices": (
                    sample[
                        "selected_triplet_indices"
                    ]
                ),
                "selected_slice_indices": (
                    sample[
                        "selected_slice_indices"
                    ]
                ),
                "active_supervision_masks": int(
                    sample[
                        "supervision_masks"
                    ].sum().item()
                ),
                "null_label_count": sample[
                    "null_label_count"
                ],
                "hu_min": sample[
                    "hu_min"
                ],
                "hu_max": sample[
                    "hu_max"
                ],
                "mask_unique": sample[
                    "mask_unique"
                ],
            }
            for sample in samples
        ],
        "batch": {
            "images6_shape": list(
                batch[
                    "images6"
                ].shape
            ),
            "images3_shape": list(
                batch[
                    "images3"
                ].shape
            ),
            "bag_mask_shape": list(
                batch[
                    "bag_mask"
                ].shape
            ),
            "labels_shape": list(
                batch[
                    "labels"
                ].shape
            ),
            "supervision_masks_shape": (
                list(
                    batch[
                        "supervision_masks"
                    ].shape
                )
            ),
            "window_counts": batch[
                "window_counts"
            ],
            "padding_windows": batch[
                "padding_windows"
            ],
        },
        "gradient_test_window": {
            "case_key": (
                selected_training_case_key
            ),
            "batch_index": int(
                training_batch_index
            ),
            "window_index": int(
                training_window_index
            ),
            "mask_sum": (
                selected_mask_sum
            ),
        },
        "model_adapter": {
            "first_conv_name": (
                conv_name
            ),
            "initial_hu_weight_max_diff": (
                initial_hu_weight_diff
            ),
            "initial_mask_weight_max_abs": (
                initial_mask_weight_max
            ),
            "initial_feature_max_abs_diff": (
                initial_feature_max_diff
            ),
            "equivalence_tolerance": (
                EQUIVALENCE_TOLERANCE
            ),
            "mask_gradient_norm": (
                mask_gradient_norm
            ),
            "hu_gradient_norm": (
                hu_gradient_norm
            ),
            "mask_weight_max_change": (
                mask_weight_change
            ),
            "hu_weight_max_change": (
                hu_weight_change
            ),
            "single_update_loss": float(
                loss.detach()
                .cpu().item()
            ),
        },
        "attention_mask": {
            "padded_attention_max_abs": (
                padded_attention_max
            ),
            "padded_feature_perturbation_"
            "logit_max_abs_diff": (
                attention_output_max_diff
            ),
        },
        "checks": checks,
        "source_hashes": {
            "case_manifest_sha256": (
                preflight_state[
                    "case_manifest_sha256"
                ]
            ),
            "valid_triplets_sha256": (
                preflight_state[
                    "valid_triplets_sha256"
                ]
            ),
            "mask_cache_manifest_sha256": (
                sha256_file(
                    MASK_CACHE_MANIFEST
                )
            ),
            "script_sha256": (
                sha256_file(
                    Path(__file__)
                )
            ),
        },
        "runtime_seconds": float(
            time.perf_counter()
            - started
        ),
        "test_used": False,
        "report_text_used": False,
    }

    write_json(
        SUMMARY_PATH,
        summary,
    )

    if issues:
        raise RuntimeError(
            "6-channel loader smoke failed: "
            + " | ".join(
                issues
            )
        )

    print()
    print("=" * 118)
    print(
        " HU + Auxiliary Mask "
        "6-Channel Loader Smoke Summary v2"
    )
    print("=" * 118)
    print(
        f"Status                      : "
        f"{summary['status']}"
    )
    print(
        f"Device                      : "
        f"{summary['device']}"
    )
    print(
        f"Weights mode                : "
        f"{weights_mode}"
    )
    print(
        f"Batch images6 shape         : "
        f"{tuple(batch['images6'].shape)}"
    )
    print(
        f"Window counts               : "
        f"{batch['window_counts']}"
    )
    print(
        f"Padding windows             : "
        f"{batch['padding_windows']}"
    )
    print(
        f"Initial 3ch/6ch max diff    : "
        f"{initial_feature_max_diff:.10f}"
    )
    print(
        f"Gradient-test case          : "
        f"{selected_training_case_key}"
    )
    print(
        f"Gradient-test window        : "
        f"{training_window_index}"
    )
    print(
        f"Gradient-test mask sum      : "
        f"{selected_mask_sum:.1f}"
    )
    print(
        f"Mask gradient norm          : "
        f"{mask_gradient_norm:.10f}"
    )
    print(
        f"Mask weight max change      : "
        f"{mask_weight_change:.10f}"
    )
    print(
        f"Padded attention max        : "
        f"{padded_attention_max:.10f}"
    )
    print(
        f"Padded perturbation diff    : "
        f"{attention_output_max_diff:.10f}"
    )
    print(
        "Test used                  : false"
    )
    print(
        "Report text used           : false"
    )
    print(
        f"Summary                     : "
        f"{SUMMARY_PATH}"
    )
    print("=" * 118)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    parser.add_argument(
        "--weights",
        choices=[
            "imagenet",
            "random",
        ],
        default="imagenet",
    )

    args = parser.parse_args()

    preflight_state = (
        run_preflight()
    )

    if args.preflight_only:
        return

    run_smoke(
        preflight_state,
        args.weights,
    )


if __name__ == "__main__":
    main()
