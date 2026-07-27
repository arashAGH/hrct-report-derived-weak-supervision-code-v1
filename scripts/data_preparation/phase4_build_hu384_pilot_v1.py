#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import json
import math
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pydicom
from PIL import Image, ImageDraw
from scipy import ndimage


# =============================================================================
# Paths
# =============================================================================

PHASE4 = Path(
    str(phase4_root())
)

TRAINREADY = (
    PHASE4
    / "02_trainready_dataset"
)

MANIFEST_DIR = (
    TRAINREADY
    / "manifests"
)

CASE_MANIFEST = (
    MANIFEST_DIR
    / "phase4_case_manifest_v1.csv"
)

SLICE_MANIFEST = (
    MANIFEST_DIR
    / "phase4_slice_manifest_v1.csv"
)

TRIPLET_MANIFEST = (
    MANIFEST_DIR
    / "phase4_triplet_manifest_v1.csv"
)

PILOT_ROOT = (
    TRAINREADY
    / "hu_slices_384_pilot"
)

CACHE_DIR = (
    PILOT_ROOT
    / "cases"
)

METADATA_DIR = (
    PILOT_ROOT
    / "metadata"
)

PREVIEW_DIR = (
    PILOT_ROOT
    / "previews"
)

AUDIT_DIR = (
    TRAINREADY
    / "audits"
    / "hu384_pilot_v1"
)

for directory in [
    CACHE_DIR,
    METADATA_DIR,
    PREVIEW_DIR,
    AUDIT_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


SELECTION_OUTPUT = (
    AUDIT_DIR
    / "pilot_case_selection_v1.csv"
)

CASE_OUTPUT = (
    AUDIT_DIR
    / "hu384_pilot_case_results_v1.csv"
)

ERROR_OUTPUT = (
    AUDIT_DIR
    / "hu384_pilot_errors_v1.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "hu384_pilot_build_summary_v1.json"
)


# =============================================================================
# Configuration
# =============================================================================

TARGET_HEIGHT = 384
TARGET_WIDTH = 384

CASES_PER_SPLIT = 20
RANDOM_SEED = 20260715

BODY_THRESHOLD_HU = -850.0

# Crop remains deliberately broad to preserve:
# lungs, pleura, mediastinum, chest wall, and extra-pulmonary structures.
MINIMUM_SQUARE_FRACTION = 0.82
MARGIN_FRACTION = 0.05
MINIMUM_MARGIN_PIXELS = 16

AIR_PADDING_HU = -1024.0

EXPECTED_SPLITS = [
    "train",
    "val",
    "test",
]

RESAMPLING = getattr(
    Image,
    "Resampling",
    Image,
).BILINEAR


# =============================================================================
# Helpers
# =============================================================================

def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_csv_text(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file does not exist: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={
            "case_id": str,
            "sop_uid": str,
        },
        keep_default_na=False,
        low_memory=False,
    )


def normalize_case_id(
    value: Any,
) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {
        "",
        "nan",
        "none",
        "null",
    }:
        return ""

    return text


def safe_name(
    value: str,
) -> str:
    return re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value),
    )


def safe_float(
    value: Any,
    default: float,
) -> float:
    try:
        result = float(value)

        if math.isfinite(result):
            return result
    except Exception:
        pass

    return default


def bool_value(
    value: Any,
) -> bool:
    if isinstance(value, bool):
        return value

    return (
        str(value)
        .strip()
        .lower()
        in {
            "true",
            "1",
            "yes",
        }
    )


def write_json(
    path: Path,
    payload: Any,
) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def select_pilot_cases(
    case_df: pd.DataFrame,
) -> pd.DataFrame:
    rng = np.random.default_rng(
        RANDOM_SEED
    )

    selected_parts = []

    case_df = case_df.copy()

    case_df["case_id"] = (
        case_df["case_id"]
        .map(normalize_case_id)
    )

    case_df["rows_numeric"] = pd.to_numeric(
        case_df["rows"],
        errors="coerce",
    )

    case_df["columns_numeric"] = pd.to_numeric(
        case_df["columns"],
        errors="coerce",
    )

    case_df["irregular_bool"] = (
        case_df["irregular_spacing"]
        .map(bool_value)
    )

    case_df["is_special"] = (
        case_df["irregular_bool"]
        | (
            case_df["rows_numeric"]
            != 512
        )
        | (
            case_df["columns_numeric"]
            != 512
        )
        | (
            case_df["geometry_qc"]
            .astype(str)
            .str.strip()
            != "ok"
        )
    )

    for split in EXPECTED_SPLITS:
        split_df = case_df[
            case_df["split"]
            .astype(str)
            .str.lower()
            == split
        ].copy()

        if len(split_df) < CASES_PER_SPLIT:
            raise RuntimeError(
                f"Split {split} has fewer than "
                f"{CASES_PER_SPLIT} cases."
            )

        special_df = (
            split_df[
                split_df["is_special"]
            ]
            .sort_values(
                "case_id"
            )
        )

        selected_special = special_df.head(
            CASES_PER_SPLIT
        )

        selected_ids = set(
            selected_special["case_id"]
        )

        remaining_needed = (
            CASES_PER_SPLIT
            - len(selected_special)
        )

        normal_df = split_df[
            ~split_df["case_id"]
            .isin(selected_ids)
        ].copy()

        if remaining_needed > 0:
            available_indices = (
                normal_df.index
                .to_numpy()
            )

            chosen_indices = rng.choice(
                available_indices,
                size=remaining_needed,
                replace=False,
            )

            selected_normal = (
                normal_df.loc[
                    chosen_indices
                ]
            )
        else:
            selected_normal = (
                normal_df.iloc[0:0]
            )

        selected_split = pd.concat(
            [
                selected_special,
                selected_normal,
            ],
            ignore_index=True,
        )

        selected_split[
            "pilot_selection_reason"
        ] = np.where(
            selected_split[
                "is_special"
            ],
            "priority_geometry_case",
            "deterministic_random_case",
        )

        selected_parts.append(
            selected_split
        )

    selected_df = pd.concat(
        selected_parts,
        ignore_index=True,
    )

    return selected_df.sort_values(
        [
            "split",
            "case_id",
        ]
    )


def largest_body_component(
    hu_slice: np.ndarray,
) -> np.ndarray:
    initial_mask = (
        hu_slice
        > BODY_THRESHOLD_HU
    )

    initial_mask = ndimage.binary_closing(
        initial_mask,
        structure=np.ones(
            (7, 7),
            dtype=bool,
        ),
        iterations=2,
    )

    labels, component_count = (
        ndimage.label(
            initial_mask
        )
    )

    if component_count == 0:
        return np.zeros_like(
            initial_mask,
            dtype=bool,
        )

    component_sizes = np.bincount(
        labels.ravel()
    )

    if len(component_sizes) <= 1:
        return np.zeros_like(
            initial_mask,
            dtype=bool,
        )

    component_sizes[0] = 0

    largest_label = int(
        np.argmax(
            component_sizes
        )
    )

    largest_mask = (
        labels
        == largest_label
    )

    largest_mask = ndimage.binary_fill_holes(
        largest_mask
    )

    largest_mask = ndimage.binary_closing(
        largest_mask,
        structure=np.ones(
            (9, 9),
            dtype=bool,
        ),
        iterations=1,
    )

    return largest_mask.astype(
        bool
    )


def determine_case_crop(
    hu_volume: np.ndarray,
) -> dict[str, Any]:
    if hu_volume.ndim != 3:
        raise ValueError(
            f"HU volume must be 3D, got {hu_volume.shape}"
        )

    slice_count, height, width = (
        hu_volume.shape
    )

    union_mask = np.zeros(
        (height, width),
        dtype=bool,
    )

    valid_mask_slices = 0

    for slice_index in range(
        slice_count
    ):
        body_mask = largest_body_component(
            hu_volume[slice_index]
        )

        if (
            body_mask.sum()
            >= 0.03
            * height
            * width
        ):
            union_mask |= body_mask
            valid_mask_slices += 1

    fallback_full_frame = False

    if (
        valid_mask_slices == 0
        or union_mask.sum()
        < 0.08
        * height
        * width
    ):
        y0 = 0
        x0 = 0
        y1 = height
        x1 = width
        fallback_full_frame = True
    else:
        coordinates = np.argwhere(
            union_mask
        )

        y0 = int(
            coordinates[:, 0].min()
        )

        y1 = int(
            coordinates[:, 0].max()
            + 1
        )

        x0 = int(
            coordinates[:, 1].min()
        )

        x1 = int(
            coordinates[:, 1].max()
            + 1
        )

        margin = max(
            MINIMUM_MARGIN_PIXELS,
            int(
                round(
                    MARGIN_FRACTION
                    * max(
                        height,
                        width,
                    )
                )
            ),
        )

        y0 = max(
            0,
            y0 - margin,
        )

        x0 = max(
            0,
            x0 - margin,
        )

        y1 = min(
            height,
            y1 + margin,
        )

        x1 = min(
            width,
            x1 + margin,
        )

    crop_height = (
        y1 - y0
    )

    crop_width = (
        x1 - x0
    )

    minimum_square_side = int(
        round(
            MINIMUM_SQUARE_FRACTION
            * min(
                height,
                width,
            )
        )
    )

    square_side = max(
        crop_height,
        crop_width,
        minimum_square_side,
    )

    return {
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "crop_height": crop_height,
        "crop_width": crop_width,
        "square_side": square_side,
        "original_height": height,
        "original_width": width,
        "valid_mask_slices": (
            valid_mask_slices
        ),
        "fallback_full_frame": (
            fallback_full_frame
        ),
        "body_union_fraction": float(
            union_mask.mean()
        ),
    }


def crop_pad_resize(
    hu_slice: np.ndarray,
    crop: dict[str, Any],
) -> np.ndarray:
    y0 = int(crop["y0"])
    y1 = int(crop["y1"])
    x0 = int(crop["x0"])
    x1 = int(crop["x1"])

    cropped = hu_slice[
        y0:y1,
        x0:x1,
    ].astype(
        np.float32,
        copy=False,
    )

    crop_height, crop_width = (
        cropped.shape
    )

    square_side = int(
        crop["square_side"]
    )

    square = np.full(
        (
            square_side,
            square_side,
        ),
        AIR_PADDING_HU,
        dtype=np.float32,
    )

    offset_y = (
        square_side
        - crop_height
    ) // 2

    offset_x = (
        square_side
        - crop_width
    ) // 2

    square[
        offset_y:
        offset_y + crop_height,
        offset_x:
        offset_x + crop_width,
    ] = cropped

    image = Image.fromarray(
        square,
        mode="F",
    )

    resized = image.resize(
        (
            TARGET_WIDTH,
            TARGET_HEIGHT,
        ),
        resample=RESAMPLING,
    )

    output = np.asarray(
        resized,
        dtype=np.float32,
    )

    output = np.rint(
        output
    )

    output = np.clip(
        output,
        -32768,
        32767,
    ).astype(
        np.int16
    )

    return output


def window_to_uint8(
    hu_slice: np.ndarray,
    low: float = -1200.0,
    high: float = 400.0,
) -> np.ndarray:
    clipped = np.clip(
        hu_slice.astype(
            np.float32
        ),
        low,
        high,
    )

    normalized = (
        clipped - low
    ) / (
        high - low
    )

    return np.rint(
        normalized * 255.0
    ).astype(
        np.uint8
    )


def save_preview(
    original_hu: np.ndarray,
    cached_hu: np.ndarray,
    crop: dict[str, Any],
    output_path: Path,
) -> None:
    original_uint8 = window_to_uint8(
        original_hu
    )

    cached_uint8 = window_to_uint8(
        cached_hu
    )

    original_image = Image.fromarray(
        original_uint8,
        mode="L",
    ).convert(
        "RGB"
    )

    draw = ImageDraw.Draw(
        original_image
    )

    draw.rectangle(
        [
            int(crop["x0"]),
            int(crop["y0"]),
            max(
                int(crop["x0"]),
                int(crop["x1"]) - 1,
            ),
            max(
                int(crop["y0"]),
                int(crop["y1"]) - 1,
            ),
        ],
        outline=(
            255,
            255,
            255,
        ),
        width=3,
    )

    cached_image = Image.fromarray(
        cached_uint8,
        mode="L",
    ).convert(
        "RGB"
    )

    original_image.thumbnail(
        (
            512,
            512,
        )
    )

    cached_image = cached_image.resize(
        (
            original_image.height,
            original_image.height,
        ),
        resample=RESAMPLING,
    )

    canvas = Image.new(
        "RGB",
        (
            original_image.width
            + cached_image.width,
            max(
                original_image.height,
                cached_image.height,
            ),
        ),
        color=(
            0,
            0,
            0,
        ),
    )

    canvas.paste(
        original_image,
        (
            0,
            0,
        ),
    )

    canvas.paste(
        cached_image,
        (
            original_image.width,
            0,
        ),
    )

    canvas.save(
        output_path
    )


def read_case_hu(
    case_slice_df: pd.DataFrame,
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
]:
    hu_slices = []
    dicom_metadata = []

    expected_shape = None

    for _, row in case_slice_df.iterrows():
        dicom_path = Path(
            str(
                row[
                    "absolute_dicom_path"
                ]
            )
        )

        dataset = pydicom.dcmread(
            str(dicom_path)
        )

        pixel_array = (
            dataset.pixel_array
        )

        if pixel_array.ndim != 2:
            raise RuntimeError(
                f"Expected a 2D DICOM slice, got "
                f"{pixel_array.shape}: {dicom_path}"
            )

        if expected_shape is None:
            expected_shape = (
                pixel_array.shape
            )

        if (
            pixel_array.shape
            != expected_shape
        ):
            raise RuntimeError(
                "Mixed image dimensions inside case: "
                f"{expected_shape} vs {pixel_array.shape}"
            )

        slope = safe_float(
            getattr(
                dataset,
                "RescaleSlope",
                1.0,
            ),
            1.0,
        )

        intercept = safe_float(
            getattr(
                dataset,
                "RescaleIntercept",
                0.0,
            ),
            0.0,
        )

        hu_slice = (
            pixel_array.astype(
                np.float32
            )
            * slope
            + intercept
        )

        hu_slices.append(
            hu_slice
        )

        dicom_metadata.append(
            {
                "dicom_path": str(
                    row[
                        "dicom_path"
                    ]
                ),
                "slice_index": int(
                    row[
                        "slice_index"
                    ]
                ),
                "z_position_mm": float(
                    row[
                        "z_position_mm"
                    ]
                ),
                "instance_number": (
                    str(
                        row[
                            "instance_number"
                        ]
                    )
                ),
                "sop_uid": str(
                    row[
                        "sop_uid"
                    ]
                ),
                "rescale_slope": (
                    slope
                ),
                "rescale_intercept": (
                    intercept
                ),
                "photometric_interpretation": str(
                    getattr(
                        dataset,
                        "PhotometricInterpretation",
                        "",
                    )
                ),
                "pixel_representation": str(
                    getattr(
                        dataset,
                        "PixelRepresentation",
                        "",
                    )
                ),
            }
        )

    return (
        np.stack(
            hu_slices,
            axis=0,
        ),
        dicom_metadata,
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print()
    print("=" * 72)
    print(
        " Phase 4 HU 384 Pilot Builder v1"
    )
    print("=" * 72)
    print(
        f"Pilot policy: {CASES_PER_SPLIT} cases "
        f"per split, {CASES_PER_SPLIT * 3} total"
    )
    print()

    case_df = read_csv_text(
        CASE_MANIFEST
    )

    slice_df = read_csv_text(
        SLICE_MANIFEST
    )

    triplet_df = read_csv_text(
        TRIPLET_MANIFEST
    )

    selected_df = select_pilot_cases(
        case_df
    )

    selected_columns = [
        "case_id",
        "split",
        "rows",
        "columns",
        "slice_count",
        "triplet_count",
        "valid_triplet_count",
        "slice_thickness_mm",
        "audited_median_z_spacing_mm",
        "irregular_spacing",
        "geometry_qc",
        "is_special",
        "pilot_selection_reason",
    ]

    selected_df[
        selected_columns
    ].to_csv(
        SELECTION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    selected_case_ids = set(
        selected_df[
            "case_id"
        ].astype(str)
    )

    selected_slice_df = slice_df[
        slice_df["case_id"]
        .astype(str)
        .isin(
            selected_case_ids
        )
    ].copy()

    selected_triplet_df = triplet_df[
        triplet_df["case_id"]
        .astype(str)
        .isin(
            selected_case_ids
        )
    ].copy()

    case_results = []
    errors = []

    processed_cases = 0
    processed_slices = 0
    total_output_bytes = 0

    for _, case_row in (
        selected_df.iterrows()
    ):
        case_id = normalize_case_id(
            case_row["case_id"]
        )

        split = str(
            case_row["split"]
        ).strip().lower()

        case_filename = (
            safe_name(case_id)
            + ".npy"
        )

        metadata_filename = (
            safe_name(case_id)
            + ".json"
        )

        preview_filename = (
            safe_name(case_id)
            + ".png"
        )

        split_cache_dir = (
            CACHE_DIR
            / split
        )

        split_metadata_dir = (
            METADATA_DIR
            / split
        )

        split_preview_dir = (
            PREVIEW_DIR
            / split
        )

        for directory in [
            split_cache_dir,
            split_metadata_dir,
            split_preview_dir,
        ]:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        output_npy = (
            split_cache_dir
            / case_filename
        )

        output_metadata = (
            split_metadata_dir
            / metadata_filename
        )

        output_preview = (
            split_preview_dir
            / preview_filename
        )

        try:
            case_slice_df = (
                selected_slice_df[
                    selected_slice_df[
                        "case_id"
                    ].astype(str)
                    == case_id
                ]
                .copy()
            )

            case_slice_df[
                "slice_index"
            ] = pd.to_numeric(
                case_slice_df[
                    "slice_index"
                ],
                errors="raise",
            ).astype(int)

            case_slice_df = (
                case_slice_df.sort_values(
                    "slice_index"
                )
            )

            expected_slice_count = int(
                case_row[
                    "slice_count"
                ]
            )

            if (
                len(case_slice_df)
                != expected_slice_count
            ):
                raise RuntimeError(
                    f"Slice count mismatch: "
                    f"manifest={expected_slice_count}, "
                    f"rows={len(case_slice_df)}"
                )

            hu_volume, dicom_metadata = (
                read_case_hu(
                    case_slice_df
                )
            )

            crop = determine_case_crop(
                hu_volume
            )

            cached_slices = [
                crop_pad_resize(
                    hu_volume[index],
                    crop,
                )
                for index in range(
                    hu_volume.shape[0]
                )
            ]

            cached_volume = np.stack(
                cached_slices,
                axis=0,
            )

            if cached_volume.shape != (
                expected_slice_count,
                TARGET_HEIGHT,
                TARGET_WIDTH,
            ):
                raise RuntimeError(
                    "Unexpected cached volume shape: "
                    f"{cached_volume.shape}"
                )

            if (
                cached_volume.dtype
                != np.int16
            ):
                raise RuntimeError(
                    "Cached volume is not int16."
                )

            np.save(
                output_npy,
                cached_volume,
                allow_pickle=False,
            )

            middle_index = (
                expected_slice_count
                // 2
            )

            save_preview(
                original_hu=(
                    hu_volume[
                        middle_index
                    ]
                ),
                cached_hu=(
                    cached_volume[
                        middle_index
                    ]
                ),
                crop=crop,
                output_path=(
                    output_preview
                ),
            )

            case_triplets = (
                selected_triplet_df[
                    selected_triplet_df[
                        "case_id"
                    ].astype(str)
                    == case_id
                ]
            )

            valid_triplet_count = int(
                case_triplets[
                    "valid_triplet"
                ]
                .map(bool_value)
                .sum()
            )

            slope_values = sorted(
                {
                    float(
                        item[
                            "rescale_slope"
                        ]
                    )
                    for item
                    in dicom_metadata
                }
            )

            intercept_values = sorted(
                {
                    float(
                        item[
                            "rescale_intercept"
                        ]
                    )
                    for item
                    in dicom_metadata
                }
            )

            photometric_values = sorted(
                {
                    str(
                        item[
                            "photometric_interpretation"
                        ]
                    )
                    for item
                    in dicom_metadata
                }
            )

            metadata_payload = {
                "version": (
                    "hu384_pilot_v1"
                ),
                "generated_utc": (
                    utc_now()
                ),
                "case_id": case_id,
                "split": split,
                "source_slice_count": (
                    expected_slice_count
                ),
                "output_shape": list(
                    cached_volume.shape
                ),
                "output_dtype": str(
                    cached_volume.dtype
                ),
                "crop": crop,
                "hu_statistics": {
                    "source_min": float(
                        np.min(
                            hu_volume
                        )
                    ),
                    "source_max": float(
                        np.max(
                            hu_volume
                        )
                    ),
                    "source_p001": float(
                        np.quantile(
                            hu_volume,
                            0.001,
                        )
                    ),
                    "source_p999": float(
                        np.quantile(
                            hu_volume,
                            0.999,
                        )
                    ),
                    "cached_min": int(
                        cached_volume.min()
                    ),
                    "cached_max": int(
                        cached_volume.max()
                    ),
                    "cached_p001": float(
                        np.quantile(
                            cached_volume,
                            0.001,
                        )
                    ),
                    "cached_p999": float(
                        np.quantile(
                            cached_volume,
                            0.999,
                        )
                    ),
                },
                "rescale_slope_values": (
                    slope_values
                ),
                "rescale_intercept_values": (
                    intercept_values
                ),
                "photometric_interpretations": (
                    photometric_values
                ),
                "monochrome1_inverted": False,
                "valid_triplet_count": (
                    valid_triplet_count
                ),
                "source_slices": (
                    dicom_metadata
                ),
                "output_npy": str(
                    output_npy
                ),
                "output_preview": str(
                    output_preview
                ),
            }

            write_json(
                output_metadata,
                metadata_payload,
            )

            output_bytes = int(
                output_npy.stat().st_size
            )

            total_output_bytes += (
                output_bytes
            )

            processed_cases += 1
            processed_slices += (
                expected_slice_count
            )

            crop_area_fraction = (
                crop["crop_height"]
                * crop["crop_width"]
                / (
                    crop[
                        "original_height"
                    ]
                    * crop[
                        "original_width"
                    ]
                )
            )

            case_results.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "status": "ok",
                    "slice_count": (
                        expected_slice_count
                    ),
                    "valid_triplet_count": (
                        valid_triplet_count
                    ),
                    "source_rows": int(
                        hu_volume.shape[1]
                    ),
                    "source_columns": int(
                        hu_volume.shape[2]
                    ),
                    "output_shape": (
                        "x".join(
                            str(value)
                            for value
                            in cached_volume.shape
                        )
                    ),
                    "output_dtype": str(
                        cached_volume.dtype
                    ),
                    "crop_y0": crop["y0"],
                    "crop_y1": crop["y1"],
                    "crop_x0": crop["x0"],
                    "crop_x1": crop["x1"],
                    "crop_height": (
                        crop[
                            "crop_height"
                        ]
                    ),
                    "crop_width": (
                        crop[
                            "crop_width"
                        ]
                    ),
                    "square_side": (
                        crop[
                            "square_side"
                        ]
                    ),
                    "crop_area_fraction": (
                        crop_area_fraction
                    ),
                    "body_union_fraction": (
                        crop[
                            "body_union_fraction"
                        ]
                    ),
                    "fallback_full_frame": (
                        crop[
                            "fallback_full_frame"
                        ]
                    ),
                    "source_hu_min": float(
                        hu_volume.min()
                    ),
                    "source_hu_max": float(
                        hu_volume.max()
                    ),
                    "cached_hu_min": int(
                        cached_volume.min()
                    ),
                    "cached_hu_max": int(
                        cached_volume.max()
                    ),
                    "photometric_values": (
                        "|".join(
                            photometric_values
                        )
                    ),
                    "npy_bytes": (
                        output_bytes
                    ),
                    "npy_path": str(
                        output_npy
                    ),
                    "metadata_path": str(
                        output_metadata
                    ),
                    "preview_path": str(
                        output_preview
                    ),
                }
            )

        except Exception as exc:
            errors.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "error": str(exc),
                    "traceback": (
                        traceback.format_exc()
                    ),
                }
            )

            case_results.append(
                {
                    "case_id": case_id,
                    "split": split,
                    "status": "error",
                    "error": str(exc),
                }
            )

        current_index = (
            len(case_results)
        )

        if (
            current_index % 10 == 0
            or current_index
            == len(selected_df)
        ):
            print(
                f"Pilot cases processed: "
                f"{current_index}/"
                f"{len(selected_df)} | "
                f"successful={processed_cases} | "
                f"errors={len(errors)}"
            )

    result_df = pd.DataFrame(
        case_results
    )

    result_df.to_csv(
        CASE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        errors,
        columns=[
            "case_id",
            "split",
            "error",
            "traceback",
        ],
    ).to_csv(
        ERROR_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    selected_split_counts = (
        selected_df["split"]
        .value_counts()
        .to_dict()
    )

    special_case_count = int(
        selected_df[
            "is_special"
        ].sum()
    )

    estimated_full_bytes = None
    estimated_full_gib = None

    if processed_slices > 0:
        bytes_per_slice = (
            total_output_bytes
            / processed_slices
        )

        estimated_full_bytes = int(
            round(
                bytes_per_slice
                * 77756
            )
        )

        estimated_full_gib = (
            estimated_full_bytes
            / (
                1024 ** 3
            )
        )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "requested_cases_per_split": (
            CASES_PER_SPLIT
        ),
        "selected_cases": int(
            len(selected_df)
        ),
        "selected_split_counts": {
            str(key): int(value)
            for key, value
            in selected_split_counts.items()
        },
        "selected_special_cases": (
            special_case_count
        ),
        "successful_cases": (
            processed_cases
        ),
        "failed_cases": int(
            len(errors)
        ),
        "processed_slices": (
            processed_slices
        ),
        "total_output_bytes": (
            total_output_bytes
        ),
        "estimated_full_cache_bytes": (
            estimated_full_bytes
        ),
        "estimated_full_cache_gib": (
            estimated_full_gib
        ),
        "output_resolution": [
            TARGET_HEIGHT,
            TARGET_WIDTH,
        ],
        "output_dtype": "int16",
        "monochrome1_inverted": False,
        "outputs": {
            "selection": str(
                SELECTION_OUTPUT
            ),
            "case_results": str(
                CASE_OUTPUT
            ),
            "errors": str(
                ERROR_OUTPUT
            ),
            "cache_root": str(
                CACHE_DIR
            ),
            "metadata_root": str(
                METADATA_DIR
            ),
            "preview_root": str(
                PREVIEW_DIR
            ),
        },
    }

    write_json(
        SUMMARY_OUTPUT,
        summary,
    )

    print()
    print("=" * 72)
    print(
        " Phase 4 HU 384 Pilot Build Summary"
    )
    print("=" * 72)
    print(
        f"Selected cases           : "
        f"{len(selected_df)}"
    )
    print(
        f"Split counts             : "
        f"{selected_split_counts}"
    )
    print(
        f"Priority geometry cases  : "
        f"{special_case_count}"
    )
    print(
        f"Successful cases         : "
        f"{processed_cases}"
    )
    print(
        f"Failed cases             : "
        f"{len(errors)}"
    )
    print(
        f"Processed slices         : "
        f"{processed_slices}"
    )
    print(
        f"Output resolution        : "
        f"{TARGET_HEIGHT}x{TARGET_WIDTH}"
    )
    print(
        f"Output dtype             : int16"
    )

    if estimated_full_gib is not None:
        print(
            f"Estimated full cache GiB : "
            f"{estimated_full_gib:.3f}"
        )

    print()
    print(
        f"Pilot cache: {CACHE_DIR}"
    )
    print(
        f"Previews   : {PREVIEW_DIR}"
    )
    print(
        f"Summary    : {SUMMARY_OUTPUT}"
    )
    print("=" * 72)

    if errors:
        raise RuntimeError(
            f"HU pilot completed with "
            f"{len(errors)} failed cases."
        )

    print()
    print(
        "Phase 4 HU 384 pilot build completed successfully."
    )


if __name__ == "__main__":
    main()
