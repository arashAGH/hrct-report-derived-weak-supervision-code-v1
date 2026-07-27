#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import importlib.util
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
)


PHASE4 = Path(
    str(phase4_root())
)

BUILDER_SCRIPT = (
    PHASE4
    / "phase4_build_hu384_pilot_v1.py"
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

SELECTION_CSV = (
    AUDIT_DIR
    / "pilot_case_selection_v1.csv"
)

SUPPLEMENTAL_RESULTS = (
    AUDIT_DIR
    / "special_case_completion_results_v1.csv"
)

SUPPLEMENTAL_SUMMARY = (
    AUDIT_DIR
    / "special_case_completion_summary_v1.json"
)


MONTAGE_COLUMNS = 4
THUMBNAIL_WIDTH = 460
THUMBNAIL_HEIGHT = 240
LABEL_HEIGHT = 28

EXPECTED_HEIGHT = 384
EXPECTED_WIDTH = 384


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


def bool_value(
    value,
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


def load_builder_module():
    if not BUILDER_SCRIPT.exists():
        raise FileNotFoundError(
            f"Pilot builder script missing: {BUILDER_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "phase4_hu384_builder",
        BUILDER_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load the HU pilot builder."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def create_montage(
    split: str,
    preview_paths: list[Path],
) -> Path:
    if not preview_paths:
        raise RuntimeError(
            f"No preview images found for split {split}."
        )

    cell_width = THUMBNAIL_WIDTH
    cell_height = (
        THUMBNAIL_HEIGHT
        + LABEL_HEIGHT
    )

    row_count = int(
        np.ceil(
            len(preview_paths)
            / MONTAGE_COLUMNS
        )
    )

    canvas = Image.new(
        "RGB",
        (
            MONTAGE_COLUMNS
            * cell_width,
            row_count
            * cell_height,
        ),
        color=(
            20,
            20,
            20,
        ),
    )

    draw = ImageDraw.Draw(
        canvas
    )

    for index, preview_path in enumerate(
        preview_paths
    ):
        image = Image.open(
            preview_path
        ).convert(
            "RGB"
        )

        image.thumbnail(
            (
                THUMBNAIL_WIDTH - 10,
                THUMBNAIL_HEIGHT - 10,
            )
        )

        column = (
            index
            % MONTAGE_COLUMNS
        )

        row = (
            index
            // MONTAGE_COLUMNS
        )

        x0 = (
            column
            * cell_width
        )

        y0 = (
            row
            * cell_height
        )

        paste_x = (
            x0
            + (
                cell_width
                - image.width
            )
            // 2
        )

        paste_y = (
            y0
            + (
                THUMBNAIL_HEIGHT
                - image.height
            )
            // 2
        )

        canvas.paste(
            image,
            (
                paste_x,
                paste_y,
            ),
        )

        label = (
            preview_path.stem
        )

        draw.text(
            (
                x0 + 8,
                y0
                + THUMBNAIL_HEIGHT
                + 5,
            ),
            label,
            fill=(
                255,
                255,
                255,
            ),
        )

    output_path = (
        AUDIT_DIR
        / f"hu384_preview_montage_{split}_v1.jpg"
    )

    canvas.save(
        output_path,
        quality=92,
    )

    return output_path


def main() -> None:
    print()
    print("=" * 72)
    print(
        " Phase 4 Special HU 384 QC Completion v1"
    )
    print("=" * 72)

    builder = load_builder_module()

    case_df = read_csv(
        CASE_MANIFEST
    )

    slice_df = read_csv(
        SLICE_MANIFEST
    )

    selection_df = read_csv(
        SELECTION_CSV
    )

    case_df["rows_numeric"] = pd.to_numeric(
        case_df["rows"],
        errors="coerce",
    )

    case_df["columns_numeric"] = pd.to_numeric(
        case_df["columns"],
        errors="coerce",
    )

    irregular_mask = (
        case_df[
            "irregular_spacing"
        ].map(bool_value)
    )

    non512_mask = (
        (
            case_df[
                "rows_numeric"
            ]
            != 512
        )
        | (
            case_df[
                "columns_numeric"
            ]
            != 512
        )
    )

    special_mask = (
        irregular_mask
        | non512_mask
    )

    special_df = case_df[
        special_mask
    ].copy()

    selected_case_ids = set(
        selection_df[
            "case_id"
        ].astype(str)
    )

    missing_special_df = special_df[
        ~special_df[
            "case_id"
        ].astype(str)
        .isin(
            selected_case_ids
        )
    ].copy()

    print(
        f"Total special geometry cases : "
        f"{len(special_df)}"
    )
    print(
        f"Already included in pilot    : "
        f"{len(special_df) - len(missing_special_df)}"
    )
    print(
        f"Remaining special cases      : "
        f"{len(missing_special_df)}"
    )
    print()

    result_rows = []

    for _, case_row in (
        missing_special_df.iterrows()
    ):
        case_id = str(
            case_row["case_id"]
        )

        split = str(
            case_row["split"]
        ).strip().lower()

        case_slice_df = slice_df[
            slice_df[
                "case_id"
            ].astype(str)
            == case_id
        ].copy()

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

        expected_slices = int(
            float(
                case_row[
                    "slice_count"
                ]
            )
        )

        if (
            len(case_slice_df)
            != expected_slices
        ):
            raise RuntimeError(
                f"Slice count mismatch for {case_id}: "
                f"{len(case_slice_df)} vs {expected_slices}"
            )

        hu_volume, dicom_metadata = (
            builder.read_case_hu(
                case_slice_df
            )
        )

        crop = (
            builder.determine_case_crop(
                hu_volume
            )
        )

        cached_volume = np.stack(
            [
                builder.crop_pad_resize(
                    hu_volume[index],
                    crop,
                )
                for index in range(
                    hu_volume.shape[0]
                )
            ],
            axis=0,
        )

        expected_shape = (
            expected_slices,
            EXPECTED_HEIGHT,
            EXPECTED_WIDTH,
        )

        if (
            cached_volume.shape
            != expected_shape
        ):
            raise RuntimeError(
                f"Unexpected output shape for {case_id}: "
                f"{cached_volume.shape}"
            )

        if (
            cached_volume.dtype
            != np.int16
        ):
            raise RuntimeError(
                f"Unexpected dtype for {case_id}: "
                f"{cached_volume.dtype}"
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

        safe_case_id = (
            builder.safe_name(
                case_id
            )
        )

        npy_path = (
            split_cache_dir
            / f"{safe_case_id}.npy"
        )

        metadata_path = (
            split_metadata_dir
            / f"{safe_case_id}.json"
        )

        preview_path = (
            split_preview_dir
            / f"{safe_case_id}.png"
        )

        np.save(
            npy_path,
            cached_volume,
            allow_pickle=False,
        )

        middle_index = (
            expected_slices
            // 2
        )

        builder.save_preview(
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
                preview_path
            ),
        )

        metadata = {
            "version": (
                "hu384_special_completion_v1"
            ),
            "generated_utc": utc_now(),
            "case_id": case_id,
            "split": split,
            "source_slice_count": (
                expected_slices
            ),
            "output_shape": list(
                cached_volume.shape
            ),
            "output_dtype": str(
                cached_volume.dtype
            ),
            "crop": crop,
            "hu_min": int(
                cached_volume.min()
            ),
            "hu_max": int(
                cached_volume.max()
            ),
            "source_slices": (
                dicom_metadata
            ),
            "output_npy": str(
                npy_path
            ),
            "output_preview": str(
                preview_path
            ),
        }

        metadata_path.write_text(
            json.dumps(
                metadata,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        result_rows.append(
            {
                "case_id": case_id,
                "split": split,
                "rows": (
                    case_row["rows"]
                ),
                "columns": (
                    case_row[
                        "columns"
                    ]
                ),
                "irregular_spacing": (
                    case_row[
                        "irregular_spacing"
                    ]
                ),
                "slice_count": (
                    expected_slices
                ),
                "shape": "x".join(
                    str(value)
                    for value
                    in cached_volume.shape
                ),
                "dtype": str(
                    cached_volume.dtype
                ),
                "hu_min": int(
                    cached_volume.min()
                ),
                "hu_max": int(
                    cached_volume.max()
                ),
                "fallback_full_frame": (
                    crop[
                        "fallback_full_frame"
                    ]
                ),
                "status": "passed",
                "npy_path": str(
                    npy_path
                ),
                "preview_path": str(
                    preview_path
                ),
            }
        )

        print(
            f"Completed special case: "
            f"{case_id} | "
            f"{cached_volume.shape} | "
            f"HU {cached_volume.min()} "
            f"to {cached_volume.max()}"
        )

    pd.DataFrame(
        result_rows,
        columns=[
            "case_id",
            "split",
            "rows",
            "columns",
            "irregular_spacing",
            "slice_count",
            "shape",
            "dtype",
            "hu_min",
            "hu_max",
            "fallback_full_frame",
            "status",
            "npy_path",
            "preview_path",
        ],
    ).to_csv(
        SUPPLEMENTAL_RESULTS,
        index=False,
        encoding="utf-8-sig",
    )

    montage_paths = {}

    for split in [
        "train",
        "val",
        "test",
    ]:
        split_previews = sorted(
            (
                PREVIEW_DIR
                / split
            ).glob(
                "*.png"
            )
        )

        montage_path = create_montage(
            split=split,
            preview_paths=(
                split_previews
            ),
        )

        montage_paths[
            split
        ] = str(
            montage_path
        )

    total_special_cached = 0

    for _, row in special_df.iterrows():
        case_id = str(
            row["case_id"]
        )

        split = str(
            row["split"]
        ).lower()

        expected_path = (
            CACHE_DIR
            / split
            / (
                builder.safe_name(
                    case_id
                )
                + ".npy"
            )
        )

        if expected_path.exists():
            total_special_cached += 1

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "total_special_cases": int(
            len(special_df)
        ),
        "previously_cached_special_cases": int(
            len(special_df)
            - len(
                missing_special_df
            )
        ),
        "supplemental_cases_processed": int(
            len(result_rows)
        ),
        "total_special_cases_now_cached": int(
            total_special_cached
        ),
        "all_special_cases_covered": bool(
            total_special_cached
            == len(special_df)
        ),
        "montages": montage_paths,
        "supplemental_results": str(
            SUPPLEMENTAL_RESULTS
        ),
    }

    SUPPLEMENTAL_SUMMARY.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 72)
    print(
        " Phase 4 Special HU 384 QC Summary"
    )
    print("=" * 72)
    print(
        f"Total special cases       : "
        f"{len(special_df)}"
    )
    print(
        f"Supplemental processed    : "
        f"{len(result_rows)}"
    )
    print(
        f"Special cases now cached  : "
        f"{total_special_cached}"
    )
    print(
        f"All special cases covered : "
        f"{summary['all_special_cases_covered']}"
    )
    print()
    print(
        f"Train montage: "
        f"{montage_paths['train']}"
    )
    print(
        f"Val montage  : "
        f"{montage_paths['val']}"
    )
    print(
        f"Test montage : "
        f"{montage_paths['test']}"
    )
    print(
        f"Summary      : "
        f"{SUPPLEMENTAL_SUMMARY}"
    )
    print("=" * 72)

    if not summary[
        "all_special_cases_covered"
    ]:
        raise RuntimeError(
            "Not all special geometry cases "
            "were cached successfully."
        )

    print()
    print(
        "Phase 4 special HU 384 QC "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
