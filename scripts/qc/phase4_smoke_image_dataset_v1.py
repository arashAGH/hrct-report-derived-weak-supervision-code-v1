#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset


PHASE4 = Path(
    str(phase4_root())
)

DATASET_SCRIPT = (
    PHASE4
    / "phase4_image_dataset_v1.py"
)

TRAINREADY = (
    PHASE4
    / "02_trainready_dataset"
)

MANIFEST_DIR = (
    TRAINREADY
    / "manifests"
)

TRIPLET_MANIFEST = (
    MANIFEST_DIR
    / "phase4_image_valid_triplets_v1.csv"
)

AUDIT_DIR = (
    TRAINREADY
    / "audits"
    / "image_dataset_smoke_v1"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SAMPLE_OUTPUT = (
    AUDIT_DIR
    / "image_dataset_smoke_samples_v1.csv"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "image_dataset_smoke_summary_v1.json"
)


EXPECTED_TRIPLETS = {
    "train": 51646,
    "val": 11031,
    "test": 11079,
}

EXPECTED_CASES = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

SAMPLES_PER_SPLIT = 32
BATCH_SIZE = 4


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def load_dataset_module():
    if not DATASET_SCRIPT.exists():
        raise FileNotFoundError(
            f"Dataset script missing: "
            f"{DATASET_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "phase4_image_dataset",
        DATASET_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load Dataset module."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temporary_path = Path(
        str(path) + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(
        path
    )


def main() -> None:
    print()
    print("=" * 76)
    print(
        " Phase 4 Image Dataset Smoke Test v1"
    )
    print("=" * 76)

    dataset_module = (
        load_dataset_module()
    )

    DatasetClass = (
        dataset_module
        .Phase4TripletDataset
    )

    manifest_df = pd.read_csv(
        TRIPLET_MANIFEST,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )

    if manifest_df["case_id"].eq("").any():
        raise RuntimeError(
            "Empty case IDs exist in triplet manifest."
        )

    manifest_df["split"] = (
        manifest_df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    total_triplets = int(
        len(manifest_df)
    )

    if total_triplets != sum(
        EXPECTED_TRIPLETS.values()
    ):
        raise RuntimeError(
            f"Total triplets={total_triplets}, "
            f"expected="
            f"{sum(EXPECTED_TRIPLETS.values())}."
        )

    split_case_sets = {}

    for split in [
        "train",
        "val",
        "test",
    ]:
        split_df = manifest_df[
            manifest_df["split"]
            == split
        ]

        triplet_count = int(
            len(split_df)
        )

        if (
            triplet_count
            != EXPECTED_TRIPLETS[
                split
            ]
        ):
            raise RuntimeError(
                f"{split} triplets="
                f"{triplet_count}, expected="
                f"{EXPECTED_TRIPLETS[split]}."
            )

        case_set = set(
            split_df[
                "case_id"
            ].astype(str)
        )

        split_case_sets[
            split
        ] = case_set

        if (
            len(case_set)
            != EXPECTED_CASES[
                split
            ]
        ):
            raise RuntimeError(
                f"{split} cases="
                f"{len(case_set)}, expected="
                f"{EXPECTED_CASES[split]}."
            )

    train_val_overlap = (
        split_case_sets["train"]
        & split_case_sets["val"]
    )

    train_test_overlap = (
        split_case_sets["train"]
        & split_case_sets["test"]
    )

    val_test_overlap = (
        split_case_sets["val"]
        & split_case_sets["test"]
    )

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):
        raise RuntimeError(
            "Case leakage exists between splits."
        )

    sample_rows = []
    split_summaries = {}
    first_batch_for_device = None

    for split in [
        "train",
        "val",
        "test",
    ]:
        dataset = DatasetClass(
            split=split,
            return_metadata=True,
        )

        if len(dataset) != (
            EXPECTED_TRIPLETS[
                split
            ]
        ):
            raise RuntimeError(
                f"Dataset length mismatch for "
                f"{split}: {len(dataset)}."
            )

        sample_count = min(
            SAMPLES_PER_SPLIT,
            len(dataset),
        )

        selected_indices = np.unique(
            np.linspace(
                0,
                len(dataset) - 1,
                sample_count,
                dtype=int,
            )
        )

        subset = Subset(
            dataset,
            selected_indices.tolist(),
        )

        loader = DataLoader(
            subset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
        )

        split_values = []
        processed_samples = 0

        for batch in loader:
            images = batch[
                "image"
            ]

            metadata = batch[
                "metadata"
            ]

            if images.ndim != 4:
                raise RuntimeError(
                    f"{split}: batch is not 4D: "
                    f"{images.shape}."
                )

            if tuple(
                images.shape[1:]
            ) != (
                3,
                384,
                384,
            ):
                raise RuntimeError(
                    f"{split}: incorrect batch shape: "
                    f"{images.shape}."
                )

            if (
                images.dtype
                != torch.float32
            ):
                raise RuntimeError(
                    f"{split}: incorrect dtype: "
                    f"{images.dtype}."
                )

            if not torch.isfinite(
                images
            ).all():
                raise RuntimeError(
                    f"{split}: non-finite values "
                    "found in image tensor."
                )

            lower_limit = (
                dataset.normalized_minimum
                - 1e-5
            )

            upper_limit = (
                dataset.normalized_maximum
                + 1e-5
            )

            image_min = float(
                images.min().item()
            )

            image_max = float(
                images.max().item()
            )

            if image_min < lower_limit:
                raise RuntimeError(
                    f"{split}: normalized minimum "
                    f"{image_min} below expected "
                    f"{lower_limit}."
                )

            if image_max > upper_limit:
                raise RuntimeError(
                    f"{split}: normalized maximum "
                    f"{image_max} above expected "
                    f"{upper_limit}."
                )

            slice_indices = metadata[
                "slice_indices"
            ]

            if slice_indices.ndim != 2:
                raise RuntimeError(
                    f"{split}: malformed slice-index "
                    f"tensor: {slice_indices.shape}."
                )

            repeated_index_mask = (
                (
                    slice_indices[:, 0]
                    == slice_indices[:, 1]
                )
                | (
                    slice_indices[:, 0]
                    == slice_indices[:, 2]
                )
                | (
                    slice_indices[:, 1]
                    == slice_indices[:, 2]
                )
            )

            if repeated_index_mask.any():
                raise RuntimeError(
                    f"{split}: repeated slice indices "
                    "found in smoke batch."
                )

            if first_batch_for_device is None:
                first_batch_for_device = (
                    images.clone()
                )

            split_values.append(
                images
            )

            batch_size = int(
                images.shape[0]
            )

            for item_index in range(
                batch_size
            ):
                item_tensor = images[
                    item_index
                ]

                item_slice_indices = (
                    slice_indices[
                        item_index
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                )

                case_id_value = (
                    metadata[
                        "case_id"
                    ][item_index]
                )

                triplet_index_value = int(
                    metadata[
                        "triplet_index"
                    ][item_index]
                )

                sample_rows.append(
                    {
                        "split": split,
                        "case_id": str(
                            case_id_value
                        ),
                        "triplet_index": (
                            triplet_index_value
                        ),
                        "previous_slice_index": int(
                            item_slice_indices[0]
                        ),
                        "center_slice_index": int(
                            item_slice_indices[1]
                        ),
                        "next_slice_index": int(
                            item_slice_indices[2]
                        ),
                        "tensor_shape": (
                            "x".join(
                                str(value)
                                for value
                                in item_tensor.shape
                            )
                        ),
                        "tensor_dtype": str(
                            item_tensor.dtype
                        ),
                        "tensor_min": float(
                            item_tensor.min().item()
                        ),
                        "tensor_max": float(
                            item_tensor.max().item()
                        ),
                        "tensor_mean": float(
                            item_tensor.mean().item()
                        ),
                        "tensor_std": float(
                            item_tensor.std(
                                unbiased=False
                            ).item()
                        ),
                        "channel_0_mean": float(
                            item_tensor[0]
                            .mean()
                            .item()
                        ),
                        "channel_1_mean": float(
                            item_tensor[1]
                            .mean()
                            .item()
                        ),
                        "channel_2_mean": float(
                            item_tensor[2]
                            .mean()
                            .item()
                        ),
                        "finite": bool(
                            torch.isfinite(
                                item_tensor
                            ).all()
                        ),
                    }
                )

                processed_samples += 1

        concatenated = torch.cat(
            split_values,
            dim=0,
        )

        split_summaries[
            split
        ] = {
            "dataset_triplets": int(
                len(dataset)
            ),
            "dataset_cases": int(
                len(
                    split_case_sets[
                        split
                    ]
                )
            ),
            "smoke_samples": int(
                processed_samples
            ),
            "smoke_tensor_min": float(
                concatenated.min().item()
            ),
            "smoke_tensor_max": float(
                concatenated.max().item()
            ),
            "smoke_tensor_mean": float(
                concatenated.mean().item()
            ),
            "smoke_tensor_std": float(
                concatenated.std(
                    unbiased=False
                ).item()
            ),
            "normalized_theoretical_min": float(
                dataset.normalized_minimum
            ),
            "normalized_theoretical_max": float(
                dataset.normalized_maximum
            ),
        }

        print(
            f"{split}: "
            f"triplets={len(dataset)} | "
            f"cases={len(split_case_sets[split])} | "
            f"smoke={processed_samples} | "
            f"range=["
            f"{concatenated.min().item():.5f}, "
            f"{concatenated.max().item():.5f}]"
        )

    # -------------------------------------------------------------------------
    # Device forward/backward smoke test
    # -------------------------------------------------------------------------

    if first_batch_for_device is None:
        raise RuntimeError(
            "No batch was available for "
            "device smoke testing."
        )

    if torch.backends.mps.is_available():
        device = torch.device(
            "mps"
        )
    else:
        device = torch.device(
            "cpu"
        )

    model = nn.Sequential(
        nn.Conv2d(
            in_channels=3,
            out_channels=8,
            kernel_size=3,
            padding=1,
            bias=True,
        ),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(
            output_size=1
        ),
        nn.Flatten(),
        nn.Linear(
            in_features=8,
            out_features=17,
        ),
    ).to(
        device
    )

    model.train()

    device_batch = (
        first_batch_for_device
        .to(
            device=device,
            dtype=torch.float32,
        )
    )

    output = model(
        device_batch
    )

    expected_output_shape = (
        int(
            device_batch.shape[0]
        ),
        17,
    )

    if tuple(
        output.shape
    ) != expected_output_shape:
        raise RuntimeError(
            f"Unexpected device output shape: "
            f"{output.shape}."
        )

    if not torch.isfinite(
        output
    ).all():
        raise RuntimeError(
            "Non-finite model output."
        )

    loss = (
        output ** 2
    ).mean()

    loss.backward()

    gradients_finite = True
    gradient_parameter_count = 0

    for parameter in model.parameters():
        if parameter.grad is None:
            continue

        gradient_parameter_count += 1

        if not torch.isfinite(
            parameter.grad
        ).all():
            gradients_finite = False

    if not gradients_finite:
        raise RuntimeError(
            "Non-finite gradients encountered."
        )

    if gradient_parameter_count == 0:
        raise RuntimeError(
            "No gradients were generated."
        )

    sample_df = pd.DataFrame(
        sample_rows
    )

    sample_df.to_csv(
        SAMPLE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": "PASSED",
        "structural_audit": {
            "total_valid_triplets": (
                total_triplets
            ),
            "split_triplets": (
                EXPECTED_TRIPLETS
            ),
            "split_cases": (
                EXPECTED_CASES
            ),
            "train_val_case_overlap": int(
                len(
                    train_val_overlap
                )
            ),
            "train_test_case_overlap": int(
                len(
                    train_test_overlap
                )
            ),
            "val_test_case_overlap": int(
                len(
                    val_test_overlap
                )
            ),
        },
        "normalization": {
            "window_low_hu": float(
                dataset.window_low_hu
            ),
            "window_high_hu": float(
                dataset.window_high_hu
            ),
            "train_mean": float(
                dataset.mean
            ),
            "train_std": float(
                dataset.std
            ),
            "normalized_theoretical_min": float(
                dataset.normalized_minimum
            ),
            "normalized_theoretical_max": float(
                dataset.normalized_maximum
            ),
        },
        "split_smoke_results": (
            split_summaries
        ),
        "device_smoke": {
            "device": str(
                device
            ),
            "batch_shape": list(
                device_batch.shape
            ),
            "output_shape": list(
                output.shape
            ),
            "output_dtype": str(
                output.dtype
            ),
            "loss": float(
                loss.detach()
                .cpu()
                .item()
            ),
            "backward_completed": True,
            "gradient_parameter_count": int(
                gradient_parameter_count
            ),
            "gradients_finite": bool(
                gradients_finite
            ),
        },
        "outputs": {
            "sample_audit_csv": str(
                SAMPLE_OUTPUT
            ),
        },
    }

    atomic_write_json(
        SUMMARY_OUTPUT,
        summary,
    )

    print()
    print("=" * 76)
    print(
        " Phase 4 Image Dataset Smoke Test Summary"
    )
    print("=" * 76)
    print(
        "Validation status          : PASSED"
    )
    print(
        f"Total valid triplets       : "
        f"{total_triplets}"
    )
    print(
        f"Train/val overlap          : "
        f"{len(train_val_overlap)}"
    )
    print(
        f"Train/test overlap         : "
        f"{len(train_test_overlap)}"
    )
    print(
        f"Val/test overlap           : "
        f"{len(val_test_overlap)}"
    )
    print(
        f"Tensor shape               : "
        f"[B, 3, 384, 384]"
    )
    print(
        f"Tensor dtype               : "
        f"torch.float32"
    )
    print(
        f"Device                     : "
        f"{device}"
    )
    print(
        f"Device output shape        : "
        f"{list(output.shape)}"
    )
    print(
        f"Forward completed          : True"
    )
    print(
        f"Backward completed         : True"
    )
    print(
        f"Finite gradients           : "
        f"{gradients_finite}"
    )
    print()
    print(
        f"Sample audit: {SAMPLE_OUTPUT}"
    )
    print(
        f"Summary     : {SUMMARY_OUTPUT}"
    )
    print("=" * 76)
    print()
    print(
        "Phase 4 image Dataset smoke test "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
