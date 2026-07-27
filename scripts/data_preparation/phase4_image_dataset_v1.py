#!/usr/bin/env python3

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


PHASE4 = Path(
    str(phase4_root())
)

DEFAULT_TRIPLET_MANIFEST = (
    PHASE4
    / "02_trainready_dataset"
    / "manifests"
    / "phase4_image_valid_triplets_v1.csv"
)

DEFAULT_NORMALIZATION_JSON = (
    PHASE4
    / "02_trainready_dataset"
    / "schema"
    / "hu384_train_normalization_v1.json"
)


class Phase4TripletDataset(Dataset):

    def __init__(
        self,
        split,
        triplet_manifest=DEFAULT_TRIPLET_MANIFEST,
        normalization_json=DEFAULT_NORMALIZATION_JSON,
        return_metadata=True,
        transform=None,
    ):
        split = str(split).strip().lower()

        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"Invalid split: {split}"
            )

        self.split = split
        self.return_metadata = return_metadata
        self.transform = transform

        triplet_manifest = Path(
            triplet_manifest
        )

        normalization_json = Path(
            normalization_json
        )

        if not triplet_manifest.exists():
            raise FileNotFoundError(
                f"Triplet manifest missing: "
                f"{triplet_manifest}"
            )

        if not normalization_json.exists():
            raise FileNotFoundError(
                f"Normalization JSON missing: "
                f"{normalization_json}"
            )

        dataframe = pd.read_csv(
            triplet_manifest,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
            low_memory=False,
        )

        required_columns = {
            "case_id",
            "split",
            "triplet_index",
            "previous_slice_index",
            "center_slice_index",
            "next_slice_index",
            "hu384_npy_path",
            "cache_slice_count",
        }

        missing_columns = (
            required_columns
            - set(dataframe.columns)
        )

        if missing_columns:
            raise RuntimeError(
                "Missing manifest columns: "
                f"{sorted(missing_columns)}"
            )

        dataframe["split"] = (
            dataframe["split"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        self.df = dataframe[
            dataframe["split"] == split
        ].copy()

        if len(self.df) == 0:
            raise RuntimeError(
                f"No samples found for split: {split}"
            )

        integer_columns = [
            "triplet_index",
            "previous_slice_index",
            "center_slice_index",
            "next_slice_index",
            "cache_slice_count",
        ]

        for column in integer_columns:
            self.df[column] = pd.to_numeric(
                self.df[column],
                errors="raise",
            ).astype(np.int64)

        self.df = self.df.reset_index(
            drop=True
        )

        normalization = json.loads(
            normalization_json.read_text(
                encoding="utf-8"
            )
        )

        windowing = normalization[
            "windowing"
        ]

        statistics = normalization[
            "normalization"
        ]

        self.window_low_hu = float(
            windowing["low_hu"]
        )

        self.window_high_hu = float(
            windowing["high_hu"]
        )

        self.window_width = (
            self.window_high_hu
            - self.window_low_hu
        )

        self.mean = float(
            statistics[
                "mean_after_zero_one_scaling"
            ]
        )

        self.std = float(
            statistics[
                "std_after_zero_one_scaling"
            ]
        )

        if self.window_width <= 0:
            raise RuntimeError(
                "Invalid HU window."
            )

        if self.std <= 0:
            raise RuntimeError(
                "Invalid normalization standard deviation."
            )

        self.normalized_minimum = (
            -self.mean
            / self.std
        )

        self.normalized_maximum = (
            (1.0 - self.mean)
            / self.std
        )

    def __len__(self):
        return len(self.df)

    def load_raw_triplet(
        self,
        index,
    ):
        row = self.df.iloc[
            int(index)
        ]

        npy_path = Path(
            row["hu384_npy_path"]
        )

        if not npy_path.exists():
            raise FileNotFoundError(
                f"HU cache missing: {npy_path}"
            )

        volume = np.load(
            npy_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        expected_slice_count = int(
            row["cache_slice_count"]
        )

        if volume.ndim != 3:
            raise RuntimeError(
                f"Invalid cache shape: "
                f"{volume.shape}"
            )

        if volume.shape[0] != expected_slice_count:
            raise RuntimeError(
                f"Slice count mismatch for "
                f"{row['case_id']}: "
                f"{volume.shape[0]} vs "
                f"{expected_slice_count}"
            )

        indices = np.asarray(
            [
                int(
                    row[
                        "previous_slice_index"
                    ]
                ),
                int(
                    row[
                        "center_slice_index"
                    ]
                ),
                int(
                    row[
                        "next_slice_index"
                    ]
                ),
            ],
            dtype=np.int64,
        )

        if len(
            np.unique(indices)
        ) != 3:
            raise RuntimeError(
                f"Repeated slice indices: "
                f"{indices.tolist()}"
            )

        if indices.min() < 0:
            raise RuntimeError(
                "Negative slice index."
            )

        if indices.max() >= volume.shape[0]:
            raise RuntimeError(
                f"Slice index outside volume: "
                f"{indices.tolist()} / "
                f"{volume.shape[0]}"
            )

        triplet = np.asarray(
            volume[indices],
            dtype=np.float32,
        )

        if triplet.shape != (
            3,
            384,
            384,
        ):
            raise RuntimeError(
                f"Invalid triplet shape: "
                f"{triplet.shape}"
            )

        return triplet, row, indices

    def normalize_triplet(
        self,
        triplet,
    ):
        triplet = np.clip(
            triplet,
            self.window_low_hu,
            self.window_high_hu,
        )

        triplet = (
            triplet
            - self.window_low_hu
        ) / self.window_width

        triplet = (
            triplet
            - self.mean
        ) / self.std

        return np.ascontiguousarray(
            triplet,
            dtype=np.float32,
        )

    def __getitem__(
        self,
        index,
    ):
        raw_triplet, row, indices = (
            self.load_raw_triplet(
                index
            )
        )

        normalized = (
            self.normalize_triplet(
                raw_triplet
            )
        )

        image = torch.from_numpy(
            normalized
        )

        if self.transform is not None:
            image = self.transform(
                image
            )

        if not self.return_metadata:
            return image

        return {
            "image": image,
            "metadata": {
                "case_id": str(
                    row["case_id"]
                ),
                "split": self.split,
                "triplet_index": int(
                    row["triplet_index"]
                ),
                "slice_indices": torch.tensor(
                    indices,
                    dtype=torch.int64,
                ),
                "hu384_npy_path": str(
                    row["hu384_npy_path"]
                ),
            },
        }
