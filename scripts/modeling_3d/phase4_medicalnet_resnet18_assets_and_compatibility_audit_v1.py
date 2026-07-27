#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F


from hrct_public.paths import project_root, phase4_root

ROOT = project_root()
PHASE4 = phase4_root()

MODELING_ROOT = (
    PHASE4
    / "05_modeling_17active_v2"
)

ASSET_ROOT = (
    MODELING_ROOT
    / "09_modeling_3d"
    / "00_medicalnet_assets"
    / "medicalnet_resnet18_23dataset_v1"
)

SOURCE_ROOT = ASSET_ROOT / "official_source_snapshot"
WEIGHTS_ROOT = ASSET_ROOT / "weights"
MANIFEST_PATH = ASSET_ROOT / "ASSET_MANIFEST.json"

WEIGHTS_PATH = (
    WEIGHTS_ROOT
    / "resnet_18_23dataset.pth"
)

OFFICIAL_RESNET_PATH = (
    SOURCE_ROOT
    / "models"
    / "resnet.py"
)

OFFICIAL_README_PATH = (
    SOURCE_ROOT
    / "README.md"
)

OFFICIAL_LICENSE_PATH = (
    SOURCE_ROOT
    / "LICENSE"
)

PREFLIGHT_ROOT = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_asset_preflight_v1"
)

PREFLIGHT_SUMMARY = (
    PREFLIGHT_ROOT
    / "medicalnet_resnet18_asset_preflight_summary_v1.json"
)

DOWNLOAD_ROOT = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_asset_download_v1"
)

DOWNLOAD_SUMMARY = (
    DOWNLOAD_ROOT
    / "medicalnet_resnet18_asset_download_summary_v1.json"
)

AUDIT_ROOT = (
    MODELING_ROOT
    / "04_tests"
    / "medicalnet_resnet18_compatibility_audit_v1"
)

AUDIT_SUMMARY = (
    AUDIT_ROOT
    / "medicalnet_resnet18_compatibility_audit_summary_v1.json"
)

AUDIT_KEY_REPORT = (
    AUDIT_ROOT
    / "medicalnet_resnet18_key_coverage_v1.csv"
)

POLICY_POINTER = (
    MODELING_ROOT
    / "01_training_policy"
    / "releases"
    / "CURRENT_CANONICAL_17_ACTIVE_TRAINING_POLICY.json"
)

MODEL_25D_POINTER = (
    MODELING_ROOT
    / "07_releases"
    / "CURRENT_CANONICAL_CORRECTED_25D_HU_ONLY_17ACTIVE.json"
)

EXPECTED_POLICY_LOCK_SHA256 = (
    "c043aba221024935e4a5a870ad08ce0cb93cc319c70f1c7b7487e02e15719a4d"
)

EXPECTED_25D_LOCK_SHA256 = (
    "2b6f49eaed7790a11a2ba9d3e63a7966a6c6136a3d2278c2475b261164633b25"
)

OFFICIAL_REPOSITORY_URL = (
    "https://github.com/Tencent/MedicalNet"
)

OFFICIAL_RESNET_URL = (
    "https://raw.githubusercontent.com/"
    "Tencent/MedicalNet/master/models/resnet.py"
)

OFFICIAL_README_URL = (
    "https://raw.githubusercontent.com/"
    "Tencent/MedicalNet/master/README.md"
)

OFFICIAL_LICENSE_URL = (
    "https://raw.githubusercontent.com/"
    "Tencent/MedicalNet/master/LICENSE"
)

WEIGHTS_MIRROR_URL = (
    "https://huggingface.co/"
    "TencentMedicalNet/MedicalNet-Resnet18/resolve/main/"
    "resnet_18_23dataset.pth?download=true"
)

EXPECTED_WEIGHTS_SHA256 = (
    "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"
)

EXPECTED_WEIGHTS_SIZE_BYTES = 131_992_196

MIN_FREE_DISK_GIB = 2.0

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

EXPECTED_MODEL_DEPTH = 18
EXPECTED_SHORTCUT_TYPE = "A"
EXPECTED_INPUT_CHANNELS = 1
EXPECTED_FEATURE_DIM = 512
EXPECTED_OUTPUTS = 17


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file_object:
        for chunk in iter(
            lambda: file_object.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def atomic_write_text(
    path: Path,
    text: str,
) -> None:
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
        temporary_file.write(text)

    os.replace(
        temporary_path,
        path,
    )


def atomic_write_json(
    path: Path,
    value: Any,
) -> None:
    atomic_write_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fields: list[str],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )

        writer = csv.DictWriter(
            temporary_file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)

    os.replace(
        temporary_path,
        path,
    )


def free_disk_gib(path: Path) -> float:
    target = path
    while not target.exists():
        if target.parent == target:
            break
        target = target.parent

    usage = shutil.disk_usage(target)

    return usage.free / (1024 ** 3)


def verify_canonical_pointer(
    pointer_path: Path,
    expected_lock_sha256: str,
) -> dict[str, Any]:
    pointer = read_json(pointer_path)

    if pointer.get("status") != "CANONICAL":
        raise RuntimeError(
            f"Pointer is not CANONICAL: {pointer_path}"
        )

    lock_path_value = pointer.get(
        "lock_manifest"
    )

    if not lock_path_value:
        raise RuntimeError(
            f"Pointer has no lock_manifest: {pointer_path}"
        )

    lock_path = Path(lock_path_value)

    if not lock_path.exists():
        raise FileNotFoundError(lock_path)

    actual_lock_sha256 = sha256_file(
        lock_path
    )

    if actual_lock_sha256 != pointer.get(
        "lock_manifest_sha256"
    ):
        raise RuntimeError(
            f"Pointer lock mismatch: {pointer_path}"
        )

    if actual_lock_sha256 != expected_lock_sha256:
        raise RuntimeError(
            "Unexpected canonical lock. "
            f"Expected={expected_lock_sha256}; "
            f"actual={actual_lock_sha256}"
        )

    return pointer


def download_file(
    url: str,
    destination: Path,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> dict[str, Any]:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists():
        actual_sha256 = sha256_file(
            destination
        )

        if (
            expected_sha256 is None
            or actual_sha256 == expected_sha256
        ):
            return {
                "path": str(destination),
                "sha256": actual_sha256,
                "size_bytes": destination.stat().st_size,
                "downloaded_now": False,
                "reused_existing": True,
            }

        raise RuntimeError(
            "Existing destination has unexpected SHA256: "
            f"{destination}"
        )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 "
                "Phase4-MedicalNet-Audit/1.0"
            )
        },
    )

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=str(destination.parent),
        prefix=f".{destination.name}.",
        suffix=".download",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(
            temporary_file.name
        )

        digest = hashlib.sha256()
        total = 0
        last_print = 0

        try:
            with urllib.request.urlopen(
                request,
                timeout=120,
            ) as response:
                while True:
                    chunk = response.read(
                        1024 * 1024
                    )

                    if not chunk:
                        break

                    temporary_file.write(
                        chunk
                    )
                    digest.update(chunk)
                    total += len(chunk)

                    if (
                        destination.name.endswith(".pth")
                        and total - last_print
                        >= 16 * 1024 * 1024
                    ):
                        print(
                            "Downloaded "
                            f"{total / (1024 ** 2):.1f} MiB "
                            f"for {destination.name}"
                        )
                        last_print = total

            actual_sha256 = digest.hexdigest()

            if (
                expected_sha256 is not None
                and actual_sha256
                != expected_sha256
            ):
                raise RuntimeError(
                    "Downloaded SHA256 mismatch for "
                    f"{destination.name}: "
                    f"expected={expected_sha256}; "
                    f"actual={actual_sha256}"
                )

            if (
                expected_size_bytes is not None
                and total != expected_size_bytes
            ):
                raise RuntimeError(
                    "Downloaded size mismatch for "
                    f"{destination.name}: "
                    f"expected={expected_size_bytes}; "
                    f"actual={total}"
                )

            os.replace(
                temporary_path,
                destination,
            )

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

    return {
        "path": str(destination),
        "sha256": actual_sha256,
        "size_bytes": total,
        "downloaded_now": True,
        "reused_existing": False,
    }


def extract_checkpoint_state(
    checkpoint: Any,
) -> OrderedDict[str, torch.Tensor]:
    candidate: Any = checkpoint

    if isinstance(
        checkpoint,
        dict,
    ):
        for key in [
            "state_dict",
            "model_state_dict",
            "model",
            "network",
            "net",
        ]:
            value = checkpoint.get(key)

            if isinstance(
                value,
                (dict, OrderedDict),
            ):
                candidate = value
                break

    if not isinstance(
        candidate,
        (dict, OrderedDict),
    ):
        raise RuntimeError(
            "Checkpoint does not contain a state dictionary."
        )

    output: OrderedDict[
        str,
        torch.Tensor
    ] = OrderedDict()

    for raw_key, value in candidate.items():
        if not torch.is_tensor(value):
            continue

        key = str(raw_key)

        while key.startswith("module."):
            key = key[len("module."):]

        output[key] = value.detach().cpu()

    if not output:
        raise RuntimeError(
            "No tensors were found in the checkpoint."
        )

    return output


def conv3x3x3(
    in_planes: int,
    out_planes: int,
    stride: int = 1,
    dilation: int = 1,
) -> nn.Conv3d:
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        dilation=dilation,
        stride=stride,
        padding=dilation,
        bias=False,
    )


def downsample_basic_block(
    x: torch.Tensor,
    planes: int,
    stride: int,
) -> torch.Tensor:
    output = F.avg_pool3d(
        x,
        kernel_size=1,
        stride=stride,
    )

    channel_padding = (
        planes - output.size(1)
    )

    if channel_padding < 0:
        raise RuntimeError(
            "Negative channel padding in shortcut A."
        )

    if channel_padding == 0:
        return output

    zero_padding = torch.zeros(
        output.size(0),
        channel_padding,
        output.size(2),
        output.size(3),
        output.size(4),
        dtype=output.dtype,
        device=output.device,
    )

    return torch.cat(
        [
            output,
            zero_padding,
        ],
        dim=1,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: Any = None,
    ) -> None:
        super().__init__()

        self.conv1 = conv3x3x3(
            inplanes,
            planes,
            stride=stride,
            dilation=dilation,
        )

        self.bn1 = nn.BatchNorm3d(
            planes
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.conv2 = conv3x3x3(
            planes,
            planes,
            dilation=dilation,
        )

        self.bn2 = nn.BatchNorm3d(
            planes
        )

        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        residual = x

        output = self.conv1(x)
        output = self.bn1(output)
        output = self.relu(output)

        output = self.conv2(output)
        output = self.bn2(output)

        if self.downsample is not None:
            residual = self.downsample(
                x
            )

        output = output + residual
        output = self.relu(output)

        return output


class MedicalNetResNet18Backbone(
    nn.Module
):
    def __init__(
        self,
        shortcut_type: str = "A",
    ) -> None:
        super().__init__()

        if shortcut_type != "A":
            raise ValueError(
                "MedicalNet ResNet-18 23-dataset "
                "requires shortcut type A."
            )

        self.inplanes = 64
        self.shortcut_type = shortcut_type

        self.conv1 = nn.Conv3d(
            1,
            64,
            kernel_size=7,
            stride=(2, 2, 2),
            padding=(3, 3, 3),
            bias=False,
        )

        self.bn1 = nn.BatchNorm3d(
            64
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.maxpool = nn.MaxPool3d(
            kernel_size=(3, 3, 3),
            stride=2,
            padding=1,
        )

        self.layer1 = self._make_layer(
            BasicBlock,
            64,
            2,
            shortcut_type,
        )

        self.layer2 = self._make_layer(
            BasicBlock,
            128,
            2,
            shortcut_type,
            stride=2,
        )

        self.layer3 = self._make_layer(
            BasicBlock,
            256,
            2,
            shortcut_type,
            stride=1,
            dilation=2,
        )

        self.layer4 = self._make_layer(
            BasicBlock,
            512,
            2,
            shortcut_type,
            stride=1,
            dilation=4,
        )

    def _make_layer(
        self,
        block: type[BasicBlock],
        planes: int,
        blocks: int,
        shortcut_type: str,
        stride: int = 1,
        dilation: int = 1,
    ) -> nn.Sequential:
        downsample = None

        if (
            stride != 1
            or self.inplanes
            != planes * block.expansion
        ):
            if shortcut_type == "A":
                downsample = partial(
                    downsample_basic_block,
                    planes=(
                        planes
                        * block.expansion
                    ),
                    stride=stride,
                )
            else:
                raise RuntimeError(
                    "Only shortcut type A is supported."
                )

        layers: list[nn.Module] = []

        layers.append(
            block(
                self.inplanes,
                planes,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
            )
        )

        self.inplanes = (
            planes
            * block.expansion
        )

        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    dilation=dilation,
                )
            )

        return nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x


class MedicalNetResNet18Classifier(
    nn.Module
):
    def __init__(
        self,
        num_outputs: int = 17,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()

        self.backbone = (
            MedicalNetResNet18Backbone(
                shortcut_type="A"
            )
        )

        self.pool = (
            nn.AdaptiveAvgPool3d(
                output_size=1
            )
        )

        self.dropout = nn.Dropout(
            p=dropout
        )

        self.classifier = nn.Linear(
            EXPECTED_FEATURE_DIM,
            num_outputs,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        features = self.backbone(x)
        features = self.pool(features)
        features = features.flatten(1)
        features = self.dropout(features)

        return self.classifier(
            features
        )


def count_parameters(
    model: nn.Module,
) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def count_trainable_parameters(
    model: nn.Module,
) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def run_preflight() -> dict[str, Any]:
    verify_canonical_pointer(
        POLICY_POINTER,
        EXPECTED_POLICY_LOCK_SHA256,
    )

    verify_canonical_pointer(
        MODEL_25D_POINTER,
        EXPECTED_25D_LOCK_SHA256,
    )

    free_gib = free_disk_gib(
        MODELING_ROOT
    )

    if free_gib < MIN_FREE_DISK_GIB:
        raise RuntimeError(
            "Insufficient free disk for MedicalNet assets: "
            f"{free_gib:.3f} GiB"
        )

    torch_version = str(
        torch.__version__
    )

    has_weights_only = (
        "weights_only"
        in torch.load.__kwdefaults__
        if getattr(
            torch.load,
            "__kwdefaults__",
            None,
        )
        else True
    )

    summary = {
        "version": (
            "medicalnet_resnet18_asset_preflight_v1"
        ),
        "status": (
            "PASSED_AWAITING_MEDICALNET_RESNET18_ASSET_DOWNLOAD"
        ),
        "created_utc": utc_now(),
        "official_repository": (
            OFFICIAL_REPOSITORY_URL
        ),
        "official_architecture_source": (
            OFFICIAL_RESNET_URL
        ),
        "weight_filename": (
            WEIGHTS_PATH.name
        ),
        "weight_source_type": (
            "public_huggingface_mirror"
        ),
        "weight_source_url": (
            WEIGHTS_MIRROR_URL
        ),
        "expected_weight_sha256": (
            EXPECTED_WEIGHTS_SHA256
        ),
        "expected_weight_size_bytes": (
            EXPECTED_WEIGHTS_SIZE_BYTES
        ),
        "model_depth": (
            EXPECTED_MODEL_DEPTH
        ),
        "shortcut_type": (
            EXPECTED_SHORTCUT_TYPE
        ),
        "input_channels": (
            EXPECTED_INPUT_CHANNELS
        ),
        "feature_dim": (
            EXPECTED_FEATURE_DIM
        ),
        "new_classification_outputs": (
            EXPECTED_OUTPUTS
        ),
        "target_order": TARGET_ORDER,
        "torch_version": torch_version,
        "mps_built": bool(
            torch.backends.mps.is_built()
            if hasattr(
                torch.backends,
                "mps",
            )
            else False
        ),
        "mps_available": bool(
            torch.backends.mps.is_available()
            if hasattr(
                torch.backends,
                "mps",
            )
            else False
        ),
        "weights_only_loader_planned": True,
        "free_disk_gib": free_gib,
        "minimum_free_disk_gib": (
            MIN_FREE_DISK_GIB
        ),
        "assets_exist": (
            ASSET_ROOT.exists()
        ),
        "weights_exist": (
            WEIGHTS_PATH.exists()
        ),
        "network_accessed": False,
        "weights_downloaded": False,
        "checkpoint_loaded": False,
        "image_volumes_read": False,
        "report_text_read": False,
        "case_level_test_labels_read": False,
        "model_training_run": False,
        "model_inference_run": False,
        "test_used": False,
        "issues": [],
        "preflight_summary": str(
            PREFLIGHT_SUMMARY
        ),
    }

    PREFLIGHT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic_write_json(
        PREFLIGHT_SUMMARY,
        summary,
    )

    return summary


def print_preflight(
    summary: dict[str, Any],
) -> None:
    print("=" * 128)
    print(
        " Phase 4 — MedicalNet ResNet-18 "
        "Asset and Compatibility Preflight v1"
    )
    print("=" * 128)
    print(
        f"Status                          : "
        f"{summary['status']}"
    )
    print(
        f"Official architecture source    : "
        f"Tencent/MedicalNet"
    )
    print(
        f"Model depth / shortcut           : "
        f"{summary['model_depth']} / "
        f"{summary['shortcut_type']}"
    )
    print(
        f"Input / feature / outputs        : "
        f"{summary['input_channels']} / "
        f"{summary['feature_dim']} / "
        f"{summary['new_classification_outputs']}"
    )
    print(
        f"Weight filename                  : "
        f"{summary['weight_filename']}"
    )
    print(
        f"Expected weight SHA256           : "
        f"{summary['expected_weight_sha256']}"
    )
    print(
        f"Expected weight size             : "
        f"{summary['expected_weight_size_bytes']} bytes"
    )
    print(
        f"Torch / MPS available            : "
        f"{summary['torch_version']} / "
        f"{str(summary['mps_available']).lower()}"
    )
    print(
        f"Free disk                        : "
        f"{summary['free_disk_gib']:.3f} GiB"
    )
    print(
        f"Network accessed                 : "
        f"{str(summary['network_accessed']).lower()}"
    )
    print(
        f"Weights downloaded/loaded        : "
        f"{str(summary['weights_downloaded']).lower()} / "
        f"{str(summary['checkpoint_loaded']).lower()}"
    )
    print(
        f"Images / reports / Test labels   : "
        f"{str(summary['image_volumes_read']).lower()} / "
        f"{str(summary['report_text_read']).lower()} / "
        f"{str(summary['case_level_test_labels_read']).lower()}"
    )
    print(
        f"Training / inference run         : "
        f"{str(summary['model_training_run']).lower()} / "
        f"{str(summary['model_inference_run']).lower()}"
    )
    print(
        f"Preflight summary                : "
        f"{summary['preflight_summary']}"
    )
    print("=" * 128)


def download_assets() -> dict[str, Any]:
    if not PREFLIGHT_SUMMARY.exists():
        raise RuntimeError(
            "Run --preflight-only before --download-assets."
        )

    preflight = read_json(
        PREFLIGHT_SUMMARY
    )

    if preflight.get("status") != (
        "PASSED_AWAITING_MEDICALNET_RESNET18_ASSET_DOWNLOAD"
    ):
        raise RuntimeError(
            "Matching PASSED asset preflight was not found."
        )

    ASSET_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    results.append(
        {
            "role": "official_architecture_source",
            "source_url": OFFICIAL_RESNET_URL,
            **download_file(
                OFFICIAL_RESNET_URL,
                OFFICIAL_RESNET_PATH,
            ),
        }
    )

    results.append(
        {
            "role": "official_readme",
            "source_url": OFFICIAL_README_URL,
            **download_file(
                OFFICIAL_README_URL,
                OFFICIAL_README_PATH,
            ),
        }
    )

    results.append(
        {
            "role": "official_license",
            "source_url": OFFICIAL_LICENSE_URL,
            **download_file(
                OFFICIAL_LICENSE_URL,
                OFFICIAL_LICENSE_PATH,
            ),
        }
    )

    results.append(
        {
            "role": "medicalnet_resnet18_23dataset_weights",
            "source_url": WEIGHTS_MIRROR_URL,
            "source_type": "public_huggingface_mirror",
            "original_project": OFFICIAL_REPOSITORY_URL,
            **download_file(
                WEIGHTS_MIRROR_URL,
                WEIGHTS_PATH,
                expected_sha256=(
                    EXPECTED_WEIGHTS_SHA256
                ),
                expected_size_bytes=(
                    EXPECTED_WEIGHTS_SIZE_BYTES
                ),
            ),
        }
    )

    manifest = {
        "version": (
            "medicalnet_resnet18_23dataset_asset_manifest_v1"
        ),
        "status": "ASSETS_READY",
        "created_utc": utc_now(),
        "official_repository": (
            OFFICIAL_REPOSITORY_URL
        ),
        "model_depth": (
            EXPECTED_MODEL_DEPTH
        ),
        "shortcut_type": (
            EXPECTED_SHORTCUT_TYPE
        ),
        "weight_filename": (
            WEIGHTS_PATH.name
        ),
        "weight_sha256": (
            sha256_file(
                WEIGHTS_PATH
            )
        ),
        "weight_size_bytes": (
            WEIGHTS_PATH.stat().st_size
        ),
        "weight_hosting_note": (
            "Architecture source is from the official "
            "Tencent/MedicalNet repository. The single "
            "ResNet-18 23-dataset weight file is acquired "
            "from a public Hugging Face mirror and is pinned "
            "by SHA256 before any checkpoint loading."
        ),
        "assets": results,
    }

    atomic_write_json(
        MANIFEST_PATH,
        manifest,
    )

    summary = {
        "version": (
            "medicalnet_resnet18_asset_download_v1"
        ),
        "status": (
            "ASSETS_READY_AWAITING_MEDICALNET_COMPATIBILITY_AUDIT"
        ),
        "created_utc": utc_now(),
        "asset_root": str(
            ASSET_ROOT
        ),
        "asset_manifest": str(
            MANIFEST_PATH
        ),
        "asset_manifest_sha256": (
            sha256_file(
                MANIFEST_PATH
            )
        ),
        "weight_path": str(
            WEIGHTS_PATH
        ),
        "weight_sha256": (
            sha256_file(
                WEIGHTS_PATH
            )
        ),
        "weight_size_bytes": (
            WEIGHTS_PATH.stat().st_size
        ),
        "official_source_downloaded": True,
        "weight_downloaded_or_reused": True,
        "checkpoint_loaded": False,
        "image_volumes_read": False,
        "report_text_read": False,
        "case_level_test_labels_read": False,
        "model_training_run": False,
        "model_inference_run": False,
        "test_used": False,
        "next_action": (
            "RUN_MEDICALNET_RESNET18_COMPATIBILITY_AUDIT"
        ),
        "download_summary": str(
            DOWNLOAD_SUMMARY
        ),
    }

    DOWNLOAD_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic_write_json(
        DOWNLOAD_SUMMARY,
        summary,
    )

    return summary


def print_download(
    summary: dict[str, Any],
) -> None:
    print("=" * 128)
    print(
        " Phase 4 — MedicalNet ResNet-18 "
        "Asset Download Summary v1"
    )
    print("=" * 128)
    print(
        f"Status                          : "
        f"{summary['status']}"
    )
    print(
        f"Asset root                      : "
        f"{summary['asset_root']}"
    )
    print(
        f"Weight path                     : "
        f"{summary['weight_path']}"
    )
    print(
        f"Weight SHA256                   : "
        f"{summary['weight_sha256']}"
    )
    print(
        f"Weight size                     : "
        f"{summary['weight_size_bytes']} bytes"
    )
    print(
        f"Checkpoint loaded               : "
        f"{str(summary['checkpoint_loaded']).lower()}"
    )
    print(
        f"Images / reports / Test labels  : "
        f"{str(summary['image_volumes_read']).lower()} / "
        f"{str(summary['report_text_read']).lower()} / "
        f"{str(summary['case_level_test_labels_read']).lower()}"
    )
    print(
        f"Training / inference run        : "
        f"{str(summary['model_training_run']).lower()} / "
        f"{str(summary['model_inference_run']).lower()}"
    )
    print(
        f"Asset manifest                  : "
        f"{summary['asset_manifest']}"
    )
    print(
        f"Next action                     : "
        f"{summary['next_action']}"
    )
    print("=" * 128)


def compatibility_audit() -> dict[str, Any]:
    if not DOWNLOAD_SUMMARY.exists():
        raise RuntimeError(
            "Run --download-assets before --compatibility-audit."
        )

    download_summary = read_json(
        DOWNLOAD_SUMMARY
    )

    if download_summary.get("status") != (
        "ASSETS_READY_AWAITING_MEDICALNET_COMPATIBILITY_AUDIT"
    ):
        raise RuntimeError(
            "Matching asset download summary was not found."
        )

    if sha256_file(
        WEIGHTS_PATH
    ) != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError(
            "MedicalNet weight SHA256 changed."
        )

    started = time.perf_counter()

    checkpoint = torch.load(
        WEIGHTS_PATH,
        map_location="cpu",
        weights_only=True,
    )

    source_state = extract_checkpoint_state(
        checkpoint
    )

    backbone = (
        MedicalNetResNet18Backbone(
            shortcut_type="A"
        )
    )

    target_state = backbone.state_dict()

    transferable = OrderedDict()
    ignored = OrderedDict()
    shape_mismatch = []

    for key, value in source_state.items():
        if key.startswith("conv_seg."):
            ignored[key] = value
            continue

        if key not in target_state:
            ignored[key] = value
            continue

        if tuple(value.shape) != tuple(
            target_state[key].shape
        ):
            shape_mismatch.append(
                {
                    "key": key,
                    "checkpoint_shape": (
                        tuple(value.shape)
                    ),
                    "model_shape": (
                        tuple(
                            target_state[key].shape
                        )
                    ),
                }
            )
            continue

        transferable[key] = value

    missing_backbone_keys = sorted(
        set(target_state.keys())
        - set(transferable.keys())
    )

    unexpected_transfer_keys = sorted(
        set(transferable.keys())
        - set(target_state.keys())
    )

    if shape_mismatch:
        raise RuntimeError(
            "MedicalNet checkpoint has backbone shape mismatches: "
            f"{shape_mismatch[:5]}"
        )

    if missing_backbone_keys:
        raise RuntimeError(
            "MedicalNet checkpoint does not fully cover "
            "the ResNet-18 backbone. Missing: "
            f"{missing_backbone_keys}"
        )

    if unexpected_transfer_keys:
        raise RuntimeError(
            "Unexpected transferable keys: "
            f"{unexpected_transfer_keys}"
        )

    load_result = backbone.load_state_dict(
        transferable,
        strict=True,
    )

    if load_result.missing_keys:
        raise RuntimeError(
            f"Strict load missing keys: "
            f"{load_result.missing_keys}"
        )

    if load_result.unexpected_keys:
        raise RuntimeError(
            f"Strict load unexpected keys: "
            f"{load_result.unexpected_keys}"
        )

    max_weight_diff = 0.0

    loaded_state = backbone.state_dict()

    for key, source_value in (
        transferable.items()
    ):
        difference = (
            loaded_state[key]
            .detach()
            .cpu()
            .float()
            - source_value
            .detach()
            .cpu()
            .float()
        ).abs().max().item()

        max_weight_diff = max(
            max_weight_diff,
            float(difference),
        )

    if max_weight_diff != 0.0:
        raise RuntimeError(
            "Loaded MedicalNet backbone differs from "
            f"checkpoint: {max_weight_diff}"
        )

    classifier = (
        MedicalNetResNet18Classifier(
            num_outputs=EXPECTED_OUTPUTS,
            dropout=0.30,
        )
    )

    classifier.backbone.load_state_dict(
        transferable,
        strict=True,
    )

    scratch_classifier = (
        MedicalNetResNet18Classifier(
            num_outputs=EXPECTED_OUTPUTS,
            dropout=0.30,
        )
    )

    pretrained_names = [
        name
        for name, _ in (
            classifier.named_parameters()
        )
    ]

    scratch_names = [
        name
        for name, _ in (
            scratch_classifier
            .named_parameters()
        )
    ]

    if pretrained_names != scratch_names:
        raise RuntimeError(
            "Pretrained and scratch models do not "
            "share identical parameter names."
        )

    if tuple(
        classifier.classifier.weight.shape
    ) != (
        EXPECTED_OUTPUTS,
        EXPECTED_FEATURE_DIM,
    ):
        raise RuntimeError(
            "Unexpected classification head shape."
        )

    # Small CPU-only architecture smoke. This is not the
    # full-input MPS memory smoke and does not read project images.
    classifier.eval()

    synthetic_input = torch.zeros(
        1,
        1,
        16,
        32,
        32,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        synthetic_logits = classifier(
            synthetic_input
        )

    if tuple(
        synthetic_logits.shape
    ) != (
        1,
        EXPECTED_OUTPUTS,
    ):
        raise RuntimeError(
            "Unexpected synthetic output shape: "
            f"{tuple(synthetic_logits.shape)}"
        )

    if not torch.isfinite(
        synthetic_logits
    ).all():
        raise RuntimeError(
            "Non-finite synthetic logits."
        )

    key_rows = []

    for key in sorted(
        source_state.keys()
    ):
        if key in transferable:
            status = "loaded_backbone"
        elif key.startswith(
            "conv_seg."
        ):
            status = (
                "ignored_original_segmentation_head"
            )
        else:
            status = (
                "ignored_non_backbone_checkpoint_key"
            )

        key_rows.append(
            {
                "checkpoint_key": key,
                "status": status,
                "shape": (
                    "x".join(
                        str(value)
                        for value in (
                            source_state[key].shape
                        )
                    )
                ),
            }
        )

    AUDIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_csv(
        AUDIT_KEY_REPORT,
        key_rows,
        [
            "checkpoint_key",
            "status",
            "shape",
        ],
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    classifier_parameter_count = (
        count_parameters(
            classifier
        )
    )

    classifier_trainable_count = (
        count_trainable_parameters(
            classifier
        )
    )

    summary = {
        "version": (
            "medicalnet_resnet18_compatibility_audit_v1"
        ),
        "status": (
            "PASSED_AWAITING_MEDICALNET_FULL_INPUT_MPS_SMOKE_PREFLIGHT"
        ),
        "created_utc": utc_now(),
        "weight_path": str(
            WEIGHTS_PATH
        ),
        "weight_sha256": (
            EXPECTED_WEIGHTS_SHA256
        ),
        "torch_load_weights_only": True,
        "checkpoint_container_type": (
            type(checkpoint).__name__
        ),
        "checkpoint_tensor_keys": (
            len(source_state)
        ),
        "loaded_backbone_tensor_keys": (
            len(transferable)
        ),
        "ignored_checkpoint_tensor_keys": (
            len(ignored)
        ),
        "ignored_segmentation_head_keys": (
            sum(
                key.startswith(
                    "conv_seg."
                )
                for key in ignored
            )
        ),
        "missing_backbone_keys": (
            missing_backbone_keys
        ),
        "unexpected_transfer_keys": (
            unexpected_transfer_keys
        ),
        "shape_mismatches": (
            shape_mismatch
        ),
        "strict_backbone_load": True,
        "loaded_weight_max_abs_diff": (
            max_weight_diff
        ),
        "model_depth": (
            EXPECTED_MODEL_DEPTH
        ),
        "shortcut_type": (
            EXPECTED_SHORTCUT_TYPE
        ),
        "input_channels": (
            EXPECTED_INPUT_CHANNELS
        ),
        "feature_dim": (
            EXPECTED_FEATURE_DIM
        ),
        "new_classification_outputs": (
            EXPECTED_OUTPUTS
        ),
        "new_head_shape": list(
            classifier
            .classifier
            .weight
            .shape
        ),
        "scratch_and_pretrained_parameter_names_equal": True,
        "all_model_parameters_trainable": (
            classifier_parameter_count
            == classifier_trainable_count
        ),
        "classifier_parameter_count": (
            classifier_parameter_count
        ),
        "classifier_trainable_parameter_count": (
            classifier_trainable_count
        ),
        "small_cpu_synthetic_input_shape": (
            list(
                synthetic_input.shape
            )
        ),
        "small_cpu_synthetic_output_shape": (
            list(
                synthetic_logits.shape
            )
        ),
        "small_cpu_synthetic_forward_passed": True,
        "full_input_mps_smoke_run": False,
        "project_image_volumes_read": False,
        "report_text_read": False,
        "case_level_test_labels_read": False,
        "model_training_run": False,
        "test_used": False,
        "elapsed_seconds": elapsed,
        "key_report": str(
            AUDIT_KEY_REPORT
        ),
        "audit_summary": str(
            AUDIT_SUMMARY
        ),
        "next_action": (
            "RUN_MEDICALNET_FULL_INPUT_MPS_SMOKE_PREFLIGHT"
        ),
    }

    atomic_write_json(
        AUDIT_SUMMARY,
        summary,
    )

    return summary


def print_audit(
    summary: dict[str, Any],
) -> None:
    print("=" * 128)
    print(
        " Phase 4 — MedicalNet ResNet-18 "
        "Architecture and Weight Compatibility Audit v1"
    )
    print("=" * 128)
    print(
        f"Status                          : "
        f"{summary['status']}"
    )
    print(
        f"Weight SHA256                   : "
        f"{summary['weight_sha256']}"
    )
    print(
        f"Checkpoint tensor keys          : "
        f"{summary['checkpoint_tensor_keys']}"
    )
    print(
        f"Loaded backbone tensor keys     : "
        f"{summary['loaded_backbone_tensor_keys']}"
    )
    print(
        f"Ignored segmentation-head keys  : "
        f"{summary['ignored_segmentation_head_keys']}"
    )
    print(
        f"Missing / unexpected keys       : "
        f"{len(summary['missing_backbone_keys'])} / "
        f"{len(summary['unexpected_transfer_keys'])}"
    )
    print(
        f"Shape mismatches                : "
        f"{len(summary['shape_mismatches'])}"
    )
    print(
        f"Strict backbone load            : "
        f"{str(summary['strict_backbone_load']).lower()}"
    )
    print(
        f"Loaded weight max abs diff      : "
        f"{summary['loaded_weight_max_abs_diff']}"
    )
    print(
        f"Model depth / shortcut           : "
        f"{summary['model_depth']} / "
        f"{summary['shortcut_type']}"
    )
    print(
        f"Input / feature / outputs        : "
        f"{summary['input_channels']} / "
        f"{summary['feature_dim']} / "
        f"{summary['new_classification_outputs']}"
    )
    print(
        f"New classification head shape   : "
        f"{summary['new_head_shape']}"
    )
    print(
        f"All parameters trainable         : "
        f"{str(summary['all_model_parameters_trainable']).lower()}"
    )
    print(
        f"Small CPU synthetic forward      : "
        f"{str(summary['small_cpu_synthetic_forward_passed']).lower()}"
    )
    print(
        f"Full-input MPS smoke run         : "
        f"{str(summary['full_input_mps_smoke_run']).lower()}"
    )
    print(
        f"Images / reports / Test labels   : "
        f"{str(summary['project_image_volumes_read']).lower()} / "
        f"{str(summary['report_text_read']).lower()} / "
        f"{str(summary['case_level_test_labels_read']).lower()}"
    )
    print(
        f"Training run / Test used         : "
        f"{str(summary['model_training_run']).lower()} / "
        f"{str(summary['test_used']).lower()}"
    )
    print(
        f"Key report                       : "
        f"{summary['key_report']}"
    )
    print(
        f"Audit summary                    : "
        f"{summary['audit_summary']}"
    )
    print(
        f"Next action                      : "
        f"{summary['next_action']}"
    )
    print("=" * 128)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare and audit MedicalNet ResNet-18 "
            "23-dataset assets for the corrected 3D model."
        )
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--preflight-only",
        action="store_true",
    )

    mode.add_argument(
        "--download-assets",
        action="store_true",
    )

    mode.add_argument(
        "--compatibility-audit",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.preflight_only:
        summary = run_preflight()
        print_preflight(summary)
        return

    if args.download_assets:
        summary = download_assets()
        print_download(summary)
        return

    summary = compatibility_audit()
    print_audit(summary)


if __name__ == "__main__":
    main()
