#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — 5×16 Subvolume 3D Production-Path MPS Smoke v1.

This is NOT a production trainer. It stress-tests the exact shared Update
function intended for the future Production Trainer before any 12-epoch run.

Scientific contract
-------------------
- Canonical fixed Train/Validation/Test split: 1393 / 298 / 301.
- Test supervision is counted from raw split tokens but never JSON-parsed.
- Canonical 17-active policy: 10 masked BCE + 7 nnPU + 0 disabled.
- Source volume: int16 HU [64,256,256].
- HU clip [-1000,400] -> float32 [0,1].
- Five overlapping 3D subvolumes along z only:
    [0:16], [12:28], [24:40], [36:52], [48:64]
- Shared MedicalNet-compatible 3D ResNet-18 scratch encoder.
- Label-wise scan-level attention aggregation; labels are never assigned to
  individual subvolumes.
- Exact effective-batch objective over 8 cases.
- Model, attention, loss, backward and AdamW remain on MPS.
- No CPU fallback is allowed for model operators.
- No old 3D Trainer, Run, Smoke, Gate, Log or Checkpoint is read.

Modes
-----
--preflight-only
    Verifies immutable locks, manifests, supervision, policy, subvolume
    geometry, MPS availability and the pooling execution path. Does not load
    any HU volume and does not run the model.

--smoke-only
    Runs sixteen real effective-batch updates in one continuous Process
    (128 Train cases / 640 first-pass chunks / 640 backward chunks).
    The first effective batch is selected to activate all 17 loss heads.
    The computation summary remains provisional until the launcher validates
    the complete combined stdout/stderr log. No checkpoint is produced.

--validate-log LOG_PATH --smoke-exit-code N
    Scans the full smoke log for Metal command-buffer markers, verifies all
    expected work counters, writes a truthful final summary and verdict, and
    exits nonzero on any marker or incomplete computation.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.dont_write_bytecode = True

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

# =============================================================================
# Immutable project paths
# =============================================================================

ROOT = project_root()
PHASE4 = ROOT / 'phaze4'
MODELING_ROOT = PHASE4 / '05_modeling_17active_v2'

# Parent 4×24 protocol: immutable audit parent only.
PARENT_ROOT = MODELING_ROOT / '09_modeling_3d_subvolume_v2'
PARENT_PROTOCOL_RELEASE = (
    PARENT_ROOT
    / '02_protocols'
    / 'releases'
    / 'subvolume_3d_scratch_vs_medicalnet_17active_v1_canonical'
)
PARENT_PROTOCOL_LOCK = PARENT_PROTOCOL_RELEASE / 'LOCK_MANIFEST.json'
PARENT_PROTOCOL_POINTER = (
    PARENT_ROOT
    / '02_protocols'
    / 'releases'
    / 'CURRENT_CANONICAL_SUBVOLUME_3D_SCRATCH_VS_MEDICALNET_17ACTIVE_PROTOCOL.json'
)
PARENT_PROTOCOL_JSON = (
    PARENT_PROTOCOL_RELEASE
    / 'protocol'
    / 'subvolume_3d_scratch_vs_medicalnet_17active_protocol_v1.json'
)
PARENT_TRAINING_CONTRACT = (
    PARENT_PROTOCOL_RELEASE
    / 'protocol'
    / 'subvolume_3d_training_hyperparameters_v1.json'
)
PARENT_SELECTION_CONTRACT = (
    PARENT_PROTOCOL_RELEASE
    / 'protocol'
    / 'subvolume_3d_model_selection_contract_v1.json'
)
PARENT_TRAIN_MANIFEST = (
    PARENT_PROTOCOL_RELEASE
    / 'data_contract'
    / 'subvolume_3d_train_case_manifest_v1.csv'
)
PARENT_VAL_MANIFEST = (
    PARENT_PROTOCOL_RELEASE
    / 'data_contract'
    / 'subvolume_3d_validation_case_manifest_v1.csv'
)
PARENT_TARGET_CONTRACT = (
    PARENT_PROTOCOL_RELEASE
    / 'data_contract'
    / 'subvolume_3d_target_gradient_contract_v1.csv'
)
PARENT_TRAIN_ORDER = (
    PARENT_PROTOCOL_RELEASE
    / 'schedules'
    / 'subvolume_3d_shared_train_case_order_12epochs_v1.csv'
)
PARENT_VAL_ORDER = (
    PARENT_PROTOCOL_RELEASE
    / 'schedules'
    / 'subvolume_3d_shared_validation_case_order_v1.csv'
)
PARENT_POLICY_CSV = (
    PARENT_PROTOCOL_RELEASE
    / 'dependencies'
    / 'canonical_training_policy_17_active_v1.csv'
)
PARENT_PU_PRIORS = (
    PARENT_PROTOCOL_RELEASE
    / 'dependencies'
    / 'pu_prior_scenarios_7_targets_v1.csv'
)
PARENT_SHARED_AGGREGATOR = (
    PARENT_PROTOCOL_RELEASE
    / 'initialization'
    / 'shared_aggregator_initialization_v1.pt'
)

POLICY_RELEASE = (
    MODELING_ROOT
    / '01_training_policy'
    / 'releases'
    / 'training_policy_17_active_v1_canonical'
)
POLICY_LOCK = POLICY_RELEASE / 'LOCK_MANIFEST.json'
POLICY_POINTER = (
    MODELING_ROOT
    / '01_training_policy'
    / 'releases'
    / 'CURRENT_CANONICAL_17_ACTIVE_TRAINING_POLICY.json'
)

SUPERVISION_JSONL = (
    PHASE4
    / '04_training_manifest'
    / '25d_triplets'
    / 'final_v1'
    / 'phase4_25d_case_manifest_17_v1.jsonl'
)

NEW_ROOT = MODELING_ROOT / '09_modeling_3d_subvolume_5x16_v1'
RELEASES_ROOT = NEW_ROOT / '02_protocols' / 'releases'
PROTOCOL_RELEASE = (
    RELEASES_ROOT
    / 'subvolume_3d_5x16_scratch_vs_medicalnet_17active_v1_canonical'
)
PROTOCOL_LOCK = PROTOCOL_RELEASE / 'LOCK_MANIFEST.json'
PROTOCOL_POINTER = (
    RELEASES_ROOT
    / 'CURRENT_CANONICAL_SUBVOLUME_3D_5X16_SCRATCH_VS_MEDICALNET_17ACTIVE_PROTOCOL.json'
)
PROTOCOL_JSON = (
    PROTOCOL_RELEASE
    / 'protocol'
    / 'subvolume_3d_5x16_scratch_vs_medicalnet_17active_protocol_v1.json'
)
TRAIN_MANIFEST_CSV = (
    PROTOCOL_RELEASE
    / 'data_contract'
    / 'subvolume_3d_5x16_train_case_manifest_v1.csv'
)
TRAIN_CASE_ORDER_CSV = (
    PROTOCOL_RELEASE
    / 'schedules'
    / 'subvolume_3d_5x16_shared_train_case_order_12epochs_v1.csv'
)
POLICY_CSV = (
    PROTOCOL_RELEASE
    / 'dependencies'
    / 'canonical_training_policy_17_active_v1.csv'
)
SHARED_AGGREGATOR_ARTIFACT = (
    PROTOCOL_RELEASE
    / 'initialization'
    / 'shared_aggregator_initialization_v1.pt'
)

TEST_ROOT = (
    NEW_ROOT
    / '01_tests'
    / 'production_path_stability_smoke_5x16_v1'
)
PREFLIGHT_SUMMARY = TEST_ROOT / 'preflight_summary_v1.json'
SMOKE_SUMMARY = TEST_ROOT / 'smoke_summary_v1.json'
STABILITY_VERDICT = TEST_ROOT / 'stability_verdict_v1.json'
SMOKE_INVALIDATION = TEST_ROOT / 'SMOKE_INVALIDATED_BY_METAL.json'

VERSION = 'phase4_subvolume_3d_5x16_production_path_smoke_v1'

EXPECTED_PARENT_PROTOCOL_LOCK_SHA256 = (
    '22deb1b55ec483291dd88c7ad77f96fbd3078a3f5264768814f27fb4c9d7fe59'
)
EXPECTED_POLICY_LOCK_SHA256 = (
    'c043aba221024935e4a5a870ad08ce0cb93cc319c70f1c7b7487e02e15719a4d'
)
EXPECTED_SUPERVISION_SHA256 = (
    'b5fc879b2abdb85720ab33a61842e0b2db24de67e3607c258bb35314a8b65480'
)

EXPECTED_SPLIT_COUNTS = {'train': 1393, 'val': 298, 'test': 301}
EXPECTED_VOLUME_SHAPE = (64, 256, 256)
EXPECTED_VOLUME_DTYPE = 'int16'
EXPECTED_VOLUME_KEY = 'hu_volume'

TARGET_ORDER = [
    'ground_glass_opacity',
    'reticulation_or_fibrosis',
    'parenchymal_abnormality',
    'airway_abnormality',
    'attenuation_abnormality',
    'nodular_abnormality',
    'pleural_or_mediastinal_abnormality',
    'extra_pulmonary_report_abnormality',
    'honeycombing',
    'consolidation',
    'bronchiectasis',
    'emphysema',
    'nodule_or_mass',
    'pleural_effusion',
    'lymphadenopathy',
    'atelectasis',
    'mosaic_attenuation',
]
MASKED_BCE_TARGETS = [
    'ground_glass_opacity',
    'reticulation_or_fibrosis',
    'parenchymal_abnormality',
    'honeycombing',
    'consolidation',
    'bronchiectasis',
    'emphysema',
    'nodule_or_mass',
    'pleural_effusion',
    'atelectasis',
]
NNPU_TARGETS = [
    'airway_abnormality',
    'attenuation_abnormality',
    'nodular_abnormality',
    'pleural_or_mediastinal_abnormality',
    'extra_pulmonary_report_abnormality',
    'lymphadenopathy',
    'mosaic_attenuation',
]
TARGET_TO_INDEX = {target: i for i, target in enumerate(TARGET_ORDER)}

RANDOM_SEED = 42017
HU_LOW = -1000.0
HU_HIGH = 400.0
CHUNK_DEPTH = 16
CHUNK_STARTS = (0, 12, 24, 36, 48)
CHUNK_RANGES = tuple(
    (start, start + CHUNK_DEPTH)
    for start in CHUNK_STARTS
)
CHUNK_OVERLAPS = tuple(
    CHUNK_RANGES[index][1] - CHUNK_RANGES[index + 1][0]
    for index in range(len(CHUNK_RANGES) - 1)
)
CHUNKS_PER_CASE = 5
EFFECTIVE_BATCH_CASES = 8
SMOKE_EFFECTIVE_BATCHES = 16
SMOKE_CASES = EFFECTIVE_BATCH_CASES * SMOKE_EFFECTIVE_BATCHES
PRODUCTION_OPTIMIZER_STEPS_PER_EPOCH = 175
STABILITY_PU_WEIGHT = 0.25
FEATURE_DIM = 512
ATTENTION_DIM = 256
LEARNING_RATE = 1.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP_NORM = 5.0
DROPOUT = 0.30
FEATURE_MATCH_TOLERANCE = 5.0e-5

SPLIT_PATTERN = re.compile(r'"split"\s*:\s*"(train|val|test)"', re.IGNORECASE)

METAL_MARKERS = {
    'command_buffer_error': 'command buffer exited with error status',
    'impacting_interactivity': 'kiogpucommandbuffercallbackerrorimpactinginteractivity',
    'mps_operations_incomplete': (
        'the metal performance shaders operations encoded on it '
        'may not have completed'
    ),
}

# =============================================================================
# Generic utilities
# =============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise RuntimeError(f'JSON root is not an object: {path}')
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=str(path.parent),
        prefix=f'.{path.name}.', suffix='.tmp', delete=False,
    ) as f:
        temporary = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    os.replace(temporary, path)


def synchronize() -> None:
    torch.mps.synchronize()


def mps_memory_snapshot() -> dict[str, int | None]:
    if not torch.backends.mps.is_available():
        return {'current_allocated': None, 'driver_allocated': None}
    current = None
    driver = None
    try:
        current = int(torch.mps.current_allocated_memory())
    except Exception:
        pass
    try:
        driver = int(torch.mps.driver_allocated_memory())
    except Exception:
        pass
    return {'current_allocated': current, 'driver_allocated': driver}


def verify_lock(path: Path, expected: str, label: str) -> dict[str, Any]:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f'{label} lock SHA256 changed.\nExpected: {expected}\nActual:   {actual}'
        )
    return {'path': str(path), 'sha256': actual}


def verify_pointer(path: Path, expected_lock: str, label: str) -> dict[str, Any]:
    pointer = read_json(path)
    if pointer.get('status') != 'CANONICAL':
        raise RuntimeError(f'{label} pointer is not CANONICAL: {path}')
    lock_path = Path(str(pointer.get('lock_manifest', '')))
    if not lock_path.is_file():
        raise FileNotFoundError(lock_path)
    actual = sha256_file(lock_path)
    if actual != pointer.get('lock_manifest_sha256') or actual != expected_lock:
        raise RuntimeError(f'{label} pointer lock mismatch: {actual}')
    return pointer


def tensor_state_digest(
    state: dict[str, torch.Tensor],
) -> str:
    digest = hashlib.sha256()

    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('utf-8'))
        digest.update(str(tuple(tensor.shape)).encode('utf-8'))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


def recursive_contains(
    value: Any,
    expected: str,
) -> bool:
    if isinstance(value, dict):
        return any(
            recursive_contains(item, expected)
            for item in value.values()
        )
    if isinstance(value, list):
        return any(
            recursive_contains(item, expected)
            for item in value
        )
    return str(value) == expected


def verify_locked_release(
    release_root: Path,
) -> dict[str, Any]:
    lock_path = release_root / 'LOCK_MANIFEST.json'
    lock = read_json(lock_path)

    if lock.get('status') != 'CANONICAL':
        raise RuntimeError(
            f'Release is not CANONICAL: {release_root}'
        )

    rows = lock.get('files')

    if not isinstance(rows, list):
        raise RuntimeError(
            'Release lock file list is missing.'
        )

    issues: list[str] = []

    for row in rows:
        relative = Path(row['relative_path'])
        path = release_root / relative

        if not path.is_file():
            issues.append(f'missing:{relative}')
            continue

        if sha256_file(path) != row['sha256']:
            issues.append(f'sha256:{relative}')

        if path.stat().st_size != int(row['bytes']):
            issues.append(f'bytes:{relative}')

    if issues:
        raise RuntimeError(
            'Release verification failed: '
            + ', '.join(issues[:10])
        )

    return {
        'release_root': str(release_root),
        'lock_path': str(lock_path),
        'lock_sha256': sha256_file(lock_path),
        'locked_files': len(rows),
    }


def create_lock_manifest(
    release_root: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    for path in sorted(release_root.rglob('*')):
        if not path.is_file():
            continue

        if path.name == 'LOCK_MANIFEST.json':
            continue

        rows.append(
            {
                'relative_path': str(
                    path.relative_to(release_root)
                ),
                'sha256': sha256_file(path),
                'bytes': path.stat().st_size,
            }
        )

    lock = {
        'version': (
            'subvolume_3d_5x16_protocol_lock_v1'
        ),
        'status': 'CANONICAL',
        'created_utc': utc_now(),
        'locked_files': len(rows),
        'files': rows,
    }
    atomic_write_json(
        release_root / 'LOCK_MANIFEST.json',
        lock,
    )
    return lock


def copy_file(
    source: Path,
    destination: Path,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    shutil.copy2(source, destination)


def verify_parent_protocol() -> dict[str, Any]:
    actual = sha256_file(
        PARENT_PROTOCOL_LOCK
    )

    if actual != EXPECTED_PARENT_PROTOCOL_LOCK_SHA256:
        raise RuntimeError(
            'Parent 4×24 Protocol lock changed.\n'
            f'Expected: {EXPECTED_PARENT_PROTOCOL_LOCK_SHA256}\n'
            f'Actual:   {actual}'
        )

    parent = verify_locked_release(
        PARENT_PROTOCOL_RELEASE
    )
    pointer = read_json(
        PARENT_PROTOCOL_POINTER
    )

    if not recursive_contains(
        pointer,
        EXPECTED_PARENT_PROTOCOL_LOCK_SHA256,
    ):
        raise RuntimeError(
            'Parent Protocol pointer does not reference '
            'the expected lock.'
        )

    return parent


def ensure_5x16_protocol_release() -> dict[str, Any]:
    parent = verify_parent_protocol()

    if PROTOCOL_RELEASE.exists():
        release = verify_locked_release(
            PROTOCOL_RELEASE
        )
        pointer = read_json(
            PROTOCOL_POINTER
        )

        if not recursive_contains(
            pointer,
            release['lock_sha256'],
        ):
            raise RuntimeError(
                '5×16 Protocol pointer/lock mismatch.'
            )

        return {
            **release,
            'parent_lock_sha256': (
                EXPECTED_PARENT_PROTOCOL_LOCK_SHA256
            ),
            'reused_existing_release': True,
        }

    RELEASES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )
    staging = Path(
        tempfile.mkdtemp(
            prefix='.subvolume_3d_5x16_protocol_v1.',
            dir=str(RELEASES_ROOT),
        )
    )

    try:
        protocol_dir = staging / 'protocol'
        data_dir = staging / 'data_contract'
        schedule_dir = staging / 'schedules'
        dependency_dir = staging / 'dependencies'
        initialization_dir = staging / 'initialization'
        source_dir = staging / 'source'

        for path in (
            protocol_dir,
            data_dir,
            schedule_dir,
            dependency_dir,
            initialization_dir,
            source_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

        parent_training = read_json(
            PARENT_TRAINING_CONTRACT
        )
        parent_selection = read_json(
            PARENT_SELECTION_CONTRACT
        )

        geometry = validate_chunk_geometry()
        protocol = {
            'version': (
                'subvolume_3d_5x16_scratch_vs_medicalnet_'
                '17active_protocol_v1'
            ),
            'status': 'CANONICAL_PROTOCOL_CONTRACT',
            'created_utc': utc_now(),
            'parent_protocol': {
                'release_root': str(
                    PARENT_PROTOCOL_RELEASE
                ),
                'lock_sha256': (
                    EXPECTED_PARENT_PROTOCOL_LOCK_SHA256
                ),
            },
            'reason_for_amendment': (
                'The 4×24 Production Arm-A Run produced an '
                'immediate Metal command-buffer failure. '
                'Peak per-chunk axial depth is reduced from '
                '24 to 16 while retaining full 256×256 XY.'
            ),
            'data': {
                'train_cases': 1393,
                'validation_cases': 298,
                'test_cases_used_for_training_or_selection': 0,
                'source_volume_shape': [64, 256, 256],
                'source_dtype': 'int16',
                'source_npz_key': 'hu_volume',
                'hu_clip': [-1000.0, 400.0],
                'report_text_used': False,
            },
            'subvolume_geometry': {
                **geometry,
                'whole_xy_field_retained': True,
                'scan_level_loss_after_aggregation': True,
                'chunk_level_label_assignment': False,
            },
            'architecture': {
                'encoder': (
                    'MedicalNet-compatible 3D ResNet-18 shortcut-A'
                ),
                'shared_encoder_across_five_chunks': True,
                'scan_aggregator': (
                    'label-wise gated attention'
                ),
                'feature_dimension': FEATURE_DIM,
                'attention_dimension': ATTENTION_DIM,
                'outputs': 17,
            },
            'paired_arms': {
                'arm_A': 'Scratch',
                'arm_B': 'MedicalNet resnet_18_23dataset',
                'same_architecture': True,
                'same_scan_aggregator_initialization': True,
                'only_intended_difference': (
                    'encoder initialization'
                ),
            },
            'training': {
                **parent_training,
                'geometry_override': '5×16',
                'cpu_fallback_allowed': False,
            },
            'model_selection': parent_selection,
            'loss': {
                'masked_bce_targets': 10,
                'nnpu_targets': 7,
                'disabled_targets': 0,
            },
            'production_path_requirement': {
                'future_trainer_must_import_locked_source': (
                    'phase4_subvolume_3d_5x16_production_path_smoke_v1.py'
                ),
                'exact_update_function': (
                    'exact_effective_update'
                ),
            },
            'old_4x24_run_resume_allowed': False,
            'test_tuning': False,
        }

        atomic_write_json(
            protocol_dir
            / 'subvolume_3d_5x16_scratch_vs_medicalnet_'
            '17active_protocol_v1.json',
            protocol,
        )
        atomic_write_json(
            protocol_dir
            / 'subvolume_3d_5x16_geometry_contract_v1.json',
            {
                'version': (
                    'subvolume_3d_5x16_geometry_contract_v1'
                ),
                'status': 'LOCKED',
                **geometry,
            },
        )
        atomic_write_json(
            protocol_dir
            / 'subvolume_3d_5x16_training_hyperparameters_v1.json',
            {
                **parent_training,
                'version': (
                    'subvolume_3d_5x16_training_hyperparameters_v1'
                ),
                'status': 'LOCKED',
                'chunk_depth': 16,
                'chunks_per_case': 5,
                'cpu_fallback_allowed': False,
            },
        )
        atomic_write_json(
            protocol_dir
            / 'subvolume_3d_5x16_model_selection_contract_v1.json',
            {
                **parent_selection,
                'version': (
                    'subvolume_3d_5x16_model_selection_contract_v1'
                ),
                'status': 'LOCKED',
            },
        )

        copies = [
            (
                PARENT_TRAIN_MANIFEST,
                data_dir
                / 'subvolume_3d_5x16_train_case_manifest_v1.csv',
            ),
            (
                PARENT_VAL_MANIFEST,
                data_dir
                / 'subvolume_3d_5x16_validation_case_manifest_v1.csv',
            ),
            (
                PARENT_TARGET_CONTRACT,
                data_dir
                / 'subvolume_3d_5x16_target_gradient_contract_v1.csv',
            ),
            (
                PARENT_TRAIN_ORDER,
                schedule_dir
                / 'subvolume_3d_5x16_shared_train_case_order_12epochs_v1.csv',
            ),
            (
                PARENT_VAL_ORDER,
                schedule_dir
                / 'subvolume_3d_5x16_shared_validation_case_order_v1.csv',
            ),
            (
                PARENT_POLICY_CSV,
                dependency_dir
                / 'canonical_training_policy_17_active_v1.csv',
            ),
            (
                PARENT_PU_PRIORS,
                dependency_dir
                / 'pu_prior_scenarios_7_targets_v1.csv',
            ),
            (
                PARENT_SHARED_AGGREGATOR,
                initialization_dir
                / 'shared_aggregator_initialization_v1.pt',
            ),
            (
                PARENT_PROTOCOL_JSON,
                dependency_dir
                / 'parent_4x24_protocol.json',
            ),
            (
                Path(__file__).resolve(),
                source_dir
                / 'phase4_subvolume_3d_5x16_'
                'production_path_smoke_v1.py',
            ),
        ]

        for source, destination in copies:
            copy_file(source, destination)

        atomic_write_json(
            dependency_dir
            / 'dependency_provenance_v1.json',
            {
                'version': (
                    'subvolume_3d_5x16_dependency_provenance_v1'
                ),
                'created_utc': utc_now(),
                'parent_protocol_lock_sha256': (
                    EXPECTED_PARENT_PROTOCOL_LOCK_SHA256
                ),
                'policy_lock_sha256': (
                    EXPECTED_POLICY_LOCK_SHA256
                ),
                'supervision_sha256': (
                    EXPECTED_SUPERVISION_SHA256
                ),
                'production_path_source_sha256': (
                    sha256_file(
                        Path(__file__).resolve()
                    )
                ),
            },
        )

        create_lock_manifest(
            staging
        )
        lock_sha = sha256_file(
            staging / 'LOCK_MANIFEST.json'
        )
        os.replace(
            staging,
            PROTOCOL_RELEASE,
        )

        atomic_write_json(
            PROTOCOL_POINTER,
            {
                'version': (
                    'CURRENT_CANONICAL_SUBVOLUME_3D_5X16_'
                    'SCRATCH_VS_MEDICALNET_17ACTIVE_PROTOCOL'
                ),
                'status': 'CANONICAL',
                'updated_utc': utc_now(),
                'release_root': str(
                    PROTOCOL_RELEASE
                ),
                'lock_manifest': str(
                    PROTOCOL_LOCK
                ),
                'lock_manifest_sha256': lock_sha,
                'parent_4x24_lock_sha256': (
                    EXPECTED_PARENT_PROTOCOL_LOCK_SHA256
                ),
            },
        )

        release = verify_locked_release(
            PROTOCOL_RELEASE
        )

        if release['lock_sha256'] != lock_sha:
            raise RuntimeError(
                '5×16 Protocol lock changed after release.'
            )

        return {
            **release,
            'parent_lock_sha256': (
                EXPECTED_PARENT_PROTOCOL_LOCK_SHA256
            ),
            'reused_existing_release': False,
        }

    finally:
        if staging.exists():
            shutil.rmtree(
                staging,
                ignore_errors=True,
            )


def load_shared_aggregator_state() -> tuple[
    dict[str, torch.Tensor],
    dict[str, Any],
]:
    artifact = torch.load(
        SHARED_AGGREGATOR_ARTIFACT,
        map_location='cpu',
        weights_only=True,
    )
    state = artifact.get('state_dict')

    if not isinstance(state, dict):
        raise RuntimeError(
            'Shared aggregator state_dict is missing.'
        )

    normalized = {
        str(key): value.detach().cpu().clone()
        for key, value in state.items()
    }
    digest = tensor_state_digest(
        normalized
    )

    if digest != artifact.get('state_sha256'):
        raise RuntimeError(
            'Shared aggregator state digest changed.'
        )

    if artifact.get('random_seed') != RANDOM_SEED:
        raise RuntimeError(
            'Shared aggregator random seed changed.'
        )

    return normalized, {
        'path': str(
            SHARED_AGGREGATOR_ARTIFACT
        ),
        'file_sha256': sha256_file(
            SHARED_AGGREGATOR_ARTIFACT
        ),
        'state_sha256': digest,
        'random_seed': RANDOM_SEED,
    }

# =============================================================================
# Data and supervision
# =============================================================================

def load_train_manifest() -> dict[str, dict[str, Any]]:
    rows = read_csv(TRAIN_MANIFEST_CSV)
    required = {
        'case_key', 'split', 'hu_npz_path', 'npz_key',
        'depth', 'height', 'width', 'dtype',
    }
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError('Train manifest schema is missing required columns.')
    records: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_key = row['case_key']
        if row['split'].lower() != 'train':
            raise RuntimeError(f'Non-Train row in Train manifest: {case_key}')
        if not case_key.startswith('CASE_') or case_key in records:
            raise RuntimeError(f'Unsafe or duplicate case key: {case_key}')
        shape = (int(row['depth']), int(row['height']), int(row['width']))
        if shape != EXPECTED_VOLUME_SHAPE:
            raise RuntimeError(f'Unexpected volume shape for {case_key}: {shape}')
        if row['dtype'] != EXPECTED_VOLUME_DTYPE:
            raise RuntimeError(f'Unexpected dtype for {case_key}: {row["dtype"]}')
        if row['npz_key'] != EXPECTED_VOLUME_KEY:
            raise RuntimeError(f'Unexpected NPZ key for {case_key}: {row["npz_key"]}')
        volume_path = Path(row['hu_npz_path'])
        if not volume_path.is_file():
            raise FileNotFoundError(volume_path)
        records[case_key] = {'case_key': case_key, 'volume_path': volume_path}
    if len(records) != EXPECTED_SPLIT_COUNTS['train']:
        raise RuntimeError(f'Train manifest count changed: {len(records)}')
    return records


def load_epoch1_order() -> list[str]:
    rows = read_csv(TRAIN_CASE_ORDER_CSV)
    values = sorted(
        (int(row['order_index']), row['case_key'])
        for row in rows if int(row['epoch']) == 1
    )
    case_keys = [case_key for _, case_key in values]
    if len(case_keys) != EXPECTED_SPLIT_COUNTS['train']:
        raise RuntimeError(f'Epoch-1 schedule count changed: {len(case_keys)}')
    if len(set(case_keys)) != len(case_keys):
        raise RuntimeError('Epoch-1 schedule contains duplicate cases.')
    return case_keys


def resolve_supervision(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    supervision = record.get('training_supervision')
    if not isinstance(supervision, dict):
        supervision = record.get('supervision')
    if not isinstance(supervision, dict):
        raise RuntimeError(f'Supervision missing: {record.get("case_key")}')
    target_order = supervision.get('target_order')
    if target_order is not None and list(target_order) != TARGET_ORDER:
        raise RuntimeError('Supervision target order changed.')
    labels_value = supervision.get('labels')
    masks_value = supervision.get('masks')
    if not isinstance(labels_value, dict) or not isinstance(masks_value, dict):
        raise RuntimeError('Supervision labels/masks are not target-keyed.')
    labels: list[int] = []
    masks: list[int] = []
    for target in TARGET_ORDER:
        mask = int(masks_value[target])
        label_value = labels_value.get(target)
        if mask not in {0, 1}:
            raise RuntimeError(f'Non-binary mask: {target}')
        if label_value is None:
            if mask != 0:
                raise RuntimeError(f'Null active label: {target}')
            label = 0
        else:
            label = int(label_value)
            if label not in {0, 1}:
                raise RuntimeError(f'Non-binary label: {target}')
        labels.append(label)
        masks.append(mask)
    return np.asarray(labels, np.float32), np.asarray(masks, np.float32)


def load_train_supervision() -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    if sha256_file(SUPERVISION_JSONL) != EXPECTED_SUPERVISION_SHA256:
        raise RuntimeError('Canonical supervision SHA256 changed.')
    records: dict[str, dict[str, Any]] = {}
    counts = {'train': 0, 'val': 0, 'test': 0}
    with SUPERVISION_JSONL.open('r', encoding='utf-8') as f:
        for line_number, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            match = SPLIT_PATTERN.search(raw)
            if match is None:
                raise RuntimeError(f'Split token missing at line {line_number}.')
            split = match.group(1).lower()
            counts[split] += 1
            # Critical separation: Test row is not JSON-parsed.
            if split == 'test':
                continue
            record = json.loads(raw)
            if split != 'train':
                continue
            case_key = str(record.get('case_key', ''))
            labels, masks = resolve_supervision(record)
            records[case_key] = {
                'case_key': case_key,
                'labels': labels,
                'masks': masks,
            }
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f'Supervision split counts changed: {counts}')
    if len(records) != EXPECTED_SPLIT_COUNTS['train']:
        raise RuntimeError(f'Train supervision count changed: {len(records)}')
    return records, counts


def load_policy() -> dict[str, Any]:
    rows = read_csv(POLICY_CSV)
    if [row['target'] for row in rows] != TARGET_ORDER:
        raise RuntimeError('Canonical policy target order changed.')
    by_target: dict[str, dict[str, Any]] = {}
    counts = {'masked_bce': 0, 'nnpu': 0}
    for index, row in enumerate(rows):
        target = row['target']
        mode = row['loss_mode']
        if mode not in counts:
            raise RuntimeError(f'Unexpected loss mode: {mode}')
        if int(row['target_index']) != index:
            raise RuntimeError(f'Target index changed: {target}')
        if int(row['direct_gradient_enabled']) != 1:
            raise RuntimeError(f'Direct gradient disabled: {target}')
        pos_weight = row['positive_class_weight']
        prior = row['pu_primary_class_prior']
        by_target[target] = {
            'loss_mode': mode,
            'positive_class_weight': None if pos_weight == '' else float(pos_weight),
            'pu_class_prior': None if prior == '' else float(prior),
        }
        counts[mode] += 1
    if counts != {'masked_bce': 10, 'nnpu': 7}:
        raise RuntimeError(f'Canonical policy counts changed: {counts}')
    for target in NNPU_TARGETS:
        prior = by_target[target]['pu_class_prior']
        if prior is None or not (0.0 < prior < 1.0):
            raise RuntimeError(f'Invalid PU prior: {target}={prior}')
    return {'by_target': by_target, 'counts': counts}


def load_volume_cpu(record: dict[str, Any]) -> np.ndarray:
    with np.load(record['volume_path'], allow_pickle=False) as archive:
        if EXPECTED_VOLUME_KEY not in archive.files:
            raise RuntimeError(f'Missing {EXPECTED_VOLUME_KEY}: {record["volume_path"]}')
        volume = np.asarray(archive[EXPECTED_VOLUME_KEY])
    if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE or str(volume.dtype) != EXPECTED_VOLUME_DTYPE:
        raise RuntimeError(f'Volume contract changed: {record["volume_path"]}')
    normalized = np.clip(volume.astype(np.float32, copy=False), HU_LOW, HU_HIGH)
    normalized = (normalized - HU_LOW) / (HU_HIGH - HU_LOW)
    return np.ascontiguousarray(normalized)


def chunk_tensor(volume: np.ndarray, start: int, device: torch.device) -> torch.Tensor:
    end = start + CHUNK_DEPTH
    chunk = np.ascontiguousarray(volume[start:end])
    if tuple(chunk.shape) != (CHUNK_DEPTH, 256, 256):
        raise RuntimeError(f'Unexpected chunk shape: {chunk.shape}')
    return torch.from_numpy(chunk).unsqueeze(0).unsqueeze(0).to(
        device=device, dtype=torch.float32
    )

# =============================================================================
# MPS-native MedicalNet-compatible 3D ResNet-18
# =============================================================================

def _triple(value: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    output = tuple(int(v) for v in value)
    if len(output) != 3:
        raise RuntimeError(f'Expected triple, found: {value}')
    return output


def _ordered_maximum(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    output = a
    output = torch.where(b > output, b, output)
    output = torch.where(c > output, c, output)
    return output


def _pool_axis3(x: torch.Tensor, dimension: int, stride: int, padding: int) -> torch.Tensor:
    if padding:
        if dimension == 4:
            pad = (padding, padding, 0, 0, 0, 0)
        elif dimension == 3:
            pad = (0, 0, padding, padding, 0, 0)
        elif dimension == 2:
            pad = (0, 0, 0, 0, padding, padding)
        else:
            raise RuntimeError(f'Invalid dimension: {dimension}')
        x = F.pad(x, pad, mode='constant', value=float('-inf'))
    output_length = (int(x.shape[dimension]) - 3) // stride + 1
    if output_length <= 0:
        raise RuntimeError('Non-positive pooling output length.')
    views = []
    for offset in range(3):
        slices = [slice(None)] * 5
        slices[dimension] = slice(offset, offset + output_length * stride, stride)
        view = x[tuple(slices)]
        if int(view.shape[dimension]) != output_length:
            raise RuntimeError('Streaming pooling view-length mismatch.')
        views.append(view)
    return _ordered_maximum(views[0], views[1], views[2])


class StreamingMaxPool3d(nn.Module):
    """Exact 3x3x3 MaxPool using only device-native tensor operations."""
    def __init__(self, kernel_size=3, stride=2, padding=1) -> None:
        super().__init__()
        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        if self.kernel_size != (3, 3, 3):
            raise RuntimeError('StreamingMaxPool3d requires kernel_size=3.')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sd, sh, sw = self.stride
        pd, ph, pw = self.padding
        x = _pool_axis3(x, 4, sw, pw)
        x = _pool_axis3(x, 3, sh, ph)
        x = _pool_axis3(x, 2, sd, pd)
        return x


def shortcut_a(x: torch.Tensor, planes: int, stride: int) -> torch.Tensor:
    output = x[:, :, ::stride, ::stride, ::stride]
    channel_padding = int(planes) - int(output.shape[1])
    if channel_padding < 0:
        raise RuntimeError('Negative shortcut channel padding.')
    if channel_padding:
        zeros = output.new_zeros(
            output.shape[0], channel_padding,
            output.shape[2], output.shape[3], output.shape[4],
        )
        output = torch.cat((output, zeros), dim=1)
    return output


class ShortcutA(nn.Module):
    def __init__(self, planes: int, stride: int) -> None:
        super().__init__()
        self.planes = int(planes)
        self.stride = int(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return shortcut_a(x, self.planes, self.stride)


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(
        self, inplanes: int, planes: int, stride: int = 1,
        dilation: int = 1, downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(
            inplanes, planes, kernel_size=3, stride=stride,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv3d(
            planes, planes, kernel_size=3, stride=1,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class MedicalNetCompatibleEncoder(nn.Module):
    """ResNet-18 encoder matching MedicalNet resnet_18 shortcut-A backbone."""
    def __init__(self, pool_factory: Callable[[], nn.Module]) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(
            1, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=False)
        self.maxpool = pool_factory()
        self.layer1 = self._make_layer(64, blocks=2, stride=1, dilation=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2, dilation=1)
        self.layer3 = self._make_layer(256, blocks=2, stride=1, dilation=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=1, dilation=4)
        self._initialize()

    def _make_layer(self, planes: int, blocks: int, stride: int, dilation: int) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes:
            downsample = ShortcutA(planes=planes, stride=stride)
        layers: list[nn.Module] = [
            BasicBlock3D(
                self.inplanes, planes, stride=stride,
                dilation=dilation, downsample=downsample,
            )
        ]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def _initialize(self) -> None:
        torch.manual_seed(RANDOM_SEED)
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                module.running_mean.zero_()
                module.running_var.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x.mean(dim=(2, 3, 4))


class LabelWiseAttentionAggregator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_v = nn.Linear(FEATURE_DIM, ATTENTION_DIM)
        self.attention_u = nn.Linear(FEATURE_DIM, ATTENTION_DIM)
        self.attention_w = nn.Linear(ATTENTION_DIM, len(TARGET_ORDER), bias=False)
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier_weight = nn.Parameter(torch.empty(len(TARGET_ORDER), FEATURE_DIM))
        self.classifier_bias = nn.Parameter(torch.zeros(len(TARGET_ORDER)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.manual_seed(RANDOM_SEED + 1)
        nn.init.xavier_uniform_(self.attention_v.weight)
        nn.init.zeros_(self.attention_v.bias)
        nn.init.xavier_uniform_(self.attention_u.weight)
        nn.init.zeros_(self.attention_u.bias)
        nn.init.xavier_uniform_(self.attention_w.weight)
        nn.init.normal_(self.classifier_weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.classifier_bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or features.shape[1:] != (CHUNKS_PER_CASE, FEATURE_DIM):
            raise RuntimeError(f'Unexpected feature bag shape: {tuple(features.shape)}')
        attention_hidden = torch.tanh(self.attention_v(features)) * torch.sigmoid(
            self.attention_u(features)
        )
        scores = self.attention_w(attention_hidden)  # [B,K,T]
        weights = torch.softmax(scores, dim=1)
        aggregated = torch.einsum('bkt,bkf->btf', weights, features)
        aggregated = self.dropout(aggregated)
        logits = (aggregated * self.classifier_weight.unsqueeze(0)).sum(dim=-1)
        logits = logits + self.classifier_bias.unsqueeze(0)
        return logits, weights


class Subvolume3DMIL(nn.Module):
    def __init__(self, pool_factory: Callable[[], nn.Module]) -> None:
        super().__init__()
        self.encoder = MedicalNetCompatibleEncoder(pool_factory)
        self.aggregator = LabelWiseAttentionAggregator()

    def freeze_batchnorm_statistics(self) -> None:
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm3d):
                module.eval()
                for parameter in module.parameters(recurse=False):
                    parameter.requires_grad_(True)


def native_maxpool_mps_test() -> tuple[bool, str]:
    """Test native MPS MaxPool3d forward AND backward without CPU fallback."""
    device = torch.device('mps')
    try:
        x = torch.randn(1, 2, 9, 11, 13, device=device, requires_grad=True)
        y = F.max_pool3d(x, kernel_size=3, stride=2, padding=1)
        y.square().mean().backward()
        synchronize()
        if x.grad is None or not torch.isfinite(x.grad).all():
            return False, 'native MaxPool3d produced invalid gradient'
        del x, y
        torch.mps.empty_cache()
        return True, 'native MPS MaxPool3d forward/backward passed'
    except Exception as exc:
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
        return False, f'{type(exc).__name__}: {exc}'


def select_pool_factory() -> tuple[Callable[[], nn.Module], dict[str, Any]]:
    native_passed, detail = native_maxpool_mps_test()
    if native_passed:
        return (
            lambda: nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
            {'mode': 'native_mps_maxpool3d', 'native_test': detail, 'cpu_fallback': False},
        )
    # Exact device-native implementation; still no CPU fallback.
    return (
        lambda: StreamingMaxPool3d(kernel_size=3, stride=2, padding=1),
        {'mode': 'streaming_mps_maxpool3d', 'native_test': detail, 'cpu_fallback': False},
    )

# =============================================================================
# Objective and exact memory-bounded update
# =============================================================================


def compute_effective_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
    policy: dict[str, Any],
    pu_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
]:
    if not 0.0 <= float(pu_weight) <= 1.0:
        raise RuntimeError(
            f'Invalid PU weight: {pu_weight}'
        )

    bce_losses: list[torch.Tensor] = []
    pu_losses: list[torch.Tensor] = []
    bce_active: list[str] = []
    pu_active: list[str] = []

    for target in MASKED_BCE_TARGETS:
        index = TARGET_TO_INDEX[target]
        active = masks[:, index] > 0.5
        if not torch.any(active):
            continue
        target_logits = logits[active, index]
        target_labels = labels[active, index]
        value = policy['by_target'][target]['positive_class_weight']
        pos_weight = torch.tensor(
            1.0 if value is None else float(value),
            device=logits.device,
            dtype=logits.dtype,
        )
        bce_losses.append(
            F.binary_cross_entropy_with_logits(
                target_logits,
                target_labels,
                pos_weight=pos_weight,
            )
        )
        bce_active.append(target)

    for target in NNPU_TARGETS:
        index = TARGET_TO_INDEX[target]
        positive = (
            (masks[:, index] > 0.5)
            & (labels[:, index] > 0.5)
        )
        unlabeled = masks[:, index] < 0.5

        if not torch.any(positive) or not torch.any(unlabeled):
            continue

        positive_logits = logits[positive, index]
        unlabeled_logits = logits[unlabeled, index]
        prior = float(
            policy['by_target'][target]['pu_class_prior']
        )
        positive_risk = (
            prior
            * F.softplus(-positive_logits).mean()
        )
        raw_negative_risk = (
            F.softplus(unlabeled_logits).mean()
            - prior
            * F.softplus(positive_logits).mean()
        )
        pu_losses.append(
            positive_risk
            + torch.clamp(
                raw_negative_risk,
                min=0.0,
            )
        )
        pu_active.append(target)

    bce_component = (
        torch.stack(bce_losses).mean()
        if bce_losses
        else logits.sum() * 0.0
    )
    pu_component = (
        torch.stack(pu_losses).mean()
        if pu_losses
        else logits.sum() * 0.0
    )
    total = (
        bce_component
        + float(pu_weight)
        * pu_component
    )

    return (
        total,
        bce_component,
        pu_component,
        {
            'bce_active_targets': bce_active,
            'nnpu_active_targets': pu_active,
            'bce_active_count': len(bce_active),
            'nnpu_active_count': len(pu_active),
        },
    )



def coverage_requirements(record: dict[str, Any]) -> set[str]:
    labels = record['labels']
    masks = record['masks']
    covered: set[str] = set()
    for target in MASKED_BCE_TARGETS:
        index = TARGET_TO_INDEX[target]
        if masks[index] == 1:
            covered.add(f'bce:{target}')
    for target in NNPU_TARGETS:
        index = TARGET_TO_INDEX[target]
        if masks[index] == 1 and labels[index] == 1:
            covered.add(f'pu_pos:{target}')
        if masks[index] == 0:
            covered.add(f'pu_unl:{target}')
    return covered


def select_full_coverage_batch(
    train_order: list[str], supervision: dict[str, dict[str, Any]],
) -> list[str]:
    required = {
        *(f'bce:{target}' for target in MASKED_BCE_TARGETS),
        *(f'pu_pos:{target}' for target in NNPU_TARGETS),
        *(f'pu_unl:{target}' for target in NNPU_TARGETS),
    }
    coverage = {key: coverage_requirements(supervision[key]) for key in train_order}
    for attempt in range(300):
        rng = random.Random(RANDOM_SEED + attempt)
        available = list(train_order)
        rng.shuffle(available)
        selected: list[str] = []
        remaining = set(required)
        while remaining and len(selected) < EFFECTIVE_BATCH_CASES:
            best_key = None
            best_score = -1
            for key in available:
                if key in selected:
                    continue
                score = len(coverage[key] & remaining)
                if score > best_score:
                    best_score = score
                    best_key = key
            if best_key is None or best_score <= 0:
                break
            selected.append(best_key)
            remaining -= coverage[best_key]
        if not remaining:
            for key in train_order:
                if len(selected) >= EFFECTIVE_BATCH_CASES:
                    break
                if key not in selected:
                    selected.append(key)
            return selected[:EFFECTIVE_BATCH_CASES]
    raise RuntimeError('Could not select an 8-case batch activating all 17 heads.')


def head_gradient_norms(model: Subvolume3DMIL) -> list[float]:
    weight_grad = model.aggregator.classifier_weight.grad
    bias_grad = model.aggregator.classifier_bias.grad
    if weight_grad is None or bias_grad is None:
        return [0.0] * len(TARGET_ORDER)
    return [
        float(torch.sqrt(weight_grad[i].float().square().sum() + bias_grad[i].float().square()).item())
        for i in range(len(TARGET_ORDER))
    ]


def exact_effective_update(
    model: Subvolume3DMIL,
    optimizer: torch.optim.Optimizer,
    case_keys: list[str],
    case_records: dict[str, dict[str, Any]],
    supervision: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    device: torch.device,
    batch_index: int,
    pu_weight: float,
) -> dict[str, Any]:
    if len(case_keys) != EFFECTIVE_BATCH_CASES:
        raise RuntimeError(f'Expected 8 cases, found {len(case_keys)}')

    model.train()
    model.freeze_batchnorm_statistics()
    optimizer.zero_grad(set_to_none=True)

    first_features: list[torch.Tensor] = []
    labels_cpu: list[np.ndarray] = []
    masks_cpu: list[np.ndarray] = []
    volumes: dict[str, np.ndarray] = {}

    first_start = time.perf_counter()
    with torch.no_grad():
        for case_position, case_key in enumerate(case_keys, start=1):
            volume = load_volume_cpu(case_records[case_key])
            volumes[case_key] = volume
            case_features: list[torch.Tensor] = []
            for chunk_position, start in enumerate(CHUNK_STARTS, start=1):
                tensor = chunk_tensor(volume, start, device)
                synchronize()
                feature = model.encoder(tensor)
                synchronize()
                if tuple(feature.shape) != (1, FEATURE_DIM):
                    raise RuntimeError(f'Unexpected encoder feature shape: {tuple(feature.shape)}')
                if not torch.isfinite(feature).all():
                    raise RuntimeError('Non-finite first-pass feature.')
                case_features.append(feature.squeeze(0))
                del tensor, feature
            first_features.append(torch.stack(case_features, dim=0))
            labels_cpu.append(supervision[case_key]['labels'])
            masks_cpu.append(supervision[case_key]['masks'])
            print(
                f'Batch {batch_index + 1}/{SMOKE_EFFECTIVE_BATCHES} '
                f'first-pass case {case_position}/8 PASSED | {case_key}',
                flush=True,
            )
    feature_tensor = torch.stack(first_features, dim=0).detach().requires_grad_(True)
    labels = torch.from_numpy(np.stack(labels_cpu)).to(device=device, dtype=torch.float32)
    masks = torch.from_numpy(np.stack(masks_cpu)).to(device=device, dtype=torch.float32)

    logits, attention = model.aggregator(feature_tensor)
    loss, bce_loss, pu_loss, details = compute_effective_batch_loss(
        logits, labels, masks, policy, pu_weight
    )
    loss.backward()
    synchronize()

    if feature_tensor.grad is None or not torch.isfinite(feature_tensor.grad).all():
        raise RuntimeError('Missing or non-finite feature gradient.')
    feature_gradients = feature_tensor.grad.detach().clone()
    head_norms_before_backbone = head_gradient_norms(model)

    if not torch.allclose(
        attention.sum(dim=1),
        torch.ones_like(attention.sum(dim=1)),
        atol=1.0e-6,
        rtol=0.0,
    ):
        raise RuntimeError('Label-wise attention does not sum to one over chunks.')

    second_start = time.perf_counter()
    maximum_feature_difference = 0.0
    for case_position, case_key in enumerate(case_keys):
        volume = volumes[case_key]
        for chunk_position, start in enumerate(CHUNK_STARTS):
            tensor = chunk_tensor(volume, start, device)
            synchronize()
            recomputed = model.encoder(tensor)
            synchronize()
            reference = feature_tensor.detach()[case_position, chunk_position].unsqueeze(0)
            difference = float((recomputed.detach() - reference).abs().max().item())
            maximum_feature_difference = max(maximum_feature_difference, difference)
            if difference > FEATURE_MATCH_TOLERANCE:
                raise RuntimeError(
                    f'First/second-pass feature mismatch: {difference} > {FEATURE_MATCH_TOLERANCE}'
                )
            gradient = feature_gradients[case_position, chunk_position].unsqueeze(0)
            surrogate = (recomputed * gradient).sum()
            surrogate.backward()
            synchronize()
            if not torch.isfinite(recomputed).all():
                raise RuntimeError('Non-finite second-pass feature.')
            del tensor, recomputed, surrogate, gradient, reference
        print(
            f'Batch {batch_index + 1}/{SMOKE_EFFECTIVE_BATCHES} '
            f'second-pass case {case_position + 1}/8 PASSED | {case_key}',
            flush=True,
        )

    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM).item())
    if not math.isfinite(gradient_norm):
        raise RuntimeError('Non-finite global gradient norm.')

    conv_before = model.encoder.conv1.weight.detach().clone()
    head_before = model.aggregator.classifier_weight.detach().clone()
    attention_before = model.aggregator.attention_w.weight.detach().clone()
    synchronize()
    optimizer.step()
    synchronize()

    conv_change = float((model.encoder.conv1.weight.detach() - conv_before).abs().max().item())
    head_change = float((model.aggregator.classifier_weight.detach() - head_before).abs().max().item())
    attention_change = float((model.aggregator.attention_w.weight.detach() - attention_before).abs().max().item())
    if conv_change <= 0.0 or head_change <= 0.0 or attention_change <= 0.0:
        raise RuntimeError(
            f'Expected parameter update was absent: conv={conv_change}, head={head_change}, attention={attention_change}'
        )

    head_norms = head_gradient_norms(model)
    if batch_index == 0:
        missing = [TARGET_ORDER[i] for i, value in enumerate(head_norms) if value <= 0.0]
        if missing:
            raise RuntimeError(f'First smoke batch did not give gradient to all heads: {missing}')
        if details['bce_active_count'] != 10 or details['nnpu_active_count'] != 7:
            raise RuntimeError(f'Curated batch did not activate 10 BCE + 7 nnPU: {details}')

    total_loss_value = float(loss.detach().item())
    bce_loss_value = float(bce_loss.detach().item())
    pu_loss_value = float(pu_loss.detach().item())
    memory = mps_memory_snapshot()
    del feature_tensor, feature_gradients, first_features, labels, masks, logits, attention
    del loss, bce_loss, pu_loss
    volumes.clear()
    gc.collect()
    torch.mps.empty_cache()
    synchronize()

    return {
        'batch_index': batch_index,
        'case_keys': case_keys,
        'chunks': len(case_keys) * CHUNKS_PER_CASE,
        'loss_values': {
            'total': total_loss_value,
            'masked_bce': bce_loss_value,
            'nnpu': pu_loss_value,
            'pu_weight': float(pu_weight),
        },
        'bce_active_count': details['bce_active_count'],
        'nnpu_active_count': details['nnpu_active_count'],
        'bce_active_targets': details['bce_active_targets'],
        'nnpu_active_targets': details['nnpu_active_targets'],
        'head_gradient_norms': dict(zip(TARGET_ORDER, head_norms)),
        'head_gradient_norms_after_aggregator_backward': dict(zip(TARGET_ORDER, head_norms_before_backbone)),
        'global_preclip_gradient_norm': gradient_norm,
        'maximum_first_second_feature_difference': maximum_feature_difference,
        'encoder_conv1_max_change': conv_change,
        'classifier_max_change': head_change,
        'attention_max_change': attention_change,
        'first_pass_seconds': second_start - first_start,
        'second_pass_and_step_seconds': time.perf_counter() - second_start,
        'memory_before_cleanup': memory,
    }

# =============================================================================
# Preflight and smoke orchestration
# =============================================================================

def validate_chunk_geometry() -> dict[str, Any]:
    coverage = np.zeros(EXPECTED_VOLUME_SHAPE[0], dtype=np.int64)
    for start, end in CHUNK_RANGES:
        if start < 0 or end > EXPECTED_VOLUME_SHAPE[0] or end - start != CHUNK_DEPTH:
            raise RuntimeError(f'Invalid chunk range: {(start, end)}')
        coverage[start:end] += 1
    if np.any(coverage == 0):
        raise RuntimeError('Chunk geometry leaves uncovered slices.')
    return {
        'source_depth': EXPECTED_VOLUME_SHAPE[0],
        'chunk_depth': CHUNK_DEPTH,
        'chunk_starts': list(CHUNK_STARTS),
        'chunk_ranges_python_half_open': [list(value) for value in CHUNK_RANGES],
        'adjacent_overlap_slices': list(CHUNK_OVERLAPS),
        'minimum_adjacent_overlap': int(min(CHUNK_OVERLAPS)),
        'maximum_adjacent_overlap': int(max(CHUNK_OVERLAPS)),
        'minimum_slice_coverage': int(coverage.min()),
        'maximum_slice_coverage': int(coverage.max()),
        'uncovered_slices': int((coverage == 0).sum()),
    }



def build_preflight() -> dict[str, Any]:
    if os.environ.get(
        'PYTORCH_ENABLE_MPS_FALLBACK'
    ) == '1':
        raise RuntimeError(
            'CPU fallback is enabled. Use the supplied launcher.'
        )

    protocol_release = (
        ensure_5x16_protocol_release()
    )
    policy_lock = verify_lock(
        POLICY_LOCK,
        EXPECTED_POLICY_LOCK_SHA256,
        'Policy',
    )
    policy_pointer = verify_pointer(
        POLICY_POINTER,
        EXPECTED_POLICY_LOCK_SHA256,
        'Policy',
    )

    records = load_train_manifest()
    order = load_epoch1_order()
    supervision, split_counts = (
        load_train_supervision()
    )
    policy = load_policy()

    if (
        set(records) != set(order)
        or set(records) != set(supervision)
    ):
        raise RuntimeError(
            'Train manifest/order/supervision case sets differ.'
        )

    geometry = validate_chunk_geometry()

    if geometry[
        'chunk_ranges_python_half_open'
    ] != [
        [0, 16],
        [12, 28],
        [24, 40],
        [36, 52],
        [48, 64],
    ]:
        raise RuntimeError(
            '5×16 geometry changed.'
        )

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            'MPS is unavailable.'
        )

    if not torch.backends.mps.is_built():
        raise RuntimeError(
            'PyTorch was not built with MPS.'
        )

    device = torch.device('mps')
    pool_factory, pool_state = (
        select_pool_factory()
    )
    model = Subvolume3DMIL(
        pool_factory
    )
    shared_state, shared_metadata = (
        load_shared_aggregator_state()
    )
    model.aggregator.load_state_dict(
        shared_state,
        strict=True,
    )

    aggregator_digest = (
        tensor_state_digest(
            {
                key: value.detach().cpu()
                for key, value
                in model.aggregator.state_dict().items()
            }
        )
    )

    if aggregator_digest != (
        shared_metadata['state_sha256']
    ):
        raise RuntimeError(
            'Shared aggregator initialization mismatch.'
        )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    trainable_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    del model
    gc.collect()

    summary = {
        'version': VERSION,
        'status': (
            'PASSED_AWAITING_5X16_PRODUCTION_PATH_'
            'MPS_STABILITY_SMOKE'
        ),
        'created_utc': utc_now(),
        'torch_version': torch.__version__,
        'device': str(device),
        'pooling': pool_state,
        'protocol_release': protocol_release,
        'policy_lock': policy_lock,
        'policy_pointer_status': (
            policy_pointer.get('status')
        ),
        'production_path_source': str(
            Path(__file__).resolve()
        ),
        'production_path_source_sha256': (
            sha256_file(
                Path(__file__).resolve()
            )
        ),
        'shared_aggregator': shared_metadata,
        'train_cases': len(records),
        'validation_cases_loaded': 0,
        'test_cases_counted_from_raw_split_token': (
            split_counts['test']
        ),
        'test_case_json_parsed': False,
        'test_labels_read': False,
        'report_text_read': False,
        'old_4x24_checkpoint_read': False,
        'old_4x24_run_read': False,
        'volume_arrays_loaded': False,
        'active_outputs': 17,
        'masked_bce_targets': (
            policy['counts']['masked_bce']
        ),
        'nnpu_targets': (
            policy['counts']['nnpu']
        ),
        'disabled_targets': 0,
        'effective_batch_cases': (
            EFFECTIVE_BATCH_CASES
        ),
        'smoke_effective_batches': (
            SMOKE_EFFECTIVE_BATCHES
        ),
        'smoke_cases': SMOKE_CASES,
        'geometry': geometry,
        'stress_pu_weight': (
            STABILITY_PU_WEIGHT
        ),
        'production_lr_schedule_steps': (
            SMOKE_EFFECTIVE_BATCHES
        ),
        'architecture': {
            'encoder': (
                'MedicalNet-compatible 3D ResNet-18 shortcut-A'
            ),
            'shared_encoder': True,
            'scan_aggregator': (
                'label-wise gated attention'
            ),
            'feature_dimension': FEATURE_DIM,
            'attention_dimension': ATTENTION_DIM,
            'parameter_count': parameter_count,
            'trainable_parameter_count': (
                trainable_count
            ),
        },
        'execution': {
            'single_continuous_python_process': True,
            'process_isolation_per_batch': False,
            'exact_shared_update_function': (
                'exact_effective_update'
            ),
            'future_production_trainer_must_import_this_locked_source': True,
            'all_model_parameters_on_mps': True,
            'attention_loss_backward_optimizer_on_mps': True,
            'cpu_fallback_allowed': False,
            'memory_strategy': (
                'exact two-stage feature-gradient '
                'recomputation per chunk'
            ),
        },
    }
    atomic_write_json(
        PREFLIGHT_SUMMARY,
        summary,
    )
    return summary




def run_smoke() -> dict[str, Any]:
    preflight = build_preflight()
    records = load_train_manifest()
    order = load_epoch1_order()
    supervision, _ = (
        load_train_supervision()
    )
    policy = load_policy()

    full_coverage = (
        select_full_coverage_batch(
            order,
            supervision,
        )
    )
    selected = set(full_coverage)
    remaining = [
        key
        for key in order
        if key not in selected
    ]
    smoke_keys = (
        full_coverage
        + remaining[
            :SMOKE_CASES
            - EFFECTIVE_BATCH_CASES
        ]
    )

    if (
        len(smoke_keys) != SMOKE_CASES
        or len(set(smoke_keys)) != SMOKE_CASES
    ):
        raise RuntimeError(
            'Smoke selection is not 128 unique Train cases.'
        )

    batches = [
        smoke_keys[
            index:index
            + EFFECTIVE_BATCH_CASES
        ]
        for index in range(
            0,
            len(smoke_keys),
            EFFECTIVE_BATCH_CASES,
        )
    ]

    if len(batches) != SMOKE_EFFECTIVE_BATCHES:
        raise RuntimeError(
            'Smoke effective-batch count changed.'
        )

    pool_factory, pool_state = (
        select_pool_factory()
    )
    device = torch.device('mps')
    torch.manual_seed(RANDOM_SEED)
    model = Subvolume3DMIL(
        pool_factory
    )
    shared_state, shared_metadata = (
        load_shared_aggregator_state()
    )
    model.aggregator.load_state_dict(
        shared_state,
        strict=True,
    )
    model = model.to(device)
    model.freeze_batchnorm_statistics()

    for name, parameter in (
        model.named_parameters()
    ):
        if parameter.device.type != 'mps':
            raise RuntimeError(
                f'Parameter is not on MPS: '
                f'{name} -> {parameter.device}'
            )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    results: list[dict[str, Any]] = []
    smoke_start = time.perf_counter()

    for batch_index, case_keys in enumerate(
        batches
    ):
        # Same first-epoch linear warm-up used by Production.
        learning_rate = (
            LEARNING_RATE
            * (batch_index + 1)
            / PRODUCTION_OPTIMIZER_STEPS_PER_EPOCH
        )
        for group in optimizer.param_groups:
            group['lr'] = learning_rate

        result = exact_effective_update(
            model=model,
            optimizer=optimizer,
            case_keys=case_keys,
            case_records=records,
            supervision=supervision,
            policy=policy,
            device=device,
            batch_index=batch_index,
            pu_weight=STABILITY_PU_WEIGHT,
        )
        result['learning_rate'] = (
            learning_rate
        )
        result['logical_global_step'] = (
            batch_index + 1
        )
        results.append(result)

        print(
            f'EFFECTIVE BATCH '
            f'{batch_index + 1}/'
            f'{SMOKE_EFFECTIVE_BATCHES} PASSED | '
            f'BCE={result["bce_active_count"]} '
            f'nnPU={result["nnpu_active_count"]} '
            f'feature_diff='
            f'{result["maximum_first_second_feature_difference"]:.8f} '
            f'grad='
            f'{result["global_preclip_gradient_norm"]:.6f} '
            f'lr={learning_rate:.10f}',
            flush=True,
        )

    final_memory = mps_memory_snapshot()
    summary = {
        'version': VERSION,
        'status': (
            'COMPUTATION_COMPLETED_AWAITING_FULL_LOG_VALIDATION'
        ),
        'created_utc': utc_now(),
        'torch_version': torch.__version__,
        'device': 'mps',
        'pooling': pool_state,
        'protocol_lock_sha256': (
            preflight[
                'protocol_release'
            ][
                'lock_sha256'
            ]
        ),
        'production_path_source_sha256': (
            preflight[
                'production_path_source_sha256'
            ]
        ),
        'shared_aggregator_state_sha256': (
            shared_metadata[
                'state_sha256'
            ]
        ),
        'preflight_status': (
            preflight['status']
        ),
        'effective_batches_completed': (
            len(results)
        ),
        'real_train_cases_completed': (
            len(smoke_keys)
        ),
        'real_3d_chunks_forwarded_first_pass': (
            len(smoke_keys)
            * CHUNKS_PER_CASE
        ),
        'real_3d_chunks_backwarded_second_pass': (
            len(smoke_keys)
            * CHUNKS_PER_CASE
        ),
        'optimizer_steps': len(results),
        'all_17_heads_gradient_verified_in_batch_1': True,
        'maximum_feature_recomputation_difference': max(
            row[
                'maximum_first_second_feature_difference'
            ]
            for row in results
        ),
        'stress_pu_weight': (
            STABILITY_PU_WEIGHT
        ),
        'production_lr_schedule_steps': (
            SMOKE_EFFECTIVE_BATCHES
        ),
        'single_continuous_python_process': True,
        'process_isolation_per_batch': False,
        'total_seconds': (
            time.perf_counter()
            - smoke_start
        ),
        'final_mps_memory': final_memory,
        'geometry': preflight['geometry'],
        'case_keys': smoke_keys,
        'batches': batches,
        'results': results,
        'test_used': False,
        'test_case_json_parsed': False,
        'test_labels_read': False,
        'report_text_read': False,
        'old_4x24_trainer_used': False,
        'old_4x24_checkpoint_used': False,
        'old_4x24_run_used': False,
        'production_training_run': False,
        'full_log_validation_completed': False,
        'metal_marker_total': None,
        'next_action': (
            'VALIDATE_COMPLETE_STDOUT_STDERR_LOG_'
            'BEFORE_ANY_PRODUCTION_TRAINER'
        ),
    }
    atomic_write_json(
        SMOKE_SUMMARY,
        summary,
    )
    return summary




def validate_complete_smoke_log(
    log_path: Path,
    smoke_exit_code: int,
) -> dict[str, Any]:
    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    text = log_path.read_text(encoding='utf-8', errors='replace')
    lowered = text.lower()
    marker_counts = {
        name: lowered.count(marker)
        for name, marker in METAL_MARKERS.items()
    }
    marker_total = int(sum(marker_counts.values()))

    summary_exists = SMOKE_SUMMARY.is_file()
    summary = read_json(SMOKE_SUMMARY) if summary_exists else {
        'version': VERSION,
        'created_utc': utc_now(),
    }

    observed = {
        'effective_batches_completed': int(summary.get('effective_batches_completed', -1)),
        'real_train_cases_completed': int(summary.get('real_train_cases_completed', -1)),
        'real_3d_chunks_forwarded_first_pass': int(summary.get('real_3d_chunks_forwarded_first_pass', -1)),
        'real_3d_chunks_backwarded_second_pass': int(summary.get('real_3d_chunks_backwarded_second_pass', -1)),
        'optimizer_steps': int(summary.get('optimizer_steps', -1)),
    }
    expected = {
        'effective_batches_completed': SMOKE_EFFECTIVE_BATCHES,
        'real_train_cases_completed': SMOKE_CASES,
        'real_3d_chunks_forwarded_first_pass': SMOKE_CASES * CHUNKS_PER_CASE,
        'real_3d_chunks_backwarded_second_pass': SMOKE_CASES * CHUNKS_PER_CASE,
        'optimizer_steps': SMOKE_EFFECTIVE_BATCHES,
    }
    counters_match = observed == expected
    provisional_ok = summary.get('status') == 'COMPUTATION_COMPLETED_AWAITING_FULL_LOG_VALIDATION'

    passed = (
        smoke_exit_code == 0
        and summary_exists
        and provisional_ok
        and counters_match
        and marker_total == 0
    )

    if marker_total:
        status = 'FAILED_METAL_MARKER_DETECTED'
    elif smoke_exit_code != 0:
        status = 'FAILED_SMOKE_PROCESS_EXIT'
    elif not summary_exists:
        status = 'FAILED_SMOKE_SUMMARY_MISSING'
    elif not provisional_ok:
        status = 'FAILED_UNEXPECTED_PROVISIONAL_STATUS'
    elif not counters_match:
        status = 'FAILED_INCOMPLETE_WORK_COUNTERS'
    else:
        status = 'PASSED_SUBVOLUME_3D_5X16_PRODUCTION_PATH_SMOKE_V1'

    log_sha = sha256_file(log_path)
    verdict = {
        'validated_utc': utc_now(),
        'status': status,
        'passed': passed,
        'smoke_process_exit_code': smoke_exit_code,
        'log_path': str(log_path),
        'log_sha256': log_sha,
        'metal_marker_counts': marker_counts,
        'metal_marker_total': marker_total,
        'summary_existed_before_validation': summary_exists,
        'provisional_status_ok': provisional_ok,
        'observed_counters': observed,
        'expected_counters': expected,
        'counters_match': counters_match,
    }

    summary['status'] = status
    summary['full_log_validation_completed'] = True
    summary['metal_marker_total'] = marker_total
    summary['metal_marker_counts'] = marker_counts
    summary['validated_log_path'] = str(log_path)
    summary['validated_log_sha256'] = log_sha
    summary['smoke_process_exit_code'] = smoke_exit_code
    summary['work_counters_match_expected'] = counters_match
    summary['next_action'] = (
        'DESIGN_5X16_PRODUCTION_ARM_A_TRAINER_AFTER_REVIEW'
        if passed else 'DO_NOT_START_PRODUCTION_TRAINING'
    )
    atomic_write_json(SMOKE_SUMMARY, summary)
    atomic_write_json(STABILITY_VERDICT, verdict)

    print('=' * 112)
    print('PHASE 4 — 5×16 PRODUCTION-PATH FULL-LOG VERDICT v1')
    print('=' * 112)
    print('Status                 :', status)
    print('Smoke exit code        :', smoke_exit_code)
    print('Metal marker total     :', marker_total)
    print('Metal marker counts    :', marker_counts)
    print('Counters match         :', counters_match)
    print('Validated log SHA256   :', log_sha)
    print('Final summary          :', SMOKE_SUMMARY)
    print('Verdict                :', STABILITY_VERDICT)
    print('=' * 112)

    if not passed:
        raise SystemExit(90)
    return verdict


def print_preflight(summary: dict[str, Any]) -> None:
    print('=' * 112)
    print('PHASE 4 — 5×16 SUBVOLUME 3D PRODUCTION-PATH PREFLIGHT v1')
    print('=' * 112)
    print('Status                 :', summary['status'])
    print('PyTorch                :', summary['torch_version'])
    print('Device                 :', summary['device'])
    print('Pooling                :', summary['pooling']['mode'])
    print('Train / Val loaded     :', summary['train_cases'], '/', summary['validation_cases_loaded'])
    print('Test JSON parsed       :', summary['test_case_json_parsed'])
    print('Targets BCE / nnPU     :', summary['masked_bce_targets'], '/', summary['nnpu_targets'])
    print('Chunks                 :', summary['geometry']['chunk_ranges_python_half_open'])
    print('Adjacent overlaps      :', summary['geometry']['adjacent_overlap_slices'])
    print('CPU fallback allowed   :', summary['execution']['cpu_fallback_allowed'])
    print('Smoke cases / batches  :', summary['smoke_cases'], '/', summary['smoke_effective_batches'])
    print('Protocol lock SHA256   :', summary['protocol_release']['lock_sha256'])
    print('Single continuous proc.:', summary['execution']['single_continuous_python_process'])
    print('Output                 :', PREFLIGHT_SUMMARY)
    print('=' * 112)




def print_smoke(summary: dict[str, Any]) -> None:
    print('=' * 112)
    print('PHASE 4 — 5×16 SUBVOLUME 3D PRODUCTION-PATH SMOKE v1')
    print('=' * 112)
    print('Status                 :', summary['status'])
    print('Final verdict          : pending complete-log scan')
    print('Effective batches      :', summary['effective_batches_completed'])
    print('Real Train cases       :', summary['real_train_cases_completed'])
    print('First-pass chunks      :', summary['real_3d_chunks_forwarded_first_pass'])
    print('Backward chunks        :', summary['real_3d_chunks_backwarded_second_pass'])
    print('Optimizer steps        :', summary['optimizer_steps'])
    print('All 17 head gradients  :', summary['all_17_heads_gradient_verified_in_batch_1'])
    print('Max feature difference :', summary['maximum_feature_recomputation_difference'])
    print('Test used              :', summary['test_used'])
    print('Production training    :', summary['production_training_run'])
    print('Provisional summary    :', SMOKE_SUMMARY)
    print('=' * 112)




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight-only', action='store_true')
    group.add_argument('--smoke-only', action='store_true')
    group.add_argument('--validate-log', type=Path, metavar='LOG_PATH')
    parser.add_argument('--smoke-exit-code', type=int, default=0)
    return parser.parse_args()




def main() -> None:
    args = parse_args()
    if args.preflight_only:
        print_preflight(build_preflight())
    elif args.smoke_only:
        print_smoke(run_smoke())
    else:
        validate_complete_smoke_log(
            log_path=args.validate_log,
            smoke_exit_code=args.smoke_exit_code,
        )



if __name__ == '__main__':
    main()
