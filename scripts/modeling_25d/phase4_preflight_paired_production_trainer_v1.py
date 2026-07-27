#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys

import torch
import torchvision


from hrct_public.paths import phase4_root

PHASE4 = phase4_root()
E2E_ROOT = PHASE4 / '05_modeling_25d_e2e_v1'

LOADER_SCRIPT = E2E_ROOT / '04_tests' / 'phase4_smoke_hu_mask_6ch_loader_v3.py'
LOADER_SUMMARY = E2E_ROOT / '04_tests' / 'hu_mask_6ch_loader_smoke_v3' / 'smoke_summary.json'

ABLATION_ROOT = E2E_ROOT / '04_tests' / 'paired_hu_vs_humask_ablation_preflight_v1'
ABLATION_SCRIPT = E2E_ROOT / '04_tests' / 'phase4_preflight_paired_hu_vs_humask_ablation_v1.py'
ABLATION_PLAN = ABLATION_ROOT / 'paired_ablation_plan_v1.json'
ABLATION_CASE_SCHEDULE = ABLATION_ROOT / 'paired_case_schedule_v1.csv'
ABLATION_WINDOW_SCHEDULE = ABLATION_ROOT / 'paired_window_schedule_v1.csv'
ABLATION_VALIDATION = ABLATION_ROOT / 'paired_ablation_preflight_validation_v1.json'

PAIRED_SMOKE_SCRIPT = E2E_ROOT / '04_tests' / 'phase4_smoke_paired_hu_vs_humask_training_v1.py'
PAIRED_SMOKE_SUMMARY = E2E_ROOT / '04_tests' / 'paired_hu_vs_humask_training_smoke_v1' / 'paired_training_smoke_summary_v1.json'

OUTPUT_ROOT = E2E_ROOT / '04_tests' / 'paired_production_trainer_preflight_v1'
PROTOCOL_PATH = OUTPUT_ROOT / 'paired_production_training_protocol_v1.json'
TARGET_POLICY_PATH = OUTPUT_ROOT / 'derived_training_target_policy_v1.csv'
CASE_ORDER_PATH = OUTPUT_ROOT / 'paired_epoch_case_order_v1.csv'
EPOCH_WINDOWS_PATH = OUTPUT_ROOT / 'paired_epoch_window_schedule_v1.csv'
VALIDATION_PATH = OUTPUT_ROOT / 'paired_production_trainer_preflight_validation_v1.json'
CHECKSUMS_PATH = OUTPUT_ROOT / 'paired_production_trainer_preflight_sha256_v1.csv'
SCRIPT_COPY_ROOT = OUTPUT_ROOT / 'scripts'

RUN_ROOT = E2E_ROOT / '06_runs' / 'paired_hu_vs_humask_ablation_v1'
VERSION = 'phase4_paired_production_trainer_preflight_v1'

EXPECTED_HASHES = {
    'loader': '6cf392e45e35acf0d57f6cc2f9a40bd42af8084b8ad4d9d89770850f0cedf27b',
    'ablation': '1b8be0bfbd11d261e0130c4c2de133f42ce664f82f2aa5f855e3b808ac540b76',
    'paired_smoke': 'fe5a055a9091538ffb44ecb2b1432b2f9237f1410be2700a5c714c73a8e08429',
}

PAIRING_SEED = 42017
EXPECTED_CASE_COUNTS = {'train': 1393, 'val': 298, 'test': 301}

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

PRIMARY_TARGETS = ['ground_glass_opacity', 'reticulation_or_fibrosis']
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
]
DISABLED_TARGETS = ['mosaic_attenuation']

EXPECTED_PRIMARY_COUNTS = {
    'ground_glass_opacity': {
        'train_positive': 716,
        'train_negative': 542,
        'val_positive': 147,
        'val_negative': 114,
    },
    'reticulation_or_fibrosis': {
        'train_positive': 800,
        'train_negative': 543,
        'val_positive': 171,
        'val_negative': 114,
    },
}

REQUESTED_WINDOWS = 32
TRAIN_WINDOWS_PER_CASE_PER_EPOCH = 8
MAX_EPOCHS = 12
MIN_EPOCHS_BEFORE_EARLY_STOP = 4
EARLY_STOPPING_PATIENCE = 4
EARLY_STOPPING_MIN_DELTA = 1e-4

CASE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_CASES = 8
BACKBONE_LEARNING_RATE = 1e-5
MIL_HEAD_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 5.0
DATALOADER_WORKERS = 0
MIXED_PRECISION = False
BACKBONE_GRADIENT_CHECKPOINTING = True

PU_WEIGHT_SCHEDULE = {
    1: 0.00,
    2: 0.00,
    3: 0.05,
    4: 0.10,
    5: 0.15,
    6: 0.20,
    7: 0.25,
}

PROMOTION_MIN_PRIMARY_MEAN_DELTA = 0.005
PROMOTION_MAX_SINGLE_PRIMARY_DROP = 0.01
MIN_FREE_DISK_GIB = 20.0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as file_object:
        for chunk in iter(lambda: file_object.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise RuntimeError(f'JSON is not an object: {path}')
    return value


def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as file_object:
        return list(csv.DictReader(file_object))


def atomic_write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    os.replace(temporary, path)


def atomic_write_csv(path: Path, rows):
    if not rows:
        raise RuntimeError(f'Cannot write empty CSV: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    with temporary.open('w', encoding='utf-8-sig', newline='') as file_object:
        writer = csv.DictWriter(file_object, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location('phase4_loader_for_prod_preflight', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import module: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_dependencies():
    actual_hashes = {
        'loader': sha256_file(LOADER_SCRIPT),
        'ablation': sha256_file(ABLATION_SCRIPT),
        'paired_smoke': sha256_file(PAIRED_SMOKE_SCRIPT),
    }
    for key, expected in EXPECTED_HASHES.items():
        if actual_hashes[key] != expected:
            raise RuntimeError(f'{key} script hash changed.')

    loader_summary = read_json(LOADER_SUMMARY)
    if loader_summary.get('status') != 'PASSED':
        raise RuntimeError('Loader smoke is not PASSED.')

    ablation_validation = read_json(ABLATION_VALIDATION)
    if ablation_validation.get('status') != 'PASSED' or ablation_validation.get('issues'):
        raise RuntimeError('Ablation preflight is not cleanly PASSED.')

    paired_summary = read_json(PAIRED_SMOKE_SUMMARY)
    if paired_summary.get('status') != 'PASSED' or paired_summary.get('issues'):
        raise RuntimeError('Paired training smoke is not cleanly PASSED.')
    if paired_summary.get('test_used') is not False:
        raise RuntimeError('Paired training smoke used test data.')
    if paired_summary.get('report_text_used') is not False:
        raise RuntimeError('Paired training smoke used report text.')

    required_true = [
        'initial_logit_equivalence',
        'initial_attention_equivalence',
        'shared_gradient_equivalence',
        'shared_update_equivalence',
        'mask_channel_gradient_nonzero',
        'mask_channel_weight_update_nonzero',
        'disabled_hu_head_unchanged',
        'disabled_mask_head_unchanged',
        'all_16_active_heads_receive_policy_gradient',
        'disabled_policy_head_gradient_zero',
    ]
    checks = paired_summary.get('checks', {})
    for key in required_true:
        if checks.get(key) is not True:
            raise RuntimeError(f'Paired smoke check is not true: {key}')

    plan = read_json(ABLATION_PLAN)
    if plan.get('status') != 'PASSED_AWAITING_PAIRED_TRAINING_SMOKE':
        raise RuntimeError(f'Unexpected ablation plan status: {plan.get("status")}')
    schedule = plan.get('schedule', {})
    if sha256_file(ABLATION_CASE_SCHEDULE) != schedule.get('case_schedule_sha256'):
        raise RuntimeError('Paired case schedule checksum mismatch.')
    if sha256_file(ABLATION_WINDOW_SCHEDULE) != schedule.get('window_schedule_sha256'):
        raise RuntimeError('Paired window schedule checksum mismatch.')

    return {
        'loader_script_sha256': actual_hashes['loader'],
        'ablation_preflight_script_sha256': actual_hashes['ablation'],
        'paired_smoke_script_sha256': actual_hashes['paired_smoke'],
        'loader_summary_sha256': sha256_file(LOADER_SUMMARY),
        'ablation_plan_sha256': sha256_file(ABLATION_PLAN),
        'ablation_case_schedule_sha256': sha256_file(ABLATION_CASE_SCHEDULE),
        'ablation_window_schedule_sha256': sha256_file(ABLATION_WINDOW_SCHEDULE),
        'ablation_validation_sha256': sha256_file(ABLATION_VALIDATION),
        'paired_smoke_summary_sha256': sha256_file(PAIRED_SMOKE_SUMMARY),
    }


def validate_target_partition():
    policy_targets = MASKED_BCE_TARGETS + NNPU_TARGETS + DISABLED_TARGETS
    if len(policy_targets) != len(set(policy_targets)):
        raise RuntimeError('Target policy contains duplicates.')
    if set(policy_targets) != set(TARGET_ORDER):
        raise RuntimeError('Target policy does not cover all 17 targets.')
    if not set(PRIMARY_TARGETS).issubset(set(MASKED_BCE_TARGETS)):
        raise RuntimeError('Primary targets are not both masked-BCE targets.')


def derive_target_policy(module, case_records):
    split_samples = {'train': [], 'val': []}
    for entry in case_records.values():
        split = entry['split']
        if split in split_samples:
            labels, masks, _ = module.resolve_supervision(entry['record'])
            split_samples[split].append((labels, masks))

    if len(split_samples['train']) != 1393 or len(split_samples['val']) != 298:
        raise RuntimeError('Unexpected train/validation record count.')

    rows = []
    for target_index, target in enumerate(TARGET_ORDER):
        counts = {}
        for split in ['train', 'val']:
            positive = negative = unlabeled = 0
            for labels, masks in split_samples[split]:
                if int(masks[target_index]) == 1:
                    if int(labels[target_index]) == 1:
                        positive += 1
                    else:
                        negative += 1
                else:
                    unlabeled += 1
            counts[split] = {
                'positive': positive,
                'negative': negative,
                'unlabeled': unlabeled,
            }

        train_positive = counts['train']['positive']
        train_negative = counts['train']['negative']

        if target in MASKED_BCE_TARGETS:
            if train_positive <= 0 or train_negative <= 0:
                raise RuntimeError(f'Invalid masked-BCE support for {target}.')
            loss_mode = 'masked_bce'
            pos_weight = min(10.0, max(1.0, train_negative / train_positive))
            pu_prior = ''
            direct_gradient = 1
        elif target in NNPU_TARGETS:
            if train_positive <= 0:
                raise RuntimeError(f'Invalid nnPU positive support for {target}.')
            loss_mode = 'nnpu'
            pos_weight = ''
            pu_prior = (train_positive + 1.0) / (1393 + 2.0)
            direct_gradient = 1
        else:
            loss_mode = 'disabled_low_support'
            pos_weight = ''
            pu_prior = ''
            direct_gradient = 0

        role = 'primary' if target in PRIMARY_TARGETS else (
            'exploratory_disabled' if target in DISABLED_TARGETS else 'secondary'
        )

        rows.append({
            'target_index': target_index,
            'target': target,
            'role': role,
            'loss_mode': loss_mode,
            'direct_gradient_enabled': direct_gradient,
            'train_positive': train_positive,
            'train_negative': train_negative,
            'train_unlabeled': counts['train']['unlabeled'],
            'val_positive': counts['val']['positive'],
            'val_negative': counts['val']['negative'],
            'val_unlabeled': counts['val']['unlabeled'],
            'positive_class_weight': '' if pos_weight == '' else f'{pos_weight:.10f}',
            'pu_class_prior': '' if pu_prior == '' else f'{pu_prior:.10f}',
            'pu_prior_method': '' if pu_prior == '' else 'beta_1_1_smoothed_observed_positive_prevalence',
        })

    by_target = {row['target']: row for row in rows}
    for target, expected in EXPECTED_PRIMARY_COUNTS.items():
        for key, expected_value in expected.items():
            actual = int(by_target[target][key])
            if actual != expected_value:
                raise RuntimeError(
                    f'Primary count changed for {target}/{key}: {actual} != {expected_value}'
                )

    if int(by_target['mosaic_attenuation']['train_positive']) != 2:
        raise RuntimeError('mosaic_attenuation train-positive count changed.')

    return rows


def group_locked_windows(rows):
    grouped = {}
    for row in rows:
        split = row['split']
        if split not in {'train', 'val'}:
            raise RuntimeError(f'Unexpected split in locked schedule: {split}')
        key = (split, row['case_key'])
        grouped.setdefault(key, []).append({
            'window_order': int(row['window_order']),
            'triplet_index': int(row['triplet_index']),
            'previous_slice_index': int(row['previous_slice_index']),
            'center_slice_index': int(row['center_slice_index']),
            'next_slice_index': int(row['next_slice_index']),
        })

    for key, group in grouped.items():
        group.sort(key=lambda item: item['window_order'])
        if [item['window_order'] for item in group] != list(range(len(group))):
            raise RuntimeError(f'Non-contiguous window order for {key}.')
        triplets = [item['triplet_index'] for item in group]
        if len(triplets) != len(set(triplets)):
            raise RuntimeError(f'Duplicate triplet for {key}.')
    return grouped


def build_epoch_schedules(grouped):
    train_cases = sorted(case for split, case in grouped if split == 'train')
    val_cases = sorted(case for split, case in grouped if split == 'val')
    if len(train_cases) != 1393 or len(val_cases) != 298:
        raise RuntimeError('Unexpected case counts in locked schedule.')

    case_order_rows = []
    window_rows = []
    unique_coverage = {case: set() for case in train_cases}

    for epoch in range(1, MAX_EPOCHS + 1):
        ordered = list(train_cases)
        random.Random(PAIRING_SEED + epoch).shuffle(ordered)
        order_hash = hashlib.sha256('\n'.join(ordered).encode('utf-8')).hexdigest()
        for order_index, case_key in enumerate(ordered):
            case_order_rows.append({
                'epoch': epoch,
                'order_index': order_index,
                'case_key': case_key,
                'shared_by_arms': 1,
                'case_order_sha256': order_hash,
            })

        for case_key in train_cases:
            group = grouped[('train', case_key)]
            available = len(group)
            selected_count = min(TRAIN_WINDOWS_PER_CASE_PER_EPOCH, available)
            start = ((epoch - 1) * TRAIN_WINDOWS_PER_CASE_PER_EPOCH) % available
            positions = [(start + offset) % available for offset in range(selected_count)]
            if len(positions) != len(set(positions)):
                raise RuntimeError(f'Duplicate cyclic window for {case_key}/epoch {epoch}.')
            for epoch_window_order, position in enumerate(positions):
                item = group[position]
                unique_coverage[case_key].add(item['triplet_index'])
                window_rows.append({
                    'epoch': epoch,
                    'split': 'train',
                    'case_key': case_key,
                    'epoch_window_order': epoch_window_order,
                    'source_window_order': item['window_order'],
                    'triplet_index': item['triplet_index'],
                    'previous_slice_index': item['previous_slice_index'],
                    'center_slice_index': item['center_slice_index'],
                    'next_slice_index': item['next_slice_index'],
                    'hu_only_arm': 1,
                    'hu_plus_mask_arm': 1,
                })

    validation_windows = 0
    for case_key in val_cases:
        for item in grouped[('val', case_key)]:
            window_rows.append({
                'epoch': 0,
                'split': 'val',
                'case_key': case_key,
                'epoch_window_order': item['window_order'],
                'source_window_order': item['window_order'],
                'triplet_index': item['triplet_index'],
                'previous_slice_index': item['previous_slice_index'],
                'center_slice_index': item['center_slice_index'],
                'next_slice_index': item['next_slice_index'],
                'hu_only_arm': 1,
                'hu_plus_mask_arm': 1,
            })
            validation_windows += 1

    train_windows_per_epoch = 1393 * TRAIN_WINDOWS_PER_CASE_PER_EPOCH
    expected_train_rows = train_windows_per_epoch * MAX_EPOCHS
    actual_train_rows = sum(1 for row in window_rows if row['split'] == 'train')
    if actual_train_rows != expected_train_rows:
        raise RuntimeError('Unexpected total train-window rows.')
    if validation_windows != 9436:
        raise RuntimeError(f'Validation-window count changed: {validation_windows}')

    stats = {
        'train_cases': len(train_cases),
        'validation_cases': len(val_cases),
        'max_epochs': MAX_EPOCHS,
        'train_windows_per_case_per_epoch': TRAIN_WINDOWS_PER_CASE_PER_EPOCH,
        'train_windows_per_epoch': train_windows_per_epoch,
        'total_train_window_rows': expected_train_rows,
        'validation_window_rows': validation_windows,
        'minimum_unique_train_windows_covered_per_case_across_planned_epochs': min(
            len(values) for values in unique_coverage.values()
        ),
        'maximum_unique_train_windows_covered_per_case_across_planned_epochs': max(
            len(values) for values in unique_coverage.values()
        ),
        'case_order_rows': len(case_order_rows),
        'combined_window_schedule_rows': len(window_rows),
        'test_cases': 0,
    }
    return case_order_rows, window_rows, stats


def pu_weight(epoch):
    if epoch in PU_WEIGHT_SCHEDULE:
        return PU_WEIGHT_SCHEDULE[epoch]
    return PU_WEIGHT_SCHEDULE[max(PU_WEIGHT_SCHEDULE)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    if OUTPUT_ROOT.exists():
        if not args.overwrite:
            raise RuntimeError(
                f'Preflight output already exists. Review it before --overwrite: {OUTPUT_ROOT}'
            )
        shutil.rmtree(OUTPUT_ROOT)

    if RUN_ROOT.exists():
        raise RuntimeError(f'Planned production run root already exists: {RUN_ROOT}')

    validate_target_partition()
    dependency_hashes = verify_dependencies()
    module = load_module(LOADER_SCRIPT)
    case_records = module.load_case_records()
    _, triplet_counts = module.load_triplet_groups()
    mask_rows = module.load_mask_rows()

    if len(case_records) != 1992:
        raise RuntimeError('Canonical case count changed.')
    if len(mask_rows) != 1691:
        raise RuntimeError('Development mask-cache count changed.')
    if any(split == 'test' for split, _ in mask_rows):
        raise RuntimeError('Test masks entered development cache.')

    target_policy_rows = derive_target_policy(module, case_records)
    grouped = group_locked_windows(read_csv(ABLATION_WINDOW_SCHEDULE))
    case_order_rows, epoch_window_rows, schedule_stats = build_epoch_schedules(grouped)

    free_disk_gib = shutil.disk_usage(E2E_ROOT).free / (1024 ** 3)
    if free_disk_gib < MIN_FREE_DISK_GIB:
        raise RuntimeError(f'Insufficient free disk: {free_disk_gib:.3f} GiB')
    if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        raise RuntimeError('MPS is not available.')

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    SCRIPT_COPY_ROOT.mkdir(parents=True, exist_ok=True)
    copied_script = SCRIPT_COPY_ROOT / Path(__file__).name
    shutil.copy2(Path(__file__), copied_script)

    atomic_write_csv(TARGET_POLICY_PATH, target_policy_rows)
    atomic_write_csv(CASE_ORDER_PATH, case_order_rows)
    atomic_write_csv(EPOCH_WINDOWS_PATH, epoch_window_rows)

    target_policy_hash = sha256_file(TARGET_POLICY_PATH)
    case_order_hash = sha256_file(CASE_ORDER_PATH)
    epoch_windows_hash = sha256_file(EPOCH_WINDOWS_PATH)
    optimizer_steps = math.ceil(1393 / GRADIENT_ACCUMULATION_CASES)

    protocol = {
        'version': VERSION,
        'generated_utc': utc_now(),
        'status': 'PASSED_AWAITING_PRODUCTION_TRAINER_BUILD',
        'purpose': 'Sequential paired end-to-end validation ablation of HU-only versus HU plus auxiliary R231 2D-r5 masks.',
        'arms': {
            'A_hu_only': {
                'input_channels': 3,
                'run_directory': str(RUN_ROOT / 'arm_A_hu_only'),
            },
            'B_hu_plus_mask': {
                'input_channels': 6,
                'run_directory': str(RUN_ROOT / 'arm_B_hu_plus_mask'),
                'initial_mask_channel_weights': 'zeros',
            },
        },
        'execution_mode': 'sequential_arms_to_avoid_simultaneous_mps_memory_pressure',
        'shared_initialization': {
            'path': str(RUN_ROOT / 'shared_initialization' / 'paired_initial_state.pt'),
            'policy': 'One shared ImageNet EfficientNet-B3 plus Attention-MIL/head state. Arm B copies HU weights exactly and appends three zero mask channels.',
        },
        'data': {
            'train_cases': 1393,
            'validation_cases': 298,
            'test_cases': 0,
            'requested_windows': REQUESTED_WINDOWS,
            'train_windows_per_case_per_epoch': TRAIN_WINDOWS_PER_CASE_PER_EPOCH,
            'train_window_sampling': 'deterministic_cyclic_rotation_over_locked_schedule',
            'validation_windows': 'all_locked_windows_up_to_32',
            'augmentation': 'disabled_for_controlled_segmentation_ablation',
        },
        'optimization': {
            'optimizer': 'AdamW',
            'case_batch_size': CASE_BATCH_SIZE,
            'gradient_accumulation_cases': GRADIENT_ACCUMULATION_CASES,
            'effective_cases_per_update': CASE_BATCH_SIZE * GRADIENT_ACCUMULATION_CASES,
            'optimizer_steps_per_epoch': optimizer_steps,
            'backbone_learning_rate': BACKBONE_LEARNING_RATE,
            'mil_head_learning_rate': MIL_HEAD_LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'gradient_clip_norm': GRADIENT_CLIP_NORM,
            'scheduler': {
                'name': 'ReduceLROnPlateau',
                'factor': 0.5,
                'patience': 2,
                'minimum_learning_rate': 1e-7,
            },
            'mixed_precision': MIXED_PRECISION,
            'backbone_gradient_checkpointing': BACKBONE_GRADIENT_CHECKPOINTING,
            'dataloader_workers': DATALOADER_WORKERS,
        },
        'epochs': {
            'maximum': MAX_EPOCHS,
            'minimum_before_early_stop': MIN_EPOCHS_BEFORE_EARLY_STOP,
            'early_stopping_patience': EARLY_STOPPING_PATIENCE,
            'early_stopping_min_delta': EARLY_STOPPING_MIN_DELTA,
            'pu_weight_schedule': [
                {'epoch': epoch, 'pu_loss_weight': pu_weight(epoch)}
                for epoch in range(1, MAX_EPOCHS + 1)
            ],
        },
        'loss_policy': {
            'target_policy_path': str(TARGET_POLICY_PATH),
            'target_policy_sha256': target_policy_hash,
            'masked_bce_targets': MASKED_BCE_TARGETS,
            'nnpu_targets': NNPU_TARGETS,
            'disabled_targets': DISABLED_TARGETS,
            'not_mentioned_used_as_confirmed_negative_for_nnpu': False,
        },
        'validation_and_selection': {
            'primary_targets': PRIMARY_TARGETS,
            'checkpoint_metric': 'mean_validation_balanced_accuracy_of_two_primary_targets',
            'threshold_selection': 'validation_only_Youden_J_per_primary_target_per_epoch',
            'test_used_for_selection': False,
        },
        'promotion_rule': {
            'minimum_primary_mean_delta': PROMOTION_MIN_PRIMARY_MEAN_DELTA,
            'maximum_allowed_drop_for_each_primary_target': PROMOTION_MAX_SINGLE_PRIMARY_DROP,
        },
        'resume_and_outputs': {
            'shared_run_root': str(RUN_ROOT),
            'arm_A_last_checkpoint': str(RUN_ROOT / 'arm_A_hu_only' / 'checkpoints' / 'last_checkpoint.pt'),
            'arm_A_best_checkpoint': str(RUN_ROOT / 'arm_A_hu_only' / 'checkpoints' / 'best_checkpoint.pt'),
            'arm_B_last_checkpoint': str(RUN_ROOT / 'arm_B_hu_plus_mask' / 'checkpoints' / 'last_checkpoint.pt'),
            'arm_B_best_checkpoint': str(RUN_ROOT / 'arm_B_hu_plus_mask' / 'checkpoints' / 'best_checkpoint.pt'),
            'comparison_decision': str(RUN_ROOT / 'comparison' / 'mask_promotion_decision.json'),
        },
        'paired_schedules': {
            'epoch_case_order_path': str(CASE_ORDER_PATH),
            'epoch_case_order_sha256': case_order_hash,
            'epoch_window_schedule_path': str(EPOCH_WINDOWS_PATH),
            'epoch_window_schedule_sha256': epoch_windows_hash,
            'shared_by_arms': True,
            'pairing_seed': PAIRING_SEED,
            'statistics': schedule_stats,
        },
        'environment': {
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'torchvision': torchvision.__version__,
            'mps_available': True,
            'free_disk_gib': free_disk_gib,
        },
        'official_triplet_counts': triplet_counts,
        'dependency_hashes': dependency_hashes,
        'test_used': False,
        'report_text_used': False,
    }
    atomic_write_json(PROTOCOL_PATH, protocol)

    checks = {
        'dependency_validation': True,
        'loader_smoke_passed': True,
        'paired_training_smoke_passed': True,
        'target_count': len(target_policy_rows),
        'masked_bce_targets': len(MASKED_BCE_TARGETS),
        'nnpu_targets': len(NNPU_TARGETS),
        'disabled_targets': len(DISABLED_TARGETS),
        'train_cases': schedule_stats['train_cases'],
        'validation_cases': schedule_stats['validation_cases'],
        'test_cases': 0,
        'train_windows_per_epoch': schedule_stats['train_windows_per_epoch'],
        'validation_windows': schedule_stats['validation_window_rows'],
        'case_order_rows': schedule_stats['case_order_rows'],
        'epoch_window_schedule_rows': schedule_stats['combined_window_schedule_rows'],
        'shared_schedule_hashes_written': True,
        'mps_available': True,
        'free_disk_gib': free_disk_gib,
        'run_root_absent': not RUN_ROOT.exists(),
        'test_used': False,
        'report_text_used': False,
    }

    issues = []
    expected = {
        'target_count': 17,
        'masked_bce_targets': 10,
        'nnpu_targets': 6,
        'disabled_targets': 1,
        'train_cases': 1393,
        'validation_cases': 298,
        'test_cases': 0,
        'train_windows_per_epoch': 1393 * TRAIN_WINDOWS_PER_CASE_PER_EPOCH,
        'validation_windows': 9436,
        'case_order_rows': 1393 * MAX_EPOCHS,
    }
    for key, expected_value in expected.items():
        if checks.get(key) != expected_value:
            issues.append(f'{key}:{checks.get(key)}!={expected_value}')

    validation = {
        'version': VERSION,
        'generated_utc': utc_now(),
        'status': 'PASSED' if not issues else 'FAILED',
        'issues': issues,
        'checks': checks,
        'schedule_statistics': schedule_stats,
        'next_status': 'AWAITING_PRODUCTION_TRAINER_BUILD' if not issues else 'BLOCKED',
    }
    atomic_write_json(VALIDATION_PATH, validation)
    if issues:
        raise RuntimeError('Production-trainer preflight failed: ' + ' | '.join(issues))

    checksum_rows = []
    for artifact in [
        PROTOCOL_PATH,
        TARGET_POLICY_PATH,
        CASE_ORDER_PATH,
        EPOCH_WINDOWS_PATH,
        VALIDATION_PATH,
        copied_script,
    ]:
        checksum_rows.append({
            'artifact': artifact.name,
            'absolute_path': str(artifact),
            'sha256': sha256_file(artifact),
            'size_bytes': artifact.stat().st_size,
        })
    atomic_write_csv(CHECKSUMS_PATH, checksum_rows)

    print()
    print('=' * 122)
    print(' Phase 4 Paired End-to-End Production Trainer Preflight v1')
    print('=' * 122)
    print(f"Validation status             : {validation['status']}")
    print('Train / Validation / Test     : 1393 / 298 / 0')
    print('Arms                          : HU-only 3ch / HU+Mask 6ch')
    print('Execution                     : sequential arms, shared initialization')
    print(f'Train windows/case/epoch      : {TRAIN_WINDOWS_PER_CASE_PER_EPOCH}')
    print(f"Train windows per epoch       : {schedule_stats['train_windows_per_epoch']}")
    print(f"Validation windows per epoch  : {schedule_stats['validation_window_rows']}")
    print(f'Maximum epochs                : {MAX_EPOCHS}')
    print(f'Optimizer steps per epoch     : {optimizer_steps}')
    print(f'Effective cases/update        : {CASE_BATCH_SIZE * GRADIENT_ACCUMULATION_CASES}')
    print(f'Backbone / MIL learning rate  : {BACKBONE_LEARNING_RATE} / {MIL_HEAD_LEARNING_RATE}')
    print('Loss modes                    : 10 masked BCE / 6 nnPU / 1 disabled')
    print('Augmentation                  : disabled for controlled ablation')
    print(f'Gradient checkpointing        : {str(BACKBONE_GRADIENT_CHECKPOINTING).lower()}')
    print('MPS available                 : true')
    print(f'Free disk                     : {free_disk_gib:.3f} GiB')
    print(f'Shared epoch schedule hash    : {epoch_windows_hash}')
    print('Promotion rule                : delta primary >= 0.005; no primary drop > 0.01')
    print('Test used                     : false')
    print('Report text used              : false')
    print('Status                        : PASSED_AWAITING_PRODUCTION_TRAINER_BUILD')
    print(f'Protocol                      : {PROTOCOL_PATH}')
    print(f'Validation                    : {VALIDATION_PATH}')
    print('=' * 122)


if __name__ == '__main__':
    main()
