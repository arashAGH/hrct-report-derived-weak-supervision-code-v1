#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Canonical 3D MedicalNet Test Inference Preflight v1.

CPU-only preflight. It verifies the immutable canonical 3D release,
selected Epoch-18 checkpoint, 5x16 geometry, 17-target order, locked
Validation thresholds, and the fixed 301-case Test image manifest.

It performs no training, no model forward/inference, no image/NPZ loading,
no Test-label parsing, no threshold search, and no MPS operation.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile

import torch


ROOT = project_root()
PHASE4 = ROOT / 'phaze4'
MODELING_ROOT = PHASE4 / '05_modeling_17active_v2'
SUBVOLUME_ROOT = MODELING_ROOT / '09_modeling_3d_subvolume_5x16_v1'

RELEASES_ROOT = SUBVOLUME_ROOT / '07_releases'
CANONICAL_RELEASE = RELEASES_ROOT / 'medicalnet_3d_5x16_17active_v1_canonical'
CANONICAL_POINTER = RELEASES_ROOT / 'CURRENT_CANONICAL_3D_MEDICALNET_5X16_17ACTIVE.json'
CANONICAL_LOCK = CANONICAL_RELEASE / 'LOCK_MANIFEST.json'
MODEL_CARD = CANONICAL_RELEASE / 'CANONICAL_3D_MODEL_CARD.json'
BEST_CHECKPOINT = CANONICAL_RELEASE / 'model' / 'best_checkpoint.pt'
TARGET_COMPARISON = CANONICAL_RELEASE / 'comparison' / 'checkpoint_target_comparison_v1_1.csv'
LOCKED_DEPENDENCY = CANONICAL_RELEASE / 'source' / 'locked_dependency_v1.py'
FINAL_AUDIT_VERDICT = CANONICAL_RELEASE / 'audit' / 'final_3d_audit_verdict_v1_1.json'

SUPERVISION_JSONL = (
    PHASE4 / '04_training_manifest' / '25d_triplets' / 'final_v1'
    / 'phase4_25d_case_manifest_17_v1.jsonl'
)

EVALUATION_ROOT = SUBVOLUME_ROOT / '08_test_evaluation'
PREFLIGHT_ROOT = EVALUATION_ROOT / 'canonical_3d_medicalnet_test_inference_preflight_v1'
SUMMARY_PATH = PREFLIGHT_ROOT / 'preflight_summary_v1.json'
VERDICT_PATH = PREFLIGHT_ROOT / 'preflight_verdict_v1.json'
PLAN_PATH = PREFLIGHT_ROOT / 'inference_only_plan_v1.json'
TEST_CASES_PATH = PREFLIGHT_ROOT / 'test_case_manifest_inference_only_v1.csv'
THRESHOLDS_PATH = PREFLIGHT_ROOT / 'validation_thresholds_v1.csv'
PREFLIGHT_LOCK = PREFLIGHT_ROOT / 'PREFLIGHT_LOCK_MANIFEST.json'
CURRENT_PREFLIGHT_POINTER = EVALUATION_ROOT / 'CURRENT_PASSED_CANONICAL_3D_TEST_INFERENCE_PREFLIGHT.json'
FUTURE_INFERENCE_ROOT = EVALUATION_ROOT / 'medicalnet_3d_5x16_17active_test_v1'

VERSION = 'phase4_canonical_3d_medicalnet_test_inference_preflight_v1'
EXPECTED_CANONICAL_LOCK_SHA256 = '981174b50abd42b8980436478f96d5ea667c01f2a98169b84f0b9c5ab5772f23'
EXPECTED_SUPERVISION_SHA256 = 'b5fc879b2abdb85720ab33a61842e0b2db24de67e3607c258bb35314a8b65480'
EXPECTED_PROTOCOL_LOCK_SHA256 = 'fa3cf099a5715b891779050b04e70943b9b8272f6505d2b986c3dddfe11aa109'
EXPECTED_POLICY_LOCK_SHA256 = 'c043aba221024935e4a5a870ad08ce0cb93cc319c70f1c7b7487e02e15719a4d'
EXPECTED_MEDICALNET_WEIGHTS_SHA256 = '61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4'
EXPECTED_SELECTED_EPOCH = 18
EXPECTED_MEDICALNET_TENSORS = 102
EXPECTED_SPLIT_COUNTS = {'train': 1393, 'val': 298, 'test': 301}
EXPECTED_VOLUME_SHAPE = [64, 256, 256]
EXPECTED_VOLUME_DTYPE = 'int16'
EXPECTED_VOLUME_KEY = 'hu_volume'
EXPECTED_CHUNK_STARTS = [0, 12, 24, 36, 48]
EXPECTED_CHUNK_DEPTH = 16
EXPECTED_CHUNK_RANGES = [[0, 16], [12, 28], [24, 40], [36, 52], [48, 64]]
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
CHECKPOINT_TARGETS = [
    'ground_glass_opacity',
    'reticulation_or_fibrosis',
    'parenchymal_abnormality',
    'bronchiectasis',
]

SPLIT_RE = re.compile(r'"split"\s*:\s*"(train|val|test)"', re.IGNORECASE)
CASE_RE = re.compile(r'"case_key"\s*:\s*"((?:\\.|[^"\\])*)"')
PATH_PATTERNS = [
    re.compile(rf'"{name}"\s*:\s*"((?:\\.|[^"\\])*)"')
    for name in ('hu_npz_path', 'volume_path', 'npz_path')
]
FORBIDDEN_LABEL_FIELD_RE = re.compile(
    r'"(?:labels|targets|supervision|weak_labels|label_vector|mask_vector)"\s*:',
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise RuntimeError(f'JSON object expected: {path}')
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f'Cannot write empty CSV: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        with temp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def make_read_only(root: Path) -> None:
    for path in sorted(root.rglob('*'), reverse=True):
        mode = path.stat().st_mode
        if path.is_dir():
            path.chmod(mode & ~stat.S_IWGRP & ~stat.S_IWOTH)
        else:
            path.chmod(mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)


def verify_release_lock(root: Path, lock_path: Path) -> dict[str, Any]:
    if sha256_file(lock_path) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError('Canonical 3D LOCK_MANIFEST SHA256 changed.')
    lock = read_json(lock_path)
    if lock.get('status') != 'CANONICAL_3D_MEDICALNET_5X16_17ACTIVE_V1_1':
        raise RuntimeError('Canonical 3D lock status changed.')
    records = lock.get('files')
    if not isinstance(records, list) or not records:
        raise RuntimeError('Canonical 3D lock file registry is missing.')
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError('Canonical lock record is not an object.')
        rel = str(record.get('relative_path', ''))
        if not rel or rel in seen or rel.startswith('/') or '..' in Path(rel).parts:
            raise RuntimeError(f'Unsafe/duplicate canonical relative path: {rel}')
        seen.add(rel)
        path = root / rel
        if sha256_file(path) != record.get('sha256'):
            raise RuntimeError(f'Canonical release file hash mismatch: {rel}')
        if path.stat().st_size != int(record.get('bytes', -1)):
            raise RuntimeError(f'Canonical release file size mismatch: {rel}')
    return {'lock': lock, 'locked_files': len(records), 'sha256': sha256_file(lock_path)}


def literal_constants(path: Path, names: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    output: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value_node = node.value
            for target in targets:
                if isinstance(target, ast.Name) and target.id in names:
                    try:
                        output[target.id] = ast.literal_eval(value_node)
                    except Exception:
                        pass
    missing = names - set(output)
    if missing:
        raise RuntimeError(f'Locked dependency literal constants missing: {sorted(missing)}')
    return output


def finite_tensor_tree(state: dict[str, Any]) -> tuple[int, int]:
    tensors = 0
    elements = 0
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f'Non-tensor model_state_dict value: {key}')
        if not torch.isfinite(value.detach().cpu()).all().item():
            raise RuntimeError(f'Non-finite checkpoint tensor: {key}')
        tensors += 1
        elements += value.numel()
    return tensors, elements


def audit_checkpoint(expected_sha: str) -> dict[str, Any]:
    actual_sha = sha256_file(BEST_CHECKPOINT)
    if actual_sha != expected_sha:
        raise RuntimeError('Canonical selected checkpoint SHA256 mismatch.')
    checkpoint = torch.load(BEST_CHECKPOINT, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError('Canonical checkpoint is not a dictionary.')
    expected = {
        'arm': 'B',
        'arm_name': 'MedicalNet',
        'epoch': EXPECTED_SELECTED_EPOCH,
        'best_epoch': EXPECTED_SELECTED_EPOCH,
        'protocol_lock_sha256': EXPECTED_PROTOCOL_LOCK_SHA256,
        'policy_lock_sha256': EXPECTED_POLICY_LOCK_SHA256,
        'medicalnet_weights_sha256': EXPECTED_MEDICALNET_WEIGHTS_SHA256,
        'medicalnet_tensors_loaded': EXPECTED_MEDICALNET_TENSORS,
        'test_used': False,
        'report_text_used': False,
        'arm_A_checkpoint_used': False,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f'Canonical checkpoint contract changed: {key}')
    state = checkpoint.get('model_state_dict')
    if not isinstance(state, dict) or not state:
        raise RuntimeError('Canonical checkpoint model_state_dict is missing.')
    weight = state.get('aggregator.classifier_weight')
    bias = state.get('aggregator.classifier_bias')
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (17, 512):
        raise RuntimeError(f'Classifier weight shape changed: {getattr(weight, "shape", None)}')
    if not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (17,):
        raise RuntimeError(f'Classifier bias shape changed: {getattr(bias, "shape", None)}')
    conv_candidates = [
        (key, value) for key, value in state.items()
        if key.startswith('encoder.') and key.endswith('conv1.weight') and isinstance(value, torch.Tensor)
    ]
    if not conv_candidates:
        conv_candidates = [
            (key, value) for key, value in state.items()
            if key.startswith('encoder.') and isinstance(value, torch.Tensor) and value.ndim == 5 and value.shape[1] == 1
        ]
    if not conv_candidates:
        raise RuntimeError('No one-channel 3D encoder input convolution found in checkpoint.')
    first_conv_key, first_conv = conv_candidates[0]
    if first_conv.ndim != 5 or first_conv.shape[1] != 1:
        raise RuntimeError('3D encoder input convolution contract changed.')
    tensor_count, tensor_elements = finite_tensor_tree(state)
    return {
        'path': str(BEST_CHECKPOINT),
        'sha256': actual_sha,
        'epoch': int(checkpoint['epoch']),
        'best_epoch': int(checkpoint['best_epoch']),
        'model_state_tensors': tensor_count,
        'model_state_elements': tensor_elements,
        'classifier_weight_shape': list(weight.shape),
        'classifier_bias_shape': list(bias.shape),
        'encoder_input_conv_key': first_conv_key,
        'encoder_input_conv_shape': list(first_conv.shape),
        'all_model_tensors_finite': True,
        'checkpoint_loaded_on_cpu': True,
        'model_instantiated': False,
        'model_forward_run': False,
    }


def decode_json_string(fragment: str) -> str:
    return json.loads('"' + fragment + '"')


def selective_manifest_scan(path: Path) -> dict[str, Any]:
    if sha256_file(path) != EXPECTED_SUPERVISION_SHA256:
        raise RuntimeError('Canonical case-manifest SHA256 changed.')
    split_sets: dict[str, set[str]] = {'train': set(), 'val': set(), 'test': set()}
    test_records: list[dict[str, Any]] = []
    label_field_tokens_seen = 0
    lines = 0
    with path.open('r', encoding='utf-8') as f:
        for line_number, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            lines += 1
            split_match = SPLIT_RE.search(raw)
            case_match = CASE_RE.search(raw)
            if split_match is None or case_match is None:
                raise RuntimeError(f'Split/case token missing at manifest line {line_number}.')
            split = split_match.group(1).lower()
            case_key = decode_json_string(case_match.group(1))
            if not case_key.startswith('CASE_') or case_key in split_sets[split]:
                raise RuntimeError(f'Unsafe/duplicate case key at line {line_number}: {case_key}')
            split_sets[split].add(case_key)
            if FORBIDDEN_LABEL_FIELD_RE.search(raw):
                label_field_tokens_seen += 1
            if split != 'test':
                continue
            path_match = None
            for pattern in PATH_PATTERNS:
                path_match = pattern.search(raw)
                if path_match is not None:
                    break
            if path_match is None:
                raise RuntimeError(f'HU volume path token missing for Test case {case_key}.')
            volume_path = Path(decode_json_string(path_match.group(1)))
            if not volume_path.is_file():
                raise FileNotFoundError(volume_path)
            test_records.append({
                'order_index': len(test_records),
                'case_key': case_key,
                'split': 'test',
                'hu_npz_path': str(volume_path),
                'npz_key': EXPECTED_VOLUME_KEY,
                'depth': EXPECTED_VOLUME_SHAPE[0],
                'height': EXPECTED_VOLUME_SHAPE[1],
                'width': EXPECTED_VOLUME_SHAPE[2],
                'dtype': EXPECTED_VOLUME_DTYPE,
                'chunk_1': '0:16',
                'chunk_2': '12:28',
                'chunk_3': '24:40',
                'chunk_4': '36:52',
                'chunk_5': '48:64',
            })
    counts = {split: len(keys) for split, keys in split_sets.items()}
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f'Canonical split counts changed: {counts}')
    union = set().union(*split_sets.values())
    if len(union) != sum(counts.values()):
        raise RuntimeError('Case-key overlap exists across Train/Validation/Test.')
    if len(test_records) != EXPECTED_SPLIT_COUNTS['test']:
        raise RuntimeError('Test record count changed.')
    if [row['case_key'] for row in test_records] != sorted(row['case_key'] for row in test_records):
        # Canonical line order is retained, but inference order is explicitly locked below.
        test_records.sort(key=lambda row: row['case_key'])
        for index, row in enumerate(test_records):
            row['order_index'] = index
    return {
        'records': test_records,
        'split_counts': counts,
        'manifest_lines': lines,
        'manifest_sha256': sha256_file(path),
        'case_key_overlap': False,
        'test_volume_paths_exist': True,
        'label_field_tokens_present_in_source_lines': label_field_tokens_seen,
        'json_objects_parsed': False,
        'label_values_parsed': False,
        'label_fields_accessed': False,
        'report_fields_accessed': False,
    }


def load_thresholds() -> list[dict[str, Any]]:
    rows = read_csv(TARGET_COMPARISON)
    by_target = {row.get('target'): row for row in rows}
    output: list[dict[str, Any]] = []
    for index, target in enumerate(CHECKPOINT_TARGETS):
        row = by_target.get(target)
        if row is None:
            raise RuntimeError(f'Validation threshold record missing: {target}')
        threshold = float(row['3d_medicalnet_threshold'])
        support = int(row['validation_support'])
        positive = int(row['validation_positive'])
        negative = int(row['validation_negative'])
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise RuntimeError(f'Invalid locked Validation threshold: {target}')
        if support != positive + negative or positive <= 0 or negative <= 0:
            raise RuntimeError(f'Invalid Validation support for threshold: {target}')
        output.append({
            'target_index': TARGET_ORDER.index(target),
            'target': target,
            'validation_threshold': threshold,
            'validation_support': support,
            'validation_positive': positive,
            'validation_negative': negative,
            'threshold_source': 'canonical_3d_validation_epoch_18',
            'test_threshold_search': False,
        })
    return output


def verify_existing_preflight() -> dict[str, Any] | None:
    if not PREFLIGHT_ROOT.exists():
        return None
    if not PREFLIGHT_LOCK.is_file():
        raise RuntimeError(f'Existing preflight lacks lock: {PREFLIGHT_ROOT}')
    lock = read_json(PREFLIGHT_LOCK)
    if lock.get('status') != 'PASSED_CANONICAL_3D_TEST_INFERENCE_PREFLIGHT_V1':
        raise RuntimeError('Existing preflight lock status changed.')
    if lock.get('canonical_3d_lock_sha256') != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError('Existing preflight references a different canonical model.')
    records = lock.get('files')
    if not isinstance(records, list) or len(records) != 5:
        raise RuntimeError('Existing preflight file registry changed.')
    for record in records:
        path = PREFLIGHT_ROOT / record['relative_path']
        if sha256_file(path) != record['sha256'] or path.stat().st_size != int(record['bytes']):
            raise RuntimeError(f'Existing preflight artifact changed: {path}')
    if FUTURE_INFERENCE_ROOT.exists():
        raise RuntimeError('3D Test inference root already exists; preflight cannot be reused blindly.')
    return lock


def run_preflight() -> dict[str, Any]:
    existing = verify_existing_preflight()
    if existing is not None:
        summary = read_json(SUMMARY_PATH)
        print('Existing matching PASSED canonical 3D Test-inference preflight verified and reused.')
        print_summary(summary)
        return summary

    if FUTURE_INFERENCE_ROOT.exists():
        raise RuntimeError(
            'Future 3D Test inference root already exists before this preflight: '
            + str(FUTURE_INFERENCE_ROOT)
        )

    for path in (
        CANONICAL_RELEASE, CANONICAL_POINTER, CANONICAL_LOCK, MODEL_CARD,
        BEST_CHECKPOINT, TARGET_COMPARISON, LOCKED_DEPENDENCY,
        FINAL_AUDIT_VERDICT, SUPERVISION_JSONL,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    release = verify_release_lock(CANONICAL_RELEASE, CANONICAL_LOCK)
    pointer = read_json(CANONICAL_POINTER)
    model_card = read_json(MODEL_CARD)
    audit_verdict = read_json(FINAL_AUDIT_VERDICT)

    if pointer.get('status') != 'CANONICAL':
        raise RuntimeError('Canonical 3D pointer status changed.')
    if pointer.get('lock_manifest_sha256') != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError('Canonical 3D pointer lock hash changed.')
    if Path(str(pointer.get('release_root'))) != CANONICAL_RELEASE:
        raise RuntimeError('Canonical 3D pointer release root changed.')
    if int(pointer.get('selected_epoch', 0)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError('Canonical 3D pointer selected epoch changed.')
    if pointer.get('test_used') is not False:
        raise RuntimeError('Canonical 3D pointer indicates prior Test use.')

    lock = release['lock']
    if int(lock.get('selected_epoch', 0)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError('Canonical lock selected epoch changed.')
    if lock.get('protocol_lock_sha256') != EXPECTED_PROTOCOL_LOCK_SHA256:
        raise RuntimeError('Canonical lock protocol identity changed.')
    if lock.get('policy_lock_sha256') != EXPECTED_POLICY_LOCK_SHA256:
        raise RuntimeError('Canonical lock policy identity changed.')
    if lock.get('medicalnet_weights_sha256') != EXPECTED_MEDICALNET_WEIGHTS_SHA256:
        raise RuntimeError('Canonical lock MedicalNet identity changed.')
    if any(lock.get(key) is not False for key in ('training_run', 'inference_run', 'test_used', 'mps_used')):
        raise RuntimeError('Canonical lock creation contract changed.')

    input_card = model_card.get('input', {})
    architecture = model_card.get('architecture', {})
    selection = model_card.get('selection', {})
    if model_card.get('status') != 'CANONICAL' or model_card.get('model_role') != 'canonical_3d_model':
        raise RuntimeError('Canonical 3D model-card role/status changed.')
    if input_card.get('shape_per_scan') != [1, *EXPECTED_VOLUME_SHAPE]:
        raise RuntimeError('Canonical 3D scan input shape changed.')
    if input_card.get('subvolume_ranges') != EXPECTED_CHUNK_RANGES:
        raise RuntimeError('Canonical 3D 5x16 ranges changed.')
    if int(input_card.get('subvolumes_per_scan', 0)) != 5:
        raise RuntimeError('Canonical subvolume count changed.')
    if input_card.get('subvolume_shape') != [1, 16, 256, 256]:
        raise RuntimeError('Canonical subvolume shape changed.')
    if architecture.get('outputs') != 17 or architecture.get('medicalnet_tensors_loaded') != 102:
        raise RuntimeError('Canonical architecture output/MedicalNet contract changed.')
    if selection.get('checkpoint_targets') != CHECKPOINT_TARGETS:
        raise RuntimeError('Canonical checkpoint-target order changed.')
    if int(selection.get('selected_epoch', 0)) != EXPECTED_SELECTED_EPOCH:
        raise RuntimeError('Canonical model-card selected epoch changed.')

    selected_sha = str(pointer.get('selected_checkpoint_sha256', ''))
    if not selected_sha or selected_sha != lock.get('selected_checkpoint_sha256'):
        raise RuntimeError('Pointer/lock selected-checkpoint SHA mismatch.')
    if selection.get('checkpoint_sha256') != selected_sha:
        raise RuntimeError('Model-card selected-checkpoint SHA mismatch.')

    constants = literal_constants(LOCKED_DEPENDENCY, {
        'EXPECTED_SUPERVISION_SHA256', 'EXPECTED_SPLIT_COUNTS',
        'EXPECTED_VOLUME_SHAPE', 'EXPECTED_VOLUME_DTYPE', 'EXPECTED_VOLUME_KEY',
        'TARGET_ORDER', 'CHUNK_STARTS', 'CHUNK_DEPTH', 'CHUNKS_PER_CASE',
    })
    expected_constants = {
        'EXPECTED_SUPERVISION_SHA256': EXPECTED_SUPERVISION_SHA256,
        'EXPECTED_SPLIT_COUNTS': EXPECTED_SPLIT_COUNTS,
        'EXPECTED_VOLUME_SHAPE': tuple(EXPECTED_VOLUME_SHAPE),
        'EXPECTED_VOLUME_DTYPE': EXPECTED_VOLUME_DTYPE,
        'EXPECTED_VOLUME_KEY': EXPECTED_VOLUME_KEY,
        'TARGET_ORDER': TARGET_ORDER,
        'CHUNK_STARTS': tuple(EXPECTED_CHUNK_STARTS),
        'CHUNK_DEPTH': EXPECTED_CHUNK_DEPTH,
        'CHUNKS_PER_CASE': 5,
    }
    for key, expected in expected_constants.items():
        if constants[key] != expected:
            raise RuntimeError(f'Locked dependency contract changed: {key}')

    if audit_verdict.get('passed') is not True or audit_verdict.get('test_used') is not False:
        raise RuntimeError('Final canonical 3D audit verdict changed.')

    checkpoint = audit_checkpoint(selected_sha)
    manifest = selective_manifest_scan(SUPERVISION_JSONL)
    thresholds = load_thresholds()

    build_root = EVALUATION_ROOT / f'.{PREFLIGHT_ROOT.name}.build_{os.getpid()}'
    if build_root.exists():
        shutil.rmtree(build_root)
    build_root.mkdir(parents=True)
    try:
        temp_test_cases = build_root / TEST_CASES_PATH.name
        temp_thresholds = build_root / THRESHOLDS_PATH.name
        temp_plan = build_root / PLAN_PATH.name
        temp_summary = build_root / SUMMARY_PATH.name
        temp_verdict = build_root / VERDICT_PATH.name

        atomic_csv(temp_test_cases, manifest['records'])
        atomic_csv(temp_thresholds, thresholds)

        plan = {
            'version': VERSION,
            'created_utc': utc_now(),
            'status': 'LOCKED_CANONICAL_3D_INFERENCE_ONLY_PLAN_V1',
            'model': 'MedicalNet-pretrained 3D ResNet-18 + label-wise gated attention',
            'canonical_release': str(CANONICAL_RELEASE),
            'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
            'checkpoint_relative_path': 'model/best_checkpoint.pt',
            'checkpoint_sha256': selected_sha,
            'selected_epoch': EXPECTED_SELECTED_EPOCH,
            'input': {
                'modality': 'HRCT HU-only',
                'case_shape': [1, *EXPECTED_VOLUME_SHAPE],
                'npz_key': EXPECTED_VOLUME_KEY,
                'dtype': EXPECTED_VOLUME_DTYPE,
                'hu_clip': [-1000, 400],
                'subvolume_ranges': EXPECTED_CHUNK_RANGES,
                'subvolumes_per_case': 5,
            },
            'target_order': TARGET_ORDER,
            'outputs_per_case': 17,
            'test_cases': 301,
            'planned_chunk_forwards': 301 * 5,
            'planned_device': 'mps',
            'case_order': 'lexicographic case_key order locked by preflight CSV',
            'raw_predictions_must_be_locked_before_label_evaluation': True,
            'test_labels_may_not_be_parsed_during_inference': True,
            'thresholds_are_not_used_to_generate_raw_logits_or_probabilities': True,
            'threshold_source_for_later_evaluation': 'Validation Epoch 18 only',
            'test_threshold_search': False,
            'training': False,
            'checkpoint_selection': False,
            'model_parameter_change': False,
            'report_text_use': False,
        }
        atomic_json(temp_plan, plan)

        summary = {
            'version': VERSION,
            'created_utc': utc_now(),
            'status': 'PASSED_AWAITING_CANONICAL_3D_TEST_INFERENCE',
            'passed': True,
            'canonical_release': str(CANONICAL_RELEASE),
            'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
            'canonical_locked_files_verified': release['locked_files'],
            'selected_epoch': EXPECTED_SELECTED_EPOCH,
            'selected_checkpoint_sha256': selected_sha,
            'checkpoint_audit': checkpoint,
            'model': {
                'input_channels': 1,
                'outputs': 17,
                'target_order': TARGET_ORDER,
                'encoder': 'MedicalNet-compatible 3D ResNet-18',
                'medicalnet_tensors_loaded': 102,
                'geometry': EXPECTED_CHUNK_RANGES,
                'aggregation': 'label-wise gated attention',
            },
            'test_manifest': {
                'source_path': str(SUPERVISION_JSONL),
                'source_sha256': manifest['manifest_sha256'],
                'split_counts': manifest['split_counts'],
                'test_cases': len(manifest['records']),
                'test_case_manifest_path': str(TEST_CASES_PATH),
                'test_volume_paths_exist': manifest['test_volume_paths_exist'],
                'case_key_overlap': manifest['case_key_overlap'],
                'json_objects_parsed': manifest['json_objects_parsed'],
                'label_values_parsed': manifest['label_values_parsed'],
                'label_fields_accessed': manifest['label_fields_accessed'],
                'report_fields_accessed': manifest['report_fields_accessed'],
            },
            'validation_thresholds': thresholds,
            'validation_thresholds_path': str(THRESHOLDS_PATH),
            'planned_test_output_shape': [301, 17],
            'planned_chunk_forwards': 1505,
            'future_inference_root': str(FUTURE_INFERENCE_ROOT),
            'future_inference_root_exists': False,
            'images_or_npz_arrays_read': False,
            'test_label_values_parsed': False,
            'report_text_read': False,
            'model_instantiated': False,
            'model_forward_or_inference_run': False,
            'training_run': False,
            'threshold_search_on_test': False,
            'thresholds_changed': False,
            'model_parameters_changed': False,
            'mps_used': False,
            'next_action': 'BUILD_CANONICAL_3D_INFERENCE_ONLY_RUNNER_V1',
        }
        atomic_json(temp_summary, summary)

        verdict = {
            'version': VERSION,
            'created_utc': utc_now(),
            'status': 'PASSED_CANONICAL_3D_TEST_INFERENCE_PREFLIGHT_V1',
            'passed': True,
            'canonical_3d_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
            'checkpoint_sha256': selected_sha,
            'selected_epoch': 18,
            'test_cases_planned': 301,
            'outputs_per_case': 17,
            'test_label_values_parsed': False,
            'image_inference_run': False,
            'training_run': False,
            'threshold_search_on_test': False,
            'checkpoint_changed': False,
            'mps_used': False,
            'authorized_next_action': 'CANONICAL_3D_INFERENCE_ONLY_NO_TEST_LABELS',
        }
        atomic_json(temp_verdict, verdict)

        files = [temp_test_cases, temp_thresholds, temp_plan, temp_summary, temp_verdict]
        records = [
            {'relative_path': path.name, 'sha256': sha256_file(path), 'bytes': path.stat().st_size}
            for path in files
        ]
        preflight_lock = {
            'version': VERSION,
            'created_utc': utc_now(),
            'status': 'PASSED_CANONICAL_3D_TEST_INFERENCE_PREFLIGHT_V1',
            'canonical_3d_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
            'checkpoint_sha256': selected_sha,
            'test_cases': 301,
            'files': records,
            'training_run': False,
            'inference_run': False,
            'test_label_values_parsed': False,
            'mps_used': False,
        }
        atomic_json(build_root / PREFLIGHT_LOCK.name, preflight_lock)

        if PREFLIGHT_ROOT.exists():
            raise RuntimeError('Preflight root appeared during atomic build.')
        EVALUATION_ROOT.mkdir(parents=True, exist_ok=True)
        os.replace(build_root, PREFLIGHT_ROOT)
        make_read_only(PREFLIGHT_ROOT)

        pointer_value = {
            'version': VERSION,
            'created_utc': utc_now(),
            'status': 'PASSED',
            'preflight_root': str(PREFLIGHT_ROOT),
            'preflight_lock': str(PREFLIGHT_LOCK),
            'preflight_lock_sha256': sha256_file(PREFLIGHT_LOCK),
            'canonical_3d_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
            'checkpoint_sha256': selected_sha,
            'selected_epoch': 18,
            'test_cases': 301,
            'test_labels_parsed': False,
            'inference_run': False,
            'next_action': 'CANONICAL_3D_INFERENCE_ONLY_NO_TEST_LABELS',
        }
        atomic_json(CURRENT_PREFLIGHT_POINTER, pointer_value)

        final_summary = read_json(SUMMARY_PATH)
        print_summary(final_summary)
        return final_summary
    finally:
        if build_root.exists():
            shutil.rmtree(build_root)


def print_summary(summary: dict[str, Any]) -> None:
    print('=' * 122)
    print('PHASE 4 — CANONICAL 3D MEDICALNET TEST INFERENCE PREFLIGHT v1')
    print('=' * 122)
    print('Status                    :', summary['status'])
    print('Canonical lock SHA256     :', summary['canonical_lock_sha256'])
    print('Selected epoch            :', summary['selected_epoch'])
    print('Checkpoint SHA256         :', summary['selected_checkpoint_sha256'])
    print('Input / outputs           : 1 / 17')
    print('Geometry                  : [0:16], [12:28], [24:40], [36:52], [48:64]')
    print('Train / Validation / Test : 1393 / 298 / 301')
    print('Planned chunk forwards    :', summary['planned_chunk_forwards'])
    print('Images or NPZ arrays read :', summary['images_or_npz_arrays_read'])
    print('Test label values parsed  :', summary['test_label_values_parsed'])
    print('Model inference run       :', summary['model_forward_or_inference_run'])
    print('Threshold search on Test  :', summary['threshold_search_on_test'])
    print('Training / MPS            :', summary['training_run'], '/', summary['mps_used'])
    print('Next action               :', summary['next_action'])
    print('=' * 122)


def self_test() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        manifest = root / 'manifest.jsonl'
        volume_root = root / 'volumes'
        volume_root.mkdir()
        rows = []
        for split, count in [('train', 2), ('val', 1), ('test', 2)]:
            for index in range(count):
                case = f'CASE_{split}_{index}'
                volume = volume_root / f'{case}.npz'
                volume.write_bytes(b'not-an-image-preflight-only')
                rows.append(json.dumps({
                    'case_key': case,
                    'split': split,
                    'hu_npz_path': str(volume),
                    'labels': {'dummy': 1},
                }))
        manifest.write_text('\n'.join(rows) + '\n', encoding='utf-8')
        # Test the selective token extraction itself without using production constants.
        split_counts = {'train': 0, 'val': 0, 'test': 0}
        test_cases = []
        for raw in manifest.read_text(encoding='utf-8').splitlines():
            split = SPLIT_RE.search(raw).group(1)
            case_key = decode_json_string(CASE_RE.search(raw).group(1))
            split_counts[split] += 1
            if split == 'test':
                path = decode_json_string(PATH_PATTERNS[0].search(raw).group(1))
                test_cases.append((case_key, path))
        assert split_counts == {'train': 2, 'val': 1, 'test': 2}
        assert len(test_cases) == 2
        assert all(Path(path).is_file() for _, path in test_cases)

        synthetic_state = {
            'encoder.conv1.weight': torch.zeros(64, 1, 7, 7, 7),
            'aggregator.classifier_weight': torch.zeros(17, 512),
            'aggregator.classifier_bias': torch.zeros(17),
        }
        tensors, elements = finite_tensor_tree(synthetic_state)
        assert tensors == 3 and elements > 0
        assert TARGET_ORDER[0] == 'ground_glass_opacity'
        assert len(TARGET_ORDER) == 17
        assert EXPECTED_CHUNK_RANGES[-1] == [48, 64]
    print('CANONICAL_3D_MEDICALNET_TEST_INFERENCE_PREFLIGHT_V1_SELF_TEST_PASSED')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    run_preflight()


if __name__ == '__main__':
    main()
