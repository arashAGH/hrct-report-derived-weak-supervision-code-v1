#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 4 — Canonical 3D MedicalNet Inference-only Runner v1.2.

Runs the immutable canonical MedicalNet-pretrained 3D ResNet-18 model on the
fixed 301-case Test image set using five overlapping 16-slice subvolumes.
It stores and SHA256-locks raw logits, probabilities, and label-wise chunk
attention before any Test supervision is read.

No training, checkpoint selection, threshold search, Test-label parsing, or
report-text access is performed.
"""

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import tempfile
import time

import numpy as np
import torch


ROOT = project_root()
PHASE4 = ROOT / 'phaze4'
MODELING_ROOT = PHASE4 / '05_modeling_17active_v2'
SUBVOLUME_ROOT = MODELING_ROOT / '09_modeling_3d_subvolume_5x16_v1'

RELEASES_ROOT = SUBVOLUME_ROOT / '07_releases'
CANONICAL_RELEASE = RELEASES_ROOT / 'medicalnet_3d_5x16_17active_v1_canonical'
CANONICAL_POINTER = RELEASES_ROOT / 'CURRENT_CANONICAL_3D_MEDICALNET_5X16_17ACTIVE.json'
CANONICAL_LOCK = CANONICAL_RELEASE / 'LOCK_MANIFEST.json'
BEST_CHECKPOINT = CANONICAL_RELEASE / 'model' / 'best_checkpoint.pt'
LOCKED_DEPENDENCY = CANONICAL_RELEASE / 'source' / 'locked_dependency_v1.py'
METAL_GUARD = CANONICAL_RELEASE / 'source' / 'metal_guard_v1_1.py'

EVALUATION_ROOT = SUBVOLUME_ROOT / '08_test_evaluation'
PREFLIGHT_ROOT = EVALUATION_ROOT / 'canonical_3d_medicalnet_test_inference_preflight_v1'
PREFLIGHT_LOCK = PREFLIGHT_ROOT / 'PREFLIGHT_LOCK_MANIFEST.json'
PREFLIGHT_SUMMARY = PREFLIGHT_ROOT / 'preflight_summary_v1.json'
PREFLIGHT_TEST_CASES = PREFLIGHT_ROOT / 'test_case_manifest_inference_only_v1.csv'
CURRENT_PREFLIGHT_POINTER = EVALUATION_ROOT / 'CURRENT_PASSED_CANONICAL_3D_TEST_INFERENCE_PREFLIGHT.json'

INFERENCE_ROOT = EVALUATION_ROOT / 'medicalnet_3d_5x16_17active_test_v1_2'
CASES_ROOT = INFERENCE_ROOT / 'cases'
SOURCE_ROOT = INFERENCE_ROOT / 'source'
RUN_PLAN = INFERENCE_ROOT / 'inference_only_run_plan_v1_2.json'
SCRIPT_SNAPSHOT = SOURCE_ROOT / 'phase4_run_canonical_3d_medicalnet_inference_only_v1_2.py'
PREDICTIONS_CSV = INFERENCE_ROOT / 'test_predictions_17_v1_2.csv'
CASE_ORDER_CSV = INFERENCE_ROOT / 'test_prediction_case_order_v1_2.csv'
LOGITS_NPY = INFERENCE_ROOT / 'test_logits_17_v1_2.npy'
PROBABILITIES_NPY = INFERENCE_ROOT / 'test_probabilities_17_v1_2.npy'
ATTENTION_NPY = INFERENCE_ROOT / 'test_chunk_attention_17_v1_2.npy'
SUMMARY_PATH = INFERENCE_ROOT / 'inference_summary_v1_2.json'
RAW_LOCK = INFERENCE_ROOT / 'RAW_PREDICTIONS_LOCK_MANIFEST.json'
CURRENT_RAW_POINTER = EVALUATION_ROOT / 'CURRENT_LOCKED_CANONICAL_3D_MEDICALNET_RAW_TEST_PREDICTIONS_17ACTIVE_V1_2.json'
METAL_INVALIDATION = EVALUATION_ROOT / 'audit' / 'canonical_3d_inference_metal_invalidation_v1_2.json'

VERSION = 'phase4_canonical_3d_medicalnet_inference_only_v1_2'
EXPECTED_CANONICAL_LOCK_SHA256 = '981174b50abd42b8980436478f96d5ea667c01f2a98169b84f0b9c5ab5772f23'
EXPECTED_PREFLIGHT_STATUS = 'PASSED_CANONICAL_3D_TEST_INFERENCE_PREFLIGHT_V1'
EXPECTED_CHECKPOINT_SHA256 = '95f1eb2de872ece892fa6accec1b8c72cd4fd7d4e0d6a1569f09ebc40762d982'
EXPECTED_SELECTED_EPOCH = 18
EXPECTED_CASES = 301
EXPECTED_OUTPUTS = 17
EXPECTED_LOCKED_FILES = 610
EXPECTED_VOLUME_SHAPE = (64, 256, 256)
EXPECTED_VOLUME_DTYPE = 'int16'
EXPECTED_VOLUME_KEY = 'hu_volume'
CHUNK_STARTS = (0, 12, 24, 36, 48)
CHUNK_DEPTH = 16
CHUNK_RANGES = tuple((start, start + CHUNK_DEPTH) for start in CHUNK_STARTS)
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open('rb') as file_object:
        for chunk in iter(lambda: file_object.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise RuntimeError(f'JSON object expected: {path}')
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as file_object:
        return list(csv.DictReader(file_object))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
            encoding='utf-8',
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f'Cannot write empty CSV: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with temporary.open('w', encoding='utf-8-sig', newline='') as file_object:
            writer = csv.DictWriter(file_object, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with temporary.open('wb') as file_object:
            np.save(file_object, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with temporary.open('wb') as file_object:
            np.savez_compressed(file_object, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_module(module_name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import module: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_read_only(root: Path) -> None:
    for path in sorted(root.rglob('*'), reverse=True):
        mode = path.stat().st_mode
        if path.is_dir():
            path.chmod(mode & ~stat.S_IWGRP & ~stat.S_IWOTH)
        else:
            path.chmod(mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
    root.chmod(root.stat().st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)


def verify_registry(root: Path, lock: dict[str, Any], expected_count: int | None = None) -> int:
    records = lock.get('files')
    if not isinstance(records, list) or not records:
        raise RuntimeError(f'File registry is missing: {root}')
    if expected_count is not None and len(records) != expected_count:
        raise RuntimeError(f'File registry count changed: {len(records)} != {expected_count}')
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError('File registry record is not an object.')
        relative = str(record.get('relative_path', ''))
        if not relative or relative in seen or relative.startswith('/') or '..' in Path(relative).parts:
            raise RuntimeError(f'Unsafe or duplicate registry path: {relative}')
        seen.add(relative)
        path = root / relative
        if sha256_file(path) != record.get('sha256'):
            raise RuntimeError(f'Locked file SHA256 changed: {path}')
        if path.stat().st_size != int(record.get('bytes', -1)):
            raise RuntimeError(f'Locked file size changed: {path}')
    return len(records)


def verify_canonical_release() -> dict[str, Any]:
    for path in (CANONICAL_RELEASE, CANONICAL_POINTER, CANONICAL_LOCK, BEST_CHECKPOINT, LOCKED_DEPENDENCY, METAL_GUARD):
        if not path.exists():
            raise FileNotFoundError(path)
    if sha256_file(CANONICAL_LOCK) != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError('Canonical 3D LOCK_MANIFEST SHA256 changed.')
    lock = read_json(CANONICAL_LOCK)
    if lock.get('status') != 'CANONICAL_3D_MEDICALNET_5X16_17ACTIVE_V1_1':
        raise RuntimeError('Canonical 3D lock status changed.')
    locked_files = verify_registry(CANONICAL_RELEASE, lock)
    pointer = read_json(CANONICAL_POINTER)
    if pointer.get('status') != 'CANONICAL':
        raise RuntimeError('Canonical 3D pointer status changed.')
    if pointer.get('lock_manifest_sha256') != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError('Canonical 3D pointer lock SHA256 changed.')
    if Path(str(pointer.get('release_root'))) != CANONICAL_RELEASE:
        raise RuntimeError('Canonical 3D pointer release root changed.')
    if sha256_file(BEST_CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError('Canonical 3D checkpoint SHA256 changed.')
    return {'locked_files': locked_files, 'lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256}


def _inspect_exact_3d_source(path: Path) -> dict[str, Any]:
    loaded = np.load(path, allow_pickle=False)
    try:
        if isinstance(loaded, np.ndarray):
            volume = np.asarray(loaded)
            container = 'npy'
            npz_key = ''
        elif isinstance(loaded, np.lib.npyio.NpzFile):
            if EXPECTED_VOLUME_KEY not in loaded.files:
                raise RuntimeError(
                    f'Missing {EXPECTED_VOLUME_KEY}: {path}; available={loaded.files}'
                )
            volume = np.asarray(loaded[EXPECTED_VOLUME_KEY])
            container = 'npz'
            npz_key = EXPECTED_VOLUME_KEY
        else:
            raise RuntimeError(
                f'Unsupported NumPy container: {path} {type(loaded).__name__}'
            )
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()
    if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
        raise RuntimeError(
            f'Not a canonical 3D volume: {path} shape={tuple(volume.shape)} '
            f'expected={EXPECTED_VOLUME_SHAPE}'
        )
    if str(volume.dtype) != EXPECTED_VOLUME_DTYPE:
        raise RuntimeError(
            f'Canonical 3D dtype changed: {path} dtype={volume.dtype}'
        )
    return {
        'path': str(path.resolve()), 'container': container, 'npz_key': npz_key,
        'depth': int(volume.shape[0]), 'height': int(volume.shape[1]),
        'width': int(volume.shape[2]), 'dtype': str(volume.dtype),
        'bytes': int(path.stat().st_size),
    }


def _source_parent_variants(parent: Path) -> set[Path]:
    aliases = {'train','training','val','valid','validation'}
    output = {parent}
    parts = list(parent.parts)
    for i, part in enumerate(parts):
        if part.lower() in aliases:
            changed = parts.copy(); changed[i] = 'test'; output.add(Path(*changed))
    if parent.name.lower() in aliases:
        output.add(parent.parent / 'test')
    return output


def _source_templates(records: dict[str, dict[str, Any]]) -> list[tuple[Path,str,str]]:
    values=set()
    for case_key, record in records.items():
        p=Path(record['volume_path'])
        if case_key not in p.name: continue
        prefix,suffix=p.name.split(case_key,1)
        for parent in _source_parent_variants(p.parent):
            values.add((str(parent),prefix,suffix))
    if not values:
        raise RuntimeError('Could not derive a filename template from locked 3D manifests.')
    return [(Path(a),b,c) for a,b,c in sorted(values)]


def verify_preflight() -> list[dict[str, str]]:
    # Verify the immutable original preflight, but trust it only for Test case
    # identity/order. Its image paths were selected from the 2.5D 384 cache.
    for path in (PREFLIGHT_ROOT, PREFLIGHT_LOCK, PREFLIGHT_SUMMARY, PREFLIGHT_TEST_CASES, CURRENT_PREFLIGHT_POINTER):
        if not path.exists(): raise FileNotFoundError(path)
    pointer=read_json(CURRENT_PREFLIGHT_POINTER)
    if pointer.get('status')!='PASSED': raise RuntimeError('Preflight pointer is not PASSED.')
    if Path(str(pointer.get('preflight_root'))) != PREFLIGHT_ROOT: raise RuntimeError('Preflight root changed.')
    if pointer.get('canonical_3d_lock_sha256') != EXPECTED_CANONICAL_LOCK_SHA256: raise RuntimeError('Preflight canonical lock changed.')
    if pointer.get('checkpoint_sha256') != EXPECTED_CHECKPOINT_SHA256: raise RuntimeError('Preflight checkpoint changed.')
    if pointer.get('test_labels_parsed') is not False or pointer.get('inference_run') is not False: raise RuntimeError('Preflight separation changed.')
    if sha256_file(PREFLIGHT_LOCK) != pointer.get('preflight_lock_sha256'): raise RuntimeError('Preflight lock SHA changed.')
    lock=read_json(PREFLIGHT_LOCK)
    if lock.get('status') != EXPECTED_PREFLIGHT_STATUS: raise RuntimeError('Preflight lock status changed.')
    verify_registry(PREFLIGHT_ROOT, lock, expected_count=5)
    summary=read_json(PREFLIGHT_SUMMARY)
    if summary.get('test_label_values_parsed') is not False or summary.get('model_forward_or_inference_run') is not False:
        raise RuntimeError('Original preflight separation contract changed.')
    locked_rows=read_csv(PREFLIGHT_TEST_CASES)
    if len(locked_rows)!=EXPECTED_CASES: raise RuntimeError(f'Test count changed: {len(locked_rows)}')
    case_keys=[r['case_key'] for r in locked_rows]
    if len(set(case_keys))!=EXPECTED_CASES or case_keys!=sorted(case_keys): raise RuntimeError('Locked Test case order changed.')
    for i,r in enumerate(locked_rows):
        if int(r['order_index'])!=i or r['split']!='test': raise RuntimeError(f'Locked Test row changed: {r}')

    # Load the exact image manifests used by the canonical 3D training code.
    dependency=load_module('phase4_3d_source_resolution_v1_2', LOCKED_DEPENDENCY)
    train=dependency.load_case_manifest(dependency.TRAIN_MANIFEST_CSV,'train')
    val=dependency.load_case_manifest(dependency.VAL_MANIFEST_CSV,'val')
    if len(train)!=1393 or len(val)!=298: raise RuntimeError(f'Locked 3D counts changed: {len(train)}/{len(val)}')
    if set(train)&set(val): raise RuntimeError('Locked 3D Train/Validation overlap.')
    refs=dict(train); refs.update(val)
    templates=_source_templates(refs)

    resolved={}
    unresolved=set(case_keys)
    for case_key in case_keys:
        candidates=[]
        for parent,prefix,suffix in templates:
            p=parent/f'{prefix}{case_key}{suffix}'
            if p.is_file(): candidates.append(p.resolve())
        valid=[]
        for p in sorted(set(candidates)):
            try:
                _inspect_exact_3d_source(p); valid.append(p)
            except Exception:
                pass
        if len(valid)==1:
            resolved[case_key]=(valid[0],'locked_3d_filename_template'); unresolved.discard(case_key)
        elif len(valid)>1:
            raise RuntimeError(f'Ambiguous canonical 3D source for {case_key}: {valid}')

    fallback_root=None
    if unresolved:
        parents=[str(Path(r['volume_path']).resolve().parent) for r in refs.values()]
        fallback_root=Path(os.path.commonpath(parents))
        try: rel=fallback_root.relative_to(ROOT.resolve())
        except ValueError as e: raise RuntimeError(f'Unsafe 3D source root: {fallback_root}') from e
        if len(rel.parts)<2: raise RuntimeError(f'3D fallback root too broad: {fallback_root}')
        index={k:[] for k in unresolved}
        for p in fallback_root.rglob('*'):
            if not p.is_file(): continue
            for k in unresolved:
                if k in p.name: index[k].append(p)
        for k in sorted(unresolved):
            valid=[]
            for p in sorted(set(index[k])):
                try:
                    _inspect_exact_3d_source(p); valid.append(p.resolve())
                except Exception:
                    pass
            if len(valid)==1: resolved[k]=(valid[0],'bounded_locked_3d_root_index')
            elif len(valid)>1: raise RuntimeError(f'Ambiguous fallback source for {k}: {valid}')

    missing=sorted(set(case_keys)-set(resolved))
    if missing:
        raise RuntimeError(
            f'Could not resolve canonical 3D Test sources for {len(missing)} cases; '
            f'first={missing[:10]}, fallback_root={fallback_root}'
        )

    rows=[]; containers={}; methods={}
    # Critical gate: open all 301 arrays before model construction/MPS.
    for i,k in enumerate(case_keys):
        p,method=resolved[k]; info=_inspect_exact_3d_source(p)
        containers[info['container']]=containers.get(info['container'],0)+1
        methods[method]=methods.get(method,0)+1
        rows.append({
            'order_index':str(i),'case_key':k,'split':'test',
            'hu_npz_path':info['path'],'npz_key':info['npz_key'],
            'depth':str(info['depth']),'height':str(info['height']),'width':str(info['width']),
            'dtype':info['dtype'],'source_container':info['container'],
            'source_resolution_method':method,'source_bytes':str(info['bytes']),
            'chunk_1':'0:16','chunk_2':'12:28','chunk_3':'24:40','chunk_4':'36:52','chunk_5':'48:64',
        })
    print('='*124)
    print('CANONICAL 3D TEST SOURCE AUDIT — PASSED')
    print('='*124)
    print('Resolved Test cases       :',len(rows))
    print('Arrays opened and checked :',len(rows))
    print('Required shape / dtype    : [64,256,256] / int16')
    print('Source containers         :',containers)
    print('Resolution methods        :',methods)
    print('Old 384x384 paths used    : False')
    print('Test labels read          : False')
    print('MPS used during audit     : False')
    print('='*124)
    return rows


def load_checkpoint_contract() -> dict[str, Any]:
    checkpoint = torch.load(BEST_CHECKPOINT, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError('Canonical checkpoint is not a dictionary.')
    expected = {
        'arm': 'B',
        'arm_name': 'MedicalNet',
        'epoch': EXPECTED_SELECTED_EPOCH,
        'best_epoch': EXPECTED_SELECTED_EPOCH,
        'test_used': False,
        'report_text_used': False,
        'arm_A_checkpoint_used': False,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f'Canonical checkpoint contract changed: {key}')
    state = checkpoint.get('model_state_dict')
    if not isinstance(state, dict) or not state:
        raise RuntimeError('Canonical model_state_dict is missing.')
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value.detach().cpu()).all().item():
            raise RuntimeError(f'Invalid checkpoint tensor: {key}')
    weight = state.get('aggregator.classifier_weight')
    bias = state.get('aggregator.classifier_bias')
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (17, 512):
        raise RuntimeError('Canonical classifier weight shape changed.')
    if not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (17,):
        raise RuntimeError('Canonical classifier bias shape changed.')
    return checkpoint


def create_or_verify_run_scaffold(test_rows: list[dict[str, str]]) -> str:
    if RAW_LOCK.exists():
        return 'complete'
    INFERENCE_ROOT.mkdir(parents=True, exist_ok=True)
    CASES_ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    current_script = Path(__file__).resolve()
    current_script_sha = sha256_file(current_script)
    if SCRIPT_SNAPSHOT.exists():
        if sha256_file(SCRIPT_SNAPSHOT) != current_script_sha:
            raise RuntimeError('Partial inference run was created by a different runner script.')
    else:
        shutil.copy2(current_script, SCRIPT_SNAPSHOT)
    plan = {
        'version': VERSION,
        'created_utc': utc_now(),
        'status': 'LOCKED_CANONICAL_3D_INFERENCE_ONLY_RUN_PLAN_V1_2',
        'canonical_release': str(CANONICAL_RELEASE),
        'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'selected_epoch': EXPECTED_SELECTED_EPOCH,
        'model': 'MedicalNet-pretrained 3D ResNet-18 + label-wise gated attention',
        'input_channels': 1,
        'outputs': EXPECTED_OUTPUTS,
        'target_order': TARGET_ORDER,
        'test_cases': EXPECTED_CASES,
        'test_case_order': [row['case_key'] for row in test_rows],
        'test_source_contract': [
            {
                'case_key': row['case_key'],
                'hu_npz_path': row['hu_npz_path'],
                'source_container': row['source_container'],
                'source_resolution_method': row['source_resolution_method'],
                'source_bytes': int(row['source_bytes']),
            }
            for row in test_rows
        ],
        'old_preflight_384_paths_used': False,
        'all_301_source_arrays_opened_before_mps': True,
        'volume_shape': list(EXPECTED_VOLUME_SHAPE),
        'volume_dtype': EXPECTED_VOLUME_DTYPE,
        'volume_key': EXPECTED_VOLUME_KEY,
        'source_volume_container_policy': 'accept NPY ndarray or NPZ hu_volume after strict shape/dtype validation',
        'hu_clip': [-1000, 400],
        'chunk_ranges': [list(value) for value in CHUNK_RANGES],
        'chunks_per_case': 5,
        'planned_chunk_forwards': EXPECTED_CASES * 5,
        'device': 'mps',
        'resume_policy': 'reuse only independently validated complete per-case artifacts',
        'raw_predictions_locked_before_label_evaluation': True,
        'test_labels_read': False,
        'test_threshold_search': False,
        'training': False,
        'model_parameter_change': False,
        'report_text_use': False,
        'runner_script_sha256': current_script_sha,
    }
    if RUN_PLAN.exists():
        existing = read_json(RUN_PLAN)
        for key in (
            'status', 'canonical_lock_sha256', 'checkpoint_sha256', 'selected_epoch',
            'target_order', 'test_cases', 'test_case_order', 'chunk_ranges',
            'runner_script_sha256',
        ):
            if existing.get(key) != plan.get(key):
                raise RuntimeError(f'Partial inference run-plan changed: {key}')
    else:
        atomic_json(RUN_PLAN, plan)
    return 'partial'


def build_model(device: torch.device):
    dependency = load_module('phase4_canonical_3d_locked_dependency_for_inference_v1', LOCKED_DEPENDENCY)
    core = dependency.load_core_module()
    model, initialization = dependency.build_scratch_model(core, device)
    if initialization.get('arm') != 'B' or initialization.get('medicalnet_tensors_loaded') != 102:
        raise RuntimeError('MedicalNet model initialization contract changed.')
    checkpoint = load_checkpoint_contract()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    model.freeze_batchnorm_statistics()
    if any(parameter.device.type != 'mps' for parameter in model.parameters()):
        raise RuntimeError('Canonical model parameters are not all on MPS.')
    if any(not torch.isfinite(parameter.detach()).all().item() for parameter in model.parameters()):
        raise RuntimeError('Canonical model contains non-finite parameters after loading.')
    return dependency, model, initialization


def load_volume(path: Path) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)

    try:
        if isinstance(loaded, np.ndarray):
            # Canonical HU files in this dataset may contain NPY-format
            # arrays even when the manifest column is historically named
            # hu_npz_path. The array contract remains strict below.
            volume = np.asarray(loaded)

        elif isinstance(loaded, np.lib.npyio.NpzFile):
            if EXPECTED_VOLUME_KEY not in loaded.files:
                raise RuntimeError(
                    f'Missing {EXPECTED_VOLUME_KEY}: {path}; '
                    f'available={loaded.files}'
                )
            volume = np.asarray(loaded[EXPECTED_VOLUME_KEY])

        else:
            raise RuntimeError(
                f'Unsupported NumPy container returned for {path}: '
                f'{type(loaded).__name__}'
            )
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()

    if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
        raise RuntimeError(
            f'Unexpected Test volume shape: {path} {volume.shape}'
        )

    if str(volume.dtype) != EXPECTED_VOLUME_DTYPE:
        raise RuntimeError(
            f'Unexpected Test volume dtype: {path} {volume.dtype}'
        )

    normalized = np.clip(
        volume.astype(np.float32, copy=False),
        -1000.0,
        400.0,
    )
    normalized = (normalized + 1000.0) / 1400.0

    if not np.isfinite(normalized).all():
        raise RuntimeError(
            f'Non-finite normalized Test volume: {path}'
        )

    return np.ascontiguousarray(normalized)


def validate_prediction_arrays(
    logits: np.ndarray,
    probabilities: np.ndarray,
    attention: np.ndarray,
    chunk_starts: np.ndarray,
    chunk_ends: np.ndarray,
) -> None:
    if logits.shape != (17,) or logits.dtype != np.float32:
        raise RuntimeError(f'Invalid logits: shape={logits.shape}, dtype={logits.dtype}')
    if probabilities.shape != (17,) or probabilities.dtype != np.float32:
        raise RuntimeError(f'Invalid probabilities: {probabilities.shape}, {probabilities.dtype}')
    if attention.shape != (5, 17) or attention.dtype != np.float32:
        raise RuntimeError(f'Invalid attention: {attention.shape}, {attention.dtype}')
    if chunk_starts.shape != (5,) or chunk_ends.shape != (5,):
        raise RuntimeError('Invalid chunk-range arrays.')
    if not np.array_equal(chunk_starts.astype(np.int64), np.asarray(CHUNK_STARTS, dtype=np.int64)):
        raise RuntimeError('Chunk starts changed.')
    if not np.array_equal(chunk_ends.astype(np.int64), np.asarray([end for _, end in CHUNK_RANGES], dtype=np.int64)):
        raise RuntimeError('Chunk ends changed.')
    for name, array in (
        ('logits', logits), ('probabilities', probabilities), ('attention', attention)
    ):
        if not np.isfinite(array).all():
            raise RuntimeError(f'Non-finite {name}.')
    expected_probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -50.0, 50.0)))
    if not np.allclose(probabilities, expected_probabilities.astype(np.float32), atol=2e-7, rtol=0.0):
        raise RuntimeError('Probabilities do not match sigmoid(logits).')
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise RuntimeError('Probabilities are outside [0,1].')
    if not np.allclose(attention.sum(axis=0), np.ones(17, dtype=np.float32), atol=1e-6, rtol=0.0):
        raise RuntimeError('Label-wise chunk attention does not sum to one.')
    if np.any(attention < 0.0) or np.any(attention > 1.0):
        raise RuntimeError('Attention is outside [0,1].')


def case_paths(case_key: str) -> tuple[Path, Path]:
    return CASES_ROOT / f'{case_key}.npz', CASES_ROOT / f'{case_key}.json'


def validate_existing_case(row: dict[str, str]) -> dict[str, Any] | None:
    npz_path, metadata_path = case_paths(row['case_key'])
    if not npz_path.exists() and not metadata_path.exists():
        return None
    if npz_path.exists() != metadata_path.exists():
        raise RuntimeError(f'Incomplete per-case artifact pair: {row["case_key"]}')
    metadata = read_json(metadata_path)
    expected = {
        'status': 'COMPLETE_CANONICAL_3D_RAW_PREDICTION_V1_2',
        'case_key': row['case_key'],
        'order_index': int(row['order_index']),
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
        'selected_epoch': EXPECTED_SELECTED_EPOCH,
        'target_order': TARGET_ORDER,
        'chunk_ranges': [list(value) for value in CHUNK_RANGES],
        'test_labels_read': False,
        'threshold_search_on_test': False,
        'model_parameters_changed': False,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f'Existing case metadata changed: {row["case_key"]} {key}')
    if sha256_file(npz_path) != metadata.get('npz_sha256'):
        raise RuntimeError(f'Existing case NPZ SHA256 changed: {row["case_key"]}')
    with np.load(npz_path, allow_pickle=False) as archive:
        if set(archive.files) != {'logits', 'probabilities', 'attention_weights', 'chunk_starts', 'chunk_ends'}:
            raise RuntimeError(f'Existing case NPZ schema changed: {row["case_key"]}')
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    validate_prediction_arrays(
        arrays['logits'], arrays['probabilities'], arrays['attention_weights'],
        arrays['chunk_starts'], arrays['chunk_ends'],
    )
    return {
        'metadata': metadata,
        'logits': arrays['logits'],
        'probabilities': arrays['probabilities'],
        'attention_weights': arrays['attention_weights'],
    }


def infer_case(dependency, model, device: torch.device, row: dict[str, str]) -> dict[str, Any]:
    started = time.perf_counter()
    volume = load_volume(Path(row['hu_npz_path']))
    features: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in CHUNK_STARTS:
            chunk = np.ascontiguousarray(volume[start:start + CHUNK_DEPTH])
            if chunk.shape != (16, 256, 256):
                raise RuntimeError(f'Unexpected chunk shape: {row["case_key"]} {chunk.shape}')
            tensor = torch.from_numpy(chunk).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
            dependency.synchronize()
            feature = model.encoder(tensor)
            dependency.synchronize()
            if tuple(feature.shape) != (1, 512) or not torch.isfinite(feature).all().item():
                raise RuntimeError(f'Invalid encoder feature: {row["case_key"]} {tuple(feature.shape)}')
            features.append(feature.squeeze(0))
            del tensor, feature
        feature_bag = torch.stack(features, dim=0).unsqueeze(0)
        logits_tensor, attention_tensor = model.aggregator(feature_bag)
        dependency.synchronize()
        if tuple(logits_tensor.shape) != (1, 17) or tuple(attention_tensor.shape) != (1, 5, 17):
            raise RuntimeError(
                f'Unexpected model outputs: {row["case_key"]} '
                f'{tuple(logits_tensor.shape)} {tuple(attention_tensor.shape)}'
            )
        logits = logits_tensor.squeeze(0).float().cpu().numpy().astype(np.float32, copy=False)
        probabilities = torch.sigmoid(logits_tensor).squeeze(0).float().cpu().numpy().astype(np.float32, copy=False)
        attention = attention_tensor.squeeze(0).float().cpu().numpy().astype(np.float32, copy=False)
    chunk_starts = np.asarray(CHUNK_STARTS, dtype=np.int16)
    chunk_ends = np.asarray([end for _, end in CHUNK_RANGES], dtype=np.int16)
    validate_prediction_arrays(logits, probabilities, attention, chunk_starts, chunk_ends)
    elapsed = time.perf_counter() - started
    del volume, features, feature_bag, logits_tensor, attention_tensor
    return {
        'logits': logits,
        'probabilities': probabilities,
        'attention_weights': attention,
        'chunk_starts': chunk_starts,
        'chunk_ends': chunk_ends,
        'elapsed_seconds': float(elapsed),
    }


def save_case(row: dict[str, str], prediction: dict[str, Any]) -> dict[str, Any]:
    npz_path, metadata_path = case_paths(row['case_key'])
    arrays = {
        'logits': prediction['logits'],
        'probabilities': prediction['probabilities'],
        'attention_weights': prediction['attention_weights'],
        'chunk_starts': prediction['chunk_starts'],
        'chunk_ends': prediction['chunk_ends'],
    }
    atomic_npz(npz_path, arrays)
    npz_sha = sha256_file(npz_path)
    metadata = {
        'version': VERSION,
        'created_utc': utc_now(),
        'status': 'COMPLETE_CANONICAL_3D_RAW_PREDICTION_V1_2',
        'case_key': row['case_key'],
        'order_index': int(row['order_index']),
        'split': 'test',
        'source_hu_npz_path': row['hu_npz_path'],
        'source_npz_key': row.get('npz_key', ''),
        'source_shape': [int(row['depth']), int(row['height']), int(row['width'])],
        'source_dtype': row['dtype'],
        'source_container': row['source_container'],
        'source_resolution_method': row['source_resolution_method'],
        'source_bytes': int(row['source_bytes']),
        'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'selected_epoch': EXPECTED_SELECTED_EPOCH,
        'target_order': TARGET_ORDER,
        'chunk_ranges': [list(value) for value in CHUNK_RANGES],
        'logits_shape': [17],
        'probabilities_shape': [17],
        'attention_shape': [5, 17],
        'npz_path': str(npz_path),
        'npz_sha256': npz_sha,
        'elapsed_seconds': prediction['elapsed_seconds'],
        'test_labels_read': False,
        'test_labels_used_for_tuning': False,
        'threshold_search_on_test': False,
        'thresholds_used_for_raw_inference': False,
        'report_text_used': False,
        'training_run': False,
        'model_parameters_changed': False,
    }
    atomic_json(metadata_path, metadata)
    return metadata


def collect_all_cases(test_rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    logits_rows: list[np.ndarray] = []
    probabilities_rows: list[np.ndarray] = []
    attention_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, Any]] = []
    for row in test_rows:
        existing = validate_existing_case(row)
        if existing is None:
            raise RuntimeError(f'Missing completed prediction: {row["case_key"]}')
        logits_rows.append(existing['logits'])
        probabilities_rows.append(existing['probabilities'])
        attention_rows.append(existing['attention_weights'])
        metadata_rows.append(existing['metadata'])
    logits = np.asarray(logits_rows, dtype=np.float32)
    probabilities = np.asarray(probabilities_rows, dtype=np.float32)
    attention = np.asarray(attention_rows, dtype=np.float32)
    if logits.shape != (301, 17) or probabilities.shape != (301, 17) or attention.shape != (301, 5, 17):
        raise RuntimeError(f'Aggregate output shapes changed: {logits.shape} {probabilities.shape} {attention.shape}')
    if not np.isfinite(logits).all() or not np.isfinite(probabilities).all() or not np.isfinite(attention).all():
        raise RuntimeError('Aggregate outputs contain non-finite values.')
    return logits, probabilities, attention, metadata_rows


def finalize(test_rows: list[dict[str, str]], new_cases: int, resumed_cases: int, started: float) -> dict[str, Any]:
    logits, probabilities, attention, metadata_rows = collect_all_cases(test_rows)
    prediction_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    for index, row in enumerate(test_rows):
        prediction_row: dict[str, Any] = {
            'order_index': index,
            'case_key': row['case_key'],
            'split': 'test',
        }
        for target_index, target in enumerate(TARGET_ORDER):
            prediction_row[f'logit__{target}'] = float(logits[index, target_index])
            prediction_row[f'probability__{target}'] = float(probabilities[index, target_index])
        prediction_rows.append(prediction_row)
        npz_path, metadata_path = case_paths(row['case_key'])
        order_rows.append({
            'order_index': index,
            'case_key': row['case_key'],
            'prediction_npz_relative_path': str(npz_path.relative_to(INFERENCE_ROOT)),
            'metadata_json_relative_path': str(metadata_path.relative_to(INFERENCE_ROOT)),
            'prediction_npz_sha256': metadata_rows[index]['npz_sha256'],
            'source_hu_npz_path': row['hu_npz_path'],
            'source_container': row['source_container'],
            'source_resolution_method': row['source_resolution_method'],
            'source_bytes': int(row['source_bytes']),
            'source_shape': f"{row['depth']}x{row['height']}x{row['width']}",
            'source_dtype': row['dtype'],
        })
    atomic_csv(PREDICTIONS_CSV, prediction_rows)
    atomic_csv(CASE_ORDER_CSV, order_rows)
    atomic_npy(LOGITS_NPY, logits)
    atomic_npy(PROBABILITIES_NPY, probabilities)
    atomic_npy(ATTENTION_NPY, attention)
    elapsed_values = [float(value['elapsed_seconds']) for value in metadata_rows]
    summary = {
        'version': VERSION,
        'created_utc': utc_now(),
        'status': 'RAW_PREDICTIONS_LOCKED_AWAITING_LABEL_EVALUATION',
        'passed': True,
        'canonical_release': str(CANONICAL_RELEASE),
        'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'selected_epoch': EXPECTED_SELECTED_EPOCH,
        'model': 'MedicalNet-pretrained 3D ResNet-18 + label-wise gated attention',
        'input_channels': 1,
        'outputs_per_case': 17,
        'target_order': TARGET_ORDER,
        'test_cases': 301,
        'new_inferences_this_invocation': int(new_cases),
        'resumed_existing_cases': int(resumed_cases),
        'total_chunk_forwards': 1505,
        'chunk_ranges': [list(value) for value in CHUNK_RANGES],
        'source_resolution_status': 'PASSED_CANONICAL_3D_TEST_SOURCE_AUDIT_V1_2',
        'source_arrays_opened_before_mps': 301,
        'old_preflight_384_paths_used': False,
        'logits_shape': list(logits.shape),
        'probabilities_shape': list(probabilities.shape),
        'attention_shape': list(attention.shape),
        'mean_case_inference_seconds_from_metadata': float(np.mean(elapsed_values)),
        'median_case_inference_seconds_from_metadata': float(np.median(elapsed_values)),
        'total_invocation_seconds': float(time.perf_counter() - started),
        'per_case_npz_files': 301,
        'per_case_metadata_files': 301,
        'aggregate_files': 5,
        'raw_lock_expected_files': EXPECTED_LOCKED_FILES,
        'test_labels_read': False,
        'test_labels_used_for_tuning': False,
        'threshold_search_on_test': False,
        'thresholds_changed': False,
        'thresholds_used_for_raw_inference': False,
        'model_parameters_changed': False,
        'training_run': False,
        'report_text_used': False,
        'next_action': 'BUILD_CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT_V1',
    }
    atomic_json(SUMMARY_PATH, summary)
    files = sorted(
        path for path in INFERENCE_ROOT.rglob('*')
        if path.is_file() and path != RAW_LOCK
    )
    if len(files) != EXPECTED_LOCKED_FILES:
        raise RuntimeError(f'Raw inference file count changed: {len(files)} != {EXPECTED_LOCKED_FILES}')
    records = [
        {
            'relative_path': str(path.relative_to(INFERENCE_ROOT)),
            'sha256': sha256_file(path),
            'bytes': path.stat().st_size,
        }
        for path in files
    ]
    raw_lock = {
        'version': VERSION,
        'created_utc': utc_now(),
        'status': 'LOCKED_CANONICAL_3D_MEDICALNET_RAW_TEST_PREDICTIONS_V1',
        'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'selected_epoch': EXPECTED_SELECTED_EPOCH,
        'test_cases': 301,
        'outputs': 17,
        'chunk_ranges': [list(value) for value in CHUNK_RANGES],
        'files': records,
        'test_labels_read': False,
        'threshold_search_on_test': False,
        'training_run': False,
        'model_parameters_changed': False,
    }
    atomic_json(RAW_LOCK, raw_lock)
    verify_registry(INFERENCE_ROOT, raw_lock, expected_count=EXPECTED_LOCKED_FILES)
    raw_lock_sha = sha256_file(RAW_LOCK)
    pointer = {
        'version': VERSION,
        'created_utc': utc_now(),
        'status': 'LOCKED',
        'inference_root': str(INFERENCE_ROOT),
        'raw_predictions_lock': str(RAW_LOCK),
        'raw_predictions_lock_sha256': raw_lock_sha,
        'canonical_lock_sha256': EXPECTED_CANONICAL_LOCK_SHA256,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'selected_epoch': EXPECTED_SELECTED_EPOCH,
        'test_cases': 301,
        'outputs': 17,
        'test_labels_read': False,
        'next_action': 'CANONICAL_3D_EVALUATION_ONLY_PREFLIGHT_V1',
    }
    atomic_json(CURRENT_RAW_POINTER, pointer)
    make_read_only(INFERENCE_ROOT)
    final_summary = read_json(SUMMARY_PATH)
    final_summary['locked_files'] = EXPECTED_LOCKED_FILES
    final_summary['raw_lock_manifest_sha256'] = raw_lock_sha
    return final_summary


def verify_completed() -> dict[str, Any]:
    if not RAW_LOCK.is_file():
        raise FileNotFoundError(RAW_LOCK)
    lock = read_json(RAW_LOCK)
    if lock.get('status') != 'LOCKED_CANONICAL_3D_MEDICALNET_RAW_TEST_PREDICTIONS_V1':
        raise RuntimeError('Raw prediction lock status changed.')
    if lock.get('canonical_lock_sha256') != EXPECTED_CANONICAL_LOCK_SHA256:
        raise RuntimeError('Raw prediction lock canonical reference changed.')
    if lock.get('checkpoint_sha256') != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError('Raw prediction lock checkpoint reference changed.')
    verify_registry(INFERENCE_ROOT, lock, expected_count=EXPECTED_LOCKED_FILES)
    summary = read_json(SUMMARY_PATH)
    if summary.get('status') != 'RAW_PREDICTIONS_LOCKED_AWAITING_LABEL_EVALUATION':
        raise RuntimeError('Inference summary status changed.')
    pointer = read_json(CURRENT_RAW_POINTER)
    if pointer.get('status') != 'LOCKED' or pointer.get('raw_predictions_lock_sha256') != sha256_file(RAW_LOCK):
        raise RuntimeError('Current raw-prediction pointer changed.')
    return {
        **summary,
        'locked_files': EXPECTED_LOCKED_FILES,
        'raw_lock_manifest_sha256': sha256_file(RAW_LOCK),
    }


def print_summary(summary: dict[str, Any]) -> None:
    print('=' * 124)
    print('PHASE 4 — CANONICAL 3D MEDICALNET INFERENCE-ONLY v1.2')
    print('=' * 124)
    print('Status                     :', summary['status'])
    print('Test cases / outputs       :', summary['test_cases'], '/', summary['outputs_per_case'])
    print('New / resumed              :', summary['new_inferences_this_invocation'], '/', summary['resumed_existing_cases'])
    print('Chunk forwards             :', summary['total_chunk_forwards'])
    print('Selected epoch             :', summary['selected_epoch'])
    print('Checkpoint SHA256          :', summary['checkpoint_sha256'])
    print('Locked files               :', summary['locked_files'])
    print('RAW LOCK SHA256            :', summary['raw_lock_manifest_sha256'])
    print('Test labels read           :', summary['test_labels_read'])
    print('Threshold search on Test   :', summary['threshold_search_on_test'])
    print('Model parameters changed   :', summary['model_parameters_changed'])
    print('Training / report text     :', summary['training_run'], '/', summary['report_text_used'])
    print('Next action                :', summary['next_action'])
    print('=' * 124)


def run() -> dict[str, Any]:
    started = time.perf_counter()
    if METAL_INVALIDATION.exists():
        raise RuntimeError(
            'A prior canonical 3D inference attempt was invalidated by a Metal marker. '
            'Do not resume until a separate recovery audit retires this invalidation: '
            + str(METAL_INVALIDATION)
        )
    verify_canonical_release()
    test_rows = verify_preflight()
    if RAW_LOCK.exists():
        summary = verify_completed()
        print('Existing matching locked canonical 3D raw predictions verified; inference was not rerun.')
        print_summary(summary)
        return summary
    create_or_verify_run_scaffold(test_rows)
    existing_states = [validate_existing_case(row) for row in test_rows]
    resumed_cases = sum(value is not None for value in existing_states)
    pending_rows = [row for row, value in zip(test_rows, existing_states) if value is None]
    new_cases = 0
    if pending_rows:
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS is not available for canonical 3D inference.')
        device = torch.device('mps')
        torch.manual_seed(42017)
        np.random.seed(42017)
        dependency, model, _ = build_model(device)
        print('=' * 124)
        print('CANONICAL 3D MEDICALNET INFERENCE-ONLY START')
        print('=' * 124)
        print('Committed canonical epoch : 18')
        print('Pending / resumed cases   :', len(pending_rows), '/', resumed_cases)
        print('Geometry                  : [0:16], [12:28], [24:40], [36:52], [48:64]')
        print('Test labels               : NOT READ')
        print('Threshold search          : DISABLED')
        print('=' * 124)
        for position, row in enumerate(pending_rows, start=1):
            prediction = infer_case(dependency, model, device, row)
            save_case(row, prediction)
            new_cases += 1
            completed = resumed_cases + new_cases
            print(
                f"case {completed:03d}/{EXPECTED_CASES} | {row['case_key']} | "
                f"chunks=5 | seconds={prediction['elapsed_seconds']:.3f}",
                flush=True,
            )
            if position % 10 == 0 or position == len(pending_rows):
                dependency.synchronize()
                gc.collect()
                dependency.empty_mps_cache()
        del model
        dependency.synchronize()
        gc.collect()
        dependency.empty_mps_cache()
    summary = finalize(test_rows, new_cases, resumed_cases, started)
    print_summary(summary)
    return summary


def self_test() -> None:
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        logits = np.linspace(-2.0, 2.0, 17, dtype=np.float32)
        probabilities = (1.0 / (1.0 + np.exp(-logits.astype(np.float64)))).astype(np.float32)
        attention = np.full((5, 17), 0.2, dtype=np.float32)
        starts = np.asarray(CHUNK_STARTS, dtype=np.int16)
        ends = np.asarray([end for _, end in CHUNK_RANGES], dtype=np.int16)
        validate_prediction_arrays(logits, probabilities, attention, starts, ends)
        npz_path = root / 'case.npz'
        atomic_npz(npz_path, {
            'logits': logits,
            'probabilities': probabilities,
            'attention_weights': attention,
            'chunk_starts': starts,
            'chunk_ends': ends,
        })
        with np.load(npz_path, allow_pickle=False) as archive:
            validate_prediction_arrays(
                np.asarray(archive['logits']),
                np.asarray(archive['probabilities']),
                np.asarray(archive['attention_weights']),
                np.asarray(archive['chunk_starts']),
                np.asarray(archive['chunk_ends']),
            )
        rows = [{'case_key': 'CASE_X', 'value': 1.0}]
        atomic_csv(root / 'test.csv', rows)
        atomic_json(root / 'test.json', {'status': 'PASSED'})
        atomic_npy(root / 'test.npy', logits)
        if read_csv(root / 'test.csv') != [{'case_key': 'CASE_X', 'value': '1.0'}]:
            raise RuntimeError('CSV self-test failed.')
        if read_json(root / 'test.json').get('status') != 'PASSED':
            raise RuntimeError('JSON self-test failed.')
        if not np.array_equal(np.load(root / 'test.npy', allow_pickle=False), logits):
            raise RuntimeError('NPY self-test failed.')

        source_volume = np.full(
            EXPECTED_VOLUME_SHAPE,
            -1000,
            dtype=np.int16,
        )

        # Reproduce the real failure mode: NPY content behind a path whose
        # historical name/extension suggests NPZ.
        disguised_npy_path = root / 'source_volume_disguised_as_npz.npz'
        with disguised_npy_path.open('wb') as file_object:
            np.save(file_object, source_volume, allow_pickle=False)

        normalized_npy = load_volume(disguised_npy_path)

        if (
            normalized_npy.shape != EXPECTED_VOLUME_SHAPE
            or normalized_npy.dtype != np.float32
            or not np.allclose(normalized_npy, 0.0)
        ):
            raise RuntimeError('Direct-NPY source-volume loader self-test failed.')

        true_npz_path = root / 'source_volume_true_npz.npz'
        np.savez_compressed(
            true_npz_path,
            **{EXPECTED_VOLUME_KEY: source_volume},
        )

        normalized_npz = load_volume(true_npz_path)

        if not np.array_equal(normalized_npy, normalized_npz):
            raise RuntimeError('NPY/NPZ source-volume parity self-test failed.')

        same_parent = {
            'CASE_train_A': {'volume_path': root / 'fixed64' / 'CASE_train_A.npz'},
            'CASE_val_B': {'volume_path': root / 'fixed64' / 'CASE_val_B.npz'},
        }
        (root / 'fixed64').mkdir(exist_ok=True)
        templates = _source_templates(same_parent)
        expected = root / 'fixed64' / 'CASE_test_C.npz'
        generated = {parent / f'{prefix}CASE_test_C{suffix}' for parent,prefix,suffix in templates}
        if expected not in generated:
            raise RuntimeError('Same-parent source resolver self-test failed.')

        split_parent = {
            'CASE_train_A': {'volume_path': root / 'dataset' / 'train' / 'CASE_train_A.npz'},
            'CASE_val_B': {'volume_path': root / 'dataset' / 'validation' / 'CASE_val_B.npz'},
        }
        templates = _source_templates(split_parent)
        expected = root / 'dataset' / 'test' / 'CASE_test_C.npz'
        generated = {parent / f'{prefix}CASE_test_C{suffix}' for parent,prefix,suffix in templates}
        if expected not in generated:
            raise RuntimeError('Split-directory source resolver self-test failed.')

    print('CANONICAL_3D_MEDICALNET_INFERENCE_ONLY_V1_2_SELF_TEST_PASSED')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.verify_only:
        print_summary(verify_completed())
        return
    run()


if __name__ == '__main__':
    main()
