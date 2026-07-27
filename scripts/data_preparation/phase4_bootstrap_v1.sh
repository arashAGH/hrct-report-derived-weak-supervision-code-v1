#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Phase 4 — Bootstrap and Immutable Source Snapshot
# =============================================================================

ROOT="${HRCT_PROJECT_ROOT:?Set HRCT_PROJECT_ROOT}"
PHASE2="$ROOT/phaze2"
PHASE3="$ROOT/phaze3"
PHASE4="$ROOT/phaze4"

RELEASE_SOURCE="$PHASE3/09_dataset_release_candidate/hrct_structured_weak_labels_v1"
VOLUME_SOURCE="$PHASE2/05_preprocessed_volumes/fixed64_hu256_v2"

CANONICAL="$PHASE4/01_canonical_dataset"
TRAINREADY="$PHASE4/02_trainready_dataset"
SNAPSHOT="$PHASE4/00_source_snapshot"
INVENTORY="$SNAPSHOT/source_inventory"

COPY_LOG="$INVENTORY/copy_log.tsv"
MISSING_LOG="$INVENTORY/missing_log.tsv"

echo
echo "======================================================================"
echo " Phase 4 Bootstrap v1"
echo "======================================================================"
echo "Project root : $ROOT"
echo "Phase 4 root : $PHASE4"
echo

# -----------------------------------------------------------------------------
# 1. Validate the main source directories
# -----------------------------------------------------------------------------

if [[ ! -d "$ROOT" ]]; then
    echo "ERROR: Project root does not exist:"
    echo "$ROOT"
    exit 1
fi

if [[ ! -d "$RELEASE_SOURCE" ]]; then
    echo "ERROR: Final Phase 3 release candidate was not found:"
    echo "$RELEASE_SOURCE"
    exit 1
fi

if [[ ! -d "$VOLUME_SOURCE" ]]; then
    echo "ERROR: Final HU-preserving volume directory was not found:"
    echo "$VOLUME_SOURCE"
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. Create the full Phase 4 directory structure
# -----------------------------------------------------------------------------

mkdir -p \
    "$SNAPSHOT/manifests" \
    "$SNAPSHOT/schemas" \
    "$SNAPSHOT/weak_labels_legacy" \
    "$SNAPSHOT/scripts_legacy" \
    "$SNAPSHOT/model_baseline_core2" \
    "$INVENTORY" \
    "$CANONICAL/dicom" \
    "$CANONICAL/reports" \
    "$CANONICAL/metadata" \
    "$CANONICAL/labels" \
    "$CANONICAL/schema" \
    "$CANONICAL/documentation" \
    "$TRAINREADY/volumes_hu" \
    "$TRAINREADY/manifests" \
    "$TRAINREADY/labels" \
    "$TRAINREADY/schema" \
    "$PHASE4/03_weak_label_v2/scripts" \
    "$PHASE4/03_weak_label_v2/configs" \
    "$PHASE4/03_weak_label_v2/evidence" \
    "$PHASE4/03_weak_label_v2/outputs" \
    "$PHASE4/03_weak_label_v2/audits" \
    "$PHASE4/04_expert_ground_truth/annotation_forms" \
    "$PHASE4/04_expert_ground_truth/reviews" \
    "$PHASE4/04_expert_ground_truth/adjudication" \
    "$PHASE4/04_expert_ground_truth/final_gt" \
    "$PHASE4/05_models_3d" \
    "$PHASE4/06_models_25d" \
    "$PHASE4/07_evaluation" \
    "$PHASE4/08_report_generation" \
    "$PHASE4/09_results" \
    "$PHASE4/10_paper_bundle" \
    "$PHASE4/logs"

printf "source\tdestination\tcategory\tstatus\n" > "$COPY_LOG"
printf "source\texpected_destination\tcategory\treason\n" > "$MISSING_LOG"

# -----------------------------------------------------------------------------
# 3. Helper functions
# -----------------------------------------------------------------------------

record_copy() {
    local source_path="$1"
    local destination_path="$2"
    local category="$3"

    printf "%s\t%s\t%s\tcopied\n" \
        "$source_path" \
        "$destination_path" \
        "$category" >> "$COPY_LOG"
}

record_missing() {
    local source_path="$1"
    local destination_path="$2"
    local category="$3"
    local reason="$4"

    printf "%s\t%s\t%s\t%s\n" \
        "$source_path" \
        "$destination_path" \
        "$category" \
        "$reason" >> "$MISSING_LOG"
}

copy_file_if_exists() {
    local source_file="$1"
    local destination_dir="$2"
    local category="$3"

    if [[ -f "$source_file" ]]; then
        mkdir -p "$destination_dir"
        rsync -aL "$source_file" "$destination_dir/"
        record_copy \
            "$source_file" \
            "$destination_dir/$(basename "$source_file")" \
            "$category"
    else
        record_missing \
            "$source_file" \
            "$destination_dir/$(basename "$source_file")" \
            "$category" \
            "source_file_not_found"
    fi
}

# -----------------------------------------------------------------------------
# 4. Check available disk space
# -----------------------------------------------------------------------------

echo "Checking disk space..."

RELEASE_KB="$(du -sk "$RELEASE_SOURCE" | awk '{print $1}')"
VOLUME_KB="$(du -sk "$VOLUME_SOURCE" | awk '{print $1}')"
AVAILABLE_KB="$(df -k "$ROOT" | tail -1 | awk '{print $4}')"

# Main sources plus 5 GB safety margin.
SAFETY_KB=$((5 * 1024 * 1024))
REQUIRED_KB=$((RELEASE_KB + VOLUME_KB + SAFETY_KB))

python3 - "$RELEASE_KB" "$VOLUME_KB" "$AVAILABLE_KB" "$REQUIRED_KB" <<'PY'
import sys

release_kb, volume_kb, available_kb, required_kb = map(int, sys.argv[1:])

def gib(kb: int) -> float:
    return kb / 1024 / 1024

print(f"Release candidate size : {gib(release_kb):.3f} GiB")
print(f"HU volume size         : {gib(volume_kb):.3f} GiB")
print(f"Available disk space   : {gib(available_kb):.3f} GiB")
print(f"Required with reserve  : {gib(required_kb):.3f} GiB")

if available_kb < required_kb:
    print("\nERROR: Insufficient free disk space.")
    sys.exit(1)
PY

# -----------------------------------------------------------------------------
# 5. Copy the final release candidate into the canonical dataset
# -----------------------------------------------------------------------------

echo
echo "Copying final release candidate into Phase 4 canonical dataset..."

# The release candidate has already passed privacy and checksum audits.
# We copy its complete content so Phase 4 becomes independent of Phase 3.
rsync -aL "$RELEASE_SOURCE/" "$CANONICAL/"

record_copy \
    "$RELEASE_SOURCE" \
    "$CANONICAL" \
    "canonical_release_candidate"

# -----------------------------------------------------------------------------
# 6. Copy final HU-preserving volumes into the train-ready dataset
# -----------------------------------------------------------------------------

echo
echo "Copying final HU-preserving volumes..."

rsync -aL "$VOLUME_SOURCE/" "$TRAINREADY/volumes_hu/"

record_copy \
    "$VOLUME_SOURCE" \
    "$TRAINREADY/volumes_hu" \
    "hu_preserving_volumes"

# -----------------------------------------------------------------------------
# 7. Copy the two main legacy manifests
# -----------------------------------------------------------------------------

echo
echo "Copying main legacy manifests..."

copy_file_if_exists \
    "$PHASE2/06_dataset/trainable_strict_hu_v2_manifest_hybrid_v2.json" \
    "$SNAPSHOT/manifests" \
    "phase2_trainable_manifest"

copy_file_if_exists \
    "$PHASE3/06_dataset/phase3_structured_manifest_core2.json" \
    "$SNAPSHOT/manifests" \
    "phase3_core2_manifest"

# Copy them into train-ready/manifests as read-only references too.
copy_file_if_exists \
    "$PHASE2/06_dataset/trainable_strict_hu_v2_manifest_hybrid_v2.json" \
    "$TRAINREADY/manifests" \
    "trainready_reference_manifest"

copy_file_if_exists \
    "$PHASE3/06_dataset/phase3_structured_manifest_core2.json" \
    "$TRAINREADY/manifests" \
    "trainready_core2_reference"

# -----------------------------------------------------------------------------
# 8. Find and copy legacy weak-label files and schemas
# -----------------------------------------------------------------------------

echo
echo "Collecting legacy weak-label outputs and schemas..."

python3 - "$ROOT" "$SNAPSHOT" "$COPY_LOG" "$MISSING_LOG" <<'PY'
from __future__ import annotations

import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
snapshot = Path(sys.argv[2])
copy_log = Path(sys.argv[3])
missing_log = Path(sys.argv[4])

destination = snapshot / "weak_labels_legacy"
destination.mkdir(parents=True, exist_ok=True)

wanted_names = {
    "schema.json",
    "weak_labels.csv",
    "weak_labels_hybrid_xlm.csv",
    "weak_labels_rule_only.csv",
    "weak_labels_rule_embedding.csv",
    "extracted_mentions.json",
    "extracted_mentions_hybrid_xlm.json",
    "extracted_mentions_rule_only.json",
    "extracted_mentions_rule_embedding.json",
    "candidate_terms.csv",
    "candidate_terms_hybrid_xlm.csv",
    "candidate_terms_rule_only.csv",
    "candidate_terms_rule_embedding.csv",
    "run_summary.json",
    "run_summary_hybrid_xlm.json",
    "run_summary_rule_only.json",
    "run_summary_rule_embedding.json",
    "reports_loaded.csv",
}

search_roots = [
    root / "output_reports",
    root,
]

found = []
seen_sources = set()

for search_root in search_roots:
    if not search_root.exists():
        continue

    max_depth = 5

    for path in search_root.rglob("*"):
        if not path.is_file():
            continue

        try:
            relative_parts = path.relative_to(search_root).parts
        except ValueError:
            continue

        if len(relative_parts) > max_depth:
            continue

        if path.name not in wanted_names:
            continue

        resolved = str(path.resolve())
        if resolved in seen_sources:
            continue
        seen_sources.add(resolved)

        try:
            relative_to_root = path.relative_to(root)
            safe_name = "__".join(relative_to_root.parts)
        except ValueError:
            safe_name = path.name

        target = destination / safe_name
        shutil.copy2(path, target)

        found.append((path, target))

with copy_log.open("a", encoding="utf-8") as handle:
    for source, target in found:
        handle.write(
            f"{source}\t{target}\tlegacy_weak_label_file\tcopied\n"
        )

if not found:
    with missing_log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{root / 'output_reports'}\t"
            f"{destination}\t"
            "legacy_weak_label_files\t"
            "no_matching_legacy_files_found\n"
        )

print(f"Legacy weak-label files copied: {len(found)}")
PY

# -----------------------------------------------------------------------------
# 9. Copy relevant legacy source codes
# -----------------------------------------------------------------------------

echo
echo "Collecting legacy Phase 1, Phase 2, and Phase 3 scripts..."

python3 - "$ROOT" "$SNAPSHOT" "$COPY_LOG" "$MISSING_LOG" <<'PY'
from __future__ import annotations

import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
snapshot = Path(sys.argv[2])
copy_log = Path(sys.argv[3])
missing_log = Path(sys.argv[4])

destination = snapshot / "scripts_legacy"
destination.mkdir(parents=True, exist_ok=True)

exact_names = {
    "pdf_to_txt.py",
    "hrct_report_extractor_phase1_clean.py",
    "phase3_smoke_3d_resnet_structured_v1.py",
    "phase3_smoke_train_3d_resnet_structured_v1.py",
    "phase3_train_3d_resnet_structured_v1.py",
    "phase3_eval_3d_resnet_structured_v1.py",
}

include_patterns = (
    "phase3_",
    "trainable_strict_hu",
    "structured_manifest",
    "demographic",
    "release",
    "privacy",
    "checksum",
    "preprocess",
)

exclude_parts = {
    ".venv",
    "__pycache__",
    "site-packages",
    "models",
    "05_preprocessed_volumes",
    "09_dataset_release_candidate",
    "01_canonical_dataset",
    "02_trainready_dataset",
    "phaze4",
}

copied = []
seen = set()

for path in root.rglob("*.py"):
    if not path.is_file():
        continue

    try:
        rel = path.relative_to(root)
    except ValueError:
        continue

    if any(part in exclude_parts for part in rel.parts):
        continue

    name_lower = path.name.lower()

    should_copy = (
        path.name in exact_names
        or (
            any(pattern in name_lower for pattern in include_patterns)
            and (
                "phaze2" in rel.parts
                or "phaze3" in rel.parts
                or len(rel.parts) <= 3
            )
        )
    )

    if not should_copy:
        continue

    source_key = str(path.resolve())
    if source_key in seen:
        continue
    seen.add(source_key)

    safe_name = "__".join(rel.parts)
    target = destination / safe_name
    shutil.copy2(path, target)
    copied.append((path, target))

with copy_log.open("a", encoding="utf-8") as handle:
    for source, target in copied:
        handle.write(f"{source}\t{target}\tlegacy_script\tcopied\n")

if not copied:
    with missing_log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{root}\t{destination}\tlegacy_scripts\t"
            "no_matching_scripts_found\n"
        )

print(f"Legacy scripts copied: {len(copied)}")
PY

# -----------------------------------------------------------------------------
# 10. Copy the essential Core2 baseline artifacts
# -----------------------------------------------------------------------------

echo
echo "Collecting essential Core2 baseline artifacts..."

python3 - "$ROOT" "$SNAPSHOT" "$COPY_LOG" "$MISSING_LOG" <<'PY'
from __future__ import annotations

import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
snapshot = Path(sys.argv[2])
copy_log = Path(sys.argv[3])
missing_log = Path(sys.argv[4])

destination = snapshot / "model_baseline_core2"
destination.mkdir(parents=True, exist_ok=True)

search_roots = [
    root / "phaze3" / "06_models_3d",
    root / "phaze3" / "06_models_25d",
    root / "phaze3" / "logs",
]

general_extensions = {
    ".json",
    ".csv",
    ".txt",
    ".log",
    ".md",
    ".yaml",
    ".yml",
    ".py",
}

checkpoint_extensions = {
    ".pt",
    ".pth",
    ".ckpt",
}

checkpoint_keywords = {
    "best",
    "preferred",
    "final",
}

copied = []
seen = set()

for search_root in search_roots:
    if not search_root.exists():
        continue

    for path in search_root.rglob("*"):
        if not path.is_file():
            continue

        try:
            relative_to_root = path.relative_to(root)
        except ValueError:
            continue

        path_text = str(relative_to_root).lower()

        if "core2" not in path_text and "structured" not in path_text:
            continue

        suffix = path.suffix.lower()

        if suffix in checkpoint_extensions:
            filename_lower = path.name.lower()
            if not any(keyword in filename_lower for keyword in checkpoint_keywords):
                continue
        elif suffix not in general_extensions:
            continue

        source_key = str(path.resolve())
        if source_key in seen:
            continue
        seen.add(source_key)

        target = destination / relative_to_root
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append((path, target))

with copy_log.open("a", encoding="utf-8") as handle:
    for source, target in copied:
        handle.write(
            f"{source}\t{target}\tlegacy_core2_baseline\tcopied\n"
        )

if not copied:
    with missing_log.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{root / 'phaze3'}\t{destination}\t"
            "legacy_core2_baseline\t"
            "no_matching_core2_artifacts_found\n"
        )

print(f"Core2 baseline artifacts copied: {len(copied)}")
PY

# -----------------------------------------------------------------------------
# 11. Create the Phase 4 README
# -----------------------------------------------------------------------------

cat > "$PHASE4/README_PHASE4.md" <<'MD'
# Phase 4 — Probabilistic Weak Supervision and Multi-Label HRCT Prediction

## Primary objective

Phase 4 uses paired de-identified HRCT DICOM studies and radiology reports
during dataset construction and training.

Radiology reports are not inference inputs. They are used to derive
structured probabilistic weak labels.

At inference time, the system receives HRCT image data only and predicts
structured pulmonary findings. These predictions can then be converted into
a controlled structured report.

## Phase 4 inference pathway

HRCT DICOM only
→ HU-preserving preprocessing
→ image-only multi-label model
→ calibrated finding probabilities
→ controlled structured report

## Data policy

All Phase 4 development must operate inside the phaze4 directory.

Earlier phases are treated as read-only historical sources. Required files
are copied into Phase 4 during bootstrap. New scripts must not depend on
absolute paths in phaze1, phaze2, or phaze3.

## Main workstreams

1. Final canonical dataset
2. Train-ready dataset
3. Probabilistic weak-label generation
4. Expert ground-truth subset
5. Multi-label 3D model
6. Multi-label 2.5D model
7. Calibration and evaluation
8. Controlled report generation
9. Final manuscript bundle
MD

# -----------------------------------------------------------------------------
# 12. Generate checksums, inventories, and verification summaries
# -----------------------------------------------------------------------------

echo
echo "Generating Phase 4 inventory and SHA-256 checksums..."
echo "This verifies the actual copied Phase 4 files."

python3 - \
    "$ROOT" \
    "$PHASE4" \
    "$RELEASE_SOURCE" \
    "$VOLUME_SOURCE" \
    "$COPY_LOG" \
    "$MISSING_LOG" <<'PY'
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
phase4 = Path(sys.argv[2])
release_source = Path(sys.argv[3])
volume_source = Path(sys.argv[4])
copy_log = Path(sys.argv[5])
missing_log = Path(sys.argv[6])

inventory_dir = phase4 / "00_source_snapshot" / "source_inventory"
inventory_dir.mkdir(parents=True, exist_ok=True)

checksum_csv = inventory_dir / "checksums_sha256.csv"
copied_csv = inventory_dir / "copied_sources.csv"
missing_csv = inventory_dir / "missing_sources.csv"
counts_json = inventory_dir / "file_counts.json"
summary_json = inventory_dir / "phase4_bootstrap_summary.json"


def convert_tsv_to_csv(source: Path, destination: Path) -> None:
    if not source.exists():
        return

    with source.open("r", encoding="utf-8", newline="") as src:
        reader = csv.reader(src, delimiter="\t")
        rows = list(reader)

    with destination.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerows(rows)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def directory_stats(path: Path) -> dict:
    count = 0
    total_bytes = 0

    if not path.exists():
        return {
            "exists": False,
            "files": 0,
            "bytes": 0,
        }

    for current_root, _, filenames in os.walk(path):
        for filename in filenames:
            file_path = Path(current_root) / filename
            if not file_path.is_file():
                continue
            count += 1
            total_bytes += file_path.stat().st_size

    return {
        "exists": True,
        "files": count,
        "bytes": total_bytes,
    }


convert_tsv_to_csv(copy_log, copied_csv)
convert_tsv_to_csv(missing_log, missing_csv)

excluded_root = inventory_dir.resolve()

checksum_rows = []
extension_counts = Counter()
top_level_counts = defaultdict(lambda: {"files": 0, "bytes": 0})
category_counts = Counter()

for current_root, dirnames, filenames in os.walk(phase4):
    current_path = Path(current_root)

    # Do not hash the generated inventory files themselves.
    dirnames[:] = [
        dirname
        for dirname in dirnames
        if (current_path / dirname).resolve() != excluded_root
    ]

    if current_path.resolve() == excluded_root:
        continue

    for filename in filenames:
        file_path = current_path / filename

        if not file_path.is_file():
            continue

        relative = file_path.relative_to(phase4)
        stat = file_path.stat()

        suffix = file_path.suffix.lower() or "[no_extension]"
        extension_counts[suffix] += 1

        top_level = relative.parts[0] if relative.parts else "[root]"
        top_level_counts[top_level]["files"] += 1
        top_level_counts[top_level]["bytes"] += stat.st_size

        relative_lower = str(relative).lower()

        if suffix == ".dcm":
            category_counts["dicom_files"] += 1
        elif suffix == ".npz":
            category_counts["npz_volumes"] += 1
        elif "/reports/" in f"/{relative_lower}":
            category_counts["report_files"] += 1
        elif suffix == ".json":
            category_counts["json_files"] += 1
        elif suffix == ".csv":
            category_counts["csv_files"] += 1
        elif suffix in {".pt", ".pth", ".ckpt"}:
            category_counts["checkpoint_files"] += 1

        checksum_rows.append(
            {
                "relative_path": str(relative),
                "size_bytes": stat.st_size,
                "modified_utc": datetime.fromtimestamp(
                    stat.st_mtime,
                    tz=timezone.utc,
                ).isoformat(),
                "sha256": sha256_file(file_path),
            }
        )

with checksum_csv.open("w", encoding="utf-8", newline="") as handle:
    fieldnames = [
        "relative_path",
        "size_bytes",
        "modified_utc",
        "sha256",
    ]
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(checksum_rows)

source_release_stats = directory_stats(release_source)
destination_release_stats = directory_stats(
    phase4 / "01_canonical_dataset"
)

source_volume_stats = directory_stats(volume_source)
destination_volume_stats = directory_stats(
    phase4 / "02_trainready_dataset" / "volumes_hu"
)

release_match = (
    source_release_stats["files"] == destination_release_stats["files"]
    and source_release_stats["bytes"] == destination_release_stats["bytes"]
)

volume_match = (
    source_volume_stats["files"] == destination_volume_stats["files"]
    and source_volume_stats["bytes"] == destination_volume_stats["bytes"]
)

verification_status = (
    "passed"
    if release_match and volume_match
    else "failed"
)

missing_count = 0
if missing_csv.exists():
    with missing_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
        missing_count = max(0, len(rows) - 1)

counts_payload = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "phase4_root": str(phase4),
    "total_files_hashed": len(checksum_rows),
    "total_size_bytes": sum(row["size_bytes"] for row in checksum_rows),
    "extension_counts": dict(sorted(extension_counts.items())),
    "category_counts": dict(sorted(category_counts.items())),
    "top_level_counts": dict(sorted(top_level_counts.items())),
}

with counts_json.open("w", encoding="utf-8") as handle:
    json.dump(
        counts_payload,
        handle,
        ensure_ascii=False,
        indent=2,
    )

summary_payload = {
    "phase": "Phase 4",
    "bootstrap_version": "v1",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "phase4_root": str(phase4),
    "objective": (
        "Image-only multi-label HRCT prediction using probabilistic "
        "report-derived weak supervision."
    ),
    "source_release_candidate": str(release_source),
    "source_hu_volumes": str(volume_source),
    "verification_status": verification_status,
    "release_candidate_copy": {
        "source": source_release_stats,
        "destination": destination_release_stats,
        "exact_file_and_byte_match": release_match,
    },
    "hu_volume_copy": {
        "source": source_volume_stats,
        "destination": destination_volume_stats,
        "exact_file_and_byte_match": volume_match,
    },
    "total_phase4_files_hashed": len(checksum_rows),
    "total_phase4_size_bytes": sum(
        row["size_bytes"] for row in checksum_rows
    ),
    "missing_optional_sources": missing_count,
    "outputs": {
        "copied_sources": str(copied_csv),
        "missing_sources": str(missing_csv),
        "file_counts": str(counts_json),
        "checksums": str(checksum_csv),
    },
}

with summary_json.open("w", encoding="utf-8") as handle:
    json.dump(
        summary_payload,
        handle,
        ensure_ascii=False,
        indent=2,
    )

print()
print("======================================================================")
print(" Phase 4 Bootstrap Verification")
print("======================================================================")
print(f"Verification status       : {verification_status.upper()}")
print(f"Release source files      : {source_release_stats['files']}")
print(f"Release destination files : {destination_release_stats['files']}")
print(f"Release exact match       : {release_match}")
print(f"Volume source files       : {source_volume_stats['files']}")
print(f"Volume destination files  : {destination_volume_stats['files']}")
print(f"Volume exact match        : {volume_match}")
print(f"Total Phase 4 files       : {len(checksum_rows)}")
print(f"Optional missing sources  : {missing_count}")
print(f"Summary                   : {summary_json}")
print(f"Checksums                 : {checksum_csv}")
print("======================================================================")

if verification_status != "passed":
    print(
        "\nERROR: A required source directory did not copy exactly. "
        "Do not continue to the next Phase 4 step."
    )
    sys.exit(1)
PY

# Remove temporary TSV files after CSV conversion.
rm -f "$COPY_LOG" "$MISSING_LOG"

echo
echo "Phase 4 bootstrap completed successfully."
echo "All required Phase 4 work can now be isolated inside:"
echo "$PHASE4"
echo
