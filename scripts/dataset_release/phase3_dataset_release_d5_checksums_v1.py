from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import argparse
import csv
import hashlib
import json
from datetime import datetime

import pandas as pd


PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

METADATA_DIR = RELEASE_ROOT / "metadata"
REPORTS_DIR = RELEASE_ROOT / "reports_txt"
DICOM_DIR = RELEASE_ROOT / "dicom_deidentified"
MANIFESTS_DIR = RELEASE_ROOT / "manifests"
INTERNAL_AUDIT_DIR = RELEASE_ROOT / "internal_audit"

DATASET_MANIFEST_CSV = METADATA_DIR / "dataset_manifest.csv"

FILE_INVENTORY_CSV = MANIFESTS_DIR / "file_inventory.csv"
FILE_CHECKSUMS_CSV = MANIFESTS_DIR / "file_checksums_sha256.csv"
SUMMARY_JSON = INTERNAL_AUDIT_DIR / "d5_checksum_summary.json"


EXCLUDED_RELATIVE_PATHS = {
    "manifests/file_inventory.csv",
    "manifests/file_checksums_sha256.csv",
    "internal_audit/d5_checksum_summary.json",
}


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)

    return h.hexdigest()


def classify_file(relative_path):
    parts = Path(relative_path).parts

    if not parts:
        return "unknown"

    top = parts[0]

    if top == "dicom_deidentified":
        return "release_dicom"
    if top == "reports_txt":
        return "release_report_text"
    if top == "metadata":
        return "public_metadata"
    if top == "documentation":
        return "documentation"
    if top == "manifests":
        return "release_manifest"
    if top == "internal_audit":
        return "internal_audit"

    return top


def is_public_package_file(relative_path):
    parts = Path(relative_path).parts

    if not parts:
        return False

    top = parts[0]

    # internal_audit is useful for the internal release candidate, but should not be part of a public package.
    if top == "internal_audit":
        return False

    return top in {
        "dicom_deidentified",
        "reports_txt",
        "metadata",
        "documentation",
        "manifests",
    }


def iter_release_files():
    for p in sorted(RELEASE_ROOT.rglob("*")):
        if not p.is_file():
            continue

        rel = p.relative_to(RELEASE_ROOT).as_posix()

        if rel in EXCLUDED_RELATIVE_PATHS:
            continue

        if p.name == ".DS_Store":
            continue

        yield p, rel


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def load_dataset_manifest_summary():
    if not DATASET_MANIFEST_CSV.exists():
        return {
            "dataset_manifest_exists": False,
            "dataset_manifest_rows": 0,
            "expected_report_files": 0,
            "expected_dicom_files": 0,
        }

    df = pd.read_csv(DATASET_MANIFEST_CSV)

    expected_report_files = int(len(df)) if "report_txt_path" in df.columns else 0
    expected_dicom_files = int(pd.to_numeric(df["n_dicom_files"], errors="coerce").fillna(0).sum()) if "n_dicom_files" in df.columns else 0

    return {
        "dataset_manifest_exists": True,
        "dataset_manifest_rows": int(len(df)),
        "expected_report_files": expected_report_files,
        "expected_dicom_files": expected_dicom_files,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    INTERNAL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_manifest_summary = load_dataset_manifest_summary()

    inventory_rows = []
    checksum_rows = []

    total_files = 0
    total_size_bytes = 0
    counts_by_category = {}
    sizes_by_category = {}

    report_files_count = 0
    dicom_files_count = 0

    for p, rel in iter_release_files():
        total_files += 1

        size_bytes = p.stat().st_size
        total_size_bytes += size_bytes

        category = classify_file(rel)
        public_candidate = is_public_package_file(rel)

        counts_by_category[category] = counts_by_category.get(category, 0) + 1
        sizes_by_category[category] = sizes_by_category.get(category, 0) + size_bytes

        if category == "release_report_text":
            report_files_count += 1
        elif category == "release_dicom":
            dicom_files_count += 1

        digest = sha256_file(p)

        inventory_rows.append({
            "relative_path": rel,
            "category": category,
            "public_package_candidate": bool(public_candidate),
            "file_name": p.name,
            "extension": p.suffix.lower(),
            "size_bytes": int(size_bytes),
        })

        checksum_rows.append({
            "relative_path": rel,
            "sha256": digest,
            "size_bytes": int(size_bytes),
            "category": category,
            "public_package_candidate": bool(public_candidate),
        })

        if args.progress_every and total_files % args.progress_every == 0:
            print(f"[D5 CHECKSUM] files_hashed={total_files} size_gb={total_size_bytes / (1024**3):.2f}")

    inventory_fields = [
        "relative_path",
        "category",
        "public_package_candidate",
        "file_name",
        "extension",
        "size_bytes",
    ]

    checksum_fields = [
        "relative_path",
        "sha256",
        "size_bytes",
        "category",
        "public_package_candidate",
    ]

    write_csv(FILE_INVENTORY_CSV, inventory_rows, inventory_fields)
    write_csv(FILE_CHECKSUMS_CSV, checksum_rows, checksum_fields)

    public_rows = [r for r in checksum_rows if bool(r["public_package_candidate"])]
    internal_rows = [r for r in checksum_rows if not bool(r["public_package_candidate"])]

    expected_report_files = dataset_manifest_summary["expected_report_files"]
    expected_dicom_files = dataset_manifest_summary["expected_dicom_files"]

    public_metadata_files = [
        METADATA_DIR / "cases.csv",
        METADATA_DIR / "labels_structured.csv",
        METADATA_DIR / "splits.csv",
        METADATA_DIR / "report_paths.csv",
        METADATA_DIR / "dicom_series_paths.csv",
        METADATA_DIR / "dataset_manifest.csv",
    ]

    public_metadata_missing = [
        str(p.relative_to(RELEASE_ROOT))
        for p in public_metadata_files
        if not p.exists()
    ]

    absolute_path_hits = []
    for p in public_metadata_files:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "/Users/" in txt or "faze1" in txt or "phaze2" in txt or "phaze3" in txt:
            absolute_path_hits.append(str(p.relative_to(RELEASE_ROOT)))

    summary = {
        "status": "ok",
        "step": "D5_full_file_inventory_and_sha256_checksums",
        "language_policy": "All generated manifest and audit files are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "release_root": str(RELEASE_ROOT),
        "started_at": started_at,
        "total_files_hashed": int(total_files),
        "total_size_bytes": int(total_size_bytes),
        "total_size_gb": float(total_size_bytes / (1024 ** 3)),
        "counts_by_category": counts_by_category,
        "sizes_by_category_bytes": sizes_by_category,
        "public_package_candidate_files": int(len(public_rows)),
        "internal_audit_or_nonpublic_files": int(len(internal_rows)),
        "dataset_manifest_summary": dataset_manifest_summary,
        "release_report_files_found": int(report_files_count),
        "release_dicom_files_found": int(dicom_files_count),
        "report_file_count_matches_metadata": bool(report_files_count == expected_report_files),
        "dicom_file_count_matches_metadata": bool(dicom_files_count == expected_dicom_files),
        "public_metadata_missing": public_metadata_missing,
        "public_metadata_absolute_path_hits": absolute_path_hits,
        "ready_for_documentation_finalization": bool(
            dataset_manifest_summary["dataset_manifest_exists"]
            and report_files_count == expected_report_files
            and dicom_files_count == expected_dicom_files
            and len(public_metadata_missing) == 0
            and len(absolute_path_hits) == 0
        ),
        "notes": [
            "internal_audit files are included in this release-candidate checksum inventory for reproducibility.",
            "internal_audit files should not be included in a public release bundle unless explicitly approved.",
            "The checksum files themselves and the D5 summary JSON are excluded from their own checksum calculation.",
        ],
        "outputs": {
            "file_inventory": str(FILE_INVENTORY_CSV),
            "file_checksums_sha256": str(FILE_CHECKSUMS_CSV),
            "summary": str(SUMMARY_JSON),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("[DONE] D5 file inventory and SHA-256 checksums")
    print("total_files_hashed:", summary["total_files_hashed"])
    print("total_size_gb:", round(summary["total_size_gb"], 3))
    print("release_report_files_found:", summary["release_report_files_found"])
    print("expected_report_files:", expected_report_files)
    print("report_file_count_matches_metadata:", summary["report_file_count_matches_metadata"])
    print("release_dicom_files_found:", summary["release_dicom_files_found"])
    print("expected_dicom_files:", expected_dicom_files)
    print("dicom_file_count_matches_metadata:", summary["dicom_file_count_matches_metadata"])
    print("public_metadata_missing:", summary["public_metadata_missing"])
    print("public_metadata_absolute_path_hits:", summary["public_metadata_absolute_path_hits"])
    print("ready_for_documentation_finalization:", summary["ready_for_documentation_finalization"])
    print()
    print("[COUNTS BY CATEGORY]")
    for k, v in sorted(summary["counts_by_category"].items()):
        print(k + ":", v)
    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
