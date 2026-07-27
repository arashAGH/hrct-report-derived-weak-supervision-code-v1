from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json
from datetime import datetime
import pandas as pd

PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

META = RELEASE_ROOT / "metadata"
DOC = RELEASE_ROOT / "documentation"
MANIFESTS = RELEASE_ROOT / "manifests"
REPORTS = RELEASE_ROOT / "reports_txt"
DICOM = RELEASE_ROOT / "dicom_deidentified"
AUDIT = RELEASE_ROOT / "internal_audit"

OUT_SUMMARY = AUDIT / "d7_final_package_validation_summary.json"
OUT_ISSUES = AUDIT / "d7_final_package_validation_issues.csv"

REQUIRED_DIRS = [
    "metadata",
    "documentation",
    "manifests",
    "reports_txt",
    "dicom_deidentified",
    "internal_audit"
]

REQUIRED_FILES = [
    "README.md",
    "metadata/cases.csv",
    "metadata/dataset_manifest.csv",
    "metadata/dicom_series_paths.csv",
    "metadata/labels_structured.csv",
    "metadata/report_paths.csv",
    "metadata/splits.csv",
    "documentation/data_dictionary.csv",
    "documentation/dataset_card.md",
    "documentation/deidentification_summary.json",
    "documentation/file_structure.md",
    "documentation/finding_schema.json",
    "documentation/label_statistics.csv",
    "documentation/license_and_access_note.txt",
    "documentation/release_notes_v1_0_0_rc1.md",
    "manifests/file_inventory.csv",
    "manifests/file_checksums_sha256.csv"
]

AUDIT_SUMMARIES = {
    "d3c": AUDIT / "d3c_release_dicom_privacy_audit_summary.json",
    "d4": AUDIT / "d4_release_report_audit_summary.json",
    "d5": AUDIT / "d5_checksum_summary.json",
    "d6": AUDIT / "d6_documentation_summary.json"
}

PUBLIC_TEXT_FILES = [
    RELEASE_ROOT / "README.md",
    DOC / "dataset_card.md",
    DOC / "file_structure.md",
    DOC / "license_and_access_note.txt",
    DOC / "release_notes_v1_0_0_rc1.md",
    META / "cases.csv",
    META / "dataset_manifest.csv",
    META / "dicom_series_paths.csv",
    META / "labels_structured.csv",
    META / "report_paths.csv",
    META / "splits.csv",
    DOC / "data_dictionary.csv",
    DOC / "label_statistics.csv"
]

BAD_LOCAL_TOKENS = [
    "/Users/",
    "faze1",
    "phaze2",
    "phaze3",
    "Desktop/image process"
]

def load_json(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

def add_issue(rows, severity, issue_type, path, note):
    rows.append({
        "severity": severity,
        "issue_type": issue_type,
        "path": str(path),
        "note": note
    })

def count_files(root, suffix=None):
    if not root.exists():
        return 0
    if suffix is None:
        return sum(1 for p in root.rglob("*") if p.is_file())
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() == suffix)

def contains_local_path(path):
    if not path.exists():
        return False
    txt = path.read_text(encoding="utf-8", errors="ignore")
    return any(tok in txt for tok in BAD_LOCAL_TOKENS)

def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    issues = []

    for d in REQUIRED_DIRS:
        p = RELEASE_ROOT / d
        if not p.exists() or not p.is_dir():
            add_issue(issues, "high", "required_directory_missing", p, "Required directory is missing.")

    for f in REQUIRED_FILES:
        p = RELEASE_ROOT / f
        if not p.exists() or not p.is_file():
            add_issue(issues, "high", "required_file_missing", p, "Required file is missing.")

    manifest_path = META / "dataset_manifest.csv"
    labels_path = META / "labels_structured.csv"
    checksums_path = MANIFESTS / "file_checksums_sha256.csv"
    inventory_path = MANIFESTS / "file_inventory.csv"

    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    labels = pd.read_csv(labels_path) if labels_path.exists() else pd.DataFrame()
    checksums = pd.read_csv(checksums_path) if checksums_path.exists() else pd.DataFrame()
    inventory = pd.read_csv(inventory_path) if inventory_path.exists() else pd.DataFrame()

    case_count = int(len(manifest))
    label_rows = int(len(labels))

    if case_count == 0:
        add_issue(issues, "high", "dataset_manifest_empty", manifest_path, "dataset_manifest.csv is empty or missing.")

    if label_rows != case_count:
        add_issue(issues, "high", "label_rows_do_not_match_cases", labels_path, f"labels rows={label_rows}, cases={case_count}")

    if "case_key" in manifest.columns and manifest["case_key"].duplicated().any():
        add_issue(issues, "high", "duplicate_case_key_in_manifest", manifest_path, "Duplicate case_key values found.")

    if "case_key" in labels.columns and labels["case_key"].duplicated().any():
        add_issue(issues, "high", "duplicate_case_key_in_labels", labels_path, "Duplicate case_key values found in labels.")

    expected_reports = case_count if "report_txt_path" in manifest.columns else 0
    expected_dicoms = int(pd.to_numeric(manifest.get("n_dicom_files", pd.Series(dtype=int)), errors="coerce").fillna(0).sum()) if case_count else 0

    found_reports = count_files(REPORTS, ".txt")
    found_dicoms = count_files(DICOM, ".dcm")

    if found_reports != expected_reports:
        add_issue(issues, "high", "report_file_count_mismatch", REPORTS, f"found={found_reports}, expected={expected_reports}")

    if found_dicoms != expected_dicoms:
        add_issue(issues, "high", "dicom_file_count_mismatch", DICOM, f"found={found_dicoms}, expected={expected_dicoms}")

    public_metadata_bad_paths = []
    for p in PUBLIC_TEXT_FILES:
        if contains_local_path(p):
            public_metadata_bad_paths.append(str(p.relative_to(RELEASE_ROOT)))
            add_issue(issues, "high", "local_absolute_path_in_public_file", p, "Public-facing file contains local path token.")

    d3c = load_json(AUDIT_SUMMARIES["d3c"])
    d4 = load_json(AUDIT_SUMMARIES["d4"])
    d5 = load_json(AUDIT_SUMMARIES["d5"])
    d6 = load_json(AUDIT_SUMMARIES["d6"])

    audit_flags = {
        "d3c_release_dicom_ready": bool(d3c.get("ready_for_release_candidate_file_packaging", False)),
        "d4_reports_ready": bool(d4.get("ready_for_next_step", False)),
        "d5_checksums_ready": bool(d5.get("ready_for_documentation_finalization", False)),
        "d6_docs_ready": bool(d6.get("ready_for_final_package_validation", False))
    }

    for name, ok in audit_flags.items():
        if not ok:
            add_issue(issues, "high", "previous_audit_not_ready", name, "A previous required audit summary is not ready.")

    checksum_rows = int(len(checksums))
    inventory_rows = int(len(inventory))

    if checksum_rows == 0:
        add_issue(issues, "high", "checksum_manifest_empty", checksums_path, "Checksum manifest is empty or missing.")

    if inventory_rows == 0:
        add_issue(issues, "high", "file_inventory_empty", inventory_path, "File inventory is empty or missing.")

    if checksum_rows != inventory_rows:
        add_issue(issues, "medium", "checksum_inventory_row_mismatch", MANIFESTS, f"checksums={checksum_rows}, inventory={inventory_rows}")

    high_issues = [x for x in issues if x["severity"] == "high"]
    medium_issues = [x for x in issues if x["severity"] == "medium"]

    issues_df = pd.DataFrame(issues, columns=["severity", "issue_type", "path", "note"])
    issues_df.to_csv(OUT_ISSUES, index=False)

    summary = {
        "status": "ok",
        "step": "D7_final_package_validation",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "validated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "release_root": str(RELEASE_ROOT),
        "case_count": case_count,
        "label_rows": label_rows,
        "expected_report_files": int(expected_reports),
        "found_report_files": int(found_reports),
        "expected_dicom_files": int(expected_dicoms),
        "found_dicom_files": int(found_dicoms),
        "checksum_rows": checksum_rows,
        "inventory_rows": inventory_rows,
        "audit_flags": audit_flags,
        "public_metadata_bad_path_files": public_metadata_bad_paths,
        "issues_count": int(len(issues)),
        "high_issues_count": int(len(high_issues)),
        "medium_issues_count": int(len(medium_issues)),
        "final_release_candidate_ready": bool(len(high_issues) == 0),
        "public_release_status": "not_approved_for_public_distribution",
        "important_limitations": [
            "This is a release candidate, not a public release.",
            "Public distribution requires institutional, ethical, legal, licensing, and manual privacy review.",
            "Pixel-level burned-in text requires manual or visual review before public release.",
            "internal_audit is not intended for public release unless explicitly reviewed and approved.",
            "Labels are report-derived weak or silver labels."
        ],
        "outputs": {
            "summary": str(OUT_SUMMARY),
            "issues": str(OUT_ISSUES)
        }
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[DONE] D7 final package validation")
    print("case_count:", summary["case_count"])
    print("label_rows:", summary["label_rows"])
    print("found_report_files:", summary["found_report_files"])
    print("expected_report_files:", summary["expected_report_files"])
    print("found_dicom_files:", summary["found_dicom_files"])
    print("expected_dicom_files:", summary["expected_dicom_files"])
    print("checksum_rows:", summary["checksum_rows"])
    print("inventory_rows:", summary["inventory_rows"])
    print("audit_flags:", summary["audit_flags"])
    print("public_metadata_bad_path_files:", summary["public_metadata_bad_path_files"])
    print("issues_count:", summary["issues_count"])
    print("high_issues_count:", summary["high_issues_count"])
    print("medium_issues_count:", summary["medium_issues_count"])
    print("final_release_candidate_ready:", summary["final_release_candidate_ready"])
    print("summary:", OUT_SUMMARY)
    print("issues:", OUT_ISSUES)

if __name__ == "__main__":
    main()
