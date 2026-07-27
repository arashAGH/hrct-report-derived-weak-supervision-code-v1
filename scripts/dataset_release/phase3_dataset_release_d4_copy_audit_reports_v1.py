from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime

import pandas as pd


PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

INTERNAL_INVENTORY = RELEASE_ROOT / "internal_audit" / "dataset_release_inventory_internal.csv"

REPORTS_OUT_DIR = RELEASE_ROOT / "reports_txt"
METADATA_DIR = RELEASE_ROOT / "metadata"
INTERNAL_AUDIT_DIR = RELEASE_ROOT / "internal_audit"
DOCUMENTATION_DIR = RELEASE_ROOT / "documentation"

REPORT_PATHS_CSV = METADATA_DIR / "report_paths.csv"
DATASET_MANIFEST_CSV = METADATA_DIR / "dataset_manifest.csv"

COPY_MANIFEST_CSV = INTERNAL_AUDIT_DIR / "d4_report_copy_manifest.csv"
REPORT_ISSUES_CSV = INTERNAL_AUDIT_DIR / "d4_release_report_privacy_issues.csv"
SUMMARY_JSON = INTERNAL_AUDIT_DIR / "d4_release_report_audit_summary.json"
DEID_SUMMARY_DRAFT = DOCUMENTATION_DIR / "deidentification_summary_draft.json"


REPORT_PATTERNS = [
    {
        "pattern_name": "email_address",
        "regex": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "severity": "high",
    },
    {
        "pattern_name": "phone_like_number",
        "regex": r"(?<!\d)(?:\+?\d[\d\-\s().]{7,}\d)(?!\d)",
        "severity": "medium",
    },
    {
        "pattern_name": "long_numeric_identifier",
        "regex": r"(?<!\d)\d{8,}(?!\d)",
        "severity": "medium",
    },
    {
        "pattern_name": "date_iso_or_slash",
        "regex": r"\b(?:19|20)\d{2}[-/\.](?:0?[1-9]|1[0-2])[-/\.](?:0?[1-9]|[12]\d|3[01])\b|\b(?:0?[1-9]|[12]\d|3[01])[-/\.](?:0?[1-9]|1[0-2])[-/\.](?:19|20)\d{2}\b",
        "severity": "medium",
    },
    {
        "pattern_name": "mrn_accession_keyword",
        "regex": r"\b(?:MRN|Medical Record|Accession|Patient ID|PatientID|National ID|ID No|File No)\b",
        "severity": "high",
    },
    {
        "pattern_name": "physician_keyword",
        "regex": r"\b(?:Dr\.|Doctor|Referring Physician|Radiologist|Reported by|Interpreted by)\b",
        "severity": "medium",
    },
]


def sha12(text):
    return hashlib.sha256(str(text).encode("utf-8", errors="ignore")).hexdigest()[:12]


def read_text_safe(path):
    p = Path(path)
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return p.read_text(errors="ignore")


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def audit_report_file(case_key, report_path):
    issues = []

    compiled = [
        {
            **p,
            "compiled": re.compile(p["regex"], flags=re.IGNORECASE),
        }
        for p in REPORT_PATTERNS
    ]

    try:
        text = read_text_safe(report_path)
    except Exception as e:
        issues.append({
            "case_key": case_key,
            "report_txt_path": str(report_path),
            "issue_type": "report_read_error",
            "pattern_name": "",
            "severity": "high",
            "line_number": "",
            "match_count": "",
            "redacted_match_hash": sha12(str(e)),
            "raw_value_exported": False,
        })
        return issues

    for line_no, line in enumerate(text.splitlines(), start=1):
        for pat in compiled:
            matches = list(pat["compiled"].finditer(line))
            if not matches:
                continue

            # Store hashes only. Never export raw matched text.
            match_hashes = sorted({sha12(m.group(0)) for m in matches})

            issues.append({
                "case_key": case_key,
                "report_txt_path": str(report_path),
                "issue_type": "possible_phi_pattern",
                "pattern_name": pat["pattern_name"],
                "severity": pat["severity"],
                "line_number": int(line_no),
                "match_count": int(len(matches)),
                "redacted_match_hash": "|".join(match_hashes),
                "raw_value_exported": False,
            })

    return issues


def copy_report_text(case_key, source_path, output_path, overwrite=True):
    src = Path(source_path)

    if not src.exists():
        return {
            "status": "failed",
            "error": "source_report_not_found",
            "bytes_written": 0,
            "source_sha256": "",
            "release_sha256": "",
        }

    if output_path.exists() and not overwrite:
        release_text = read_text_safe(output_path)
        return {
            "status": "skipped_existing",
            "error": "",
            "bytes_written": output_path.stat().st_size,
            "source_sha256": "",
            "release_sha256": hashlib.sha256(release_text.encode("utf-8", errors="ignore")).hexdigest(),
        }

    text = read_text_safe(src)

    # Normalize line endings and guarantee UTF-8 output.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")

    return {
        "status": "written",
        "error": "",
        "bytes_written": output_path.stat().st_size,
        "source_sha256": hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest(),
        "release_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }


def update_report_metadata(cases):
    report_rows = []
    for case_key in cases:
        report_rows.append({
            "case_key": case_key,
            "report_txt_path": f"reports_txt/{case_key}.txt",
        })

    report_paths_df = pd.DataFrame(report_rows)
    report_paths_df.to_csv(REPORT_PATHS_CSV, index=False)

    if not DATASET_MANIFEST_CSV.exists():
        raise FileNotFoundError(DATASET_MANIFEST_CSV)

    manifest = pd.read_csv(DATASET_MANIFEST_CSV)

    if "case_key" not in manifest.columns:
        raise RuntimeError("dataset_manifest.csv is missing required column: case_key")

    if "report_txt_path" in manifest.columns:
        manifest = manifest.drop(columns=["report_txt_path"])

    manifest = manifest.merge(report_paths_df, on="case_key", how="left")

    preferred = [
        "case_key",
        "split",
        "sex",
        "age_group",
        "has_deidentified_report_txt",
        "has_deidentified_dicom",
        "n_dicom_files",
        "report_txt_path",
        "dicom_series_path",
    ]

    remaining = [c for c in manifest.columns if c not in preferred]
    manifest = manifest[preferred + remaining]

    manifest.to_csv(DATASET_MANIFEST_CSV, index=False)

    return {
        "report_paths_rows": int(len(report_paths_df)),
        "dataset_manifest_rows": int(len(manifest)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-every", type=int, default=250)
    args = parser.parse_args()

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    REPORTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERNAL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENTATION_DIR.mkdir(parents=True, exist_ok=True)

    if not INTERNAL_INVENTORY.exists():
        raise FileNotFoundError(INTERNAL_INVENTORY)

    inv = pd.read_csv(INTERNAL_INVENTORY)

    required = ["case_key", "source_report_txt_path"]
    missing = [c for c in required if c not in inv.columns]
    if missing:
        raise RuntimeError(f"Missing required columns in internal inventory: {missing}")

    inv = inv.drop_duplicates(subset=["case_key"]).reset_index(drop=True)

    copy_rows = []
    issues = []

    files_attempted = 0
    files_written = 0
    files_skipped_existing = 0
    files_failed = 0
    total_bytes_written = 0

    case_keys = []

    for _, row in inv.iterrows():
        case_key = str(row["case_key"]).strip()
        source_report = str(row["source_report_txt_path"]).strip()
        release_report = REPORTS_OUT_DIR / f"{case_key}.txt"
        release_relpath = str(release_report.relative_to(RELEASE_ROOT))

        case_keys.append(case_key)
        files_attempted += 1

        result = copy_report_text(
            case_key=case_key,
            source_path=source_report,
            output_path=release_report,
            overwrite=args.overwrite,
        )

        if result["status"] == "written":
            files_written += 1
        elif result["status"] == "skipped_existing":
            files_skipped_existing += 1
        else:
            files_failed += 1

        total_bytes_written += int(result["bytes_written"])

        copy_rows.append({
            "case_key": case_key,
            "source_report_txt_path": source_report,
            "release_report_txt_path": release_relpath,
            "status": result["status"],
            "bytes_written": int(result["bytes_written"]),
            "source_sha256": result["source_sha256"],
            "release_sha256": result["release_sha256"],
            "error": result["error"],
        })

        if release_report.exists():
            issues.extend(
                audit_report_file(
                    case_key=case_key,
                    report_path=release_report,
                )
            )

        if args.progress_every and files_attempted % args.progress_every == 0:
            print(f"[D4 REPORT COPY/AUDIT] files_attempted={files_attempted} issues={len(issues)}")

    metadata_update = update_report_metadata(case_keys)

    copy_fields = [
        "case_key",
        "source_report_txt_path",
        "release_report_txt_path",
        "status",
        "bytes_written",
        "source_sha256",
        "release_sha256",
        "error",
    ]

    issue_fields = [
        "case_key",
        "report_txt_path",
        "issue_type",
        "pattern_name",
        "severity",
        "line_number",
        "match_count",
        "redacted_match_hash",
        "raw_value_exported",
    ]

    write_csv(COPY_MANIFEST_CSV, copy_rows, copy_fields)
    write_csv(REPORT_ISSUES_CSV, issues, issue_fields)

    issue_counts = {}
    severity_counts = {}

    for x in issues:
        issue_counts[x["issue_type"]] = issue_counts.get(x["issue_type"], 0) + 1
        severity_counts[x["severity"]] = severity_counts.get(x["severity"], 0) + 1

    high_issues = [x for x in issues if x.get("severity") == "high"]

    copied_files_found = len(list(REPORTS_OUT_DIR.glob("CASE_*.txt")))

    summary = {
        "status": "ok",
        "step": "D4_copy_and_audit_release_reports",
        "language_policy": "All generated audit and documentation files are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "release_root": str(RELEASE_ROOT),
        "started_at": started_at,
        "reports_output_dir": str(REPORTS_OUT_DIR),
        "cases_in_internal_inventory": int(len(inv)),
        "files_attempted": int(files_attempted),
        "files_written": int(files_written),
        "files_skipped_existing": int(files_skipped_existing),
        "files_failed": int(files_failed),
        "copied_report_files_found": int(copied_files_found),
        "total_bytes_written": int(total_bytes_written),
        "issues_count": int(len(issues)),
        "high_severity_issues_count": int(len(high_issues)),
        "issue_counts_by_type": issue_counts,
        "severity_counts": severity_counts,
        "metadata_update": metadata_update,
        "ready_for_next_step": bool(
            files_failed == 0
            and len(high_issues) == 0
            and copied_files_found == len(inv)
            and metadata_update["report_paths_rows"] == len(inv)
            and metadata_update["dataset_manifest_rows"] == len(inv)
        ),
        "privacy_note": "No raw matched report text is exported in audit outputs.",
        "public_release_status": "release_candidate_only_not_publicly_approved",
        "outputs": {
            "summary": str(SUMMARY_JSON),
            "copy_manifest": str(COPY_MANIFEST_CSV),
            "report_privacy_issues": str(REPORT_ISSUES_CSV),
            "report_paths_csv": str(REPORT_PATHS_CSV),
            "dataset_manifest_csv": str(DATASET_MANIFEST_CSV),
            "deidentification_summary_draft": str(DEID_SUMMARY_DRAFT),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    deid_summary = {}
    if DEID_SUMMARY_DRAFT.exists():
        try:
            deid_summary = json.loads(DEID_SUMMARY_DRAFT.read_text(encoding="utf-8"))
        except Exception:
            deid_summary = {}

    if not deid_summary:
        deid_summary = {
            "document_name": "De-identification summary draft",
            "dataset_name": "HRCT Structured Weak Labels v1",
            "version": "1.0.0-rc1",
            "status": "draft_not_public_release_approval",
        }

    deid_summary["release_report_text_audit"] = {
        "report_files_expected": int(len(inv)),
        "report_files_found": int(copied_files_found),
        "issues_count": int(len(issues)),
        "high_severity_issues_count": int(len(high_issues)),
        "ready_for_release_candidate_file_packaging": bool(summary["ready_for_next_step"]),
        "privacy_note": "Automated report audit stores only pattern names, counts, line numbers, and hashes. Raw matched text is not exported.",
    }

    limitations = deid_summary.get("limitations", [])
    extra_limitations = [
        "Automated regular-expression report audit cannot guarantee removal of all possible identifiers.",
        "Public release still requires institutional, ethical, legal, and manual privacy review.",
    ]
    for item in extra_limitations:
        if item not in limitations:
            limitations.append(item)

    deid_summary["limitations"] = limitations
    deid_summary["public_release_status"] = "not_approved_for_public_distribution"

    DEID_SUMMARY_DRAFT.write_text(
        json.dumps(deid_summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("[DONE] D4 copy and audit release reports")
    print("cases_in_internal_inventory:", summary["cases_in_internal_inventory"])
    print("files_attempted:", summary["files_attempted"])
    print("files_written:", summary["files_written"])
    print("files_skipped_existing:", summary["files_skipped_existing"])
    print("files_failed:", summary["files_failed"])
    print("copied_report_files_found:", summary["copied_report_files_found"])
    print("issues_count:", summary["issues_count"])
    print("high_severity_issues_count:", summary["high_severity_issues_count"])
    print("ready_for_next_step:", summary["ready_for_next_step"])
    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
