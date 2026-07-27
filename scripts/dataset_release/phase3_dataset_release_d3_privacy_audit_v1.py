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

INTERNAL_AUDIT_DIR = RELEASE_ROOT / "internal_audit"
DOCUMENTATION_DIR = RELEASE_ROOT / "documentation"


REPORT_ISSUES_CSV = INTERNAL_AUDIT_DIR / "report_privacy_issues.csv"
DICOM_ISSUES_CSV = INTERNAL_AUDIT_DIR / "dicom_privacy_issues.csv"
SUMMARY_JSON = INTERNAL_AUDIT_DIR / "privacy_audit_summary.json"
DEID_SUMMARY_DRAFT = DOCUMENTATION_DIR / "deidentification_summary_draft.json"


# Do not write matched raw text into CSV.
# Only pattern names, counts, line numbers, and short SHA hashes are recorded.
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


# DICOM tags that should not retain direct identifiers.
# Values are intentionally not exported.
DICOM_SENSITIVE_KEYWORDS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "EthnicGroup",
    "Occupation",
    "AdditionalPatientHistory",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PhysiciansOfRecord",
    "PerformingPhysicianName",
    "OperatorsName",
    "AdmittingDiagnosesDescription",
    "AccessionNumber",
    "StudyID",
    "StudyDate",
    "StudyTime",
    "SeriesDate",
    "SeriesTime",
    "AcquisitionDate",
    "AcquisitionTime",
    "ContentDate",
    "ContentTime",
    "InstanceCreationDate",
    "InstanceCreationTime",
    "DeviceSerialNumber",
    "ProtocolName",
    "RequestedProcedureDescription",
    "ScheduledProcedureStepDescription",
]


def sha12(text):
    return hashlib.sha256(str(text).encode("utf-8", errors="ignore")).hexdigest()[:12]


def clean_bool(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    return s in {"true", "1", "yes"}


def safe_len(value):
    try:
        return len(str(value))
    except Exception:
        return 0


def is_empty_value(value):
    if value is None:
        return True
    s = str(value).strip()
    if not s:
        return True
    if s.lower() in {"none", "null", "nan"}:
        return True
    return False


def iter_text_lines(path):
    try:
        txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        txt = Path(path).read_text(errors="ignore")

    for i, line in enumerate(txt.splitlines(), start=1):
        yield i, line


def audit_reports(inventory_df):
    issues = []
    files_checked = 0

    compiled = [
        {
            **p,
            "compiled": re.compile(p["regex"], flags=re.IGNORECASE),
        }
        for p in REPORT_PATTERNS
    ]

    for _, row in inventory_df.iterrows():
        case_key = str(row["case_key"])
        report_path = str(row.get("source_report_txt_path", "")).strip()

        if not report_path:
            issues.append({
                "case_key": case_key,
                "file_type": "report_txt",
                "relative_or_source_path": "",
                "issue_type": "missing_report_path",
                "pattern_name": "",
                "severity": "high",
                "line_number": "",
                "match_count": "",
                "redacted_match_hash": "",
                "raw_value_exported": False,
            })
            continue

        p = Path(report_path)

        if not p.exists():
            issues.append({
                "case_key": case_key,
                "file_type": "report_txt",
                "relative_or_source_path": str(p),
                "issue_type": "report_file_not_found",
                "pattern_name": "",
                "severity": "high",
                "line_number": "",
                "match_count": "",
                "redacted_match_hash": "",
                "raw_value_exported": False,
            })
            continue

        files_checked += 1

        for line_no, line in iter_text_lines(p):
            for pat in compiled:
                matches = list(pat["compiled"].finditer(line))
                if not matches:
                    continue

                # Store only hashes of matched strings, never the raw matched text.
                match_hashes = sorted({sha12(m.group(0)) for m in matches})

                issues.append({
                    "case_key": case_key,
                    "file_type": "report_txt",
                    "relative_or_source_path": str(p),
                    "issue_type": "possible_phi_pattern",
                    "pattern_name": pat["pattern_name"],
                    "severity": pat["severity"],
                    "line_number": int(line_no),
                    "match_count": int(len(matches)),
                    "redacted_match_hash": "|".join(match_hashes),
                    "raw_value_exported": False,
                })

    return files_checked, issues


def get_dicom_files(series_path):
    p = Path(series_path)

    if not p.exists():
        return []

    if p.is_file():
        return [p]

    files = []
    for x in p.rglob("*"):
        if x.is_file():
            files.append(x)

    return sorted(files)


def load_pydicom():
    try:
        import pydicom
        return pydicom, None
    except Exception as e:
        return None, str(e)


def audit_dicom_files(inventory_df, max_files=0, sample_per_case=0, progress_every=1000):
    pydicom, import_error = load_pydicom()

    if pydicom is None:
        return {
            "pydicom_available": False,
            "pydicom_import_error": import_error,
            "files_checked": 0,
            "issues": [
                {
                    "case_key": "",
                    "file_type": "dicom",
                    "relative_or_source_path": "",
                    "issue_type": "pydicom_not_available",
                    "tag": "",
                    "keyword": "",
                    "severity": "high",
                    "value_present": "",
                    "value_length": "",
                    "value_hash": "",
                    "raw_value_exported": False,
                }
            ],
        }

    issues = []
    files_checked = 0
    files_seen = 0

    for _, row in inventory_df.iterrows():
        case_key = str(row["case_key"])
        dicom_path = str(row.get("source_dicom_path", "")).strip()

        if not dicom_path:
            issues.append({
                "case_key": case_key,
                "file_type": "dicom",
                "relative_or_source_path": "",
                "issue_type": "missing_dicom_path",
                "tag": "",
                "keyword": "",
                "severity": "high",
                "value_present": "",
                "value_length": "",
                "value_hash": "",
                "raw_value_exported": False,
            })
            continue

        files = get_dicom_files(dicom_path)

        if not files:
            issues.append({
                "case_key": case_key,
                "file_type": "dicom",
                "relative_or_source_path": dicom_path,
                "issue_type": "no_dicom_files_found",
                "tag": "",
                "keyword": "",
                "severity": "high",
                "value_present": "",
                "value_length": "",
                "value_hash": "",
                "raw_value_exported": False,
            })
            continue

        if sample_per_case and sample_per_case > 0 and len(files) > sample_per_case:
            if sample_per_case == 1:
                files = [files[len(files) // 2]]
            elif sample_per_case == 2:
                files = [files[0], files[-1]]
            else:
                mid = files[len(files) // 2]
                files = [files[0], mid, files[-1]][:sample_per_case]

        for f in files:
            files_seen += 1

            if max_files and max_files > 0 and files_checked >= max_files:
                break

            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            except Exception as e:
                issues.append({
                    "case_key": case_key,
                    "file_type": "dicom",
                    "relative_or_source_path": str(f),
                    "issue_type": "dicom_read_error",
                    "tag": "",
                    "keyword": "",
                    "severity": "medium",
                    "value_present": "",
                    "value_length": "",
                    "value_hash": sha12(str(e)),
                    "raw_value_exported": False,
                })
                continue

            files_checked += 1

            if progress_every and files_checked % progress_every == 0:
                print(f"[DICOM AUDIT] checked {files_checked} files")

            # Sensitive tags
            for keyword in DICOM_SENSITIVE_KEYWORDS:
                if keyword not in ds:
                    continue

                value = getattr(ds, keyword, None)
                if is_empty_value(value):
                    continue

                issues.append({
                    "case_key": case_key,
                    "file_type": "dicom",
                    "relative_or_source_path": str(f),
                    "issue_type": "sensitive_dicom_tag_has_value",
                    "tag": str(ds.data_element(keyword).tag),
                    "keyword": keyword,
                    "severity": "high",
                    "value_present": True,
                    "value_length": safe_len(value),
                    "value_hash": sha12(value),
                    "raw_value_exported": False,
                })

            # Private tags
            private_count = 0
            for elem in ds.iterall():
                try:
                    if elem.tag.is_private:
                        private_count += 1
                except Exception:
                    pass

            if private_count > 0:
                issues.append({
                    "case_key": case_key,
                    "file_type": "dicom",
                    "relative_or_source_path": str(f),
                    "issue_type": "private_dicom_tags_present",
                    "tag": "",
                    "keyword": "PRIVATE_TAGS",
                    "severity": "medium",
                    "value_present": True,
                    "value_length": int(private_count),
                    "value_hash": "",
                    "raw_value_exported": False,
                })

            # BurnedInAnnotation
            burned = getattr(ds, "BurnedInAnnotation", None)
            if burned is not None and str(burned).strip().upper() not in {"NO", ""}:
                issues.append({
                    "case_key": case_key,
                    "file_type": "dicom",
                    "relative_or_source_path": str(f),
                    "issue_type": "burned_in_annotation_not_no",
                    "tag": "(0028,0301)",
                    "keyword": "BurnedInAnnotation",
                    "severity": "high",
                    "value_present": True,
                    "value_length": safe_len(burned),
                    "value_hash": sha12(burned),
                    "raw_value_exported": False,
                })

        if max_files and max_files > 0 and files_checked >= max_files:
            break

    return {
        "pydicom_available": True,
        "pydicom_import_error": None,
        "files_checked": int(files_checked),
        "files_seen_before_limits": int(files_seen),
        "issues": issues,
    }


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-dicom-files", type=int, default=0, help="0 means audit all DICOM files.")
    parser.add_argument("--sample-dicom-per-case", type=int, default=0, help="0 means all files per case.")
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    INTERNAL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENTATION_DIR.mkdir(parents=True, exist_ok=True)

    if not INTERNAL_INVENTORY.exists():
        raise FileNotFoundError(INTERNAL_INVENTORY)

    inventory_df = pd.read_csv(INTERNAL_INVENTORY)

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_files_checked, report_issues = audit_reports(inventory_df)

    dicom_result = audit_dicom_files(
        inventory_df=inventory_df,
        max_files=args.max_dicom_files,
        sample_per_case=args.sample_dicom_per_case,
        progress_every=args.progress_every,
    )

    dicom_issues = dicom_result["issues"]

    report_fields = [
        "case_key",
        "file_type",
        "relative_or_source_path",
        "issue_type",
        "pattern_name",
        "severity",
        "line_number",
        "match_count",
        "redacted_match_hash",
        "raw_value_exported",
    ]

    dicom_fields = [
        "case_key",
        "file_type",
        "relative_or_source_path",
        "issue_type",
        "tag",
        "keyword",
        "severity",
        "value_present",
        "value_length",
        "value_hash",
        "raw_value_exported",
    ]

    write_csv(REPORT_ISSUES_CSV, report_issues, report_fields)
    write_csv(DICOM_ISSUES_CSV, dicom_issues, dicom_fields)

    report_issue_counts = {}
    for x in report_issues:
        report_issue_counts[x["issue_type"]] = report_issue_counts.get(x["issue_type"], 0) + 1

    dicom_issue_counts = {}
    for x in dicom_issues:
        dicom_issue_counts[x["issue_type"]] = dicom_issue_counts.get(x["issue_type"], 0) + 1

    high_report_issues = [x for x in report_issues if x.get("severity") == "high"]
    high_dicom_issues = [x for x in dicom_issues if x.get("severity") == "high"]

    summary = {
        "status": "ok",
        "step": "D3_privacy_audit",
        "language_policy": "All generated audit and documentation files are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "release_root": str(RELEASE_ROOT),
        "started_at": started_at,
        "audit_scope": {
            "report_text_files": "all available de-identified report text files listed in the internal inventory",
            "dicom_files": "all available de-identified DICOM files unless max or sampling options were used",
            "max_dicom_files": int(args.max_dicom_files),
            "sample_dicom_per_case": int(args.sample_dicom_per_case),
        },
        "privacy_note": "Raw matched values are not exported in audit CSV files. Only pattern names, counts, line numbers, tags, lengths, and short SHA-256 hashes are stored.",
        "report_audit": {
            "files_checked": int(report_files_checked),
            "issues_count": int(len(report_issues)),
            "high_severity_issues_count": int(len(high_report_issues)),
            "issue_counts_by_type": report_issue_counts,
            "issues_csv": str(REPORT_ISSUES_CSV),
        },
        "dicom_audit": {
            "pydicom_available": bool(dicom_result["pydicom_available"]),
            "pydicom_import_error": dicom_result.get("pydicom_import_error"),
            "files_checked": int(dicom_result.get("files_checked", 0)),
            "issues_count": int(len(dicom_issues)),
            "high_severity_issues_count": int(len(high_dicom_issues)),
            "issue_counts_by_type": dicom_issue_counts,
            "issues_csv": str(DICOM_ISSUES_CSV),
        },
        "release_readiness_interpretation": {
            "ready_for_file_copy": bool(len(high_report_issues) == 0 and len(high_dicom_issues) == 0 and dicom_result["pydicom_available"]),
            "requires_review_before_public_release": True,
            "reason": "This is an automated privacy audit. Public release still requires institutional, ethical, legal, and manual privacy review.",
        },
        "outputs": {
            "summary": str(SUMMARY_JSON),
            "report_privacy_issues": str(REPORT_ISSUES_CSV),
            "dicom_privacy_issues": str(DICOM_ISSUES_CSV),
            "deidentification_summary_draft": str(DEID_SUMMARY_DRAFT),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    deid_summary = {
        "document_name": "De-identification summary draft",
        "dataset_name": "HRCT Structured Weak Labels v1",
        "version": "1.0.0-rc1",
        "status": "draft_not_public_release_approval",
        "summary": "The release candidate is based on de-identified HRCT DICOM series and de-identified report text files. This automated audit checks common direct identifiers in report text and DICOM metadata.",
        "report_text_audit": summary["report_audit"],
        "dicom_metadata_audit": summary["dicom_audit"],
        "limitations": [
            "Automated regular-expression report audit cannot guarantee removal of all possible identifiers.",
            "DICOM metadata audit does not inspect pixel data for burned-in text unless explicit metadata flags are present.",
            "Manual review and institutional approval are required before public release.",
            "Private DICOM tags require review or removal before any public release.",
        ],
        "public_release_status": "not_approved_for_public_distribution",
    }

    DEID_SUMMARY_DRAFT.write_text(
        json.dumps(deid_summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("[DONE] D3 privacy audit")
    print("report_files_checked:", summary["report_audit"]["files_checked"])
    print("report_issues_count:", summary["report_audit"]["issues_count"])
    print("report_high_severity_issues_count:", summary["report_audit"]["high_severity_issues_count"])
    print("dicom_pydicom_available:", summary["dicom_audit"]["pydicom_available"])
    print("dicom_files_checked:", summary["dicom_audit"]["files_checked"])
    print("dicom_issues_count:", summary["dicom_audit"]["issues_count"])
    print("dicom_high_severity_issues_count:", summary["dicom_audit"]["high_severity_issues_count"])
    print("ready_for_file_copy:", summary["release_readiness_interpretation"]["ready_for_file_copy"])
    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
