from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import argparse
import csv
import json
from datetime import datetime

import pandas as pd


PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

DATASET_MANIFEST = RELEASE_ROOT / "metadata" / "dataset_manifest.csv"
DICOM_SERIES_PATHS = RELEASE_ROOT / "metadata" / "dicom_series_paths.csv"

INTERNAL_AUDIT_DIR = RELEASE_ROOT / "internal_audit"
DOCUMENTATION_DIR = RELEASE_ROOT / "documentation"

AUDIT_SUMMARY_JSON = INTERNAL_AUDIT_DIR / "d3c_release_dicom_privacy_audit_summary.json"
AUDIT_ISSUES_CSV = INTERNAL_AUDIT_DIR / "d3c_release_dicom_privacy_issues.csv"
AUDIT_PER_CASE_CSV = INTERNAL_AUDIT_DIR / "d3c_release_dicom_audit_per_case.csv"
DEID_SUMMARY_DRAFT = DOCUMENTATION_DIR / "deidentification_summary_draft.json"


SENSITIVE_KEYWORDS_SHOULD_BE_EMPTY = [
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
    "PatientAge",
    "PatientSex",
]


def load_pydicom():
    try:
        import pydicom
        return pydicom
    except Exception as e:
        raise RuntimeError(f"pydicom is required for this step: {e}")


def is_empty_value(value):
    if value is None:
        return True

    s = str(value).strip()
    if not s:
        return True
    if s.lower() in {"none", "null", "nan"}:
        return True

    return False


def safe_len(value):
    try:
        return len(str(value))
    except Exception:
        return 0


def list_dicom_files(path):
    p = Path(path)

    if not p.exists():
        return []

    if p.is_file():
        return [p]

    return sorted([x for x in p.rglob("*") if x.is_file()])


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def add_issue(issues, case_key, dicom_path, issue_type, keyword="", tag="", severity="high", note=""):
    issues.append({
        "case_key": case_key,
        "dicom_path": str(dicom_path),
        "issue_type": issue_type,
        "keyword": keyword,
        "tag": tag,
        "severity": severity,
        "note": note,
        "raw_value_exported": False,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    INTERNAL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENTATION_DIR.mkdir(parents=True, exist_ok=True)

    pydicom = load_pydicom()

    if not DATASET_MANIFEST.exists():
        raise FileNotFoundError(DATASET_MANIFEST)

    manifest = pd.read_csv(DATASET_MANIFEST)

    required = ["case_key", "dicom_series_path", "n_dicom_files"]
    missing = [c for c in required if c not in manifest.columns]
    if missing:
        raise RuntimeError(f"Missing required columns in dataset_manifest.csv: {missing}")

    issues = []
    per_case_rows = []

    total_files_expected = 0
    total_files_found = 0
    total_files_checked = 0
    total_read_errors = 0

    all_sop_uids = set()
    duplicate_sop_uids = 0

    for _, row in manifest.iterrows():
        case_key = str(row["case_key"])
        rel_series_path = str(row["dicom_series_path"]).strip()
        expected_count = int(row["n_dicom_files"])

        total_files_expected += expected_count

        release_series_path = RELEASE_ROOT / rel_series_path
        files = list_dicom_files(release_series_path)
        found_count = len(files)
        total_files_found += found_count

        case_issues_before = len(issues)

        if not release_series_path.exists():
            add_issue(
                issues,
                case_key=case_key,
                dicom_path=release_series_path,
                issue_type="release_dicom_series_path_missing",
                severity="high",
                note="The relative DICOM series path listed in metadata does not exist."
            )

        if found_count != expected_count:
            add_issue(
                issues,
                case_key=case_key,
                dicom_path=release_series_path,
                issue_type="dicom_file_count_mismatch",
                severity="high",
                note=f"Expected {expected_count} files but found {found_count} files."
            )

        study_uids = set()
        series_uids = set()
        sop_uids = set()
        patient_identity_removed_values = set()
        deid_method_values = set()

        for f in files:
            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            except Exception as e:
                total_read_errors += 1
                add_issue(
                    issues,
                    case_key=case_key,
                    dicom_path=f,
                    issue_type="dicom_read_error",
                    severity="high",
                    note=str(e)[:120],
                )
                continue

            total_files_checked += 1

            if args.progress_every and total_files_checked % args.progress_every == 0:
                print(f"[D3C AUDIT] checked {total_files_checked} release DICOM files")

            for keyword in SENSITIVE_KEYWORDS_SHOULD_BE_EMPTY:
                if keyword not in ds:
                    continue

                value = getattr(ds, keyword, None)
                if is_empty_value(value):
                    continue

                elem = ds.data_element(keyword)
                add_issue(
                    issues,
                    case_key=case_key,
                    dicom_path=f,
                    issue_type="sensitive_dicom_keyword_not_empty",
                    keyword=keyword,
                    tag=str(elem.tag),
                    severity="high",
                    note=f"Value is present with length {safe_len(value)}. Raw value is not exported.",
                )

            private_count = 0
            for elem in ds.iterall():
                try:
                    if elem.tag.is_private:
                        private_count += 1
                except Exception:
                    pass

            if private_count > 0:
                add_issue(
                    issues,
                    case_key=case_key,
                    dicom_path=f,
                    issue_type="private_dicom_tags_present",
                    keyword="PRIVATE_TAGS",
                    severity="medium",
                    note=f"{private_count} private tags remain.",
                )

            burned = getattr(ds, "BurnedInAnnotation", None)
            if burned is not None and str(burned).strip().upper() not in {"NO", ""}:
                add_issue(
                    issues,
                    case_key=case_key,
                    dicom_path=f,
                    issue_type="burned_in_annotation_not_no",
                    keyword="BurnedInAnnotation",
                    tag="(0028,0301)",
                    severity="high",
                    note="BurnedInAnnotation is present and not NO.",
                )

            patient_identity_removed = getattr(ds, "PatientIdentityRemoved", None)
            patient_identity_removed_values.add(str(patient_identity_removed).strip())

            if str(patient_identity_removed).strip().upper() != "YES":
                add_issue(
                    issues,
                    case_key=case_key,
                    dicom_path=f,
                    issue_type="patient_identity_removed_not_yes",
                    keyword="PatientIdentityRemoved",
                    severity="medium",
                    note="PatientIdentityRemoved is missing or not YES.",
                )

            deid_method = getattr(ds, "DeidentificationMethod", None)
            deid_method_values.add(str(deid_method).strip())

            if is_empty_value(deid_method):
                add_issue(
                    issues,
                    case_key=case_key,
                    dicom_path=f,
                    issue_type="deidentification_method_missing",
                    keyword="DeidentificationMethod",
                    severity="medium",
                    note="DeidentificationMethod is missing or empty.",
                )

            study_uid = str(getattr(ds, "StudyInstanceUID", "")).strip()
            series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
            sop_uid = str(getattr(ds, "SOPInstanceUID", "")).strip()

            study_uids.add(study_uid)
            series_uids.add(series_uid)
            sop_uids.add(sop_uid)

            for uid_name, uid_value in [
                ("StudyInstanceUID", study_uid),
                ("SeriesInstanceUID", series_uid),
                ("SOPInstanceUID", sop_uid),
            ]:
                if not uid_value:
                    add_issue(
                        issues,
                        case_key=case_key,
                        dicom_path=f,
                        issue_type="required_uid_missing",
                        keyword=uid_name,
                        severity="high",
                        note=f"{uid_name} is missing.",
                    )
                elif not uid_value.startswith("2.25."):
                    add_issue(
                        issues,
                        case_key=case_key,
                        dicom_path=f,
                        issue_type="uid_not_release_remapped_prefix",
                        keyword=uid_name,
                        severity="medium",
                        note=f"{uid_name} does not use the expected release-remapped 2.25 prefix.",
                    )

            if sop_uid:
                if sop_uid in all_sop_uids:
                    duplicate_sop_uids += 1
                    add_issue(
                        issues,
                        case_key=case_key,
                        dicom_path=f,
                        issue_type="duplicate_sop_instance_uid",
                        keyword="SOPInstanceUID",
                        severity="high",
                        note="SOPInstanceUID is duplicated in the release DICOM set.",
                    )
                all_sop_uids.add(sop_uid)

        if len(study_uids) > 1:
            add_issue(
                issues,
                case_key=case_key,
                dicom_path=release_series_path,
                issue_type="multiple_study_instance_uids_in_case",
                keyword="StudyInstanceUID",
                severity="medium",
                note=f"{len(study_uids)} StudyInstanceUID values were found in one case.",
            )

        if len(series_uids) > 1:
            add_issue(
                issues,
                case_key=case_key,
                dicom_path=release_series_path,
                issue_type="multiple_series_instance_uids_in_case",
                keyword="SeriesInstanceUID",
                severity="medium",
                note=f"{len(series_uids)} SeriesInstanceUID values were found in one case.",
            )

        case_issues_after = len(issues)
        per_case_rows.append({
            "case_key": case_key,
            "release_dicom_series_path": rel_series_path,
            "expected_dicom_files": expected_count,
            "found_dicom_files": found_count,
            "checked_dicom_files": found_count if found_count > 0 else 0,
            "study_uid_count": len(study_uids),
            "series_uid_count": len(series_uids),
            "sop_uid_count": len(sop_uids),
            "patient_identity_removed_values": "|".join(sorted(patient_identity_removed_values)),
            "deidentification_method_values": "|".join(sorted(deid_method_values)),
            "issues_count": case_issues_after - case_issues_before,
        })

    issue_fields = [
        "case_key",
        "dicom_path",
        "issue_type",
        "keyword",
        "tag",
        "severity",
        "note",
        "raw_value_exported",
    ]

    per_case_fields = [
        "case_key",
        "release_dicom_series_path",
        "expected_dicom_files",
        "found_dicom_files",
        "checked_dicom_files",
        "study_uid_count",
        "series_uid_count",
        "sop_uid_count",
        "patient_identity_removed_values",
        "deidentification_method_values",
        "issues_count",
    ]

    write_csv(AUDIT_ISSUES_CSV, issues, issue_fields)
    write_csv(AUDIT_PER_CASE_CSV, per_case_rows, per_case_fields)

    issue_counts = {}
    severity_counts = {}

    for x in issues:
        issue_counts[x["issue_type"]] = issue_counts.get(x["issue_type"], 0) + 1
        severity_counts[x["severity"]] = severity_counts.get(x["severity"], 0) + 1

    high_issues = [x for x in issues if x.get("severity") == "high"]

    summary = {
        "status": "ok",
        "step": "D3c_release_dicom_privacy_audit",
        "language_policy": "All generated audit and documentation files are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "release_root": str(RELEASE_ROOT),
        "started_at": started_at,
        "dicom_series_source": "release_candidate_dicom_deidentified_folder",
        "cases_in_manifest": int(len(manifest)),
        "total_dicom_files_expected_from_metadata": int(total_files_expected),
        "total_dicom_files_found": int(total_files_found),
        "total_dicom_files_checked": int(total_files_checked),
        "total_read_errors": int(total_read_errors),
        "unique_sop_instance_uids": int(len(all_sop_uids)),
        "duplicate_sop_instance_uid_count": int(duplicate_sop_uids),
        "issues_count": int(len(issues)),
        "high_severity_issues_count": int(len(high_issues)),
        "issue_counts_by_type": issue_counts,
        "severity_counts": severity_counts,
        "ready_for_release_candidate_file_packaging": bool(
            len(high_issues) == 0
            and total_read_errors == 0
            and total_files_expected == total_files_found
            and duplicate_sop_uids == 0
        ),
        "privacy_note": "No raw DICOM values are exported in audit outputs.",
        "public_release_status": "release_candidate_only_not_publicly_approved",
        "outputs": {
            "summary": str(AUDIT_SUMMARY_JSON),
            "issues_csv": str(AUDIT_ISSUES_CSV),
            "per_case_csv": str(AUDIT_PER_CASE_CSV),
            "deidentification_summary_draft": str(DEID_SUMMARY_DRAFT),
        },
    }

    AUDIT_SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    deid_summary = {
        "document_name": "De-identification summary draft",
        "dataset_name": "HRCT Structured Weak Labels v1",
        "version": "1.0.0-rc1",
        "status": "draft_not_public_release_approval",
        "summary": "The release candidate contains scrubbed copies of de-identified HRCT DICOM series and de-identified report text files. DICOM release copies were generated without modifying the Phase 2 source DICOM files.",
        "dicom_release_scrubbing": {
            "direct_identifier_keywords_cleared": SENSITIVE_KEYWORDS_SHOULD_BE_EMPTY,
            "private_tags_removed": True,
            "uids_remapped": True,
            "patient_identity_removed_tag_set_to_yes": True,
            "deidentification_method": "HRCT-RC-v1 metadata scrub",
        },
        "release_dicom_audit": {
            "cases_in_manifest": summary["cases_in_manifest"],
            "total_dicom_files_expected_from_metadata": summary["total_dicom_files_expected_from_metadata"],
            "total_dicom_files_found": summary["total_dicom_files_found"],
            "total_dicom_files_checked": summary["total_dicom_files_checked"],
            "issues_count": summary["issues_count"],
            "high_severity_issues_count": summary["high_severity_issues_count"],
            "ready_for_release_candidate_file_packaging": summary["ready_for_release_candidate_file_packaging"],
        },
        "limitations": [
            "This automated audit checks DICOM metadata only and does not visually inspect pixel data for burned-in text.",
            "Public release still requires institutional, ethical, legal, and manual privacy review.",
            "Report-derived labels are weak or silver labels rather than fully manual expert annotations.",
        ],
        "public_release_status": "not_approved_for_public_distribution",
    }

    DEID_SUMMARY_DRAFT.write_text(
        json.dumps(deid_summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("[DONE] D3c release DICOM privacy audit")
    print("cases_in_manifest:", summary["cases_in_manifest"])
    print("total_dicom_files_expected_from_metadata:", summary["total_dicom_files_expected_from_metadata"])
    print("total_dicom_files_found:", summary["total_dicom_files_found"])
    print("total_dicom_files_checked:", summary["total_dicom_files_checked"])
    print("total_read_errors:", summary["total_read_errors"])
    print("unique_sop_instance_uids:", summary["unique_sop_instance_uids"])
    print("duplicate_sop_instance_uid_count:", summary["duplicate_sop_instance_uid_count"])
    print("issues_count:", summary["issues_count"])
    print("high_severity_issues_count:", summary["high_severity_issues_count"])
    print("ready_for_release_candidate_file_packaging:", summary["ready_for_release_candidate_file_packaging"])
    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
