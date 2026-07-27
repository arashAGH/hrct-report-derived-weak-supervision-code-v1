from pathlib import Path
import argparse
import json
import re
import random

import pandas as pd
import pydicom
from tqdm import tqdm


PHI_DICOM_FIELDS = [
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "PatientComments",
    "AdditionalPatientHistory",
    "ReferringPhysicianName",
    "ConsultingPhysicianName",
    "PhysiciansOfRecord",
    "PerformingPhysicianName",
    "OperatorsName",
    "NameOfPhysiciansReadingStudy",
    "RequestingPhysician",
    "InstitutionName",
    "InstitutionAddress",
    "StationName",
    "DepartmentName",
    "InstitutionalDepartmentName",
    "AccessionNumber",
    "StudyID",
    "AdmissionID",
    "IssuerOfPatientID",
    "RequestingService",
    "RequestedProcedureDescription",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
    "PatientAge",
    "PatientSex",
]


REPORT_BAD_PATTERNS = [
    ("iran_mobile", r"\b09\d{9}\b"),
    ("national_id_like_10_digits", r"\b\d{10}\b"),
    ("long_id_11_20_digits", r"\b\d{11,20}\b"),
    ("date_shamsi_or_miladi", r"\b(13|14|19|20)\d{2}[\/\-.]?\d{2}[\/\-.]?\d{2}\b"),
    ("doctor_keyword", r"\bDr\.?\s+[A-Z][A-Za-z\-]{2,}"),
    ("persian_doctor_keyword", r"دکتر\s+[آ-یA-Za-z\-]{2,}"),
]


def safe_str(x):
    if x is None:
        return ""
    return str(x)


def mask_value(v: str) -> str:
    v = str(v)
    if len(v) <= 4:
        return "***"
    return v[:2] + "***" + v[-2:]


def split_patient_name(name: str):
    name = str(name)
    parts = []
    if not name or name.lower() == "nan":
        return parts

    for token in re.split(r"[\^\s,_\-]+", name):
        token = token.strip()
        if len(token) >= 3:
            parts.append(token)
    return sorted(set(parts))


def audit_dicom(phase2: Path, max_files: int = 0):
    manifest_path = phase2 / "03_dicom_index" / "deidentified_selected_axial_manifest.csv"
    private_path = phase2 / "99_private_mapping" / "dicom_selected_deid_private_mapping.csv"

    manifest = pd.read_csv(manifest_path, dtype=str)
    private = pd.read_csv(private_path, dtype=str)

    # برای چک کردن، نگاشت فایل deid به نام/ID خام را از private می‌گیریم
    priv_lookup = private.set_index("deid_file").to_dict(orient="index")

    files = manifest["deid_file"].dropna().tolist()

    if max_files and max_files > 0 and len(files) > max_files:
        random.seed(42)
        files = random.sample(files, max_files)

    issues = []

    for f in tqdm(files, desc="Auditing DICOM metadata"):
        f = str(f)
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)

            case_key = safe_str(getattr(ds, "PatientID", ""))
            patient_name = safe_str(getattr(ds, "PatientName", ""))

            if not case_key.startswith("CASE_"):
                issues.append({
                    "source": "dicom",
                    "file": f,
                    "issue": "PatientID_not_anonymized_case_key",
                    "detail": mask_value(case_key),
                })

            if not patient_name.startswith("CASE_"):
                issues.append({
                    "source": "dicom",
                    "file": f,
                    "issue": "PatientName_not_anonymized_case_key",
                    "detail": mask_value(patient_name),
                })

            for field in PHI_DICOM_FIELDS:
                if hasattr(ds, field):
                    val = safe_str(getattr(ds, field, ""))
                    if val and val.lower() != "nan":
                        issues.append({
                            "source": "dicom",
                            "file": f,
                            "issue": f"PHI_field_still_present:{field}",
                            "detail": mask_value(val),
                        })

            # private tags check
            private_tag_count = 0
            for elem in ds.iterall():
                try:
                    if elem.tag.is_private:
                        private_tag_count += 1
                except Exception:
                    pass

            if private_tag_count > 0:
                issues.append({
                    "source": "dicom",
                    "file": f,
                    "issue": "private_tags_still_present",
                    "detail": str(private_tag_count),
                })

            # exact raw name/id check against old values
            priv = priv_lookup.get(f, {})
            raw_id = safe_str(priv.get("old_patient_id", ""))
            raw_name = safe_str(priv.get("old_patient_name", ""))

            searchable_values = []
            if raw_id and raw_id.lower() != "nan":
                searchable_values.append(("old_patient_id", raw_id))

            for p in split_patient_name(raw_name):
                searchable_values.append(("old_patient_name_part", p))

            meta_text_parts = []
            for elem in ds.iterall():
                try:
                    if elem.VR != "OB" and elem.VR != "OW" and elem.value is not None:
                        meta_text_parts.append(str(elem.value))
                except Exception:
                    pass

            meta_text = "\n".join(meta_text_parts).lower()

            for typ, val in searchable_values:
                if len(val) >= 3 and val.lower() in meta_text:
                    issues.append({
                        "source": "dicom",
                        "file": f,
                        "issue": f"raw_value_found_in_metadata:{typ}",
                        "detail": mask_value(val),
                    })

        except Exception as e:
            issues.append({
                "source": "dicom",
                "file": f,
                "issue": "read_error",
                "detail": repr(e),
            })

    return issues, len(files)


def audit_reports(phase2: Path):
    report_manifest = pd.read_csv(phase2 / "00_inventory" / "deidentified_report_manifest.csv", dtype=str)
    private = pd.read_csv(phase2 / "99_private_mapping" / "report_deid_private_mapping.csv", dtype=str)

    private_lookup = private.set_index("case_key").to_dict(orient="index")
    issues = []

    for _, row in tqdm(report_manifest.iterrows(), total=len(report_manifest), desc="Auditing reports"):
        case_key = row["case_key"]
        path = Path(row["deidentified_report_txt"])

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            low = text.lower()

            priv = private_lookup.get(case_key, {})

            raw_values = []
            for field in ["case_id_raw", "patient_id_raw", "study_date"]:
                v = safe_str(priv.get(field, ""))
                if v and v.lower() != "nan":
                    raw_values.append((field, v))

            raw_name = safe_str(priv.get("patient_name_raw", ""))
            for p in split_patient_name(raw_name):
                raw_values.append(("patient_name_part", p))

            for typ, val in raw_values:
                if len(val) >= 3 and val.lower() in low:
                    issues.append({
                        "source": "report",
                        "file": str(path),
                        "case_key": case_key,
                        "issue": f"raw_value_found:{typ}",
                        "detail": mask_value(val),
                    })

            for name, pat in REPORT_BAD_PATTERNS:
                if re.search(pat, text):
                    issues.append({
                        "source": "report",
                        "file": str(path),
                        "case_key": case_key,
                        "issue": f"pattern_found:{name}",
                        "detail": "",
                    })

        except Exception as e:
            issues.append({
                "source": "report",
                "file": str(path),
                "case_key": case_key,
                "issue": "read_error",
                "detail": repr(e),
            })

    return issues, len(report_manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--max-dicom-files", type=int, default=0, help="0 means audit all DICOM files")
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)
    logs = phase2 / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    dicom_issues, n_dicom_checked = audit_dicom(phase2, max_files=args.max_dicom_files)
    report_issues, n_reports_checked = audit_reports(phase2)

    all_issues = dicom_issues + report_issues

    out_csv = logs / "deidentification_audit_issues.csv"
    pd.DataFrame(all_issues).to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary = {
        "dicom_files_checked": int(n_dicom_checked),
        "reports_checked": int(n_reports_checked),
        "total_issues": int(len(all_issues)),
        "dicom_issues": int(len(dicom_issues)),
        "report_issues": int(len(report_issues)),
        "issues_csv": str(out_csv),
    }

    (logs / "deidentification_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if len(all_issues) > 0:
        print()
        print("First issues:")
        print(pd.DataFrame(all_issues).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
