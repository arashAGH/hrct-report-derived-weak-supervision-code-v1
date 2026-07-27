from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import argparse
import csv
import json
import uuid
from datetime import datetime

import pandas as pd


PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

INTERNAL_INVENTORY = RELEASE_ROOT / "internal_audit" / "dataset_release_inventory_internal.csv"

OUTPUT_DICOM_ROOT = RELEASE_ROOT / "dicom_deidentified"
INTERNAL_AUDIT_DIR = RELEASE_ROOT / "internal_audit"

SCRUB_MANIFEST_CSV = INTERNAL_AUDIT_DIR / "d3b_dicom_scrub_manifest.csv"
SCRUB_SUMMARY_JSON = INTERNAL_AUDIT_DIR / "d3b_dicom_scrub_summary.json"
VERIFY_ISSUES_CSV = INTERNAL_AUDIT_DIR / "d3b_dicom_scrub_verification_issues.csv"


# Direct or quasi-direct identifier tags to clear if present.
# The release package links images to metadata through case_key and relative folder paths, not DICOM patient identifiers.
SENSITIVE_KEYWORDS_TO_CLEAR = [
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


DATE_TIME_KEYWORDS_TO_CLEAR = [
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
]


def load_pydicom():
    try:
        import pydicom
        return pydicom
    except Exception as e:
        raise RuntimeError(f"pydicom is required for this step: {e}")


def make_dicom_uid(seed_text):
    """
    Deterministic DICOM UID using the 2.25 UUID integer form.
    This avoids retaining source Study/Series/SOP Instance UIDs.
    """
    u = uuid.uuid5(uuid.NAMESPACE_URL, seed_text)
    return "2.25." + str(u.int)


def get_source_dicom_files(path):
    p = Path(path)

    if not p.exists():
        return []

    if p.is_file():
        return [p]

    files = [x for x in p.rglob("*") if x.is_file()]
    return sorted(files)


def clear_keyword(ds, keyword):
    if keyword not in ds:
        return False

    try:
        elem = ds.data_element(keyword)
        elem.value = ""
        return True
    except Exception:
        try:
            delattr(ds, keyword)
            return True
        except Exception:
            return False


def scrub_dataset(ds, case_key, instance_index, source_file_name):
    """
    Scrub a DICOM dataset for release candidate packaging.
    Pixel data and imaging geometry are preserved.
    Direct identifiers and private tags are removed or cleared.
    Study/Series/SOP Instance UIDs are deterministically remapped.
    """
    # Remove private tags first.
    try:
        ds.remove_private_tags()
    except Exception:
        pass

    cleared_keywords = []

    for keyword in SENSITIVE_KEYWORDS_TO_CLEAR:
        if clear_keyword(ds, keyword):
            cleared_keywords.append(keyword)

    # Deterministic remapped UIDs.
    new_study_uid = make_dicom_uid(f"hrct_structured_weak_labels_v1:{case_key}:study")
    new_series_uid = make_dicom_uid(f"hrct_structured_weak_labels_v1:{case_key}:series")
    new_sop_uid = make_dicom_uid(f"hrct_structured_weak_labels_v1:{case_key}:sop:{instance_index}:{source_file_name}")

    ds.StudyInstanceUID = new_study_uid
    ds.SeriesInstanceUID = new_series_uid
    ds.SOPInstanceUID = new_sop_uid

    if hasattr(ds, "file_meta") and ds.file_meta is not None:
        try:
            ds.file_meta.MediaStorageSOPInstanceUID = new_sop_uid
        except Exception:
            pass

    # Add de-identification metadata without direct identifiers.
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "HRCT-RC-v1 metadata scrub"

    return {
        "cleared_keywords": sorted(set(cleared_keywords)),
        "new_study_uid": new_study_uid,
        "new_series_uid": new_series_uid,
        "new_sop_uid": new_sop_uid,
    }


def is_empty_value(value):
    if value is None:
        return True

    s = str(value).strip()
    if not s:
        return True
    if s.lower() in {"none", "null", "nan"}:
        return True

    return False


def verify_output_dicom(pydicom, out_path, case_key):
    issues = []

    try:
        ds = pydicom.dcmread(str(out_path), stop_before_pixels=True, force=True)
    except Exception as e:
        issues.append({
            "case_key": case_key,
            "dicom_path": str(out_path),
            "issue_type": "read_error",
            "keyword": "",
            "tag": "",
            "severity": "high",
            "note": str(e)[:120],
        })
        return issues

    for keyword in SENSITIVE_KEYWORDS_TO_CLEAR:
        if keyword not in ds:
            continue

        value = getattr(ds, keyword, None)
        if is_empty_value(value):
            continue

        issues.append({
            "case_key": case_key,
            "dicom_path": str(out_path),
            "issue_type": "sensitive_keyword_not_empty_after_scrub",
            "keyword": keyword,
            "tag": str(ds.data_element(keyword).tag),
            "severity": "high",
            "note": "Value is present but not exported by verification.",
        })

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
            "dicom_path": str(out_path),
            "issue_type": "private_tags_remaining",
            "keyword": "PRIVATE_TAGS",
            "tag": "",
            "severity": "medium",
            "note": f"{private_count} private tags remain.",
        })

    burned = getattr(ds, "BurnedInAnnotation", None)
    if burned is not None and str(burned).strip().upper() not in {"NO", ""}:
        issues.append({
            "case_key": case_key,
            "dicom_path": str(out_path),
            "issue_type": "burned_in_annotation_not_no",
            "keyword": "BurnedInAnnotation",
            "tag": "(0028,0301)",
            "severity": "high",
            "note": "BurnedInAnnotation is present and not NO.",
        })

    return issues


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-cases", type=int, default=0, help="0 means all cases.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    pydicom = load_pydicom()

    if not INTERNAL_INVENTORY.exists():
        raise FileNotFoundError(INTERNAL_INVENTORY)

    INTERNAL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DICOM_ROOT.mkdir(parents=True, exist_ok=True)

    inv = pd.read_csv(INTERNAL_INVENTORY)

    if args.max_cases and args.max_cases > 0:
        inv = inv.head(args.max_cases).copy()

    manifest_rows = []
    verification_issues = []

    cases_attempted = 0
    cases_completed = 0
    source_files_seen = 0
    files_written = 0
    files_skipped_existing = 0
    files_failed = 0

    for case_idx, row in inv.iterrows():
        case_key = str(row["case_key"])
        source_path = str(row.get("source_dicom_path", "")).strip()

        cases_attempted += 1

        source_files = get_source_dicom_files(source_path)
        source_files_seen += len(source_files)

        out_case_dir = OUTPUT_DICOM_ROOT / case_key / "series_001"
        out_case_dir.mkdir(parents=True, exist_ok=True)

        case_written = 0
        case_failed = 0

        for i, src in enumerate(source_files, start=1):
            out_name = f"image_{i:06d}.dcm"
            out_path = out_case_dir / out_name

            if out_path.exists() and not args.overwrite:
                files_skipped_existing += 1
                manifest_rows.append({
                    "case_key": case_key,
                    "source_dicom_path": str(src),
                    "release_dicom_path": str(out_path.relative_to(RELEASE_ROOT)),
                    "status": "skipped_existing",
                    "instance_index": i,
                    "cleared_keywords": "",
                    "error": "",
                })
                continue

            try:
                ds = pydicom.dcmread(str(src), force=True)

                info = scrub_dataset(
                    ds=ds,
                    case_key=case_key,
                    instance_index=i,
                    source_file_name=src.name,
                )

                ds.save_as(str(out_path), write_like_original=False)

                files_written += 1
                case_written += 1

                manifest_rows.append({
                    "case_key": case_key,
                    "source_dicom_path": str(src),
                    "release_dicom_path": str(out_path.relative_to(RELEASE_ROOT)),
                    "status": "written",
                    "instance_index": i,
                    "cleared_keywords": "|".join(info["cleared_keywords"]),
                    "error": "",
                })

                verification_issues.extend(
                    verify_output_dicom(
                        pydicom=pydicom,
                        out_path=out_path,
                        case_key=case_key,
                    )
                )

            except Exception as e:
                files_failed += 1
                case_failed += 1

                manifest_rows.append({
                    "case_key": case_key,
                    "source_dicom_path": str(src),
                    "release_dicom_path": str(out_path.relative_to(RELEASE_ROOT)),
                    "status": "failed",
                    "instance_index": i,
                    "cleared_keywords": "",
                    "error": str(e)[:200],
                })

        if case_written > 0 and case_failed == 0:
            cases_completed += 1

        if args.progress_every and cases_attempted % args.progress_every == 0:
            print(f"[SCRUB] cases_attempted={cases_attempted} files_written={files_written} issues={len(verification_issues)}")

    manifest_fields = [
        "case_key",
        "source_dicom_path",
        "release_dicom_path",
        "status",
        "instance_index",
        "cleared_keywords",
        "error",
    ]

    issue_fields = [
        "case_key",
        "dicom_path",
        "issue_type",
        "keyword",
        "tag",
        "severity",
        "note",
    ]

    write_csv(SCRUB_MANIFEST_CSV, manifest_rows, manifest_fields)
    write_csv(VERIFY_ISSUES_CSV, verification_issues, issue_fields)

    issue_counts = {}
    for x in verification_issues:
        issue_counts[x["issue_type"]] = issue_counts.get(x["issue_type"], 0) + 1

    summary = {
        "status": "ok",
        "step": "D3b_scrub_release_dicom",
        "language_policy": "All generated audit files are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "started_at": started_at,
        "mode": "sample" if args.max_cases and args.max_cases > 0 else "full",
        "max_cases": int(args.max_cases),
        "output_dicom_root": str(OUTPUT_DICOM_ROOT),
        "cases_attempted": int(cases_attempted),
        "cases_completed": int(cases_completed),
        "source_files_seen": int(source_files_seen),
        "files_written": int(files_written),
        "files_skipped_existing": int(files_skipped_existing),
        "files_failed": int(files_failed),
        "verification_issues_count": int(len(verification_issues)),
        "verification_issue_counts_by_type": issue_counts,
        "ready_to_continue": bool(files_failed == 0 and len(verification_issues) == 0),
        "privacy_note": "Source Phase 2 de-identified DICOM files were not modified. Release candidate copies were created with direct identifiers cleared, private tags removed, and UIDs remapped.",
        "outputs": {
            "scrub_manifest": str(SCRUB_MANIFEST_CSV),
            "verification_issues": str(VERIFY_ISSUES_CSV),
            "summary": str(SCRUB_SUMMARY_JSON),
        },
    }

    SCRUB_SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("[DONE] D3b DICOM scrubber")
    print("mode:", summary["mode"])
    print("cases_attempted:", summary["cases_attempted"])
    print("cases_completed:", summary["cases_completed"])
    print("source_files_seen:", summary["source_files_seen"])
    print("files_written:", summary["files_written"])
    print("files_failed:", summary["files_failed"])
    print("verification_issues_count:", summary["verification_issues_count"])
    print("ready_to_continue:", summary["ready_to_continue"])
    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
