from pathlib import Path
import argparse
import json
import uuid
import pandas as pd
import pydicom
from pydicom.uid import ExplicitVRLittleEndian
from tqdm import tqdm


PHI_KEYWORDS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "OtherPatientIDsSequence",
    "PatientComments",
    "AdditionalPatientHistory",
    "EthnicGroup",
    "Occupation",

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
]


DATE_TIME_FIELDS = [
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "InstanceCreationDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
    "InstanceCreationTime",
]


def deid_uid(original_uid: str) -> str:
    if not original_uid or str(original_uid).lower() == "nan":
        return ""
    u = uuid.uuid5(uuid.NAMESPACE_URL, str(original_uid))
    return "2.25." + str(u.int)


def safe_int(value, default=0):
    try:
        return int(float(str(value)))
    except Exception:
        return default


def clean_dataset(ds, case_key: str):
    try:
        ds.remove_private_tags()
    except Exception:
        pass

    for name in PHI_KEYWORDS:
        if hasattr(ds, name):
            try:
                delattr(ds, name)
            except Exception:
                pass

    for name in DATE_TIME_FIELDS:
        if hasattr(ds, name):
            try:
                delattr(ds, name)
            except Exception:
                pass

    # جایگزینی شناسه بیمار با شناسه ناشناس
    ds.PatientName = case_key
    ds.PatientID = case_key

    # اگر بخواهیم سخت‌گیرانه‌تر باشیم، سن را هم از خود DICOM حذف می‌کنیم.
    # سن و جنس اگر لازم شد بعداً از manifest کنترل‌شده می‌آید.
    for name in ["PatientAge", "PatientSex", "PatientWeight", "PatientSize"]:
        if hasattr(ds, name):
            try:
                delattr(ds, name)
            except Exception:
                pass

    uid_map = {}
    for elem in ds.iterall():
        try:
            if elem.VR == "UI" and elem.value:
                old = str(elem.value)
                if old not in uid_map:
                    uid_map[old] = deid_uid(old)
                elem.value = uid_map[old]
        except Exception:
            continue

    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "phase2_selected_axial_remove_phi_replace_uids"

    if not hasattr(ds, "file_meta") or ds.file_meta is None:
        ds.file_meta = pydicom.Dataset()

    if not hasattr(ds.file_meta, "TransferSyntaxUID"):
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)

    dicom_csv = phase2 / "03_dicom_index" / "dicom_files.csv"
    selected_csv = phase2 / "03_dicom_index" / "selected_main_axial_series.csv"
    pair_private_csv = phase2 / "99_private_mapping" / "case_pair_private_mapping.csv"

    out_root = phase2 / "04_deidentified_axial_dicoms"
    private_root = phase2 / "99_private_mapping"
    logs = phase2 / "logs"

    out_root.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    dicom_df = pd.read_csv(dicom_csv, dtype=str)
    selected_df = pd.read_csv(selected_csv, dtype=str)
    pair_df = pd.read_csv(pair_private_csv, dtype=str)

    case_to_key = dict(zip(pair_df["case_id_raw"].astype(str), pair_df["case_key"].astype(str)))

    selected_df["case_id_raw"] = selected_df["case_id_raw"].astype(str)
    selected_series = set(selected_df["series_instance_uid"].astype(str))

    selected_lookup = selected_df.set_index("series_instance_uid").to_dict(orient="index")

    work_df = dicom_df[
        (dicom_df["ok"].astype(str) == "1")
        & (dicom_df["series_instance_uid"].astype(str).isin(selected_series))
    ].copy()

    print("Selected axial series:", len(selected_series))
    print("Selected DICOM files:", len(work_df))

    private_rows = []
    public_rows = []
    errors = []

    for _, row in tqdm(work_df.iterrows(), total=len(work_df), desc="De-identifying selected axial DICOM"):
        src = Path(row["file_path"])
        series_uid = str(row["series_instance_uid"])
        info = selected_lookup[series_uid]

        case_id_raw = str(info["case_id_raw"])
        case_key = case_to_key.get(case_id_raw, "CASE_UNKNOWN")
        study_key = str(info["study_key"])
        series_key = str(info["series_key"])

        try:
            ds = pydicom.dcmread(str(src), force=True)

            old_patient_name = str(getattr(ds, "PatientName", ""))
            old_patient_id = str(getattr(ds, "PatientID", ""))
            old_study_uid = str(getattr(ds, "StudyInstanceUID", ""))
            old_series_uid = str(getattr(ds, "SeriesInstanceUID", ""))
            old_sop_uid = str(getattr(ds, "SOPInstanceUID", ""))

            ds = clean_dataset(ds, case_key)

            instance_number = safe_int(getattr(ds, "InstanceNumber", row.get("instance_number", 0)))
            if instance_number > 0:
                out_name = f"IM_{instance_number:05d}.dcm"
            else:
                out_name = f"{deid_uid(old_sop_uid).replace('.', '_')}.dcm"

            out_dir = out_root / case_key / series_key
            out_dir.mkdir(parents=True, exist_ok=True)

            dst = out_dir / out_name
            ds.save_as(str(dst), write_like_original=False)

            private_rows.append({
                "case_id_raw": case_id_raw,
                "case_key": case_key,
                "study_key": study_key,
                "series_key": series_key,
                "source_file": str(src),
                "deid_file": str(dst),
                "old_patient_name": old_patient_name,
                "old_patient_id": old_patient_id,
                "old_study_instance_uid": old_study_uid,
                "old_series_instance_uid": old_series_uid,
                "old_sop_instance_uid": old_sop_uid,
                "new_study_instance_uid": deid_uid(old_study_uid),
                "new_series_instance_uid": deid_uid(old_series_uid),
                "new_sop_instance_uid": deid_uid(old_sop_uid),
            })

            public_rows.append({
                "case_key": case_key,
                "study_key": study_key,
                "series_key": series_key,
                "deid_file": str(dst),
                "instance_number": instance_number,
                "series_description": info.get("series_description", ""),
                "slice_thickness": info.get("slice_thickness", ""),
                "pixel_spacing": info.get("pixel_spacing", ""),
            })

        except Exception as e:
            errors.append({
                "source_file": str(src),
                "case_id_raw": case_id_raw,
                "case_key": case_key,
                "error": repr(e),
            })

    pd.DataFrame(private_rows).to_csv(
        private_root / "dicom_selected_deid_private_mapping.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(public_rows).to_csv(
        phase2 / "03_dicom_index" / "deidentified_selected_axial_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(errors).to_csv(
        logs / "dicom_selected_deid_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = {
        "selected_axial_series": int(len(selected_series)),
        "selected_dicom_files": int(len(work_df)),
        "written_dicom_files": int(len(public_rows)),
        "errors": int(len(errors)),
        "output_root": str(out_root),
        "public_manifest": str(phase2 / "03_dicom_index" / "deidentified_selected_axial_manifest.csv"),
        "private_mapping": str(private_root / "dicom_selected_deid_private_mapping.csv"),
    }

    (logs / "dicom_selected_deid_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
