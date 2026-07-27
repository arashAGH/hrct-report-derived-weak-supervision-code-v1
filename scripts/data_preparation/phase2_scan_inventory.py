from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd
import pydicom
from tqdm import tqdm


SCOUT_KEYWORDS = ["scout", "localizer", "topogram", "surview", "survey", "scanogram"]


def sha1_short(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def is_probably_dicom(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            f.seek(128)
            if f.read(4) == b"DICM":
                return True
    except Exception:
        pass

    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        return hasattr(ds, "SOPClassUID") or hasattr(ds, "Modality")
    except Exception:
        return False


def get_str(ds, name, default=""):
    value = getattr(ds, name, default)
    if value is None:
        return default
    return str(value)


def orientation_is_axial(ds) -> bool:
    try:
        iop = [float(x) for x in ds.ImageOrientationPatient]
        row = iop[:3]
        col = iop[3:]

        normal = [
            row[1] * col[2] - row[2] * col[1],
            row[2] * col[0] - row[0] * col[2],
            row[0] * col[1] - row[1] * col[0],
        ]

        return abs(normal[2]) >= 0.85
    except Exception:
        return False


def is_scout_or_localizer(ds) -> bool:
    image_type = ""
    if hasattr(ds, "ImageType"):
        image_type = " ".join([str(x) for x in ds.ImageType])

    text = " ".join([
        get_str(ds, "SeriesDescription"),
        get_str(ds, "ProtocolName"),
        image_type,
    ]).lower()

    return any(k in text for k in SCOUT_KEYWORDS)


def scan_dicom_file(path: Path, raw_root: Path) -> dict:
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)

        rel_path = str(path.relative_to(raw_root))

        return {
            "ok": 1,
            "error": "",
            "file_path": str(path),
            "relative_path": rel_path,
            "parent_folder": str(path.parent.relative_to(raw_root)),
            "modality": get_str(ds, "Modality"),
            "study_instance_uid": get_str(ds, "StudyInstanceUID"),
            "series_instance_uid": get_str(ds, "SeriesInstanceUID"),
            "sop_instance_uid": get_str(ds, "SOPInstanceUID"),
            "patient_id_raw": get_str(ds, "PatientID"),
            "patient_name_raw": get_str(ds, "PatientName"),
            "patient_age": get_str(ds, "PatientAge"),
            "patient_sex": get_str(ds, "PatientSex"),
            "study_date": get_str(ds, "StudyDate"),
            "series_description": get_str(ds, "SeriesDescription"),
            "protocol_name": get_str(ds, "ProtocolName"),
            "instance_number": get_str(ds, "InstanceNumber"),
            "is_axial": int(orientation_is_axial(ds)),
            "is_scout_or_localizer": int(is_scout_or_localizer(ds)),
            "burned_in_annotation": get_str(ds, "BurnedInAnnotation"),
            "rows": get_str(ds, "Rows"),
            "columns": get_str(ds, "Columns"),
            "slice_thickness": get_str(ds, "SliceThickness"),
            "pixel_spacing": "\\".join([str(x) for x in getattr(ds, "PixelSpacing", [])]) if hasattr(ds, "PixelSpacing") else "",
        }

    except Exception as e:
        return {
            "ok": 0,
            "error": repr(e),
            "file_path": str(path),
            "relative_path": str(path.relative_to(raw_root)),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--out-root", required=True)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)

    inventory_dir = out_root / "00_inventory"
    dicom_index_dir = out_root / "03_dicom_index"
    inventory_dir.mkdir(parents=True, exist_ok=True)
    dicom_index_dir.mkdir(parents=True, exist_ok=True)

    all_files = [p for p in raw_root.rglob("*") if p.is_file()]
    pdf_files = [p for p in all_files if p.suffix.lower() == ".pdf"]

    print(f"All files: {len(all_files)}")
    print(f"PDF files: {len(pdf_files)}")

    pdf_rows = []
    for p in pdf_files:
        pdf_rows.append({
            "file_path": str(p),
            "relative_path": str(p.relative_to(raw_root)),
            "parent_folder": str(p.parent.relative_to(raw_root)),
            "file_name": p.name,
            "size_bytes": p.stat().st_size,
        })

    pd.DataFrame(pdf_rows).to_csv(inventory_dir / "pdf_files.csv", index=False, encoding="utf-8-sig")

    dicom_candidates = []
    for p in tqdm(all_files, desc="Detecting DICOM files"):
        if p.suffix.lower() == ".pdf":
            continue
        if is_probably_dicom(p):
            dicom_candidates.append(p)

    print(f"DICOM candidates: {len(dicom_candidates)}")

    dicom_rows = []
    for p in tqdm(dicom_candidates, desc="Reading DICOM metadata"):
        dicom_rows.append(scan_dicom_file(p, raw_root))

    dicom_df = pd.DataFrame(dicom_rows)
    dicom_df.to_csv(dicom_index_dir / "dicom_files.csv", index=False, encoding="utf-8-sig")

    if len(dicom_df) > 0 and "series_instance_uid" in dicom_df.columns:
        good = dicom_df[dicom_df["ok"] == 1].copy()

        series_summary = (
            good.groupby(["study_instance_uid", "series_instance_uid"], dropna=False)
            .agg(
                n_files=("file_path", "count"),
                modality=("modality", "first"),
                patient_id_raw=("patient_id_raw", "first"),
                patient_name_raw=("patient_name_raw", "first"),
                patient_age=("patient_age", "first"),
                patient_sex=("patient_sex", "first"),
                study_date=("study_date", "first"),
                series_description=("series_description", "first"),
                protocol_name=("protocol_name", "first"),
                is_axial=("is_axial", "max"),
                is_scout_or_localizer=("is_scout_or_localizer", "max"),
                burned_in_annotation=("burned_in_annotation", "first"),
                rows=("rows", "first"),
                columns=("columns", "first"),
                slice_thickness=("slice_thickness", "first"),
                pixel_spacing=("pixel_spacing", "first"),
                parent_folder=("parent_folder", "first"),
            )
            .reset_index()
        )

        series_summary["candidate_axial_ct"] = (
            (series_summary["modality"].astype(str).str.upper() == "CT")
            & (series_summary["is_axial"].astype(int) == 1)
            & (series_summary["is_scout_or_localizer"].astype(int) == 0)
            & (series_summary["n_files"].astype(int) >= 20)
        ).astype(int)

        series_summary["study_key"] = series_summary["study_instance_uid"].apply(
            lambda x: "STUDY_" + sha1_short(str(x))
        )

        series_summary["series_key"] = series_summary["series_instance_uid"].apply(
            lambda x: "SERIES_" + sha1_short(str(x))
        )

        series_summary.to_csv(dicom_index_dir / "series_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "raw_root": str(raw_root),
        "out_root": str(out_root),
        "all_files": len(all_files),
        "pdf_files": len(pdf_files),
        "dicom_candidates": len(dicom_candidates),
    }

    (inventory_dir / "scan_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Done.")
    print(f"PDF list: {inventory_dir / 'pdf_files.csv'}")
    print(f"DICOM files: {dicom_index_dir / 'dicom_files.csv'}")
    print(f"Series summary: {dicom_index_dir / 'series_summary.csv'}")


if __name__ == "__main__":
    main()
