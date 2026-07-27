from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json
import pandas as pd
import pydicom


FAILED_CASES = [
    "CASE_SYNTHETIC_006",
    "CASE_SYNTHETIC_002",
]


def inspect_case(case_key, manifest):
    sub = manifest[manifest["case_key"].astype(str) == case_key].copy()

    result = {
        "case_key": case_key,
        "manifest_rows": int(len(sub)),
        "files_exist": 0,
        "readable_dicom": 0,
        "has_pixeldata": 0,
        "pixel_array_ok": 0,
        "samples": [],
    }

    for _, row in sub.head(10).iterrows():
        p = Path(str(row["deid_file"]))
        sample = {
            "file": str(p),
            "exists": p.exists(),
        }

        if p.exists():
            result["files_exist"] += 1

        try:
            ds = pydicom.dcmread(str(p), force=True)
            result["readable_dicom"] += 1

            sample["SOPClassUID"] = str(ds.get("SOPClassUID", ""))
            sample["Modality"] = str(ds.get("Modality", ""))
            sample["SeriesDescription"] = str(ds.get("SeriesDescription", ""))
            sample["InstanceNumber"] = str(ds.get("InstanceNumber", ""))
            sample["Rows"] = str(ds.get("Rows", ""))
            sample["Columns"] = str(ds.get("Columns", ""))
            sample["TransferSyntaxUID"] = str(getattr(ds.file_meta, "TransferSyntaxUID", ""))
            sample["has_PixelData"] = "PixelData" in ds

            if "PixelData" in ds:
                result["has_pixeldata"] += 1

            try:
                arr = ds.pixel_array
                result["pixel_array_ok"] += 1
                sample["pixel_array_shape"] = list(arr.shape)
                sample["pixel_array_dtype"] = str(arr.dtype)
                sample["pixel_array_min"] = int(arr.min())
                sample["pixel_array_max"] = int(arr.max())
            except Exception as e:
                sample["pixel_array_error"] = repr(e)

        except Exception as e:
            sample["dicom_read_error"] = repr(e)

        result["samples"].append(sample)

    # full counts
    full_counts = {
        "files_exist": 0,
        "readable_dicom": 0,
        "has_pixeldata": 0,
        "pixel_array_ok": 0,
    }

    for _, row in sub.iterrows():
        p = Path(str(row["deid_file"]))
        if p.exists():
            full_counts["files_exist"] += 1
        try:
            ds = pydicom.dcmread(str(p), force=True)
            full_counts["readable_dicom"] += 1
            if "PixelData" in ds:
                full_counts["has_pixeldata"] += 1
            try:
                _ = ds.pixel_array
                full_counts["pixel_array_ok"] += 1
            except Exception:
                pass
        except Exception:
            pass

    result["full_counts"] = full_counts
    return result


def main():
    phase2 = phase2_root()
    manifest_path = phase2 / "03_dicom_index" / "deidentified_selected_axial_manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype=str)

    results = [inspect_case(c, manifest) for c in FAILED_CASES]

    out = phase2 / "logs" / "failed_volume_cases_inspection.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
