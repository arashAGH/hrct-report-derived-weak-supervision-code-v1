from pathlib import Path
import argparse
import json
import traceback

import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from tqdm import tqdm


HU_CLIP_MIN = -1200
HU_CLIP_MAX = 600


def read_dicom_hu(path):
    ds = pydicom.dcmread(str(path), force=True)

    arr = ds.pixel_array.astype(np.float32)

    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))

    hu = arr * slope + intercept

    instance = ds.get("InstanceNumber", None)
    try:
        instance = int(instance)
    except Exception:
        instance = None

    ipp = ds.get("ImagePositionPatient", None)
    z = None
    if ipp is not None and len(ipp) >= 3:
        try:
            z = float(ipp[2])
        except Exception:
            z = None

    meta = {
        "instance_number": instance,
        "z": z,
        "rows": int(ds.get("Rows", arr.shape[-2])),
        "columns": int(ds.get("Columns", arr.shape[-1])),
        "pixel_spacing": [float(x) for x in ds.get("PixelSpacing", [np.nan, np.nan])],
        "slice_thickness": float(ds.get("SliceThickness", np.nan)),
        "series_description": str(ds.get("SeriesDescription", "")),
        "transfer_syntax_uid": str(getattr(ds.file_meta, "TransferSyntaxUID", "")),
    }

    return hu, meta


def resize_slice_float(slice_2d, size):
    # PIL F-mode keeps float values during resize.
    img = Image.fromarray(slice_2d.astype(np.float32), mode="F")
    img = img.resize((size, size), resample=Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def sample_or_pad_volume(vol, depth):
    n = vol.shape[0]

    if n == depth:
        return vol, np.arange(n)

    if n > depth:
        idx = np.linspace(0, n - 1, depth).round().astype(int)
        return vol[idx], idx

    # n < depth: repeat nearest available slices
    idx = np.linspace(0, n - 1, depth).round().astype(int)
    return vol[idx], idx


def preprocess_case(case_key, manifest_rows, out_path, size, depth):
    records = []

    for _, row in manifest_rows.iterrows():
        p = Path(str(row["deid_file"]))
        if not p.exists():
            continue

        try:
            hu, meta = read_dicom_hu(p)
            meta["path"] = str(p)
            records.append((hu, meta))
        except Exception:
            continue

    if not records:
        return {
            "case_key": case_key,
            "status": "failed",
            "reason": "no_readable_pixel_slices",
        }

    # Sort by z if available, otherwise instance number.
    if all(r[1]["z"] is not None for r in records):
        records = sorted(records, key=lambda x: x[1]["z"])
    else:
        records = sorted(
            records,
            key=lambda x: (x[1]["instance_number"] is None, x[1]["instance_number"] if x[1]["instance_number"] is not None else 10**9)
        )

    original_num_slices = len(records)
    original_rows = records[0][1]["rows"]
    original_columns = records[0][1]["columns"]
    pixel_spacing = records[0][1]["pixel_spacing"]
    slice_thickness = records[0][1]["slice_thickness"]
    series_description = records[0][1]["series_description"]
    transfer_syntax_uid = records[0][1]["transfer_syntax_uid"]

    resized = []
    raw_min = float("inf")
    raw_max = float("-inf")

    for hu, _ in records:
        raw_min = min(raw_min, float(np.nanmin(hu)))
        raw_max = max(raw_max, float(np.nanmax(hu)))
        resized.append(resize_slice_float(hu, size))

    vol = np.stack(resized, axis=0).astype(np.float32)

    sampled, sampled_indices = sample_or_pad_volume(vol, depth)

    clipped = np.clip(sampled, HU_CLIP_MIN, HU_CLIP_MAX)
    hu_int16 = np.rint(clipped).astype(np.int16)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        hu_volume=hu_int16,
        sampled_indices=sampled_indices.astype(np.int16),
        original_num_slices=np.asarray([original_num_slices], dtype=np.int16),
        original_rows=np.asarray([original_rows], dtype=np.int16),
        original_columns=np.asarray([original_columns], dtype=np.int16),
        pixel_spacing=np.asarray(pixel_spacing, dtype=np.float32),
        slice_thickness=np.asarray([slice_thickness], dtype=np.float32),
        hu_clip=np.asarray([HU_CLIP_MIN, HU_CLIP_MAX], dtype=np.int16),
    )

    return {
        "case_key": case_key,
        "status": "ok",
        "npz_path": str(out_path),
        "original_num_slices": original_num_slices,
        "sampled_depth": depth,
        "output_shape": f"{depth}x{size}x{size}",
        "original_rows": original_rows,
        "original_columns": original_columns,
        "pixel_spacing": "\\".join(str(x) for x in pixel_spacing),
        "slice_thickness": slice_thickness,
        "series_description": series_description,
        "transfer_syntax_uid": transfer_syntax_uid,
        "raw_hu_min": raw_min,
        "raw_hu_max": raw_max,
        "saved_hu_min": int(hu_int16.min()),
        "saved_hu_max": int(hu_int16.max()),
        "n_input_paths": len(manifest_rows),
        "hu_clip_min": HU_CLIP_MIN,
        "hu_clip_max": HU_CLIP_MAX,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--case-list-csv", default="")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=64)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)
    out_root = phase2 / "05_preprocessed_volumes" / "fixed64_hu256_v2"
    dataset_dir = phase2 / "06_dataset"
    logs_dir = phase2 / "logs"

    deid_manifest_path = phase2 / "03_dicom_index" / "deidentified_selected_axial_manifest.csv"

    if args.case_list_csv:
        case_list_path = Path(args.case_list_csv)
    else:
        case_list_path = dataset_dir / "trainable_strict_qc_ok_image_label_manifest_hybrid_v1.csv"

    deid_manifest = pd.read_csv(deid_manifest_path, dtype=str)
    case_df = pd.read_csv(case_list_path, dtype=str)

    case_keys = list(case_df["case_key"].astype(str).unique())

    if args.max_cases and args.max_cases > 0:
        case_keys = case_keys[:args.max_cases]

    rows = []
    errors = []

    for case_key in tqdm(case_keys, desc="Preprocess HU v2"):
        out_path = out_root / f"{case_key}.npz"

        if out_path.exists() and not args.overwrite:
            rows.append({
                "case_key": case_key,
                "status": "skipped_exists",
                "npz_path": str(out_path),
            })
            continue

        sub = deid_manifest[deid_manifest["case_key"].astype(str) == case_key].copy()

        try:
            result = preprocess_case(
                case_key=case_key,
                manifest_rows=sub,
                out_path=out_path,
                size=args.size,
                depth=args.depth,
            )
            rows.append(result)

            if result.get("status") != "ok":
                errors.append(result)

        except Exception as e:
            err = {
                "case_key": case_key,
                "status": "error",
                "reason": repr(e),
                "traceback": traceback.format_exc(),
            }
            rows.append(err)
            errors.append(err)

    manifest_csv = dataset_dir / "volume_manifest_fixed64_hu256_v2.csv"
    errors_csv = logs_dir / "volume_preprocess_fixed64_hu256_v2_errors.csv"
    summary_json = logs_dir / "volume_preprocess_fixed64_hu256_v2_summary.json"

    pd.DataFrame(rows).to_csv(manifest_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(errors).to_csv(errors_csv, index=False, encoding="utf-8-sig")

    status_counts = {}
    for r in rows:
        s = str(r.get("status", "unknown"))
        status_counts[s] = status_counts.get(s, 0) + 1

    summary = {
        "case_list_csv": str(case_list_path),
        "deid_manifest": str(deid_manifest_path),
        "cases_requested": len(case_keys),
        "status_counts": status_counts,
        "ok": status_counts.get("ok", 0),
        "failed_or_error": sum(v for k, v in status_counts.items() if k not in ["ok", "skipped_exists"]),
        "output_root": str(out_root),
        "manifest_csv": str(manifest_csv),
        "errors_csv": str(errors_csv),
        "volume_key": "hu_volume",
        "volume_shape": f"{args.depth}x{args.size}x{args.size}",
        "saved_dtype": "int16",
        "hu_clip": [HU_CLIP_MIN, HU_CLIP_MAX],
        "note": "HU-preserving fixed-depth NPZ for final model training. Normalize during training, not during preprocessing."
    }

    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
