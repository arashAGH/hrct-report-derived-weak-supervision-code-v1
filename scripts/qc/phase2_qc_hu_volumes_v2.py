from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)
    dataset_dir = phase2 / "06_dataset"
    logs_dir = phase2 / "logs"

    vol_manifest = pd.read_csv(dataset_dir / "volume_manifest_fixed64_hu256_v2.csv", dtype=str)
    labels = pd.read_csv(dataset_dir / "trainable_strict_qc_ok_image_label_manifest_hybrid_v1.csv", dtype=str)

    ok = vol_manifest[vol_manifest["status"].astype(str).isin(["ok", "skipped_exists"])].copy()

    rows = []

    for _, row in tqdm(ok.iterrows(), total=len(ok), desc="QC HU v2"):
        p = Path(str(row["npz_path"]))
        out = {
            "case_key": row["case_key"],
            "npz_path_hu_v2": str(p),
            "npz_exists_hu_v2": int(p.exists()),
            "qc_status_hu_v2": "unknown",
            "qc_flags_hu_v2": "",
        }

        flags = []

        if not p.exists():
            flags.append("missing_npz")
            out["qc_status_hu_v2"] = "failed"
            out["qc_flags_hu_v2"] = "|".join(flags)
            rows.append(out)
            continue

        try:
            data = np.load(p)
            hu = data["hu_volume"]

            out["shape_hu_v2"] = "x".join(map(str, hu.shape))
            out["dtype_hu_v2"] = str(hu.dtype)
            out["min_hu_v2"] = int(hu.min())
            out["max_hu_v2"] = int(hu.max())
            out["mean_hu_v2"] = float(hu.mean())
            out["std_hu_v2"] = float(hu.std())
            out["original_num_slices_hu_v2"] = int(data["original_num_slices"][0])
            out["slice_thickness_hu_v2"] = float(data["slice_thickness"][0])

            if hu.shape != (64, 256, 256):
                flags.append("bad_shape")

            if hu.dtype != np.int16:
                flags.append("bad_dtype")

            if hu.min() < -1200 or hu.max() > 600:
                flags.append("bad_hu_clip_range")

            if float(hu.std()) < 10:
                flags.append("near_constant_volume")

            out["qc_status_hu_v2"] = "ok" if not flags else "review"
            out["qc_flags_hu_v2"] = "|".join(flags)

        except Exception as e:
            out["qc_status_hu_v2"] = "failed"
            out["qc_flags_hu_v2"] = "npz_read_error"
            out["error"] = repr(e)

        rows.append(out)

    qc = pd.DataFrame(rows)

    final = labels.merge(qc, on="case_key", how="left")

    final = final[
        (final["npz_exists_hu_v2"].astype(str).isin(["1", "1.0"])) &
        (final["qc_status_hu_v2"].astype(str) == "ok")
    ].copy()

    qc_csv = dataset_dir / "volume_qc_fixed64_hu256_v2.csv"
    final_csv = dataset_dir / "trainable_strict_hu_v2_manifest_hybrid_v1.csv"

    qc.to_csv(qc_csv, index=False, encoding="utf-8-sig")
    final.to_csv(final_csv, index=False, encoding="utf-8-sig")

    summary = {
        "hu_manifest_rows": int(len(vol_manifest)),
        "hu_ok_or_skipped_rows": int(len(ok)),
        "qc_rows": int(len(qc)),
        "trainable_strict_hu_v2_rows": int(len(final)),
        "qc_counts_hu_v2": {str(k): int(v) for k, v in qc["qc_status_hu_v2"].value_counts(dropna=False).items()},
        "split_counts_hu_v2": {str(k): int(v) for k, v in final["split"].value_counts(dropna=False).items()},
        "qc_csv": str(qc_csv),
        "trainable_strict_hu_v2_manifest": str(final_csv),
        "note": "Use trainable_strict_hu_v2_manifest_hybrid_v1.csv for final training input."
    }

    out_json = logs_dir / "volume_qc_fixed64_hu256_v2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
