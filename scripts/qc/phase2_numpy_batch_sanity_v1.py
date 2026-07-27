from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


TARGETS = [
    "ild",
    "ggo",
    "reticulation_fibrosis",
    "honeycombing",
    "bronchiectasis",
    "emphysema",
    "nodule_mass",
]


def safe_float(x):
    try:
        return float(str(x))
    except Exception:
        return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)
    manifest_csv = phase2 / "06_dataset" / "final_image_label_manifest_hybrid_v1.csv"

    df = pd.read_csv(manifest_csv, dtype=str)
    df = df[df["split"].astype(str) == args.split].copy()
    df = df[df["qc_status"].astype(str).isin(["ok", "review"])].copy()

    batch_rows = df.head(args.batch_size).to_dict("records")

    xs = []
    ys = []
    case_keys = []

    for row in batch_rows:
        case_keys.append(row["case_key"])
        data = np.load(row["npz_path"])
        vol = data["volume"].astype(np.float32) / 255.0

        # shape: 1 x D x H x W
        vol = vol[None, :, :, :]
        xs.append(vol)

        y = [safe_float(row[t]) for t in TARGETS]
        ys.append(y)

    x = np.stack(xs, axis=0)
    y = np.asarray(ys, dtype=np.float32)

    summary = {
        "split": args.split,
        "batch_size": int(len(batch_rows)),
        "case_keys": case_keys,
        "x_shape": list(x.shape),
        "x_dtype": str(x.dtype),
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "x_mean": float(x.mean()),
        "y_shape": list(y.shape),
        "targets": TARGETS,
        "y": y.tolist(),
        "status": "ok"
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
