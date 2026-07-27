from pathlib import Path
import argparse
import json
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


SLICE_IDXS = [4, 12, 24, 32, 40, 52]


def add_label(img, text):
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 24], fill=(0, 0, 0))
    draw.text((5, 5), text[:80], fill=(255, 255, 255))
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cases", type=int, default=18)
    args = parser.parse_args()

    random.seed(args.seed)

    phase2 = Path(args.phase2_root)
    dataset_dir = phase2 / "06_dataset"
    out_dir = phase2 / "08_results" / "volume_qc_montages"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(dataset_dir / "final_image_label_manifest_hybrid_v1.csv", dtype=str)
    manifest = manifest[manifest["qc_status"].astype(str).isin(["ok", "review"])].copy()

    selected_rows = []

    # از هر strata چند نمونه
    for strata, sub in manifest.groupby("strata_key"):
        rows = sub.sample(n=min(3, len(sub)), random_state=args.seed)
        selected_rows.extend(rows.to_dict("records"))

    selected_rows = selected_rows[:args.max_cases]

    case_images = []

    for row in selected_rows:
        case_key = row["case_key"]
        npz_path = Path(row["npz_path"])

        data = np.load(npz_path)
        vol = data["volume"]

        tiles = []
        for idx in SLICE_IDXS:
            img = Image.fromarray(vol[idx])
            img = img.resize((160, 160))
            tiles.append(img.convert("RGB"))

        strip = Image.new("RGB", (160 * len(tiles), 190), color=(255, 255, 255))
        for i, tile in enumerate(tiles):
            strip.paste(tile, (i * 160, 30))

        title = f"{case_key} | split={row.get('split','')} | strata={row.get('strata_key','')} | GGO={row.get('ggo','')} | Fib={row.get('reticulation_fibrosis','')} | Honey={row.get('honeycombing','')}"
        strip = add_label(strip, title)
        case_images.append(strip)

    if not case_images:
        print("No cases selected.")
        return

    w = case_images[0].width
    h = case_images[0].height
    montage = Image.new("RGB", (w, h * len(case_images)), color=(255, 255, 255))

    for i, img in enumerate(case_images):
        montage.paste(img, (0, i * h))

    out_png = out_dir / "volume_qc_montage_fixed64_lungwin256_v1.png"
    montage.save(out_png)

    summary = {
        "selected_cases": len(case_images),
        "png": str(out_png),
        "slice_indices": SLICE_IDXS,
    }

    summary_path = out_dir / "volume_qc_montage_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
