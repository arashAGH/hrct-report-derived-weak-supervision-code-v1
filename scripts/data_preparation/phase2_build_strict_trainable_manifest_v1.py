from pathlib import Path
import argparse
import json
import pandas as pd


TARGETS = [
    "ill",
    "ild",
    "ggo",
    "reticulation_fibrosis",
    "honeycombing",
    "bronchiectasis",
    "traction_bronchiectasis",
    "consolidation",
    "pleural_effusion",
    "emphysema",
    "nodule_mass",
    "mosaic_attenuation",
    "tree_in_bud",
    "atelectasis",
    "lymphadenopathy",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)
    dataset_dir = phase2 / "06_dataset"
    logs_dir = phase2 / "logs"

    trainable_csv = dataset_dir / "trainable_image_label_manifest_hybrid_v1.csv"
    trainable = pd.read_csv(trainable_csv, dtype=str)

    strict = trainable[
        (trainable["qc_status"].astype(str) == "ok") &
        (trainable["npz_exists"].astype(str).isin(["1", "1.0"]))
    ].copy()

    non_strict = trainable[~trainable["case_key"].astype(str).isin(strict["case_key"].astype(str))].copy()

    strict_csv = dataset_dir / "trainable_strict_qc_ok_image_label_manifest_hybrid_v1.csv"
    non_strict_csv = dataset_dir / "excluded_from_strict_training_hybrid_v1.csv"

    strict.to_csv(strict_csv, index=False, encoding="utf-8-sig")
    non_strict.to_csv(non_strict_csv, index=False, encoding="utf-8-sig")

    split_counts = {
        str(k): int(v)
        for k, v in strict["split"].value_counts(dropna=False).items()
    }

    strata_counts = (
        strict.groupby(["strata_key", "split"])
        .size()
        .reset_index(name="count")
        .sort_values(["strata_key", "split"])
    )

    strata_csv = dataset_dir / "strict_trainable_strata_split_counts_hybrid_v1.csv"
    strata_counts.to_csv(strata_csv, index=False, encoding="utf-8-sig")

    label_counts = {}
    for t in TARGETS:
        if t in strict.columns:
            label_counts[t] = int((strict[t].astype(str) == "1").sum())

    summary = {
        "trainable_input_rows": int(len(trainable)),
        "strict_qc_ok_rows": int(len(strict)),
        "excluded_review_rows": int(len(non_strict)),
        "split_counts_strict": split_counts,
        "label_positive_counts_strict": label_counts,
        "strict_csv": str(strict_csv),
        "excluded_from_strict_csv": str(non_strict_csv),
        "strata_counts_csv": str(strata_csv),
        "note": "Use strict manifest for the first baseline training. Review cases can be added later in a sensitivity run."
    }

    out = logs_dir / "strict_trainable_manifest_hybrid_v1_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
