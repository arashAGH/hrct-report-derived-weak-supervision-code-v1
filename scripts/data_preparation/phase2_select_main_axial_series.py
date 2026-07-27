from pathlib import Path
import argparse
import pandas as pd
import json


EXCLUDE_WORDS = [
    "topogram", "localizer", "scout", "survey", "surview",
    "attachments", "dose report", "patient protocol", "exam summary",
    "soft thin", "soft,", "soft ", "for_presentation",
    "headseq", "t1_", "t2_", "pd_", "sag", "cor"
]


def get_case_id(parent_folder: str) -> str:
    return str(parent_folder).split("/")[0]


def score_series(desc: str, protocol: str, n_files: int) -> int:
    d = f"{desc} {protocol}".lower()

    if any(x in d for x in EXCLUDE_WORDS):
        return -1000

    score = 0

    # lung/HRCT terms
    if "hr ct" in d:
        score += 60
    if "lung" in d:
        score += 55
    if "thorax" in d:
        score += 30

    # thin slices
    if "1.5" in d:
        score += 30
    if "0.625" in d or "0.6" in d or "thin" in d:
        score += 20

    # kernels
    if "b90" in d:
        score += 35
    if "b75" in d or "b70" in d:
        score += 25
    if "b40" in d or "b41" in d:
        score += 5

    # Inspiration preferred, expiration secondary
    if "inspiration" in d:
        score += 15
    if "expiration" in d:
        score -= 10

    # iDose lung reconstructions
    if "idose" in d and "lung" in d:
        score += 40

    # 5mm is less preferred
    if "5.0" in d:
        score -= 20

    # enough slices
    if n_files >= 20:
        score += 10
    if n_files >= 30:
        score += 10

    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)

    series_csv = phase2 / "03_dicom_index" / "series_summary.csv"
    out_selected = phase2 / "03_dicom_index" / "selected_main_axial_series.csv"
    out_review = phase2 / "03_dicom_index" / "axial_series_review.csv"
    out_missing = phase2 / "03_dicom_index" / "missing_main_axial_cases.csv"

    df = pd.read_csv(series_csv)
    df["case_id_raw"] = df["parent_folder"].apply(get_case_id)

    candidates = df[
        (df["candidate_axial_ct"].astype(int) == 1)
        & (df["modality"].astype(str).str.upper() == "CT")
    ].copy()

    candidates["selection_score"] = candidates.apply(
        lambda r: score_series(
            str(r.get("series_description", "")),
            str(r.get("protocol_name", "")),
            int(r.get("n_files", 0)),
        ),
        axis=1,
    )

    review = candidates.sort_values(
        ["case_id_raw", "selection_score", "n_files"],
        ascending=[True, False, False]
    ).copy()

    selected = (
        review[review["selection_score"] > 0]
        .groupby("case_id_raw", as_index=False)
        .head(1)
        .copy()
    )

    all_cases = set(df["case_id_raw"].unique())
    selected_cases = set(selected["case_id_raw"].unique())
    missing_cases = sorted(all_cases - selected_cases)

    missing_df = pd.DataFrame({"case_id_raw": missing_cases})

    review.to_csv(out_review, index=False, encoding="utf-8-sig")
    selected.to_csv(out_selected, index=False, encoding="utf-8-sig")
    missing_df.to_csv(out_missing, index=False, encoding="utf-8-sig")

    summary = {
        "all_cases": int(len(all_cases)),
        "candidate_axial_series": int(len(candidates)),
        "selected_main_axial_series": int(len(selected)),
        "missing_cases": int(len(missing_df)),
        "selected_output": str(out_selected),
        "review_output": str(out_review),
        "missing_output": str(out_missing),
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print()
    print("Selected descriptions:")
    print(selected["series_description"].fillna("").value_counts().head(30).to_string())


if __name__ == "__main__":
    main()
