from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd


def sha1_short(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def first_part(path_text: str) -> str:
    return str(path_text).split("/")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)

    pdf_csv = phase2 / "00_inventory" / "pdf_files.csv"
    dicom_csv = phase2 / "03_dicom_index" / "dicom_files.csv"
    series_csv = phase2 / "03_dicom_index" / "series_summary.csv"

    out_private = phase2 / "99_private_mapping" / "case_pair_private_mapping.csv"
    out_public = phase2 / "00_inventory" / "case_pair_manifest.csv"

    pdf_df = pd.read_csv(pdf_csv)
    dicom_df = pd.read_csv(dicom_csv)
    series_df = pd.read_csv(series_csv)

    pdf_df["case_id_raw"] = pdf_df["relative_path"].apply(first_part)
    dicom_df["case_id_raw"] = dicom_df["relative_path"].apply(first_part)
    series_df["case_id_raw"] = series_df["parent_folder"].apply(first_part)

    pdf_summary = (
        pdf_df.groupby("case_id_raw")
        .agg(
            n_pdf=("file_path", "count"),
            pdf_path=("file_path", "first"),
            pdf_name=("file_name", "first"),
        )
        .reset_index()
    )

    dicom_summary = (
        dicom_df[dicom_df["ok"] == 1]
        .groupby("case_id_raw")
        .agg(
            n_dicom_files=("file_path", "count"),
            n_studies=("study_instance_uid", "nunique"),
            n_series=("series_instance_uid", "nunique"),
            patient_id_raw=("patient_id_raw", "first"),
            patient_name_raw=("patient_name_raw", "first"),
            patient_age=("patient_age", "first"),
            patient_sex=("patient_sex", "first"),
            study_date=("study_date", "first"),
            study_instance_uid=("study_instance_uid", "first"),
        )
        .reset_index()
    )

    axial_summary = (
        series_df[series_df["candidate_axial_ct"].astype(int) == 1]
        .groupby("case_id_raw")
        .agg(
            n_candidate_axial_series=("series_instance_uid", "count"),
            axial_descriptions=("series_description", lambda x: " | ".join(sorted(set([str(v) for v in x if str(v) != "nan"])))),
        )
        .reset_index()
    )

    all_cases = pd.DataFrame({
        "case_id_raw": sorted(set(pdf_summary["case_id_raw"]) | set(dicom_summary["case_id_raw"]))
    })

    df = all_cases.merge(pdf_summary, on="case_id_raw", how="left")
    df = df.merge(dicom_summary, on="case_id_raw", how="left")
    df = df.merge(axial_summary, on="case_id_raw", how="left")

    df["case_key"] = df["case_id_raw"].apply(lambda x: "CASE_" + sha1_short(str(x)))
    df["has_pdf"] = df["n_pdf"].fillna(0).astype(int).gt(0).astype(int)
    df["has_dicom"] = df["n_dicom_files"].fillna(0).astype(int).gt(0).astype(int)
    df["has_candidate_axial"] = df["n_candidate_axial_series"].fillna(0).astype(int).gt(0).astype(int)

    df.to_csv(out_private, index=False, encoding="utf-8-sig")

    public_cols = [
        "case_key",
        "has_pdf",
        "has_dicom",
        "has_candidate_axial",
        "n_pdf",
        "n_dicom_files",
        "n_studies",
        "n_series",
        "n_candidate_axial_series",
        "patient_age",
        "patient_sex",
        "axial_descriptions",
    ]

    df[public_cols].to_csv(out_public, index=False, encoding="utf-8-sig")

    summary = {
        "total_cases": int(len(df)),
        "cases_with_pdf": int(df["has_pdf"].sum()),
        "cases_with_dicom": int(df["has_dicom"].sum()),
        "cases_with_both": int(((df["has_pdf"] == 1) & (df["has_dicom"] == 1)).sum()),
        "cases_with_candidate_axial": int(df["has_candidate_axial"].sum()),
        "private_mapping": str(out_private),
        "public_manifest": str(out_public),
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
