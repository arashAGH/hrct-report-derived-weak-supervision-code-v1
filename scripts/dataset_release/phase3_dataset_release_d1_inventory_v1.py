from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json
import re
import hashlib

import pandas as pd


PHASE2_ROOT = phase2_root()
PHASE3_ROOT = phase3_root()

SOURCE_MANIFEST = PHASE3_ROOT / "05_image_label_manifests" / "phase3_structured_image_manifest_v1.csv"
SOURCE_SCHEMA = PHASE3_ROOT / "00_schema" / "hrct_structured_report_schema_v1.json"
SOURCE_PRESETS = PHASE3_ROOT / "05_image_label_manifests" / "phase3_locked_target_presets_v1.json"

SOURCE_REPORT_ROOT = PHASE2_ROOT / "02_deidentified_reports"
SOURCE_DICOM_ROOT = PHASE2_ROOT / "04_deidentified_axial_dicoms"

RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

DIRS = [
    RELEASE_ROOT / "metadata",
    RELEASE_ROOT / "manifests",
    RELEASE_ROOT / "reports_txt",
    RELEASE_ROOT / "dicom_deidentified",
    RELEASE_ROOT / "documentation",
    RELEASE_ROOT / "internal_audit",
]


CASE_PATTERN = re.compile(r"(CASE_[A-Za-z0-9]+)")


REPORT_PATH_COLUMNS = [
    "report_txt_path",
    "deidentified_report_txt_path",
    "report_deidentified_txt_path",
    "clean_report_txt_path",
    "txt_path",
]

DICOM_PATH_COLUMNS = [
    "deidentified_dicom_series_path",
    "deid_dicom_series_path",
    "dicom_series_path",
    "selected_dicom_series_path",
    "axial_dicom_series_path",
    "dicom_path",
]

HU_PATH_COLUMNS = [
    "hu_npz_path",
    "hu_volume_path",
    "npz_path",
    "volume_path",
    "preprocessed_volume_path",
    "hu_v2_npz_path",
]

SEX_COLUMNS = [
    "sex",
    "patient_sex",
    "gender",
]

AGE_COLUMNS = [
    "age",
    "patient_age",
    "age_years",
]


def ensure_dirs():
    for d in DIRS:
        d.mkdir(parents=True, exist_ok=True)


def path_exists_safe(p):
    try:
        return p.exists()
    except Exception:
        return False


def resolve_possible_path(value):
    if value is None:
        return None

    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None

    candidates = []

    p = Path(s).expanduser()
    candidates.append(p)

    if not p.is_absolute():
        candidates.append(PHASE2_ROOT / s)
        candidates.append(PHASE3_ROOT / s)

    for c in candidates:
        if path_exists_safe(c):
            return c

    return None


def first_existing_path_from_row(row, candidate_cols):
    for col in candidate_cols:
        if col in row.index:
            p = resolve_possible_path(row.get(col))
            if p is not None:
                return p
    return None


def extract_case_key_from_path(path):
    m = CASE_PATTERN.search(str(path))
    return m.group(1) if m else None


def build_report_index(root):
    index = {}
    if not root.exists():
        return index

    for p in root.rglob("*.txt"):
        if not p.is_file():
            continue
        case_key = extract_case_key_from_path(p)
        if case_key is None:
            continue
        index.setdefault(case_key, []).append(p)

    return index


def build_dicom_index(root):
    index = {}
    if not root.exists():
        return index

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        case_key = extract_case_key_from_path(p)
        if case_key is None:
            continue

        rec = index.setdefault(
            case_key,
            {
                "file_count": 0,
                "parent_dirs": set(),
            }
        )
        rec["file_count"] += 1
        rec["parent_dirs"].add(str(p.parent))

    compact = {}
    for case_key, rec in index.items():
        parent_dirs = sorted(rec["parent_dirs"])
        compact[case_key] = {
            "file_count": rec["file_count"],
            "series_dir": parent_dirs[0] if parent_dirs else "",
            "n_parent_dirs": len(parent_dirs),
        }

    return compact


def count_files_under(path):
    if path is None or not path.exists():
        return 0
    if path.is_file():
        return 1
    return sum(1 for p in path.rglob("*") if p.is_file())


def parse_age_to_group(value):
    if value is None:
        return ""

    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return ""

    m = re.search(r"(\d{1,3})", s)
    if not m:
        return ""

    age = int(m.group(1))

    if age < 0:
        return ""
    if age >= 90:
        return "90+"

    start = (age // 10) * 10
    end = start + 9
    return f"{start}-{end}"


def normalize_sex(value):
    if value is None:
        return ""

    s = str(value).strip().upper()
    if not s or s in {"NAN", "NONE", "NULL"}:
        return ""

    if s in {"M", "MALE"}:
        return "M"
    if s in {"F", "FEMALE"}:
        return "F"

    return "Unknown"


def find_first_existing_col(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


def safe_int_label(value):
    try:
        if pd.isna(value):
            return 0
        return int(float(value))
    except Exception:
        return 0


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    ensure_dirs()

    if not SOURCE_MANIFEST.exists():
        raise FileNotFoundError(SOURCE_MANIFEST)

    df = pd.read_csv(SOURCE_MANIFEST, dtype=str)

    if "case_key" not in df.columns:
        raise RuntimeError("Required column not found: case_key")
    if "split" not in df.columns:
        raise RuntimeError("Required column not found: split")

    df = df.drop_duplicates(subset=["case_key"]).reset_index(drop=True)

    report_index = build_report_index(SOURCE_REPORT_ROOT)
    dicom_index = build_dicom_index(SOURCE_DICOM_ROOT)

    sex_col = find_first_existing_col(df.columns, SEX_COLUMNS)
    age_col = find_first_existing_col(df.columns, AGE_COLUMNS)

    target_cols = []
    for c in df.columns:
        if (
            c.startswith("phase3_target_")
            or c.startswith("group_")
            or c.startswith("candidate_")
        ):
            target_cols.append(c)

    rows_internal = []
    rows_public_preview = []

    for _, row in df.iterrows():
        case_key = str(row["case_key"]).strip()
        split = str(row["split"]).strip()

        report_path = first_existing_path_from_row(row, REPORT_PATH_COLUMNS)
        if report_path is None and case_key in report_index:
            report_path = report_index[case_key][0]

        dicom_path = first_existing_path_from_row(row, DICOM_PATH_COLUMNS)
        dicom_file_count = 0

        if dicom_path is not None:
            dicom_file_count = count_files_under(dicom_path)
        elif case_key in dicom_index:
            dicom_path = Path(dicom_index[case_key]["series_dir"])
            dicom_file_count = int(dicom_index[case_key]["file_count"])

        hu_path = first_existing_path_from_row(row, HU_PATH_COLUMNS)

        sex_value = normalize_sex(row.get(sex_col)) if sex_col else ""
        age_group = parse_age_to_group(row.get(age_col)) if age_col else ""

        intended_report_relpath = f"reports_txt/{case_key}.txt"
        intended_dicom_relpath = f"dicom_deidentified/{case_key}/"

        has_report = report_path is not None and report_path.exists()
        has_dicom = dicom_path is not None and dicom_file_count > 0
        has_hu_volume = hu_path is not None and hu_path.exists()

        internal = {
            "case_key": case_key,
            "split": split,
            "sex": sex_value,
            "age_group": age_group,
            "has_deidentified_report_txt": bool(has_report),
            "has_deidentified_dicom": bool(has_dicom),
            "has_hu_volume_npz": bool(has_hu_volume),
            "source_report_txt_path": str(report_path) if report_path is not None else "",
            "source_dicom_path": str(dicom_path) if dicom_path is not None else "",
            "source_hu_volume_path": str(hu_path) if hu_path is not None else "",
            "source_dicom_file_count": int(dicom_file_count),
            "release_report_relative_path": intended_report_relpath,
            "release_dicom_relative_path": intended_dicom_relpath,
            "ready_for_release_candidate": bool(has_report and has_dicom),
        }

        public_preview = {
            "case_key": case_key,
            "split": split,
            "sex": sex_value,
            "age_group": age_group,
            "report_txt_path": intended_report_relpath,
            "dicom_series_path": intended_dicom_relpath,
            "n_dicom_files": int(dicom_file_count),
        }

        for c in target_cols:
            v = safe_int_label(row.get(c))
            internal[c] = v
            public_preview[c] = v

        rows_internal.append(internal)
        rows_public_preview.append(public_preview)

    internal_df = pd.DataFrame(rows_internal)
    public_preview_df = pd.DataFrame(rows_public_preview)

    internal_inventory_path = RELEASE_ROOT / "internal_audit" / "dataset_release_inventory_internal.csv"
    public_preview_path = RELEASE_ROOT / "metadata" / "dataset_manifest_preview.csv"
    summary_path = RELEASE_ROOT / "internal_audit" / "dataset_release_inventory_summary.json"
    columns_path = RELEASE_ROOT / "internal_audit" / "source_manifest_columns.json"
    readme_path = RELEASE_ROOT / "documentation" / "README_DRAFT.md"

    internal_df.to_csv(internal_inventory_path, index=False)
    public_preview_df.to_csv(public_preview_path, index=False)

    split_counts = public_preview_df["split"].value_counts(dropna=False).to_dict()

    label_prevalence = {}
    for c in target_cols:
        y = pd.to_numeric(public_preview_df[c], errors="coerce").fillna(0).astype(int)
        label_prevalence[c] = {
            "positive": int((y == 1).sum()),
            "negative": int((y == 0).sum()),
            "prevalence": float((y == 1).mean()) if len(y) else 0.0,
        }

    missing_report_cases = internal_df.loc[
        internal_df["has_deidentified_report_txt"] == False, "case_key"
    ].tolist()
    missing_dicom_cases = internal_df.loc[
        internal_df["has_deidentified_dicom"] == False, "case_key"
    ].tolist()
    not_ready_cases = internal_df.loc[
        internal_df["ready_for_release_candidate"] == False, "case_key"
    ].tolist()

    summary = {
        "status": "ok",
        "step": "D1_dataset_release_inventory",
        "language_policy": "All dataset documentation and metadata files generated by this step are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "release_root": str(RELEASE_ROOT),
        "source_manifest": str(SOURCE_MANIFEST),
        "source_report_root": str(SOURCE_REPORT_ROOT),
        "source_dicom_root": str(SOURCE_DICOM_ROOT),
        "public_release_warning": "This is a release candidate inventory only. It is not approved for public distribution until privacy, ethics, license, and institutional review are completed.",
        "total_cases": int(len(public_preview_df)),
        "split_counts": split_counts,
        "cases_with_deidentified_report_txt": int(internal_df["has_deidentified_report_txt"].sum()),
        "cases_with_deidentified_dicom": int(internal_df["has_deidentified_dicom"].sum()),
        "cases_with_hu_volume_npz": int(internal_df["has_hu_volume_npz"].sum()),
        "ready_for_release_candidate": int(internal_df["ready_for_release_candidate"].sum()),
        "missing_deidentified_report_txt_count": int(len(missing_report_cases)),
        "missing_deidentified_dicom_count": int(len(missing_dicom_cases)),
        "not_ready_for_release_candidate_count": int(len(not_ready_cases)),
        "missing_deidentified_report_txt_first_30": missing_report_cases[:30],
        "missing_deidentified_dicom_first_30": missing_dicom_cases[:30],
        "not_ready_for_release_candidate_first_30": not_ready_cases[:30],
        "sex_column_detected": sex_col,
        "age_column_detected": age_col,
        "target_columns_count": int(len(target_cols)),
        "target_columns": target_cols,
        "label_prevalence": label_prevalence,
        "outputs": {
            "internal_inventory": str(internal_inventory_path),
            "public_manifest_preview": str(public_preview_path),
            "summary": str(summary_path),
            "source_manifest_columns": str(columns_path),
            "readme_draft": str(readme_path),
        },
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    columns_info = {
        "status": "ok",
        "source_manifest": str(SOURCE_MANIFEST),
        "source_manifest_sha256_of_column_list": sha256_text("\n".join(df.columns)),
        "columns": list(df.columns),
        "detected_columns": {
            "case_key": "case_key",
            "split": "split",
            "sex": sex_col,
            "age": age_col,
            "report_path_candidates_present": [c for c in REPORT_PATH_COLUMNS if c in df.columns],
            "dicom_path_candidates_present": [c for c in DICOM_PATH_COLUMNS if c in df.columns],
            "hu_path_candidates_present": [c for c in HU_PATH_COLUMNS if c in df.columns],
            "target_columns": target_cols,
        },
    }

    columns_path.write_text(json.dumps(columns_info, indent=2, ensure_ascii=False), encoding="utf-8")

    readme = """# HRCT Structured Weak Labels v1

## Status

This folder is a dataset release candidate workspace. It is not approved for public distribution yet.

## Purpose

This dataset package is intended to organize de-identified HRCT DICOM series, de-identified radiology report text files, structured weak labels derived from reports, and reproducible train/validation/test splits.

## Core concept

Radiology reports are used only to derive weak or silver labels during dataset construction and model training. At inference time, the intended model input is HRCT imaging only.

## Current step

This README was generated during Step D1: dataset release inventory.

Step D1 checks whether each pseudonymous case key has:
- a de-identified report text file,
- a de-identified DICOM series,
- a split assignment,
- structured finding labels.

No DICOM or report files are copied during Step D1.

## Not for public release yet

Before public release, the following checks must be completed:
- institutional and ethics approval,
- DICOM de-identification audit,
- private DICOM tag review,
- burned-in annotation review,
- report text privacy audit,
- license and data-use agreement review.

## Intended task

HRCT image-only structured finding prediction.

## Label type

Report-derived weak or silver labels.

## Primary labels

The current primary labels are:
- ground-glass opacity,
- reticulation or fibrosis.

Additional structured group labels are available for broader experiments.

"""

    readme_path.write_text(readme, encoding="utf-8")

    print("[DONE] D1 dataset release inventory")
    print("release_root:", RELEASE_ROOT)
    print("total_cases:", summary["total_cases"])
    print("split_counts:", summary["split_counts"])
    print("cases_with_deidentified_report_txt:", summary["cases_with_deidentified_report_txt"])
    print("cases_with_deidentified_dicom:", summary["cases_with_deidentified_dicom"])
    print("cases_with_hu_volume_npz:", summary["cases_with_hu_volume_npz"])
    print("ready_for_release_candidate:", summary["ready_for_release_candidate"])
    print("missing_deidentified_report_txt_count:", summary["missing_deidentified_report_txt_count"])
    print("missing_deidentified_dicom_count:", summary["missing_deidentified_dicom_count"])
    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
