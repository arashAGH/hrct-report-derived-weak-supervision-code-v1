from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json
import pandas as pd


PHASE3_ROOT = phase3_root()

RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

D1_INTERNAL_INVENTORY = RELEASE_ROOT / "internal_audit" / "dataset_release_inventory_internal.csv"
D1_PUBLIC_PREVIEW = RELEASE_ROOT / "metadata" / "dataset_manifest_preview.csv"

METADATA_DIR = RELEASE_ROOT / "metadata"
DOCUMENTATION_DIR = RELEASE_ROOT / "documentation"
INTERNAL_AUDIT_DIR = RELEASE_ROOT / "internal_audit"


def ensure_dirs():
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENTATION_DIR.mkdir(parents=True, exist_ok=True)
    INTERNAL_AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def safe_int(value):
    try:
        if pd.isna(value):
            return 0
        return int(float(value))
    except Exception:
        return 0


def first_existing_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def get_label(df_row, df_columns, candidates):
    for c in candidates:
        if c in df_columns:
            return safe_int(df_row.get(c))
    return 0


def build_label_specs(columns):
    """
    All released labels are intentionally renamed to English, publication-friendly names.
    Source columns are kept only in the schema and internal audit, not as final public column names.
    """

    primary = [
        {
            "released_name": "ground_glass_opacity",
            "source_candidates": [
                "phase3_target_ggo",
                "ggo",
            ],
            "category": "primary_finding",
            "description": "Report-derived weak label indicating ground-glass opacity.",
        },
        {
            "released_name": "reticulation_or_fibrosis",
            "source_candidates": [
                "phase3_target_reticulation_fibrosis",
                "reticulation_fibrosis",
                "fibrosis_reticulation",
            ],
            "category": "primary_finding",
            "description": "Report-derived weak label indicating reticulation and/or fibrosis.",
        },
    ]

    structured_groups = [
        {
            "released_name": "parenchymal_abnormality",
            "source_candidates": ["group_parenchymal_abnormal"],
            "category": "structured_group",
            "description": "Any report-derived parenchymal abnormality in the structured label schema.",
        },
        {
            "released_name": "airway_abnormality",
            "source_candidates": ["group_airway_abnormal"],
            "category": "structured_group",
            "description": "Any report-derived airway abnormality in the structured label schema.",
        },
        {
            "released_name": "attenuation_abnormality",
            "source_candidates": ["group_attenuation_abnormal"],
            "category": "structured_group",
            "description": "Any report-derived attenuation abnormality in the structured label schema.",
        },
        {
            "released_name": "nodular_abnormality",
            "source_candidates": ["group_nodular_abnormal"],
            "category": "structured_group",
            "description": "Any report-derived nodular abnormality in the structured label schema.",
        },
        {
            "released_name": "pleural_or_mediastinal_abnormality",
            "source_candidates": [
                "group_pleural_mediastinal_abnormal",
                "group_pleural_or_mediastinal_abnormal",
            ],
            "category": "structured_group",
            "description": "Any report-derived pleural or mediastinal abnormality in the structured label schema.",
        },
        {
            "released_name": "extra_pulmonary_report_abnormality",
            "source_candidates": ["group_extra_pulmonary_report_abnormal"],
            "category": "structured_group",
            "description": "Any extra-pulmonary abnormality mentioned in the de-identified radiology report.",
        },
    ]

    additional_findings = [
        {
            "released_name": "honeycombing",
            "source_candidates": [
                "phase3_target_honeycombing",
                "honeycombing",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating honeycombing.",
        },
        {
            "released_name": "consolidation",
            "source_candidates": [
                "phase3_target_consolidation",
                "consolidation",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating consolidation.",
        },
        {
            "released_name": "bronchiectasis",
            "source_candidates": [
                "phase3_target_bronchiectasis",
                "bronchiectasis",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating bronchiectasis.",
        },
        {
            "released_name": "traction_bronchiectasis",
            "source_candidates": [
                "phase3_target_traction_bronchiectasis",
                "phase3_target_traction",
                "traction_bronchiectasis",
                "traction",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating traction bronchiectasis or traction-related airway distortion.",
        },
        {
            "released_name": "emphysema",
            "source_candidates": [
                "phase3_target_emphysema",
                "emphysema",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating emphysema.",
        },
        {
            "released_name": "nodule_or_mass",
            "source_candidates": [
                "phase3_target_nodule_mass",
                "nodule_mass",
                "nodule_or_mass",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating pulmonary nodule or mass.",
        },
        {
            "released_name": "pleural_effusion",
            "source_candidates": [
                "phase3_target_pleural_effusion",
                "pleural_effusion",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating pleural effusion.",
        },
        {
            "released_name": "lymphadenopathy",
            "source_candidates": [
                "phase3_target_lymphadenopathy",
                "lymphadenopathy",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating lymphadenopathy.",
        },
        {
            "released_name": "atelectasis",
            "source_candidates": [
                "phase3_target_atelectasis",
                "atelectasis",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating atelectasis.",
        },
        {
            "released_name": "mosaic_attenuation",
            "source_candidates": [
                "phase3_target_mosaic",
                "phase3_target_mosaic_attenuation",
                "mosaic",
                "mosaic_attenuation",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating mosaic attenuation.",
        },
        {
            "released_name": "tree_in_bud",
            "source_candidates": [
                "phase3_target_tree_in_bud",
                "tree_in_bud",
            ],
            "category": "additional_finding",
            "description": "Report-derived weak label indicating tree-in-bud pattern.",
        },
    ]

    all_specs = primary + structured_groups + additional_findings

    for spec in all_specs:
        detected = first_existing_column(pd.DataFrame(columns=columns), spec["source_candidates"])
        spec["detected_source_column"] = detected
        spec["available_in_source"] = detected is not None

    return all_specs


def clean_unknown(value):
    if value is None:
        return "Unknown"

    try:
        if pd.isna(value):
            return "Unknown"
    except Exception:
        pass

    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return "Unknown"

    return s


def clean_bool(value):
    if isinstance(value, bool):
        return value

    s = str(value).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False

    return bool(value)


def build_cases(df):
    rows = []

    for _, r in df.iterrows():
        rows.append({
            "case_key": r["case_key"],
            "split": r["split"],
            "sex": clean_unknown(r.get("sex", "")),
            "age_group": clean_unknown(r.get("age_group", "")),
            "has_deidentified_report_txt": clean_bool(r["has_deidentified_report_txt"]),
            "has_deidentified_dicom": clean_bool(r["has_deidentified_dicom"]),
            "n_dicom_files": int(r["source_dicom_file_count"]),
        })

    return pd.DataFrame(rows)


def build_splits(df):
    return df[["case_key", "split"]].copy()


def build_report_paths(df):
    rows = []

    for _, r in df.iterrows():
        rows.append({
            "case_key": r["case_key"],
            "report_txt_path": r["release_report_relative_path"],
        })

    return pd.DataFrame(rows)


def build_dicom_paths(df):
    rows = []

    for _, r in df.iterrows():
        rows.append({
            "case_key": r["case_key"],
            "dicom_series_path": r["release_dicom_relative_path"],
            "n_dicom_files": int(r["source_dicom_file_count"]),
        })

    return pd.DataFrame(rows)


def build_labels(df, label_specs):
    rows = []

    for _, r in df.iterrows():
        row = {
            "case_key": r["case_key"],
        }

        for spec in label_specs:
            row[spec["released_name"]] = get_label(
                r,
                df.columns,
                spec["source_candidates"]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def build_manifest(cases_df, labels_df, report_paths_df, dicom_paths_df):
    # Keep n_dicom_files only once. It is stored in cases.csv and dataset_manifest.csv.
    dicom_paths_no_count = dicom_paths_df.drop(columns=["n_dicom_files"], errors="ignore")

    out = cases_df.merge(report_paths_df, on="case_key", how="left")
    out = out.merge(dicom_paths_no_count, on="case_key", how="left")
    out = out.merge(labels_df, on="case_key", how="left")

    preferred_order = [
        "case_key",
        "split",
        "sex",
        "age_group",
        "has_deidentified_report_txt",
        "has_deidentified_dicom",
        "n_dicom_files",
        "report_txt_path",
        "dicom_series_path",
    ]

    remaining = [c for c in out.columns if c not in preferred_order]
    out = out[preferred_order + remaining]

    return out


def build_data_dictionary(label_specs):
    rows = [
        {
            "column_name": "case_key",
            "file": "cases.csv, labels_structured.csv, splits.csv, report_paths.csv, dicom_series_paths.csv, dataset_manifest.csv",
            "type": "string",
            "allowed_values": "Pseudonymous case identifier.",
            "description": "Stable pseudonymous case identifier used to link imaging, reports, labels, and splits.",
            "source": "Generated during de-identification and dataset construction.",
            "release_note": "Does not contain original patient identifiers.",
        },
        {
            "column_name": "split",
            "file": "cases.csv, splits.csv, dataset_manifest.csv",
            "type": "categorical",
            "allowed_values": "train, val, test",
            "description": "Reproducible data split used in model development and evaluation.",
            "source": "Phase 3 train/validation/test manifest.",
            "release_note": "Splits should be preserved for reproducibility.",
        },
        {
            "column_name": "sex",
            "file": "cases.csv, dataset_manifest.csv",
            "type": "categorical",
            "allowed_values": "M, F, Unknown",
            "description": "Patient sex if available after de-identification.",
            "source": "Available de-identified metadata if present.",
            "release_note": "Currently set to Unknown when unavailable.",
        },
        {
            "column_name": "age_group",
            "file": "cases.csv, dataset_manifest.csv",
            "type": "categorical",
            "allowed_values": "10-year age bands or Unknown",
            "description": "Age group if available after de-identification.",
            "source": "Available de-identified metadata if present.",
            "release_note": "Exact age is not released.",
        },
        {
            "column_name": "has_deidentified_report_txt",
            "file": "cases.csv, dataset_manifest.csv",
            "type": "boolean",
            "allowed_values": "True, False",
            "description": "Whether a de-identified report text file is available for the case.",
            "source": "Dataset release inventory.",
            "release_note": "All release-ready cases should have True.",
        },
        {
            "column_name": "has_deidentified_dicom",
            "file": "cases.csv, dataset_manifest.csv",
            "type": "boolean",
            "allowed_values": "True, False",
            "description": "Whether a de-identified HRCT DICOM series is available for the case.",
            "source": "Dataset release inventory.",
            "release_note": "All release-ready cases should have True.",
        },
        {
            "column_name": "n_dicom_files",
            "file": "cases.csv, dicom_series_paths.csv, dataset_manifest.csv",
            "type": "integer",
            "allowed_values": "Non-negative integer",
            "description": "Number of DICOM files detected for the de-identified selected axial series.",
            "source": "Dataset release inventory.",
            "release_note": "This is a file count, not a clinical attribute.",
        },
        {
            "column_name": "report_txt_path",
            "file": "report_paths.csv, dataset_manifest.csv",
            "type": "string",
            "allowed_values": "Relative path inside the dataset package.",
            "description": "Relative path to the de-identified report text file.",
            "source": "Dataset release inventory.",
            "release_note": "No local absolute paths are released.",
        },
        {
            "column_name": "dicom_series_path",
            "file": "dicom_series_paths.csv, dataset_manifest.csv",
            "type": "string",
            "allowed_values": "Relative path inside the dataset package.",
            "description": "Relative path to the de-identified DICOM series directory.",
            "source": "Dataset release inventory.",
            "release_note": "No local absolute paths are released.",
        },
    ]

    for spec in label_specs:
        rows.append({
            "column_name": spec["released_name"],
            "file": "labels_structured.csv, dataset_manifest.csv",
            "type": "binary integer",
            "allowed_values": "0, 1",
            "description": spec["description"],
            "source": "Report-derived weak or silver label.",
            "release_note": f"Label category: {spec['category']}. Source column: {spec.get('detected_source_column') or 'not available in source manifest'}.",
        })

    return pd.DataFrame(rows)


def build_finding_schema(label_specs):
    schema = {
        "schema_name": "hrct_structured_weak_labels_v1_finding_schema",
        "schema_version": "1.0.0-rc1",
        "language": "English",
        "label_source": "De-identified radiology report text",
        "label_type": "Report-derived weak or silver labels",
        "inference_note": "Reports are used for dataset construction and training labels only. Intended model inference input is HRCT imaging only.",
        "labels": [],
    }

    for spec in label_specs:
        schema["labels"].append({
            "released_name": spec["released_name"],
            "category": spec["category"],
            "description": spec["description"],
            "binary_values": {
                "0": "Finding not detected by the report-derived labeling pipeline.",
                "1": "Finding detected by the report-derived labeling pipeline.",
            },
            "available_in_source": bool(spec["available_in_source"]),
            "detected_source_column": spec.get("detected_source_column"),
        })

    return schema


def write_dataset_card(summary):
    text = f"""# HRCT Structured Weak Labels v1 Dataset Card

## Status

Release candidate. Not approved for public distribution yet.

## Dataset name

HRCT Structured Weak Labels v1

## Version

1.0.0-rc1

## Modality

High-resolution chest CT imaging stored as de-identified DICOM series.

## Number of cases

{summary["total_cases"]}

## Split

- Train: {summary["split_counts"].get("train", 0)}
- Validation: {summary["split_counts"].get("val", 0)}
- Test: {summary["split_counts"].get("test", 0)}

## Core task

HRCT image-only structured finding prediction.

## Label source

Structured labels were derived from de-identified radiology report text using a rule-based and hybrid weak-labeling pipeline. These labels should be considered weak or silver labels rather than fully manual expert annotations.

## Intended use

This release candidate is intended for:
- internal research reproducibility,
- model development for HRCT image-only finding prediction,
- evaluation of weakly supervised image models,
- preparation for possible future controlled dataset release.

## Not intended use

This dataset is not intended for:
- direct clinical decision-making,
- public distribution before institutional, ethical, and legal review,
- patient re-identification,
- training models that require fully manual gold-standard labels without additional validation.

## Inference design

Reports are used only to derive training labels. The intended model input at inference time is HRCT imaging only.

## Primary released findings

- Ground-glass opacity
- Reticulation or fibrosis

## Privacy status

The dataset package is based on de-identified DICOM series and de-identified report text. A final privacy audit is still required before any public release.

## Limitations

- Labels are report-derived weak or silver labels.
- External validation is not yet available.
- Some low-prevalence findings may be unsuitable for standalone modeling.
- Demographic variables may be unavailable or intentionally generalized.

## Release warning

This folder is a release candidate workspace only. It must not be publicly released until all institutional, legal, ethical, and privacy requirements are satisfied.
"""
    return text


def main():
    ensure_dirs()

    if not D1_INTERNAL_INVENTORY.exists():
        raise FileNotFoundError(D1_INTERNAL_INVENTORY)

    df = pd.read_csv(D1_INTERNAL_INVENTORY)

    if "case_key" not in df.columns:
        raise RuntimeError("Missing required column: case_key")
    if "split" not in df.columns:
        raise RuntimeError("Missing required column: split")

    df = df.drop_duplicates(subset=["case_key"]).reset_index(drop=True)

    label_specs = build_label_specs(df.columns)

    cases_df = build_cases(df)
    splits_df = build_splits(df)
    report_paths_df = build_report_paths(df)
    dicom_paths_df = build_dicom_paths(df)
    labels_df = build_labels(df, label_specs)

    manifest_df = build_manifest(
        cases_df=cases_df,
        labels_df=labels_df,
        report_paths_df=report_paths_df,
        dicom_paths_df=dicom_paths_df
    )

    data_dictionary_df = build_data_dictionary(label_specs)
    finding_schema = build_finding_schema(label_specs)

    paths = {
        "cases": METADATA_DIR / "cases.csv",
        "labels_structured": METADATA_DIR / "labels_structured.csv",
        "splits": METADATA_DIR / "splits.csv",
        "report_paths": METADATA_DIR / "report_paths.csv",
        "dicom_series_paths": METADATA_DIR / "dicom_series_paths.csv",
        "dataset_manifest": METADATA_DIR / "dataset_manifest.csv",
        "data_dictionary": DOCUMENTATION_DIR / "data_dictionary.csv",
        "finding_schema": DOCUMENTATION_DIR / "finding_schema.json",
        "dataset_card_draft": DOCUMENTATION_DIR / "dataset_card_draft.md",
        "d2_summary": INTERNAL_AUDIT_DIR / "d2_metadata_build_summary.json",
        "label_mapping": INTERNAL_AUDIT_DIR / "d2_label_mapping.json",
    }

    cases_df.to_csv(paths["cases"], index=False)
    labels_df.to_csv(paths["labels_structured"], index=False)
    splits_df.to_csv(paths["splits"], index=False)
    report_paths_df.to_csv(paths["report_paths"], index=False)
    dicom_paths_df.to_csv(paths["dicom_series_paths"], index=False)
    manifest_df.to_csv(paths["dataset_manifest"], index=False)
    data_dictionary_df.to_csv(paths["data_dictionary"], index=False)

    paths["finding_schema"].write_text(
        json.dumps(finding_schema, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    split_counts = manifest_df["split"].value_counts(dropna=False).to_dict()

    label_counts = {}
    for c in labels_df.columns:
        if c == "case_key":
            continue
        y = pd.to_numeric(labels_df[c], errors="coerce").fillna(0).astype(int)
        label_counts[c] = {
            "positive": int((y == 1).sum()),
            "negative": int((y == 0).sum()),
            "prevalence": float((y == 1).mean()) if len(y) else 0.0,
        }

    summary = {
        "status": "ok",
        "step": "D2_build_clean_release_metadata",
        "language_policy": "All generated dataset metadata and documentation files are in English.",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "release_root": str(RELEASE_ROOT),
        "total_cases": int(len(manifest_df)),
        "split_counts": split_counts,
        "released_label_count": int(len(labels_df.columns) - 1),
        "released_labels": [c for c in labels_df.columns if c != "case_key"],
        "label_counts": label_counts,
        "all_paths_are_relative_in_public_metadata": True,
        "contains_raw_identifiers": False,
        "public_release_status": "release_candidate_only_not_publicly_approved",
        "outputs": {k: str(v) for k, v in paths.items()},
    }

    paths["dataset_card_draft"].write_text(
        write_dataset_card(summary),
        encoding="utf-8"
    )

    paths["d2_summary"].write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    label_mapping = {
        "status": "ok",
        "note": "This file is for internal audit. Public metadata uses released English label names.",
        "label_specs": label_specs,
    }
    paths["label_mapping"].write_text(
        json.dumps(label_mapping, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("[DONE] D2 clean release metadata")
    print("release_root:", RELEASE_ROOT)
    print("total_cases:", summary["total_cases"])
    print("split_counts:", summary["split_counts"])
    print("released_label_count:", summary["released_label_count"])
    print()
    print("[RELEASED LABELS]")
    for name, count in label_counts.items():
        print(
            name,
            "| positive:", count["positive"],
            "| negative:", count["negative"],
            "| prevalence:", round(count["prevalence"], 4)
        )

    print()
    print("[OUTPUTS]")
    for k, v in summary["outputs"].items():
        print(k + ":", v)


if __name__ == "__main__":
    main()
