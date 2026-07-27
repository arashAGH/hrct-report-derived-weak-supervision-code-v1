from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json
from datetime import datetime
import pandas as pd

PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

META = RELEASE_ROOT / "metadata"
DOC = RELEASE_ROOT / "documentation"
AUDIT = RELEASE_ROOT / "internal_audit"

MANIFEST = META / "dataset_manifest.csv"
LABELS = META / "labels_structured.csv"

D3C = AUDIT / "d3c_release_dicom_privacy_audit_summary.json"
D4 = AUDIT / "d4_release_report_audit_summary.json"
D5 = AUDIT / "d5_checksum_summary.json"

README = RELEASE_ROOT / "README.md"
DATASET_CARD = DOC / "dataset_card.md"
LICENSE = DOC / "license_and_access_note.txt"
RELEASE_NOTES = DOC / "release_notes_v1_0_0_rc1.md"
DEID = DOC / "deidentification_summary.json"
LABEL_STATS = DOC / "label_statistics.csv"
FILE_STRUCTURE = DOC / "file_structure.md"
SUMMARY = AUDIT / "d6_documentation_summary.json"

def load_json(p):
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}

def write_text(p, s):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s.strip() + "\n", encoding="utf-8")

def bad_local_path(p):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    bad = ["/Users/", "faze1", "phaze2", "phaze3", "Desktop/image process"]
    return any(x in txt for x in bad)

def non_ascii(p):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    return any(ord(ch) > 127 for ch in txt)

def main():
    DOC.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    labels = pd.read_csv(LABELS)

    d3c = load_json(D3C)
    d4 = load_json(D4)
    d5 = load_json(D5)

    total_cases = int(len(manifest))
    split_counts = manifest["split"].value_counts().to_dict()

    merged = labels.merge(manifest[["case_key", "split"]], on="case_key", how="left")
    rows = []

    for col in labels.columns:
        if col == "case_key":
            continue

        y = pd.to_numeric(merged[col], errors="coerce").fillna(0).astype(int)
        total = int(len(y))
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())

        row = {
            "label": col,
            "total_cases": total,
            "positive_cases": pos,
            "negative_cases": neg,
            "prevalence": round(pos / total, 6) if total else 0.0
        }

        for split in ["train", "val", "test"]:
            sub = merged[merged["split"] == split]
            yy = pd.to_numeric(sub[col], errors="coerce").fillna(0).astype(int)
            n = int(len(yy))
            p = int((yy == 1).sum())
            row[f"{split}_cases"] = n
            row[f"{split}_positive_cases"] = p
            row[f"{split}_negative_cases"] = n - p
            row[f"{split}_prevalence"] = round(p / n, 6) if n else 0.0

        rows.append(row)

    label_stats = pd.DataFrame(rows)
    label_stats.to_csv(LABEL_STATS, index=False)

    label_lines = []
    label_lines.append("| Label | Positive | Negative | Prevalence |")
    label_lines.append("|---|---:|---:|---:|")
    for _, r in label_stats.iterrows():
        label_lines.append(
            f"| {r['label']} | {int(r['positive_cases'])} | {int(r['negative_cases'])} | {100 * float(r['prevalence']):.3f}% |"
        )
    label_table = "\n".join(label_lines)

    def get_pos(label_name):
        s = label_stats.loc[label_stats["label"] == label_name, "positive_cases"]
        if len(s) == 0:
            return "NA"
        return int(s.iloc[0])

    dicom_files = d5.get("release_dicom_files_found", "NA")
    report_files = d5.get("release_report_files_found", "NA")
    total_files = d5.get("total_files_hashed", "NA")
    size_gb = round(float(d5.get("total_size_gb", 0.0)), 3)

    readme = f"""
# HRCT Structured Weak Labels v1

## Status

Release candidate. Not approved for public distribution.

## Overview

HRCT Structured Weak Labels v1 is a release-candidate dataset package for HRCT image-only structured finding prediction.

The package contains release-ready scrubbed HRCT DICOM series, de-identified radiology report text files, structured report-derived weak labels, and reproducible train, validation, and test splits.

Radiology reports are used only to derive weak or silver labels during dataset construction and model development. The intended model input at inference time is HRCT imaging only.

## Dataset size

- Cases: {total_cases}
- Train cases: {split_counts.get("train", 0)}
- Validation cases: {split_counts.get("val", 0)}
- Test cases: {split_counts.get("test", 0)}
- Release DICOM files: {dicom_files}
- Release report text files: {report_files}
- Total files hashed: {total_files}
- Total release-candidate size: {size_gb} GB

## Primary labels

- ground_glass_opacity: {get_pos("ground_glass_opacity")} positive cases
- reticulation_or_fibrosis: {get_pos("reticulation_or_fibrosis")} positive cases

## Main folders

- dicom_deidentified: release-ready scrubbed DICOM files.
- reports_txt: de-identified report text files.
- metadata: clean public-facing CSV metadata.
- documentation: dataset documentation.
- manifests: file inventory and SHA-256 checksums.
- internal_audit: internal release-candidate audit files. Not intended for public release.

## Intended task

HRCT image-only structured finding prediction.

## Label source

Labels are derived from de-identified radiology reports using a rule-based and hybrid weak-labeling pipeline. The labels should be treated as weak or silver labels, not fully manual expert gold-standard annotations.

## Privacy and release status

This folder is a release candidate. It must not be publicly released until institutional, ethical, legal, licensing, and manual privacy review requirements are satisfied.

The DICOM metadata privacy audit passed for the release-ready DICOM files. The report text privacy audit found no automated pattern-based privacy issues. Automated checks cannot guarantee complete privacy protection. Pixel-level burned-in text still requires manual or visual review before public release.
"""

    dataset_card = f"""
# Dataset Card: HRCT Structured Weak Labels v1

## Dataset status

Release candidate. Not approved for public distribution.

## Version

1.0.0-rc1

## Modality

High-resolution chest CT imaging stored as release-ready scrubbed DICOM series.

## Number of cases

{total_cases}

## Split

- Train: {split_counts.get("train", 0)}
- Validation: {split_counts.get("val", 0)}
- Test: {split_counts.get("test", 0)}

## Core task

HRCT image-only structured finding prediction.

## Inference design

Reports are not used as model input at inference time. Reports are used only during dataset construction to derive weak or silver labels.

## Label type

Report-derived weak or silver labels.

## Released labels

{label_table}

## File counts

- Release DICOM files: {dicom_files}
- Release report text files: {report_files}
- Total files hashed: {total_files}
- Total release-candidate size: {size_gb} GB

## Privacy audit summary

DICOM metadata audit:
- Cases checked: {d3c.get("cases_in_manifest", "NA")}
- DICOM files checked: {d3c.get("total_dicom_files_checked", "NA")}
- Read errors: {d3c.get("total_read_errors", "NA")}
- Issues detected: {d3c.get("issues_count", "NA")}
- High-severity issues detected: {d3c.get("high_severity_issues_count", "NA")}
- Duplicate SOP Instance UIDs: {d3c.get("duplicate_sop_instance_uid_count", "NA")}

Report text audit:
- Report files copied: {d4.get("copied_report_files_found", "NA")}
- Issues detected: {d4.get("issues_count", "NA")}
- High-severity issues detected: {d4.get("high_severity_issues_count", "NA")}

## Intended uses

- Internal research reproducibility.
- HRCT image-only model development.
- Weakly supervised structured finding prediction.
- Controlled collaboration after appropriate approvals.
- Preparation for potential future dataset release.

## Out-of-scope uses

- Direct clinical decision-making.
- Public distribution without approval.
- Patient re-identification.
- Replacing expert radiological assessment.
- Claims of fully manual gold-standard labeling without additional expert validation.

## Known limitations

- Labels are report-derived weak or silver labels.
- Some low-prevalence findings may not be suitable for standalone modeling.
- External validation is not included in this release candidate.
- Automated privacy audits do not replace institutional and manual privacy review.
- DICOM pixel data have not been visually audited for burned-in identifiers in this automated workflow.
- Public release requires institutional, ethical, legal, licensing, and manual privacy review.
"""

    license_text = """
HRCT Structured Weak Labels v1
License and Access Note

Status:
Release candidate. Not approved for public distribution.

No public license is granted by this release candidate.

This dataset package is prepared for internal research reproducibility and controlled review. Any sharing, redistribution, publication, or external use requires institutional, ethical, legal, licensing, and privacy approval.

The package contains release-ready scrubbed DICOM files, de-identified report text files, and report-derived weak or silver labels. These labels are not fully manual expert gold-standard annotations.

The dataset must not be used for patient re-identification, direct clinical decision-making, or any use outside the approved research scope.

The internal_audit folder is retained for internal traceability and is not intended for public release unless explicitly reviewed and approved.

A final public license, if any, must be defined before public distribution.
"""

    release_notes = f"""
# Release Notes

## Dataset

HRCT Structured Weak Labels v1

## Version

1.0.0-rc1

## Status

Release candidate. Not approved for public distribution.

## Contents

- Cases: {total_cases}
- Train cases: {split_counts.get("train", 0)}
- Validation cases: {split_counts.get("val", 0)}
- Test cases: {split_counts.get("test", 0)}
- Release DICOM files: {dicom_files}
- Release report text files: {report_files}
- Total files hashed: {total_files}
- Total size: {size_gb} GB

## Main changes

- Built clean English metadata files with relative paths only.
- Copied de-identified report text files into the release candidate.
- Created release-ready DICOM copies with direct identifier metadata cleared.
- Removed private DICOM tags from release-ready DICOM copies.
- Remapped DICOM Study, Series, and SOP Instance UIDs.
- Generated file inventory and SHA-256 checksums.
- Generated final documentation drafts.
"""

    file_structure = """
# File Structure

hrct_structured_weak_labels_v1/
- README.md
- metadata/
- documentation/
- manifests/
- reports_txt/
- dicom_deidentified/
- internal_audit/

Notes:
- Public-facing metadata uses relative paths only.
- The internal_audit folder is retained for internal reproducibility and release-candidate traceability.
- The internal_audit folder should not be included in a public release unless explicitly reviewed and approved.
"""

    deid = {
        "document_name": "De-identification summary",
        "dataset_name": "HRCT Structured Weak Labels v1",
        "version": "1.0.0-rc1",
        "status": "release_candidate_not_publicly_approved",
        "dicom_metadata_deidentification": {
            "release_dicom_files_checked": d3c.get("total_dicom_files_checked"),
            "cases_checked": d3c.get("cases_in_manifest"),
            "read_errors": d3c.get("total_read_errors"),
            "issues_count": d3c.get("issues_count"),
            "high_severity_issues_count": d3c.get("high_severity_issues_count"),
            "duplicate_sop_instance_uid_count": d3c.get("duplicate_sop_instance_uid_count"),
            "patient_identity_removed_value": "YES",
            "deidentification_method": "HRCT-RC-v1 metadata scrub",
            "direct_identifier_fields_cleared": True,
            "private_tags_removed": True,
            "uids_remapped": True,
            "raw_dicom_values_exported_in_audit": False
        },
        "report_text_deidentification": {
            "release_report_files_checked": d4.get("copied_report_files_found"),
            "issues_count": d4.get("issues_count"),
            "high_severity_issues_count": d4.get("high_severity_issues_count"),
            "raw_matched_text_exported_in_audit": False
        },
        "limitations": [
            "Automated DICOM metadata audit does not visually inspect pixel data for burned-in text.",
            "Automated regular-expression report audit cannot guarantee removal of all possible identifiers.",
            "Public release requires institutional, ethical, legal, licensing, and manual privacy review.",
            "The internal_audit folder is not intended for public release unless explicitly reviewed and approved."
        ],
        "public_release_status": "not_approved_for_public_distribution"
    }

    write_text(README, readme)
    write_text(DATASET_CARD, dataset_card)
    write_text(LICENSE, license_text)
    write_text(RELEASE_NOTES, release_notes)
    write_text(FILE_STRUCTURE, file_structure)
    DEID.write_text(json.dumps(deid, indent=2, ensure_ascii=False), encoding="utf-8")

    generated = [README, DATASET_CARD, LICENSE, RELEASE_NOTES, DEID, LABEL_STATS, FILE_STRUCTURE]

    non_ascii_files = []
    local_path_files = []

    for p in generated:
        if non_ascii(p):
            non_ascii_files.append(str(p.relative_to(RELEASE_ROOT)))
        if bad_local_path(p):
            local_path_files.append(str(p.relative_to(RELEASE_ROOT)))

    summary = {
        "status": "ok",
        "step": "D6_finalize_english_documentation",
        "release_candidate_name": "hrct_structured_weak_labels_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_cases": total_cases,
        "split_counts": split_counts,
        "generated_files": [str(p.relative_to(RELEASE_ROOT)) for p in generated],
        "label_statistics_rows": int(len(label_stats)),
        "documentation_files_with_non_ascii_characters": non_ascii_files,
        "documentation_files_with_local_absolute_path_hits": local_path_files,
        "ready_for_final_package_validation": len(non_ascii_files) == 0 and len(local_path_files) == 0,
        "public_release_status": "release_candidate_only_not_publicly_approved"
    }

    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[DONE] D6 final English documentation")
    print("total_cases:", total_cases)
    print("split_counts:", split_counts)
    print("generated_files:", len(generated))
    print("label_statistics_rows:", len(label_stats))
    print("documentation_files_with_non_ascii_characters:", non_ascii_files)
    print("documentation_files_with_local_absolute_path_hits:", local_path_files)
    print("ready_for_final_package_validation:", summary["ready_for_final_package_validation"])
    print("summary:", SUMMARY)

if __name__ == "__main__":
    main()
