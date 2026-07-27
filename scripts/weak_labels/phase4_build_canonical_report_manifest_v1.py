#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PHASE4 = Path(
    str(phase4_root())
)

CANONICAL_ROOT = (
    PHASE4
    / "01_canonical_dataset"
)

METADATA_ROOT = (
    CANONICAL_ROOT
    / "metadata"
)

DATASET_MANIFEST = (
    METADATA_ROOT
    / "dataset_manifest.csv"
)

REPORT_PATHS = (
    METADATA_ROOT
    / "report_paths.csv"
)

SPLITS = (
    METADATA_ROOT
    / "splits.csv"
)

WEAK_ROOT = (
    PHASE4
    / "03_weak_label_v2"
)

EVIDENCE_DIR = (
    WEAK_ROOT
    / "evidence"
)

AUDIT_DIR = (
    WEAK_ROOT
    / "audits"
)

EVIDENCE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


REPORT_MANIFEST_OUTPUT = (
    EVIDENCE_DIR
    / "canonical_report_manifest_v1.csv"
)

EXACT_DUPLICATES_OUTPUT = (
    AUDIT_DIR
    / "canonical_report_exact_duplicates_v1.csv"
)

NORMALIZED_DUPLICATES_OUTPUT = (
    AUDIT_DIR
    / "canonical_report_normalized_duplicates_v1.csv"
)

HEADING_CANDIDATES_OUTPUT = (
    AUDIT_DIR
    / "canonical_report_heading_candidates_v1.csv"
)

SAMPLE_SNIPPETS_OUTPUT = (
    AUDIT_DIR
    / "canonical_report_sample_snippets_v1.txt"
)

SUMMARY_OUTPUT = (
    AUDIT_DIR
    / "canonical_report_manifest_summary_v1.json"
)


EXPECTED_CASES = 1992

EXPECTED_SPLITS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

SAMPLES_PER_SPLIT = 5
MAX_SAMPLE_CHARACTERS = 1800


KNOWN_HEADINGS = {
    "history",
    "clinical history",
    "clinical information",
    "clinical indication",
    "indication",
    "reason for examination",
    "reason for exam",
    "technique",
    "protocol",
    "comparison",
    "findings",
    "finding",
    "impression",
    "conclusion",
    "summary",
    "recommendation",
    "recommendations",
    "chest",
    "hrct",
    "ct chest",
    "high resolution ct",
}


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_csv(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file is missing: {path}"
        )

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def sha256_bytes(
    content: bytes,
) -> str:
    return hashlib.sha256(
        content
    ).hexdigest()


def normalize_report_text(
    text: str,
) -> str:
    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )

    text = text.lower()

    text = re.sub(
        r"[ \t\f\v]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n\s*\n+",
        "\n",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def normalize_heading(
    line: str,
) -> str:
    line = unicodedata.normalize(
        "NFKC",
        line,
    )

    line = line.strip().lower()

    line = re.sub(
        r"^[\-\–\—\*\•\s]+",
        "",
        line,
    )

    line = re.sub(
        r"[:：\-–—\s]+$",
        "",
        line,
    )

    line = re.sub(
        r"\s+",
        " ",
        line,
    )

    return line.strip()


def is_heading_candidate(
    line: str,
) -> bool:
    stripped = line.strip()

    if not stripped:
        return False

    if len(stripped) > 80:
        return False

    normalized = normalize_heading(
        stripped
    )

    if not normalized:
        return False

    if normalized in KNOWN_HEADINGS:
        return True

    if stripped.endswith(
        (
            ":",
            "：",
        )
    ):
        return True

    letters = [
        character
        for character in stripped
        if character.isalpha()
    ]

    if (
        len(letters) >= 3
        and len(stripped.split()) <= 7
    ):
        uppercase_ratio = (
            sum(
                character.isupper()
                for character in letters
            )
            / len(letters)
        )

        if uppercase_ratio >= 0.85:
            return True

    return False


def percentile_dict(
    values: list[int],
) -> dict[str, float]:
    if not values:
        return {}

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    percentiles = {
        "min": float(
            np.min(array)
        ),
        "p01": float(
            np.percentile(array, 1)
        ),
        "p05": float(
            np.percentile(array, 5)
        ),
        "p25": float(
            np.percentile(array, 25)
        ),
        "median": float(
            np.percentile(array, 50)
        ),
        "p75": float(
            np.percentile(array, 75)
        ),
        "p95": float(
            np.percentile(array, 95)
        ),
        "p99": float(
            np.percentile(array, 99)
        ),
        "max": float(
            np.max(array)
        ),
        "mean": float(
            np.mean(array)
        ),
    }

    return percentiles


def duplicate_table(
    dataframe: pd.DataFrame,
    hash_column: str,
    group_name: str,
) -> pd.DataFrame:
    counts = (
        dataframe[
            hash_column
        ]
        .value_counts()
    )

    duplicate_hashes = set(
        counts[
            counts > 1
        ].index
    )

    duplicate_df = dataframe[
        dataframe[
            hash_column
        ].isin(
            duplicate_hashes
        )
    ][
        [
            "case_key",
            "split",
            "report_txt_path",
            hash_column,
        ]
    ].copy()

    if len(duplicate_df) == 0:
        return pd.DataFrame(
            columns=[
                "duplicate_group",
                "duplicate_group_size",
                "case_key",
                "split",
                "report_txt_path",
                hash_column,
            ]
        )

    ordered_hashes = sorted(
        duplicate_hashes
    )

    hash_to_group = {
        hash_value: (
            f"{group_name}_"
            f"{index:04d}"
        )
        for index, hash_value
        in enumerate(
            ordered_hashes,
            start=1,
        )
    }

    duplicate_df[
        "duplicate_group"
    ] = duplicate_df[
        hash_column
    ].map(
        hash_to_group
    )

    duplicate_df[
        "duplicate_group_size"
    ] = duplicate_df[
        hash_column
    ].map(
        counts
    ).astype(int)

    duplicate_df = duplicate_df[
        [
            "duplicate_group",
            "duplicate_group_size",
            "case_key",
            "split",
            "report_txt_path",
            hash_column,
        ]
    ].sort_values(
        [
            "duplicate_group",
            "case_key",
        ]
    )

    return duplicate_df


def main() -> None:
    print()
    print("=" * 76)
    print(
        " Phase 4 Canonical Report Manifest Builder v1"
    )
    print("=" * 76)

    dataset_df = read_csv(
        DATASET_MANIFEST
    )

    report_paths_df = read_csv(
        REPORT_PATHS
    )

    splits_df = read_csv(
        SPLITS
    )

    for name, dataframe in [
        (
            "dataset_manifest",
            dataset_df,
        ),
        (
            "report_paths",
            report_paths_df,
        ),
        (
            "splits",
            splits_df,
        ),
    ]:
        if len(dataframe) != EXPECTED_CASES:
            raise RuntimeError(
                f"{name} has {len(dataframe)} rows; "
                f"expected {EXPECTED_CASES}."
            )

        if dataframe[
            "case_key"
        ].duplicated().any():
            raise RuntimeError(
                f"Duplicate case_key values in {name}."
            )

    dataset_cases = set(
        dataset_df["case_key"]
    )

    report_cases = set(
        report_paths_df["case_key"]
    )

    split_cases = set(
        splits_df["case_key"]
    )

    if not (
        dataset_cases
        == report_cases
        == split_cases
    ):
        raise RuntimeError(
            "Case sets do not match between metadata files."
        )

    report_path_compare = (
        dataset_df[
            [
                "case_key",
                "report_txt_path",
            ]
        ]
        .merge(
            report_paths_df,
            on="case_key",
            how="outer",
            suffixes=(
                "_dataset",
                "_report_paths",
            ),
            validate="one_to_one",
        )
    )

    report_path_mismatch = report_path_compare[
        report_path_compare[
            "report_txt_path_dataset"
        ]
        != report_path_compare[
            "report_txt_path_report_paths"
        ]
    ]

    if len(report_path_mismatch) > 0:
        raise RuntimeError(
            f"{len(report_path_mismatch)} report-path "
            "mismatches were found."
        )

    split_compare = (
        dataset_df[
            [
                "case_key",
                "split",
            ]
        ]
        .merge(
            splits_df,
            on="case_key",
            how="outer",
            suffixes=(
                "_dataset",
                "_splits",
            ),
            validate="one_to_one",
        )
    )

    split_mismatch = split_compare[
        split_compare[
            "split_dataset"
        ]
        .str.lower()
        != split_compare[
            "split_splits"
        ]
        .str.lower()
    ]

    if len(split_mismatch) > 0:
        raise RuntimeError(
            f"{len(split_mismatch)} split mismatches "
            "were found."
        )

    source_df = dataset_df[
        [
            "case_key",
            "split",
            "report_txt_path",
            "has_deidentified_report_txt",
        ]
    ].copy()

    source_df["split"] = (
        source_df["split"]
        .str.strip()
        .str.lower()
    )

    split_counts = (
        source_df["split"]
        .value_counts()
        .to_dict()
    )

    for split, expected_count in (
        EXPECTED_SPLITS.items()
    ):
        actual_count = int(
            split_counts.get(
                split,
                0,
            )
        )

        if actual_count != expected_count:
            raise RuntimeError(
                f"{split} count is {actual_count}; "
                f"expected {expected_count}."
            )

    manifest_rows = []
    heading_counter = Counter()

    character_counts = []
    word_counts = []
    nonempty_line_counts = []
    byte_counts = []

    for row_number, (_, row) in enumerate(
        source_df.sort_values(
            "case_key"
        ).iterrows(),
        start=1,
    ):
        case_key = str(
            row["case_key"]
        )

        split = str(
            row["split"]
        )

        relative_path = Path(
            str(
                row["report_txt_path"]
            )
        )

        if relative_path.is_absolute():
            raise RuntimeError(
                f"Absolute report path found for {case_key}."
            )

        absolute_path = (
            CANONICAL_ROOT
            / relative_path
        ).resolve()

        try:
            absolute_path.relative_to(
                PHASE4.resolve()
            )
        except ValueError:
            raise RuntimeError(
                f"Report outside Phase4: {absolute_path}"
            )

        expected_filename = (
            f"{case_key}.txt"
        )

        if absolute_path.name != expected_filename:
            raise RuntimeError(
                f"Filename mismatch for {case_key}: "
                f"{absolute_path.name}"
            )

        if not absolute_path.exists():
            raise FileNotFoundError(
                f"Report missing: {absolute_path}"
            )

        raw_bytes = absolute_path.read_bytes()

        if len(raw_bytes) == 0:
            raise RuntimeError(
                f"Empty report file: {absolute_path}"
            )

        try:
            text = raw_bytes.decode(
                "utf-8-sig",
                errors="strict",
            )
        except UnicodeDecodeError as exc:
            raise RuntimeError(
                f"UTF-8 decode failed for {case_key}: {exc}"
            )

        stripped_text = text.strip()

        if not stripped_text:
            raise RuntimeError(
                f"Whitespace-only report: {case_key}"
            )

        normalized_text = normalize_report_text(
            stripped_text
        )

        raw_hash = sha256_bytes(
            raw_bytes
        )

        normalized_hash = sha256_bytes(
            normalized_text.encode(
                "utf-8"
            )
        )

        lines = text.splitlines()

        nonempty_lines = [
            line.strip()
            for line in lines
            if line.strip()
        ]

        words = re.findall(
            r"\S+",
            stripped_text,
            flags=re.UNICODE,
        )

        alphabetic_characters = sum(
            character.isalpha()
            for character in stripped_text
        )

        ascii_characters = sum(
            ord(character) < 128
            for character in stripped_text
        )

        ascii_ratio = (
            ascii_characters
            / len(stripped_text)
        )

        for line in nonempty_lines:
            if is_heading_candidate(
                line
            ):
                normalized_heading = (
                    normalize_heading(
                        line
                    )
                )

                if normalized_heading:
                    heading_counter[
                        normalized_heading
                    ] += 1

        character_count = len(
            stripped_text
        )

        word_count = len(
            words
        )

        nonempty_line_count = len(
            nonempty_lines
        )

        byte_count = len(
            raw_bytes
        )

        character_counts.append(
            character_count
        )

        word_counts.append(
            word_count
        )

        nonempty_line_counts.append(
            nonempty_line_count
        )

        byte_counts.append(
            byte_count
        )

        manifest_rows.append(
            {
                "case_key": case_key,
                "split": split,
                "report_txt_path": str(
                    relative_path
                ),
                "report_absolute_path": str(
                    absolute_path
                ),
                "report_filename": (
                    absolute_path.name
                ),
                "report_exists": True,
                "report_nonempty": True,
                "encoding": "utf-8-sig",
                "byte_count": (
                    byte_count
                ),
                "character_count": (
                    character_count
                ),
                "word_count": (
                    word_count
                ),
                "line_count": (
                    len(lines)
                ),
                "nonempty_line_count": (
                    nonempty_line_count
                ),
                "alphabetic_character_count": (
                    alphabetic_characters
                ),
                "ascii_character_ratio": (
                    ascii_ratio
                ),
                "raw_sha256": (
                    raw_hash
                ),
                "normalized_text_sha256": (
                    normalized_hash
                ),
            }
        )

        if (
            row_number % 250 == 0
            or row_number
            == EXPECTED_CASES
        ):
            print(
                f"Processed reports: "
                f"{row_number}/{EXPECTED_CASES}"
            )

    manifest_df = pd.DataFrame(
        manifest_rows
    )

    exact_duplicates_df = duplicate_table(
        manifest_df,
        hash_column="raw_sha256",
        group_name="exact",
    )

    normalized_duplicates_df = duplicate_table(
        manifest_df,
        hash_column=(
            "normalized_text_sha256"
        ),
        group_name="normalized",
    )

    raw_duplicate_counts = (
        manifest_df[
            "raw_sha256"
        ].value_counts()
    )

    normalized_duplicate_counts = (
        manifest_df[
            "normalized_text_sha256"
        ].value_counts()
    )

    manifest_df[
        "exact_duplicate_group_size"
    ] = manifest_df[
        "raw_sha256"
    ].map(
        raw_duplicate_counts
    ).astype(int)

    manifest_df[
        "normalized_duplicate_group_size"
    ] = manifest_df[
        "normalized_text_sha256"
    ].map(
        normalized_duplicate_counts
    ).astype(int)

    manifest_df.to_csv(
        REPORT_MANIFEST_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    exact_duplicates_df.to_csv(
        EXACT_DUPLICATES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    normalized_duplicates_df.to_csv(
        NORMALIZED_DUPLICATES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    heading_df = pd.DataFrame(
        [
            {
                "normalized_heading": heading,
                "report_line_frequency": count,
            }
            for heading, count
            in heading_counter.most_common()
        ]
    )

    heading_df.to_csv(
        HEADING_CANDIDATES_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    sample_sections = []

    for split in [
        "train",
        "val",
        "test",
    ]:
        split_df = (
            manifest_df[
                manifest_df["split"]
                == split
            ]
            .sort_values(
                "case_key"
            )
            .reset_index(
                drop=True
            )
        )

        selected_indices = np.unique(
            np.linspace(
                0,
                len(split_df) - 1,
                SAMPLES_PER_SPLIT,
                dtype=int,
            )
        )

        for index in selected_indices:
            sample_row = split_df.iloc[
                int(index)
            ]

            sample_path = Path(
                sample_row[
                    "report_absolute_path"
                ]
            )

            sample_text = sample_path.read_text(
                encoding="utf-8-sig"
            ).strip()

            sample_text = sample_text[
                :MAX_SAMPLE_CHARACTERS
            ]

            sample_sections.append(
                "\n".join(
                    [
                        "=" * 88,
                        (
                            f"CASE: "
                            f"{sample_row['case_key']}"
                        ),
                        (
                            f"SPLIT: "
                            f"{sample_row['split']}"
                        ),
                        (
                            f"PATH: "
                            f"{sample_row['report_txt_path']}"
                        ),
                        "-" * 88,
                        sample_text,
                        "",
                    ]
                )
            )

    SAMPLE_SNIPPETS_OUTPUT.write_text(
        "\n".join(
            sample_sections
        ),
        encoding="utf-8",
    )

    exact_duplicate_group_count = int(
        (
            raw_duplicate_counts > 1
        ).sum()
    )

    exact_duplicate_case_count = int(
        raw_duplicate_counts[
            raw_duplicate_counts > 1
        ].sum()
    )

    normalized_duplicate_group_count = int(
        (
            normalized_duplicate_counts > 1
        ).sum()
    )

    normalized_duplicate_case_count = int(
        normalized_duplicate_counts[
            normalized_duplicate_counts > 1
        ].sum()
    )

    summary = {
        "version": "v1",
        "generated_utc": utc_now(),
        "status": "PASSED",
        "counts": {
            "expected_reports": (
                EXPECTED_CASES
            ),
            "valid_reports": int(
                len(manifest_df)
            ),
            "missing_reports": 0,
            "empty_reports": 0,
            "encoding_errors": 0,
            "split_counts": {
                str(key): int(value)
                for key, value
                in split_counts.items()
            },
        },
        "text_statistics": {
            "bytes": percentile_dict(
                byte_counts
            ),
            "characters": percentile_dict(
                character_counts
            ),
            "words": percentile_dict(
                word_counts
            ),
            "nonempty_lines": percentile_dict(
                nonempty_line_counts
            ),
        },
        "duplicate_audit": {
            "exact_duplicate_groups": (
                exact_duplicate_group_count
            ),
            "cases_in_exact_duplicate_groups": (
                exact_duplicate_case_count
            ),
            "normalized_duplicate_groups": (
                normalized_duplicate_group_count
            ),
            "cases_in_normalized_duplicate_groups": (
                normalized_duplicate_case_count
            ),
        },
        "heading_candidates": {
            "unique_heading_candidates": int(
                len(heading_df)
            ),
            "top_20": (
                heading_df.head(20)
                .to_dict(
                    orient="records"
                )
            ),
        },
        "outputs": {
            "canonical_report_manifest": str(
                REPORT_MANIFEST_OUTPUT
            ),
            "exact_duplicates": str(
                EXACT_DUPLICATES_OUTPUT
            ),
            "normalized_duplicates": str(
                NORMALIZED_DUPLICATES_OUTPUT
            ),
            "heading_candidates": str(
                HEADING_CANDIDATES_OUTPUT
            ),
            "sample_snippets": str(
                SAMPLE_SNIPPETS_OUTPUT
            ),
        },
    }

    SUMMARY_OUTPUT.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 76)
    print(
        " Phase 4 Canonical Report Manifest Summary"
    )
    print("=" * 76)
    print(
        f"Validation status             : PASSED"
    )
    print(
        f"Valid reports                : "
        f"{len(manifest_df)}/{EXPECTED_CASES}"
    )
    print(
        f"Missing reports              : 0"
    )
    print(
        f"Empty reports                : 0"
    )
    print(
        f"Encoding errors              : 0"
    )
    print(
        f"Split counts                 : "
        f"{split_counts}"
    )
    print(
        f"Exact duplicate groups       : "
        f"{exact_duplicate_group_count}"
    )
    print(
        f"Cases in exact duplicate set : "
        f"{exact_duplicate_case_count}"
    )
    print(
        f"Normalized duplicate groups  : "
        f"{normalized_duplicate_group_count}"
    )
    print(
        f"Cases in normalized dup set  : "
        f"{normalized_duplicate_case_count}"
    )
    print(
        f"Unique heading candidates    : "
        f"{len(heading_df)}"
    )
    print()
    print(
        f"Manifest : {REPORT_MANIFEST_OUTPUT}"
    )
    print(
        f"Samples  : {SAMPLE_SNIPPETS_OUTPUT}"
    )
    print(
        f"Summary  : {SUMMARY_OUTPUT}"
    )
    print("=" * 76)
    print()
    print(
        "Phase 4 canonical report manifest "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
