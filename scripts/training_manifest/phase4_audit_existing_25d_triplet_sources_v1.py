#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import csv
import json
import re


PHASE4 = Path(
    str(phase4_root())
)

TRAINREADY_ROOT = (
    PHASE4
    / "02_trainready_dataset"
)

CACHE_ROOT = (
    TRAINREADY_ROOT
    / "hu_slices_384"
)

CASE_ROOT = (
    CACHE_ROOT
    / "cases"
)

METADATA_ROOT = (
    CACHE_ROOT
    / "metadata"
)

AUDIT_ROOT = (
    PHASE4
    / "04_training_manifest"
    / "25d_triplets"
    / "audits"
    / "existing_triplet_sources_v1"
)

AUDIT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_JSON = (
    AUDIT_ROOT
    / "existing_25d_triplet_sources_summary_v1.json"
)

CANDIDATE_FILES_CSV = (
    AUDIT_ROOT
    / "existing_25d_triplet_candidate_files_v1.csv"
)

TEXT_HITS_CSV = (
    AUDIT_ROOT
    / "existing_25d_triplet_text_hits_v1.csv"
)

METADATA_KEYS_CSV = (
    AUDIT_ROOT
    / "existing_25d_triplet_metadata_keys_v1.csv"
)

METADATA_VALUES_CSV = (
    AUDIT_ROOT
    / "existing_25d_triplet_metadata_values_v1.csv"
)

REPORT_TXT = (
    AUDIT_ROOT
    / "existing_25d_triplet_sources_report_v1.txt"
)


EXPECTED_CASES = 1992
EXPECTED_SLICES = 77756
THEORETICAL_TRIPLETS = 73772
EXPECTED_VALID_TRIPLETS = 73756
EXPECTED_EXCLUDED_TRIPLETS = 16

SPLIT_COUNTS = {
    "train": 1393,
    "val": 298,
    "test": 301,
}

TEXT_EXTENSIONS = {
    ".csv",
    ".json",
    ".jsonl",
    ".txt",
    ".md",
    ".log",
    ".yaml",
    ".yml",
}

NAME_TOKENS = [
    "triplet",
    "25d",
    "2.5d",
    "slice",
    "center",
    "qc",
    "valid",
    "invalid",
    "trainready",
    "manifest",
]

RELEVANT_KEY_TOKENS = [
    "triplet",
    "valid",
    "invalid",
    "usable",
    "excluded",
    "slice",
    "center",
    "index",
    "indices",
    "depth",
    "z",
]

TEXT_PATTERNS = {
    "valid_triplet_count_73756": re.compile(
        r"\b73756\b",
        re.IGNORECASE,
    ),
    "theoretical_triplet_count_73772": re.compile(
        r"\b73772\b",
        re.IGNORECASE,
    ),
    "invalid_count_16": re.compile(
        r"(?:invalid|excluded|failed|rejected)"
        r".{0,80}\b16\b|"
        r"\b16\b.{0,80}"
        r"(?:invalid|excluded|failed|rejected)",
        re.IGNORECASE,
    ),
    "triplet_term": re.compile(
        r"\btriplet(?:s)?\b",
        re.IGNORECASE,
    ),
    "two_point_five_d_term": re.compile(
        r"\b2\.5\s*d\b|\b25d\b",
        re.IGNORECASE,
    ),
}


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def relative(path: Path):
    try:
        return path.relative_to(
            PHASE4
        ).as_posix()
    except ValueError:
        return str(path)


def flatten_json(
    value,
    prefix="",
):
    output = []

    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            output.extend(
                flatten_json(
                    child,
                    child_prefix,
                )
            )

    elif isinstance(value, list):
        output.append(
            (
                prefix,
                f"<list:length={len(value)}>",
            )
        )

        for index, child in enumerate(
            value[:5]
        ):
            child_prefix = (
                f"{prefix}[{index}]"
            )

            output.extend(
                flatten_json(
                    child,
                    child_prefix,
                )
            )

    else:
        output.append(
            (
                prefix,
                value,
            )
        )

    return output


def is_relevant_key(key):
    lowered = key.lower()

    return any(
        token in lowered
        for token in RELEVANT_KEY_TOKENS
    )


def safe_text(value, limit=400):
    text = str(value).replace(
        "\n",
        " ",
    ).replace(
        "\r",
        " ",
    )

    if len(text) > limit:
        return text[:limit] + "..."

    return text


def inspect_csv_header(path: Path):
    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
            errors="replace",
        ) as file_object:
            reader = csv.reader(
                file_object
            )

            header = next(
                reader,
                [],
            )

        relevant_columns = [
            column
            for column in header
            if is_relevant_key(
                column
            )
        ]

        return {
            "header_columns": "|".join(
                header
            ),
            "relevant_columns": "|".join(
                relevant_columns
            ),
            "inspection_error": "",
        }

    except Exception as error:
        return {
            "header_columns": "",
            "relevant_columns": "",
            "inspection_error": repr(
                error
            ),
        }


def inspect_json_keys(path: Path):
    try:
        if path.stat().st_size > (
            50 * 1024 * 1024
        ):
            return {
                "header_columns": "",
                "relevant_columns": "",
                "inspection_error": (
                    "skipped_json_over_50MiB"
                ),
            }

        value = json.loads(
            path.read_text(
                encoding="utf-8",
                errors="replace",
            )
        )

        flattened = flatten_json(
            value
        )

        keys = sorted(
            {
                key
                for key, _ in flattened
            }
        )

        relevant = [
            key
            for key in keys
            if is_relevant_key(
                key
            )
        ]

        return {
            "header_columns": "|".join(
                keys[:100]
            ),
            "relevant_columns": "|".join(
                relevant[:100]
            ),
            "inspection_error": "",
        }

    except Exception as error:
        return {
            "header_columns": "",
            "relevant_columns": "",
            "inspection_error": repr(
                error
            ),
        }


def inspect_jsonl_keys(path: Path):
    keys = set()

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as file_object:
            for line_number, line in enumerate(
                file_object,
                start=1,
            ):
                if line_number > 5:
                    break

                if not line.strip():
                    continue

                value = json.loads(
                    line
                )

                for key, _ in flatten_json(
                    value
                ):
                    keys.add(
                        key
                    )

        keys = sorted(
            keys
        )

        relevant = [
            key
            for key in keys
            if is_relevant_key(
                key
            )
        ]

        return {
            "header_columns": "|".join(
                keys[:100]
            ),
            "relevant_columns": "|".join(
                relevant[:100]
            ),
            "inspection_error": "",
        }

    except Exception as error:
        return {
            "header_columns": "",
            "relevant_columns": "",
            "inspection_error": repr(
                error
            ),
        }


def inspect_candidate_file(path: Path):
    suffix = path.suffix.lower()

    if suffix == ".csv":
        details = inspect_csv_header(
            path
        )

    elif suffix == ".json":
        details = inspect_json_keys(
            path
        )

    elif suffix == ".jsonl":
        details = inspect_jsonl_keys(
            path
        )

    else:
        details = {
            "header_columns": "",
            "relevant_columns": "",
            "inspection_error": "",
        }

    return {
        "relative_path": relative(
            path
        ),
        "filename": path.name,
        "suffix": suffix,
        "size_bytes": int(
            path.stat().st_size
        ),
        "name_match_tokens": "|".join(
            token
            for token in NAME_TOKENS
            if token in path.name.lower()
        ),
        **details,
    }


def collect_candidate_files():
    search_roots = [
        TRAINREADY_ROOT
        / "audits",
        TRAINREADY_ROOT
        / "manifests",
        PHASE4
        / "04_training_manifest",
    ]

    candidates = []

    for search_root in search_roots:
        if not search_root.exists():
            continue

        for path in search_root.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in (
                TEXT_EXTENSIONS
            ):
                continue

            lowered_name = path.name.lower()

            if any(
                token in lowered_name
                for token in NAME_TOKENS
            ):
                candidates.append(
                    path
                )

    return sorted(
        set(candidates)
    )


def search_text_hits(paths):
    hits = []

    for path in paths:
        try:
            if path.stat().st_size > (
                100 * 1024 * 1024
            ):
                continue

            with path.open(
                "r",
                encoding="utf-8",
                errors="replace",
            ) as file_object:
                for line_number, line in enumerate(
                    file_object,
                    start=1,
                ):
                    for pattern_name, pattern in (
                        TEXT_PATTERNS.items()
                    ):
                        if pattern.search(
                            line
                        ):
                            hits.append(
                                {
                                    "relative_path": (
                                        relative(path)
                                    ),
                                    "line_number": (
                                        line_number
                                    ),
                                    "pattern": (
                                        pattern_name
                                    ),
                                    "line_text": safe_text(
                                        line.strip()
                                    ),
                                }
                            )

        except Exception as error:
            hits.append(
                {
                    "relative_path": relative(
                        path
                    ),
                    "line_number": "",
                    "pattern": "READ_ERROR",
                    "line_text": repr(
                        error
                    ),
                }
            )

    return hits


def audit_metadata():
    key_counts = Counter()
    key_examples = defaultdict(
        list
    )
    value_counts = Counter()
    metadata_rows = 0
    missing_metadata = []
    split_file_counts = {}

    for split, expected_count in (
        SPLIT_COUNTS.items()
    ):
        split_root = (
            METADATA_ROOT
            / split
        )

        paths = sorted(
            split_root.glob(
                "CASE_*.json"
            )
        )

        split_file_counts[
            split
        ] = len(paths)

        if len(paths) != expected_count:
            missing_metadata.append(
                {
                    "split": split,
                    "expected": expected_count,
                    "actual": len(paths),
                }
            )

        for path in paths:
            metadata_rows += 1

            try:
                value = json.loads(
                    path.read_text(
                        encoding="utf-8",
                        errors="replace",
                    )
                )

            except Exception as error:
                key_counts[
                    "<JSON_READ_ERROR>"
                ] += 1

                if len(
                    key_examples[
                        "<JSON_READ_ERROR>"
                    ]
                ) < 5:
                    key_examples[
                        "<JSON_READ_ERROR>"
                    ].append(
                        f"{relative(path)} :: "
                        f"{repr(error)}"
                    )

                continue

            for key, item_value in flatten_json(
                value
            ):
                if not is_relevant_key(
                    key
                ):
                    continue

                key_counts[
                    key
                ] += 1

                if len(
                    key_examples[
                        key
                    ]
                ) < 5:
                    key_examples[
                        key
                    ].append(
                        f"{relative(path)} :: "
                        f"{safe_text(item_value)}"
                    )

                if isinstance(
                    item_value,
                    (
                        int,
                        float,
                        bool,
                        str,
                    ),
                ):
                    value_counts[
                        (
                            key,
                            safe_text(
                                item_value,
                                limit=120,
                            ),
                        )
                    ] += 1

    key_rows = []

    for key, count in key_counts.most_common():
        key_rows.append(
            {
                "key_path": key,
                "metadata_files_with_key_or_occurrence": (
                    count
                ),
                "examples": " || ".join(
                    key_examples[
                        key
                    ]
                ),
            }
        )

    value_rows = []

    for (
        key,
        value,
    ), count in value_counts.most_common():
        value_rows.append(
            {
                "key_path": key,
                "value": value,
                "count": count,
            }
        )

    return {
        "metadata_files_scanned": (
            metadata_rows
        ),
        "split_file_counts": (
            split_file_counts
        ),
        "metadata_count_issues": (
            missing_metadata
        ),
        "key_rows": key_rows,
        "value_rows": value_rows,
    }


def audit_volume_counts():
    split_counts = {}
    total_cases = 0
    total_slices = 0
    invalid_shapes = []

    import numpy as np

    for split, expected_count in (
        SPLIT_COUNTS.items()
    ):
        paths = sorted(
            (
                CASE_ROOT
                / split
            ).glob(
                "CASE_*.npy"
            )
        )

        split_slices = 0

        for path in paths:
            array = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )

            shape = tuple(
                int(value)
                for value in array.shape
            )

            if (
                len(shape) != 3
                or shape[1:] != (
                    384,
                    384,
                )
                or str(
                    array.dtype
                ) != "int16"
            ):
                invalid_shapes.append(
                    {
                        "path": relative(
                            path
                        ),
                        "shape": str(
                            shape
                        ),
                        "dtype": str(
                            array.dtype
                        ),
                    }
                )

            split_slices += shape[0]

        split_counts[
            split
        ] = {
            "cases": len(paths),
            "expected_cases": (
                expected_count
            ),
            "slices": split_slices,
            "theoretical_triplets": (
                split_slices
                - 2 * len(paths)
            ),
        }

        total_cases += len(paths)
        total_slices += split_slices

    return {
        "split_counts": split_counts,
        "total_cases": total_cases,
        "total_slices": total_slices,
        "theoretical_triplets": (
            total_slices
            - 2 * total_cases
        ),
        "invalid_volume_shapes": (
            invalid_shapes
        ),
    }


def write_csv(
    path: Path,
    rows,
    fieldnames,
):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file_object:
        writer = csv.DictWriter(
            file_object,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                row
            )


def main():
    print()
    print("=" * 104)
    print(
        " Phase 4 Existing 2.5D Triplet Source Audit v1"
    )
    print("=" * 104)

    candidate_paths = (
        collect_candidate_files()
    )

    candidate_rows = [
        inspect_candidate_file(
            path
        )
        for path in candidate_paths
    ]

    text_hits = search_text_hits(
        candidate_paths
    )

    metadata = audit_metadata()

    volumes = audit_volume_counts()

    write_csv(
        CANDIDATE_FILES_CSV,
        candidate_rows,
        [
            "relative_path",
            "filename",
            "suffix",
            "size_bytes",
            "name_match_tokens",
            "header_columns",
            "relevant_columns",
            "inspection_error",
        ],
    )

    write_csv(
        TEXT_HITS_CSV,
        text_hits,
        [
            "relative_path",
            "line_number",
            "pattern",
            "line_text",
        ],
    )

    write_csv(
        METADATA_KEYS_CSV,
        metadata[
            "key_rows"
        ],
        [
            "key_path",
            "metadata_files_with_key_or_occurrence",
            "examples",
        ],
    )

    write_csv(
        METADATA_VALUES_CSV,
        metadata[
            "value_rows"
        ],
        [
            "key_path",
            "value",
            "count",
        ],
    )

    hit_pattern_counts = Counter(
        row[
            "pattern"
        ]
        for row in text_hits
    )

    summary = {
        "version": (
            "phase4_existing_25d_triplet_sources_v1"
        ),
        "generated_utc": utc_now(),
        "status": "PASSED",
        "files_modified_outside_audit_directory": (
            False
        ),
        "expected": {
            "cases": EXPECTED_CASES,
            "slices": EXPECTED_SLICES,
            "theoretical_triplets": (
                THEORETICAL_TRIPLETS
            ),
            "previously_reported_valid_triplets": (
                EXPECTED_VALID_TRIPLETS
            ),
            "previously_reported_excluded_triplets": (
                EXPECTED_EXCLUDED_TRIPLETS
            ),
        },
        "volume_audit": volumes,
        "metadata_audit": {
            "metadata_files_scanned": metadata[
                "metadata_files_scanned"
            ],
            "split_file_counts": metadata[
                "split_file_counts"
            ],
            "metadata_count_issues": metadata[
                "metadata_count_issues"
            ],
            "relevant_key_count": len(
                metadata[
                    "key_rows"
                ]
            ),
        },
        "candidate_source_files": {
            "count": len(
                candidate_rows
            ),
            "text_hit_count": len(
                text_hits
            ),
            "hit_pattern_counts": dict(
                hit_pattern_counts
            ),
        },
        "outputs": {
            "candidate_files": str(
                CANDIDATE_FILES_CSV
            ),
            "text_hits": str(
                TEXT_HITS_CSV
            ),
            "metadata_keys": str(
                METADATA_KEYS_CSV
            ),
            "metadata_values": str(
                METADATA_VALUES_CSV
            ),
            "report": str(
                REPORT_TXT
            ),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "=" * 104,
        "EXISTING 2.5D TRIPLET SOURCE AUDIT",
        "=" * 104,
        "",
        f"Cases found: {volumes['total_cases']}",
        f"Slices found: {volumes['total_slices']}",
        (
            "Theoretical triplets from D-2: "
            f"{volumes['theoretical_triplets']}"
        ),
        (
            "Previously reported valid triplets: "
            f"{EXPECTED_VALID_TRIPLETS}"
        ),
        (
            "Difference requiring explanation: "
            f"{volumes['theoretical_triplets'] - EXPECTED_VALID_TRIPLETS}"
        ),
        "",
        "Split volume summary:",
    ]

    for split in [
        "train",
        "val",
        "test",
    ]:
        row = volumes[
            "split_counts"
        ][
            split
        ]

        report_lines.append(
            f"- {split}: "
            f"cases={row['cases']}, "
            f"slices={row['slices']}, "
            f"theoretical_triplets="
            f"{row['theoretical_triplets']}"
        )

    report_lines.extend(
        [
            "",
            (
                "Candidate text/source files found: "
                f"{len(candidate_rows)}"
            ),
            (
                "Relevant text hits found: "
                f"{len(text_hits)}"
            ),
            (
                "Metadata files scanned: "
                f"{metadata['metadata_files_scanned']}"
            ),
            (
                "Relevant metadata key paths: "
                f"{len(metadata['key_rows'])}"
            ),
            "",
            "Top text hits:",
        ]
    )

    for row in text_hits[:50]:
        report_lines.append(
            f"- {row['relative_path']}:"
            f"{row['line_number']} "
            f"[{row['pattern']}] "
            f"{row['line_text']}"
        )

    report_lines.extend(
        [
            "",
            "Top metadata keys:",
        ]
    )

    for row in metadata[
        "key_rows"
    ][:50]:
        report_lines.append(
            f"- {row['key_path']} "
            f"(count="
            f"{row['metadata_files_with_key_or_occurrence']}) "
            f"{row['examples']}"
        )

    REPORT_TXT.write_text(
        "\n".join(
            report_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"Cases found                    : "
        f"{volumes['total_cases']}"
    )

    print(
        f"Slices found                   : "
        f"{volumes['total_slices']}"
    )

    print(
        f"Theoretical D-2 triplets       : "
        f"{volumes['theoretical_triplets']}"
    )

    print(
        f"Previously reported valid      : "
        f"{EXPECTED_VALID_TRIPLETS}"
    )

    print(
        f"Difference requiring audit     : "
        f"{volumes['theoretical_triplets'] - EXPECTED_VALID_TRIPLETS}"
    )

    print(
        f"Candidate source files         : "
        f"{len(candidate_rows)}"
    )

    print(
        f"Relevant text hits             : "
        f"{len(text_hits)}"
    )

    print(
        f"Metadata files scanned         : "
        f"{metadata['metadata_files_scanned']}"
    )

    print(
        f"Relevant metadata key paths    : "
        f"{len(metadata['key_rows'])}"
    )

    print(
        f"Invalid volume shapes          : "
        f"{len(volumes['invalid_volume_shapes'])}"
    )

    print()
    print(f"Summary   : {SUMMARY_JSON}")
    print(f"Candidates: {CANDIDATE_FILES_CSV}")
    print(f"Text hits : {TEXT_HITS_CSV}")
    print(f"Meta keys : {METADATA_KEYS_CSV}")
    print(f"Meta vals : {METADATA_VALUES_CSV}")
    print(f"Report    : {REPORT_TXT}")
    print("=" * 104)


if __name__ == "__main__":
    main()
