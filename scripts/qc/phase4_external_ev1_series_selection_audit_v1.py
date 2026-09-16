#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from hrct_public.paths import phase4_root, require_env_path

from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import pydicom


EXTERNAL_ROOT = require_env_path(
    "HRCT_EXTERNAL_SOURCE_ROOT"
)

PHASE4 = phase4_root()

EV1_ROOT = (
    PHASE4
    / "04_external_validation"
    / "EV1"
)

MANIFEST_DIR = EV1_ROOT / "manifests"
AUDIT_DIR = EV1_ROOT / "audits"

INPUT_MANIFEST = (
    MANIFEST_DIR /
    "external_report_manifest_v1.csv"
)

OUTPUT_MANIFEST = (
    MANIFEST_DIR /
    "ev1_selected_series_manifest_v1.csv"
)

OUTPUT_AUDIT = (
    AUDIT_DIR /
    "ev1_series_selection_audit_v1.csv"
)


def sha256_short(value: str) -> str:
    return hashlib.sha256(
        value.encode()
    ).hexdigest()[:20]


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_series(case_root: Path):

    series = defaultdict(list)

    for f in case_root.rglob("*"):

        if not f.is_file():
            continue

        try:
            ds = pydicom.dcmread(
                str(f),
                stop_before_pixels=True
            )

            series[
                str(ds.SeriesInstanceUID)
            ].append(ds)

        except Exception:
            pass

    return series


def is_candidate(ds, count):

    image_type = "|".join(
        [
            str(x).upper()
            for x in getattr(
                ds,
                "ImageType",
                []
            )
        ]
    )

    return (
        getattr(ds, "Modality", "") == "CT"
        and "AXIAL" in image_type
        and "ORIGINAL" in image_type
        and "PRIMARY" in image_type
        and count > 10
    )


def score(ds, count):

    value = 0

    image_type = "|".join(
        [
            str(x).upper()
            for x in getattr(
                ds,
                "ImageType",
                []
            )
        ]
    )

    if "AXIAL" in image_type:
        value += 50

    if "ORIGINAL" in image_type:
        value += 20

    if "PRIMARY" in image_type:
        value += 20

    if (
        str(
            getattr(
                ds,
                "PatientPosition",
                ""
            )
        ).upper()
        == "HFS"
    ):
        value += 1

    value += min(count, 10000) / 10000

    return value


def main():

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with INPUT_MANIFEST.open(
        encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        reader.fieldnames = [
            x.lstrip("\ufeff")
            for x in reader.fieldnames
        ]

        if "case_id" in reader.fieldnames:
            cases = [
                row["case_id"]
                for row in reader
            ]

        elif "case" in reader.fieldnames:
            cases = [
                row["case"]
                for row in reader
            ]

        else:
            raise RuntimeError(
                f"External manifest missing case identifier column: {reader.fieldnames}"
            )


    manifest = []
    audit = []


    for case in sorted(cases):

        root = (
            EXTERNAL_ROOT
            / case
            / "DICOM"
        )

        candidates=[]

        for uid,items in read_series(root).items():

            ds = items[0]

            if is_candidate(
                ds,
                len(items)
            ):
                candidates.append(
                    (
                        uid,
                        ds,
                        len(items)
                    )
                )


        candidates.sort(
            key=lambda x:
            (
                score(x[1],x[2]),
                x[0]
            ),
            reverse=True
        )


        if not candidates:

            audit.append(
                {
                    "case_id":case,
                    "status":"NO_CANDIDATE"
                }
            )

            continue


        uid,ds,count = candidates[0]


        manifest.append(
            {
                "case_id":case,
                "series_uid_hash":
                    sha256_short(uid),
                "slice_count":count,
                "rows":ds.Rows,
                "columns":ds.Columns,
                "slice_thickness":
                    getattr(
                        ds,
                        "SliceThickness",
                        ""
                    ),
                "patient_position":
                    getattr(
                        ds,
                        "PatientPosition",
                        ""
                    ),
                "selection_reason":
                    "deterministic_geometry_first_selection"
            }
        )


        audit.append(
            {
                "case_id":case,
                "candidate_count":
                    len(candidates),
                "selected_slice_count":
                    count,
                "selected_series_description":
                    getattr(
                        ds,
                        "SeriesDescription",
                        ""
                    ),
                "selected_protocol_name":
                    getattr(
                        ds,
                        "ProtocolName",
                        ""
                    ),
                "selected_position":
                    getattr(
                        ds,
                        "PatientPosition",
                        ""
                    ),
                "status":"SELECTED",
                "generated_utc":
                    utc_now()
            }
        )


    if not manifest:
        raise RuntimeError(
            "No valid external series selected."
        )

    with OUTPUT_MANIFEST.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer=csv.DictWriter(
            f,
            fieldnames=manifest[0].keys()
        )

        writer.writeheader()
        writer.writerows(manifest)


    with OUTPUT_AUDIT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer=csv.DictWriter(
            f,
            fieldnames=audit[0].keys()
        )

        writer.writeheader()
        writer.writerows(audit)


    print(
        "Selected:",
        len(manifest)
    )

    print(
        OUTPUT_MANIFEST
    )


if __name__=="__main__":
    main()
