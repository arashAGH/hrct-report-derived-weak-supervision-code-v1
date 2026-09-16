#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
from collections import Counter
import csv
import hashlib
import sys


PHASE4 = Path(
    str(phase4_root())
)

EV1 = (
    PHASE4
    / "04_external_validation"
    / "EV1"
)

MANIFEST = (
    EV1
    / "manifests"
    / "ev1_selected_series_manifest_v1.csv"
)

AUDIT = (
    EV1
    / "audits"
    / "ev1_selection_validation_summary_v1.csv"
)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def main():

    if not MANIFEST.exists():
        raise FileNotFoundError(
            MANIFEST
        )

    with MANIFEST.open(
        encoding="utf-8-sig"
    ) as f:
        rows = list(
            csv.DictReader(f)
        )


    checks = []


    checks.append(
        {
            "check":
            "case_count",
            "value":
            len(rows),
            "status":
            "PASS"
            if len(rows)==224
            else "FAIL"
        }
    )


    case_ids = [
        r["case_id"]
        for r in rows
    ]

    duplicates = [
        x for x,c in Counter(case_ids).items()
        if c > 1
    ]

    checks.append(
        {
            "check":
            "duplicate_case_ids",
            "value":
            len(duplicates),
            "status":
            "PASS"
            if not duplicates
            else "FAIL"
        }
    )


    hashes = [
        r["series_uid_hash"]
        for r in rows
    ]

    duplicate_hashes = [
        x for x,c in Counter(hashes).items()
        if c > 1
    ]

    checks.append(
        {
            "check":
            "duplicate_series_hash",
            "value":
            len(duplicate_hashes),
            "status":
            "PASS"
            if not duplicate_hashes
            else "FAIL"
        }
    )


    bad_slices = [
        r["case_id"]
        for r in rows
        if int(r["slice_count"]) <= 10
    ]

    checks.append(
        {
            "check":
            "minimum_slice_count",
            "value":
            len(bad_slices),
            "status":
            "PASS"
            if not bad_slices
            else "FAIL"
        }
    )


    bad_geometry = [
        r["case_id"]
        for r in rows
        if (
            int(r["rows"]) != 512
            or int(r["columns"]) != 512
        )
    ]

    checks.append(
        {
            "check":
            "image_geometry_512",
            "value":
            len(bad_geometry),
            "status":
            "PASS"
            if not bad_geometry
            else "FAIL"
        }
    )


    txt = MANIFEST.read_text(
        encoding="utf-8-sig"
    ).upper()

    checks.append(
        {
            "check":
            "release_manifest_no_razi",
            "value":
            "RAZI" in txt,
            "status":
            "PASS"
            if "RAZI" not in txt
            else "FAIL"
        }
    )


    AUDIT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with AUDIT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "check",
                "value",
                "status"
            ]
        )

        writer.writeheader()
        writer.writerows(checks)


    print("="*60)
    print("EV1 SELECTION VALIDATION")
    print("="*60)

    failed = False

    for c in checks:
        print(
            c["check"],
            ":",
            c["value"],
            c["status"]
        )

        if c["status"] != "PASS":
            failed=True


    if failed:
        sys.exit(1)


    print()
    print("ALL CHECKS PASSED")
    print()
    print(
        "SHA256:",
        sha256_file(MANIFEST)
    )


if __name__=="__main__":
    main()
