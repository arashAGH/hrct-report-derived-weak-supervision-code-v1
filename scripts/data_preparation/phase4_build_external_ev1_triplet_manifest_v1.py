#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import csv
import json
import numpy as np
import os


PHASE4 = Path(
    os.environ["HRCT_PHASE4_ROOT"]
)

EV1 = (
    PHASE4
    / "04_external_validation"
    / "EV1"
)

CACHE = (
    EV1
    / "hu384_cache"
    / "cases"
)

MANIFEST_DIR = (
    EV1
    / "manifests"
)

OUT = (
    MANIFEST_DIR
    / "ev1_25d_triplet_manifest_v1.csv"
)


def main():

    rows=[]

    cases = sorted(
        [
            p.parent.name
            for p in CACHE.rglob("volume.npy")
        ]
    )

    for case_id in cases:

        volume_path = (
            CACHE
            / case_id
            / "volume.npy"
        )

        x=np.load(
            volume_path,
            mmap_mode="r"
        )

        n=x.shape[0]

        if n < 3:
            raise RuntimeError(
                f"{case_id}: insufficient slices"
            )

        for i in range(
            1,
            n-1
        ):

            rows.append(
                {
                    "case_id":case_id,
                    "slice_index":i,
                    "previous_slice_index":i-1,
                    "center_slice_index":i,
                    "next_slice_index":i+1,
                    "previous_z_mm":"",
                    "center_z_mm":"",
                    "next_z_mm":"",
                    "volume_path":str(volume_path),
                    "slice_count":n,
                    "triplet_qc":"valid"
                }
            )


    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUT.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w=csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        w.writeheader()
        w.writerows(rows)


    print("cases:",len(cases))
    print("triplets:",len(rows))
    print(OUT)


if __name__=="__main__":
    main()
