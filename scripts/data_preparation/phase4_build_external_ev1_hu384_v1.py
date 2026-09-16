#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from hrct_public.paths import phase4_root, require_env_path

from pathlib import Path
import csv
import json
import shutil
from datetime import datetime, timezone

import numpy as np
import pydicom

from PIL import Image
from scipy import ndimage


PHASE4 = phase4_root()

EXTERNAL_ROOT = require_env_path(
    "HRCT_EXTERNAL_SOURCE_ROOT"
)

EV1_ROOT = (
    PHASE4
    / "04_external_validation"
    / "EV1"
)

MANIFEST = (
    EV1_ROOT
    / "manifests"
    / "ev1_selected_series_manifest_v1.csv"
)

OUTPUT_ROOT = (
    EV1_ROOT
    / "hu384_cache"
)

CASE_ROOT = (
    OUTPUT_ROOT
    / "cases"
)

META_ROOT = (
    OUTPUT_ROOT
    / "metadata"
)

AUDIT_ROOT = (
    EV1_ROOT
    / "audits"
)

SUMMARY = (
    AUDIT_ROOT
    / "ev1_hu384_build_summary_v1.json"
)

TARGET_SIZE = 384

AIR_HU = -1024.0
BODY_THRESHOLD = -850.0


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_manifest():

    with MANIFEST.open(
        encoding="utf-8-sig"
    ) as f:

        return list(
            csv.DictReader(f)
        )



def largest_body_component(
    hu_slice
):
    mask = (
        hu_slice
        > BODY_THRESHOLD
    )

    labels, n = ndimage.label(
        mask
    )

    if n == 0:
        return mask.astype(bool)

    sizes = ndimage.sum(
        mask,
        labels,
        range(1, n + 1)
    )

    largest = (
        np.argmax(sizes)
        + 1
    )

    largest_mask = (
        labels == largest
    )

    largest_mask = ndimage.binary_fill_holes(
        largest_mask
    )

    largest_mask = ndimage.binary_closing(
        largest_mask,
        structure=np.ones(
            (9,9),
            dtype=bool
        ),
        iterations=1
    )

    return largest_mask.astype(bool)


def compute_crop(
    volume
):

    _, h, w = volume.shape

    union_mask = np.zeros(
        (h,w),
        dtype=bool
    )

    valid_mask_slices = 0

    for s in volume:

        body_mask = largest_body_component(
            s
        )

        if (
            body_mask.sum()
            >= 0.03*h*w
        ):
            union_mask |= body_mask
            valid_mask_slices += 1


    if (
        valid_mask_slices == 0
        or union_mask.sum()
        < 0.08*h*w
    ):
        return {
            "y0":0,
            "y1":h,
            "x0":0,
            "x1":w,
            "fallback_full_frame":True
        }


    y,x = np.where(
        union_mask
    )


    margin = max(
        16,
        int(
            round(
                0.05
                *
                max(h,w)
            )
        )
    )


    return {
        "y0":max(0,int(y.min())-margin),
        "y1":min(h,int(y.max())+1+margin),
        "x0":max(0,int(x.min())-margin),
        "x1":min(w,int(x.max())+1+margin),
        "fallback_full_frame":False
    }


def resize_slice(
    slice_hu,
    crop
):

    cropped = slice_hu[
        crop["y0"]:crop["y1"],
        crop["x0"]:crop["x1"]
    ].astype(
        np.float32,
        copy=False
    )


    side = max(
        cropped.shape
    )


    canvas = np.full(
        (side,side),
        AIR_HU,
        dtype=np.float32
    )


    oy = (
        side-cropped.shape[0]
    )//2

    ox = (
        side-cropped.shape[1]
    )//2


    canvas[
        oy:oy+cropped.shape[0],
        ox:ox+cropped.shape[1]
    ] = cropped


    img = Image.fromarray(
        canvas,
        mode="F"
    )


    out = img.resize(
        (TARGET_SIZE,TARGET_SIZE),
        Image.Resampling.BILINEAR
    )


    return np.rint(
        np.asarray(
            out,
            dtype=np.float32
        )
    ).clip(
        -32768,
        32767
    ).astype(
        np.int16
    )


def read_series(case_id):

    root = (
        EXTERNAL_ROOT
        / case_id
        / "DICOM"
    )

    files=[]

    for p in root.rglob("*"):

        if p.is_file():

            try:

                ds=pydicom.dcmread(
                    str(p),
                    stop_before_pixels=False
                )

                if (
                    str(ds.SeriesInstanceUID)
                    ==
                    ""
                ):
                    continue

                files.append(
                    (p,ds)
                )

            except Exception:
                pass


    return files


def convert_case(case):

    case_id=case["case_id"]

    files=read_series(case_id)

    uid_hash=case["series_uid_hash"]

    selected=[]

    import hashlib

    for p,ds in files:

        h=hashlib.sha256(
            str(
                ds.SeriesInstanceUID
            ).encode()
        ).hexdigest()[:20]

        if h==uid_hash:
            selected.append(
                (p,ds)
            )


    if len(selected)!=int(case["slice_count"]):

        raise RuntimeError(
            f"{case_id}: selected slices mismatch "
            f"{len(selected)}"
        )


    selected.sort(
        key=lambda x:
        float(
            x[1].ImagePositionPatient[2]
        )
    )


    slices=[]

    for _,ds in selected:

        arr=ds.pixel_array.astype(
            np.float32
        )

        slope=float(
            getattr(
                ds,
                "RescaleSlope",
                1.0
            )
        )

        intercept=float(
            getattr(
                ds,
                "RescaleIntercept",
                0.0
            )
        )

        hu=arr*slope+intercept

        # Match canonical HU cache behavior
        hu=np.clip(
            hu,
            -1024,
            32767
        )

        slices.append(hu)


    volume=np.stack(
        slices
    )


    crop=compute_crop(
        volume
    )


    cached=np.stack(
        [
            resize_slice(
                s,
                crop
            )
            for s in volume
        ]
    )


    outdir=CASE_ROOT/case_id

    outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        outdir/"volume.npy",
        cached
    )


    META_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    (META_ROOT/f"{case_id}.json").write_text(
        json.dumps(
            {
                "case_id":case_id,
                "source":"external_ev1",
                "preprocessing_version":"ev1_hu384_v1",
                "series_uid_hash":uid_hash,
                "slices":len(cached),
                "shape":list(cached.shape),
                "dtype":"int16",
                "generated_utc":utc_now(),
                "crop":crop
            },
            indent=2
        ),
        encoding="utf-8"
    )


    return {
        "case_id":case_id,
        "status":"PASS",
        "slices":len(cached)
    }


def main():

    rows=read_manifest()

    results=[]

    for i,row in enumerate(rows,1):

        print(
            f"{i}/{len(rows)} {row['case_id']}"
        )

        results.append(
            convert_case(row)
        )


    AUDIT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    SUMMARY.write_text(
        json.dumps(
            {
                "cases":len(results),
                "generated_utc":utc_now(),
                "status":"PASS"
            },
            indent=2
        ),
        encoding="utf-8"
    )

    print("DONE")


if __name__=="__main__":
    main()
