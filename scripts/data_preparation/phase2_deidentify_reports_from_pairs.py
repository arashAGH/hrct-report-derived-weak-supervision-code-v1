from pathlib import Path
import argparse
import json
import re
import fitz
import pandas as pd
from tqdm import tqdm


def extract_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    pages = []
    for page in doc:
        pages.append(page.get_text("text"))
    return "\n".join(pages)


def normalize_spaces(text: str) -> str:
    text = text.replace("\u200c", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def redact_specific_values(text: str, values):
    t = text
    for v in values:
        if v is None:
            continue
        v = str(v).strip()
        if not v or v.lower() == "nan":
            continue

        escaped = re.escape(v)
        t = re.sub(escaped, "[REDACTED]", t, flags=re.IGNORECASE)

        # DICOM name format FAMILY^GIVEN
        if "^" in v:
            parts = [p.strip() for p in v.split("^") if p.strip()]
            joined_space = " ".join(parts)
            joined_reverse = " ".join(parts[::-1])
            for alt in [joined_space, joined_reverse]:
                if alt.strip():
                    t = re.sub(re.escape(alt), "[REDACTED_NAME]", t, flags=re.IGNORECASE)

            for p in parts:
                if len(p) >= 3:
                    t = re.sub(r"\b" + re.escape(p) + r"\b", "[REDACTED_NAME_PART]", t, flags=re.IGNORECASE)

    return t


def deidentify_report_text(text: str, row) -> str:
    t = normalize_spaces(text)

    # مقادیر مشخص همان کیس
    values = [
        row.get("case_id_raw", ""),
        row.get("patient_id_raw", ""),
        row.get("patient_name_raw", ""),
        row.get("study_instance_uid", ""),
        row.get("study_date", ""),
        row.get("pdf_name", ""),
    ]
    t = redact_specific_values(t, values)

    # شماره موبایل ایران
    t = re.sub(r"\b09\d{9}\b", "[REDACTED_PHONE]", t)

    # شماره تلفن ثابت یا شماره‌های مشابه
    t = re.sub(r"\b0\d{2,4}[-\s]?\d{6,8}\b", "[REDACTED_PHONE]", t)

    # کد ملی ایران، ۱۰ رقم
    t = re.sub(r"\b\d{10}\b", "[REDACTED_NATIONAL_ID]", t)

    # شناسه‌ها و شماره‌های طولانی
    t = re.sub(r"\b\d{11,20}\b", "[REDACTED_LONG_ID]", t)

    # تاریخ‌های شمسی و میلادی
    t = re.sub(r"\b(13|14)\d{2}[\/\-.](0?[1-9]|1[0-2])[\/\-.](0?[1-9]|[12]\d|3[01])\b", "[REDACTED_DATE]", t)
    t = re.sub(r"\b(19|20)\d{2}[\/\-.](0?[1-9]|1[0-2])[\/\-.](0?[1-9]|[12]\d|3[01])\b", "[REDACTED_DATE]", t)
    t = re.sub(r"\b(13|14|19|20)\d{6}\b", "[REDACTED_DATE]", t)

    # خطوط header که معمولاً PII دارند
    line_patterns = [
        r"(?i)\bpatient\s*name\b",
        r"(?i)\bpatient\s*id\b",
        r"(?i)\bnational\s*id\b",
        r"(?i)\bcode\s*melli\b",
        r"(?i)\baccession\b",
        r"(?i)\bstudy\s*id\b",
        r"(?i)\breferring\s*physician\b",
        r"(?i)\bphysician\b",
        r"(?i)\bdoctor\b",
        r"(?i)\bdr\.?\b",
        r"کد\s*ملی",
        r"شماره\s*ملی",
        r"نام\s*بیمار",
        r"نام",
        r"بیمار",
        r"پزشک",
        r"دکتر",
        r"مرکز",
        r"بیمارستان",
        r"تاریخ",
        r"شماره",
    ]

    cleaned_lines = []
    for line in t.splitlines():
        low = line.strip()
        if not low:
            cleaned_lines.append(line)
            continue

        if any(re.search(p, low) for p in line_patterns) and len(low) < 180:
            cleaned_lines.append("[REDACTED_HEADER_LINE]")
        else:
            cleaned_lines.append(line)

    t = "\n".join(cleaned_lines)

    # اسم پزشک بعد از Dr یا دکتر
    t = re.sub(r"\bDr\.?\s+[A-Z][A-Za-z\.\- ]{2,50}", "Dr. [REDACTED_DOCTOR]", t)
    t = re.sub(r"دکتر\s+[آ-یA-Za-z\.\- ]{2,50}", "دکتر [REDACTED_DOCTOR]", t)

    t = normalize_spaces(t)
    t = re.sub(r"(\[REDACTED_HEADER_LINE\]\n?){2,}", "[REDACTED_HEADER_LINE]\n", t)

    return t.strip() + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)

    pair_private_csv = phase2 / "99_private_mapping" / "case_pair_private_mapping.csv"

    out_dir = phase2 / "02_deidentified_reports"
    private_root = phase2 / "99_private_mapping"
    logs = phase2 / "logs"

    out_dir.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pair_private_csv, dtype=str)

    rows = []
    errors = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="De-identifying PDF reports"):
        case_key = row["case_key"]
        pdf_path = Path(row["pdf_path"])

        try:
            raw_text = extract_pdf_text(pdf_path)
            deid_text = deidentify_report_text(raw_text, row)

            out_path = out_dir / f"{case_key}.txt"
            out_path.write_text(deid_text, encoding="utf-8")

            rows.append({
                "case_key": case_key,
                "deidentified_report_txt": str(out_path),
                "raw_chars": len(raw_text),
                "deid_chars": len(deid_text),
                "has_report_text": int(len(deid_text.strip()) > 0),
            })

        except Exception as e:
            errors.append({
                "case_key": case_key,
                "pdf_path": str(pdf_path),
                "error": repr(e),
            })

    public_manifest = pd.DataFrame(rows)
    public_manifest.to_csv(
        phase2 / "00_inventory" / "deidentified_report_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # private فقط مسیر PDF خام را نگه می‌دارد؛ متن خام ذخیره نمی‌کنیم.
    private_map = df[["case_id_raw", "case_key", "pdf_path", "patient_id_raw", "patient_name_raw", "study_date"]].copy()
    private_map.to_csv(
        private_root / "report_deid_private_mapping.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(errors).to_csv(
        logs / "report_deid_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = {
        "reports_total": int(len(df)),
        "reports_deidentified": int(len(public_manifest)),
        "errors": int(len(errors)),
        "output_dir": str(out_dir),
        "public_manifest": str(phase2 / "00_inventory" / "deidentified_report_manifest.csv"),
        "private_mapping": str(private_root / "report_deid_private_mapping.csv"),
    }

    (logs / "report_deid_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
