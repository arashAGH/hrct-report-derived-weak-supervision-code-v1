from pathlib import Path
import argparse
import json
import re
import shutil
from datetime import datetime

import pandas as pd
from tqdm import tqdm


START_MARKERS = [
    "SPIRAL HRCT",
    "HRCT",
    "H.R.C.T",
    "CHEST CT",
    "CT SCAN",
    "SCAN WITHOUT CONTRAST",
    "THORAX CT",
    "HIGH RESOLUTION CT",
    "HIGH-RESOLUTION CT",
]

END_MARKERS = [
    "YOURS FAITHFULLY",
    "Yours Faithfully",
    "Sincerely",
    "Radiologist",
    "RADIOLOGIST",
    "Signature",
    "SIGNATURE",
]

PERSIAN_HEADER_PATTERNS = [
    r"خانم",
    r"آقای",
    r"اقای",
    r"جناب",
    r"سرکار",
    r"محترم",
    r"نام",
    r"نام\s*بیمار",
    r"بیمار",
    r"سن",
    r"سال",
    r"تاریخ",
    r"پزشک",
    r"دکتر",
    r"شماره",
    r"کد\s*ملی",
    r"مرکز",
    r"بیمارستان",
]

ENGLISH_HEADER_PATTERNS = [
    r"(?i)\bpatient\b",
    r"(?i)\bname\b",
    r"(?i)\bage\b",
    r"(?i)\bsex\b",
    r"(?i)\bid\b",
    r"(?i)\baccession\b",
    r"(?i)\bphysician\b",
    r"(?i)\bdoctor\b",
    r"(?i)\bhospital\b",
    r"(?i)\bdate\b",
]


def normalize_text(text: str) -> str:
    text = text.replace("\u200c", " ")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_start_index(text: str):
    upper = text.upper()
    positions = []

    for marker in START_MARKERS:
        idx = upper.find(marker.upper())
        if idx >= 0:
            positions.append(idx)

    if not positions:
        return 0

    return min(positions)


def find_end_index(text: str):
    positions = []

    for marker in END_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            positions.append(idx)

    if not positions:
        return len(text)

    return min(positions)


def remove_header_and_signature(text: str) -> str:
    text = normalize_text(text)

    start = find_start_index(text)
    end = find_end_index(text)

    if end <= start:
        end = len(text)

    body = text[start:end]
    return normalize_text(body)


def remove_phi_like_lines(text: str) -> str:
    cleaned = []

    for line in text.splitlines():
        original = line
        line = line.strip()

        if not line:
            cleaned.append(original)
            continue

        # حذف خطوط فارسی مشکوک در ابتدای گزارش یا هرجا که بیشتر header باشند
        if any(re.search(p, line) for p in PERSIAN_HEADER_PATTERNS) and len(line) < 160:
            cleaned.append("[REDACTED_HEADER_LINE]")
            continue

        if any(re.search(p, line) for p in ENGLISH_HEADER_PATTERNS) and len(line) < 160:
            cleaned.append("[REDACTED_HEADER_LINE]")
            continue

        # تاریخ شمسی/میلادی معمولی
        if re.search(r"\b(13|14|19|20)\d{2}[\/\-.]\d{1,2}[\/\-.]\d{1,2}\b", line):
            cleaned.append("[REDACTED_DATE_LINE]")
            continue

        # تاریخ شکسته مثل 10 / 1 / 1400 یا 1400 / 1 / 10
        if re.search(r"\b\d{1,4}\s*[\/\-.]\s*\d{1,2}\s*[\/\-.]\s*\d{1,4}\b", line):
            cleaned.append("[REDACTED_DATE_LINE]")
            continue

        # موبایل، کد ملی، شماره‌های طولانی
        line = re.sub(r"\b09\d{9}\b", "[REDACTED_PHONE]", line)
        line = re.sub(r"\b\d{10}\b", "[REDACTED_NATIONAL_ID]", line)
        line = re.sub(r"\b\d{11,20}\b", "[REDACTED_LONG_ID]", line)

        cleaned.append(line)

    out = "\n".join(cleaned)
    out = re.sub(r"(\[REDACTED_HEADER_LINE\]\n?){2,}", "[REDACTED_HEADER_LINE]\n", out)
    out = re.sub(r"(\[REDACTED_DATE_LINE\]\n?){2,}", "[REDACTED_DATE_LINE]\n", out)
    return normalize_text(out)


def aggressive_persian_name_cleanup(text: str) -> str:
    # اگر خطی عمدتاً فارسی باشد و clinical marker نداشته باشد، حذف شود.
    # بعد از body extraction معمولاً نباید چنین چیزی بماند.
    keep_lines = []

    clinical_keywords = [
        "HRCT", "CT", "SCAN", "Reveal", "Obtained", "images",
        "lung", "lungs", "pleural", "bronch", "opacity", "fibrosis",
        "consolidation", "effusion", "nodule", "emphysema", "atelectasis",
        "ground", "glass", "interstitial", "mediastinal"
    ]

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            keep_lines.append(line)
            continue

        persian_chars = len(re.findall(r"[\u0600-\u06FF]", stripped))
        latin_chars = len(re.findall(r"[A-Za-z]", stripped))

        if persian_chars >= 3 and latin_chars == 0:
            # فارسی خالص، احتمالاً header است
            keep_lines.append("[REDACTED_PERSIAN_HEADER_LINE]")
            continue

        if persian_chars >= 3 and not any(k.lower() in stripped.lower() for k in clinical_keywords):
            keep_lines.append("[REDACTED_PERSIAN_HEADER_LINE]")
            continue

        keep_lines.append(line)

    out = "\n".join(keep_lines)
    out = re.sub(r"(\[REDACTED_PERSIAN_HEADER_LINE\]\n?){2,}", "[REDACTED_PERSIAN_HEADER_LINE]\n", out)
    return normalize_text(out)


def strict_clean(text: str) -> str:
    text = remove_header_and_signature(text)
    text = remove_phi_like_lines(text)
    text = aggressive_persian_name_cleanup(text)

    # حذف markerهای تکراری اول گزارش
    text = re.sub(r"^(\[REDACTED_[A-Z_]+LINE\]\n?)+", "", text).strip()

    return text + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True)
    args = parser.parse_args()

    phase2 = Path(args.phase2_root)
    report_manifest = pd.read_csv(phase2 / "00_inventory" / "deidentified_report_manifest.csv", dtype=str)

    logs = phase2 / "logs"
    private = phase2 / "99_private_mapping"
    logs.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = private / f"strict_report_clean_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    errors = []

    for _, row in tqdm(report_manifest.iterrows(), total=len(report_manifest), desc="Strict cleaning reports"):
        case_key = row["case_key"]
        path = Path(row["deidentified_report_txt"])

        try:
            old = path.read_text(encoding="utf-8", errors="ignore")
            shutil.copy2(path, backup_dir / path.name)

            new = strict_clean(old)
            path.write_text(new, encoding="utf-8")

            rows.append({
                "case_key": case_key,
                "report_path": str(path),
                "backup_path": str(backup_dir / path.name),
                "old_chars": len(old),
                "new_chars": len(new),
                "changed": int(old != new),
                "starts_with": new[:80].replace("\n", " "),
            })

        except Exception as e:
            errors.append({
                "case_key": case_key,
                "report_path": str(path),
                "error": repr(e),
            })

    changes_csv = logs / "strict_report_clean_changes.csv"
    errors_csv = logs / "strict_report_clean_errors.csv"

    pd.DataFrame(rows).to_csv(changes_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(errors).to_csv(errors_csv, index=False, encoding="utf-8-sig")

    summary = {
        "reports_total": int(len(report_manifest)),
        "reports_processed": int(len(rows)),
        "changed_reports": int(sum(r["changed"] for r in rows)),
        "errors": int(len(errors)),
        "backup_dir": str(backup_dir),
        "changes_csv": str(changes_csv),
        "errors_csv": str(errors_csv),
    }

    (logs / "strict_report_clean_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
