from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path
from pathlib import Path
import json
import re
from datetime import datetime
import pandas as pd

PHASE3_ROOT = phase3_root()
RELEASE_ROOT = PHASE3_ROOT / "09_dataset_release_candidate" / "hrct_structured_weak_labels_v1"

META = RELEASE_ROOT / "metadata"
DOC = RELEASE_ROOT / "documentation"
REPORTS = RELEASE_ROOT / "reports_txt"
AUDIT = RELEASE_ROOT / "internal_audit"

CASES = META / "cases.csv"
MANIFEST = META / "dataset_manifest.csv"
REPORT_PATHS = META / "report_paths.csv"

OUT_MANIFEST = AUDIT / "d8_persian_header_demographics_manifest.csv"
OUT_ISSUES = AUDIT / "d8_report_residual_phi_issues.csv"
OUT_SUMMARY = AUDIT / "d8_persian_header_demographics_summary.json"
OUT_NOTE = DOC / "demographics_extraction_note.md"

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

def norm_digits(s):
    return str(s).translate(PERSIAN_DIGITS)

def has_persian(s):
    return re.search(r"[\u0600-\u06FF]", str(s)) is not None

def age_group(age):
    if age is None:
        return "Unknown"
    try:
        a = int(age)
    except Exception:
        return "Unknown"
    if a < 0 or a > 120:
        return "Unknown"
    lo = (a // 10) * 10
    hi = lo + 9
    if a >= 90:
        return "90+"
    return f"{lo}-{hi}"

def infer_sex(text):
    head = norm_digits(text[:3000])
    patterns = [
        ("Female", r"(سرکار\s+خانم|خانم|بانو)"),
        ("Male", r"(جناب\s+آقای|جناب\s+اقای|آقای|اقای|آقا|اقا)")
    ]
    hits = []
    for sex, pat in patterns:
        m = re.search(pat, head)
        if m:
            hits.append((m.start(), sex))
    if not hits:
        return "Unknown"
    hits.sort()
    return hits[0][1]

def valid_age_num(x):
    try:
        v = int(x)
    except Exception:
        return None
    if 0 < v <= 120:
        return v
    return None

def infer_age(text):
    head = norm_digits(text[:4000])
    direct_patterns = [
        r"سن\s*[:：]?\s*(\d{1,3})\s*(?:سال)?",
        r"age\s*[:=]?\s*(\d{1,3})",
        r"(\d{1,3})\s*(?:سال|years?|yrs?)"
    ]
    for pat in direct_patterns:
        m = re.search(pat, head, flags=re.I)
        if m:
            v = valid_age_num(m.group(1))
            if v is not None:
                return v

    lines = [norm_digits(x.strip()) for x in head.replace("\r", "\n").split("\n")]
    for i, line in enumerate(lines):
        if "سن" not in line and not re.search(r"\bage\b", line, flags=re.I):
            continue

        best = None
        best_score = 999
        start = max(0, i - 5)
        end = min(len(lines), i + 6)

        for j in range(start, end):
            cand_line = lines[j]
            if "تاریخ" in cand_line:
                continue
            if re.search(r"\d{1,4}\s*/\s*\d{1,2}\s*/\s*\d{1,2}", cand_line):
                continue
            if re.search(r"13\d{2}|14\d{2}|20\d{2}", cand_line):
                continue

            nums = re.findall(r"\d{1,3}", cand_line)
            for num in nums:
                v = valid_age_num(num)
                if v is None:
                    continue
                score = abs(j - i)
                if "سال" in cand_line:
                    score -= 1
                if re.fullmatch(r"\s*\d{1,3}\s*", cand_line):
                    score -= 0.5
                if score < best_score:
                    best_score = score
                    best = v

        if best is not None:
            return best

    return None

def find_body_start(text):
    t = norm_digits(text)
    header_terms = ["نام بیمار", "نام و نام خانوادگی", "سن", "تاریخ", "خانم", "آقا", "اقا", "آقای", "اقای"]
    last_header = -1
    search_head = t[:5000]

    for term in header_terms:
        idx = search_head.find(term)
        if idx >= 0:
            last_header = max(last_header, idx)

    body_pattern = re.compile(
        r"\b(HRCT|H\.R\.C\.T|High\s+resolution|Chest\s+CT|CT\s+scan|Findings|Impression|Technique|Obtained\s+images|Both\s+lungs|Lung\s+window|No\s+evidence|Ground[-\s]?glass|Multifocal|Extensive|Fibrotic|Diffused|Pleural|Mediastinal)\b",
        flags=re.I
    )

    if last_header >= 0:
        m = body_pattern.search(t, pos=last_header)
        if m:
            return m.start()

    m = body_pattern.search(t[:5000])
    if m and has_persian(t[:m.start()]):
        return m.start()

    return None

def scrub_report_text(text):
    original = str(text).replace("\r", "\n")
    start = find_body_start(original)

    if start is not None:
        cleaned = original[start:]
    else:
        lines = original.split("\n")
        cleaned_lines = []
        for idx, line in enumerate(lines):
            l = norm_digits(line.strip())
            if idx < 80:
                risky = False
                if has_persian(l):
                    risky = True
                if re.search(r"\d{1,4}\s*/\s*\d{1,2}\s*/\s*\d{1,2}", l):
                    risky = True
                if re.search(r"(نام بیمار|سن|تاریخ|خانم|آقا|اقا|آقای|اقای)", l):
                    risky = True
                if re.fullmatch(r"\s*\d{1,3}\s*", l):
                    risky = True
                if risky:
                    continue
            cleaned_lines.append(line)
        cleaned = "\n".join(cleaned_lines)

    cleaned = cleaned.replace("\ufeff", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"

def residual_issues(cleaned):
    issues = []
    head = cleaned[:3000]
    if re.search(r"(نام بیمار|نام و نام خانوادگی)", head):
        issues.append("persian_patient_name_label")
    if re.search(r"(خانم|آقا|اقا|آقای|اقای)\s+[\u0600-\u06FF]{2,}", head):
        issues.append("persian_title_name_pattern")
    if re.search(r"سن\s*[:：]?", head):
        issues.append("persian_age_label")
    if re.search(r"تاریخ\s*[:：]?", head):
        issues.append("persian_date_label")
    if re.search(r"\d{1,4}\s*/\s*\d{1,2}\s*/\s*\d{1,2}", norm_digits(head)):
        issues.append("date_like_pattern")
    return issues

def update_metadata_table(path, demo):
    if not path.exists():
        return False
    df = pd.read_csv(path)
    if "case_key" not in df.columns:
        return False

    for col in ["sex", "age_years", "age_group", "age_group_10y"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    df = df.merge(
        demo[["case_key", "sex", "age_years", "age_group", "age_group_10y"]],
        on="case_key",
        how="left"
    )

    df["sex"] = df["sex"].fillna("Unknown")
    df["age_group"] = df["age_group"].fillna("Unknown")
    df["age_group_10y"] = df["age_group_10y"].fillna("Unknown")
    df.to_csv(path, index=False)
    return True

def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)

    report_files = sorted(REPORTS.glob("*.txt"))
    rows = []
    issue_rows = []

    for p in report_files:
        case_key = p.stem
        raw = p.read_text(encoding="utf-8", errors="ignore")

        sex = infer_sex(raw)
        age = infer_age(raw)
        ag = age_group(age)

        cleaned = scrub_report_text(raw)
        issues = residual_issues(cleaned)

        p.write_text(cleaned, encoding="utf-8")

        rows.append({
            "case_key": case_key,
            "report_file": p.name,
            "sex": sex,
            "age_years": age if age is not None else "",
            "age_group": ag,
            "age_group_10y": ag,
            "had_persian_text_before_scrub": has_persian(raw[:4000]),
            "residual_issue_count": len(issues),
            "scrub_status": "ok" if len(issues) == 0 else "needs_review"
        })

        for issue in issues:
            issue_rows.append({
                "case_key": case_key,
                "report_file": p.name,
                "issue_type": issue
            })

    demo = pd.DataFrame(rows)
    issues_df = pd.DataFrame(issue_rows, columns=["case_key", "report_file", "issue_type"])

    demo.to_csv(OUT_MANIFEST, index=False)
    issues_df.to_csv(OUT_ISSUES, index=False)

    updated_cases = update_metadata_table(CASES, demo)
    updated_manifest = update_metadata_table(MANIFEST, demo)

    sex_counts = demo["sex"].value_counts(dropna=False).to_dict()
    age_detected = int(demo["age_years"].astype(str).str.len().gt(0).sum())
    sex_detected = int((demo["sex"] != "Unknown").sum())

    note = f"""
# Demographics Extraction Note

This release-candidate update repairs Persian report header handling.

Patient names, exact report dates, and Persian identifying header fields were removed from release report text files.

Sex was extracted from Persian honorific markers when available and stored as Male, Female, or Unknown.

Exact age was extracted from the Persian report header when available and stored as age_years. A derived 10-year age group is also stored as age_group_10y and age_group.

Exact age is retained for internal research analysis in this release candidate. For public distribution, exact age may need to be replaced by age bins according to institutional, ethical, legal, and privacy review.

This update does not change structured finding labels.
"""
    OUT_NOTE.write_text(note.strip() + "\n", encoding="utf-8")

    summary = {
        "status": "ok",
        "step": "D8_persian_header_demographics_scrub",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reports_checked": int(len(report_files)),
        "reports_rewritten": int(len(report_files)),
        "sex_detected_count": sex_detected,
        "age_detected_count": age_detected,
        "sex_counts": sex_counts,
        "residual_issue_count": int(len(issues_df)),
        "cases_csv_updated": bool(updated_cases),
        "dataset_manifest_updated": bool(updated_manifest),
        "exact_age_retained_as": "age_years",
        "age_group_columns": ["age_group", "age_group_10y"],
        "labels_changed": False,
        "ready_for_checksum_refresh": bool(len(issues_df) == 0),
        "outputs": {
            "demographics_manifest": str(OUT_MANIFEST),
            "residual_phi_issues": str(OUT_ISSUES),
            "summary": str(OUT_SUMMARY),
            "documentation_note": str(OUT_NOTE)
        }
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[DONE] D8 Persian header demographics scrub")
    print("reports_checked:", summary["reports_checked"])
    print("sex_detected_count:", summary["sex_detected_count"])
    print("age_detected_count:", summary["age_detected_count"])
    print("sex_counts:", summary["sex_counts"])
    print("residual_issue_count:", summary["residual_issue_count"])
    print("cases_csv_updated:", summary["cases_csv_updated"])
    print("dataset_manifest_updated:", summary["dataset_manifest_updated"])
    print("exact_age_retained_as:", summary["exact_age_retained_as"])
    print("ready_for_checksum_refresh:", summary["ready_for_checksum_refresh"])
    print("summary:", OUT_SUMMARY)
    print("issues:", OUT_ISSUES)

if __name__ == "__main__":
    main()
