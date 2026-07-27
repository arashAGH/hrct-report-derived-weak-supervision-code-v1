#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PDF to TXT converter for Phase 1 HRCT reports.

Input:
    Folder containing PDF reports.

Output:
    output_reports/pdf_text/
        one .txt file per PDF

Install:
    pip install pymupdf

Run:
    python pdf_to_txt.py
"""
from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root, require_env_path

from pathlib import Path
import json
import fitz


PDF_INPUT_DIR = str(require_env_path("HRCT_REPORT_PDF_DIR"))
TXT_OUTPUT_DIR = str(require_env_path("HRCT_REPORT_TEXT_DIR"))


def extract_text_from_pdf(pdf_path: Path) -> str:
    parts = []

    with fitz.open(str(pdf_path)) as doc:
        for page_index, page in enumerate(doc):
            text = page.get_text("text")
            if text:
                parts.append(text)

    return "\n".join(parts).strip()


def main() -> None:
    input_dir = Path(PDF_INPUT_DIR)
    output_dir = Path(TXT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(input_dir.rglob("*.pdf"))

    if not pdf_files:
        raise RuntimeError(f"No PDF files found in: {input_dir}")

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total_pdfs": len(pdf_files),
        "converted": 0,
        "empty_text": 0,
        "failed": 0,
        "files": [],
    }

    for pdf_path in pdf_files:
        try:
            text = extract_text_from_pdf(pdf_path)
            txt_path = output_dir / f"{pdf_path.stem}.txt"

            txt_path.write_text(text, encoding="utf-8")

            text_length = len(text.strip())

            if text_length == 0:
                summary["empty_text"] += 1
                status = "empty_text"
            else:
                summary["converted"] += 1
                status = "converted"

            summary["files"].append(
                {
                    "pdf": str(pdf_path),
                    "txt": str(txt_path),
                    "text_length": text_length,
                    "status": status,
                }
            )

            print(f"{status}: {pdf_path.name} -> {txt_path.name} ({text_length} chars)")

        except Exception as exc:
            summary["failed"] += 1
            summary["files"].append(
                {
                    "pdf": str(pdf_path),
                    "txt": None,
                    "text_length": 0,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            print(f"failed: {pdf_path.name} | {exc}")

    summary_path = output_dir.parent / "pdf_text_extraction_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nDone.")
    print(f"PDFs found: {summary['total_pdfs']}")
    print(f"Converted: {summary['converted']}")
    print(f"Empty text: {summary['empty_text']}")
    print(f"Failed: {summary['failed']}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()