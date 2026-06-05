"""Extract tables from a PDF as CSV files, one per detected table.

Usage:
    python extract_tables.py <pdf> <out_dir>
    python extract_tables.py <pdf> <out_dir> -f 3 -l 5

Output:
    <out_dir>/p<page>_t<index>.csv       one file per detected table
    <out_dir>/tables_metadata.json       per-table confidence metadata

Skips near-empty tables (<4 non-empty cells) to filter false positives.
Sets possible_low_confidence=true for tables with structural anomalies.

For borderless tables or unusual layouts, pdfplumber's defaults may
miss them — open the file in Python and tune `table_settings` directly.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import pdfplumber


def _assess_confidence(table: list[list]) -> tuple[bool, list[str]]:
    """Return (is_low_confidence, reasons) based on structural heuristics."""
    reasons = []
    if not table:
        return True, ["empty_table"]

    row_lengths = [len(r) for r in table]
    max_cols = max(row_lengths)
    min_cols = min(row_lengths)

    if max_cols > 1 and min_cols < max_cols * 0.5:
        reasons.append("uneven_row_lengths")

    if max_cols == 1:
        reasons.append("single_column_only")

    total_cells = sum(row_lengths)
    non_empty = sum(1 for row in table for cell in row if cell and cell.strip())
    if total_cells > 0 and non_empty / total_cells < 0.4:
        reasons.append("many_empty_cells")

    if non_empty < 4:
        reasons.append("fewer_than_4_non_empty_cells")

    # Very large individual cell — possible merged or mis-detected region
    max_cell_len = max(
        (len(cell) for row in table for cell in row if cell), default=0
    )
    if max_cell_len > 500:
        reasons.append("very_large_cell_possibly_merged")

    return bool(reasons), reasons


def extract_tables(
    pdf_path: str,
    out_dir: str,
    first_page: int = 1,
    last_page: int = None,
) -> dict:
    """Extract tables to CSV files and return a result dict.

    Result contains:
      tables_written: int
      tables_metadata: list of per-table dicts
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tables_meta = []
    written = 0

    with pdfplumber.open(pdf_path) as pdf:
        last = last_page or len(pdf.pages)
        for pno in range(first_page, last + 1):
            page = pdf.pages[pno - 1]
            raw_tables = page.extract_tables() or []
            for tno, table in enumerate(raw_tables, start=1):
                non_empty = sum(
                    1 for row in table for cell in row if cell and cell.strip()
                )
                row_count = len(table)
                col_count = max((len(r) for r in table), default=0)
                low_conf, reasons = _assess_confidence(table)

                if non_empty < 4:
                    tables_meta.append({
                        "page": pno,
                        "table_index": tno,
                        "output_file": None,
                        "row_count": row_count,
                        "column_count": col_count,
                        "non_empty_cell_count": non_empty,
                        "extraction_status": "skipped_too_sparse",
                        "possible_low_confidence": True,
                        "low_confidence_reasons": reasons,
                    })
                    continue

                fname = f"p{pno:02d}_t{tno:02d}.csv"
                csv_path = out / fname
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    for row in table:
                        w.writerow([(c or "").strip() for c in row])
                print(csv_path)
                written += 1

                tables_meta.append({
                    "page": pno,
                    "table_index": tno,
                    "output_file": fname,
                    "row_count": row_count,
                    "column_count": col_count,
                    "non_empty_cell_count": non_empty,
                    "extraction_status": "ok",
                    "possible_low_confidence": low_conf,
                    "low_confidence_reasons": reasons,
                })

    meta_path = out / "tables_metadata.json"
    meta_path.write_text(
        json.dumps(tables_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {"tables_written": written, "tables_metadata": tables_meta}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("out_dir")
    p.add_argument("-f", "--first", type=int, default=1)
    p.add_argument("-l", "--last", type=int)
    args = p.parse_args()

    result = extract_tables(args.pdf, args.out_dir, args.first, args.last)
    if result["tables_written"] == 0:
        sys.exit("No tables detected.")


if __name__ == "__main__":
    main()
