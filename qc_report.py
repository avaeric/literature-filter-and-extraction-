"""Generate a comprehensive QC report combining all pipeline outputs.

Usage:
    python qc_report.py --source-pdf paper.pdf --output-dir paper_output/
    python qc_report.py --source-pdf paper.pdf --output-dir paper_output/ -o report.json

Usually called from process_pdf.py rather than directly.

Reads from output_dir:
    inventory.json, raw.md, clean.md, layout.txt,
    tables/tables_metadata.json, qc_partial.json

Writes qc_report.json.
"""
import argparse
import difflib
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Title extraction
# ---------------------------------------------------------------------------

def _title_from_metadata(metadata: dict) -> str:
    return (metadata.get("Title") or metadata.get("title") or "").strip()


def _title_from_text(text: str, max_lines: int = 30) -> str:
    """Pick the most likely title from the first N lines of extracted text.

    Strategy: prefer the first markdown heading; fall back to the longest
    non-trivial line in the first 15 lines.
    """
    lines = [ln.strip() for ln in text.splitlines()[:max_lines] if ln.strip()]

    for ln in lines:
        if ln.startswith("#"):
            candidate = ln.lstrip("#").strip()
            if len(candidate) > 15:
                return candidate

    _SKIP_TITLE = re.compile(
        r"creative commons|copyright|all rights reserved|downloaded from"
        r"|doi:|issn:|journal of|this is an open",
        re.IGNORECASE,
    )
    candidates = [
        ln for ln in lines[:15]
        if len(ln) > 20
        and not ln.startswith(("<!--", "|", "---", "===", ">>", "*", "©", "!"))
        and not _SKIP_TITLE.search(ln)
    ]
    if candidates:
        return max(candidates, key=len)
    return ""


def _match_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    a_n = re.sub(r"\s+", " ", a.lower().strip())
    b_n = re.sub(r"\s+", " ", b.lower().strip())
    return round(difflib.SequenceMatcher(None, a_n, b_n).ratio(), 3)


# ---------------------------------------------------------------------------
# Double-column layout detection
# ---------------------------------------------------------------------------

def _detect_double_column(layout_text: str) -> bool:
    """Rough heuristic: pdftotext -layout preserves column gaps as spaces.

    A double-column page will have many content lines with a large block of
    internal whitespace (8+ spaces) somewhere in the middle third of the line.
    We flag double-column if >15 % of text lines show this signature.
    """
    if not layout_text:
        return False

    mid_gap_re = re.compile(r"\S.{5,}\S {8,}\S.{5,}\S")
    text_lines = 0
    gap_lines = 0

    for ln in layout_text.splitlines():
        stripped = ln.strip()
        if not stripped or stripped.startswith("<!--"):
            continue
        text_lines += 1
        if mid_gap_re.search(ln):
            gap_lines += 1

    if text_lines == 0:
        return False
    return (gap_lines / text_lines) > 0.15


# ---------------------------------------------------------------------------
# Quality scoring
# ---------------------------------------------------------------------------

def _downgrade(current: str, to: str) -> str:
    order = ["high", "medium", "low"]
    return to if order.index(to) > order.index(current) else current


def _score(report: dict) -> tuple[str, str, list[str]]:
    quality = "high"
    notes: list[str] = []

    if not report.get("has_extractable_text"):
        quality = _downgrade(quality, "low")
        notes.append("No extractable text — PDF is likely scanned or image-only.")

    if report.get("possible_scanned_pdf"):
        quality = _downgrade(quality, "low")
        notes.append("Possible scanned PDF: very short text extracted.")

    if report.get("source_mismatch_warning"):
        quality = _downgrade(quality, "medium")
        notes.append(
            "Title mismatch between PDF metadata and extracted text — verify source PDF is correct."
        )

    if report.get("possible_double_column"):
        quality = _downgrade(quality, "medium")
        notes.append(
            "Double-column layout detected. Abstract and first page may have reading-order errors. "
            "Prefer Results/Methods/captions for extraction."
        )

    if report.get("unit_or_superscript_artifacts_detected"):
        quality = _downgrade(quality, "medium")
        notes.append(
            "Unit/superscript artefacts detected and normalised — verify critical numeric values manually."
        )

    if report.get("ambiguous_symbols_present"):
        quality = _downgrade(quality, "medium")
        notes.append(
            "Ambiguous symbols found (P values, fold-change, Greek letters) — see numeric_symbol_qc.csv."
        )

    if report.get("possible_broken_knockout_notation"):
        quality = _downgrade(quality, "medium")
        notes.append(
            "Possible broken gene knockout notation detected (e.g. Gene−/−). Manual check recommended."
        )

    if report.get("table_extraction_low_confidence"):
        quality = _downgrade(quality, "medium")
        notes.append(
            "One or more tables flagged as low confidence. Use CSV outputs for numeric work, "
            "not the markdown table."
        )

    if report.get("figure_values_missing"):
        notes.append(
            "Figure-only values are NOT available in text extraction. "
            "Any quantitative results presented only in figures must be read manually."
        )

    recommended = {
        "high": "suitable_for_llm_extraction",
        "medium": "use_with_caution",
        "low": "manual_review_required",
    }[quality]

    return quality, recommended, notes


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def generate_qc_report(
    source_pdf: str,
    inventory_data: dict,
    raw_md: str,
    clean_md: str,
    layout_text: str,
    table_meta: list,
    qc_partial: dict,
    output_path: str = None,
) -> dict:
    meta = inventory_data.get("metadata", {})
    page_count = inventory_data.get("page_count", 0)
    has_text = inventory_data.get("has_extractable_text", False)
    image_count = inventory_data.get("embedded_image_count", 0)

    raw_chars = len(raw_md)
    clean_chars = len(clean_md)
    layout_chars = len(layout_text)

    # Mark as possibly scanned only when the primary text signal (inventory)
    # says no text was found.  An empty layout.txt might just mean pdftotext
    # is not installed, so we don't use it as the sole criterion.
    possible_scanned = not has_text or (layout_chars < 200 and raw_chars < 1000)

    tables_ok = [t for t in table_meta if t.get("extraction_status") == "ok"]
    tables_detected = len(tables_ok)
    table_low_conf = any(t.get("possible_low_confidence") for t in tables_ok)

    # Title candidates
    title_from_meta = _title_from_metadata(meta)
    title_from_md = _title_from_text(raw_md)
    title_from_layout = _title_from_text(layout_text)
    title_from_filename = Path(source_pdf).stem

    title_candidate_md = title_from_md or title_from_layout

    # Match score: prefer metadata vs markdown; fall back to filename vs markdown
    if title_from_meta:
        match = _match_score(title_from_meta, title_candidate_md)
    else:
        match = _match_score(title_from_filename, title_candidate_md)

    # Only raise a mismatch warning when metadata title is present and score is low
    source_mismatch = bool(title_from_meta) and match < 0.4

    double_col = _detect_double_column(layout_text)

    artifact_detected = (
        qc_partial.get("artifact_count", 0) > 0
        or qc_partial.get("symbol_fixes_count", 0) > 0
    )
    sym_warnings_present = qc_partial.get("symbol_warnings_count", 0) > 0
    ko_notation = qc_partial.get("possible_broken_knockout_notation", False)
    pic_omit = qc_partial.get("picture_omitted_count", 0)
    low_conf_sections = qc_partial.get("suspected_low_confidence_sections", [])
    abstract_low_conf = any("abstract" in s.lower() for s in low_conf_sections)

    report: dict = {
        "source_pdf": source_pdf,
        "page_count": page_count,
        "has_extractable_text": has_text,
        "raw_markdown_chars": raw_chars,
        "clean_markdown_chars": clean_chars,
        "layout_text_chars": layout_chars,
        "embedded_image_count": image_count,
        "tables_detected": tables_detected,
        "possible_scanned_pdf": possible_scanned,
        "possible_double_column": double_col,
        "abstract_low_confidence": abstract_low_conf,
        "table_extraction_low_confidence": table_low_conf,
        "figure_values_missing": pic_omit > 0,
        "possible_broken_knockout_notation": ko_notation,
        "unit_or_superscript_artifacts_detected": artifact_detected,
        "ambiguous_symbols_present": sym_warnings_present,
        "title_candidate_from_metadata": title_from_meta,
        "title_candidate_from_markdown": title_candidate_md,
        "title_match_score": match,
        "source_mismatch_warning": source_mismatch,
    }

    quality, recommended_use, notes = _score(report)
    report["overall_extraction_quality"] = quality
    report["recommended_use"] = recommended_use
    report["notes"] = notes

    # Pass symbol/unit QC detail through to the final report
    sym_qc = qc_partial.get("symbol_unit_qc")
    if sym_qc:
        report["symbol_unit_qc"] = {
            "auto_fixes_count": sym_qc.get("auto_fixes_count", 0),
            "warnings_count":   sym_qc.get("warnings_count", 0),
            "auto_fixes":       sym_qc.get("auto_fixes", []),
            "warnings":         sym_qc.get("warnings", []),
        }

    if output_path:
        Path(output_path).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-pdf", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("-o", "--output", help="Output JSON path (default: output_dir/qc_report.json)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)

    def read(name: str) -> str:
        path = out_dir / name
        return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    def read_json(name: str) -> dict | list:
        path = out_dir / name
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    inventory_data = read_json("inventory.json")
    raw_md = read("raw.md")
    clean_md = read("clean.md")
    layout_text = read("layout.txt")

    tbl_path = out_dir / "tables" / "tables_metadata.json"
    table_meta = json.loads(tbl_path.read_text(encoding="utf-8")) if tbl_path.exists() else []

    qc_partial = read_json("qc_partial.json")

    out_path = args.output or str(out_dir / "qc_report.json")
    report = generate_qc_report(
        source_pdf=args.source_pdf,
        inventory_data=inventory_data,
        raw_md=raw_md,
        clean_md=clean_md,
        layout_text=layout_text,
        table_meta=table_meta,
        qc_partial=qc_partial,
        output_path=out_path,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
