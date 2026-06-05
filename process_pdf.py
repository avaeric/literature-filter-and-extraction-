"""Orchestrate the full PDF → clean markdown + QC pipeline.

Usage:
    python process_pdf.py paper.pdf -o output_dir/
    python process_pdf.py paper.pdf -o output_dir/ --verbose
    python process_pdf.py paper.pdf -o output_dir/ --skip-tables --force

Output structure
----------------
output_dir/
    raw.md                 raw pymupdf4llm markdown (with page markers)
    clean.md               noise-removed, artefact-normalised markdown for AI
    layout.txt             pdftotext -layout output (with page markers)
    tables/
        p03_t01.csv        one CSV per detected table
        tables_metadata.json
    inventory.json         page count, metadata, text extractability
    qc_partial.json        cleaning stats from clean_markdown.py
    qc_report.json         combined QC report with quality score
    conversion_log.txt     timestamped log of every step

Pipeline
--------
Step 1  inventory      → inventory.json
Step 2  raw markdown   → raw.md
Step 3  layout text    → layout.txt
Step 4  table CSVs     → tables/   (skipped with --skip-tables)
Step 5  clean markdown → clean.md + qc_partial.json
Step 6  QC report      → qc_report.json

A step failure is logged and the pipeline continues — partial output is
always better than no output. Check conversion_log.txt for errors.
"""
import argparse
import csv
import json
import logging
import sys
import traceback
from pathlib import Path

# Local pipeline modules — must be in the same directory or on sys.path.
import inventory as inv_mod
import pdf_to_markdown as p2m_mod
import extract_text as ext_txt_mod
import extract_tables as ext_tbl_mod
import clean_markdown as clean_mod
import qc_report as qc_mod


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(log_path: Path, verbose: bool) -> logging.Logger:
    logger = logging.getLogger("process_pdf")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", "%H:%M:%S")

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    pdf_path: str,
    output_dir: str,
    skip_tables: bool = False,
    force: bool = False,
    first_page: int = None,
    last_page: int = None,
    verbose: bool = False,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    log_path = out / "conversion_log.txt"
    logger = _setup_logging(log_path, verbose)
    logger.info(f"{'='*60}")
    logger.info(f"Pipeline start: {pdf_path}")

    if not Path(pdf_path).exists():
        logger.error(f"Input PDF not found: {pdf_path}")
        sys.exit(1)

    if (out / "qc_report.json").exists() and not force:
        logger.warning("Output already exists. Use --force to overwrite.")
        sys.exit(0)

    errors: list[dict] = []

    # ------------------------------------------------------------------ 1
    logger.info("Step 1/6  inventory")
    inventory_data: dict = {}
    try:
        inventory_data = inv_mod.run_inventory(pdf_path)
        (out / "inventory.json").write_text(
            json.dumps(inventory_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(
            f"          pages={inventory_data.get('page_count')}  "
            f"text={inventory_data.get('has_extractable_text')}  "
            f"images={inventory_data.get('embedded_image_count')}"
        )
        if not inventory_data.get("has_extractable_text"):
            logger.warning("          PDF may be scanned — text quality will be low")
    except Exception:
        msg = traceback.format_exc()
        logger.error(f"          FAILED\n{msg}")
        errors.append({"step": "inventory", "error": msg})

    # ------------------------------------------------------------------ 2
    logger.info("Step 2/6  raw markdown")
    raw_md = ""
    try:
        raw_md = p2m_mod.to_markdown(pdf_path, page_markers=True)
        (out / "raw.md").write_text(raw_md, encoding="utf-8")
        logger.info(f"          {len(raw_md):,} chars → raw.md")
    except Exception:
        msg = traceback.format_exc()
        logger.error(f"          FAILED\n{msg}")
        errors.append({"step": "raw_markdown", "error": msg})

    # ------------------------------------------------------------------ 3
    logger.info("Step 3/6  layout text")
    layout_text = ""
    try:
        layout_text, warning = ext_txt_mod.extract_text(
            pdf_path,
            first_page=first_page,
            last_page=last_page,
            page_markers=True,
        )
        if warning:
            logger.warning(f"          {warning}")
            errors.append({"step": "layout_text", "warning": warning})
        (out / "layout.txt").write_text(layout_text, encoding="utf-8")
        logger.info(f"          {len(layout_text):,} chars → layout.txt")
    except Exception:
        msg = traceback.format_exc()
        logger.error(f"          FAILED\n{msg}")
        errors.append({"step": "layout_text", "error": msg})

    # ------------------------------------------------------------------ 4
    table_meta: list = []
    if skip_tables:
        logger.info("Step 4/6  table extraction  SKIPPED (--skip-tables)")
        tables_dir = out / "tables"
        tables_dir.mkdir(exist_ok=True)
        (tables_dir / "tables_metadata.json").write_text("[]", encoding="utf-8")
    else:
        logger.info("Step 4/6  table extraction")
        try:
            tables_dir = out / "tables"
            result = ext_tbl_mod.extract_tables(
                pdf_path,
                str(tables_dir),
                first_page=first_page or 1,
                last_page=last_page,
            )
            table_meta = result.get("tables_metadata", [])
            logger.info(f"          {result.get('tables_written', 0)} table(s) written → tables/")
        except Exception:
            msg = traceback.format_exc()
            logger.error(f"          FAILED\n{msg}")
            errors.append({"step": "table_extraction", "error": msg})
            tables_dir = out / "tables"
            tables_dir.mkdir(exist_ok=True)
            (tables_dir / "tables_metadata.json").write_text("[]", encoding="utf-8")

    # ------------------------------------------------------------------ 5
    logger.info("Step 5/6  clean markdown")
    clean_md = ""
    qc_partial: dict = {}
    try:
        clean_md, qc_partial = clean_mod.clean_markdown(raw_md)
        (out / "clean.md").write_text(clean_md, encoding="utf-8")
        (out / "qc_partial.json").write_text(
            json.dumps(qc_partial, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(
            f"          {len(clean_md):,} chars → clean.md  "
            f"artifacts={qc_partial.get('artifact_count')}  "
            f"sym_fixes={qc_partial.get('symbol_fixes_count', 0)}  "
            f"sym_warnings={qc_partial.get('symbol_warnings_count', 0)}"
        )
        if qc_partial.get("manual_check_recommended"):
            logger.warning("          Manual check recommended — see qc_partial.json")

        # Write numeric_symbol_qc.csv for easy spreadsheet review
        sym_qc = qc_partial.get("symbol_unit_qc", {})
        csv_path = out / "numeric_symbol_qc.csv"
        pdf_name = Path(pdf_path).name
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "source_file", "page_if_available", "issue_type",
                "original_fragment", "replacement_or_candidates",
                "confidence", "auto_fixed", "manual_check_needed", "context",
            ])
            for fix in sym_qc.get("auto_fixes", []):
                w.writerow([pdf_name, "", "auto_fix",
                             fix["original"], fix["replacement"],
                             fix["confidence"], True, False, ""])
            for warn in sym_qc.get("warnings", []):
                candidates = "; ".join(warn.get("candidate_corrections", []))
                w.writerow([pdf_name, "", warn["issue_type"],
                             warn["fragment"], candidates,
                             "low", False, True, warn.get("context", "")])
        n_fixes = len(sym_qc.get("auto_fixes", []))
        n_warns = len(sym_qc.get("warnings", []))
        if n_fixes or n_warns:
            logger.info(f"          numeric_symbol_qc.csv: {n_fixes} fixes, {n_warns} warnings")
    except Exception:
        msg = traceback.format_exc()
        logger.error(f"          FAILED\n{msg}")
        errors.append({"step": "clean_markdown", "error": msg})
        clean_md = raw_md  # fall back to unclean version

    # ------------------------------------------------------------------ 6
    logger.info("Step 6/6  QC report")
    qc: dict = {}
    try:
        qc = qc_mod.generate_qc_report(
            source_pdf=str(Path(pdf_path).resolve()),
            inventory_data=inventory_data,
            raw_md=raw_md,
            clean_md=clean_md,
            layout_text=layout_text,
            table_meta=table_meta,
            qc_partial=qc_partial,
            output_path=str(out / "qc_report.json"),
        )
        logger.info(
            f"          quality={qc.get('overall_extraction_quality')}  "
            f"recommended={qc.get('recommended_use')}"
        )
        for note in qc.get("notes", []):
            logger.info(f"          NOTE: {note}")
    except Exception:
        msg = traceback.format_exc()
        logger.error(f"          FAILED\n{msg}")
        errors.append({"step": "qc_report", "error": msg})

    # Append pipeline errors into the final report if any
    if errors and qc:
        qc["pipeline_errors"] = errors
        (out / "qc_report.json").write_text(
            json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if errors:
        logger.warning(f"Pipeline complete with {len(errors)} issue(s). See conversion_log.txt.")
    else:
        logger.info("Pipeline complete — no errors.")

    return qc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Run the full PDF → clean markdown + QC pipeline."
    )
    p.add_argument("pdf", help="Input PDF file")
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p.add_argument("--skip-tables", action="store_true", help="Skip table CSV extraction")
    p.add_argument(
        "--force", action="store_true",
        help="Overwrite existing output directory contents",
    )
    p.add_argument(
        "--keep-raw", action="store_true",
        help="(raw.md is always kept; flag is accepted for compatibility)",
    )
    p.add_argument(
        "--pages", metavar="FIRST-LAST",
        help="Restrict extraction to page range, e.g. 1-10",
    )
    p.add_argument("--verbose", action="store_true", help="Verbose logging to stdout")
    args = p.parse_args()

    first_page = last_page = None
    if args.pages:
        try:
            parts = args.pages.split("-")
            first_page = int(parts[0])
            last_page = int(parts[1]) if len(parts) > 1 else None
        except (ValueError, IndexError):
            print(f"Invalid --pages value '{args.pages}'. Use format FIRST-LAST, e.g. 1-10.")
            sys.exit(1)

    run_pipeline(
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        skip_tables=args.skip_tables,
        force=args.force,
        first_page=first_page,
        last_page=last_page,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
