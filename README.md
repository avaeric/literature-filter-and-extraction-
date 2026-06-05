# PDF Tools — Biomedical Literature Processing Pipeline

Small, standalone scripts for converting PDFs to clean markdown and producing
quality-control reports. Designed for CHO cell engineering literature, but
works for any biomedical PDF.

---

## Recommended workflow

Run the full pipeline on a single PDF:

```
python process_pdf.py paper.pdf -o output/paper_name/
```

Common flags:

```
--skip-tables   skip CSV table extraction (faster, use when tables are not needed)
--force         overwrite an existing output directory
--pages 1-10    only process pages 1–10
--verbose       print every log line to the terminal
```

---

## Output folder structure

```
output/paper_name/
    raw.md                  raw pymupdf4llm markdown (with page markers)
    clean.md                noise-removed, artefact-normalised markdown (use this for AI)
    layout.txt              pdftotext -layout output (column-aware plain text)
    tables/
        p03_t01.csv         one CSV per detected table (page 3, table 1)
        p04_t01.csv
        tables_metadata.json  per-table confidence flags
    inventory.json          page count, PDF metadata, text extractability
    qc_partial.json         cleaning stats (artefact counts, KO notation flags)
    qc_report.json          combined QC report with overall quality score
    conversion_log.txt      timestamped log of every pipeline step
```

---

## What each output file contains

| File | Purpose |
|---|---|
| `raw.md` | Unmodified pymupdf4llm output. Preserve this — it lets you re-run cleaning without re-converting the PDF. |
| `clean.md` | The file to feed to an AI model. Noise and common artefacts removed. |
| `layout.txt` | pdftotext output with column layout preserved. More reliable for double-column papers than raw.md. |
| `tables/p##_t##.csv` | One CSV per detected table — use these for any numeric work, not the markdown table in clean.md. |
| `tables_metadata.json` | Confidence flags for each table (row counts, empty-cell ratio, detected anomalies). |
| `inventory.json` | Quick diagnostic: page count, title/author from PDF metadata, whether text is extractable, image count. |
| `qc_report.json` | Combined quality assessment — see below. |
| `numeric_symbol_qc.csv` | Every auto-fixed symbol and every ambiguous symbol warning, one row per item. Open in Excel or Numbers for manual review. |
| `conversion_log.txt` | Full pipeline log. Check this first if something looks wrong. |

---

## Individual scripts (still usable standalone)

| Script | What it does | When to use |
|---|---|---|
| `inventory.py` | Page count, metadata, text sample, image count | Run first on an unfamiliar PDF |
| `pdf_to_markdown.py` | Markdown via pymupdf4llm (headings, lists, tables, page markers) | When you want structure for LLM use |
| `extract_text.py` | Plain text via pdftotext -layout (page markers) | Fallback for double-column papers |
| `extract_tables.py` | One CSV per detected table + metadata JSON | Numeric table work |
| `clean_markdown.py` | Noise removal + artefact normalisation on a raw.md | Re-running cleaning without re-converting |
| `qc_report.py` | Combine inventory/markdown/layout/tables into qc_report.json | Re-generating QC without re-running the whole pipeline |
| `process_pdf.py` | **Orchestrates all of the above** | Normal use |

---

## Understanding qc_report.json

```json
{
  "source_pdf": "absolute path to the input PDF",
  "page_count": 12,
  "has_extractable_text": true,
  "raw_markdown_chars": 45231,
  "clean_markdown_chars": 43100,
  "layout_text_chars": 38900,
  "embedded_image_count": 8,
  "tables_detected": 3,
  "possible_scanned_pdf": false,
  "possible_double_column": true,
  "abstract_low_confidence": false,
  "table_extraction_low_confidence": false,
  "figure_values_missing": true,
  "possible_broken_knockout_notation": true,
  "unit_or_superscript_artifacts_detected": true,
  "title_candidate_from_metadata": "Title from PDF metadata",
  "title_candidate_from_markdown": "Title found in markdown",
  "title_match_score": 0.92,
  "source_mismatch_warning": false,
  "overall_extraction_quality": "medium",
  "recommended_use": "use_with_caution",
  "notes": [
    "Double-column layout detected. Prefer Results/Methods for extraction.",
    "Unit/superscript artefacts detected — verify critical numeric values."
  ]
}
```

**`overall_extraction_quality`** — `high / medium / low`

| Value | Meaning |
|---|---|
| `high` | Text extractable, title matched, low artefact count, no major layout warnings |
| `medium` | Text extractable but double-column, some artefacts, tables unreliable, or title mismatch |
| `low` | Likely scanned, very short extracted text, or severe source mismatch |

**`recommended_use`** — `suitable_for_llm_extraction / use_with_caution / manual_review_required`

---

## Important limitations

**clean.md is not a faithful reproduction of the paper.**
It is an intermediate representation produced for AI reading. Scientific meaning
is preserved as carefully as possible, but layout artefacts, encoding errors, and
reading-order mistakes may exist. Do not cite or distribute clean.md as a
substitute for the original paper.

**Symbol and unit normalisation in clean.md.**
High-confidence symbols are auto-fixed directly in clean.md:
`μg/mL`, `μM`, `μL`, `μm`, `°C`, `±`, `×10^N`, `mL^-1`, `TNF-α`, `NF-κB`,
`TGF-β`, `β-actin`, microscope magnifications, isotope labels (`^68Ga`, `35S`).
These fixes are recorded in `qc_report.json` under `symbol_unit_qc.auto_fixes`.

Ambiguous symbols are **not** auto-fixed and remain unchanged in clean.md.
These include: P values (`P < 0.05` vs `P ≤ 0.05`), fold-change symbols
(`500× cold peptide`), `IFN-α/β/γ`, and `α/β-tubulin`.
All ambiguous cases are listed in `numeric_symbol_qc.csv` with context for
manual review. Do not treat clean.md as correct for these values — verify
against the original PDF.

**Key quantitative evidence must be verified.**
Even after cleaning, values in clean.md may be wrong. Always cross-check
critical numeric results (doses, cell counts, titre values) against the
original PDF before using them as evidence.

**Tables in markdown can be misaligned.**
pymupdf4llm emits markdown table syntax, but column alignment is unreliable for
complex or borderless tables. Always use the CSV files in `tables/` for any
numeric or quantitative work.

**Figures are not extracted.**
Values, trends, or data that appear only in figures are absent from all text
outputs. If a key result is described only in a figure caption or visible only
in a graph, it will not be available in clean.md.

**Double-column papers may have reading-order errors.**
Abstract and first-page text of two-column journal articles is often extracted
in the wrong order. If `possible_double_column = true`, cross-check the abstract
section against layout.txt or the original PDF.

**Gene knockout notation may be corrupted.**
PDF encoding of special characters (−/−, −/+, Δ) is unreliable. Patterns like
`Gene−/−` or `Gene-null` are flagged in qc_report.json but the original text is
preserved. Always verify knockout genotypes against the original paper.

**Units and superscripts may be mangled.**
Values like `10^6`, `mg/mL`, or `µg/mL` are often encoded as bracket artefacts
(`10[6]`, `mL[−][1]`). The cleaning step normalises common patterns, but not all
artefacts are detected. Verify numeric values in critical passages manually.

**CHO appearing in a paper does not mean it is CHO gene-engineering evidence.**
Many papers mention CHO cells in passing (comparison experiments, reagent
preparation, etc.) without providing gene-level evidence. Do not treat presence
of "CHO" as a relevance signal.

---

## Dependencies

**Python packages:**
```
pip install pdfplumber pymupdf4llm
```
pymupdf4llm pulls in PyMuPDF automatically.

**System tools (install via brew on macOS):**
```
brew install poppler
```
Provides `pdfinfo`, `pdftotext`, `pdfimages` — used by inventory.py and extract_text.py.

---

## Out of scope

These scripts read PDFs only. Creating, merging, splitting, filling forms,
watermarking, or encrypting PDFs requires a different tool.

Gene-level evidence extraction, scoring, and CHO-specific biological
classification are handled by downstream scripts (not yet implemented).
