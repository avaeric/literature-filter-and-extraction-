#!/opt/anaconda3/bin/python3
"""Extract structured gene-evidence rows from CHO engineering papers.

Reads the included papers from a filter_results.tsv, extracts full text
from each PDF, and uses an LLM to populate the same schema as
gene_evidence_summary_trial_v2.tsv. Supports resume — already-extracted
papers are skipped.

Supported providers: anthropic (default) | deepseek | minimax

Usage:
    python extract_to_table.py \\
        --filter   pipeline_output/filter_results.tsv \\
        --pdf-dir  source_papers_200 \\
        --output   pipeline_output/extraction_results.tsv \\
        --provider deepseek --api-key sk-YOUR-KEY

Output columns (same as gene_evidence_summary_trial_v2.tsv):
    gene_name | functional_category | pathway_or_process | evidence_context |
    cell_line_or_system | evidence_type | reported_perturbation |
    single_or_combination | phenotype_affected | growth_survival_effect |
    productivity_effect | quality_or_metabolism_effect |
    reported_quantitative_effect | key_evidence_summary |
    cho_direct_evidence | suggested_direction_from_literature |
    confidence | reference | source_pdf
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import fitz  # PyMuPDF


# ---------------------------------------------------------------------------
# Provider config
# ---------------------------------------------------------------------------

PROVIDERS = {
    "anthropic": {
        "base_url": None,
        "model":    "claude-haiku-4-5-20251001",
        "env_var":  "ANTHROPIC_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model":    "deepseek-chat",
        "env_var":  "DEEPSEEK_API_KEY",
    },
    "minimax": {
        "base_url": "https://api.minimaxi.chat/v1",
        "model":    "MiniMax-Text-01",
        "env_var":  "MINIMAX_API_KEY",
    },
}


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_full_text(pdf_path: str, max_pages: int = 999) -> str:
    try:
        doc = fitz.open(pdf_path)
        pages = min(max_pages, doc.page_count)
        parts = [doc[i].get_text("text") for i in range(pages)]
        doc.close()
        return "\n".join(parts).strip()
    except Exception as e:
        return f"[EXTRACTION ERROR: {e}]"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a scientific data extractor building a CHO host-cell engineering
evidence database. For each paper you are given, extract every gene or pathway engineering
intervention described and return a JSON array of evidence rows.

Return ONLY a valid JSON array — no markdown fences, no explanation, no extra text.
If no extractable gene-level evidence exists, return an empty array: []

Each element in the array must follow this exact schema:

{
  "gene_name": "<HGNC gene symbol or pathway name, e.g. BCL2, FUT8, XBP1, LDHA>",
  "functional_category": "<e.g. Apoptosis | Glycosylation | Metabolism | Secretion | Growth | Productivity | Epigenetics | Signaling | other>",
  "pathway_or_process": "<specific pathway, e.g. Intrinsic apoptosis; Bcl-2 family regulation>",
  "evidence_context": "<Direct CHO gene engineering | Mammalian mechanistic evidence | CHO omics/association>",
  "cell_line_or_system": "<exact cell line stated in paper, e.g. CHO-K1, CHO-DG44, GS-CHO, hybridoma, HEK293>",
  "evidence_type": "<KO | KD | OEX | KI | screen | association | review>",
  "reported_perturbation": "<exact perturbation described, e.g. BCL2 overexpression via pCDNA3.1 vector in CHO-K1>",
  "single_or_combination": "<Single | Combination>",
  "phenotype_affected": "<comma-separated list: Survival | Apoptosis | Growth | Productivity | Titer | Glycosylation | Metabolism | HCP | Secretion | Quality>",
  "growth_survival_effect": "<Detailed description of growth/viability/apoptosis result with numbers if reported. Write 'Not reported' if absent.>",
  "productivity_effect": "<Detailed description of titer/Qp/productivity result with numbers if reported. Write 'Not reported' if absent.>",
  "quality_or_metabolism_effect": "<Detailed description of glycosylation/HCP/metabolite/ER-stress result. Write 'Not reported' if absent.>",
  "reported_quantitative_effect": "<All numeric values reported: fold-changes, %, absolute values, timepoints, n, p-values. One fact per semicolon.>",
  "key_evidence_summary": "<2-4 sentences summarising the key finding, experimental system, key numbers, and any caveats.>",
  "cho_direct_evidence": "<Yes | No | Partial — Yes if experiment was performed in CHO; Partial if analogous mammalian host; No if only non-CHO>",
  "suggested_direction_from_literature": "<KO | KD | OEX | combination KO | combination OEX | screen hit — what action the literature supports for CHO engineering>",
  "confidence": "<High | Medium | Low>",
  "reference": "<Author et al., Year, short title>"
}

Rules:
- One row per gene per paper. If a paper tests multiple genes separately, create one row each.
- If a paper tests a combination (e.g. BCL2 + BAG1 co-overexpression), create one combined row
  with single_or_combination = "Combination" AND individual rows for each gene where individual
  data exist.
- gene_name must be a recognised gene symbol. For pathways without a single gene (e.g. UPR,
  autophagy), use the pathway name.
- Do not invent data. If a value is not stated in the paper, write "Not reported".
- cho_direct_evidence = "Yes" only if the experiment was done in CHO cells directly.
- confidence rubric:
    High   = direct CHO experiment + quantitative outcome + multiple replicates
    Medium = direct CHO or close mammalian host, quantitative data but limited replicates
             OR CHO association without direct perturbation
    Low    = review citation, indirect evidence, non-mammalian model, or missing quantification
"""

USER_TEMPLATE = """Paper filename: {filename}

Full paper text (up to {pages} pages):
\"\"\"
{text}
\"\"\"

Extract all gene/pathway engineering evidence rows and return the JSON array."""


# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------

def _parse_json_array(raw: str) -> list:
    raw = raw.strip()
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw.strip()).strip()
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass
    # Try extracting array from within the response
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON array from: {raw[:300]}")


def call_anthropic(api_key: str, filename: str, text: str, max_pages: int) -> list:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=PROVIDERS["anthropic"]["model"],
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": USER_TEMPLATE.format(
            filename=filename, text=text[:80000], pages=max_pages)}],
    )
    return _parse_json_array(response.content[0].text.strip())


def call_openai_compat(provider: str, api_key: str, filename: str, text: str, max_pages: int) -> list:
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])
    response = client.chat.completions.create(
        model=cfg["model"],
        max_tokens=8192,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_TEMPLATE.format(
                filename=filename, text=text[:80000], pages=max_pages)},
        ],
    )
    return _parse_json_array(response.choices[0].message.content.strip())


def extract_evidence(provider: str, api_key: str, filename: str, text: str, max_pages: int) -> list:
    if provider == "anthropic":
        return call_anthropic(api_key, filename, text, max_pages)
    return call_openai_compat(provider, api_key, filename, text, max_pages)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

FIELDNAMES = [
    "gene_name",
    "functional_category",
    "pathway_or_process",
    "evidence_context",
    "cell_line_or_system",
    "evidence_type",
    "reported_perturbation",
    "single_or_combination",
    "phenotype_affected",
    "growth_survival_effect",
    "productivity_effect",
    "quality_or_metabolism_effect",
    "reported_quantitative_effect",
    "key_evidence_summary",
    "cho_direct_evidence",
    "suggested_direction_from_literature",
    "confidence",
    "reference",
    "source_pdf",
]

EXPECTED_KEYS = set(FIELDNAMES) - {"source_pdf"}


def normalise_row(row: dict, source_pdf: str) -> dict:
    """Ensure every field is present and add source_pdf."""
    clean = {k: str(row.get(k, "Not reported")).strip() for k in FIELDNAMES if k != "source_pdf"}
    clean["source_pdf"] = source_pdf
    return clean


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------

def load_extracted_pdfs(output_path: str) -> set:
    done = set()
    if not os.path.exists(output_path):
        return done
    with open(output_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pdf = row.get("source_pdf", "").strip()
            if pdf:
                done.add(pdf)
    return done


def load_included_papers(filter_tsv: str) -> list:
    papers = []
    with open(filter_tsv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if str(row.get("include", "")).strip().lower() in ("true", "1", "yes"):
                papers.append(row["filename"].strip())
    return papers


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract gene-evidence rows from included CHO papers.")
    parser.add_argument("--filter",   required=True, help="filter_results.tsv from filter_papers.py")
    parser.add_argument("--pdf-dir",  required=True, help="Folder containing the PDF files")
    parser.add_argument("--output",   default="extraction_results.tsv", help="Output TSV file")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="anthropic",
                        help="LLM provider (default: anthropic)")
    parser.add_argument("--api-key",  help="API key (or set env var)")
    parser.add_argument("--delay",    type=float, default=1.0,
                        help="Seconds between API calls (default: 1.0)")
    parser.add_argument("--max-pages", type=int, default=999,
                        help="Pages to read from each PDF (default: all pages)")
    args = parser.parse_args()

    cfg = PROVIDERS[args.provider]
    api_key = args.api_key or os.environ.get(cfg["env_var"])
    if not api_key:
        sys.exit(f"ERROR: Pass --api-key or set {cfg['env_var']}")

    included = load_included_papers(args.filter)
    if not included:
        sys.exit("No included papers found in filter results.")

    already_done = load_extracted_pdfs(args.output)
    remaining = [p for p in included if p not in already_done]

    print(f"Provider  : {args.provider}  ({cfg['model']})")
    print(f"Included  : {len(included)} papers — {len(already_done)} already extracted, {len(remaining)} to process.")
    print(f"Output    : {args.output}\n")

    write_header = not os.path.exists(args.output) or len(already_done) == 0
    out_file = open(args.output, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_file, fieldnames=FIELDNAMES, delimiter="\t")
    if write_header:
        writer.writeheader()
        out_file.flush()

    total_rows = 0

    for i, filename in enumerate(remaining, 1):
        pdf_path = os.path.join(args.pdf_dir, filename)
        print(f"[{i}/{len(remaining)}] {filename[:75]}", flush=True)

        if not os.path.exists(pdf_path):
            print(f"           WARNING: PDF not found — skipping")
            continue

        text = extract_full_text(pdf_path, max_pages=args.max_pages)
        if text.startswith("[EXTRACTION ERROR"):
            print(f"           ERROR: {text}")
            continue

        try:
            rows = extract_evidence(args.provider, api_key, filename, text, args.max_pages)
        except Exception as e:
            print(f"           API ERROR: {e}")
            continue

        if not rows:
            print(f"           No evidence rows returned.")
        else:
            for row in rows:
                writer.writerow(normalise_row(row, filename))
            out_file.flush()
            total_rows += len(rows)
            print(f"           {len(rows)} row(s) extracted  (total so far: {total_rows})")

        if i < len(remaining):
            time.sleep(args.delay)

    out_file.close()
    print(f"\n--- Done ---")
    print(f"Papers processed : {len(remaining)}")
    print(f"Evidence rows    : {total_rows}")
    print(f"Output           : {args.output}")


if __name__ == "__main__":
    main()
