#!/opt/anaconda3/bin/python3
"""Filter CHO host-cell engineering papers by eligibility criteria.

Reads each PDF in a folder, extracts the first N pages (default 3),
and asks an LLM a structured set of eligibility questions. Results are
saved to a TSV that can be resumed — already-scored papers are skipped.

Supported providers:  anthropic (default) | deepseek | minimax

Usage:
    python filter_papers.py <pdf_folder> [-o output.tsv] [--provider deepseek] [--api-key KEY]
    python filter_papers.py <pdf_folder> --max-pages 5

Output columns:
    filename | cho_mentioned | cho_host_cell_subject |
    host_cell_gene_or_pathway_engineering | exogenous_assay_host_only |
    biomanufacturing_relevant_outcome | phenotypic_outcome |
    cho_cell_line | paper_type | include | exclusion_reason | reasoning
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
        "base_url": None,                         # uses native SDK, not openai-compat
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

def extract_abstract_text(pdf_path: str, max_pages: int = 3) -> str:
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

SYSTEM_PROMPT = """You are a systematic reviewer screening papers for a CHO host-cell engineering
evidence database. The database captures evidence about genes and pathways that affect CHO cell
growth, viability, apoptosis, recombinant protein productivity, titer, Qp, product quality,
glycosylation, HCP burden, metabolism, secretion, folding, or industrial production performance.

A paper is included ONLY if it provides evidence about engineering or perturbing CHO host-cell
genes/pathways for CHO cell engineering or biomanufacturing-relevant phenotypes.

Return ONLY valid JSON — no markdown fences, no extra text.

JSON schema:
{
  "cho_mentioned": "yes" | "no" | "unclear",
  "cho_host_cell_subject": "yes" | "no" | "unclear",
  "host_cell_gene_or_pathway_engineering": "yes" | "no" | "unclear",
  "exogenous_assay_host_only": "yes" | "no" | "unclear",
  "biomanufacturing_relevant_outcome": "yes" | "no" | "unclear",
  "phenotypic_outcome": "yes" | "no" | "unclear",
  "cho_cell_line": "CHO-K1" | "CHO-DG44" | "GS-CHO" | "CHO-S" | "generic" | "none" | "unclear",
  "paper_type": "direct_CHO_host_engineering" | "CHO_pathway_association" | "CHO_CRISPR_or_omics_screen" | "CHO_platform_or_clone_screening" | "heterologous_expression_assay_host_only" | "antigen_or_antibody_production_host_only" | "non_CHO_mammalian_engineering" | "review_or_background" | "irrelevant" | "unclear",
  "include": true | false,
  "exclusion_reason": "<short phrase if excluded, empty string if included>",
  "reasoning": "<one or two sentences explaining the decision>"
}

--- Field definitions ---

1. cho_mentioned
Does the paper mention CHO cells at all?

2. cho_host_cell_subject
Answer yes ONLY if the biology or engineering of the CHO host cell itself is a main subject.
Answer no if CHO is only used as a platform to express an exogenous protein, mutant, receptor,
or antigen for a non-CHO biological question.

3. host_cell_gene_or_pathway_engineering
Answer yes ONLY if a CHO host-cell gene, endogenous pathway, or host-cell process is
intentionally perturbed or analyzed for CHO engineering relevance.

YES examples:
- BAX/BAK knockout in CHO to reduce apoptosis
- FUT8 knockout in CHO to alter glycosylation
- LDHA knockdown in CHO to reduce lactate
- XBP1s overexpression in CHO to improve secretion
- YAP5SA overexpression in CHO to improve growth/productivity
- CHO CRISPR/omics screen for growth, productivity, HCP, or viability hits

NO examples:
- Transfection of human PDGFRA mutant into CHO to test drug sensitivity
- Expression of human ion channels in CHO for electrophysiology
- Expression of recombinant antigens in CHO to generate antibodies
- CHO used for ligand-binding, imaging, PET, adhesion, or receptor assays
- CHO as a generic transfection host for a non-CHO biological question

4. exogenous_assay_host_only
Answer yes if CHO is used mainly to express an exogenous human/mouse gene, receptor, ion channel,
antigen, disease mutant, or construct, and the paper's biological question is NOT CHO host-cell
engineering.

5. biomanufacturing_relevant_outcome
Answer yes ONLY if the paper measures or discusses:
growth, viability, apoptosis resistance, culture longevity, VCD, IVCC, titer, Qp, recombinant
protein productivity, glycosylation/product quality, lactate/ammonia/metabolism, HCP, secretion/
folding/ER stress, clone stability, or production-process performance.
Do NOT count drug sensitivity of an exogenous human disease mutation.

6. phenotypic_outcome
Any measurable phenotype, even if not biomanufacturing-relevant.

7. cho_cell_line
Most specific sub-line mentioned; use "generic" if only "CHO" with no sub-line; "none" if
no CHO cells present.

8. paper_type
Choose the single most specific category.

--- Include rule ---
include = true ONLY when ALL of the following hold:
  cho_host_cell_subject == "yes"
  AND host_cell_gene_or_pathway_engineering == "yes"
  AND biomanufacturing_relevant_outcome == "yes"
  AND exogenous_assay_host_only != "yes"

--- Worked examples ---

Example 1 (exclude — heterologous assay host):
Paper transfects human PDGFRA WT/D842V/L839P into CHO cells to test imatinib sensitivity in GIST.
{
  "cho_mentioned": "yes", "cho_host_cell_subject": "no",
  "host_cell_gene_or_pathway_engineering": "no", "exogenous_assay_host_only": "yes",
  "biomanufacturing_relevant_outcome": "no", "phenotypic_outcome": "yes",
  "cho_cell_line": "generic", "paper_type": "heterologous_expression_assay_host_only",
  "include": false,
  "exclusion_reason": "CHO used as assay host for human disease-mutation drug sensitivity, not CHO engineering.",
  "reasoning": "CHO is the expression vehicle for human PDGFRA mutants; the biological question is GIST drug resistance, not CHO host-cell engineering."
}

Example 2 (include — direct CHO host engineering):
Paper overexpresses YAP5SA in EPO-producing CHO-K1 cells and reports VCD, apoptosis, EPO titer, Qp.
{
  "cho_mentioned": "yes", "cho_host_cell_subject": "yes",
  "host_cell_gene_or_pathway_engineering": "yes", "exogenous_assay_host_only": "no",
  "biomanufacturing_relevant_outcome": "yes", "phenotypic_outcome": "yes",
  "cho_cell_line": "CHO-K1", "paper_type": "direct_CHO_host_engineering",
  "include": true, "exclusion_reason": "",
  "reasoning": "YAP5SA is overexpressed in CHO-K1 to improve growth and productivity — direct CHO host-cell engineering with biomanufacturing outcomes."
}

Example 3 (exclude — antigen production host):
Paper uses CHO cells to express a recombinant antigen for antibody generation.
{
  "cho_mentioned": "yes", "cho_host_cell_subject": "no",
  "host_cell_gene_or_pathway_engineering": "no", "exogenous_assay_host_only": "yes",
  "biomanufacturing_relevant_outcome": "no", "phenotypic_outcome": "no",
  "cho_cell_line": "generic", "paper_type": "antigen_or_antibody_production_host_only",
  "include": false,
  "exclusion_reason": "CHO used solely as antigen production host; no CHO engineering question.",
  "reasoning": "The biological question is immunology, not CHO cell engineering."
}

Example 4 (include — CRISPR/omics screen):
CHO CRISPR screen identifies genes affecting growth, viability, productivity, or HCP secretion.
{
  "cho_mentioned": "yes", "cho_host_cell_subject": "yes",
  "host_cell_gene_or_pathway_engineering": "yes", "exogenous_assay_host_only": "no",
  "biomanufacturing_relevant_outcome": "yes", "phenotypic_outcome": "yes",
  "cho_cell_line": "generic", "paper_type": "CHO_CRISPR_or_omics_screen",
  "include": true, "exclusion_reason": "",
  "reasoning": "Genome-scale screen in CHO cells with direct biomanufacturing-relevant readouts."
}
"""

USER_TEMPLATE = """Paper filename: {filename}

Abstract / first pages text:
\"\"\"
{text}
\"\"\"

Evaluate against the four eligibility criteria and return the JSON decision."""


# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------

def _parse_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Could not parse JSON from: {raw[:200]}")


def score_with_anthropic(api_key: str, filename: str, text: str) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=PROVIDERS["anthropic"]["model"],
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": USER_TEMPLATE.format(filename=filename, text=text[:4000])}],
    )
    return _parse_json(response.content[0].text.strip())


def score_with_openai_compat(provider: str, api_key: str, filename: str, text: str) -> dict:
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])
    response = client.chat.completions.create(
        model=cfg["model"],
        max_tokens=512,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_TEMPLATE.format(filename=filename, text=text[:4000])},
        ],
    )
    return _parse_json(response.choices[0].message.content.strip())


def score_abstract(provider: str, api_key: str, filename: str, text: str) -> dict:
    if provider == "anthropic":
        return score_with_anthropic(api_key, filename, text)
    return score_with_openai_compat(provider, api_key, filename, text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

FIELDNAMES = [
    "filename",
    "cho_mentioned",
    "cho_host_cell_subject",
    "host_cell_gene_or_pathway_engineering",
    "exogenous_assay_host_only",
    "biomanufacturing_relevant_outcome",
    "phenotypic_outcome",
    "cho_cell_line",
    "paper_type",
    "include",
    "exclusion_reason",
    "reasoning",
]

ERROR_ROW = {
    "cho_mentioned": "unclear",
    "cho_host_cell_subject": "unclear",
    "host_cell_gene_or_pathway_engineering": "unclear",
    "exogenous_assay_host_only": "unclear",
    "biomanufacturing_relevant_outcome": "unclear",
    "phenotypic_outcome": "unclear",
    "cho_cell_line": "unclear",
    "paper_type": "unclear",
    "include": False,
    "exclusion_reason": "",
}


def load_existing(output_path: str) -> set:
    done = set()
    if not os.path.exists(output_path):
        return done
    with open(output_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            done.add(row["filename"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter CHO engineering papers by eligibility.")
    parser.add_argument("pdf_folder", help="Folder containing PDF files")
    parser.add_argument("-o", "--output", default="filter_results.tsv",
                        help="Output TSV file (default: filter_results.tsv)")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="anthropic",
                        help="LLM provider: anthropic | deepseek | minimax  (default: anthropic)")
    parser.add_argument("--api-key",
                        help="API key. If omitted, reads from the provider's env var "
                             "(ANTHROPIC_API_KEY / DEEPSEEK_API_KEY / MINIMAX_API_KEY)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Seconds between API calls (default: 0.5)")
    parser.add_argument("--max-pages", type=int, default=3,
                        help="Pages to extract from each PDF (default: 3)")
    args = parser.parse_args()

    cfg = PROVIDERS[args.provider]
    api_key = args.api_key or os.environ.get(cfg["env_var"])
    if not api_key:
        sys.exit(f"ERROR: Pass --api-key or set the {cfg['env_var']} environment variable.")

    pdfs = sorted(f for f in os.listdir(args.pdf_folder) if f.lower().endswith(".pdf"))
    if not pdfs:
        sys.exit(f"No PDF files found in {args.pdf_folder}")

    already_done = load_existing(args.output)
    remaining = [p for p in pdfs if p not in already_done]

    print(f"Provider : {args.provider}  ({cfg['model']})")
    print(f"Found {len(pdfs)} PDFs — {len(already_done)} already scored, {len(remaining)} to process.")
    print(f"Output   : {args.output}\n")

    write_header = not os.path.exists(args.output) or len(already_done) == 0
    out_file = open(args.output, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_file, fieldnames=FIELDNAMES, delimiter="\t")
    if write_header:
        writer.writeheader()
        out_file.flush()

    included = excluded = errors = 0

    for i, filename in enumerate(remaining, 1):
        pdf_path = os.path.join(args.pdf_folder, filename)
        print(f"[{i}/{len(remaining)}] {filename[:75]}", end=" ... ", flush=True)

        text = extract_abstract_text(pdf_path, max_pages=args.max_pages)
        if text.startswith("[EXTRACTION ERROR"):
            result = {"filename": filename, **ERROR_ROW, "reasoning": text}
            errors += 1
        else:
            try:
                scores = score_abstract(args.provider, api_key, filename, text)
                result = {"filename": filename, **scores}
            except Exception as e:
                result = {"filename": filename, **ERROR_ROW, "reasoning": f"[API ERROR] {e}"}
                errors += 1

        # Enforce include rule in Python — stricter than LLM judgment alone
        include_flag = (
            result.get("cho_host_cell_subject") == "yes"
            and result.get("host_cell_gene_or_pathway_engineering") == "yes"
            and result.get("biomanufacturing_relevant_outcome") == "yes"
            and result.get("exogenous_assay_host_only") != "yes"
        )
        # Warn in reasoning when the LLM said include=true but the rule overrides to false
        if result.get("include") is True and not include_flag:
            result["reasoning"] = (
                "[OVERRIDDEN to exclude by Python rule] " + result.get("reasoning", "")
            )
            if not result.get("exclusion_reason"):
                result["exclusion_reason"] = "Failed strict Python include rule."
        result["include"] = include_flag

        if include_flag:
            included += 1
            status = "INCLUDE"
        else:
            excluded += 1
            status = "exclude"

        print(f"{status}  | {result.get('reasoning', '')[:80]}")
        writer.writerow(result)
        out_file.flush()

        if i < len(remaining):
            time.sleep(args.delay)

    out_file.close()
    total = len(already_done) + len(remaining)
    print(f"\n--- Done ---")
    print(f"Processed : {len(remaining)} new  ({total} total)")
    print(f"INCLUDE   : {included}")
    print(f"exclude   : {excluded}")
    print(f"errors    : {errors}")
    print(f"Results   : {args.output}")


if __name__ == "__main__":
    main()
