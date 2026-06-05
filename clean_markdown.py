"""Clean raw PDF-to-markdown output for downstream AI extraction.

Usage:
    python clean_markdown.py raw.md -o clean.md
    python clean_markdown.py raw.md -o clean.md --qc qc_partial.json

IMPORTANT LIMITATIONS
---------------------
- clean.md is an intermediate representation for AI reading, NOT a legally
  faithful reproduction of the original paper.
- High-confidence symbol/unit fixes ARE applied automatically (e.g. μg/mL,
  ±, °C, 10^6). Ambiguous cases are NOT auto-fixed.
- Ambiguous P values, fold-change symbols, and unclear Greek letters are
  written to numeric_symbol_qc.csv and flagged in qc_partial.json.
- Tables may be misaligned — use CSV extracts for numeric work.
- Values only present in figures are NOT available here.
- Gene knockout notation and units may still be corrupted after cleaning.
- Double-column reading order may be wrong on abstract/first page.
- Do NOT rewrite or interpret scientific claims.
"""
import argparse
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Noise patterns — lines/blocks to remove
# ---------------------------------------------------------------------------

_NOISE_LINE_PATTERNS = [
    re.compile(r"^Downloaded from\b.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^at\s+\S+\s+on\s+\w+\s+\d+,\s+\d{4}$", re.IGNORECASE | re.MULTILINE),
    re.compile(
        r"^[©℗]\s*\d{4}\s+.{0,80}(Inc|Ltd|LLC|Press|Elsevier|Wiley|Springer|Nature|AAAS|Society).*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(r"^Copyright\s+[©℗]?\s*\d{4}.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^All rights reserved\.?\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^[A-Z][A-Za-z &]+\.\s+\d{4};\d+[:\(]\d+.*$", re.MULTILINE),
    re.compile(
        r"^(?:Received|Accepted|Available online|Revised|Published)\s*:?\s*\d.*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(r"^\s*\d{1,4}\s*$", re.MULTILINE),
]

_CC_LICENSE_RE = re.compile(
    r"This (?:article|work|content|paper) is (?:licensed|published|distributed)"
    r" under(?: the terms of)? (?:a |the )?Creative Commons[^\n]+"
    r"(?:\n(?![\n#*>])[^\n]*){0,12}",
    re.IGNORECASE,
)
_CC_MARKER = "\n<!-- CC-BY license block removed -->\n"


# ---------------------------------------------------------------------------
# Bracket-notation artefact normalisation (_ARTIFACT_SUBS)
#
# These handle cases where PDF superscripts/special chars were encoded as
# literal bracket sequences: 10[6], mL[−][1], [35]S, etc.
# They run first and are counted in artifact_count (not individually tracked).
# ---------------------------------------------------------------------------

_ARTIFACT_SUBS = [
    # per-unit bracket notation (most specific first)
    (re.compile(r"mg\s+mL\s*\[[−\-]\]\s*\[1\]"),    "mg/mL"),
    (re.compile(r"mg\s+mL\s*\[[−\-]1\]"),            "mg/mL"),
    (re.compile(r"[µμ]g\s+mL\s*\[[−\-]\]\s*\[1\]"), "µg/mL"),
    (re.compile(r"[µμ]g\s+mL\s*\[[−\-]1\]"),        "µg/mL"),
    (re.compile(r"ug\s+mL\s*\[[−\-]\]\s*\[1\]"),    "µg/mL"),
    (re.compile(r"ug\s+mL\s*\[[−\-]1\]"),            "µg/mL"),
    (re.compile(r"g\s+L\s*\[[−\-]\]\s*\[1\]"),      "g/L"),
    (re.compile(r"g\s+L\s*\[[−\-]1\]"),              "g/L"),
    (re.compile(r"mL\s*\[[−\-]\]\s*\[1\]"),          "mL^-1"),
    (re.compile(r"mL\s*\[[−\-]1\]"),                 "mL^-1"),
    (re.compile(r"L\s*\[[−\-]\]\s*\[1\]"),           "L^-1"),
    (re.compile(r"L\s*\[[−\-]1\]"),                  "L^-1"),
    # temperature
    (re.compile(r"(\d+)\s*\[°\]\s*C\b"),             r"\1°C"),
    (re.compile(r"(\d+)\s*\[�\]\s*C\b"),        r"\1°C"),
    (re.compile(r"(\d+)\s*�\s*C\b"),            r"\1°C"),
    # superscripts
    (re.compile(r"\b10\s*\[(\d{1,2})\]"),            r"10^\1"),
    # isotopes
    (re.compile(r"\[\s*\[35\]\s*S\s*\]"),            "35S"),
    (re.compile(r"\[35\]\s*S\b"),                    "35S"),
    (re.compile(r"\bm\s*\[7\]\s*GTP\b"),             "m7GTP"),
    # plus/minus bracket forms
    (re.compile(r"\[\s*[±\+][\-/]?\s*\]"),           "±"),
    (re.compile(r"\+\s*/\s*-"),                       "±"),
]


# ---------------------------------------------------------------------------
# Replacement-char (U+FFFD) context-aware normalisation
# ---------------------------------------------------------------------------
# PDF/OCR failure replaces unknown characters with �.
# We fix patterns where the surrounding context makes the symbol unambiguous,
# and warn about everything else.


def _context(text: str, pos: int, window: int = 70) -> str:
    """Return ~window chars of text centred on pos, with newlines collapsed."""
    start = max(0, pos - window // 2)
    end = min(len(text), pos + window // 2)
    return text[start:end].replace("\n", " ").strip()


def normalize_scientific_symbols(text: str) -> tuple[str, list[dict], list[dict]]:
    """Context-aware normalisation of U+FFFD replacement-character artefacts.

    Auto-fixes only patterns where context is highly reliable.
    Everything else is added to warnings for manual review.

    Returns (cleaned_text, auto_fixes, warnings).
    """
    fixes: list[dict] = []
    warnings_out: list[dict] = []
    warned_spans: set[int] = set()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _apply(pat: re.Pattern, repl_fn, rule: str) -> None:
        """Apply a high-confidence fix and record each substitution."""
        nonlocal text

        def _sub(m: re.Match) -> str:
            repl = repl_fn(m)
            fixes.append({
                "original": m.group(0),
                "replacement": repl,
                "rule": rule,
                "confidence": "high",
            })
            return repl

        text = pat.sub(_sub, text)

    def _warn(pat: re.Pattern, issue_type: str, candidates: list[str]) -> None:
        """Record ambiguous matches and track their character spans."""
        for m in pat.finditer(text):
            warned_spans.update(range(m.start(), m.end()))
            warnings_out.append({
                "fragment": m.group(0),
                "issue_type": issue_type,
                "candidate_corrections": candidates,
                "manual_check_needed": True,
                "context": _context(text, m.start()),
            })

    # ── HIGH-CONFIDENCE FIXES (most specific first) ───────────────────────────

    # 1. Micro-units
    #    μg/mL must come before plain μg to prevent partial match
    _apply(re.compile(r'(\d+(?:\.\d+)?)\s*�\s*g\s*/\s*[mM][lL]'),
           lambda m: m.group(1) + ' μg/mL', 'micro_g_per_mL')
    _apply(re.compile(r'(\d+(?:\.\d+)?)\s*�\s*g(?!\s*/\s*[mM])'),
           lambda m: m.group(1) + ' μg', 'micro_g')
    _apply(re.compile(r'(\d+(?:\.\d+)?)\s*�\s*M(?!\w)'),
           lambda m: m.group(1) + ' μM', 'micro_M')
    # μm: allow range like 18-51 μm; exclude mL, MHz, MBq etc.
    _apply(re.compile(r'(\d+(?:[.\-–]\d+)?)\s*�\s*m(?![LlA-Z\d])'),
           lambda m: m.group(1) + ' μm', 'micro_m')
    _apply(re.compile(r'(\d+(?:\.\d+)?)\s*�\s*[Ll](?!\w)'),
           lambda m: m.group(1) + ' μL', 'micro_L')

    # 2. Temperature (bare � before C — bracket form handled by _ARTIFACT_SUBS)
    _apply(re.compile(r'(\d+(?:\.\d+)?)\s*�\s*C\b'),
           lambda m: m.group(1) + '°C', 'temperature_celsius')

    # 3. Plus/minus
    #    number ± number  (measurement ± error)
    _apply(re.compile(r'(\d[\d.]*\s*%?)\s*�\s*(\d[\d.]*\s*%?)'),
           lambda m: m.group(1).rstrip() + ' ± ' + m.group(2).lstrip(),
           'plus_minus_numeric')
    #    mean ± SEM / SD / SE
    _apply(re.compile(r'\bmean\s*�\s*(SEM|SD|SE)\b', re.IGNORECASE),
           lambda m: 'mean ± ' + m.group(1), 'plus_minus_mean_sem')

    # 4. Scientific notation: n × 10^N
    _apply(re.compile(r'(\d[\d.]*)\s*�\s*10\[(\d+)\]'),
           lambda m: m.group(1) + ' × 10^' + m.group(2), 'sci_notation_times_10')
    # plain 10[N] already caught by _ARTIFACT_SUBS; this handles � variant
    _apply(re.compile(r'(\d[\d.]*)\s*�\s*10\^(\d+)'),
           lambda m: m.group(1) + ' × 10^' + m.group(2), 'sci_notation_times_10_caret')

    # 5. Per-unit � variants (complement to _ARTIFACT_SUBS bracket forms)
    _apply(re.compile(r'cells\s+[mM][lL]\s*�\s*1(?!\d)'),
           lambda m: 'cells/mL', 'per_unit_cells_mL_rc')
    _apply(re.compile(r'mg\s+[mM][lL]\s*�\s*1(?!\d)'),
           lambda m: 'mg/mL', 'per_unit_mg_mL_rc')
    _apply(re.compile(r'[µμ]g\s+[mM][lL]\s*�\s*1(?!\d)'),
           lambda m: 'μg/mL', 'per_unit_ug_mL_rc')
    _apply(re.compile(r'[mM][lL]\s*�\s*1(?!\d)'),
           lambda m: 'mL^-1', 'per_unit_mL_rc')

    # 6. Greek letters — only high-confidence, named biological contexts
    _apply(re.compile(r'TNF-�'),     lambda m: 'TNF-α',   'greek_TNF_alpha')
    _apply(re.compile(r'NF-�B'),     lambda m: 'NF-κB',   'greek_NF_kappaB')
    _apply(re.compile(r'TGF-�'),     lambda m: 'TGF-β',   'greek_TGF_beta')
    _apply(re.compile(r'�-actin'),   lambda m: 'β-actin', 'greek_beta_actin')

    # 7. Microscope magnification  (20×/0.30 objective, 40× objective)
    _apply(re.compile(r'(\d+)�/(\d+\.\d+)\s*objective', re.IGNORECASE),
           lambda m: m.group(1) + '×/' + m.group(2) + ' objective',
           'magnification_with_NA')
    _apply(re.compile(r'(\d+)�\s*objective', re.IGNORECASE),
           lambda m: m.group(1) + '× objective', 'magnification')
    _apply(re.compile(r'(\d+)�\s*(?=(?:oil|dry|immersion|magnification)\b)', re.IGNORECASE),
           lambda m: m.group(1) + '× ', 'magnification_context')

    # 8. Isotope/radiolabel bracket notation
    _apply(re.compile(r'\[68\]Ga'),      lambda m: '^68Ga',  'isotope_68Ga')
    _apply(re.compile(r'\[18\]F'),       lambda m: '^18F',   'isotope_18F')
    _apply(re.compile(r'\[\[35\]S\]'),   lambda m: '[35S]',  'isotope_35S_double')
    _apply(re.compile(r'\[35\]S\b'),     lambda m: '35S',    'isotope_35S')
    _apply(re.compile(r'\bm\[7\]GTP\b'), lambda m: 'm7GTP',  'isotope_m7GTP')

    # ── AMBIGUOUS WARNINGS (no auto-fix) ─────────────────────────────────────
    # Run specific named patterns first so their spans are recorded,
    # then catch all remaining � as generic "ambiguous_symbol".

    # P values: P ? 0.05  (could be <, ≤, or =)
    _warn(re.compile(r'\bP\s*�\s*[0-9.]+'),
          'ambiguous_p_value',
          ['P < (value)', 'P ≤ (value)', 'P = (value)'])

    # Fold / competition / cold  (e.g. 500× cold peptide, 100-fold excess)
    _warn(re.compile(r'\d+\s*�\s*(?:fold|cold|competition|competitor|excess)', re.IGNORECASE),
          'ambiguous_fold_or_competition',
          ['N-fold excess', 'N× (fold)', 'N+ (addition)'])

    # Time unit followed by corrupted symbol: "60 min?"
    _warn(re.compile(r'\d+\s*(?:min|h|hr|sec|s)\s*�(?!\s*\d)'),
          'ambiguous_time_suffix',
          ['check PDF — symbol after time unit is unclear'])

    # IFN-α/β/γ: three common isoforms, not safe to assume
    _warn(re.compile(r'\bIFN-�'),
          'ambiguous_greek_IFN',
          ['IFN-α', 'IFN-β', 'IFN-γ'])

    # α/β-tubulin: cannot distinguish without context
    _warn(re.compile(r'�-tubulin', re.IGNORECASE),
          'ambiguous_greek_tubulin',
          ['α-tubulin', 'β-tubulin'])

    # Gene knockout broken notation: Gene / or Gene / /
    _warn(re.compile(r'\b[A-Za-z][A-Za-z0-9]{1,12}\s*/\s*(?:/|�)\b'),
          'possible_knockout_notation',
          ['Gene−/−', 'Gene+/−'])

    # Catch any remaining � not already covered
    for m in re.finditer('�', text):
        if m.start() not in warned_spans:
            warnings_out.append({
                "fragment": m.group(0),
                "issue_type": "ambiguous_symbol",
                "candidate_corrections": [],
                "manual_check_needed": True,
                "context": _context(text, m.start()),
            })

    return text, fixes, warnings_out


# ---------------------------------------------------------------------------
# Knockout / null allele notation detection (text-based, no � required)
# ---------------------------------------------------------------------------

_KO_PATTERNS = [
    re.compile(r"\b[A-Za-z][A-Za-z0-9]{1,12}\s*[−\-]/[−\-]\b"),
    re.compile(r"\b[A-Za-z][A-Za-z0-9]{1,12}\s+/\s+/\b"),
    re.compile(
        r"\b[A-Za-z][A-Za-z0-9]{1,12}[-\s](?:null|deficient|knockout)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:knockout|deletion)\s+of\s+[A-Za-z][A-Za-z0-9]{1,12}\b",
        re.IGNORECASE,
    ),
]


def _find_ko_examples(text: str) -> list[str]:
    seen: set[str] = set()
    results: list[str] = []
    for pat in _KO_PATTERNS:
        for m in pat.finditer(text):
            s = m.group(0).strip()
            if s not in seen:
                seen.add(s)
                results.append(s)
            if len(results) >= 20:
                return results
    return results


# ---------------------------------------------------------------------------
# Low-confidence section detection
# ---------------------------------------------------------------------------

_HIGH_ARTIFACT_RE = re.compile(r"\[[^\]]{0,20}\]|�")


def _low_confidence_sections(text: str) -> list[str]:
    flagged = []
    abstract_region = text[:2000]
    short_lines = [
        ln for ln in abstract_region.splitlines()
        if ln.strip() and len(ln.strip()) < 20
    ]
    if len(short_lines) > 12:
        flagged.append(
            "abstract_or_intro: many short broken lines — possible column reading-order error"
        )
    for i in range(0, len(text), 1000):
        window = text[i : i + 1000]
        if len(_HIGH_ARTIFACT_RE.findall(window)) > 15:
            flagged.append(f"text_offset_{i}: high artifact density in this region")
    pic_count = len(re.findall(r"!\[.*?\]\(.*?\)|<!-- image -->|<!-- figure -->", text, re.IGNORECASE))
    if pic_count > 5:
        flagged.append(
            f"figure_heavy: {pic_count} figure/image markers — values present only in figures are not available"
        )
    return flagged


# ---------------------------------------------------------------------------
# Main clean function
# ---------------------------------------------------------------------------

def clean_markdown(raw_md: str) -> tuple[str, dict]:
    """Return (clean_md, qc_partial).

    Applies conservative cleaning:
      1. Remove noise (CC licenses, copyright lines, download footers)
      2. Normalise bracket-encoded artefacts (10[6], mL[−][1], etc.)
      3. Normalise replacement-char artefacts with context-aware rules
      4. Detect KO notation and low-confidence sections

    Does not rewrite scientific content.
    """
    text = raw_md
    replacements = 0
    artifact_count = 0

    picture_omitted_count = len(
        re.findall(r"!\[.*?\]\(.*?\)|<!-- image -->|<!-- figure -->", text, re.IGNORECASE)
    )

    # --- CC license blocks → short marker ---
    new_text, n = _CC_LICENSE_RE.subn(_CC_MARKER, text)
    replacements += n
    text = new_text

    # --- Line-level noise removal ---
    for pat in _NOISE_LINE_PATTERNS:
        new_text, n = pat.subn("", text)
        replacements += n
        text = new_text

    # --- Bracket-notation artefact normalisation (silent, aggregate count) ---
    for pat, repl in _ARTIFACT_SUBS:
        new_text, n = pat.subn(repl, text)
        artifact_count += n
        replacements += n
        text = new_text

    # --- Replacement-char (U+FFFD) context-aware normalisation (detailed) ---
    text, sym_fixes, sym_warnings = normalize_scientific_symbols(text)

    # --- KO notation detection (detect only, no rewrite) ---
    ko_examples = _find_ko_examples(text)

    # --- Low-confidence section detection (assessed on raw text) ---
    low_conf_sections = _low_confidence_sections(raw_md)

    # --- Collapse 3+ blank lines → 2 ---
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    symbol_unit_qc = {
        "auto_fixes_count": len(sym_fixes),
        "warnings_count": len(sym_warnings),
        "auto_fixes": sym_fixes,
        "warnings": sym_warnings,
    }

    qc_partial = {
        "replacements_made": replacements + len(sym_fixes),
        "artifact_count": artifact_count,
        "symbol_fixes_count": len(sym_fixes),
        "symbol_warnings_count": len(sym_warnings),
        "picture_omitted_count": picture_omitted_count,
        "possible_broken_knockout_notation": len(ko_examples) > 0,
        "knockout_notation_examples": ko_examples[:5],
        "suspected_low_confidence_sections": low_conf_sections,
        "symbol_unit_qc": symbol_unit_qc,
        "manual_check_recommended": (
            len(ko_examples) > 0
            or artifact_count > 20
            or len(sym_warnings) > 0
            or len(low_conf_sections) > 2
            or picture_omitted_count > 3
        ),
    }

    return text, qc_partial


def main() -> None:
    p = argparse.ArgumentParser(
        description="Clean raw PDF markdown for AI extraction."
    )
    p.add_argument("raw_md", help="Input raw markdown file")
    p.add_argument("-o", "--output", required=True, help="Output clean markdown file")
    p.add_argument("--qc", help="Write partial QC JSON to this path")
    args = p.parse_args()

    raw = Path(args.raw_md).read_text(encoding="utf-8", errors="replace")
    clean, qc = clean_markdown(raw)

    Path(args.output).write_text(clean, encoding="utf-8")
    print(f"Wrote {args.output}")

    if args.qc:
        Path(args.qc).write_text(
            json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Wrote {args.qc}")


if __name__ == "__main__":
    main()
