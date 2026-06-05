"""Extract plain text from a PDF, preserving layout (good for multi-column docs).

Usage:
    python extract_text.py <pdf>                   # whole document to stdout
    python extract_text.py <pdf> -o out.txt        # to file
    python extract_text.py <pdf> -f 3 -l 5         # pages 3 to 5 only
    python extract_text.py <pdf> --no-page-markers # no page separator comments

Prefers pdftotext -layout (poppler). Falls back to PyMuPDF text extraction
when pdftotext is not installed.

pdftotext separates pages with form-feed characters (0x0c); this script
replaces them with <!-- page: N --> markers by default.

For positional/structured extraction, use pdfplumber directly instead.
"""
import argparse
import subprocess
import sys


# ---------------------------------------------------------------------------
# Tool check
# ---------------------------------------------------------------------------

def _pdftotext_available() -> bool:
    try:
        subprocess.run(["pdftotext", "-v"], capture_output=True)
        return True
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------------------
# PyMuPDF fallback
# ---------------------------------------------------------------------------

def _extract_via_pymupdf(
    pdf_path: str,
    first_page: int = None,
    last_page: int = None,
    page_markers: bool = True,
) -> tuple[str, str | None]:
    """Extract text using PyMuPDF when pdftotext is not available.

    Uses 'text' mode which preserves some layout.  Multi-column reading order
    may still be wrong — prefer pdftotext -layout when available.
    """
    import fitz

    doc = fitz.open(pdf_path)
    start = (first_page or 1) - 1          # 0-indexed
    end   = (last_page or doc.page_count)  # exclusive upper bound

    parts = []
    for i in range(start, end):
        page_text = doc[i].get_text("text")
        if page_markers:
            parts.append(f"\n<!-- page: {i + 1} -->\n")
        parts.append(page_text)
    doc.close()

    text = "".join(parts)
    warning = None
    stripped_len = len(text.strip())
    if stripped_len == 0:
        warning = "WARNING: No text extracted. PDF may be scanned or image-only."
    elif stripped_len < 200:
        warning = (
            f"WARNING: Very short text extracted ({stripped_len} chars). "
            "PDF may be partially scanned or mostly figures."
        )
    return text, warning


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text(
    pdf_path: str,
    first_page: int = None,
    last_page: int = None,
    page_markers: bool = True,
) -> tuple[str, str | None]:
    """Extract layout-preserved text from a PDF.

    Returns (text, warning_or_none).
    Falls back to PyMuPDF when pdftotext (poppler) is not installed.
    """
    if not _pdftotext_available():
        return _extract_via_pymupdf(pdf_path, first_page, last_page, page_markers)

    cmd = ["pdftotext", "-layout", "-enc", "UTF-8"]
    if first_page:
        cmd += ["-f", str(first_page)]
    if last_page:
        cmd += ["-l", str(last_page)]
    cmd += [pdf_path, "-"]

    result = subprocess.run(cmd, capture_output=True)

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        # pdftotext failed — try PyMuPDF before giving up
        text, warning = _extract_via_pymupdf(pdf_path, first_page, last_page, page_markers)
        if not warning:
            warning = f"pdftotext failed ({stderr.strip()}); used PyMuPDF fallback."
        return text, warning

    text = result.stdout.decode("utf-8", errors="replace")

    warning = None
    stripped_len = len(text.strip())
    if stripped_len == 0:
        warning = "WARNING: No text extracted. PDF may be scanned or image-only."
    elif stripped_len < 200:
        warning = (
            f"WARNING: Very short text extracted ({stripped_len} chars). "
            "PDF may be partially scanned or mostly figures."
        )

    if page_markers and text:
        pages = text.split("\f")
        start = first_page or 1
        parts = []
        for i, page_text in enumerate(pages):
            parts.append(f"\n<!-- page: {start + i} -->\n")
            parts.append(page_text)
        text = "".join(parts)

    return text, warning


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("-o", "--output", help="Write to file instead of stdout")
    p.add_argument("-f", "--first", type=int, help="First page (1-indexed)")
    p.add_argument("-l", "--last", type=int, help="Last page (1-indexed)")
    p.add_argument(
        "--no-page-markers",
        action="store_true",
        help="Omit <!-- page: N --> markers between pages",
    )
    args = p.parse_args()

    text, warning = extract_text(
        args.pdf,
        first_page=args.first,
        last_page=args.last,
        page_markers=not args.no_page_markers,
    )

    if warning:
        print(warning, file=sys.stderr)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Wrote {args.output}")
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
