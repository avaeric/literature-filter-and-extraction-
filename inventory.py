"""Print a quick diagnostic of a PDF: page count, metadata, text sample, image count.

Usage:
    python inventory.py <pdf>
    python inventory.py <pdf> --json            # output JSON to stdout
    python inventory.py <pdf> --json -o inv.json

Tells you whether the PDF is text-extractable, scanned, has embedded images, etc.
Run this first before deciding which other tool to use.

Prefers poppler tools (pdfinfo, pdftotext, pdfimages) when installed.
Falls back to PyMuPDF (fitz) when poppler is not available.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str]) -> tuple[str, bool]:
    """Run cmd, return (stdout, success)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return r.stdout, r.returncode == 0
    except FileNotFoundError:
        return "", False


def _poppler_available() -> bool:
    _, ok = _run(["pdfinfo", "--version"])
    # pdfinfo prints to stderr on -v, so just check it launches
    try:
        subprocess.run(["pdfinfo", "--version"], capture_output=True)
        return True
    except FileNotFoundError:
        return False


def _parse_pdfinfo(raw: str) -> dict:
    result = {}
    for line in raw.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            result[key.strip()] = val.strip()
    return result


def _count_images_poppler(pdf: str) -> int:
    """Count embedded raster images via pdfimages."""
    out, ok = _run(["pdfimages", "-list", pdf])
    if not ok:
        return 0
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return max(0, len(lines) - 2)


# ---------------------------------------------------------------------------
# PyMuPDF fallback
# ---------------------------------------------------------------------------

def _inventory_via_pymupdf(pdf_path: str) -> dict:
    """Collect inventory data using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF — installed as part of pymupdf4llm

    doc = fitz.open(pdf_path)
    page_count = doc.page_count
    raw_meta = doc.metadata or {}

    # Normalise metadata keys to match pdfinfo style
    meta = {
        "Title":    raw_meta.get("title", ""),
        "Author":   raw_meta.get("author", ""),
        "Subject":  raw_meta.get("subject", ""),
        "Keywords": raw_meta.get("keywords", ""),
        "Creator":  raw_meta.get("creator", ""),
        "Producer": raw_meta.get("producer", ""),
        "Pages":    str(page_count),
        "source":   "PyMuPDF (poppler not available)",
    }

    # Text extractability: try first page
    has_text = False
    text_sample = ""
    if page_count > 0:
        sample = doc[0].get_text("text")
        lines = [ln for ln in sample.splitlines() if ln.strip()][:20]
        has_text = bool(lines)
        text_sample = "\n".join(lines)

    # Image count: iterate all pages
    image_count = 0
    for page in doc:
        image_count += len(page.get_images(full=False))

    doc.close()

    return {
        "page_count": page_count,
        "metadata": meta,
        "has_extractable_text": has_text,
        "text_sample": text_sample,
        "embedded_image_count": image_count,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_inventory(pdf_path: str) -> dict:
    """Return inventory data as a dict suitable for inventory.json."""
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    if not _poppler_available():
        return _inventory_via_pymupdf(pdf_path)

    pdfinfo_raw, _ = _run(["pdfinfo", pdf_path])
    metadata = _parse_pdfinfo(pdfinfo_raw)
    page_count = int(metadata.get("Pages", 0))

    sample_raw, _ = _run(["pdftotext", "-f", "1", "-l", "1", pdf_path, "-"])
    sample_lines = sample_raw.splitlines()[:20]
    has_text = any(ln.strip() for ln in sample_lines)
    text_sample = "\n".join(sample_lines) if has_text else ""

    image_count = _count_images_poppler(pdf_path)

    return {
        "page_count": page_count,
        "metadata": metadata,
        "has_extractable_text": has_text,
        "text_sample": text_sample,
        "embedded_image_count": image_count,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--json", action="store_true", help="Output as JSON instead of human-readable text")
    p.add_argument("-o", "--output", help="Write output to file")
    args = p.parse_args()

    if not Path(args.pdf).exists():
        sys.exit(f"File not found: {args.pdf}")

    if args.json:
        data = run_inventory(args.pdf)
        out = json.dumps(data, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(out, encoding="utf-8")
            print(f"Wrote {args.output}")
        else:
            print(out)
        return

    # Human-readable output
    use_poppler = _poppler_available()

    print("=" * 60, "\nPDF INFO\n", "=" * 60, sep="")
    if use_poppler:
        print(_run(["pdfinfo", args.pdf])[0])
    else:
        data = _inventory_via_pymupdf(args.pdf)
        for k, v in data["metadata"].items():
            print(f"{k}: {v}")

    print("=" * 60, "\nTEXT SAMPLE (first page, first 20 lines)\n", "=" * 60, sep="")
    data = run_inventory(args.pdf)
    if data["text_sample"]:
        print(data["text_sample"])
    else:
        print("(no extractable text — likely a scanned PDF)")

    print("\n", "=" * 60, "\nEMBEDDED IMAGES\n", "=" * 60, sep="")
    print(f"{data['embedded_image_count']} embedded raster images")
    if not use_poppler:
        print("(counted via PyMuPDF; vector graphics like charts are not included)")
    else:
        print("(note: vector graphics like matplotlib/Excel charts are not counted)")


if __name__ == "__main__":
    main()
