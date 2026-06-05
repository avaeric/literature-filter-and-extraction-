"""Convert a PDF to markdown using pymupdf4llm.

Usage:
    python pdf_to_markdown.py <pdf>                    # to stdout
    python pdf_to_markdown.py <pdf> -o out.md          # to file
    python pdf_to_markdown.py <pdf> --no-page-markers  # skip page markers

Best for prose-heavy documents. Multi-column academic papers and
dense layouts can produce reading-order mistakes — spot-check against
a rasterised page if layout matters. Tables are emitted as markdown
tables; for numeric work, use extract_tables.py instead.

NOTE: This script produces raw markdown only. Cleaning (noise removal,
      artifact normalisation) is handled separately by clean_markdown.py.
"""
import argparse
import sys

import pymupdf4llm


def to_markdown(pdf_path: str, page_markers: bool = True) -> str:
    """Convert PDF to a markdown string.

    Inserts <!-- page: N --> comments between pages when page_markers=True.
    page_number in metadata is 1-indexed.
    """
    chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)

    if not isinstance(chunks, list):
        # Older pymupdf4llm returned a plain string — fall back silently.
        # TODO: upgrade pymupdf4llm if page markers are required.
        return str(chunks)

    parts = []
    for chunk in chunks:
        if page_markers:
            page_num = chunk.get("metadata", {}).get("page_number")
            if page_num is not None:
                parts.append(f"\n<!-- page: {page_num} -->\n")
        parts.append(chunk.get("text", ""))
    return "".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("-o", "--output", help="Write to file instead of stdout")
    p.add_argument(
        "--no-page-markers",
        action="store_true",
        help="Omit <!-- page: N --> markers between pages",
    )
    args = p.parse_args()

    md = to_markdown(args.pdf, page_markers=not args.no_page_markers)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Wrote {args.output}")
    else:
        sys.stdout.buffer.write(md.encode("utf-8"))


if __name__ == "__main__":
    main()
