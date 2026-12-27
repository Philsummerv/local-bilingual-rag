"""Page- and table-aware PDF parser built on PyMuPDF (fitz)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class ParsedBlock:
    """Single ordered content block (prose paragraph or Markdown table) on a PDF page."""

    kind: str  # "prose" | "table"
    text: str
    y0: float


@dataclass
class ParsedPage:
    """Structured representation of a single parsed PDF page."""

    doc_name: str
    doc_title: str
    page_number: int
    blocks: list[ParsedBlock]


def _humanize_doc_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"^\d+_", "", stem)
    return stem.replace("_", " ")


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    max_cols = max(len(r) for r in cleaned)
    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned]
    header = normalized[0]
    sep = ["---"] * max_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _overlaps_any(bbox: tuple[float, float, float, float], table_bboxes: list[tuple[float, float, float, float]]) -> bool:
    x0, y0, x1, y1 = bbox
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    for tx0, ty0, tx1, ty1 in table_bboxes:
        ix0, iy0 = max(x0, tx0), max(y0, ty0)
        ix1, iy1 = min(x1, tx1), min(y1, ty1)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / area >= 0.45:
                return True
    return False


def parse_pdf(pdf_path: Path) -> list[ParsedPage]:
    """Parse a PDF into page-ordered prose and Markdown table blocks."""
    doc_name = pdf_path.name
    doc_title = _humanize_doc_title(doc_name)
    pages: list[ParsedPage] = []

    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            page_height = float(page.rect.height)
            blocks: list[ParsedBlock] = []
            table_bboxes: list[tuple[float, float, float, float]] = []

            # 1. Extract structured tables first so we preserve column alignment
            try:
                table_finder = page.find_tables()
                for tbl in table_finder.tables:
                    md = _table_to_markdown(tbl.extract())
                    if md:
                        bbox = tuple(float(v) for v in tbl.bbox)
                        table_bboxes.append(bbox)
                        blocks.append(ParsedBlock(kind="table", text=md, y0=bbox[1]))
            except Exception:  # noqa: BLE001
                table_bboxes = []

            # 2. Extract non-table text blocks in reading order, skipping running footers
            raw_blocks = page.get_text("blocks", sort=True)
            for b in raw_blocks:
                x0, y0, x1, y1, text, _block_no, block_type = b
                if block_type != 0:  # non-text
                    continue
                if y0 > page_height - 52.0:  # running footer / page number
                    continue
                if _overlaps_any((x0, y0, x1, y1), table_bboxes):
                    continue
                cleaned = re.sub(r"[ \t]+", " ", text).strip()
                cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
                if cleaned:
                    blocks.append(ParsedBlock(kind="prose", text=cleaned, y0=float(y0)))

            blocks.sort(key=lambda blk: blk.y0)
            pages.append(
                ParsedPage(
                    doc_name=doc_name,
                    doc_title=doc_title,
                    page_number=page_idx,
                    blocks=blocks,
                )
            )

    return pages
