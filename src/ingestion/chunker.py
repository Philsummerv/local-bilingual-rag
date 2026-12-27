"""Clause- and page-aware chunker preserving section numbers (§) and table headers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.ingestion.pdf_parser import ParsedPage

# Matches headings like "§2.2 Service Animals...", "§F.1 Master Schedule...", "Section 3.1 ...", "Article IV ..."
CLAUSE_HEADING_RE = re.compile(
    r"^\s*((?:§\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)|(?:(?:Section|Article|Clause)\s+[A-Za-z0-9.\-]+))\s*[:\-–—]?\s*(.*)$",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    """A retrievable clause- or table-level chunk with exact citation metadata."""

    chunk_id: str
    doc_name: str
    doc_title: str
    page: int
    clause_id: str
    clause_title: str
    chunk_type: str  # "prose" | "table"
    text: str        # contextualized text used for embeddings + BM25
    raw_text: str    # clean body text/table displayed in citations

    @property
    def citation_label(self) -> str:
        return f"[{self.doc_title}, p. {self.page}, {self.clause_id}]"


def _split_sentences(text: str, max_chars: int = 1100, overlap_chars: int = 180) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: list[str] = []
    current = ""

    for sent in sentences:
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                parts.append(current)
                tail = current[-overlap_chars:].strip()
                current = f"{tail} {sent}".strip() if overlap_chars > 0 else sent
            else:
                # Single sentence longer than max_chars: hard slice cleanly
                for i in range(0, len(sent), max_chars - overlap_chars):
                    parts.append(sent[i : i + max_chars].strip())
                current = ""

    if current:
        parts.append(current)
    return parts


def _split_markdown_table(table_md: str, max_chars: int = 1400) -> list[str]:
    """Keep Markdown table headers attached when splitting large tables."""
    if len(table_md) <= max_chars:
        return [table_md]

    lines = [ln for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 3:
        return [table_md]

    header_block = lines[:2]
    data_rows = lines[2:]
    header_len = sum(len(h) + 1 for h in header_block)

    parts: list[str] = []
    curr_rows: list[str] = []
    curr_len = header_len

    for row in data_rows:
        if curr_rows and curr_len + len(row) + 1 > max_chars:
            parts.append("\n".join(header_block + curr_rows))
            curr_rows = [row]
            curr_len = header_len + len(row) + 1
        else:
            curr_rows.append(row)
            curr_len += len(row) + 1

    if curr_rows:
        parts.append("\n".join(header_block + curr_rows))
    return parts


def _is_clause_heading(text: str) -> tuple[str, str] | None:
    first_line = text.splitlines()[0].strip()
    if len(text) > 220 and "\n" not in text:
        return None
    m = CLAUSE_HEADING_RE.match(first_line)
    if not m:
        return None
    clause_id = re.sub(r"\s+", "", m.group(1))
    clause_title = m.group(2).strip()
    return clause_id, clause_title


def chunk_pages(
    pages: list[ParsedPage],
    max_prose_chars: int = 1100,
    overlap_chars: int = 180,
    max_table_chars: int = 1400,
) -> list[Chunk]:
    """Convert parsed PDF pages into clause- and page-aware chunks."""
    chunks: list[Chunk] = []
    if not pages:
        return chunks

    current_clause_id = "Overview"
    current_clause_title = pages[0].doc_title
    seq = 0

    for page in pages:
        prose_buffer: list[str] = []

        def flush_prose() -> None:
            nonlocal seq, prose_buffer
            if not prose_buffer:
                return
            combined = "\n".join(prose_buffer).strip()
            prose_buffer = []
            if len(combined) < 25:
                return
            for part in _split_sentences(combined, max_chars=max_prose_chars, overlap_chars=overlap_chars):
                header = f"{page.doc_title} | Page {page.page_number} | {current_clause_id} {current_clause_title}".strip()
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.doc_name}__p{page.page_number}__{current_clause_id}__{seq}",
                        doc_name=page.doc_name,
                        doc_title=page.doc_title,
                        page=page.page_number,
                        clause_id=current_clause_id,
                        clause_title=current_clause_title,
                        chunk_type="prose",
                        text=f"{header}\n{part}",
                        raw_text=part,
                    )
                )
                seq += 1

        for blk in page.blocks:
            if blk.kind == "prose":
                heading_match = _is_clause_heading(blk.text)
                if heading_match:
                    flush_prose()
                    current_clause_id, current_clause_title = heading_match
                    # If the heading block also contained body lines after a newline, keep them
                    rest_lines = blk.text.splitlines()[1:]
                    rest = "\n".join(rest_lines).strip()
                    if rest:
                        prose_buffer.append(rest)
                else:
                    # Skip top document title/subtitle banner before the first real clause
                    if current_clause_id == "Overview" and page.page_number == 1 and len(blk.text) < 160:
                        continue
                    prose_buffer.append(blk.text)
            elif blk.kind == "table":
                flush_prose()
                for part in _split_markdown_table(blk.text, max_chars=max_table_chars):
                    header = (
                        f"{page.doc_title} | Page {page.page_number} | {current_clause_id} {current_clause_title} [TABLE]"
                    ).strip()
                    chunks.append(
                        Chunk(
                            chunk_id=f"{page.doc_name}__p{page.page_number}__{current_clause_id}__tbl_{seq}",
                            doc_name=page.doc_name,
                            doc_title=page.doc_title,
                            page=page.page_number,
                            clause_id=current_clause_id,
                            clause_title=current_clause_title,
                            chunk_type="table",
                            text=f"{header}\n{part}",
                            raw_text=part,
                        )
                    )
                    seq += 1

        flush_prose()

    return chunks
