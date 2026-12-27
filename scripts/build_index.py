"""CLI script to ingest all PDFs in data/raw_pdfs/ and build the hybrid index."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings
from src.ingestion.chunker import Chunk, chunk_pages
from src.ingestion.pdf_parser import parse_pdf
from src.ollama_client import OllamaClient
from src.retrieval.vector_store import LocalVectorStore


def build_index_from_directory(
    pdf_dir: Path,
    index_dir: Path,
    settings: Settings,
    embed_model: str | None = None,
) -> dict:
    """Parse all PDFs in pdf_dir, chunk by clause/page, embed via Ollama, and save index."""
    model = embed_model or settings.embed_model
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}. Run generate_sample_pdfs.py first.")

    t0 = time.perf_counter()
    all_chunks: list[Chunk] = []
    doc_stats: list[dict] = []

    for pdf_path in pdf_files:
        pages = parse_pdf(pdf_path)
        chunks = chunk_pages(pages)
        all_chunks.extend(chunks)
        doc_stats.append(
            {
                "doc_name": pdf_path.name,
                "pages": len(pages),
                "chunks": len(chunks),
                "tables": sum(1 for c in chunks if c.chunk_type == "table"),
            }
        )

    client = OllamaClient(base_url=settings.ollama_base_url, timeout=settings.ollama_timeout_seconds)
    ok, _models, err = client.health_check()
    if not ok:
        raise RuntimeError(f"Ollama is not reachable at {settings.ollama_base_url}: {err}")

    emb_res = client.embed([c.text for c in all_chunks], model=model, batch_size=16, is_query=False)
    store = LocalVectorStore(index_dir)
    store.save(all_chunks, emb_res.vectors, embed_model=model)

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "embed_model": model,
        "num_pdfs": len(pdf_files),
        "num_chunks": len(all_chunks),
        "embedding_dim": int(emb_res.vectors.shape[1]),
        "embed_latency_ms": emb_res.latency_ms,
        "total_ms": total_ms,
        "docs": doc_stats,
    }


if __name__ == "__main__":
    cfg = get_settings()
    model_override = sys.argv[1] if len(sys.argv) > 1 else None
    summary = build_index_from_directory(cfg.raw_pdf_dir, cfg.index_dir, cfg, embed_model=model_override)
    print(
        f"Indexed {summary['num_pdfs']} PDFs -> {summary['num_chunks']} clause/table chunks "
        f"(dim={summary['embedding_dim']}, model={summary['embed_model']}) in {summary['total_ms']:.0f} ms:"
    )
    for d in summary["docs"]:
        print(f"  - {d['doc_name']}: {d['pages']} pages, {d['chunks']} chunks ({d['tables']} tables)")
