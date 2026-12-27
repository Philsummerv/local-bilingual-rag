"""Unit tests for clause/page chunking, bilingual BM25, RRF fusion, and citation/abstention guardrails."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.evaluation.metrics import (
    compute_fact_hit_rate,
    compute_mrr,
    compute_recall_at_k,
    estimate_local_cost_per_1k_queries,
)
from src.generation.guardrails import should_pre_abstain, verify_and_expand_citations
from src.generation.prompts import detect_language
from src.ingestion.chunker import Chunk, chunk_pages
from src.ingestion.pdf_parser import ParsedBlock, ParsedPage, parse_pdf
from src.retrieval.bm25_index import BM25Index, tokenize_bilingual
from src.retrieval.hybrid_retriever import RetrievalResponse, RetrievedChunk
from src.retrieval.vector_store import LocalVectorStore


def test_bilingual_language_detection() -> None:
    assert detect_language("¿Cuánto cuesta la mudanza en el edificio?") == "es"
    assert detect_language("cuanto cuesta la cuota de mascota para mi perro") == "es"
    assert detect_language("What is the move-in fee for intra-building transfers?") == "en"
    assert detect_language("Can I list my condo on Airbnb?") == "en"


def test_clause_and_table_chunking_preserves_metadata() -> None:
    pages = [
        ParsedPage(
            doc_name="02_Fees.pdf",
            doc_title="Fees",
            page_number=1,
            blocks=[
                ParsedBlock(kind="prose", text="§F.1 Master Schedule of Fees", y0=50.0),
                ParsedBlock(kind="prose", text="All fees listed below apply to Bayshore Palms residents in 2026.", y0=80.0),
                ParsedBlock(
                    kind="table",
                    text="| Item | Amount |\n| --- | --- |\n| Move-In Fee | $350 |\n| Pet Fee | $125 |",
                    y0=120.0,
                ),
            ],
        )
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) == 2
    assert chunks[0].clause_id == "§F.1"
    assert chunks[0].page == 1
    assert chunks[0].chunk_type == "prose"
    assert chunks[1].clause_id == "§F.1"
    assert chunks[1].chunk_type == "table"
    assert "| Move-In Fee | $350 |" in chunks[1].raw_text


def test_bm25_accent_insensitive_and_currency_tokens() -> None:
    tokens = tokenize_bilingual("¿Cuánto cuesta la mudanza? $350 en §4.2")
    assert "350" in tokens
    assert "$350" in tokens
    assert "4.2" in tokens

    c1 = Chunk("c1", "d1.pdf", "Rules", 1, "§4.2", "Transfer", "prose", "Intra-building transfer exempt $350 move-in fee", "raw1")
    c2 = Chunk("c2", "d2.pdf", "Pool", 1, "§O.2", "Pool", "prose", "Pool opens 7:00 AM to 10:00 PM daily", "raw2")
    idx = BM25Index([c1, c2])
    hits = idx.search("exempt 350 move-in", top_k=2)
    assert hits and hits[0][0] == 0


def test_vector_store_save_load_search(tmp_path: Path) -> None:
    chunks = [
        Chunk("c1", "a.pdf", "Doc A", 1, "§1.1", "Noise", "prose", "Quiet hours", "Quiet hours"),
        Chunk("c2", "b.pdf", "Doc B", 2, "§2.2", "ESA", "prose", "ESA exempt", "ESA exempt"),
    ]
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    store = LocalVectorStore(tmp_path)
    store.save(chunks, vecs, embed_model="snowflake-arctic-embed2")

    reloaded = LocalVectorStore(tmp_path)
    reloaded.load()
    assert len(reloaded.chunks) == 2
    assert reloaded.manifest["embed_model"] == "snowflake-arctic-embed2"
    hits = reloaded.search(np.array([0.05, 0.99, 0.0], dtype=np.float32), top_k=1)
    assert hits[0][0] == 1
    assert hits[0][1] > 0.99


def test_citation_verification_and_expansion() -> None:
    c1 = Chunk("c1", "rules.pdf", "Bayshore Palms Condo Rules", 1, "§2.2", "ESA", "prose", "txt", "raw")
    retrieved = [RetrievedChunk(chunk=c1, rrf_score=0.02, dense_score=0.81, bm25_score=5.0, dense_rank=1, bm25_rank=1)]

    ok = verify_and_expand_citations("ESAs are exempt from the $125 fee [S1].", retrieved)
    assert not ok.abstained
    assert ok.cited_indices == [1]
    assert ok.invalid_tags == []
    assert ok.valid_citation_ratio == 1.0
    assert "[Bayshore Palms Condo Rules, p. 1, §2.2]" in ok.formatted_text

    fabricated = verify_and_expand_citations("Fee is $500 [S1] and also [S9].", retrieved)
    assert fabricated.cited_indices == [1]
    assert fabricated.invalid_tags == ["[S9]"]
    assert fabricated.valid_citation_ratio == pytest.approx(0.5)

    abstain = verify_and_expand_citations("ABSTAIN: Not covered in the 2026 building documents.", retrieved)
    assert abstain.abstained is True
    assert not abstain.formatted_text.lower().startswith("abstain:")


def test_pre_generation_abstention_gate() -> None:
    settings = Settings(min_dense_score=0.38, min_combined_confidence=0.35)
    c1 = Chunk("c1", "rules.pdf", "Rules", 1, "§1.1", "Noise", "prose", "txt", "raw")
    low_ret = RetrievalResponse(
        query="What is the Wi-Fi password?",
        mode="hybrid",
        results=[RetrievedChunk(c1, 0.01, 0.22, 0.0, 1, None)],
        max_dense_score=0.22,
        max_bm25_score=0.0,
        confidence=0.176,
        latency_ms=12.0,
    )
    should_block, reason = should_pre_abstain(low_ret, settings)
    assert should_block is True
    assert "Low retrieval similarity" in reason


def test_eval_metrics_helpers() -> None:
    assert compute_recall_at_k(["§1.1", "§2.2", "§3.1"], ["§2.2"], k=5) == 1.0
    assert compute_mrr(["§1.1", "§2.2", "§3.1"], ["§2.2"], k=5) == pytest.approx(0.5)
    assert compute_fact_hit_rate("The deposit is $500 and exempt from $350.", ["500", "350", "exempt"]) == 1.0
    costs = estimate_local_cost_per_1k_queries(avg_total_ms=8000.0, hardware_capex_usd=0.0)
    assert costs["total_local_usd_per_1k"] < 0.05


def test_generated_sample_pdfs_parse_cleanly() -> None:
    pdf_dir = PROJECT_ROOT / "data" / "raw_pdfs"
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        pytest.skip("Sample PDFs not yet generated.")
    total_chunks = 0
    total_tables = 0
    for pdf in pdfs:
        pages = parse_pdf(pdf)
        chunks = chunk_pages(pages)
        total_chunks += len(chunks)
        total_tables += sum(1 for c in chunks if c.chunk_type == "table")
    assert len(pdfs) >= 4
    assert total_chunks >= 20
    assert total_tables >= 4
