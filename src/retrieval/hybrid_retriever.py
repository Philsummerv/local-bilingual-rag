"""Hybrid Retriever combining multilingual dense embeddings + BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.config import Settings
from src.ingestion.chunker import Chunk
from src.ollama_client import OllamaClient
from src.retrieval.bm25_index import BM25Index
from src.retrieval.vector_store import LocalVectorStore


@dataclass
class RetrievedChunk:
    """A single retrieved chunk annotated with dense, lexical, and fused RRF scores."""

    chunk: Chunk
    rrf_score: float
    dense_score: float
    bm25_score: float
    dense_rank: int | None
    bm25_rank: int | None


@dataclass
class RetrievalResponse:
    """Complete retrieval result with latency and confidence telemetry."""

    query: str
    mode: str  # "hybrid" | "dense" | "bm25"
    results: list[RetrievedChunk]
    max_dense_score: float
    max_bm25_score: float
    confidence: float
    latency_ms: float


class HybridRetriever:
    """Supports dense-only, BM25-only, and weighted RRF hybrid retrieval."""

    def __init__(
        self,
        store: LocalVectorStore,
        ollama: OllamaClient,
        settings: Settings,
    ) -> None:
        self.store = store
        self.ollama = ollama
        self.settings = settings
        self.store.load()
        self.bm25 = BM25Index(self.store.chunks)

    def reload(self) -> None:
        """Reload store and rebuild in-memory BM25 index after new PDF ingestion."""
        self.store.load()
        self.bm25 = BM25Index(self.store.chunks)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: str = "hybrid",
    ) -> RetrievalResponse:
        """Retrieve top_k chunks using 'hybrid' (RRF), 'dense', or 'bm25' mode."""
        if mode not in {"hybrid", "dense", "bm25"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        t0 = time.perf_counter()
        final_k = top_k or self.settings.top_k_final
        chunks = self.store.chunks

        dense_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []

        if mode in {"hybrid", "dense"}:
            embed_model = self.store.manifest.get("embed_model") or self.settings.embed_model
            emb = self.ollama.embed([query], model=embed_model, is_query=True)
            dense_hits = self.store.search(emb.vectors[0], top_k=max(self.settings.top_k_dense, final_k))

        if mode in {"hybrid", "bm25"}:
            bm25_hits = self.bm25.search(query, top_k=max(self.settings.top_k_bm25, final_k))

        dense_map = {idx: (rank + 1, score) for rank, (idx, score) in enumerate(dense_hits)}
        bm25_map = {idx: (rank + 1, score) for rank, (idx, score) in enumerate(bm25_hits)}

        candidate_indices = set(dense_map.keys()) | set(bm25_map.keys())
        scored: list[RetrievedChunk] = []

        for idx in candidate_indices:
            d_rank, d_score = dense_map.get(idx, (None, 0.0))
            b_rank, b_score = bm25_map.get(idx, (None, 0.0))

            if mode == "dense":
                fused = d_score
            elif mode == "bm25":
                fused = b_score
            else:
                fused = 0.0
                if d_rank is not None:
                    fused += self.settings.dense_weight / (self.settings.rrf_k + d_rank)
                if b_rank is not None:
                    fused += self.settings.bm25_weight / (self.settings.rrf_k + b_rank)

            scored.append(
                RetrievedChunk(
                    chunk=chunks[idx],
                    rrf_score=fused,
                    dense_score=d_score,
                    bm25_score=b_score,
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                )
            )

        scored.sort(key=lambda r: (r.rrf_score, r.dense_score, r.bm25_score), reverse=True)
        top_results = scored[:final_k]

        max_dense = max((r.dense_score for r in top_results), default=0.0)
        max_bm25 = max((r.bm25_score for r in top_results), default=0.0)

        # Calibrated confidence [0, 1] combining dense cosine similarity + bounded lexical reinforcement
        bm25_norm = min(max_bm25 / 12.0, 1.0)
        if mode == "bm25":
            confidence = bm25_norm
        elif mode == "dense":
            confidence = max(0.0, min(1.0, max_dense))
        else:
            confidence = max(0.0, min(1.0, 0.80 * max_dense + 0.20 * bm25_norm))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResponse(
            query=query,
            mode=mode,
            results=top_results,
            max_dense_score=max_dense,
            max_bm25_score=max_bm25,
            confidence=confidence,
            latency_ms=elapsed_ms,
        )
