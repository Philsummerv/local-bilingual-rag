"""Benchmark runner for retrieval ablation (Dense vs BM25 vs Hybrid) and full E2E RAG eval."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Settings
from src.evaluation.metrics import (
    compute_fact_hit_rate,
    compute_mrr,
    compute_recall_at_k,
    percentile,
    summarize_eval_records,
)
from src.generation.copilot import PropertyOpsCopilot
from src.ollama_client import OllamaClient
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import LocalVectorStore


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    """Load JSONL golden Q&A benchmark items."""
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_retrieval_ablation(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Compare BM25-only vs. Dense-only vs. Hybrid RRF on Recall@5, MRR, EN/ES split, and latency."""
    answerable = [q for q in dataset if q["answerable"]]
    rows: list[dict[str, Any]] = []

    for mode in ("bm25", "dense", "hybrid"):
        recalls, mrrs, en_r, es_r, lats = [], [], [], [], []
        for item in answerable:
            res = retriever.retrieve(item["question"], top_k=top_k, mode=mode)
            clauses = [r.chunk.clause_id for r in res.results]
            r5 = compute_recall_at_k(clauses, item["expected_clauses"], k=top_k)
            rr = compute_mrr(clauses, item["expected_clauses"], k=top_k)
            recalls.append(r5)
            mrrs.append(rr)
            lats.append(res.latency_ms)
            if item["language"] == "en":
                en_r.append(r5)
            else:
                es_r.append(r5)

        rows.append(
            {
                "mode": mode,
                "recall_at_5": round(float(np.mean(recalls)), 4),
                "recall_at_5_en": round(float(np.mean(en_r)), 4) if en_r else 0.0,
                "recall_at_5_es": round(float(np.mean(es_r)), 4) if es_r else 0.0,
                "mrr": round(float(np.mean(mrrs)), 4),
                "latency_p50_ms": round(percentile(lats, 50), 1),
                "latency_p95_ms": round(percentile(lats, 95), 1),
            }
        )
    return rows


def run_full_benchmark(
    settings: Settings,
    llm_model: str | None = None,
    limit: int | None = None,
    save_results: bool = True,
) -> dict[str, Any]:
    """Execute retrieval ablation + full end-to-end bilingual RAG evaluation."""
    dataset = load_golden_dataset(settings.eval_data_path)
    if limit is not None:
        dataset = dataset[:limit]

    store = LocalVectorStore(settings.index_dir)
    ollama = OllamaClient(base_url=settings.ollama_base_url, timeout=settings.ollama_timeout_seconds)
    retriever = HybridRetriever(store, ollama, settings)
    copilot = PropertyOpsCopilot(retriever, ollama, settings)

    active_llm = llm_model or settings.llm_model
    active_embed = store.manifest.get("embed_model") or settings.embed_model

    print(f"[1/2] Running retrieval ablation (BM25 vs Dense vs Hybrid) on {len(dataset)} questions...")
    ablation = run_retrieval_ablation(retriever, dataset, top_k=settings.top_k_final)

    print(f"[2/2] Running end-to-end bilingual RAG benchmark with LLM='{active_llm}', Embed='{active_embed}'...")
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset, start=1):
        resp = copilot.answer_question(
            question=item["question"],
            language="auto",
            retrieval_mode="hybrid",
            llm_model=active_llm,
            top_k=settings.top_k_final,
        )
        retrieved_clauses = [r.chunk.clause_id for r in resp.retrieved]
        cited_clauses = [resp.retrieved[i - 1].chunk.clause_id for i in resp.cited_indices]

        r5 = compute_recall_at_k(retrieved_clauses, item["expected_clauses"], k=settings.top_k_final)
        rr = compute_mrr(retrieved_clauses, item["expected_clauses"], k=settings.top_k_final)
        fact_hit = compute_fact_hit_rate(resp.answer, item.get("expected_facts", []))

        expected_norm = {c.strip().lower() for c in item["expected_clauses"]}
        citation_accurate = (
            (not resp.abstained)
            and bool(cited_clauses)
            and (not resp.invalid_tags)
            and any(c.strip().lower() in expected_norm for c in cited_clauses)
        )

        rec = {
            "id": item["id"],
            "language": item["language"],
            "category": item["category"],
            "answerable": item["answerable"],
            "question": item["question"],
            "expected_clauses": item["expected_clauses"],
            "retrieved_clauses": retrieved_clauses,
            "cited_clauses": cited_clauses,
            "cited_labels": resp.cited_labels,
            "invalid_tags": resp.invalid_tags,
            "recall_at_5": r5,
            "mrr": rr,
            "citation_accurate": citation_accurate,
            "valid_citation_ratio": resp.valid_citation_ratio,
            "fact_hit_rate": fact_hit,
            "abstained": resp.abstained,
            "abstention_reason": resp.abstention_reason,
            "retrieval_confidence": round(resp.retrieval_confidence, 4),
            "max_dense_score": round(resp.max_dense_score, 4),
            "retrieval_ms": round(resp.retrieval_ms, 1),
            "generation_ms": round(resp.generation_ms, 1),
            "total_ms": round(resp.total_ms, 1),
            "tokens_per_sec": round(resp.tokens_per_sec, 2),
            "answer_preview": resp.answer[:320],
        }
        records.append(rec)
        status = "ABSTAIN" if resp.abstained else ("CITE_OK" if citation_accurate else "CITE_MISS")
        print(
            f"  ({idx:02d}/{len(dataset):02d}) {item['id']} [{item['language']}/{item['category']}] "
            f"R@5={r5:.0f} conf={resp.retrieval_confidence:.2f} {status} ({resp.total_ms:.0f} ms)",
            flush=True,
        )

    summary = summarize_eval_records(records)
    llm_profile = settings.get_model_profile(active_llm)
    embed_profile = settings.get_model_profile(active_embed)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llm_model": active_llm,
        "embed_model": active_embed,
        "llm_profile": llm_profile.__dict__,
        "embed_profile": embed_profile.__dict__,
        "summary": summary,
        "retrieval_ablation": ablation,
        "records": records,
    }

    if save_results:
        settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
        latest_json = settings.eval_results_dir / "latest_benchmark.json"
        latest_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        safe_tag = active_llm.replace(":", "_")
        dated_json = settings.eval_results_dir / f"benchmark_{safe_tag}.json"
        dated_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        df = pd.DataFrame(records)
        df.to_csv(settings.eval_results_dir / "latest_benchmark_records.csv", index=False)

    return report
