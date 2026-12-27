"""Retrieval, citation, abstention, latency, and cost-per-1k-queries metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_recall_at_k(retrieved_clauses: list[str], expected_clauses: list[str], k: int = 5) -> float:
    """Binary Recall@k: 1.0 if at least one expected clause appears in top-k retrieved chunks."""
    if not expected_clauses:
        return 0.0
    expected_norm = {c.strip().lower() for c in expected_clauses}
    top_k = [c.strip().lower() for c in retrieved_clauses[:k]]
    return 1.0 if any(c in expected_norm for c in top_k) else 0.0


def compute_mrr(retrieved_clauses: list[str], expected_clauses: list[str], k: int = 5) -> float:
    """Mean Reciprocal Rank at k based on first matching expected clause."""
    if not expected_clauses:
        return 0.0
    expected_norm = {c.strip().lower() for c in expected_clauses}
    for rank, clause in enumerate(retrieved_clauses[:k], start=1):
        if clause.strip().lower() in expected_norm:
            return 1.0 / rank
    return 0.0


def compute_fact_hit_rate(answer: str, expected_facts: list[str]) -> float:
    """Fraction of expected numeric/key factual anchors present in the generated answer."""
    if not expected_facts:
        return 1.0
    low = answer.lower().replace(",", "")
    hits = 0
    for fact in expected_facts:
        needle = fact.lower().replace(",", "")
        if needle in low:
            hits += 1
    return hits / len(expected_facts)


def estimate_local_cost_per_1k_queries(
    avg_total_ms: float,
    system_watts: float = 35.0,
    kwh_price_usd: float = 0.16,
    hardware_capex_usd: float = 0.0,
    monthly_query_volume: int = 3000,
    amortization_months: int = 36,
) -> dict[str, float]:
    """Compute realistic local cost per 1,000 queries (electricity + optional amortized mini-PC)."""
    hours_per_1k = (avg_total_ms / 1000.0) * 1000.0 / 3600.0
    kwh_per_1k = (system_watts / 1000.0) * hours_per_1k
    electricity_per_1k = kwh_per_1k * kwh_price_usd

    total_amortized_queries = max(monthly_query_volume * amortization_months, 1)
    hardware_per_1k = (hardware_capex_usd / total_amortized_queries) * 1000.0 if hardware_capex_usd > 0 else 0.0

    # Cloud reference benchmarks (assuming ~2,200 prompt tokens + ~220 output tokens per RAG query)
    # Frontier cloud API estimate (~$3/M in, $15/M out -> ~$0.0099/query -> ~$9.90/1k queries)
    # Mid-tier cloud API estimate (~$0.50/M in, $1.50/M out -> ~$0.00143/query -> ~$1.43/1k queries)
    return {
        "electricity_usd_per_1k": round(electricity_per_1k, 4),
        "hardware_amortized_usd_per_1k": round(hardware_per_1k, 4),
        "total_local_usd_per_1k": round(electricity_per_1k + hardware_per_1k, 4),
        "cloud_mid_api_usd_per_1k": 1.43,
        "cloud_frontier_api_usd_per_1k": 9.90,
        "cloud_frontier_hike_40pct_usd_per_1k": round(9.90 * 1.40, 2),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def summarize_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-question records into headline portfolio metrics."""
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    recall_at_5 = float(np.mean([r["recall_at_5"] for r in answerable])) if answerable else 0.0
    mrr = float(np.mean([r["mrr"] for r in answerable])) if answerable else 0.0

    # Bilingual split
    en_ans = [r for r in answerable if r["language"] == "en"]
    es_ans = [r for r in answerable if r["language"] == "es"]
    en_recall_5 = float(np.mean([r["recall_at_5"] for r in en_ans])) if en_ans else 0.0
    es_recall_5 = float(np.mean([r["recall_at_5"] for r in es_ans])) if es_ans else 0.0

    # Citation accuracy on answered answerable questions:
    # A response counts as citation-accurate if it did not abstain, cited >=1 valid source,
    # had 0 fabricated tags, and at least one cited source matches an expected clause.
    answered_ok = [r for r in answerable if not r["abstained"]]
    citation_accuracy = (
        float(np.mean([1.0 if r["citation_accurate"] else 0.0 for r in answered_ok]))
        if answered_ok
        else 0.0
    )
    valid_citation_format_rate = (
        float(np.mean([r["valid_citation_ratio"] for r in answered_ok]))
        if answered_ok
        else 0.0
    )
    fact_hit_rate = (
        float(np.mean([r["fact_hit_rate"] for r in answered_ok]))
        if answered_ok
        else 0.0
    )

    true_abstention_rate = (
        float(np.mean([1.0 if r["abstained"] else 0.0 for r in unanswerable]))
        if unanswerable
        else 0.0
    )
    false_abstention_rate = (
        float(np.mean([1.0 if r["abstained"] else 0.0 for r in answerable]))
        if answerable
        else 0.0
    )

    ret_lat = [r["retrieval_ms"] for r in records]
    gen_lat = [r["generation_ms"] for r in records if r["generation_ms"] > 0]
    tot_lat = [r["total_ms"] for r in records]
    tps_vals = [r["tokens_per_sec"] for r in records if r["tokens_per_sec"] > 0]

    avg_total_ms = float(np.mean(tot_lat)) if tot_lat else 0.0
    cost_existing_pc = estimate_local_cost_per_1k_queries(avg_total_ms, hardware_capex_usd=0.0)
    cost_550_minipc = estimate_local_cost_per_1k_queries(avg_total_ms, hardware_capex_usd=550.0)

    def _r(val: float, digits: int = 4) -> float:
        return round(val, digits) if not math.isnan(val) else 0.0

    return {
        "total_questions": len(records),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "recall_at_5": _r(recall_at_5),
        "recall_at_5_en": _r(en_recall_5),
        "recall_at_5_es": _r(es_recall_5),
        "mrr": _r(mrr),
        "citation_accuracy": _r(citation_accuracy),
        "valid_citation_format_rate": _r(valid_citation_format_rate),
        "fact_hit_rate": _r(fact_hit_rate),
        "true_abstention_rate": _r(true_abstention_rate),
        "false_abstention_rate": _r(false_abstention_rate),
        "retrieval_latency_p50_ms": _r(percentile(ret_lat, 50), 1),
        "retrieval_latency_p95_ms": _r(percentile(ret_lat, 95), 1),
        "generation_latency_p50_ms": _r(percentile(gen_lat, 50), 1),
        "generation_latency_p95_ms": _r(percentile(gen_lat, 95), 1),
        "total_latency_p50_ms": _r(percentile(tot_lat, 50), 1),
        "total_latency_p95_ms": _r(percentile(tot_lat, 95), 1),
        "avg_tokens_per_sec": _r(float(np.mean(tps_vals)) if tps_vals else 0.0, 2),
        "cost_per_1k_existing_pc_usd": cost_existing_pc["total_local_usd_per_1k"],
        "cost_per_1k_550_minipc_usd": cost_550_minipc["total_local_usd_per_1k"],
        "cost_comparison": cost_existing_pc,
    }
