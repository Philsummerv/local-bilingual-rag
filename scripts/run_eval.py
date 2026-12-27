"""CLI entrypoint to run the Data Science RAG evaluation benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.evaluation.runner import run_full_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Miami Condo/HOA Bilingual RAG Benchmark")
    parser.add_argument("--llm", type=str, default=None, help="Override Ollama LLM model tag")
    parser.add_argument("--limit", type=int, default=None, help="Run on first N questions for quick smoke test")
    args = parser.parse_args()

    settings = get_settings()
    report = run_full_benchmark(settings, llm_model=args.llm, limit=args.limit, save_results=True)
    s = report["summary"]

    print("\n================ BENCHMARK SUMMARY ================")
    print(f"LLM: {report['llm_model']} | Embedder: {report['embed_model']}")
    print(f"Recall@5 (All / EN / ES): {s['recall_at_5']:.1%} / {s['recall_at_5_en']:.1%} / {s['recall_at_5_es']:.1%}")
    print(f"MRR@5:                    {s['mrr']:.4f}")
    print(f"Citation Accuracy:        {s['citation_accuracy']:.1%} (Valid Format: {s['valid_citation_format_rate']:.1%})")
    print(f"Fact Anchor Hit Rate:     {s['fact_hit_rate']:.1%}")
    print(f"True Abstention Rate:     {s['true_abstention_rate']:.1%} (Unanswerables blocked)")
    print(f"False Abstention Rate:    {s['false_abstention_rate']:.1%} (Answerables missed)")
    print(f"Latency p50 / p95:        {s['total_latency_p50_ms']:.0f} ms / {s['total_latency_p95_ms']:.0f} ms")
    print(f"Avg Throughput:           {s['avg_tokens_per_sec']:.2f} tok/s")
    print(f"Est. Cost / 1k Queries:   ${s['cost_per_1k_existing_pc_usd']:.4f} (existing PC) | ${s['cost_per_1k_550_minipc_usd']:.4f} ($550 mini-PC)")
    print("\n--- Retrieval Ablation ---")
    for row in report["retrieval_ablation"]:
        print(
            f"  {row['mode']:6s} | R@5={row['recall_at_5']:.1%} (EN={row['recall_at_5_en']:.1%}, ES={row['recall_at_5_es']:.1%}) "
            f"| MRR={row['mrr']:.4f} | p50={row['latency_p50_ms']:.1f} ms"
        )


if __name__ == "__main__":
    main()
