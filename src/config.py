"""Configuration and model catalog for the local bilingual RAG system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class ModelProfile:
    """Metadata describing an open-weight model for compliance and hardware reporting."""

    tag: str
    kind: str  # "llm" | "embedding"
    developer: str
    origin: str
    license_name: str
    params: str
    disk_gb: float
    ram_gb: float
    min_pc_ram_gb: int
    notes: str


MODEL_CATALOG: dict[str, ModelProfile] = {
    "phi4-mini": ModelProfile(
        tag="phi4-mini",
        kind="llm",
        developer="Microsoft",
        origin="United States",
        license_name="MIT",
        params="3.8B (Q4_K_M)",
        disk_gb=2.5,
        ram_gb=3.8,
        min_pc_ram_gb=16,
        notes="Permissive MIT license, US-developed, strong structured RAG citation & abstention.",
    ),
    "gemma3:4b": ModelProfile(
        tag="gemma3:4b",
        kind="llm",
        developer="Google",
        origin="United States",
        license_name="Gemma Terms of Use",
        params="4B (Q4_K_M)",
        disk_gb=3.3,
        ram_gb=4.5,
        min_pc_ram_gb=16,
        notes="US-developed, trained across 140+ languages with strong Miami Spanish fluency.",
    ),
    "llama3.2:3b": ModelProfile(
        tag="llama3.2:3b",
        kind="llm",
        developer="Meta",
        origin="United States",
        license_name="Llama 3.2 Community",
        params="3.2B (Q4_K_M)",
        disk_gb=2.0,
        ram_gb=3.0,
        min_pc_ram_gb=8,
        notes="US-developed, official EN/ES support, fast CPU inference for 8 GB legacy office PCs.",
    ),
    "qwen3:4b": ModelProfile(
        tag="qwen3:4b",
        kind="llm",
        developer="Alibaba (Qwen)",
        origin="PRC",
        license_name="Apache 2.0",
        params="4B (Q4_K_M)",
        disk_gb=2.5,
        ram_gb=4.0,
        min_pc_ram_gb=16,
        notes="Optional technical benchmark model; non-US origin.",
    ),
    "snowflake-arctic-embed2": ModelProfile(
        tag="snowflake-arctic-embed2",
        kind="embedding",
        developer="Snowflake",
        origin="United States",
        license_name="Apache 2.0",
        params="568M",
        disk_gb=1.2,
        ram_gb=1.5,
        min_pc_ram_gb=16,
        notes="US-developed Apache 2.0 multilingual retrieval (70+ languages, strong EN<->ES).",
    ),
    "granite-embedding:278m": ModelProfile(
        tag="granite-embedding:278m",
        kind="embedding",
        developer="IBM",
        origin="United States",
        license_name="Apache 2.0",
        params="278M",
        disk_gb=0.56,
        ram_gb=0.8,
        min_pc_ram_gb=8,
        notes="US-developed Apache 2.0 ultra-light multilingual embedder for 8 GB office PCs.",
    ),
    "bge-m3": ModelProfile(
        tag="bge-m3",
        kind="embedding",
        developer="BAAI",
        origin="PRC",
        license_name="MIT",
        params="568M",
        disk_gb=1.2,
        ram_gb=1.5,
        min_pc_ram_gb=16,
        notes="Optional technical benchmark embedder; non-US origin.",
    ),
}


@dataclass
class Settings:
    """Runtime settings loaded from environment variables with sensible local defaults."""

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "phi4-mini")
    embed_model: str = os.getenv("EMBED_MODEL", "snowflake-arctic-embed2")

    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "4096"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "650"))
    ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180"))

    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "10"))
    top_k_bm25: int = int(os.getenv("TOP_K_BM25", "10"))
    top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    dense_weight: float = float(os.getenv("DENSE_WEIGHT", "0.65"))
    bm25_weight: float = float(os.getenv("BM25_WEIGHT", "0.35"))

    min_dense_score: float = float(os.getenv("MIN_DENSE_SCORE", "0.21"))
    min_combined_confidence: float = float(os.getenv("MIN_COMBINED_CONFIDENCE", "0.21"))

    raw_pdf_dir: Path = PROJECT_ROOT / os.getenv("RAW_PDF_DIR", "data/raw_pdfs")
    index_dir: Path = PROJECT_ROOT / os.getenv("INDEX_DIR", "data/index")
    eval_data_path: Path = PROJECT_ROOT / os.getenv("EVAL_DATA_PATH", "data/eval/golden_qa.jsonl")
    eval_results_dir: Path = PROJECT_ROOT / os.getenv("EVAL_RESULTS_DIR", "data/eval/results")

    def get_model_profile(self, tag: str) -> ModelProfile:
        base_tag = tag.split(":latest")[0]
        if base_tag in MODEL_CATALOG:
            return MODEL_CATALOG[base_tag]
        return ModelProfile(
            tag=tag,
            kind="unknown",
            developer="Custom / Local",
            origin="Local",
            license_name="Check Ollama Manifest",
            params="Custom",
            disk_gb=0.0,
            ram_gb=0.0,
            min_pc_ram_gb=16,
            notes="Custom user-selected Ollama model.",
        )


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment values."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "phi4-mini"),
        embed_model=os.getenv("EMBED_MODEL", "snowflake-arctic-embed2"),
        llm_num_ctx=int(os.getenv("LLM_NUM_CTX", "4096")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "650")),
        ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180")),
        top_k_dense=int(os.getenv("TOP_K_DENSE", "10")),
        top_k_bm25=int(os.getenv("TOP_K_BM25", "10")),
        top_k_final=int(os.getenv("TOP_K_FINAL", "5")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        dense_weight=float(os.getenv("DENSE_WEIGHT", "0.65")),
        bm25_weight=float(os.getenv("BM25_WEIGHT", "0.35")),
        min_dense_score=float(os.getenv("MIN_DENSE_SCORE", "0.21")),
        min_combined_confidence=float(os.getenv("MIN_COMBINED_CONFIDENCE", "0.21")),
        raw_pdf_dir=PROJECT_ROOT / os.getenv("RAW_PDF_DIR", "data/raw_pdfs"),
        index_dir=PROJECT_ROOT / os.getenv("INDEX_DIR", "data/index"),
        eval_data_path=PROJECT_ROOT / os.getenv("EVAL_DATA_PATH", "data/eval/golden_qa.jsonl"),
        eval_results_dir=PROJECT_ROOT / os.getenv("EVAL_RESULTS_DIR", "data/eval/results"),
    )
