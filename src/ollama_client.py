"""Thin synchronous HTTP client for local Ollama embeddings and chat generation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np


@dataclass
class ChatResult:
    """Structured output and telemetry from an Ollama /api/chat call."""

    content: str
    model: str
    prompt_tokens: int
    eval_tokens: int
    total_ms: float
    eval_ms: float
    tokens_per_sec: float


@dataclass
class EmbedResult:
    """Normalized float32 embeddings and latency from an Ollama /api/embed call."""

    vectors: np.ndarray  # shape: (N, D), L2-normalized float32
    model: str
    latency_ms: float


class OllamaError(RuntimeError):
    """Raised when the local Ollama server is unreachable or returns an error."""


class OllamaClient:
    """Client for local Ollama API (zero cloud dependencies, zero telemetry)."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health_check(self) -> tuple[bool, list[str], str]:
        """Check if Ollama is reachable and return installed model tags."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                return True, models, "OK"
        except Exception as exc:  # noqa: BLE001
            return False, [], str(exc)

    def embed(
        self,
        texts: list[str],
        model: str,
        batch_size: int = 16,
        is_query: bool = False,
    ) -> EmbedResult:
        """Compute L2-normalized embeddings via Ollama /api/embed."""
        if not texts:
            return EmbedResult(vectors=np.empty((0, 0), dtype=np.float32), model=model, latency_ms=0.0)

        # Snowflake Arctic Embed v2 benefits from its official query prefix for retrieval
        prepared = texts
        if is_query and "snowflake-arctic-embed" in model.lower():
            prefix = "Represent this sentence for searching relevant passages: "
            prepared = [f"{prefix}{t}" for t in texts]

        t0 = time.perf_counter()
        all_vecs: list[list[float]] = []

        try:
            with httpx.Client(timeout=self.timeout) as client:
                for start in range(0, len(prepared), batch_size):
                    batch = prepared[start : start + batch_size]
                    resp = client.post(
                        f"{self.base_url}/api/embed",
                        json={"model": model, "input": batch},
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    embeddings = payload.get("embeddings")
                    if not embeddings:
                        raise OllamaError(f"Ollama /api/embed returned no embeddings for model '{model}'.")
                    all_vecs.extend(embeddings)
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama embedding request failed ({model}): {exc}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        arr = arr / norms
        return EmbedResult(vectors=arr, model=model, latency_ms=elapsed_ms)

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        max_tokens: int = 650,
    ) -> ChatResult:
        """Run a non-streaming local chat completion via Ollama /api/chat."""
        t0 = time.perf_counter()
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": max_tokens,
            },
        }
        # Disable chain-of-thought latency overhead on Qwen3 models if used
        if model.lower().startswith("qwen3"):
            body["think"] = False

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=body)
                resp.raise_for_status()
                payload = resp.json()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama chat request failed ({model}): {exc}") from exc

        wall_ms = (time.perf_counter() - t0) * 1000.0
        content = (payload.get("message") or {}).get("content", "").strip()
        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        eval_tokens = int(payload.get("eval_count") or 0)
        eval_ns = float(payload.get("eval_duration") or 0.0)
        eval_ms = eval_ns / 1_000_000.0 if eval_ns > 0 else wall_ms
        tps = (eval_tokens / (eval_ms / 1000.0)) if eval_tokens > 0 and eval_ms > 0 else 0.0

        return ChatResult(
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            eval_tokens=eval_tokens,
            total_ms=wall_ms,
            eval_ms=eval_ms,
            tokens_per_sec=tps,
        )
