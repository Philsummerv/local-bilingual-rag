"""End-to-end guardrailed bilingual Property Management Ops Copilot."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import Settings
from src.generation.guardrails import (
    build_abstention_message,
    should_pre_abstain,
    verify_and_expand_citations,
)
from src.generation.prompts import (
    build_autodrafter_messages,
    build_qa_messages,
    detect_language,
)
from src.ollama_client import OllamaClient
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalResponse, RetrievedChunk


@dataclass
class CopilotResponse:
    """Complete copilot output with citations, guardrail status, and latency/speed telemetry."""

    query: str
    mode: str                         # "qa" | "autodraft"
    language: str                     # "en" | "es" | "bilingual"
    answer: str
    abstained: bool
    abstention_reason: str
    needs_human_review: bool
    retrieved: list[RetrievedChunk]
    cited_indices: list[int]
    cited_labels: list[str]
    invalid_tags: list[str]
    valid_citation_ratio: float
    retrieval_confidence: float
    max_dense_score: float
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    prompt_tokens: int
    eval_tokens: int
    tokens_per_sec: float
    llm_model: str
    embed_model: str


class PropertyOpsCopilot:
    """Orchestrates Hybrid Retrieval -> Guardrail Gate -> Local LLM -> Citation Verification."""

    def __init__(
        self,
        retriever: HybridRetriever,
        ollama: OllamaClient,
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.ollama = ollama
        self.settings = settings

    def answer_question(
        self,
        question: str,
        language: str = "auto",
        retrieval_mode: str = "hybrid",
        llm_model: str | None = None,
        top_k: int | None = None,
    ) -> CopilotResponse:
        """Run guardrailed bilingual Q&A with exact document/page/clause citations."""
        target_lang = detect_language(question) if language == "auto" else language
        model = llm_model or self.settings.llm_model
        embed_model = self.retriever.store.manifest.get("embed_model") or self.settings.embed_model

        retrieval: RetrievalResponse = self.retriever.retrieve(
            question,
            top_k=top_k or self.settings.top_k_final,
            mode=retrieval_mode,
        )

        # Layer 1: Pre-generation confidence gate
        pre_abstain, reason = should_pre_abstain(retrieval, self.settings)
        if pre_abstain:
            return CopilotResponse(
                query=question,
                mode="qa",
                language=target_lang,
                answer=build_abstention_message(target_lang, mode="qa"),
                abstained=True,
                abstention_reason=reason,
                needs_human_review=True,
                retrieved=retrieval.results,
                cited_indices=[],
                cited_labels=[],
                invalid_tags=[],
                valid_citation_ratio=1.0,
                retrieval_confidence=retrieval.confidence,
                max_dense_score=retrieval.max_dense_score,
                retrieval_ms=retrieval.latency_ms,
                generation_ms=0.0,
                total_ms=retrieval.latency_ms,
                prompt_tokens=0,
                eval_tokens=0,
                tokens_per_sec=0.0,
                llm_model=model,
                embed_model=embed_model,
            )

        # Layer 2: Grounded local LLM generation (use top 4 chunks for tighter focus & faster CPU prefill)
        llm_sources = retrieval.results[:4]
        messages = build_qa_messages(question, llm_sources, target_lang=target_lang)
        chat = self.ollama.chat(
            messages=messages,
            model=model,
            temperature=self.settings.llm_temperature,
            num_ctx=self.settings.llm_num_ctx,
            max_tokens=min(self.settings.llm_max_tokens, 420),
        )

        # Layer 3: Post-generation citation verification & abstention check
        check = verify_and_expand_citations(chat.content, llm_sources)
        abstained = check.abstained
        abstention_reason = "Model abstained (unsupported or restricted topic)." if abstained else ""
        answer_text = check.formatted_text
        needs_review = abstained or bool(check.invalid_tags)

        # If model answered without citing ANY valid source, flag for human review
        if not abstained and not check.cited_indices:
            needs_review = True
            if retrieval.confidence < 0.28:
                abstained = True
                abstention_reason = "Uncited answer under low confidence converted to safe abstention."
                answer_text = build_abstention_message(target_lang, mode="qa")

        return CopilotResponse(
            query=question,
            mode="qa",
            language=target_lang,
            answer=answer_text,
            abstained=abstained,
            abstention_reason=abstention_reason,
            needs_human_review=needs_review,
            retrieved=retrieval.results,
            cited_indices=check.cited_indices,
            cited_labels=check.cited_labels,
            invalid_tags=check.invalid_tags,
            valid_citation_ratio=check.valid_citation_ratio,
            retrieval_confidence=retrieval.confidence,
            max_dense_score=retrieval.max_dense_score,
            retrieval_ms=retrieval.latency_ms,
            generation_ms=chat.total_ms,
            total_ms=retrieval.latency_ms + chat.total_ms,
            prompt_tokens=chat.prompt_tokens,
            eval_tokens=chat.eval_tokens,
            tokens_per_sec=chat.tokens_per_sec,
            llm_model=model,
            embed_model=embed_model,
        )

    def draft_email_and_ticket(
        self,
        inquiry: str,
        resident_name: str = "Resident",
        unit_number: str = "Unit TBD",
        language: str = "auto",
        llm_model: str | None = None,
        top_k: int | None = None,
    ) -> CopilotResponse:
        """Auto-draft a resident email reply + internal ops ticket + human checklist."""
        target_lang = detect_language(inquiry) if language == "auto" else language
        model = llm_model or self.settings.llm_model
        embed_model = self.retriever.store.manifest.get("embed_model") or self.settings.embed_model

        retrieval = self.retriever.retrieve(inquiry, top_k=top_k or self.settings.top_k_final, mode="hybrid")

        pre_abstain, reason = should_pre_abstain(retrieval, self.settings)
        if pre_abstain:
            fallback_lang = "es" if target_lang == "es" else "en"
            return CopilotResponse(
                query=inquiry,
                mode="autodraft",
                language=target_lang,
                answer=build_abstention_message(fallback_lang, mode="autodraft"),
                abstained=True,
                abstention_reason=reason,
                needs_human_review=True,
                retrieved=retrieval.results,
                cited_indices=[],
                cited_labels=[],
                invalid_tags=[],
                valid_citation_ratio=1.0,
                retrieval_confidence=retrieval.confidence,
                max_dense_score=retrieval.max_dense_score,
                retrieval_ms=retrieval.latency_ms,
                generation_ms=0.0,
                total_ms=retrieval.latency_ms,
                prompt_tokens=0,
                eval_tokens=0,
                tokens_per_sec=0.0,
                llm_model=model,
                embed_model=embed_model,
            )

        messages = build_autodrafter_messages(
            inquiry=inquiry,
            retrieved=retrieval.results,
            target_lang=target_lang,
            resident_name=resident_name,
            unit_number=unit_number,
        )
        chat = self.ollama.chat(
            messages=messages,
            model=model,
            temperature=self.settings.llm_temperature,
            num_ctx=self.settings.llm_num_ctx,
            max_tokens=max(self.settings.llm_max_tokens, 850),
        )
        check = verify_and_expand_citations(chat.content, retrieval.results)
        needs_review = True  # Auto-drafted resident emails always include human approval step

        return CopilotResponse(
            query=inquiry,
            mode="autodraft",
            language=target_lang,
            answer=check.formatted_text,
            abstained=check.abstained,
            abstention_reason="Model recommended LCAM escalation." if check.abstained else "",
            needs_human_review=needs_review,
            retrieved=retrieval.results,
            cited_indices=check.cited_indices,
            cited_labels=check.cited_labels,
            invalid_tags=check.invalid_tags,
            valid_citation_ratio=check.valid_citation_ratio,
            retrieval_confidence=retrieval.confidence,
            max_dense_score=retrieval.max_dense_score,
            retrieval_ms=retrieval.latency_ms,
            generation_ms=chat.total_ms,
            total_ms=retrieval.latency_ms + chat.total_ms,
            prompt_tokens=chat.prompt_tokens,
            eval_tokens=chat.eval_tokens,
            tokens_per_sec=chat.tokens_per_sec,
            llm_model=model,
            embed_model=embed_model,
        )
