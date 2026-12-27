"""Pre-generation retrieval gates, strict abstention checks, and citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import Settings
from src.retrieval.hybrid_retriever import RetrievalResponse, RetrievedChunk

SOURCE_TAG_RE = re.compile(r"\[S(\d+)\]")

ABSTENTION_MARKERS = (
    "abstain:",
    "cannot answer based on",
    "not covered in the provided",
    "not mentioned in the provided",
    "not found in the official",
    "do not contain information",
    "does not contain information",
    "no information in the provided",
    "no se encuentra en los documentos",
    "no está cubierto en los documentos",
    "no esta cubierto en los documentos",
    "no contienen información sobre",
    "no contienen informacion sobre",
    "no puedo responder con base en",
    "escalar al gerente",
)


@dataclass
class CitationCheck:
    """Result of validating [S#] citations and expanding them to exact document/page/clause labels."""

    formatted_text: str
    cited_indices: list[int]          # 1-based valid source indices cited
    invalid_tags: list[str]           # fabricated tags like [S9]
    cited_labels: list[str]           # human-readable "[Doc Title, p. X, §Y]"
    valid_citation_ratio: float       # 1.0 if all cited tags are valid, 0.0 if none cited/all invalid
    abstained: bool


def should_pre_abstain(retrieval: RetrievalResponse, settings: Settings) -> tuple[bool, str]:
    """Layer-1 guardrail: block generation when retrieval confidence is below safe thresholds."""
    if not retrieval.results:
        return True, "No document chunks retrieved."

    if retrieval.mode in {"hybrid", "dense"}:
        if retrieval.max_dense_score < settings.min_dense_score and retrieval.confidence < settings.min_combined_confidence:
            return (
                True,
                f"Low retrieval similarity (max_dense={retrieval.max_dense_score:.3f} < {settings.min_dense_score:.2f}, "
                f"confidence={retrieval.confidence:.3f}).",
            )
    elif retrieval.mode == "bm25":
        if retrieval.max_bm25_score < 1.5:
            return True, f"Low lexical match score (max_bm25={retrieval.max_bm25_score:.2f})."

    return False, ""


def build_abstention_message(target_lang: str, mode: str = "qa") -> str:
    """Return a polished bilingual abstention & escalation response."""
    if target_lang == "es":
        if mode == "autodraft":
            return (
                "### 1. Borrador de Respuesta al Residente (Escalamiento)\n"
                "**Asunto:** Consulta recibida — Remisión a la Administración de Bayshore Palms\n\n"
                "Estimado(a) residente,\n\n"
                "Gracias por comunicarse con la oficina de administración. La información específica que solicita "
                "no se encuentra cubierta en los documentos oficiales vigentes de 2026 de Bayshore Palms ni en el "
                "contrato estándar, o requiere revisión directa de la gerencia. Hemos escalado su consulta a nuestro "
                "Gerente Licenciado de Asociación Comunitaria (LCAM), quien le responderá en un plazo máximo de 1 día hábil.\n\n"
                "Para emergencias 24/7 (fugas activas, fallas de aire acondicionado >82°F en verano o cerraduras rotas), "
                "comuníquese al **(305) 555-0199**. Para consultas administrativas, escriba a **manager@bayshorepalms.example**.\n\n"
                "### 2. Ticket Interno de Operaciones\n"
                "- **Categoría:** Escalation / Out-of-Scope Inquiry\n"
                "- **Prioridad:** High (LCAM Review)\n"
                "- **Escalamiento Requerido:** Sí — LCAM / Junta Directiva / Asesor Legal\n\n"
                "### 3. Lista de Verificación Humana\n"
                "- Confirmar si existe una resolución reciente de la Junta o información de cuenta privada no cargada en el índice.\n"
                "- Responder directamente desde el correo oficial del LCAM."
            )
        return (
            "No puedo responder esta consulta con certeza porque la información solicitada no aparece en los "
            "documentos oficiales de 2026 de Bayshore Palms / Atlantic Coast PM (o corresponde a un tema privado, "
            "legal o pendiente de aprobación de la Junta).\n\n"
            "**Siguiente paso recomendado:** Escale esta consulta al Gerente Licenciado de Asociación Comunitaria "
            "(LCAM) en **manager@bayshorepalms.example** (o llame al **(305) 555-0199** si es una emergencia 24/7)."
        )

    if mode == "autodraft":
        return (
            "### 1. Resident Email Draft (Escalation Holding Reply)\n"
            "**Subject:** Inquiry Received — Escalated to Bayshore Palms Property Management\n\n"
            "Dear Resident,\n\n"
            "Thank you for contacting Bayshore Palms & Atlantic Coast Property Management. Because your request "
            "involves information not explicitly covered in our official 2026 building rules/lease schedules — or "
            "requires account-specific or Board-level verification — we have escalated your message to our Licensed "
            "Community Association Manager (LCAM) for direct follow-up within 1 business day.\n\n"
            "For 24/7 property emergencies, please call **(305) 555-0199**. For follow-up, contact "
            "**manager@bayshorepalms.example**.\n\n"
            "### 2. Internal Operations Ticket\n"
            "- **Category:** Escalation / Out-of-Scope Inquiry\n"
            "- **Priority:** High (LCAM Review)\n"
            "- **Escalation Needed:** Yes — LCAM / Board / Association Counsel\n\n"
            "### 3. Human-Review Checklist (Before Sending)\n"
            "- Verify whether this requires private account ledger access, legal counsel, or an unratified Board decision.\n"
            "- Send final response directly from the LCAM inbox."
        )

    return (
        "I cannot answer this question based on the official 2026 Bayshore Palms & Atlantic Coast PM documents "
        "currently indexed (or it touches private account data, legal interpretation, or unratified Board matters).\n\n"
        "**Recommended next step:** Escalate to the Licensed Community Association Manager (LCAM) at "
        "**manager@bayshorepalms.example** (or call **(305) 555-0199** for 24/7 emergencies)."
    )


def verify_and_expand_citations(
    raw_output: str,
    retrieved: list[RetrievedChunk],
) -> CitationCheck:
    """Verify [S#] citations against retrieved chunks and expand them into [Doc, p. X, §Clause]."""
    text = raw_output.strip()
    lowered = text.lower()
    abstained = lowered.startswith("abstain:") or any(marker in lowered for marker in ABSTENTION_MARKERS)

    if lowered.startswith("abstain:"):
        text = text[len("abstain:") :].strip()

    max_idx = len(retrieved)
    valid_seen: list[int] = []
    invalid_tags: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if 1 <= num <= max_idx:
            if num not in valid_seen:
                valid_seen.append(num)
            return retrieved[num - 1].chunk.citation_label
        tag = match.group(0)
        if tag not in invalid_tags:
            invalid_tags.append(tag)
        return ""

    expanded = SOURCE_TAG_RE.sub(_replace, text)
    expanded = re.sub(r"[ \t]{2,}", " ", expanded).strip()

    total_tags = len(valid_seen) + len(invalid_tags)
    if total_tags > 0:
        valid_ratio = len(valid_seen) / total_tags
    else:
        valid_ratio = 1.0 if abstained else 0.0

    cited_labels = [retrieved[i - 1].chunk.citation_label for i in valid_seen]

    return CitationCheck(
        formatted_text=expanded,
        cited_indices=valid_seen,
        invalid_tags=invalid_tags,
        cited_labels=cited_labels,
        valid_citation_ratio=valid_ratio,
        abstained=abstained,
    )
