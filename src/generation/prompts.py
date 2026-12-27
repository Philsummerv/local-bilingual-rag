"""Bilingual (EN/ES) language detection and grounded RAG / Auto-Drafter prompts."""

from __future__ import annotations

import re

from src.retrieval.hybrid_retriever import RetrievedChunk

SPANISH_DIACRITIC_RE = re.compile(r"[¿¡áéíóúüñÁÉÍÓÚÜÑ]")
SPANISH_HINTS = {
    "hola", "buenos", "buenas", "dias", "tardes", "gracias", "por", "favor",
    "cuanto", "cuesta", "cual", "cuales", "como", "donde", "cuando", "quien",
    "puedo", "puede", "pueden", "permiten", "permite", "prohibido", "reglas",
    "mascota", "mascotas", "perro", "gato", "mudanza", "ascensor", "elevador",
    "alquiler", "renta", "inquilino", "propietario", "multa", "multas",
    "huracan", "tormenta", "persianas", "deposito", "estacionamiento", "parqueo",
    "piscina", "gimnasio", "ruido", "silencio", "cuota", "mantenimiento",
    "condominio", "edificio", "paquete", "paquetes", "reparacion", "emergencia",
    "contrato", "terminar", "militar", "aire", "acondicionado", "balcon", "parrilla",
    "tengo", "necesito", "queria", "saber", "cobran", "cobra", "tarifa", "tarifas",
    "excepcion", "exento", "servicio", "apoyo", "emocional",
}


def detect_language(text: str) -> str:
    """Detect whether a resident query is Spanish ('es') or English ('en')."""
    if SPANISH_DIACRITIC_RE.search(text):
        return "es"
    words = re.findall(r"[a-z]+", text.lower())
    es_hits = sum(1 for w in words if w in SPANISH_HINTS)
    if es_hits >= 2 or (len(words) <= 5 and es_hits >= 1):
        return "es"
    return "en"


def format_context_blocks(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with compact [S1]..[Sk] source IDs for reliable local citation."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(
            f"[S{idx}] Document: {c.doc_title} | Page: {c.page} | Clause: {c.clause_id} ({c.clause_title}) | Type: {c.chunk_type}\n"
            f"{c.raw_text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_qa_messages(
    question: str,
    retrieved: list[RetrievedChunk],
    target_lang: str,
) -> list[dict[str, str]]:
    """Build strict, citation-enforced bilingual Q&A messages for a local 3B-4B LLM."""
    lang_instruction = (
        "Write your answer in clear, polite Spanish."
        if target_lang == "es"
        else "Write your answer in clear, polite English."
    )

    system_prompt = (
        "You are a helpful, accurate Property Management Copilot for Bayshore Palms Condominium & "
        "Atlantic Coast Property Management (Miami, FL).\n"
        "Instructions:\n"
        "- Answer the user's question directly using the provided English Sources [S1]..[Sk].\n"
        "- Apply the policy rules, tables, thresholds, and exceptions logically to the user's specific situation "
        "(for example, if a rule prohibits stays under 180 days or bars fines without 14 days' notice and a hearing, "
        "answer 'No' and cite that rule and fine/process directly rather than abstaining; translate policy facts into Spanish when asked in Spanish).\n"
        "- Cite every factual statement with its source tag like [S1] or [S2].\n"
        "- Only write `ABSTAIN:` if the topic truly does not exist anywhere in the Sources (e.g., Wi-Fi passwords, boat slips, "
        "daycare, a specific unit's personal balance, unratified 2027 special assessment amounts, or legal advice). "
        "When abstaining, briefly direct the user to the LCAM at manager@bayshorepalms.example.\n"
        "- Keep answers concise (3-5 bullet points).\n"
        f"- {lang_instruction}"
    )

    context = format_context_blocks(retrieved)
    user_prompt = (
        f"SOURCES:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        f"Answer directly with [S#] citations ({'in Spanish' if target_lang == 'es' else 'in English'}), "
        "or start with `ABSTAIN:` only if the Sources do not cover this topic."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_autodrafter_messages(
    inquiry: str,
    retrieved: list[RetrievedChunk],
    target_lang: str,
    resident_name: str = "Resident",
    unit_number: str = "Unit TBD",
) -> list[dict[str, str]]:
    """Build Email/Ticket Auto-Drafter messages producing a resident reply + internal ops ticket."""
    if target_lang == "bilingual":
        lang_instruction = (
            "Write the Resident Email Reply in BOTH English and Spanish (English first, then '--- Versión en Español ---'). "
            "Write the Internal Ops Ticket in English."
        )
    elif target_lang == "es":
        lang_instruction = (
            "Write the Resident Email Reply in polite, natural Miami Spanish. "
            "Write the Internal Ops Ticket Summary in English (or bilingual labels) for property management staff."
        )
    else:
        lang_instruction = "Write both the Resident Email Reply and Internal Ops Ticket in clear, professional English."

    system_prompt = (
        "You are an Email & Maintenance/Compliance Ticket Auto-Drafter for Bayshore Palms Condominium & "
        "Atlantic Coast Property Management in Miami, FL.\n"
        "RULES:\n"
        "1. CROSS-LINGUAL GROUNDING: Sources [S1]..[Sk] are in English. Translate relevant rules, fees, forms, and exceptions "
        "into the requested output language and cite every factual claim with [S#].\n"
        "2. Never promise unauthorized fee waivers, legal interpretations, or unratified assessments.\n"
        "3. Only start your response with `ABSTAIN:` if NONE of the Sources answer the core question or the request solely asks for "
        "restricted legal advice / private account balances.\n"
        "4. Format your response with these exact Markdown headings:\n"
        "   ### 1. Resident Email Draft\n"
        "   **Subject:** ...\n"
        "   (Polite email body addressed to the resident, with exact [S#] citations and required forms/next steps)\n\n"
        "   ### 2. Internal Operations Ticket\n"
        "   - **Category:** (Leasing / Move-In / Pets & ESA / Fees & Billing / Maintenance / Compliance / Hurricane / Escalation)\n"
        "   - **Priority:** (Emergency / High / Routine)\n"
        "   - **Unit & Resident:** ...\n"
        "   - **Required Forms / Fees:** ...\n"
        "   - **Escalation Needed:** (Yes — LCAM/Board/Dispatch | No — Front Desk Ready)\n\n"
        "   ### 3. Human-Review Checklist (Before Sending)\n"
        "   - 2-3 short verification items for the property manager.\n"
        f"5. {lang_instruction}"
    )

    context = format_context_blocks(retrieved)
    user_prompt = (
        f"SOURCES:\n{context}\n\n"
        f"RESIDENT METADATA: Name={resident_name} | Unit={unit_number}\n"
        f"INCOMING RESIDENT MESSAGE:\n{inquiry}\n\n"
        "Generate the grounded Email Draft, Internal Ops Ticket, and Human-Review Checklist with [S#] citations."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
