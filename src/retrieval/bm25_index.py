"""Bilingual accent-insensitive BM25 lexical index for exact fees, clauses, and terms."""

from __future__ import annotations

import re
import unicodedata

from rank_bm25 import BM25Plus

from src.ingestion.chunker import Chunk

TOKEN_RE = re.compile(r"[a-z0-9§$]+(?:[.\-][a-z0-9]+)*")

# Lightweight EN + ES stopwords so lexical hits prioritize domain terms, numbers, and clauses
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
    "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los", "para", "por",
    "que", "se", "su", "sus", "un", "una", "unas", "unos", "y",
}


def tokenize_bilingual(text: str) -> list[str]:
    """Normalize Spanish/English accents and preserve dollar/section tokens."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()
    raw_tokens = TOKEN_RE.findall(ascii_text)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        # Also index bare numeric form for "$350" -> "350" and "§2.2" -> "2.2"
        stripped = tok.lstrip("$§")
        if stripped and stripped != tok and stripped not in STOPWORDS:
            tokens.append(stripped)
    return tokens


class BM25Index:
    """In-memory BM25Plus lexical retriever over clause/table chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize_bilingual(c.text) for c in chunks]
        self._bm25 = BM25Plus(self.tokenized_corpus) if self.tokenized_corpus else None

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return [(chunk_row_idx, bm25_score)] sorted descending for positive matches."""
        if self._bm25 is None:
            return []
        q_tokens = tokenize_bilingual(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(int(idx), float(score)) for idx, score in ranked[:top_k] if score > 0.0]
