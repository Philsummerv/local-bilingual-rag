"""Lightweight local vector store backed by SQLite (metadata/text) + NumPy (cosine vectors)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.ingestion.chunker import Chunk


class LocalVectorStore:
    """Zero-C++-friction local dense store suitable for 100% air-gapped office PCs."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "chunks.db"
        self.vec_path = self.index_dir / "embeddings.npy"
        self.manifest_path = self.index_dir / "manifest.json"
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._manifest: dict[str, Any] = {}

    def exists(self) -> bool:
        return self.db_path.exists() and self.vec_path.exists() and self.manifest_path.exists()

    def save(self, chunks: list[Chunk], vectors: np.ndarray, embed_model: str) -> None:
        """Persist chunks, normalized vectors, and index manifest to disk."""
        if len(chunks) != int(vectors.shape[0]):
            raise ValueError(f"Chunk count ({len(chunks)}) does not match vector rows ({vectors.shape[0]}).")

        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE chunks (
                    row_idx INTEGER PRIMARY KEY,
                    chunk_id TEXT UNIQUE NOT NULL,
                    doc_name TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    clause_id TEXT NOT NULL,
                    clause_title TEXT NOT NULL,
                    chunk_type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    raw_text TEXT NOT NULL
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    row_idx, chunk_id, doc_name, doc_title, page,
                    clause_id, clause_title, chunk_type, text, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        idx,
                        c.chunk_id,
                        c.doc_name,
                        c.doc_title,
                        c.page,
                        c.clause_id,
                        c.clause_title,
                        c.chunk_type,
                        c.text,
                        c.raw_text,
                    )
                    for idx, c in enumerate(chunks)
                ],
            )
            conn.commit()

        vecs = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        vecs = vecs / norms
        np.save(self.vec_path, vecs)

        docs = sorted({c.doc_name for c in chunks})
        manifest = {
            "embed_model": embed_model,
            "num_chunks": len(chunks),
            "embedding_dim": int(vecs.shape[1]) if vecs.ndim == 2 else 0,
            "documents": docs,
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        self._chunks = list(chunks)
        self._vectors = vecs
        self._manifest = manifest

    def load(self) -> None:
        """Load chunks, vectors, and manifest into memory."""
        if not self.exists():
            raise FileNotFoundError(
                f"Vector index not found in {self.index_dir}. Run `python scripts/build_index.py` first."
            )

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_name, doc_title, page, clause_id,
                       clause_title, chunk_type, text, raw_text
                FROM chunks
                ORDER BY row_idx ASC
                """
            ).fetchall()

        self._chunks = [
            Chunk(
                chunk_id=r[0],
                doc_name=r[1],
                doc_title=r[2],
                page=int(r[3]),
                clause_id=r[4],
                clause_title=r[5],
                chunk_type=r[6],
                text=r[7],
                raw_text=r[8],
            )
            for r in rows
        ]
        self._vectors = np.load(self.vec_path).astype(np.float32)
        self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @property
    def chunks(self) -> list[Chunk]:
        if not self._chunks and self.exists():
            self.load()
        return self._chunks

    @property
    def manifest(self) -> dict[str, Any]:
        if not self._manifest and self.exists():
            self.load()
        return self._manifest

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        """Return [(chunk_row_idx, cosine_similarity)] sorted descending."""
        if self._vectors is None:
            self.load()
        assert self._vectors is not None
        if self._vectors.shape[0] == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        scores = self._vectors @ q
        k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx]
