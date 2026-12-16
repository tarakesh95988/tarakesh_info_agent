"""A minimal vector store built from scratch: SQLite for persistence, numpy for cosine-similarity search.

Good for thousands of chunks. Production systems swap this for FAISS, pgvector, Chroma and so on,
but the idea is identical: store (text, embedding), then return the nearest embeddings to a query.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Hit:
    id: int
    text: str
    metadata: dict
    score: float


class VectorStore:
    def __init__(self, path: Path | str = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Streamlit runs scripts in worker threads, so allow cross-thread use and serialize access.
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute("""CREATE TABLE IF NOT EXISTS vectors (
            id INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT NOT NULL,
            text TEXT NOT NULL, metadata TEXT NOT NULL, embedding BLOB NOT NULL)""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_collection ON vectors(collection)")
        self.conn.commit()

    def add(self, collection: str, texts: list[str], embeddings: list[list[float]], metadatas: list[dict] | None = None) -> None:
        metadatas = metadatas or [{} for _ in texts]
        rows = [(collection, t, json.dumps(m), np.asarray(e, dtype=np.float32).tobytes())
                for t, e, m in zip(texts, embeddings, metadatas)]
        with self.lock:
            self.conn.executemany("INSERT INTO vectors (collection, text, metadata, embedding) VALUES (?,?,?,?)", rows)
            self.conn.commit()

    def search(self, collection: str, query_embedding: list[float], k: int = 4, min_score: float = 0.0) -> list[Hit]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, text, metadata, embedding FROM vectors WHERE collection=?", (collection,)).fetchall()
        if not rows:
            return []
        matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        q = np.asarray(query_embedding, dtype=np.float32)
        # cosine similarity = dot product of L2-normalized vectors
        sims = (matrix @ q) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-10)
        order = np.argsort(-sims)[:k]
        return [Hit(rows[i][0], rows[i][1], json.loads(rows[i][2]), float(sims[i])) for i in order if sims[i] >= min_score]

    def all(self, collection: str) -> list[Hit]:
        with self.lock:
            rows = self.conn.execute("SELECT id, text, metadata FROM vectors WHERE collection=? ORDER BY id", (collection,)).fetchall()
        return [Hit(r[0], r[1], json.loads(r[2]), 1.0) for r in rows]

    def delete(self, collection: str, where_source: str | None = None, ids: list[int] | None = None) -> int:
        with self.lock:
            if ids:
                cur = self.conn.execute(f"DELETE FROM vectors WHERE collection=? AND id IN ({','.join('?' * len(ids))})", (collection, *ids))
            elif where_source:
                cur = self.conn.execute("DELETE FROM vectors WHERE collection=? AND json_extract(metadata,'$.source')=?", (collection, where_source))
            else:
                cur = self.conn.execute("DELETE FROM vectors WHERE collection=?", (collection,))
            self.conn.commit()
            return cur.rowcount

    def sources(self, collection: str) -> dict[str, int]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT json_extract(metadata,'$.source'), COUNT(*) FROM vectors WHERE collection=? GROUP BY 1", (collection,)).fetchall()
        return {r[0]: r[1] for r in rows if r[0]}
