"""Fundamental 5: Long-term memory.

Facts about the user persist across sessions as embeddings. Each turn, the
agent recalls the most similar memories (semantic search) and injects them
into the system prompt. The LLM can also save and recall explicitly via tools.
"""
from __future__ import annotations

import time
from typing import Callable

from agent.vectorstore import Hit, VectorStore

COLLECTION = "memory"


class LongTermMemory:
    def __init__(self, store: VectorStore, embed: Callable[[list[str]], list[list[float]]]):
        self.store = store
        self.embed = embed

    def remember(self, fact: str) -> None:
        fact = fact.strip()
        if not fact:
            return
        vec = self.embed([fact])[0]
        # de-duplicate: skip near-identical facts
        if self.store.search(COLLECTION, vec, k=1, min_score=0.95):
            return
        self.store.add(COLLECTION, [fact], [vec], [{"created": time.strftime("%Y-%m-%d %H:%M")}])

    def recall(self, query: str, k: int = 3, min_score: float = 0.55) -> list[Hit]:
        if not self.store.all(COLLECTION):
            return []
        return self.store.search(COLLECTION, self.embed([query])[0], k=k, min_score=min_score)

    def all(self) -> list[Hit]:
        return self.store.all(COLLECTION)

    def forget(self, memory_id: int | None = None) -> None:
        self.store.delete(COLLECTION, ids=[memory_id] if memory_id is not None else None)
