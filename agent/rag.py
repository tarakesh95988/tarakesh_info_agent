"""Fundamental 6: Retrieval-Augmented Generation.

Pipeline:  load file -> split into overlapping chunks -> embed -> store
           query -> embed -> nearest chunks -> handed to the LLM as tool output, with sources

Grounding answers in retrieved text reduces hallucination and lets the agent
use private or recent knowledge the model was never trained on.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from config import settings

from .vectorstore import Hit, VectorStore

COLLECTION = "docs"
SUPPORTED = {".txt", ".md", ".pdf", ".py", ".csv", ".json"}


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        # Some PDF fonts extract dashes as U+FFFD and bullets as DEL; restore readable characters.
        return text.replace("�", "-").replace("\x7f", "-")
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split on paragraph boundaries where possible, then pack into ~size-char chunks with overlap.

    The overlap keeps sentences that cross a chunk boundary findable from both sides.
    """
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    pieces: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        while len(para) > size:  # hard-split paragraphs that are too long, ideally at a sentence end
            cut = para.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            pieces.append(para)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # start the overlap at a word boundary
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = f"{tail}\n\n{piece}" if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


class RAG:
    def __init__(self, store: VectorStore, embed: Callable[[list[str]], list[list[float]]]):
        self.store = store
        self.embed = embed

    def ingest_file(self, path: Path, source_name: str | None = None) -> int:
        source = source_name or path.name
        chunks = chunk_text(load_text(path), settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            return 0
        self.store.delete(COLLECTION, where_source=source)  # re-ingesting replaces the old version
        for i in range(0, len(chunks), 32):  # embed in batches
            batch = chunks[i:i + 32]
            self.store.add(COLLECTION, batch, self.embed(batch),
                           [{"source": source, "chunk": i + j} for j in range(len(batch))])
        return len(chunks)

    def ingest_dir(self, directory: Path) -> dict[str, int]:
        return {p.name: self.ingest_file(p) for p in sorted(directory.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED}

    def search(self, query: str, k: int | None = None, min_score: float = 0.3) -> list[Hit]:
        if not self.store.sources(COLLECTION):
            return []
        return self.store.search(COLLECTION, self.embed([query])[0], k=k or settings.rag_top_k, min_score=min_score)

    def sources(self) -> dict[str, int]:
        return self.store.sources(COLLECTION)

    def remove(self, source: str) -> int:
        return self.store.delete(COLLECTION, where_source=source)
