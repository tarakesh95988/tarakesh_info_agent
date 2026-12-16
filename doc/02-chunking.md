# 02 — Chunking for RAG: method and rationale

RAG (Retrieval-Augmented Generation) lets the agent answer from your documents. Documents are too long to put in a prompt whole, so they are split into **chunks**. Each chunk is embedded, and only the most relevant chunks are given to the LLM. How you split strongly affects answer quality.

Code: `chunk_text()` and `RAG` in [agent/rag.py](../agent/rag.py).

## The method: paragraph-aware, fixed-size character chunking with overlap

Settings ([config.py](../config.py), overridable through `.env`):

| Setting | Default | Meaning |
|---|---|---|
| `chunk_size` | **800 characters** (~200 tokens) | Target maximum size of a chunk |
| `chunk_overlap` | **150 characters** (~19%) | Text repeated from the end of the previous chunk |
| `rag_top_k` | **4** | Chunks retrieved per search |

### Algorithm
```
1. Normalize:  collapse 3+ newlines into a single blank line.
2. Split into paragraphs on blank lines ("\n\n").
3. Hard-split oversize paragraphs (> chunk_size):
      cut at the last ". " (sentence end) before chunk_size, if it falls in the second half;
      otherwise cut exactly at chunk_size.
4. Pack pieces greedily:
      keep appending paragraphs to the current chunk while it stays ≤ chunk_size;
      when the next paragraph would overflow, close the chunk and start a new one
      that begins with the last ~150 characters of the previous chunk
      (trimmed forward to a word boundary), followed by the new paragraph.
```

### Example
```
Paragraph A (300 chars)  ┐
Paragraph B (350 chars)  ┘→ Chunk 1 = A + B                      (650 chars)
Paragraph C (400 chars)   → Chunk 2 = …end of B (≈150) + C        (≈550 chars)
Paragraph D (900 chars)   → split at a sentence end → D1 (≈780), D2 (≈120)
                          → Chunk 3 = …end of C + D1,  Chunk 4 = …end of D1 + D2
```

### Ingestion pipeline
```
file ─► load_text()                  .pdf via pypdf (page text); .md/.txt/.py/.csv/.json read as UTF-8
     ─► chunk_text(800, 150)
     ─► embed in batches of 32       POST /api/embed (nomic-embed-text)
     ─► VectorStore.add("docs", …)   metadata = {"source": "<file name>", "chunk": <index>}
```
Re-ingesting a file first **deletes its old chunks** (matched by `source`), so updating a document never leaves stale or duplicate chunks.

### Retrieval
The agent calls the `search_documents(query)` tool. The query is embedded, the top 4 chunks with cosine similarity ≥ 0.3 are returned with their **source and chunk number**, and the system prompt asks the model to cite them.

---

## Why this method?

### 1. Paragraph boundaries keep ideas together
A paragraph usually holds one idea. Splitting at blank lines first, and cutting long paragraphs at sentence ends, means a chunk rarely starts or stops mid-sentence. Each chunk's embedding then represents one clear meaning, which makes retrieval more precise than slicing every *N* characters blindly.

### 2. Overlap protects facts that cross a boundary
If an answer spans the end of one chunk and the start of the next, a no-overlap split could leave neither chunk with the complete fact. The ~19% overlap (inside the commonly recommended 10–20% range) means the boundary text appears in both chunks. The cost is about 19% more storage and embedding work, which is negligible here.

### 3. Size is matched to a small local model
| Concern | How 800 characters (~200 tokens) addresses it |
|---|---|
| **Retrieval precision** | Smaller chunks give more focused embeddings. A 3,000-token chunk averages many topics into one vector and matches queries poorly. |
| **Enough context** | 200 tokens is a few paragraphs, enough to hold a complete policy, definition or procedure. |
| **Prompt budget** | top-4 × ~200 tokens ≈ **800 tokens** of retrieved text. Small local models (7B) start losing focus with very long contexts, and every token slows CPU inference. |
| **Embedding model limit** | `nomic-embed-text` handles up to 8,192 tokens, so chunks are far below the limit and never silently truncated. |

### 4. Characters instead of tokens: simple and dependency-free
Counting tokens precisely needs the model's tokenizer, which Ollama doesn't expose over its API. Characters are deterministic, fast and easy to reason about, and at roughly 4 characters per token they are a good enough proxy.

### 5. Deterministic and easy to debug
The same file always produces the same chunks, which makes retrieval problems reproducible and unit-testable (`test_chunking_overlap_and_size` in [tests/test_memory_rag.py](../tests/test_memory_rag.py)).

---

## Alternatives considered

| Method | How it works | Why it wasn't chosen (yet) |
|---|---|---|
| Fixed-size, no boundaries | Cut every N chars | Splits sentences mid-word and produces worse embeddings |
| Sentence-level chunks | One or a few sentences per chunk | Too little context per chunk; many near-duplicate hits |
| Token-based recursive splitter (LangChain-style) | Like ours, but in tokens with a separator hierarchy | Needs the tokenizer; our character version is the same idea without the dependency |
| **Semantic chunking** | Embed every sentence and split where meaning shifts | Many more embedding calls at ingest, which is slow on a local CPU; gains are modest for well-structured docs |
| Markdown/heading-aware | Split by `#` sections and attach heading paths as metadata | A strong next step for structured docs (see below) |
| Parent–child / small-to-big | Retrieve small chunks, return the larger parent section | More complex; worth it for long technical manuals |

## Limitations and possible improvements
- **Headings are not attached to chunks.** A chunk from "## Leave policy" doesn't know its section name. Prefixing each chunk with its heading path would improve retrieval for short queries.
- **PDF quality depends on `pypdf`.** Scanned PDFs (images) produce no text and would need OCR. Tables and multi-column layouts can come out scrambled.
- **No re-ranking.** The top-4 come straight from cosine similarity. A cross-encoder re-ranker, or asking the LLM to pick the best of the top 10, would improve precision.
- **Pure semantic search misses exact keywords** such as product codes and IDs. A hybrid search (BM25 keyword + embeddings) would fix this.
- **Tuning:** for long technical documents, try `chunk_size=1200, chunk_overlap=200`. For FAQ-style documents, try `500/80`. Measure the effect with a retrieval eval (see [03-evaluation.md](03-evaluation.md)).
