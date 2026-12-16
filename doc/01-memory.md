# 01 — Memory: short-term and long-term

LLMs are **stateless**: the model remembers nothing between calls. Everything the agent "remembers" is text that the code puts back into the prompt on each call. Atlas uses two complementary memory systems.

| | Short-term memory | Long-term memory |
|---|---|---|
| Purpose | Keep the *current conversation* coherent | Remember *facts about the user* across sessions |
| Code | [agent/memory/short_term.py](../agent/memory/short_term.py) (`ConversationMemory`) | [agent/memory/long_term.py](../agent/memory/long_term.py) (`LongTermMemory`) |
| Storage | Python objects in RAM (Streamlit `session_state`) | SQLite file `data/agent.db`, as embeddings |
| Lifetime | Until browser refresh, **New chat**, or app restart | Permanent, until deleted in the UI |
| How it's retrieved | All of it, every turn, in order | Semantic search: top matches for the current message |
| Size control | Rolling LLM summary once over the token budget | Similarity threshold + top-k |

---

## 1. Short-term memory (conversation memory)

### What is stored
```python
class ConversationMemory:
    messages: list[dict]   # [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
    summary: str           # LLM-written summary of turns that were folded out of `messages`
    token_budget: int      # default 3000 (AGENT_SHORT_TERM_TOKEN_BUDGET)
    keep_recent: int       # 4: the newest messages are always kept verbatim
```

Only the **user's message** and the **agent's final answer** are kept for each turn. Tool calls, tool outputs, plan steps and reflection notes are **not** kept. They live in a temporary per-turn scratchpad (`_TurnState.messages` in [core.py](../agent/core.py)), which is discarded when the turn ends.

**Why:** tool outputs (web pages, document chunks) are large and only matter for the turn that fetched them. Keeping them would fill the context window within a few turns. The final answer already contains what was learned.

### Write path
At the end of every successful turn (`Agent._drive` in [core.py](../agent/core.py)):
1. `memory.add("user", user_msg)`
2. `memory.add("assistant", final_answer)`
3. If `memory.needs_summary()`, then `memory.summarize(llm)`

### Summarization (keeping it within budget)
```
tokens = sum(len(content) // 4 for each message) + len(summary) // 4      # ~4 characters per token
needs_summary = tokens > token_budget  AND  len(messages) > keep_recent
```
When triggered:
1. Pick everything except the newest `keep_recent` (4) messages, rounded down to an even count so user/assistant **pairs** stay together.
2. Send those messages plus the existing summary to the LLM with `SUMMARIZE_PROMPT` ([prompts.py](../agent/prompts.py)): "keep key facts, goals, decisions, open questions, max 150 words".
3. Replace `summary` with the LLM's output and drop the folded messages.
4. The UI shows `🗜️ Folded N older messages into the conversation summary`.

This is a **rolling summary**: each summary includes the previous one, so information from very old turns survives in compressed form.

**Why ~4 characters per token instead of a real tokenizer?** Ollama doesn't expose its tokenizer over HTTP, and the budget only needs to be roughly right. The context window is set to 8,192 tokens (`AGENT_NUM_CTX`), well above the 3000-token budget, so a small estimation error is harmless. The rest of the window holds the system prompt, tool schemas and tool results. If you raise the budget, raise `AGENT_NUM_CTX` too: Ollama silently drops the start of a prompt that doesn't fit.

### Read path
Every LLM call in a turn starts from `Agent._base_messages()`:
```
[ system: SYSTEM_PROMPT
          + "Current date/time: …"
          + "Documents in the user's knowledge base: - …"       ← ingested file names (RAG)
          + "Summary of earlier conversation: <summary>"        ← short-term (compressed)
          + "Things you remember about the user: - …"           ← long-term (recalled) ]
  + memory.messages                                             ← short-term (verbatim recent turns)
  + current user message (or the plan-step prompt)
```

### Lifetime
The `ConversationMemory` object belongs to the `Agent`, which Streamlit keeps in `st.session_state.bundle`.
- Survives: Streamlit reruns (every click) and switching model or toggling web search (`get_bundle()` in [app.py](../app.py) moves the memory over to the new agent).
- Lost: browser refresh, the **New chat** button (`agent.reset()`), or an app restart.
- Inspect it: sidebar → **🗒️ Short-term memory** shows the message count, estimated tokens versus budget, and the current summary.

---

## 2. Long-term memory (persistent, semantic)

### What is stored
One table in SQLite (`data/agent.db`), shared with RAG and separated by `collection`:

```sql
CREATE TABLE vectors (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  collection TEXT NOT NULL,     -- "memory" for long-term memory, "docs" for RAG
  text       TEXT NOT NULL,     -- e.g. "The user's favourite language is Python."
  metadata   TEXT NOT NULL,     -- JSON, e.g. {"created": "2026-11-19 10:42"}
  embedding  BLOB NOT NULL      -- float32 vector from nomic-embed-text (768 numbers)
);
```
The vector store is written from scratch in [agent/vectorstore.py](../agent/vectorstore.py): SQLite for persistence, numpy for search.

### Write path: two ways a memory is created
1. **The LLM decides** (most common). The system prompt tells the model to call `save_memory` when the user shares a lasting fact or preference. The tool ([tools/memory_tools.py](../agent/tools/memory_tools.py)) calls `LongTermMemory.remember(fact)`.
2. **Programmatically**: anything can call `long_term.remember("...")` (the tests do this).

`remember(fact)`:
1. Embeds the fact with `nomic-embed-text` via `POST /api/embed`.
2. **De-duplicates**: if an existing memory has cosine similarity ≥ **0.95**, the new one is skipped.
3. Inserts the text, the embedding and a `created` timestamp.

### Read path: two ways memories are recalled
1. **Automatic recall** on every turn (`Agent.run`, if "Auto-recall long-term memory" is on):
   - query = the user's message
   - top **3** memories (`memory_top_k`) with similarity ≥ **0.55** (`memory_min_score`)
   - injected into the system prompt as "Things you remember about the user"
   - shown in the UI as a `🧠 Recalled from long-term memory` event
2. **Explicit recall**: the LLM calls `recall_memory(query)`, which returns the top 5 with a looser threshold of 0.3. The model can then dig for things auto-recall missed.

### How the search works (cosine similarity)
```python
matrix = all embeddings in the collection          # shape (n, 768)
sims   = (matrix @ q) / (‖matrix‖ · ‖q‖)           # cosine similarity for every row
top_k  = argsort(-sims)[:k], keeping sims ≥ min_score
```
This is **brute-force (exact) search**: every stored vector is compared on each query. For a few thousand memories it takes milliseconds. Vector databases (FAISS, pgvector, Chroma) use approximate indexes to scale to millions.

**Why the thresholds?**
- `0.55` for automatic recall is fairly strict, because irrelevant memories injected into *every* prompt would distract the model.
- `0.3` for the explicit tool is loose, because the model asked on purpose and can judge the results itself.
- `0.95` for de-duplication catches near-identical rephrasings only.

These numbers suit `nomic-embed-text`. Other embedding models have different score distributions and may need re-tuning.

### Managing memories
Sidebar → **🧠 Long-term memory** lists every memory, with ✕ to delete one or **Forget everything**.

---

## 3. How the two systems work together: an example

| Turn | What happens |
|---|---|
| Session 1: *"Remember my favourite language is Python"* | LLM calls `save_memory("The user's favourite language is Python")`, which writes a row to SQLite. The turn pair is also added to short-term memory. |
| *(click New chat)* | Short-term memory is cleared. SQLite is untouched. |
| Session 2: *"What's my favourite language?"* | Auto-recall embeds the question and finds the Python memory (similarity above 0.55), which is injected into the system prompt. The LLM answers "Python" without any tool call. |

## 4. Known limitations (good next steps)
- **No conflict resolution:** if a preference changes ("my favourite is now Rust"), both memories are kept. A fix is to search for similar memories before saving and ask the LLM whether to update or replace.
- **No forgetting or decay:** old memories never expire or lose weight.
- **Changing the embedding model invalidates stored vectors.** Vectors of different lengths can't be compared, so delete `data/agent.db` or re-embed.
- **Short-term memory isn't persisted:** it could be saved to SQLite per session so a page refresh doesn't lose the conversation.
