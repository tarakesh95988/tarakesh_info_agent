# Atlas documentation

These documents explain how the agent works inside and how to troubleshoot it.

| Doc | What it covers |
|---|---|
| [01 — Memory](01-memory.md) | How short-term (conversation) and long-term (persistent) memory are stored, written, recalled and limited |
| [02 — Chunking](02-chunking.md) | The chunking method used for RAG, why it was chosen, and the trade-offs |
| [03 — Evaluation](03-evaluation.md) | How the agent is tested and evaluated, which metrics are used and why |
| [04 — Message flow](04-message-flow.md) | Step by step: what happens from the moment a message is typed until the answer appears |
| [05 — Debugging](05-debugging.md) | How to find and fix problems: tools, traces, and a symptom-to-fix table |

For setup, see the [project README](../README.md).

## Glossary
- **Turn**: one user message plus everything the agent does to answer it.
- **Step / iteration**: one LLM call inside the tool loop. A turn can contain many.
- **Event**: a typed message (`tool_call`, `token`, `answer` and so on) that the agent yields to the UI while it works.
- **Span**: one traced operation (LLM call, tool call, guardrail check) written to `traces/*.jsonl`.
- **Embedding**: a vector of numbers that represents the meaning of a text. Similar meanings give vectors that point in similar directions.
- **Cosine similarity**: a score from -1 to 1 for how closely two embeddings point the same way. It is used for all memory and RAG lookups.
