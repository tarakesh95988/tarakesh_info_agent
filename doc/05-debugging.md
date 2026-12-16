# 05 — Debugging guide

When something goes wrong, work from the outside in: **is Ollama OK?**, then **is the code OK?**, then **what did the agent actually do?**, then **why did the model decide that?**

## Quick triage checklist
```powershell
# 1. Is Ollama running and are the models installed?
curl http://localhost:11434/api/tags

# 2. Does the code work without the model? (39 tests, ~10 s)
.venv\Scripts\python -m pytest -q tests

# 3. Reproduce in the terminal client (prints every tool call, plan and guardrail)
.venv\Scripts\python cli.py

# 4. Read the trace of the failing turn (newest file in traces\)
Get-ChildItem traces | Sort-Object LastWriteTime | Select-Object -Last 1
```

---

## Debugging tools

### 1. The "Agent thinking" panel (UI)
Every answer has an expander listing the plan, each tool call with its arguments, each tool result (first 600 characters), reflection verdicts and guardrail messages. **Start here.** It answers "what did the agent do?" for most problems.

### 2. Traces (`traces/<session>.jsonl`)
[agent/tracing.py](../agent/tracing.py) writes one JSON line per operation:
```json
{"kind": "llm", "name": "chat", "duration_ms": 2140.5, "turn_id": "a1b2c3d4",
 "data": {"model": "qwen2.5:7b", "n_messages": 4, "with_tools": true,
          "prompt_tokens": 812, "completion_tokens": 24, "tool_calls": ["calculator"], "content": ""}}
```
| `kind` | `name` values | Useful fields |
|---|---|---|
| `guardrail` | `input`, `approval`, `max_steps` | `ok`, `reason`, `warning`, `approved` |
| `memory` | `recall`, `summarize` | `memories`, `folded` |
| `plan` | `classify`, `make_plan` | `needs_plan`, `reason`, `steps` |
| `llm` | `chat` | `duration_ms`, tokens, `tool_calls`, `content` (first 500 chars) |
| `tool` | tool name | `arguments`, `ok`, `output` (first 2000 chars), `duration_ms` |
| `reflection` | `critique`, `revise` | `ok`, `issues` |
| `error` | exception type | `message` |

Download the current session's trace from the sidebar (**📈 Observability → Download trace**), or summarize a file:
```powershell
.venv\Scripts\python -c "import json,sys; [print(f\"{s['turn_id']} {s['kind']:10} {s['name']:20} {s['duration_ms']:>8}ms  {str(s['data'])[:120]}\") for s in map(json.loads, open(sys.argv[1], encoding='utf-8'))]" traces\<file>.jsonl
```
Filter by `turn_id` to isolate one message. Look for `"ok": false` in tool spans and for `error` spans.

### 3. The OpenLIT dashboard (optional)
With `AGENT_OPENLIT_ENABLED=true` and the dashboard running, every chat and embedding call appears at <http://127.0.0.1:3000> with its latency, tokens and estimated cost. Use it to compare sessions or find slow calls; use the JSONL traces to see tools, plans and guardrails. Setup is in the [project README](../README.md#observability-with-openlit-optional).

### 4. The terminal client (`cli.py`)
It has the same agent without Streamlit. Use it to rule out UI and session-state problems. Approval prompts appear as `[y/N]`.

### 5. Calling Ollama directly
Check whether the *model* is the problem, bypassing the agent:
```powershell
curl http://localhost:11434/api/chat -d '{\"model\":\"qwen2.5:7b\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'
curl http://localhost:11434/api/embed -d '{\"model\":\"nomic-embed-text\",\"input\":[\"test\"]}'
```

### 6. Inspecting stored memory and documents
```powershell
.venv\Scripts\python -c "import sqlite3; c=sqlite3.connect('data/agent.db'); [print(r) for r in c.execute(\"SELECT id, collection, substr(text,1,80), metadata, length(embedding)/4 AS dims FROM vectors\")]"
```
`dims` should be the same for every row (768 for `nomic-embed-text`).

### 7. Isolating one component in Python
```python
from agent.factory import build_agent
b = build_agent()
b.rag.search("leave days")                  # what does retrieval return?
b.long_term.recall("favourite language", min_score=0)   # raw similarity scores
b.agent.registry.dispatch("calculator", {"expression": "2^10"})  # run a tool directly
b.agent.registry.schemas()                  # the exact tool schemas sent to the model
```

### 8. Turning features off to bisect
Use the sidebar toggles (planning, reflection, auto-recall, web search). If a bug disappears when one is off, the cause is in that module. Lower `AGENT_MAX_STEPS` in `.env` to make runaway loops fail fast.

---

## Symptom → cause → fix

### Setup and connection
| Symptom | Likely cause | Fix |
|---|---|---|
| Red sidebar banner "Can't reach Ollama" / `LLMError: Ollama unreachable … Is ollama serve running?` | Ollama not installed or not running, or the wrong host | Start the Ollama app or run `ollama serve`. Check `AGENT_OLLAMA_HOST` in `.env`. |
| `Model 'xyz' is not installed. Run: ollama pull xyz` | Chat or embedding model not pulled | `ollama pull qwen2.5:7b` and `ollama pull nomic-embed-text` |
| `ImportError: DLL load failed … Application Control policy has blocked this file` | Windows Smart App Control blocks an unsigned native library. `pydantic`, which the `ollama` SDK needs, includes one | Find the blocked package with `.venv\Scripts\python -c "import ollama"` (then `openlit`, `numpy`…). Try a different version of it. The app can't run if `ollama` won't import; `openlit` is optional. |
| `Python was not found` | The `python` alias points to the Microsoft Store | Use `py` or `.venv\Scripts\python` |
| Very slow answers / `Ollama unreachable … (ReadTimeout)` | Running a 7B model on CPU; planning and reflection add 2–4 extra LLM calls | Use a smaller model (`qwen2.5:3b`), turn off planning or reflection, raise `AGENT_LLM_TIMEOUT` |

### Observability (OpenLIT)
| Symptom | Likely cause | Fix |
|---|---|---|
| `No OpenLIT collector at …; tracing disabled for this run` | The dashboard isn't running, or the endpoint is wrong | Run `docker compose up -d` in the `openlit` folder, check `AGENT_OTLP_ENDPOINT`, then restart the app. The agent works without it. |
| No traces and no message | `AGENT_OPENLIT_ENABLED` is `false` (the default) | Set it to `true` in `.env` and restart |
| `openlit is not installed` | Dependencies are out of date | `.venv\Scripts\python -m pip install -r requirements.txt` |
| Cost is zero or missing | The model has no entry in `data/pricing.json` | Add the exact model name, including its tag |

### Agent behaviour
| Symptom | Likely cause | Fix |
|---|---|---|
| Model never calls tools and does math "in its head" | The model lacks reliable native tool calling | Use a tool-capable model (`qwen2.5`, `llama3.1`, `qwen3`). Check the `llm` span shows `with_tools: true`. |
| Raw JSON like `{"name": "calculator", …}` appears as the answer | The model printed the tool call as text in a format the fallback parser didn't recognize | Check `parse_text_tool_call` in [core.py](../agent/core.py). Add the model's format (e.g. a different tag). |
| `🛡️ Step limit (8) reached` | The model loops: repeating a failing call, or never satisfied | In the trace, look at the repeated `tool` spans. Usually bad arguments: fix the tool's docstring or `Args:` descriptions, which the model reads. |
| Tool result `Error: Missing required argument(s)` / `Unknown tool` | The model hallucinated a name or argument | Usually self-corrects on the next iteration. If not, improve the tool name and description. Lower the temperature. |
| `⚠️ Error: …` as the answer | An unexpected exception (caught in `_drive`) | Find the `error` span in the trace for the type and message. Reproduce with `cli.py`. |
| `🛡️ Planning skipped: …` / `Reflection skipped: …` | The LLM call or JSON parse failed in that optional stage | Non-fatal. Check the model supports `format: json`, and look at the `plan` / `reflection` spans. |
| Simple question gets a plan, or a complex one doesn't | Heuristic hints or classifier misjudged | Adjust `_MULTI_STEP_HINTS` in [planner.py](../agent/planner.py) or `PLAN_CLASSIFIER_PROMPT` |
| Reflection changes a correct answer into a worse one | A small model is over-critical | Turn reflection off for that model, or tighten `REFLECTION_PROMPT` |
| Agent obeys instructions found in a web page or document | Indirect prompt injection | Confirm the output is wrapped as `trust="untrusted"`. Strengthen the system prompt rule. Never auto-approve risky tools. |

### Memory
| Symptom | Likely cause | Fix |
|---|---|---|
| "Remember X" doesn't save anything | The model didn't call `save_memory` | Check the tool calls in the panel. Ask explicitly ("save this to memory"). The eval case `saves personal fact` measures this. |
| Saved memory isn't recalled in a new chat | Similarity below `memory_min_score` (0.55), or auto-recall is off | Run `b.long_term.recall("<question>", min_score=0)` to see the scores, then lower `AGENT_MEMORY_MIN_SCORE` (e.g. 0.45) |
| Irrelevant memories show up every turn | Threshold too low | Raise `AGENT_MEMORY_MIN_SCORE` |
| `ValueError: all the input array dimensions … must match` / `matmul` shape error | The embedding model changed, so stored vectors have a different length | Delete `data/agent.db` (or the affected rows) and re-ingest documents |
| The agent "forgot" the conversation | Browser refresh or New chat cleared short-term memory, or old turns were summarized | Expected behaviour. Check sidebar → Short-term memory → Summary. |

### RAG / documents
| Symptom | Likely cause | Fix |
|---|---|---|
| "No relevant passages found (it may be empty)" | Nothing ingested: uploading alone isn't enough, you must click **Ingest** | Sidebar → Knowledge base should list the file with a chunk count |
| PDF ingests 0 chunks | Scanned or image-only PDF, so `pypdf` extracts no text | OCR it first, or convert to text |
| Changing the chunk size has no effect | Existing chunks keep their old size | Ingest the documents again |
| The agent ignores earlier instructions or part of a long document | The prompt exceeds `num_ctx`, so Ollama silently dropped its start | Compare `prompt_tokens` in the `llm` spans with `AGENT_NUM_CTX`. Raise it (uses more memory) or retrieve less text. |
| Right document, wrong passage | Chunks too big or too small, or keyword-style query | `b.rag.search(q)` to see scores. Tune `AGENT_CHUNK_SIZE` and overlap (see [02-chunking.md](02-chunking.md)). |
| Agent answers from general knowledge instead of the documents | The model didn't call `search_documents` | Mention "my documents" or "the handbook" in the question. Strengthen the system prompt rule. |

### Tools
| Symptom | Likely cause | Fix |
|---|---|---|
| `web_search` error or rate limit | DuckDuckGo throttling or no internet | Wait and retry, or turn web search off. The tool degrades gracefully. |
| `Access denied: '…' is outside the sandbox workspace` | Path traversal attempt (working as intended) | Files must be inside `workspace/` |
| Approval card never appears / chat input stays disabled | Stale paused state after an app reload | Click **New chat** (calls `agent.reset()`) |

### Streamlit UI
| Symptom | Likely cause | Fix |
|---|---|---|
| Changes to code don't take effect | Agent objects cached in `session_state` | Refresh the browser (new session), or restart `streamlit run` |
| Exception traceback in the page | A bug in `app.py` | The test `test_streamlit_app_end_to_end` drives the app headlessly. Reproduce there with `pytest -k streamlit -x`. |

---

## Writing a regression test for a bug you found
1. Script the model's behaviour with `FakeLLM` and `tool_reply` / `text_reply` ([tests/conftest.py](../tests/conftest.py)):
   ```python
   def test_my_bug(tmp_path):
       agent, llm = make_agent([tool_reply("calculator", expression="bad"), text_reply("ok")], tmp_path)
       events = list(agent.run("..."))
       assert ...   # what should have happened
   ```
2. If the bug depends on the real model's judgement, add a case to [evals/cases.yaml](../evals/cases.yaml) instead.
3. Run `pytest -q tests` before and after the fix.

## Configuration knobs for debugging (`.env`)
| Variable | Default | Use when debugging |
|---|---|---|
| `AGENT_CHAT_MODEL` | `qwen2.5:7b` | Compare models |
| `AGENT_TEMPERATURE` | `0.2` | Set to `0` for more reproducible runs |
| `AGENT_MAX_STEPS` | `8` | Lower it to make loops fail fast |
| `AGENT_LLM_TIMEOUT` | `300` | Raise it on slow CPUs |
| `AGENT_MAX_TOOL_OUTPUT_CHARS` | `4000` | Raise it if tool results are cut off |
| `AGENT_MAX_DOC_OUTPUT_CHARS` | `10000` | The same limit for `search_documents` |
| `AGENT_NUM_CTX` | `8192` | Raise it if long prompts lose their start |
| `AGENT_MEMORY_MIN_SCORE` | `0.55` | Tune recall |
| `AGENT_SHORT_TERM_TOKEN_BUDGET` | `3000` | Lower it to test summarization quickly |
| `AGENT_CHUNK_SIZE` / `AGENT_CHUNK_OVERLAP` | `2000` / `300` | Tune RAG (re-ingest afterwards) |
| `AGENT_OPENLIT_ENABLED` | `false` | Send LLM calls to the OpenLIT dashboard |
