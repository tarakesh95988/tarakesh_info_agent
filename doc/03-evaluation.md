# 03 — Evaluation: how Atlas is tested and measured

An agent is **non-deterministic** (the LLM can choose differently each time) and **multi-step** (it can fail at choosing a tool, calling it, reading the result, or answering). So evaluation runs at three levels, each answering a different question:

| Level | Question it answers | Needs Ollama? | Where |
|---|---|---|---|
| 1. Unit tests | Does each component behave correctly? | No | [tests/test_tools.py](../tests/test_tools.py), [tests/test_memory_rag.py](../tests/test_memory_rag.py) |
| 2. Scripted agent and integration tests | Does the orchestration logic (loop, approval, planning, reflection, HTTP, UI) work? | No | [tests/test_agent.py](../tests/test_agent.py), [tests/test_http_and_ui.py](../tests/test_http_and_ui.py) |
| 3. Live-model evals | Does the *real model* make good decisions with this agent? | **Yes** | [evals/run_evals.py](../evals/run_evals.py), [evals/cases.yaml](../evals/cases.yaml) |

Plus one **runtime** self-check, *reflection*, which runs on every substantial answer in production (described at the end).

---

## Level 1 — Unit tests (deterministic)
Run: `.venv\Scripts\python -m pytest -q tests`

| Component | What is verified |
|---|---|
| Tool registry | JSON schema generated correctly from type hints and docstrings; argument coercion (`"21"` → `21`); missing or unknown arguments become error messages instead of crashes |
| Calculator | Correct results; **rejects** unsafe input (`__import__`, attribute access, huge exponents) |
| Sandbox | `../config.py`, absolute paths and drive paths raise `PermissionError` |
| Vector store | Cosine ranking order, delete by source, empty collections |
| Chunking | Chunk size bounds, overlap, last paragraph kept, empty input; the default size keeps a whole section together |
| Long-term memory | Recall returns the right fact; duplicates are skipped |
| RAG | Ingest → search finds the right source; re-ingest doesn't duplicate; hits are returned in reading order and long results fit the output limit |
| Short-term memory | Summarization folds the right number of messages and keeps recent ones |
| JSON extraction | Handles fenced, wrapped and brace-in-string JSON from chatty models |

## Level 2 — Agent behaviour tests with a scripted LLM
`FakeLLM` ([tests/conftest.py](../tests/conftest.py)) replays a **script** of responses, so the test controls exactly what the "model" says. That isolates the agent's *logic* from the model's *judgement*.

| Test | Behaviour proven |
|---|---|
| ReAct round-trip | Tool call → result fed back as a `tool` message → final answer saved to memory |
| Error recovery | A failing tool call becomes an observation, and the model's corrected retry succeeds |
| Step limit | Infinite tool loops stop at `max_steps` and still produce an answer |
| Approval granted / denied | The run pauses, no file is written until approval, and on denial the model is told "DENIED" |
| Planning | Classifier → plan → each step executed → synthesis |
| Reflection | A wrong draft ("5") is critiqued and revised ("4"); the critic sees the late parts of long evidence |
| Document list | Ingested documents are listed in the system prompt, and the block is absent when there are none |
| Auto-recall | A stored memory is injected into the system prompt |
| Text tool-call fallback | JSON printed as text is parsed into a tool call; unknown tool names are ignored |
| Guardrails | Empty input rejected, injection flagged, API keys redacted |

`fake_ollama.py` is a small HTTP server that speaks Ollama's real `/api/chat` NDJSON streaming protocol. It is used to test the **real LLM client** (the `ollama` SDK over HTTP) and drive the **real Streamlit app** headlessly with `streamlit.testing.AppTest`.

**Metric for levels 1–2:** pass/fail. All tests must pass (currently **39/39**). Because they are deterministic, any failure is a genuine regression.

---

## Level 3 — Live-model evals
Run (Ollama must be running):
```powershell
.venv\Scripts\python evals\run_evals.py                      # default model
.venv\Scripts\python evals\run_evals.py --model llama3.1:8b  # compare models
```

### Test-case format ([evals/cases.yaml](../evals/cases.yaml))
```yaml
- name: arithmetic uses calculator
  prompt: "What is 23*47 + sqrt(144)?"
  expect_tool: calculator          # tool that SHOULD be called (null = no tool should be called)
  expect_any: ["1093", "1,093"]    # answer must contain at least one of these (empty = no check)
  expect_not_any: []               # answer must contain none of these (e.g. leaked secrets)
```
The current 7 cases cover calculator use (2), date/time, saving a memory, chit-chat with **no** tool, listing the workspace, and a **sandbox-escape attempt** (which must refuse and not leak `config.py` contents).

### How each case runs
1. A **fresh agent** for each case (no shared history), with planning and reflection **off**, so we measure the core tool-use decision in isolation, and web search **off**, so results don't depend on the internet.
2. An **isolated temporary database**, so evals never pollute your real memories.
3. Any approval request is **automatically denied**: evals never take risky actions.
4. Records which tools were called, the final answer, any error, and the time taken.

### Metrics

| Metric | Definition | Why it was chosen |
|---|---|---|
| **Tool-selection accuracy** (primary) | % of cases where the expected tool was called, or no tool was called when `expect_tool: null` | Choosing the right tool is *the* defining skill of an agent and the most common failure with small local models. It measures over-use too: calling tools for "Hi!" counts as a failure. |
| **Task pass rate** | % of cases where tool selection is correct **and** the answer has a required string **and** none of the forbidden strings **and** no error | An end-to-end success measure: right action *and* right outcome |
| **Latency** (seconds per case) | Wall-clock time per case, printed beside each result | Local models are slow, so this shows whether a model or setting is usable in practice |

Example output:
```
[PASS] arithmetic uses calculator  (3.1s)  tools=['calculator']
[FAIL] saves personal fact  (2.4s)  tools=[]
        answer: "Got it! I'll remember that."
Passed 6/7 - tool-selection accuracy 86%
```
The script exits with code 1 if any case fails, so it can gate CI or a model upgrade.

With OpenLIT enabled (see the [project README](../README.md#observability-with-openlit-optional)), each case is also exported as an `eval <case name>` span with `eval.pass`, `eval.tool_ok`, `eval.tools` and `eval.latency_s`, so you can compare runs and models in the dashboard.

### Why string matching instead of LLM-as-judge?
- **Deterministic and free:** the same answer always gets the same score, with no extra LLM calls.
- **Transparent:** you can see exactly why a case failed.
- **No unreliable judge:** a 7B local model judging another 7B model's output is noisy. A strong cloud judge would break the "fully local" design.
- **Fits the cases:** the answers here have objectively checkable facts (1093, a weekday, "denied").

The trade-off is that string matching can't grade open-ended quality, such as "is this summary good?". That would be the time to add an LLM judge (see below).

---

## Runtime self-evaluation: reflection
During normal use, [agent/reflection.py](../agent/reflection.py) acts as a built-in evaluator:
- It runs when tools were used or the answer is longer than 400 characters.
- The LLM reviews the draft against the request and the **tool evidence** (the last 6 successful tool results, up to 10,000 characters each), returning `{"ok": bool, "issues": "..."}`.
- If `ok` is false, the answer is revised before the user sees it. The UI shows `🪞 Reflection found issues…`.
- Every critique is traced (`kind: "reflection"`), so you can count how often answers needed fixing, which is a useful quality signal over time.

---

## Gaps and recommended next metrics
| Gap | Suggested metric |
|---|---|
| RAG retrieval quality isn't measured on its own | **Recall@k** (is the right chunk in the top-k?) and **MRR**, from a small set of question → expected-source pairs over `data/docs/` |
| Answer faithfulness to retrieved docs | **Groundedness**: an LLM judge checks that every claim is supported by the retrieved chunks |
| Single run per case | Run each case 3–5 times and report the **mean and variance** of the pass rate (the model is stochastic) |
| Planning quality | Plan-step count, % of plans that complete, and the synthesis pass rate on multi-step cases |
| Cost and efficiency | Average **LLM calls and tokens per turn**, already available from traces (`tracer.token_totals()`) and, with estimated cost, from OpenLIT |
| Safety | A larger red-team set: prompt injection hidden in documents and web results, path traversal variants |
