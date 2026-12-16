# 04 — Message flow: from keystroke to answer

This document traces exactly what happens to a single user message. Function names refer to [app.py](../app.py) and [agent/core.py](../agent/core.py).

> Diagrams use Mermaid. They render on GitHub, and in VS Code with the "Markdown Preview Mermaid Support" extension.

## Overview

```mermaid
flowchart TD
    U[User types message in st.chat_input] --> UI[app.py: append to chat, run_and_render agent.run]
    UI --> G1{Input guardrail<br/>check_input}
    G1 -- empty / too long --> ERR[error event → shown in UI]
    G1 -- ok, maybe injection warning --> R[Auto-recall long-term memory<br/>top-3, score ≥ 0.55]
    R --> P{Planning enabled?<br/>heuristic → LLM classifier}
    P -- simple --> S1[steps = the message itself]
    P -- complex --> S2[make_plan → 2..5 steps<br/>plan event]
    S1 --> D[_drive: for each step]
    S2 --> D
    D --> L[_tool_loop: ReAct]
    L --> SY{Was it planned?}
    SY -- yes --> SYN[_synthesize: combine step results]
    SY -- no --> REF
    SYN --> REF{Reflection on and worth it?}
    REF -- yes --> CR[critique → revise if issues]
    REF -- no --> OG
    CR --> OG[Output guardrail: redact secrets]
    OG --> M[Short-term memory: add user + answer<br/>summarize if over budget]
    M --> A[answer event → UI renders final answer]
```

## The ReAct tool loop (inside each step)

```mermaid
flowchart TD
    START([step messages = system + document list + summary + memories + history + prompt]) --> PEND{Pending tool calls?}
    PEND -- yes --> APP{Tool requires approval<br/>and no decision yet?}
    APP -- yes --> PAUSE([approval_required event → PAUSE<br/>state saved on agent])
    APP -- denied --> DEN[observation: 'User DENIED…']
    APP -- no / approved --> RUN[registry.dispatch: validate, coerce, run<br/>errors become observations]
    RUN --> SAN[truncate to 4000 chars, or 10000 for search_documents; wrap untrusted output]
    DEN --> OBS
    SAN --> OBS[append role:tool message; tool_result event]
    OBS --> PEND
    PEND -- no --> LIM{iterations ≥ max_steps 8?}
    LIM -- yes --> FORCE[guardrail event; ask LLM to answer with no tools] --> DONE
    LIM -- no --> LLM[LLM call, streaming, with tool schemas<br/>token events]
    LLM --> TC{tool_calls in response?<br/>or JSON tool call in text}
    TC -- no --> DONE([return the answer for this step])
    TC -- yes --> Q[thought + tool_call events;<br/>append assistant msg with tool_calls;<br/>queue calls as pending]
    Q --> PEND
    PAUSE -. user clicks Approve/Deny → agent.resume .-> APP
```

---

## Step-by-step walkthrough

### Stage 0 — The UI receives the message (`app.py`)
1. `st.chat_input` returns the text. It is appended to `st.session_state.chat` and drawn as a user bubble.
2. `run_and_render(agent.run(prompt))` starts. `agent.run` is a **generator**: it returns immediately, and the UI pulls **events** from it one at a time while the agent works.
3. For every event, `run_and_render` updates the screen live:
   - `token`: appended to the answer area with a `▌` cursor (streaming)
   - `thought`, `tool_call`, `tool_result`, `plan`, `memory` and so on: written into the collapsible **"Thinking…"** status panel
   - `answer`: the final text replaces the streamed text
   - `approval_required`: the run pauses (Stage 6)

### Stage 1 — Input guardrail (`guardrails.check_input`)
- Empty or whitespace-only input, or more than 8,000 characters, gives an `error` event and the turn ends.
- Known prompt-injection phrases ("ignore previous instructions"…) give a `guardrail` **warning** event. The message is **not blocked**, because false positives are common and the system prompt is the main defense.
- A new trace turn id is created (`tracer.new_turn()`), and the decision is traced.

### Stage 2 — Long-term memory recall
If "Auto-recall" is on, the message is embedded and the top 3 memories with similarity ≥ 0.55 are fetched and saved in the turn state. A `memory` event shows them. Failures here are **non-fatal**: a warning is shown and the turn continues.

### Stage 3 — Planning decision (`planner.py`)
1. **Cheap heuristic first:** fewer than 8 words, or no multi-step hint words ("and then", "compare", "research", "write"…), means no plan and **no LLM call**.
2. Otherwise an **LLM classifier** (JSON mode) answers `{"needs_plan": true|false}`.
3. If a plan is needed, the planner LLM returns `{"steps": [...]}` (at most 5). With 2 or more steps the turn becomes *planned* and a `plan` event is shown. Otherwise it proceeds as a simple request.
4. Planning errors are non-fatal and fall back to a simple request.

### Stage 4 — Building the context for each step (`_base_messages`)
```
system:  persona + rules + current date/time
         + "Documents in the user's knowledge base" (if any are ingested)
         + "Summary of earlier conversation" (if any)
         + "Things you remember about the user" (recalled memories)
history: short-term memory messages (recent user/assistant turns)
user:    simple → the original message
         planned → STEP_PROMPT: goal + full plan + completed step results + "Now perform ONLY step i"
```

### Stage 5 — The ReAct tool loop (`_tool_loop`)
Repeats until the model answers without asking for a tool:
1. **Reason:** stream an LLM call with the JSON schemas of all tools. Tokens stream to the UI as they arrive.
2. **Decide:** if the response has native `tool_calls` (or, as a fallback, a JSON tool call printed as text), it's an action. Otherwise it's the step's answer and the loop returns.
3. **Act:** any text before the tool call is shown as a 💭 *thought*. The assistant message (with its tool calls) is appended, and each call is shown as a `tool_call` event and queued.
4. **Execute** each queued call:
   - `registry.validate` checks the tool exists, coerces argument types and checks required arguments.
   - The tool runs. **Exceptions become text observations** such as `Error: ValueError: …`, so the model can read the error and retry. Nothing crashes.
   - The output is truncated to 4,000 characters, or 10,000 for `search_documents`. Output from `web_search`, `read_file` and `search_documents` is wrapped in `<tool_output trust="untrusted">` so the model treats it as data, not instructions.
   - Successful outputs are saved as **evidence** for reflection.
   - The result is appended as a `role: tool` message and shown as a `tool_result` event.
5. **Observe and loop:** back to step 1 with the new observation in context.
6. **Step limit:** after `max_steps` (8) LLM calls, a guardrail event fires and the model is told to answer now, with tools disabled.

### Stage 6 — Human approval (pause and resume)
When the next queued call is `write_file` (a tool with `requires_approval=True`):
1. The loop yields `approval_required` and **returns a PAUSED marker**. The agent keeps everything it needs in `agent.state`: messages, pending calls, plan progress and evidence.
2. The UI stores the events so far in `session_state.partial` and calls `st.rerun()`. The page redraws with an approval card showing the tool's arguments, and the chat input is disabled.
3. Clicking **Approve** or **Deny** calls `agent.resume(True/False)`, which re-enters `_drive()` exactly where it stopped:
   - Approved: the tool runs normally.
   - Denied: the model receives "The user DENIED permission…" as the observation and must answer or try another way.

### Stage 7 — Finishing the turn (`_drive`)
1. **Synthesis** (planned turns only): one more streamed LLM call combines all step results into one answer.
2. **Reflection** (if enabled, and tools were used or the answer is over 400 characters): critique gives `{"ok", "issues"}`. If not ok, a revise call produces the improved answer. A `reflection` event is shown.
3. **Output guardrail:** API keys, AWS keys and `password=…` patterns are redacted.
4. **Short-term memory:** the user message and the final answer are added. If over the token budget, older turns are summarized and a `summarized` event is shown.
5. An `answer` event is sent with the text and token totals. `agent.state` is cleared.
6. **Any unexpected exception** anywhere in the turn is caught, traced as `kind: "error"`, and shown as an `error` event. The UI never crashes.

### Stage 8 — Back in the UI
The final answer and all events are saved to `st.session_state.chat`. The status panel collapses to "Done · N tool calls". On the next rerun, the history shows each answer with an **"Agent thinking · N steps"** expander that replays the stored events.

---

## Worked example
**User:** *"Search the web for the latest Python release and then write a short summary to notes.md"*

| # | Event | Detail |
|---|---|---|
| 1 | guardrail | input ok (traced only) |
| 2 | memory | (nothing recalled above 0.55, so no event) |
| 3 | plan | heuristic hit ("and then", "write"), classifier says yes → `1. Search the web… 2. Write summary to notes.md` |
| 4 | step_start 1 | STEP_PROMPT for step 1 |
| 5 | tool_call | `web_search({"query": "latest Python release"})` |
| 6 | tool_result | 5 results (wrapped as untrusted) |
| 7 | token… | model writes the step 1 result |
| 8 | step_done 1 | |
| 9 | step_start 2 | prompt includes the step 1 result |
| 10 | tool_call | `write_file({"path": "notes.md", "content": "…"})` |
| 11 | approval_required | ⏸ UI shows Approve / Deny |
| 12 | *(user approves → resume)* tool_result | "Wrote 412 characters to notes.md" |
| 13 | step_done 2 | |
| 14 | token… | synthesis streams the final answer |
| 15 | reflection | critique against the evidence: ok |
| 16 | answer | final text; memory updated; trace written |

## Event reference
| Event | Data | Emitted by |
|---|---|---|
| `guardrail` | `message` | input warning, step limit, skipped memory/planning/reflection |
| `memory` | `memories[]` | auto-recall |
| `plan` | `steps[]` | planner |
| `step_start` / `step_done` | `index`, `step` / `result` | planned execution |
| `token` | `text` | every streamed LLM call |
| `thought` | `text` | text the model wrote before a tool call |
| `tool_call` | `name`, `arguments` | model requested a tool |
| `approval_required` | `name`, `arguments` | risky tool reached the approval gate |
| `tool_result` | `name`, `ok`, `output`, `duration_ms` | tool finished (or was denied) |
| `reflection` | `ok`, `issues`, `revised?` | reflection |
| `summarized` | `count`, `summary` | short-term memory compression |
| `answer` | `text`, `tokens` | turn finished |
| `error` | `message` | rejected input or unexpected exception |
