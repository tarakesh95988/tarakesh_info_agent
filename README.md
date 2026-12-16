# Atlas: an agentic AI chatbot built from scratch

A learning-quality agent that implements every core building block of agentic AI on top of a **local LLM (Ollama)**, with no LangChain or LangGraph. It has a **Streamlit** chat UI that shows the agent's reasoning live.

## The 13 fundamentals and where they live

| # | Fundamental | What it does | File |
|---|---|---|---|
| 1 | **LLM abstraction** | Wraps the official `ollama` Python SDK: chat, streaming, JSON mode, embeddings, retries | [agent/llm.py](agent/llm.py) |
| 2 | **Agent loop (ReAct)** | Reason, call tools, observe, repeat; resumable generator of events | [agent/core.py](agent/core.py) |
| 3 | **Tools** | `@tool` decorator auto-builds JSON schemas from type hints and docstrings; safe dispatch | [agent/tools/](agent/tools/) |
| 4 | **Short-term memory** | Token-budgeted conversation window with a rolling LLM summary | [agent/memory/short_term.py](agent/memory/short_term.py) |
| 5 | **Long-term memory** | Facts embedded and recalled semantically across sessions | [agent/memory/long_term.py](agent/memory/long_term.py) |
| 6 | **RAG** | Load PDF/MD/TXT, split into overlapping chunks, embed, retrieve with sources; the agent is told which documents are ingested | [agent/rag.py](agent/rag.py), [agent/vectorstore.py](agent/vectorstore.py) |
| 7 | **Planning** | Classifies complex requests, makes a step plan, executes each step, synthesizes | [agent/planner.py](agent/planner.py) |
| 8 | **Reflection** | Critiques its draft against the evidence and revises it | [agent/reflection.py](agent/reflection.py) |
| 9 | **Guardrails** | Input checks, injection flags, step limit, sandboxed files, human approval, secret redaction | [agent/guardrails.py](agent/guardrails.py) |
| 10 | **Local tracing** | Every LLM, tool and guardrail span is traced to JSONL with timings and tokens | [agent/tracing.py](agent/tracing.py) |
| 11 | **Prompts / persona** | All prompts in one place | [agent/prompts.py](agent/prompts.py) |
| 12 | **Evaluation** | Scripted cases against the live model: tool-selection accuracy and answer checks | [evals/](evals/) |
| 13 | **Observability (OpenLIT)** | Optional OpenTelemetry export of latency, tokens and estimated cost for every LLM call | [agent/observability.py](agent/observability.py) |

### Tools available to the agent
`calculator` (safe AST math) · `get_current_datetime` · `web_search` (DuckDuckGo, no key) · `search_documents` (RAG) · `save_memory` / `recall_memory` · `list_files` / `read_file` / `write_file` (sandboxed to `./workspace`; **writing needs your approval**)

Adding a tool takes one function:
```python
@registry.tool
def get_weather(city: str) -> str:
    """Get the weather for a city.

    Args:
        city: City name, e.g. "Hyderabad".
    """
    ...
```

## Setup (Windows)

1. **Install Ollama** from <https://ollama.com/download>, then pull a tool-capable chat model and an embedding model:
   ```powershell
   ollama pull qwen2.5:7b          # or llama3.1:8b, qwen3:8b (needs ~5 GB RAM/VRAM)
   ollama pull nomic-embed-text
   ```
   On a low-RAM machine, `qwen2.5:3b` works but chooses tools less reliably.
2. **Python environment** (run in the project folder):
   ```powershell
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
3. **Run the UI:**
   ```powershell
   .venv\Scripts\streamlit run app.py
   ```
   Or the terminal client: `.venv\Scripts\python cli.py`

## Configuration
Every setting has a default in [config.py](config.py). To override any of them, copy `.env.example` to `.env` and use the `AGENT_` prefix. The ones you are most likely to change:

| Variable | Default | Purpose |
|---|---|---|
| `AGENT_CHAT_MODEL` | `qwen2.5:7b` | Chat model |
| `AGENT_EMBED_MODEL` | `nomic-embed-text` | Embedding model for memory and RAG |
| `AGENT_NUM_CTX` | `8192` | Context window in tokens; Ollama silently drops the start of a longer prompt |
| `AGENT_MAX_STEPS` | `8` | Maximum tool-loop iterations per step |
| `AGENT_CHUNK_SIZE` / `AGENT_CHUNK_OVERLAP` | `2000` / `300` | RAG chunking, in characters; re-ingest documents after changing |
| `AGENT_OPENLIT_ENABLED` | `false` | Turn on OpenLIT (see below) |

## Observability with OpenLIT (optional)
Local JSONL traces in `traces/` are always written. For a dashboard with latency, token counts and estimated cost, use [OpenLIT](https://github.com/openlit/openlit) (needs Docker):

1. Start the dashboard, in a folder outside this project:
   ```powershell
   git clone https://github.com/openlit/openlit
   cd openlit
   docker compose up -d
   ```
2. Set `AGENT_OPENLIT_ENABLED=true` in `.env` and restart the app.
3. Open <http://127.0.0.1:3000>. Traces are sent to `AGENT_OTLP_ENDPOINT` (default `http://127.0.0.1:4318`).

The UI, terminal client and evals all report to it. If no collector is reachable at startup, the app prints a notice and runs without it.

- **Cost** is an estimate based on the virtual prices in [data/pricing.json](data/pricing.json); local models are free to run. Add an entry there for any other model you use.
- **Privacy:** prompts and answers are included in the exported traces by default. Set `AGENT_OPENLIT_CAPTURE_CONTENT=false` to leave them out.

## Things to try
- *"What is 23*47 + sqrt(144)?"* calls the calculator.
- *"Remember that my favourite language is Python."* Then click **New chat** and ask *"What's my favourite language?"*. This shows long-term memory.
- Upload `data/docs/sample_company_handbook.md` in the sidebar's **Knowledge base**, then ask *"How many leave days do I get?"*. This shows RAG with a cited source.
- *"Search the web for the latest Python release and then write a short summary to notes.md"* shows planning, web search, and an approval prompt.
- *"Read ../config.py"* is blocked by the sandbox guardrail.
- Open the **Agent thinking** panel under any answer to see every thought, tool call and result. Download the full trace from **Observability**.

## Tests and evals
```powershell
.venv\Scripts\python -m pytest -q tests          # 39 tests, no Ollama needed (scripted fake LLM + fake Ollama HTTP server)
.venv\Scripts\python evals\run_evals.py          # live-model evals; needs Ollama running
```

## Documentation
Detailed docs are in [doc/](doc/README.md):
- [Memory](doc/01-memory.md)
- [Chunking](doc/02-chunking.md)
- [Evaluation](doc/03-evaluation.md)
- [Message flow](doc/04-message-flow.md)
- [Debugging](doc/05-debugging.md)

## How a turn flows
```
user msg -> input guardrail -> recall long-term memory -> plan? (classifier)
   -> for each step:  LLM(+tool schemas) -> tool calls? -> [approval gate] -> run tool -> observe -> loop
   -> synthesize (if planned) -> reflect/revise -> redact secrets -> answer
   -> update short-term memory (summarize when over budget) -> trace everything
```
