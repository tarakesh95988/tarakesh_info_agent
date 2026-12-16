"""Streamlit chat UI for the agent. Run with:  streamlit run app.py"""
from __future__ import annotations

import json

import streamlit as st

from agent.core import AgentOptions, Event
from agent.factory import build_agent
from agent.observability import setup_observability
from config import settings

setup_observability("atlas-ui")  # no-op unless AGENT_OPENLIT_ENABLED=true; runs once per process

st.set_page_config(page_title="Atlas: Agentic AI", page_icon="🧭", layout="wide")

TOOL_ICONS = {"calculator": "🧮", "get_current_datetime": "🕒", "web_search": "🌐", "search_documents": "📚",
              "save_memory": "💾", "recall_memory": "🧠", "read_file": "📄", "write_file": "✍️", "list_files": "🗂️"}


# ---------------------------------------------------------------- state
def get_bundle(model: str, web: bool):
    key = (model, web)
    if st.session_state.get("bundle_key") != key:
        old = st.session_state.get("bundle")
        bundle = build_agent(model=model, enable_web=web)
        if old:  # keep the conversation when switching model / tools
            bundle.agent.memory = old.agent.memory
            bundle.tracer = old.tracer
            bundle.agent.tracer = old.tracer
        st.session_state.bundle, st.session_state.bundle_key = bundle, key
    return st.session_state.bundle


st.session_state.setdefault("chat", [])        # [{role, content, events}]
st.session_state.setdefault("partial", [])     # events of a run paused for approval


# ---------------------------------------------------------------- event rendering
def describe(ev: Event) -> str | None:
    d = ev.data
    match ev.type:
        case "memory":
            return "🧠 **Recalled from long-term memory:**\n" + "\n".join(f"- {m}" for m in d["memories"])
        case "plan":
            return "🗺️ **Plan:**\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(d["steps"], 1))
        case "step_start":
            return f"▶️ **Step {d['index']}:** {d['step']}"
        case "step_done":
            return f"✅ Step {d['index']} done"
        case "thought":
            return f"💭 _{d['text']}_"
        case "tool_call":
            return f"{TOOL_ICONS.get(d['name'], '🔧')} **Calling `{d['name']}`** `{json.dumps(d['arguments'], ensure_ascii=False)}`"
        case "approval_required":
            return f"⏸️ **Waiting for approval** to run `{d['name']}`"
        case "tool_result":
            out = d["output"]
            out = out if len(out) < 600 else out[:600] + " …"
            mark = "↳" if d["ok"] else "⚠️"
            return f"{mark} `{d['name']}` ({d['duration_ms']} ms)\n```\n{out}\n```"
        case "reflection":
            return "🪞 Reflection: answer looks good" if d["ok"] else f"🪞 **Reflection found issues, so the answer was revised:** {d['issues']}"
        case "summarized":
            return f"🗜️ Folded {d['count']} older messages into the conversation summary"
        case "guardrail":
            return f"🛡️ {d['message']}"
    return None


def render_thinking(events: list[Event], container) -> None:
    for ev in events:
        line = describe(ev)
        if line:
            container.markdown(line)


def run_and_render(gen, prior_events: list[Event] | None = None) -> None:
    """Consume the agent's event stream and update the UI live."""
    events = list(prior_events or [])
    answer, paused = None, False
    with st.chat_message("assistant", avatar="🧭"):
        status = st.status("Thinking…", expanded=True)
        render_thinking(events, status)
        answer_ph = st.empty()
        live = ""
        for ev in gen:
            if ev.type == "token":
                live += ev.data["text"]
                answer_ph.markdown(live + "▌")
                continue
            events.append(ev)
            if ev.type in ("thought", "tool_call", "step_start", "step_done", "reflection"):
                live = ""
                answer_ph.empty()
            if ev.type == "answer":
                answer = ev.data["text"]
                answer_ph.markdown(answer)
            elif ev.type == "error":
                answer = f"⚠️ {ev.data['message']}"
                answer_ph.error(ev.data["message"])
            elif ev.type == "approval_required":
                paused = True
                answer_ph.empty()
                status.markdown(describe(ev))
                status.update(label="Waiting for your approval", state="running", expanded=True)
            else:
                line = describe(ev)
                if line:
                    status.markdown(line)
        n_tools = sum(e.type == "tool_call" for e in events)
        if not paused:
            status.update(label=f"Done · {n_tools} tool call{'s' * (n_tools != 1)}", state="complete", expanded=False)

    if paused:
        st.session_state.partial = events
        st.rerun()
    st.session_state.partial = []
    if answer is not None:
        st.session_state.chat.append({"role": "assistant", "content": answer, "events": events})


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧭 Atlas")
    st.caption("An agentic AI built from scratch on a local LLM")

    probe = st.session_state.get("bundle")
    models = probe.llm.list_models() if probe else []
    if not probe:
        from agent.llm import OllamaLLM
        try:
            models = OllamaLLM().list_models()
        except Exception:
            models = []
    chat_models = [m for m in models if "embed" not in m] or [settings.chat_model]
    default_idx = chat_models.index(settings.chat_model) if settings.chat_model in chat_models else 0
    model = st.selectbox("Model", chat_models, index=default_idx)
    if not models:
        st.error(f"Can't reach Ollama at {settings.ollama_host}. Install it from ollama.com, then run:\n\n"
                 f"`ollama pull {settings.chat_model}`\n\n`ollama pull {settings.embed_model}`")

    st.subheader("Capabilities")
    planning = st.toggle("Planning (multi-step tasks)", value=True)
    reflection = st.toggle("Reflection (self-critique)", value=True)
    auto_recall = st.toggle("Auto-recall long-term memory", value=True)
    web = st.toggle("Web search tool", value=True)

    bundle = get_bundle(model, web)
    agent = bundle.agent
    agent.options = AgentOptions(planning=planning, reflection=reflection, auto_recall=auto_recall)

    with st.expander("📚 Knowledge base (RAG)"):
        uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md", "csv", "json", "py"],
                                   accept_multiple_files=True)
        if uploads and st.button("Ingest", type="primary"):
            settings.docs_dir.mkdir(parents=True, exist_ok=True)
            for f in uploads:
                path = settings.docs_dir / f.name
                path.write_bytes(f.getvalue())
                try:
                    with st.spinner(f"Embedding {f.name}…"):
                        n = bundle.rag.ingest_file(path)
                    st.success(f"{f.name}: {n} chunks")
                except Exception as e:
                    st.error(f"{f.name}: {e}")
        for src, n in bundle.rag.sources().items():
            c1, c2 = st.columns([4, 1])
            c1.caption(f"{src} · {n} chunks")
            if c2.button("✕", key=f"rm-{src}"):
                bundle.rag.remove(src)
                st.rerun()

    with st.expander("🧠 Long-term memory"):
        mems = bundle.long_term.all()
        if not mems:
            st.caption("Nothing remembered yet. Tell me something about yourself!")
        for m in mems:
            c1, c2 = st.columns([4, 1])
            c1.caption(m.text)
            if c2.button("✕", key=f"mem-{m.id}"):
                bundle.long_term.forget(m.id)
                st.rerun()
        if mems and st.button("Forget everything"):
            bundle.long_term.forget()
            st.rerun()

    with st.expander("🗒️ Short-term memory"):
        st.caption(f"{len(agent.memory.messages)} messages · ~{agent.memory.tokens()} / {agent.memory.token_budget} tokens")
        st.markdown(f"**Summary:** {agent.memory.summary or '_(none yet)_'}")

    with st.expander("📈 Observability"):
        totals = bundle.tracer.token_totals()
        c1, c2 = st.columns(2)
        c1.metric("Prompt tokens", totals["prompt_tokens"])
        c2.metric("Output tokens", totals["completion_tokens"])
        st.caption(f"{len(bundle.tracer.spans)} spans recorded")
        st.download_button("Download trace (JSONL)", bundle.tracer.export_jsonl() or "",
                           file_name=f"trace-{bundle.tracer.session_id}.jsonl")

    if st.button("🆕 New chat", use_container_width=True):
        agent.reset()
        st.session_state.chat, st.session_state.partial = [], []
        st.rerun()


# ---------------------------------------------------------------- main chat
st.header("Chat with Atlas")
if not st.session_state.chat:
    st.info("Try: *What is 23*47 + sqrt(144)?* · *Remember that my favourite language is Python* · "
            "*What day is it?* · *Search the web for the latest Python release and write a summary to notes.md*")

for msg in st.session_state.chat:
    with st.chat_message(msg["role"], avatar="🧭" if msg["role"] == "assistant" else "🧑"):
        if msg.get("events"):
            steps = [e for e in msg["events"] if describe(e)]
            if steps:
                with st.expander(f"Agent thinking · {len(steps)} steps"):
                    render_thinking(msg["events"], st)
        st.markdown(msg["content"])

pending = agent.pending_approval
if pending:
    with st.chat_message("assistant", avatar="🧭"):
        with st.expander("Agent thinking so far", expanded=False):
            render_thinking(st.session_state.partial, st)
        st.warning(f"The agent wants to run **`{pending.name}`**. Allow it?")
        st.json(pending.arguments)
        c1, c2, _ = st.columns([1, 1, 4])
        approve = c1.button("✅ Approve", type="primary")
        deny = c2.button("❌ Deny")
    if approve or deny:
        run_and_render(agent.resume(approve), st.session_state.partial)
        st.rerun()

prompt = st.chat_input("Ask anything…", disabled=bool(pending))
if prompt:
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)
    run_and_render(agent.run(prompt))
    st.rerun()
