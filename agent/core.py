"""Fundamental 2: The agent loop. This is the heart of the system.

    user message
        |
        v
   [guardrails] -> [recall long-term memory] -> [plan?]
        |
        v   for each step (one step if there is no plan):
   +-> LLM (with tool schemas) --no tool calls--> step result
   |        | tool calls
   |        v
   |   [approval gate] -> run tool -> observation appended to messages
   +--------+
        |
        v
   [synthesize] -> [reflect/revise] -> [output guard] -> answer
        |
        v
   [update short-term memory, summarize if over budget]

The loop is a *generator of events*, so a UI can render each thought, tool
call and token as it happens. It is also *resumable*: when a tool needs
human approval, run() pauses and stores its state, and resume(approved) carries on.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

from config import settings

from . import guardrails
from .jsonutil import extract_json
from .llm import LLMResponse, ToolCall
from .memory import ConversationMemory, LongTermMemory
from .planner import Planner
from .prompts import (CONTEXT_TEMPLATE, DOCUMENTS_BLOCK, MEMORIES_BLOCK, STEP_PROMPT, SUMMARY_BLOCK, SYNTHESIZE_PROMPT,
                      SYSTEM_PROMPT)
from .reflection import Reflector
from .tools import ToolRegistry
from .tracing import Tracer


@dataclass
class Event:
    type: str  # guardrail|memory|plan|step_start|token|thought|tool_call|approval_required|tool_result|step_done|reflection|summarized|answer|error
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentOptions:
    planning: bool = True
    reflection: bool = True
    auto_recall: bool = True
    max_steps: int = settings.max_steps


@dataclass
class _TurnState:
    user_msg: str
    memories: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    planned: bool = False
    step_index: int = 0
    step_results: list[str] = field(default_factory=list)
    messages: list[dict] | None = None
    iterations: int = 0
    pending_calls: list[ToolCall] = field(default_factory=list)
    approval: bool | None = None
    evidence: list[str] = field(default_factory=list)


_PAUSED = object()


def parse_text_tool_call(content: str, tool_names: list[str]) -> list[ToolCall]:
    """Fallback for models that print a tool call as JSON text instead of using native tool calling."""
    if not content or ("{" not in content):
        return []
    data = extract_json(content.replace("<tool_call>", "").replace("</tool_call>", ""))
    items = data if isinstance(data, list) else [data]
    calls = []
    for d in items:
        if not isinstance(d, dict):
            continue
        d = d.get("function", d)
        name = d.get("name")
        args = d.get("arguments", d.get("parameters", {}))
        if name in tool_names and isinstance(args, dict):
            calls.append(ToolCall(name, args))
    return calls


class Agent:
    def __init__(self, llm, registry: ToolRegistry, memory: ConversationMemory | None = None,
                 long_term: LongTermMemory | None = None, tracer: Tracer | None = None,
                 options: AgentOptions | None = None, rag=None):
        self.llm = llm
        self.rag = rag
        self.registry = registry
        self.memory = memory or ConversationMemory(settings.short_term_token_budget)
        self.long_term = long_term
        self.tracer = tracer or Tracer(persist=False)
        self.options = options or AgentOptions()
        self.planner = Planner(llm)
        self.reflector = Reflector(llm)
        self.state: _TurnState | None = None

    # ------------------------------------------------------------------ public API
    @property
    def pending_approval(self) -> ToolCall | None:
        if self.state and self.state.pending_calls and self.state.approval is None:
            tool = self.registry.get(self.state.pending_calls[0].name)
            if guardrails.needs_approval(tool):
                return self.state.pending_calls[0]
        return None

    def run(self, user_msg: str) -> Iterator[Event]:
        self.tracer.new_turn()
        check = guardrails.check_input(user_msg)
        self.tracer.record("guardrail", "input", ok=check.ok, reason=check.reason, warning=check.warning)
        if not check.ok:
            yield Event("error", {"message": check.reason})
            return
        if check.warning:
            yield Event("guardrail", {"message": check.warning})

        st = self.state = _TurnState(user_msg=user_msg)

        # Long-term memory: recall relevant facts automatically
        if self.long_term and self.options.auto_recall:
            try:
                with self.tracer.span("memory", "recall") as sp:
                    hits = self.long_term.recall(user_msg, k=settings.memory_top_k, min_score=settings.memory_min_score)
                    st.memories = [h.text for h in hits]
                    sp["memories"] = st.memories
                if st.memories:
                    yield Event("memory", {"memories": st.memories})
            except Exception as e:  # memory is an enhancement and must never break the chat
                yield Event("guardrail", {"message": f"Memory recall skipped: {e}"})

        # Planning
        st.steps = [user_msg]
        if self.options.planning:
            try:
                with self.tracer.span("plan", "classify") as sp:
                    needed, reason = self.planner.needs_plan(user_msg)
                    sp.update(needs_plan=needed, reason=reason)
                if needed:
                    with self.tracer.span("plan", "make_plan") as sp:
                        steps = self.planner.make_plan(user_msg, self.registry.names())
                        sp["steps"] = steps
                    if len(steps) > 1:
                        st.steps, st.planned = steps, True
                        yield Event("plan", {"steps": steps})
            except Exception as e:
                yield Event("guardrail", {"message": f"Planning skipped: {e}"})

        yield from self._drive()

    def resume(self, approved: bool) -> Iterator[Event]:
        if not self.state or not self.state.pending_calls:
            return
        self.state.approval = approved
        self.tracer.record("guardrail", "approval", tool=self.state.pending_calls[0].name, approved=approved)
        yield from self._drive()

    def reset(self) -> None:
        self.memory.clear()
        self.state = None

    # ------------------------------------------------------------------ orchestration
    def _documents_block(self) -> str:
        """Tell the model which documents are ingested, so it searches them instead of asking the user."""
        if self.rag is None:
            return ""
        try:
            sources = self.rag.sources()
        except Exception:  # the document list is a hint and must never break the chat
            return ""
        if not sources:
            return ""
        return DOCUMENTS_BLOCK.format(documents="\n".join(f"- {s} ({n} chunks)" for s, n in sources.items()))

    def _base_messages(self, st: _TurnState) -> list[dict]:
        summary = SUMMARY_BLOCK.format(summary=self.memory.summary) if self.memory.summary else ""
        memories = MEMORIES_BLOCK.format(memories="\n".join(f"- {m}" for m in st.memories)) if st.memories else ""
        system = CONTEXT_TEMPLATE.format(system=SYSTEM_PROMPT, now=datetime.now().strftime("%Y-%m-%d %H:%M (%A)"),
                                         documents=self._documents_block(), summary=summary, memories=memories)
        return [{"role": "system", "content": system}, *self.memory.messages]

    def _drive(self) -> Iterator[Event]:
        st = self.state
        try:
            while st.step_index < len(st.steps):
                if st.messages is None:
                    step = st.steps[st.step_index]
                    if st.planned:
                        yield Event("step_start", {"index": st.step_index + 1, "step": step})
                        prompt = STEP_PROMPT.format(
                            goal=st.user_msg, index=st.step_index + 1, step=step,
                            plan="\n".join(f"{i}. {s}" for i, s in enumerate(st.steps, 1)),
                            done="\n".join(f"Step {i}: {r}" for i, r in enumerate(st.step_results, 1)) or "(none yet)")
                    else:
                        prompt = st.user_msg
                    st.messages = [*self._base_messages(st), {"role": "user", "content": prompt}]
                    st.iterations = 0

                result = yield from self._tool_loop(st)
                if result is _PAUSED:
                    return  # waiting for human approval; resume() continues from here
                st.step_results.append(result)
                if st.planned:
                    yield Event("step_done", {"index": st.step_index + 1, "result": result})
                st.step_index += 1
                st.messages = None

            answer = st.step_results[-1] if not st.planned else (yield from self._synthesize(st))
            answer = yield from self._reflect(st, answer)
            answer = guardrails.check_output(answer)

            self.memory.add("user", st.user_msg)
            self.memory.add("assistant", answer)
            if self.memory.needs_summary():
                with self.tracer.span("memory", "summarize") as sp:
                    sp["folded"] = n = self.memory.summarize(self.llm)
                if n:
                    yield Event("summarized", {"count": n, "summary": self.memory.summary})

            yield Event("answer", {"text": answer, "tokens": self.tracer.token_totals()})
            self.state = None
        except Exception as e:
            self.tracer.record("error", type(e).__name__, message=str(e))
            self.state = None
            yield Event("error", {"message": f"{type(e).__name__}: {e}"})

    # ------------------------------------------------------------------ ReAct tool loop
    def _tool_loop(self, st: _TurnState) -> Iterator[Event]:
        """Reason -> act -> observe until the model answers without tools. Returns the answer or _PAUSED."""
        tool_schemas = self.registry.schemas()
        while True:
            # 1) execute any pending tool calls (possibly after a resume)
            while st.pending_calls:
                call = st.pending_calls[0]
                tool = self.registry.get(call.name)
                if guardrails.needs_approval(tool) and st.approval is None:
                    yield Event("approval_required", {"name": call.name, "arguments": call.arguments})
                    return _PAUSED
                if guardrails.needs_approval(tool) and st.approval is False:
                    ok, output, ms = False, "The user DENIED permission for this action. Do not retry it; tell the user or try another approach.", 0.0
                else:
                    t0 = time.perf_counter()
                    res = self.registry.dispatch(call.name, call.arguments)
                    ms = (time.perf_counter() - t0) * 1000
                    ok, output = res.ok, guardrails.sanitize_tool_output(call.name, res.output)
                st.approval = None
                st.pending_calls.pop(0)
                self.tracer.record("tool", call.name, ms, arguments=call.arguments, ok=ok, output=output[:2000])
                if ok:
                    st.evidence.append(f"[{call.name}] {output}")
                st.messages.append({"role": "tool", "tool_name": call.name,
                                    "content": guardrails.wrap_untrusted(call.name, output)})
                yield Event("tool_result", {"name": call.name, "ok": ok, "output": output, "duration_ms": round(ms, 1)})

            # 2) loop limit guardrail
            if st.iterations >= self.options.max_steps:
                self.tracer.record("guardrail", "max_steps", limit=self.options.max_steps)
                yield Event("guardrail", {"message": f"Step limit ({self.options.max_steps}) reached; answering with what I have."})
                st.messages.append({"role": "user", "content": "You have reached the tool-use limit. Answer now using the information gathered so far."})
                resp = yield from self._call_llm(st.messages, tools=None)
                return resp.content.strip()

            # 3) reason: ask the LLM what to do next
            st.iterations += 1
            resp = yield from self._call_llm(st.messages, tools=tool_schemas)
            calls = resp.tool_calls or parse_text_tool_call(resp.content, self.registry.names())
            if not calls:
                return resp.content.strip()

            # 4) act: record the assistant's tool request and queue the calls
            thought = resp.content.strip() if resp.tool_calls else ""
            if thought:
                yield Event("thought", {"text": thought})
            st.messages.append({"role": "assistant", "content": thought,
                                "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
            for c in calls:
                yield Event("tool_call", {"name": c.name, "arguments": c.arguments})
            st.pending_calls = list(calls)

    def _call_llm(self, messages: list[dict], tools: list[dict] | None) -> Iterator[Event]:
        """Streams tokens as events and returns the final LLMResponse."""
        final = LLMResponse()
        with self.tracer.span("llm", "chat", model=getattr(self.llm, "model", "?"), n_messages=len(messages),
                              with_tools=bool(tools)) as sp:
            for item in self.llm.chat_stream(messages, tools=tools):
                if isinstance(item, LLMResponse):
                    final = item
                else:
                    yield Event("token", {"text": item})
            sp.update(prompt_tokens=final.prompt_tokens, completion_tokens=final.completion_tokens,
                      tool_calls=[c.name for c in final.tool_calls], content=final.content[:500])
        return final

    # ------------------------------------------------------------------ post-processing
    def _synthesize(self, st: _TurnState) -> Iterator[Event]:
        results = "\n\n".join(f"Step {i} ({s}):\n{r}" for i, (s, r) in enumerate(zip(st.steps, st.step_results), 1))
        msgs = [*self._base_messages(st), {"role": "user", "content": SYNTHESIZE_PROMPT.format(goal=st.user_msg, results=results)}]
        resp = yield from self._call_llm(msgs, tools=None)
        return resp.content.strip()

    def _reflect(self, st: _TurnState, answer: str) -> Iterator[Event]:
        if not self.options.reflection or not self.reflector.worth_reflecting(answer, st.evidence):
            return answer
        try:
            with self.tracer.span("reflection", "critique") as sp:
                ok, issues = self.reflector.critique(st.user_msg, st.evidence, answer)
                sp.update(ok=ok, issues=issues)
            if ok or not issues:
                yield Event("reflection", {"ok": True, "issues": ""})
                return answer
            with self.tracer.span("reflection", "revise"):
                revised = self.reflector.revise(st.user_msg, st.evidence, answer, issues)
            yield Event("reflection", {"ok": False, "issues": issues, "revised": True})
            return revised
        except Exception as e:
            yield Event("guardrail", {"message": f"Reflection skipped: {e}"})
            return answer
