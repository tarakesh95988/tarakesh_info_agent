"""Fundamental 7: Planning (plan, then execute).

For complex, multi-part requests, a single ReAct loop tends to lose track.
The planner first decides whether a plan is needed (a cheap classifier), then
breaks the request into ordered steps. core.Agent runs each step through
its own tool loop and finally combines the results.
"""
from __future__ import annotations

from config import settings

from .jsonutil import extract_json
from .prompts import PLAN_CLASSIFIER_PROMPT, PLANNER_PROMPT

_MULTI_STEP_HINTS = (" and then ", " then ", " and write", " and save", " and compare", " compare ",
                     " research ", " step by step", " after that", " finally ", " summarize ", " and create")


class Planner:
    def __init__(self, llm):
        self.llm = llm

    def needs_plan(self, request: str) -> tuple[bool, str]:
        text = f" {request.lower()} "
        # Cheap pre-filter: skip the LLM call for short or obviously single-step requests.
        if len(request.split()) < 8 or not any(h in text for h in _MULTI_STEP_HINTS):
            return False, "simple request (heuristic)"
        r = self.llm.chat([{"role": "user", "content": PLAN_CLASSIFIER_PROMPT.format(request=request)}], json_mode=True)
        data = extract_json(r.content) or {}
        return bool(data.get("needs_plan")), str(data.get("reason", ""))

    def make_plan(self, request: str, tool_names: list[str]) -> list[str]:
        prompt = PLANNER_PROMPT.format(request=request, tools=", ".join(tool_names), max_steps=settings.max_plan_steps)
        r = self.llm.chat([{"role": "user", "content": prompt}], json_mode=True)
        data = extract_json(r.content)
        steps = data.get("steps") if isinstance(data, dict) else data if isinstance(data, list) else None
        steps = [str(s).strip() for s in (steps or []) if str(s).strip()]
        return steps[: settings.max_plan_steps]
