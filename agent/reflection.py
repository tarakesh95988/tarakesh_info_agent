"""Fundamental 8: Reflection (self-critique).

Before an answer is shown, the model reviews its own draft against the
request and the evidence the tools gathered. If it finds problems, it revises.
This catches unanswered questions and unsupported claims, at the cost of extra LLM calls.
"""
from __future__ import annotations

from config import settings

from .jsonutil import extract_json
from .prompts import REFLECTION_PROMPT, REVISE_PROMPT


class Reflector:
    def __init__(self, llm):
        self.llm = llm

    @staticmethod
    def worth_reflecting(answer: str, evidence: list[str]) -> bool:
        # Skip chit-chat: reflect only when tools were used or the answer is substantial.
        return bool(evidence) or len(answer) > 400

    def critique(self, request: str, evidence: list[str], answer: str) -> tuple[bool, str]:
        prompt = REFLECTION_PROMPT.format(request=request, evidence=self._ev(evidence), answer=answer)
        data = extract_json(self.llm.chat([{"role": "user", "content": prompt}], json_mode=True).content) or {}
        ok = data.get("ok", True)
        if isinstance(ok, str):
            ok = ok.lower() != "false"
        return bool(ok), str(data.get("issues", "")).strip()

    def revise(self, request: str, evidence: list[str], answer: str, issues: str) -> str:
        prompt = REVISE_PROMPT.format(issues=issues, request=request, evidence=self._ev(evidence), answer=answer)
        return self.llm.chat([{"role": "user", "content": prompt}]).content.strip() or answer

    @staticmethod
    def _ev(evidence: list[str]) -> str:
        # Must see as much as the answering model saw, or it "corrects" answers using facts it was never shown.
        return "\n---\n".join(e[:settings.max_doc_output_chars] for e in evidence[-6:]) or "(none)"
