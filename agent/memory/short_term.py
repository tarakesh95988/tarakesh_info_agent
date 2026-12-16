"""Fundamental 4: Short-term (working) memory.

LLMs are stateless, so the agent re-sends the conversation every turn. Context
windows are finite, so this class keeps recent turns verbatim and, once a
token budget is exceeded, folds the oldest turns into a rolling summary
written by the LLM itself.
"""
from __future__ import annotations

from agent.prompts import SUMMARIZE_PROMPT


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)  # ~4 chars/token is a good-enough heuristic for English


class ConversationMemory:
    def __init__(self, token_budget: int = 3000, keep_recent: int = 4):
        self.token_budget = token_budget
        self.keep_recent = keep_recent  # always keep at least this many recent messages verbatim
        self.messages: list[dict] = []  # only user / assistant final turns, no tool traffic
        self.summary: str = ""

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def tokens(self) -> int:
        return sum(estimate_tokens(m["content"]) for m in self.messages) + estimate_tokens(self.summary)

    def needs_summary(self) -> bool:
        return self.tokens() > self.token_budget and len(self.messages) > self.keep_recent

    def summarize(self, llm) -> int:
        """Compress the oldest messages into the summary. Returns how many messages were folded."""
        if not self.needs_summary():
            return 0
        cut = len(self.messages) - self.keep_recent
        cut -= cut % 2  # fold whole user/assistant pairs
        if cut <= 0:
            return 0
        old, self.messages = self.messages[:cut], self.messages[cut:]
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
        prompt = SUMMARIZE_PROMPT.format(summary=self.summary or "(none)", messages=transcript)
        self.summary = llm.chat([{"role": "user", "content": prompt}]).content.strip()
        return len(old)

    def clear(self) -> None:
        self.messages.clear()
        self.summary = ""
