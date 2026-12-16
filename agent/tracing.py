"""Fundamental 10: Observability.

Every LLM call, tool call, plan, reflection and guardrail decision is recorded
as a Span. Spans are appended to a JSONL file per session (./traces) so runs
can be inspected and debugged after the fact, and are also kept in memory
for the UI's trace download.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from config import settings


@dataclass
class Span:
    kind: str                 # llm | tool | plan | reflection | guardrail | memory | rag
    name: str
    data: dict[str, Any] = field(default_factory=dict)
    start: float = field(default_factory=time.time)
    duration_ms: float = 0.0
    turn_id: str = ""


class Tracer:
    def __init__(self, session_id: str | None = None, directory: Path | None = None, persist: bool = True):
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.spans: list[Span] = []
        self.turn_id = ""
        self.path = None
        if persist:
            directory = directory or settings.traces_dir
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"{self.session_id}.jsonl"

    def new_turn(self) -> str:
        self.turn_id = uuid.uuid4().hex[:8]
        return self.turn_id

    def record(self, kind: str, name: str, duration_ms: float = 0.0, **data: Any) -> Span:
        span = Span(kind=kind, name=name, data=data, duration_ms=round(duration_ms, 1), turn_id=self.turn_id)
        self.spans.append(span)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(span), default=str) + "\n")
        return span

    @contextmanager
    def span(self, kind: str, name: str, **data: Any) -> Iterator[dict]:
        """Times a block. Callers can add results to the yielded dict."""
        extra: dict[str, Any] = {}
        t0 = time.perf_counter()
        try:
            yield extra
        finally:
            self.record(kind, name, (time.perf_counter() - t0) * 1000, **data, **extra)

    def export_jsonl(self) -> str:
        return "\n".join(json.dumps(asdict(s), default=str) for s in self.spans)

    def token_totals(self) -> dict[str, int]:
        p = sum(s.data.get("prompt_tokens", 0) for s in self.spans if s.kind == "llm")
        c = sum(s.data.get("completion_tokens", 0) for s in self.spans if s.kind == "llm")
        return {"prompt_tokens": p, "completion_tokens": c}
