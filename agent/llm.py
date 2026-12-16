"""Fundamental 1: LLM abstraction.

Talks to Ollama through the official `ollama` Python client (which wraps the REST API):
  client.chat(model, messages, tools?, stream, format?, options)  -> POST /api/chat
  client.embed(model, input=[...])                                -> POST /api/embed
  client.list()                                                   -> GET  /api/tags
Using the SDK (rather than raw HTTP) lets observability tools such as OpenLIT
auto-instrument every call for latency / token / cost tracking.

Gives the rest of the code:
  * chat()        - one-shot completion (optionally JSON-constrained)
  * chat_stream() - token streaming that also collects tool calls
  * embed()       - text embeddings for memory / RAG
  * retries with exponential backoff on connection errors
Everything else depends only on this interface, so swapping providers
(OpenAI, Anthropic, vLLM...) means rewriting just this file.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import httpx
import ollama

from config import settings


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _parse_tool_calls(raw: Any) -> list[ToolCall]:
    calls = []
    for tc in raw or []:
        fn = tc.get("function", {})
        args = fn.get("arguments") or {}
        if isinstance(args, str):  # some models return arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if fn.get("name"):
            calls.append(ToolCall(fn["name"], dict(args)))
    return calls


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    def __init__(self, model: str | None = None, embed_model: str | None = None, host: str | None = None):
        self.model = model or settings.chat_model
        self.embed_model = embed_model or settings.embed_model
        self.host = (host or settings.ollama_host).rstrip("/")
        self.client = ollama.Client(host=self.host, timeout=settings.llm_timeout)

    # ---------- transport + resilience ----------
    def _call(self, fn: Callable[[], Any], model: str) -> Any:
        """Run an SDK call with retries, translating SDK errors into LLMError."""
        delay = 1.0
        for attempt in range(settings.llm_retries):
            try:
                return fn()
            except ollama.ResponseError as e:
                if e.status_code == 404 and "not found" in str(e.error).lower():
                    raise LLMError(f"Model '{model}' is not installed. Run: ollama pull {model}") from e
                raise LLMError(f"Ollama error {e.status_code}: {str(e.error)[:300]}") from e
            except (ConnectionError, httpx.TransportError) as e:  # connect errors, timeouts
                if attempt == settings.llm_retries - 1:
                    raise LLMError(f"Ollama unreachable at {self.host} ({type(e).__name__}). Is `ollama serve` running?") from e
                time.sleep(delay)
                delay *= 2

    def _chat_kwargs(self, messages, tools, stream, json_mode=False) -> dict:
        kwargs = {"model": self.model, "messages": messages, "stream": stream,
                  "options": {"temperature": settings.temperature, "num_ctx": settings.num_ctx}}
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["format"] = "json"
        return kwargs

    @staticmethod
    def _tool_calls(msg: Any) -> list[ToolCall]:
        return _parse_tool_calls([tc.model_dump() for tc in (msg.tool_calls or [])])

    # ---------- chat ----------
    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> LLMResponse:
        resp = self._call(lambda: self.client.chat(**self._chat_kwargs(messages, tools, False, json_mode)), self.model)
        return LLMResponse(content=resp.message.content or "", tool_calls=self._tool_calls(resp.message),
                           prompt_tokens=resp.prompt_eval_count or 0, completion_tokens=resp.eval_count or 0)

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None) -> Iterator[str | LLMResponse]:
        """Yields text chunks as they arrive, then a final LLMResponse with the full result."""
        def open_stream():
            # The SDK connects lazily, so pull the first chunk inside the retry wrapper.
            it = iter(self.client.chat(**self._chat_kwargs(messages, tools, True)))
            first = next(it, None)
            return it if first is None else itertools.chain([first], it)

        stream = self._call(open_stream, self.model)
        final = LLMResponse()
        try:
            for chunk in stream:
                text = chunk.message.content or ""
                if text:
                    final.content += text
                    yield text
                final.tool_calls.extend(self._tool_calls(chunk.message))
                if chunk.done:
                    final.prompt_tokens = chunk.prompt_eval_count or 0
                    final.completion_tokens = chunk.eval_count or 0
        except ollama.ResponseError as e:
            raise LLMError(str(e.error)) from e
        yield final

    # ---------- embeddings ----------
    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._call(lambda: self.client.embed(model=self.embed_model, input=texts), self.embed_model)
        return [list(v) for v in resp.embeddings]

    def list_models(self) -> list[str]:
        try:
            probe = ollama.Client(host=self.host, timeout=3)
            return sorted(m.model for m in probe.list().models if m.model)
        except Exception:
            return []
