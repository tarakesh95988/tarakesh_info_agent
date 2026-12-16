import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib  # noqa: E402

from agent.llm import LLMResponse, ToolCall  # noqa: E402


def fake_embed(texts):
    """Deterministic bag-of-words embedding: texts sharing words get similar vectors."""
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in t.lower().replace(".", " ").replace("?", " ").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        out.append(v)
    return out


class FakeLLM:
    """Scripted LLM: each call to chat/chat_stream pops the next LLMResponse from the script."""
    model = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def _next(self, messages, tools=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.script.pop(0) if self.script else LLMResponse(content="(no more script)")

    def chat(self, messages, tools=None, json_mode=False):
        return self._next(messages, tools)

    def chat_stream(self, messages, tools=None):
        r = self._next(messages, tools)
        if r.content:
            yield r.content
        yield r

    def embed(self, texts):
        return fake_embed(texts)


def tool_reply(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name, args)])


def text_reply(text):
    return LLMResponse(content=text)
