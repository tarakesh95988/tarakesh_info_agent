"""Integration tests: real HTTP client + real Streamlit app against a fake Ollama server."""
from pathlib import Path

import pytest
from fake_ollama import start

from agent.core import Agent, AgentOptions
from agent.llm import LLMError, LLMResponse, OllamaLLM
from agent.tools import ToolDeps, build_registry
from config import settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def server():
    s = start()
    yield s
    s.shutdown()


def host(server):
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_http_client_chat_stream_embed(server):
    llm = OllamaLLM(model="fake-model:latest", host=host(server))
    assert "fake-model:latest" in llm.list_models()
    assert llm.chat([{"role": "user", "content": "hi"}]).content == "Hello! I am a fake model."
    items = list(llm.chat_stream([{"role": "user", "content": "hi"}]))
    assert "".join(i for i in items if isinstance(i, str)) == "Hello! I am a fake model."
    assert isinstance(items[-1], LLMResponse) and items[-1].completion_tokens > 0
    assert len(llm.embed(["a", "b"])) == 2
    chat_bodies = [b for path, b in server.requests if path == "/api/chat"]
    assert chat_bodies and all(b["options"]["num_ctx"] == settings.num_ctx for b in chat_bodies)


def test_http_missing_model_and_unreachable(server):
    with pytest.raises(LLMError, match="ollama pull"):
        OllamaLLM(model="missing", host=host(server)).chat([{"role": "user", "content": "x"}])
    assert OllamaLLM(host="http://127.0.0.1:9").list_models() == []


def test_agent_over_http_tool_roundtrip(server, tmp_path):
    llm = OllamaLLM(model="fake-model:latest", host=host(server))
    agent = Agent(llm, build_registry(ToolDeps(workspace_dir=tmp_path), enable_web=False),
                  options=AgentOptions(planning=False, reflection=False))
    events = list(agent.run("please calc 23*47 + sqrt(144)"))
    assert [e.data["output"] for e in events if e.type == "tool_result"] == ["23*47 + sqrt(144) = 1093"]
    assert events[-1].data["text"] == "The answer is 1093."
    # the tool schemas and the tool result went over the wire in Ollama's format
    chat_bodies = [b for p, b in server.requests if p == "/api/chat"]
    assert any(t["function"]["name"] == "calculator" for t in chat_bodies[-2]["tools"])
    assert chat_bodies[-1]["messages"][-1]["role"] == "tool"


def test_streamlit_app_end_to_end(server, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    import config
    monkeypatch.setattr(config.settings, "ollama_host", host(server))
    monkeypatch.setattr(config.settings, "chat_model", "fake-model:latest")
    monkeypatch.setattr(config.settings, "db_path", tmp_path / "agent.db")
    monkeypatch.setattr(config.settings, "traces_dir", tmp_path / "traces")
    monkeypatch.setattr(config.settings, "workspace_dir", tmp_path / "ws")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception, at.exception
    assert not at.error  # Ollama reachable, so no connection error banner
    at.chat_input[0].set_value("calc 23*47 + sqrt(144) for me").run()
    assert not at.exception, at.exception
    assert "The answer is 1093." in [m.value for m in at.markdown]
    assert at.session_state.chat[-1]["content"] == "The answer is 1093."
    assert any(e.type == "tool_call" for e in at.session_state.chat[-1]["events"])
