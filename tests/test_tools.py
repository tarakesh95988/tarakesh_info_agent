import pytest

from agent.guardrails import safe_path
from agent.tools import ToolDeps, ToolRegistry, build_registry
from agent.tools.calculator import safe_eval


def test_schema_generated_from_signature_and_docstring():
    reg = ToolRegistry()

    @reg.tool
    def greet(name: str, times: int = 1, loud: bool = False) -> str:
        """Greet someone.

        Args:
            name: Who to greet.
            times: How many times.
        """
        return ("HI " if loud else "hi ") * times + name

    fn = reg.get("greet").schema["function"]
    assert fn["description"] == "Greet someone."
    assert fn["parameters"]["required"] == ["name"]
    assert fn["parameters"]["properties"]["times"] == {"type": "integer", "description": "How many times."}
    assert fn["parameters"]["properties"]["loud"]["type"] == "boolean"


def test_dispatch_coerces_and_captures_errors():
    reg = ToolRegistry()

    @reg.tool
    def double(x: int) -> str:
        """Double."""
        return str(x * 2)

    @reg.tool
    def boom() -> str:
        """Fails."""
        raise ValueError("nope")

    assert reg.dispatch("double", {"x": "21"}).output == "42"          # "21" coerced to int
    assert not reg.dispatch("double", {}).ok                            # missing arg
    assert "Unknown tool" in reg.dispatch("nope", {}).output
    r = reg.dispatch("boom", {})
    assert not r.ok and "ValueError: nope" in r.output


@pytest.mark.parametrize("expr,expected", [
    ("23*47 + sqrt(144)", 1093), ("2^10", 1024), ("(1+2)*3/4", 2.25), ("round(pi, 2)", 3.14), ("-5 % 3", 1),
])
def test_calculator(expr, expected):
    assert safe_eval(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "().__class__", "9**99999", "a+1"])
def test_calculator_rejects_unsafe(expr):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expr)


def test_safe_path_blocks_escape(tmp_path):
    assert safe_path(tmp_path, "notes/a.md") == (tmp_path / "notes" / "a.md").resolve()
    for bad in ["../config.py", "..\\..\\x", "/etc/passwd", "C:/Windows/win.ini"]:
        with pytest.raises(PermissionError):
            safe_path(tmp_path, bad)


def test_file_tools_roundtrip_and_flags(tmp_path):
    reg = build_registry(ToolDeps(workspace_dir=tmp_path), enable_web=False)
    assert reg.get("write_file").requires_approval
    assert not reg.get("read_file").requires_approval
    assert reg.dispatch("write_file", {"path": "a.txt", "content": "hello"}).ok
    assert reg.dispatch("read_file", {"path": "a.txt"}).output == "hello"
    assert "a.txt" in reg.dispatch("list_files", {}).output
    assert "outside the sandbox" in reg.dispatch("read_file", {"path": "../secret"}).output


def test_search_documents_returns_hits_in_reading_order_and_long_results_fit(tmp_path):
    from conftest import fake_embed

    from agent import guardrails
    from agent.rag import RAG
    from agent.tools import ToolDeps, build_registry
    from agent.vectorstore import VectorStore
    doc = tmp_path / "cv.md"
    doc.write_text("\n\n".join(f"Section {i} experience " + "detail " * 300 for i in range(4)), encoding="utf-8")
    rag = RAG(VectorStore(), fake_embed)
    rag.ingest_file(doc)
    reg = build_registry(ToolDeps(rag=rag, workspace_dir=tmp_path), enable_web=False)
    out = reg.dispatch("search_documents", {"query": "Section 3 experience"}).output
    chunk_ids = [int(x) for x in __import__("re").findall(r"\(chunk (\d+),", out)]
    assert chunk_ids == sorted(chunk_ids)
    assert len(guardrails.sanitize_tool_output("search_documents", "x" * 9000)) == 9000   # under the doc limit
    assert "truncated" in guardrails.sanitize_tool_output("calculator", "x" * 9000)      # other tools keep 4000
