from conftest import FakeLLM, fake_embed, text_reply

from agent.jsonutil import extract_json
from agent.memory import ConversationMemory, LongTermMemory
from agent.rag import RAG, chunk_text
from agent.vectorstore import VectorStore


def test_vectorstore_cosine_ranking():
    vs = VectorStore()
    vs.add("c", ["a", "b", "c"], [[1, 0], [0, 1], [0.9, 0.1]], [{"source": "s1"}, {"source": "s2"}, {"source": "s1"}])
    hits = vs.search("c", [1, 0], k=2)
    assert [h.text for h in hits] == ["a", "c"]
    assert vs.sources("c") == {"s1": 2, "s2": 1}
    assert vs.delete("c", where_source="s1") == 2
    assert vs.search("other", [1, 0]) == []


def test_chunking_overlap_and_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, size=400, overlap=80)
    assert len(chunks) > 3
    assert all(len(c) <= 400 + 80 + 10 for c in chunks)
    assert "Paragraph 9" in chunks[-1]
    assert chunk_text("") == []


def test_long_term_memory_recall_and_dedup():
    ltm = LongTermMemory(VectorStore(), fake_embed)
    ltm.remember("The user's favourite language is Python")
    ltm.remember("The user's favourite language is Python")  # duplicate is skipped
    ltm.remember("The user lives in Hyderabad")
    assert len(ltm.all()) == 2
    hits = ltm.recall("what is my favourite language", k=1, min_score=0.1)
    assert "Python" in hits[0].text


def test_rag_ingest_and_search(tmp_path):
    doc = tmp_path / "policy.md"
    doc.write_text("Refunds are allowed within 30 days of purchase.\n\nShipping takes 5 business days.")
    rag = RAG(VectorStore(), fake_embed)
    assert rag.ingest_file(doc) >= 1
    assert rag.ingest_file(doc) >= 1               # re-ingest replaces, no duplicates
    assert rag.sources() == {"policy.md": 1}
    hits = rag.search("how many days for refunds", min_score=0.0)
    assert hits and hits[0].metadata["source"] == "policy.md"


def test_short_term_summarization():
    mem = ConversationMemory(token_budget=50, keep_recent=2)
    for i in range(6):
        mem.add("user", f"question {i} " + "x" * 80)
        mem.add("assistant", f"answer {i} " + "y" * 80)
    llm = FakeLLM([text_reply("User asked six questions.")])
    folded = mem.summarize(llm)
    assert folded == 10 and len(mem.messages) == 2
    assert mem.summary == "User asked six questions."


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure! ```json\n{"steps": ["x"]}\n``` done') == {"steps": ["x"]}
    assert extract_json('Here: {"ok": false, "issues": "a } b"} thanks') == {"ok": False, "issues": "a } b"}
    assert extract_json("no json") is None


def test_default_chunking_keeps_a_section_together():
    from config import settings
    section = "PROFESSIONAL EXPERIENCE\n\nAI Engineer, Acme Corp, Jul 2023 - Present\n\n" + "\n\n".join(
        f"- Built system {i} " + "detail " * 30 for i in range(8))
    assert 1500 < len(section) < settings.chunk_size
    chunks = chunk_text(section + "\n\nEDUCATION\n\n" + "course " * 300, settings.chunk_size, settings.chunk_overlap)
    assert "Jul 2023 - Present" in chunks[0] and "Built system 7" in chunks[0]
