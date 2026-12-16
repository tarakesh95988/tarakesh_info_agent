"""Central configuration. Every value can be overridden with an AGENT_* env var or a .env file.

(Plain dataclass instead of pydantic-settings: no compiled dependencies needed.)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Settings:
    # --- LLM ---
    ollama_host: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"
    temperature: float = 0.2
    llm_retries: int = 3
    llm_timeout: int = 300               # seconds; local models can be slow on CPU
    num_ctx: int = 8192                  # context window; Ollama silently drops the prompt start beyond it

    # --- Agent loop / guardrails ---
    max_steps: int = 8                   # max reason->act iterations per (sub)task
    max_input_chars: int = 8000
    max_tool_output_chars: int = 4000
    max_doc_output_chars: int = 10000    # search_documents results (~2.5k tokens; fits num_ctx)
    max_plan_steps: int = 5

    # --- Memory ---
    short_term_token_budget: int = 3000  # older turns are summarized beyond this
    memory_top_k: int = 3
    memory_min_score: float = 0.55

    # --- RAG ---
    chunk_size: int = 2000               # big enough to keep a whole section (e.g. one job entry) together
    chunk_overlap: int = 300
    rag_top_k: int = 4

    # --- Observability (OpenLIT) ---
    openlit_enabled: bool = False
    otlp_endpoint: str = "http://127.0.0.1:4318"   # OpenLIT / OTel collector; empty -> console
    openlit_environment: str = "development"
    openlit_capture_content: bool = True           # record prompts/completions in spans
    openlit_pricing_json: Path = field(default=ROOT / "data" / "pricing.json")

    # --- Paths ---
    data_dir: Path = field(default=ROOT / "data")
    docs_dir: Path = field(default=ROOT / "data" / "docs")
    workspace_dir: Path = field(default=ROOT / "workspace")
    traces_dir: Path = field(default=ROOT / "traces")
    db_path: Path = field(default=ROOT / "data" / "agent.db")

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(ROOT / ".env")
        s = cls()
        for f in fields(cls):
            raw = os.environ.get(f"AGENT_{f.name.upper()}")
            if raw is None:
                continue
            current = getattr(s, f.name)
            if isinstance(current, bool):
                value = raw.lower() in ("1", "true", "yes")
            elif isinstance(current, (int, float)):
                value = type(current)(raw)
            elif isinstance(current, Path):
                value = Path(raw)
            else:
                value = raw
            setattr(s, f.name, value)
        return s


settings = Settings.from_env()
