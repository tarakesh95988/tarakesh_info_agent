"""Wire everything together: one place that builds a fully featured agent."""
from __future__ import annotations

from dataclasses import dataclass

from config import settings

from .core import Agent, AgentOptions
from .llm import OllamaLLM
from .memory import ConversationMemory, LongTermMemory
from .rag import RAG
from .tools import ToolDeps, build_registry
from .tracing import Tracer
from .vectorstore import VectorStore


@dataclass
class AgentBundle:
    agent: Agent
    llm: OllamaLLM
    store: VectorStore
    long_term: LongTermMemory
    rag: RAG
    tracer: Tracer


def build_agent(model: str | None = None, options: AgentOptions | None = None, enable_web: bool = True) -> AgentBundle:
    llm = OllamaLLM(model=model)
    store = VectorStore(settings.db_path)
    long_term = LongTermMemory(store, llm.embed)
    rag = RAG(store, llm.embed)
    registry = build_registry(ToolDeps(long_term=long_term, rag=rag, workspace_dir=settings.workspace_dir), enable_web)
    tracer = Tracer()
    agent = Agent(llm, registry, ConversationMemory(settings.short_term_token_budget), long_term, tracer,
                  options or AgentOptions(), rag=rag)
    return AgentBundle(agent, llm, store, long_term, rag, tracer)
