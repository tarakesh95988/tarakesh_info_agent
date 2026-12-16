"""Assemble the tool registry. Tool modules receive their dependencies (memory, RAG, paths) explicitly."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import settings

from . import calculator, datetime_tool, files, memory_tools, rag_tools, web_search
from .registry import Tool, ToolRegistry, ToolResult

__all__ = ["Tool", "ToolRegistry", "ToolResult", "ToolDeps", "build_registry"]


@dataclass
class ToolDeps:
    long_term: Any = None
    rag: Any = None
    workspace_dir: Path = field(default_factory=lambda: settings.workspace_dir)


def build_registry(deps: ToolDeps, enable_web: bool = True) -> ToolRegistry:
    registry = ToolRegistry()
    modules = [calculator, datetime_tool, files, memory_tools, rag_tools]
    if enable_web:
        modules.append(web_search)
    for module in modules:
        module.register(registry, deps)
    return registry
