"""Fundamental 3: Tools.

A tool is just a Python function. The @registry.tool decorator turns it into
something an LLM can call by generating a JSON schema from:
  * the function name            -> tool name
  * the docstring's first part   -> tool description
  * type hints                   -> parameter types
  * the docstring's "Args:" block -> parameter descriptions
  * parameters without defaults  -> required
dispatch() runs a call safely: argument validation and coercion, exceptions turned
into error observations the model can read and recover from.
"""
from __future__ import annotations

import inspect
import re
import typing
from dataclasses import dataclass
from typing import Any, Callable

_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    parameters: dict
    requires_approval: bool = False

    @property
    def schema(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class ToolResult:
    ok: bool
    output: str


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    doc = inspect.cleandoc(doc or "")
    parts = re.split(r"\n\s*Args:\s*\n", doc, maxsplit=1)
    description = parts[0].strip()
    params: dict[str, str] = {}
    if len(parts) > 1:
        for line in parts[1].splitlines():
            m = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)", line)
            if m:
                params[m.group(1)] = m.group(2).strip()
    return description, params


def _json_type(annotation: Any) -> dict:
    origin = typing.get_origin(annotation)
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(args[0]) if args else {"type": "string"}
    if origin is typing.Literal:
        return {"type": "string", "enum": list(typing.get_args(annotation))}
    if origin in (list, tuple):
        item = typing.get_args(annotation)
        schema: dict = {"type": "array"}
        if item:
            schema["items"] = _json_type(item[0])
        return schema
    return {"type": _PY_TO_JSON.get(origin or annotation, "string")}


def build_schema(fn: Callable) -> tuple[str, dict]:
    description, arg_docs = _parse_docstring(fn.__doc__ or "")
    hints = typing.get_type_hints(fn)
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        prop = _json_type(hints.get(name, str))
        if name in arg_docs:
            prop["description"] = arg_docs[name]
        props[name] = prop
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return description, {"type": "object", "properties": props, "required": required}


def _coerce(value: Any, json_type: str) -> Any:
    """Small models often send numbers as strings, etc. Fix the common cases."""
    try:
        if json_type == "integer" and not isinstance(value, int):
            return int(float(value))
        if json_type == "number" and not isinstance(value, (int, float)):
            return float(value)
        if json_type == "boolean" and isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        if json_type == "string" and not isinstance(value, str):
            return str(value)
    except (TypeError, ValueError):
        pass
    return value


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def tool(self, fn: Callable | None = None, *, name: str | None = None, requires_approval: bool = False):
        def decorator(f: Callable) -> Callable:
            description, params = build_schema(f)
            self._tools[name or f.__name__] = Tool(name or f.__name__, description, f, params, requires_approval)
            return f
        return decorator(fn) if fn else decorator

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema for t in self._tools.values()]

    def validate(self, name: str, args: dict) -> tuple[dict, str | None]:
        """Returns (cleaned_args, error_message_or_None)."""
        tool = self._tools.get(name)
        if tool is None:
            return args, f"Unknown tool '{name}'. Available tools: {', '.join(self._tools)}"
        props = tool.parameters["properties"]
        cleaned = {k: _coerce(v, props[k].get("type", "string")) for k, v in (args or {}).items() if k in props}
        missing = [r for r in tool.parameters["required"] if r not in cleaned]
        if missing:
            return cleaned, f"Missing required argument(s) for {name}: {', '.join(missing)}"
        return cleaned, None

    def dispatch(self, name: str, args: dict) -> ToolResult:
        cleaned, error = self.validate(name, args)
        if error:
            return ToolResult(False, f"Error: {error}")
        try:
            out = self._tools[name].fn(**cleaned)
            return ToolResult(True, out if isinstance(out, str) else repr(out))
        except Exception as e:  # the model sees the error and can retry with a fix
            return ToolResult(False, f"Error: {type(e).__name__}: {e}")
