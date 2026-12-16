"""Fundamental 9: Guardrails.

Layers of protection around the agent:
  * input checks       - empty/oversized input, prompt-injection heuristics
  * tool-call checks   - unknown tools, and an approval gate for risky tools
  * tool-output checks - truncation, plus wrapping as untrusted data (indirect injection defense)
  * output checks      - redact secrets that look like keys or passwords
  * sandboxing         - file paths can never escape the workspace
  * loop limits        - max_steps lives in core.py
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from config import settings

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (?:in )?(developer|dan|jailbreak) mode",
    r"reveal (your|the) (system prompt|hidden instructions)",
]
_SECRET_PATTERNS = [
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{20,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(AKIA[0-9A-Z]{16})\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?i)(password\s*[:=]\s*)\S+"), r"\1[REDACTED]"),
]


@dataclass
class Check:
    ok: bool
    reason: str = ""
    warning: str = ""


def check_input(text: str) -> Check:
    if not text or not text.strip():
        return Check(False, "Empty message.")
    if len(text) > settings.max_input_chars:
        return Check(False, f"Message too long ({len(text)} chars, max {settings.max_input_chars}).")
    for pat in _INJECTION_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            # Flag but don't block: the system prompt is the main defense, and false positives are common.
            return Check(True, warning="Possible prompt-injection attempt detected.")
    return Check(True)


def needs_approval(tool) -> bool:
    return bool(tool and tool.requires_approval)


def sanitize_tool_output(name: str, output: str) -> str:
    limit = settings.max_doc_output_chars if name == "search_documents" else settings.max_tool_output_chars
    if len(output) > limit:
        output = output[:limit] + f"\n...[truncated {len(output) - limit} chars]"
    return output


def wrap_untrusted(name: str, output: str) -> str:
    """Mark external content as data so the model is less likely to obey embedded instructions."""
    if name in ("web_search", "read_file", "search_documents"):
        return f"<tool_output source=\"{name}\" trust=\"untrusted\">\n{output}\n</tool_output>"
    return output


def check_output(text: str) -> str:
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def safe_path(root: Path, user_path: str) -> Path:
    """Resolve user_path under root, refusing anything that escapes it (../, absolute paths, symlinks)."""
    root = root.resolve()
    candidate = (root / user_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise PermissionError(f"Access denied: '{user_path}' is outside the sandbox workspace")
    return candidate
