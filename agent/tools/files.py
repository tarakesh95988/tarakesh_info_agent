"""Sandboxed file tools. Every path is resolved and must stay inside the workspace dir (guardrails.safe_path)."""
from agent.guardrails import safe_path

MAX_READ_CHARS = 20_000


def register(registry, deps) -> None:
    root = deps.workspace_dir
    root.mkdir(parents=True, exist_ok=True)

    @registry.tool
    def list_files() -> str:
        """List the files in the sandbox workspace."""
        files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != ".gitkeep")
        return "\n".join(files) if files else "(workspace is empty)"

    @registry.tool
    def read_file(path: str) -> str:
        """Read a text file from the sandbox workspace.

        Args:
            path: File path relative to the workspace, e.g. "notes.md".
        """
        p = safe_path(root, path)
        if not p.is_file():
            raise FileNotFoundError(f"'{path}' does not exist in the workspace")
        text = p.read_text(encoding="utf-8", errors="replace")
        return text[:MAX_READ_CHARS] + ("\n...[truncated]" if len(text) > MAX_READ_CHARS else "")

    @registry.tool(requires_approval=True)
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file in the sandbox workspace. Requires the user's approval.

        Args:
            path: File path relative to the workspace, e.g. "notes.md".
            content: Full text content to write.
        """
        p = safe_path(root, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {p.relative_to(root).as_posix()}"
