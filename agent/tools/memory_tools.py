"""Expose long-term memory to the LLM so it can decide on its own what to remember and recall."""


def register(registry, deps) -> None:
    if deps.long_term is None:
        return

    @registry.tool
    def save_memory(fact: str) -> str:
        """Save a lasting fact or preference about the user to long-term memory (persists across sessions).

        Args:
            fact: A short, self-contained statement, e.g. "The user's favourite language is Python."
        """
        deps.long_term.remember(fact)
        return f"Saved to long-term memory: {fact}"

    @registry.tool
    def recall_memory(query: str) -> str:
        """Search long-term memory for facts about the user.

        Args:
            query: What to look for, e.g. "favourite programming language".
        """
        hits = deps.long_term.recall(query, k=5, min_score=0.3)
        if not hits:
            return "No relevant memories found."
        return "\n".join(f"- {h.text} (relevance {h.score:.2f})" for h in hits)
