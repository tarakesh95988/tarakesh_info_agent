"""Expose RAG retrieval as a tool, so the agent decides when to look at the documents."""


def register(registry, deps) -> None:
    if deps.rag is None:
        return

    @registry.tool
    def search_documents(query: str) -> str:
        """Search the user's uploaded documents (knowledge base) and return the most relevant passages with sources.

        Args:
            query: A focused search query describing the information needed.
        """
        hits = deps.rag.search(query)
        # Reading order (document, then chunk) keeps timelines and sections coherent for the model.
        hits = sorted(hits, key=lambda h: (str(h.metadata.get("source")), h.metadata.get("chunk", 0)))
        if not hits:
            return "No relevant passages found in the knowledge base (it may be empty)."
        return "\n\n".join(
            f"[{i}] source: {h.metadata.get('source')} (chunk {h.metadata.get('chunk')}, relevance {h.score:.2f})\n{h.text}"
            for i, h in enumerate(hits, 1)
        )
