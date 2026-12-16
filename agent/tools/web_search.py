"""Web search through DuckDuckGo (no API key). The library is imported lazily so the app still runs without it."""


def register(registry, deps) -> None:
    @registry.tool
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the web for current information. Returns titles, URLs and snippets.

        Args:
            query: What to search for.
            max_results: Number of results (1-8).
        """
        try:
            from ddgs import DDGS
        except ImportError:
            return "Error: web search unavailable (install the 'ddgs' package)."
        max_results = max(1, min(int(max_results), 8))
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "No results found."
        return "\n\n".join(
            f"[{i}] {r.get('title', '')}\nURL: {r.get('href', '')}\n{r.get('body', '')}"
            for i, r in enumerate(results, 1)
        )
