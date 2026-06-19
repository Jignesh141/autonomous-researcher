import os
from tavily import TavilyClient

_client: TavilyClient | None = None


def get_client() -> TavilyClient:
    global _client
    if _client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY not set in environment")
        _client = TavilyClient(api_key=api_key)
    return _client


def search(query: str, max_results: int = 5) -> list[dict]:
    """Run a Tavily search and return raw results with url, title, content."""
    client = get_client()
    response = client.search(
        query=query,
        max_results=max_results,
        include_raw_content=False,   # Tavily's extracted content is clean enough
    )
    return response.get("results", [])
