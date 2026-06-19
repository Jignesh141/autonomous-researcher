import os
from langchain_anthropic import ChatAnthropic
from state import GraphState, Source, ResearchBundle
from tools.search import search
from tools.scrape import scrape


_llm: ChatAnthropic | None = None


def get_llm() -> ChatAnthropic:
    global _llm
    if _llm is None:
        _llm = ChatAnthropic(
            model="claude-haiku-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=512,
        )
    return _llm


SUMMARIZE_PROMPT = """You are a research assistant. Given a web page's content and a research query,
extract ONLY the facts, statistics, and claims that are directly relevant to answering the query.

Research query: {query}

Page title: {title}
Page content:
{content}

Write a concise summary (3-6 bullet points) of only the relevant claims from this page.
Start each bullet with "- ".
Do NOT add facts not present in the content. Do NOT include irrelevant details."""


def _summarize_content(query: str, title: str, content: str) -> str:
    """Shrink raw page content to relevant claims only. Keeps state small."""
    llm = get_llm()
    prompt = SUMMARIZE_PROMPT.format(
        query=query,
        title=title,
        content=content[:4000],   # cap input; Tavily content is already short
    )
    response = llm.invoke(prompt)
    return response.content


def _next_source_id(existing_research: list[ResearchBundle]) -> int:
    """Count total sources already in state so IDs remain globally unique across iterations."""
    total = sum(len(bundle.sources) for bundle in existing_research)
    return total + 1


def research_one(state: GraphState) -> dict:
    """
    Parallel worker node — handles exactly ONE sub-query.
    Invoked via LangGraph's Send API so N of these run concurrently.

    Uses worker_query + worker_id_start from state (set by the Send dispatcher).
    ID block of 5 per worker ensures no ID collisions across parallel runs.
    """
    query   = state["worker_query"]
    id_start = state["worker_id_start"]

    print(f"  [research_one] Searching (id_start={id_start}): {query[:60]}")
    raw_results = search(query, max_results=4)

    sources: list[Source] = []
    counter = id_start
    for result in raw_results:
        url         = result.get("url", "")
        title       = result.get("title", "")
        raw_content = result.get("content", "")

        if len(raw_content) < 200:
            scraped = scrape(url)
            if scraped:
                raw_content = scraped

        if not raw_content.strip():
            continue

        summary = _summarize_content(query, title, raw_content)
        sources.append(Source(id=f"S{counter}", url=url, title=title, content=summary))
        counter += 1

    bundle = ResearchBundle(query=query, sources=sources)
    print(f"  [research_one] Done — {len(sources)} sources for: {query[:40]}")
    return {"research": [bundle]}   # add reducer accumulates across all parallel workers


def research(state: GraphState) -> dict:
    """
    For each sub-query (from planner OR from critique.new_sub_queries on re-research):
    1. Run Tavily search
    2. Optionally scrape if Tavily content is thin
    3. Summarize content to relevant claims
    4. Build Source objects with globally unique IDs
    """
    # On GATHER_MORE loops the critique provides new sub-queries; otherwise use plan output
    critique = state.get("critique")
    if critique and critique.new_sub_queries:
        queries = critique.new_sub_queries
        print(f"\n[Researcher] GATHER_MORE — running {len(queries)} new sub-queries from critique")
    else:
        queries = state["sub_queries"]
        print(f"\n[Researcher] Researching {len(queries)} sub-queries")

    existing_research: list[ResearchBundle] = state.get("research", [])
    source_counter = _next_source_id(existing_research)
    new_bundles: list[ResearchBundle] = []

    for query in queries:
        print(f"  Searching: {query}")
        raw_results = search(query, max_results=4)

        sources: list[Source] = []
        for result in raw_results:
            url = result.get("url", "")
            title = result.get("title", "")
            raw_content = result.get("content", "")

            # Tavily content is usually clean; fall back to scraper only when it's too short
            if len(raw_content) < 200:
                scraped = scrape(url)
                if scraped:
                    raw_content = scraped

            if not raw_content.strip():
                print(f"    Skipping {url} — no content")
                continue

            summary = _summarize_content(query, title, raw_content)

            source = Source(
                id=f"S{source_counter}",
                url=url,
                title=title,
                content=summary,
            )
            sources.append(source)
            source_counter += 1
            print(f"    [{source.id}] {title[:60]}")

        if sources:
            new_bundles.append(ResearchBundle(query=query, sources=sources))

    # Return as a list — the `add` reducer in GraphState appends to existing research
    return {"research": new_bundles}
