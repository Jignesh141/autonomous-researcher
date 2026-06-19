import os
from langchain_anthropic import ChatAnthropic
from state import GraphState, Source


_llm: ChatAnthropic | None = None


def get_llm() -> ChatAnthropic:
    global _llm
    if _llm is None:
        _llm = ChatAnthropic(
            model="claude-sonnet-4-6",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=4096,
        )
    return _llm


SYNTHESIZE_PROMPT = """You are a research writer. Write a comprehensive, well-structured research
report on the given topic using ONLY the provided sources.

CRITICAL CITATION RULES — violating these will fail quality checks:
1. Every factual claim MUST be followed by a citation like [S1] or [S1][S3]
2. Only cite source IDs that are listed below — never invent IDs
3. Never write raw URLs in the report body
4. If a claim has no supporting source, do not include it

Topic: {topic}

Sources available:
{source_block}

{revision_instructions}

Write the report now. Use Markdown with ## section headers.
End with a ## References section listing each cited source as: [S#] Title — URL"""


def _build_source_block(research_bundles) -> str:
    """
    Flatten all sources from all bundles into a readable block for the LLM.
    Deduplicates by URL — parallel workers may fetch the same page for different queries.
    """
    seen_urls: set[str] = set()
    lines = []
    for bundle in research_bundles:
        lines.append(f"\n--- Sub-query: {bundle.query} ---")
        for source in bundle.sources:
            if source.url in seen_urls:
                continue          # skip duplicate — same page fetched by another worker
            seen_urls.add(source.url)
            lines.append(f"[{source.id}] {source.title}")
            lines.append(f"URL: {source.url}")
            lines.append(f"Content:\n{source.content}")
            lines.append("")
    return "\n".join(lines)


def synthesize(state: GraphState) -> dict:
    """
    Write a cited report from all accumulated research.
    On REVISE loops, the critique's revision_notes are injected into the prompt.
    """
    llm = get_llm()

    source_block = _build_source_block(state["research"])

    # On REVISE loops, tell the model exactly what to fix
    critique = state.get("critique")
    if critique and critique.revision_notes:
        revision_instructions = (
            "REVISION INSTRUCTIONS — apply ALL of these fixes from the previous review:\n"
            + "\n".join(f"- {note}" for note in critique.revision_notes)
        )
    else:
        revision_instructions = ""

    prompt = SYNTHESIZE_PROMPT.format(
        topic=state["topic"],
        source_block=source_block,
        revision_instructions=revision_instructions,
    )

    print(f"\n[Synthesizer] Writing report from {sum(len(b.sources) for b in state['research'])} sources...")
    response = llm.invoke(prompt)
    draft = response.content

    print(f"[Synthesizer] Draft: {len(draft)} characters")
    return {"draft": draft}
