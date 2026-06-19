import os
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from state import GraphState


class PlannerOutput(BaseModel):
    sub_queries: list[str]


_llm: ChatAnthropic | None = None


def get_llm() -> ChatAnthropic:
    global _llm
    if _llm is None:
        _llm = ChatAnthropic(
            model="claude-haiku-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=1024,
        )
    return _llm


PLANNER_PROMPT = """You are a research planner. Given a broad research topic, decompose it into
4-8 focused, non-overlapping sub-questions that together cover the topic comprehensively.

Rules:
- Each sub-question should be answerable independently by a web search
- Sub-questions must NOT overlap — no two questions should require the same sources
- Cover both current state AND historical context AND future implications where relevant
- Be specific enough that a search engine returns targeted results

Topic: {topic}

Return a JSON object with a "sub_queries" array of strings."""


def plan(state: GraphState) -> dict:
    """Decompose the topic into focused sub-queries."""
    llm = get_llm()
    structured_llm = llm.with_structured_output(PlannerOutput)

    prompt = PLANNER_PROMPT.format(topic=state["topic"])
    result: PlannerOutput = structured_llm.invoke(prompt)

    print(f"\n[Planner] Generated {len(result.sub_queries)} sub-queries:")
    for i, q in enumerate(result.sub_queries, 1):
        print(f"  {i}. {q}")

    return {"sub_queries": result.sub_queries}
