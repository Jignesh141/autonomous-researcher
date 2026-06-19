from typing import Literal, Annotated
from operator import add
from pydantic import BaseModel, Field
from typing import TypedDict


class Source(BaseModel):
    id: str          # stable ID like "S1", "S2" — citations use this, never raw URLs
    url: str
    title: str
    content: str     # summarized to relevant claims at ingestion; NOT full page text


class ResearchBundle(BaseModel):
    query: str
    sources: list[Source]


class Critique(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    decision: Literal["PASS", "GATHER_MORE", "REVISE"]
    grounding_issues: list[str]     # claims with no supporting source
    citation_issues: list[str]      # invalid IDs or IDs that don't support the claim
    coverage_gaps: list[str]
    new_sub_queries: list[str]      # populated only when decision == GATHER_MORE
    revision_notes: list[str]       # populated only when decision == REVISE


class GraphState(TypedDict):
    topic: str
    sub_queries: list[str]
    research: Annotated[list[ResearchBundle], add]   # accumulates across loop iterations
    draft: str
    critique: Critique | None
    iteration: int
    max_iterations: int
    score_threshold: float
    # ── Parallel fan-out fields (set by Send dispatcher, read by research_one) ──
    worker_query: str      # the single sub-query this parallel worker handles
    worker_id_start: int   # first source ID reserved for this worker (block of 5)
