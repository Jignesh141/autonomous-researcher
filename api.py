import json
import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from graph import graph
from state import GraphState, ResearchBundle

app = FastAPI(title="Web Research Orchestrator")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ResearchRequest(BaseModel):
    topic: str
    max_iterations: int = 3
    score_threshold: float = 0.85


def _sse(data: dict) -> str:
    """Format a dict as a single SSE message."""
    return f"data: {json.dumps(data)}\n\n"


async def _stream_research(req: ResearchRequest):
    """
    Async generator that runs the LangGraph pipeline and yields SSE messages.

    LangGraph's astream(stream_mode="updates") yields one chunk per node execution:
        {"planner": {"sub_queries": [...]}}
        {"researcher": {"research": [<new bundles>]}}
        {"synthesizer": {"draft": "..."}}
        {"reviewer": {"critique": ..., "iteration": N}}

    We map each to a typed SSE event so the frontend can render live progress.
    """
    initial_state: GraphState = {
        "topic": req.topic,
        "sub_queries": [],
        "research": [],
        "draft": "",
        "critique": None,
        "iteration": 0,
        "max_iterations": req.max_iterations,
        "score_threshold": req.score_threshold,
        "worker_query": "",
        "worker_id_start": 1,
    }

    final_draft = ""

    try:
        async for chunk in graph.astream(initial_state, stream_mode="updates"):
            for node_name, output in chunk.items():

                if node_name == "planner":
                    sub_queries = output.get("sub_queries", [])
                    yield _sse({
                        "type": "planning",
                        "sub_queries": sub_queries,
                        "count": len(sub_queries),
                    })

                elif node_name == "researcher":
                    new_bundles: list[ResearchBundle] = output.get("research", [])
                    sources_found = sum(len(b.sources) for b in new_bundles)
                    yield _sse({
                        "type": "searching",
                        "sources_found": sources_found,
                        "queries_run": len(new_bundles),
                    })

                elif node_name == "synthesizer":
                    draft = output.get("draft", "")
                    final_draft = draft
                    yield _sse({
                        "type": "drafting",
                        "draft_length": len(draft),
                    })

                elif node_name == "reviewer":
                    critique = output.get("critique")
                    if critique:
                        yield _sse({
                            "type": "reviewing",
                            "score": critique.score,
                            "decision": critique.decision,
                            "iteration": output.get("iteration", 0),
                            "grounding_issues": len(critique.grounding_issues),
                            "citation_issues": len(critique.citation_issues),
                        })

    except Exception as e:
        yield _sse({"type": "error", "message": str(e)})
        return

    yield _sse({"type": "done", "report": final_draft})


@app.post("/research")
async def research(req: ResearchRequest):
    """Start a research job and stream progress as SSE."""
    return StreamingResponse(
        _stream_research(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def frontend():
    """Minimal demo frontend — open http://localhost:8000 in a browser."""
    with open("frontend.html") as f:
        return f.read()
