from langgraph.graph import StateGraph, END
from langgraph.types import Send

from state import GraphState
from nodes.planner import plan
from nodes.researcher import research, research_one
from nodes.synthesizer import synthesize
from nodes.reviewer import review
from routing import route_after_review

# Sources per parallel worker — keeps IDs in non-overlapping blocks
_SOURCES_PER_QUERY = 5


def dispatch_research(state: GraphState) -> list[Send]:
    """
    Send API dispatcher — runs after the Planner.

    Returns one Send object per sub-query. LangGraph runs all of them
    concurrently (true parallelism), then merges results via the `add`
    reducer on `research` before moving to the Synthesizer.

    ID allocation: each worker gets a block of _SOURCES_PER_QUERY IDs
    starting at (existing_count + worker_index * block). This ensures
    no two parallel workers generate the same source ID.
    """
    existing = sum(len(b.sources) for b in state.get("research", []))
    queries  = state["sub_queries"]

    print(f"\n[Dispatcher] Fanning out {len(queries)} queries in parallel")
    return [
        Send("research_one", {
            **state,
            "worker_query":    query,
            "worker_id_start": existing + i * _SOURCES_PER_QUERY + 1,
        })
        for i, query in enumerate(queries)
    ]


def build_graph():
    """
    Phase 6 graph — parallel fan-out via Send API + evaluator-optimizer loop.

    Initial path:
      Planner → dispatch_research (Send×N) → research_one (parallel) → Synthesizer

    Evaluator-optimizer loop:
      Synthesizer → Reviewer → route_after_review
                                   |
              ┌────────────────────┤
          GATHER_MORE           REVISE
              ↓                    ↓
        researcher (serial)   Synthesizer
              ↓                    ↓
          Synthesizer          Reviewer ...
    """
    builder = StateGraph(GraphState)

    builder.add_node("planner",      plan)
    builder.add_node("research_one", research_one)   # parallel worker
    builder.add_node("researcher",   research)       # serial — GATHER_MORE loops only
    builder.add_node("synthesizer",  synthesize)
    builder.add_node("reviewer",     review)

    builder.set_entry_point("planner")

    # Planner → Send fan-out (dispatch_research returns list[Send], not a string)
    builder.add_conditional_edges("planner", dispatch_research)

    # All parallel research_one instances converge here (LangGraph waits for all)
    builder.add_edge("research_one", "synthesizer")

    # Serial GATHER_MORE path
    builder.add_edge("researcher", "synthesizer")

    builder.add_edge("synthesizer", "reviewer")

    builder.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"END": END, "researcher": "researcher", "synthesizer": "synthesizer"},
    )

    return builder.compile()


graph = build_graph()
