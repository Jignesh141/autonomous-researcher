import os
from dotenv import load_dotenv
from graph import graph
from state import GraphState

load_dotenv()


def run(topic: str, max_iterations: int = 5, score_threshold: float = 0.85) -> str:
    """Run the research pipeline and return the final report."""
    initial_state: GraphState = {
        "topic": topic,
        "sub_queries": [],
        "research": [],
        "draft": "",
        "critique": None,
        "iteration": 0,
        "max_iterations": max_iterations,
        "score_threshold": score_threshold,
        "worker_query": "",       # populated by Send dispatcher at runtime
        "worker_id_start": 1,     # populated by Send dispatcher at runtime
    }

    print(f"\n{'='*60}")
    print(f"RESEARCHING: {topic}")
    print(f"{'='*60}")

    final_state = graph.invoke(initial_state)

    print(f"\n{'='*60}")
    print("FINAL REPORT")
    print(f"{'='*60}\n")
    print(final_state["draft"])

    return final_state["draft"]


if __name__ == "__main__":
    topic = "impact of remote work on commercial real estate"
    run(topic)
