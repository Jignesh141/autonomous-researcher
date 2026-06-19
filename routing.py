from state import GraphState


def route_after_review(state: GraphState) -> str:
    """
    Conditional edge function — LangGraph calls this after the Reviewer node
    and routes to the next node based on the returned string.

    Priority order:
    1. max_iterations guardrail wins over everything — prevents runaway cost
    2. PASS or high score → end
    3. GATHER_MORE → back to Researcher (sources are insufficient)
    4. REVISE → back to Synthesizer (writing/citations need fixing)
    """
    critique = state["critique"]

    if state["iteration"] >= state["max_iterations"]:
        print(f"\n[Router] Max iterations ({state['max_iterations']}) reached — forcing END")
        return "END"

    if critique.score >= state["score_threshold"] or critique.decision == "PASS":
        print(f"\n[Router] Score {critique.score:.2f} >= threshold {state['score_threshold']} — PASS → END")
        return "END"

    if critique.decision == "GATHER_MORE":
        print(f"\n[Router] Decision: GATHER_MORE → researcher (adding {len(critique.new_sub_queries)} new queries)")
        return "researcher"

    print(f"\n[Router] Decision: REVISE → synthesizer ({len(critique.revision_notes)} revision notes)")
    return "synthesizer"
