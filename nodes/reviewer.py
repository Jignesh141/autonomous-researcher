import os
from typing import Literal
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from state import GraphState, Critique

_llm: ChatAnthropic | None = None


def get_llm() -> ChatAnthropic:
    global _llm
    if _llm is None:
        _llm = ChatAnthropic(
            model="claude-haiku-4-5",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=4096,
        )
    return _llm


# ── Step 1: extract atomic claims ───────────────────────────────────

class Claim(BaseModel):
    text: str           # the verbatim claim from the draft
    source_ids: list[str]   # e.g. ["S1", "S3"] — parsed from the [S#] tags

class ClaimList(BaseModel):
    claims: list[Claim]

EXTRACT_PROMPT = """Extract every distinct factual claim from this research report.
For each claim return:
- text: the claim as a single sentence (verbatim or lightly paraphrased)
- source_ids: the list of [S#] IDs cited for that claim (e.g. ["S1"] or ["S1","S3"])

If a sentence has no citation, still include it with source_ids=[].
Ignore section headers, the References section, and transition phrases.

Report:
{draft}"""


def _extract_claims(draft: str) -> list[Claim]:
    llm = get_llm()
    # Cap at 6000 chars — enough to sample ~15 claims without blowing max_tokens
    result: ClaimList = llm.with_structured_output(ClaimList).invoke(
        EXTRACT_PROMPT.format(draft=draft[:6000])
    )
    return result.claims


# ── Step 2: verify each claim against its cited source(s) ───────────

class ClaimVerification(BaseModel):
    verdict: Literal["SUPPORTED", "NOT_SUPPORTED", "WRONG_CITATION"]
    reason: str   # one sentence explaining the verdict

VERIFY_PROMPT = """You are a fact-checker. Decide if the claim is supported by the source excerpt.

Claim: {claim}

Source [{source_id}] — {source_title}:
{source_content}

Verdict rules:
- SUPPORTED: the source clearly supports the claim
- NOT_SUPPORTED: the source exists but does NOT support the claim
- WRONG_CITATION: the source ID does not exist in the corpus at all

Return your verdict and a one-sentence reason."""


def _verify_claim(claim: Claim, source_map: dict[str, tuple[str, str]]) -> ClaimVerification:
    """
    source_map: {source_id: (title, content)}
    Verifies claim against its FIRST cited source (cheapest approach for Phase 3).
    """
    llm = get_llm()

    if not claim.source_ids:
        return ClaimVerification(
            verdict="NOT_SUPPORTED",
            reason="No citation provided for this claim.",
        )

    sid = claim.source_ids[0]
    if sid not in source_map:
        return ClaimVerification(
            verdict="WRONG_CITATION",
            reason=f"{sid} does not exist in the source corpus.",
        )

    title, content = source_map[sid]
    result: ClaimVerification = llm.with_structured_output(ClaimVerification).invoke(
        VERIFY_PROMPT.format(
            claim=claim.text,
            source_id=sid,
            source_title=title,
            source_content=content,
        )
    )
    return result


# ── Step 3: aggregate into Critique ────────────────────────────────

COVERAGE_PROMPT = """Given this research report on "{topic}", list up to 3 important
sub-topics that are COMPLETELY absent from the report (not just briefly mentioned).
If coverage is comprehensive, return an empty list.

Report excerpt (first 1500 chars):
{draft_excerpt}"""

class CoverageCheck(BaseModel):
    coverage_gaps: list[str]


def _check_coverage(topic: str, draft: str) -> list[str]:
    llm = get_llm()
    result: CoverageCheck = llm.with_structured_output(CoverageCheck).invoke(
        COVERAGE_PROMPT.format(topic=topic, draft_excerpt=draft[:1500])
    )
    return result.coverage_gaps


# ── Public node function ────────────────────────────────────────────

def review(state: GraphState) -> dict:
    """
    Phase 3 two-step reviewer:
    1. Extract atomic claims from the draft
    2. Verify each claim against its cited source
    3. Aggregate into a Critique with an objective groundedness score
    """
    # Build source lookup map
    source_map: dict[str, tuple[str, str]] = {}
    for bundle in state["research"]:
        for src in bundle.sources:
            source_map[src.id] = (src.title, src.content)

    total_sources = len(source_map)
    print(f"\n[Reviewer] Step 1 — extracting claims (iteration {state['iteration'] + 1})...")

    claims = _extract_claims(state["draft"])
    print(f"[Reviewer] Found {len(claims)} claims")

    # Verify each claim
    print(f"[Reviewer] Step 2 — verifying {len(claims)} claims against {total_sources} sources...")
    verifications: list[tuple[Claim, ClaimVerification]] = []
    for claim in claims:
        v = _verify_claim(claim, source_map)
        verifications.append((claim, v))

    # Aggregate
    supported = sum(1 for _, v in verifications if v.verdict == "SUPPORTED")
    not_supported = [(c, v) for c, v in verifications if v.verdict == "NOT_SUPPORTED"]
    wrong_citations = [(c, v) for c, v in verifications if v.verdict == "WRONG_CITATION"]

    groundedness = supported / len(claims) if claims else 0.0

    grounding_issues = [
        f'"{c.text}" — {v.reason}' for c, v in not_supported
    ]
    citation_issues = [
        f'"{c.text}" cites {c.source_ids} — {v.reason}' for c, v in wrong_citations
    ]

    # Coverage check (1 cheap LLM call)
    coverage_gaps = _check_coverage(state["topic"], state["draft"])

    # Decide
    has_critical_issues = bool(not_supported or wrong_citations)

    if groundedness >= state["score_threshold"] and not has_critical_issues:
        decision = "PASS"
    elif wrong_citations or (not_supported and len(not_supported) > len(claims) * 0.3):
        # Sources are insufficient only when >30% of claims have no supporting source
        # and the issues aren't fixable by rewriting
        decision = "GATHER_MORE"
        new_sub_queries = [
            f"Find evidence for: {c.text}" for c, _ in not_supported[:3]
        ]
    else:
        decision = "REVISE"
        new_sub_queries = []

    revision_notes = (
        [f"Fix or remove: {g}" for g in grounding_issues[:5]]
        + [f"Fix citation: {c}" for c in citation_issues[:5]]
    ) if decision == "REVISE" else []

    new_sub_queries_out = new_sub_queries if decision == "GATHER_MORE" else []

    critique = Critique(
        score=round(groundedness, 3),
        decision=decision,
        grounding_issues=grounding_issues,
        citation_issues=citation_issues,
        coverage_gaps=coverage_gaps,
        new_sub_queries=new_sub_queries_out,
        revision_notes=revision_notes,
    )

    print(f"[Reviewer] Groundedness: {supported}/{len(claims)} = {groundedness:.2%} | Decision: {decision}")
    if grounding_issues:
        print(f"[Reviewer] Grounding issues: {len(grounding_issues)}")
    if citation_issues:
        print(f"[Reviewer] Citation issues:  {len(citation_issues)}")

    return {
        "critique": critique,
        "iteration": state["iteration"] + 1,
    }
