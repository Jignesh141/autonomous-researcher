"""
Metrics computed after each eval run.

faithfulness      — groundedness score from Phase 3 reviewer (objective, no extra LLM)
citation_accuracy — % of [S#] citations in the draft that reference real source IDs
coverage          — LLM-as-judge: does the report cover the ideal sections? (1 Haiku call)
iterations        — how many reviewer loops before exit
latency_s         — wall-clock seconds for the full run
est_cost_usd      — rough cost estimate based on char counts and Haiku pricing
"""

import re
import os
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel


# ── Faithfulness (no LLM) ───────────────────────────────────────────

def faithfulness(critique_score: float | None) -> float:
    """Re-use the groundedness score already computed by the Phase 3 reviewer."""
    return critique_score if critique_score is not None else 0.0


# ── Citation accuracy (no LLM) ──────────────────────────────────────

def citation_accuracy(draft: str, valid_source_ids: set[str]) -> float:
    """
    Parse all [S#] tags from the draft.
    Return: valid_citations / total_citations
    """
    cited = re.findall(r'\[S(\d+)\]', draft)
    if not cited:
        return 0.0
    valid = sum(1 for n in cited if f"S{n}" in valid_source_ids)
    return round(valid / len(cited), 3)


# ── Coverage (1 LLM call) ───────────────────────────────────────────

class CoverageResult(BaseModel):
    covered: list[str]      # ideal sections present in the report
    missing: list[str]      # ideal sections absent from the report
    score: float            # covered / total


COVERAGE_PROMPT = """You are evaluating a research report for coverage.

Ideal sections that a comprehensive report on "{topic}" should include:
{ideal_sections}

Report (first 3000 chars):
{draft_excerpt}

For each ideal section, decide if the report covers it (even briefly).
Return lists of covered and missing sections, and a score = covered/total."""


def coverage(topic: str, draft: str, ideal_sections: list[str]) -> CoverageResult:
    llm = ChatAnthropic(
        model="claude-haiku-4-5",
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=512,
    )
    result: CoverageResult = llm.with_structured_output(CoverageResult).invoke(
        COVERAGE_PROMPT.format(
            topic=topic,
            ideal_sections="\n".join(f"- {s}" for s in ideal_sections),
            draft_excerpt=draft[:3000],
        )
    )
    return result


# ── Cost estimate (no LLM) ──────────────────────────────────────────
# Haiku 4.5 pricing (approximate): $0.80/M input tokens, $4.00/M output tokens
# 1 token ≈ 4 chars

_INPUT_COST_PER_CHAR  = 0.80 / 1_000_000 / 4
_OUTPUT_COST_PER_CHAR = 4.00 / 1_000_000 / 4


def estimate_cost(total_input_chars: int, total_output_chars: int) -> float:
    """Very rough cost estimate — useful for relative comparison across topics."""
    return round(
        total_input_chars  * _INPUT_COST_PER_CHAR +
        total_output_chars * _OUTPUT_COST_PER_CHAR,
        4,
    )
