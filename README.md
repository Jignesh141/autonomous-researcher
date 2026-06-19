# Autonomous Researcher

A self-correcting multi-agent research system built on **LangGraph** and **Claude**. Given any topic, it decomposes it into sub-queries, runs parallel web searches, synthesizes a cited report, then runs an **evaluator-optimizer loop** — verifying every claim against its source, routing between re-research and revision until a quality threshold is met or a hard iteration cap is hit.

---

## Architecture

```
              ┌─────────────┐
 topic ──────▶│   Planner   │  decompose → 4–8 sub-queries
              └──────┬──────┘
                     │  Send API (parallel fan-out)
         ┌───────────┼───────────┐
         ▼           ▼           ▼
   Researcher   Researcher   Researcher   (×N concurrent)
         └───────────┬───────────┘
                     │  add reducer merges all bundles
                     ▼
              ┌─────────────┐
              │ Synthesizer │  writes cited report from source IDs
              └──────┬──────┘
                     ▼
              ┌─────────────┐
              │  Reviewer   │  claim extraction → per-claim grounding check
              └──────┬──────┘
                     ▼
              ┌─────────────┐
   GATHER_MORE│   Router    │REVISE
   ───────────└──────┬──────┘───────────
   (→ Researcher)    │              (→ Synthesizer)
               score ≥ threshold
               OR max_iterations
                     ▼
                   [END]
```

**Key design decisions:**

- **Reviewer emits a routing decision, not just a score.** `GATHER_MORE` means the source corpus is insufficient (loop to Researcher). `REVISE` means the writing has citation errors (loop to Synthesizer). This is what makes it a genuine reasoning loop.
- **Claim-level grounding.** The reviewer extracts every atomic claim from the draft, verifies each one against its cited source, and computes `groundedness = supported_claims / total_claims` — an objective score, not an LLM impression.
- **Source IDs are the anti-hallucination backbone.** The synthesizer cites `[S3]`; the reviewer validates that `S3` exists and actually supports the claim. Raw URLs are never written in the report body.
- **Sources summarized at ingestion**, not synthesis time. Carrying full page text in state causes context blowup by iteration 3.

---

## Tech Stack

| Concern | Choice |
|---|---|
| Orchestration | LangGraph — `StateGraph`, conditional edges, `Send` API |
| LLM | Anthropic Claude (Haiku for nodes, Haiku for claim verification) |
| Search | Tavily — agent-native, returns clean extracted content |
| Scrape fallback | trafilatura |
| Structured output | Pydantic v2 — every node that returns structured data |
| Serving | FastAPI + SSE — streams progress events live |
| Frontend | Vanilla JS — two-column dashboard, animated pipeline |
| Eval | Custom LLM-as-judge — faithfulness, citation accuracy, coverage |

---

## Project Structure

```
autonomous-researcher/
├── state.py              # GraphState TypedDict + Pydantic models (Source, Critique…)
├── graph.py              # LangGraph wiring — nodes, edges, Send dispatcher
├── routing.py            # Conditional edge function (PASS / REVISE / GATHER_MORE)
├── main.py               # CLI entry point
├── api.py                # FastAPI + SSE streaming endpoint
├── frontend.html         # Single-file live dashboard
│
├── nodes/
│   ├── planner.py        # Decomposes topic into sub-queries (structured output)
│   ├── researcher.py     # Serial worker (GATHER_MORE loops) + parallel research_one
│   ├── synthesizer.py    # Writes cited report, deduplicates sources by URL
│   └── reviewer.py       # Claim extraction → per-claim verification → Critique
│
├── tools/
│   ├── search.py         # Tavily wrapper
│   └── scrape.py         # trafilatura fallback
│
├── evals/
│   ├── golden.jsonl      # 15 topics: easy / medium / hard / adversarial
│   ├── metrics.py        # faithfulness, citation_accuracy, coverage, cost estimate
│   └── run_evals.py      # CLI eval runner → results.csv
│
└── test_phase*.py        # Isolated node tests (zero or minimal LLM calls each)
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/autonomous-researcher.git
cd autonomous-researcher
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up API keys

```bash
cp .env.example .env
# Edit .env and fill in:
#   ANTHROPIC_API_KEY=sk-ant-...
#   TAVILY_API_KEY=tvly-...
```

Get a free Tavily key at [app.tavily.com](https://app.tavily.com).

### 3. Run the web UI

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000
```

### 4. Run from the CLI

```bash
python main.py
# Edit main.py to change the topic
```

---

## How Each Phase Works

### Phase 1 — Linear Pipeline
Planner decomposes the topic into 4–8 focused, non-overlapping sub-queries using `with_structured_output` (Claude's tool-use under the hood). Researcher searches Tavily, summarizes each page to relevant claims only, and assigns stable source IDs. Synthesizer writes a Markdown report citing every claim as `[S#]`.

### Phase 2 — Evaluator-Optimizer Loop
Reviewer node added with a conditional edge. After each draft, the reviewer scores it and returns one of three routing decisions. `max_iterations` is a hard cap that wins over the quality threshold — no runaway cost.

### Phase 3 — Claim-Level Grounding
The holistic review is replaced by a two-step process: (1) extract every atomic claim from the draft, (2) verify each claim against only the content of its cited source. Groundedness = `supported / total` — objective math, not LLM impression. Known false claims are consistently flagged as `NOT_SUPPORTED`.

### Phase 4 — FastAPI + SSE Streaming
`graph.astream(stream_mode="updates")` yields one chunk per node execution. The API maps each chunk to a typed SSE event (`planning`, `searching`, `drafting`, `reviewing`, `done`) and streams them to the browser. The dashboard renders pipeline steps live as events arrive, with score bars and decision badges on the reviewer step.

### Phase 5 — Eval Harness
15 golden topics across four difficulty tiers test different failure modes:
- **Easy** — abundant sources, happy path
- **Medium** — conflicting narratives, synthesis required
- **Hard** — sparse or technical sources, hallucination pressure
- **Adversarial** — misinformation sources (5G), contradictory studies (immigration wages), temporally inconsistent data (crypto), very recent events (nuclear fusion)

Metrics: faithfulness (groundedness score), citation accuracy (regex, no LLM), coverage (LLM-as-judge), iterations to converge, latency, estimated cost.

### Phase 6 — Parallel Research + Deduplication
The planner's output is fanned out using LangGraph's `Send` API — all sub-queries run as concurrent `research_one` nodes in the same superstep. LangGraph waits for all to complete, merges outputs via the `add` reducer, then runs the synthesizer once. ID blocks (5 IDs per worker) prevent collisions across parallel workers. Duplicate URLs across workers are filtered in the synthesizer before building the source block.

---

## Running the Eval Harness

```bash
# Dry run — see all 15 topics without spending tokens
python evals/run_evals.py --dry-run --all

# Run a single topic
python evals/run_evals.py --id t01 --no-coverage

# Run the easy tier
python evals/run_evals.py --difficulty easy

# Full run (expensive — 15 topics × full pipeline)
python evals/run_evals.py --all
```

Results are written to `evals/results.csv` with per-topic rows and an aggregate summary printed to stdout.

---

## State Schema

```python
class GraphState(TypedDict):
    topic: str
    sub_queries: list[str]
    research: Annotated[list[ResearchBundle], add]  # add reducer — accumulates across loops
    draft: str
    critique: Critique | None
    iteration: int
    max_iterations: int        # hard cap — always beats score_threshold
    score_threshold: float     # e.g. 0.85
    worker_query: str          # set by Send dispatcher for parallel workers
    worker_id_start: int       # ID block start for each parallel worker
```

The `add` reducer on `research` means GATHER_MORE loops accumulate new sources rather than overwriting. The `worker_*` fields are only populated during the parallel fan-out superstep and ignored otherwise.

---

## SSE Event Reference

| Event | Fields | Description |
|---|---|---|
| `planning` | `sub_queries`, `count` | Planner finished |
| `searching` | `sources_found`, `queries_run` | One researcher batch finished |
| `drafting` | `draft_length` | Synthesizer finished |
| `reviewing` | `score`, `decision`, `iteration`, `grounding_issues`, `citation_issues` | Reviewer finished |
| `done` | `report` | Final cited report |
| `error` | `message` | Any unhandled exception |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key |
| `TAVILY_API_KEY` | Yes | Tavily search API key (free tier available) |
| `LANGSMITH_API_KEY` | No | LangSmith tracing (optional) |
| `LANGCHAIN_TRACING_V2` | No | Set to `true` to enable LangSmith |
| `LANGCHAIN_PROJECT` | No | LangSmith project name |
