"""
Eval runner for the Web Research Orchestrator.

Usage:
  # Dry run — list topics, no LLM calls
  python evals/run_evals.py --dry-run

  # Run specific topic by ID
  python evals/run_evals.py --id t01

  # Run a difficulty tier
  python evals/run_evals.py --difficulty easy

  # Run all 15 topics (expensive!)
  python evals/run_evals.py --all

  # Skip coverage LLM call to save tokens
  python evals/run_evals.py --id t01 --no-coverage

Results are written to evals/results.csv and a summary printed to stdout.
"""

import sys, os, json, csv, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dotenv import load_dotenv
load_dotenv()

from graph import graph
from state import GraphState
from evals.metrics import faithfulness, citation_accuracy, coverage, estimate_cost


GOLDEN_PATH  = os.path.join(os.path.dirname(__file__), 'golden.jsonl')
RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'results.csv')

CSV_FIELDS = [
    'id', 'difficulty', 'topic',
    'faithfulness', 'citation_accuracy', 'coverage_score',
    'covered_sections', 'missing_sections',
    'iterations', 'latency_s', 'est_cost_usd',
    'final_decision', 'sources_total',
]


def load_golden(filter_id=None, filter_difficulty=None) -> list[dict]:
    entries = []
    with open(GOLDEN_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if filter_id and entry['id'] != filter_id:
                continue
            if filter_difficulty and entry['difficulty'] != filter_difficulty:
                continue
            entries.append(entry)
    return entries


def run_topic(entry: dict, skip_coverage: bool = False) -> dict:
    """Run the full pipeline on one topic and return a metrics dict."""
    topic = entry['topic']
    print(f"\n{'─'*60}")
    print(f"[{entry['id']}] {topic}  ({entry['difficulty']})")
    print(f"{'─'*60}")

    initial_state: GraphState = {
        'topic': topic,
        'sub_queries': [],
        'research': [],
        'draft': '',
        'critique': None,
        'iteration': 0,
        'max_iterations': 3,
        'score_threshold': 0.85,
    }

    t0 = time.time()
    final = graph.invoke(initial_state)
    latency = round(time.time() - t0, 1)

    draft    = final.get('draft', '')
    critique = final.get('critique')
    research = final.get('research', [])
    iteration = final.get('iteration', 0)

    # Collect all valid source IDs
    source_ids = {src.id for bundle in research for src in bundle.sources}
    sources_total = len(source_ids)

    # Metrics
    faith  = faithfulness(critique.score if critique else None)
    cit_ac = citation_accuracy(draft, source_ids)

    # Input/output char totals for cost estimate
    input_chars  = len(topic) + sum(len(src.content) for bundle in research for src in bundle.sources)
    output_chars = len(draft)
    cost = estimate_cost(input_chars, output_chars)

    cov_score    = None
    covered      = []
    missing      = []

    if not skip_coverage and entry.get('ideal_sections'):
        print(f"  [metrics] Running coverage check...")
        cov_result   = coverage(topic, draft, entry['ideal_sections'])
        cov_score    = cov_result.score
        covered      = cov_result.covered
        missing      = cov_result.missing

    final_decision = critique.decision if critique else 'N/A'

    row = {
        'id':               entry['id'],
        'difficulty':       entry['difficulty'],
        'topic':            topic[:60],
        'faithfulness':     round(faith, 3),
        'citation_accuracy': cit_ac,
        'coverage_score':   round(cov_score, 3) if cov_score is not None else 'skipped',
        'covered_sections': '; '.join(covered),
        'missing_sections': '; '.join(missing),
        'iterations':       iteration,
        'latency_s':        latency,
        'est_cost_usd':     cost,
        'final_decision':   final_decision,
        'sources_total':    sources_total,
    }

    print(f"  faithfulness={faith:.2f}  citation_acc={cit_ac:.2f}  "
          f"coverage={cov_score:.2f if cov_score else 'skipped'}  "
          f"iter={iteration}  latency={latency}s  cost≈${cost}")

    return row


def print_summary(rows: list[dict]):
    numeric = ['faithfulness', 'citation_accuracy', 'iterations', 'latency_s', 'est_cost_usd']
    print(f"\n{'═'*60}")
    print("AGGREGATE SUMMARY")
    print(f"{'═'*60}")
    for field in numeric:
        vals = [r[field] for r in rows if isinstance(r[field], (int, float))]
        if vals:
            print(f"  {field:<22} avg={sum(vals)/len(vals):.3f}  "
                  f"min={min(vals):.3f}  max={max(vals):.3f}")

    # Per-difficulty breakdown
    print(f"\n{'─'*60}")
    print("Per-difficulty faithfulness:")
    for diff in ['easy', 'medium', 'hard', 'adversarial']:
        subset = [r['faithfulness'] for r in rows if r['difficulty'] == diff and isinstance(r['faithfulness'], float)]
        if subset:
            print(f"  {diff:<12} avg={sum(subset)/len(subset):.3f}  n={len(subset)}")


def write_csv(rows: list[dict]):
    with open(RESULTS_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {RESULTS_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run',    action='store_true', help='List topics without running')
    parser.add_argument('--all',        action='store_true', help='Run all 15 topics')
    parser.add_argument('--id',         type=str,            help='Run a single topic by ID')
    parser.add_argument('--difficulty', type=str,            help='Run a difficulty tier: easy/medium/hard/adversarial')
    parser.add_argument('--no-coverage',action='store_true', help='Skip the coverage LLM call')
    args = parser.parse_args()

    entries = load_golden(
        filter_id=args.id,
        filter_difficulty=args.difficulty,
    )
    if not args.all and not args.id and not args.difficulty:
        parser.print_help()
        return

    if args.dry_run:
        print(f"{'ID':<6} {'DIFF':<12} TOPIC")
        print('─' * 70)
        for e in entries:
            print(f"{e['id']:<6} {e['difficulty']:<12} {e['topic'][:52]}")
        print(f"\nTotal: {len(entries)} topic(s)")
        return

    rows = []
    for entry in entries:
        row = run_topic(entry, skip_coverage=args.no_coverage)
        rows.append(row)

    print_summary(rows)
    write_csv(rows)


if __name__ == '__main__':
    main()
