"""
ContextPack benchmark suite.

Tiers:
  1 = workload + codebook (fast, ~50 calls) — our compression story
  2 = tier 1 + SQuAD context compression (medium)
  3 = tier 1 + SQuAD + GSM8K + TruthfulQA (full, headroom-style table)

Usage:
  python -m evals.suite --tier 1
  python -m evals.suite --tier 2 --n 50
  python -m evals.suite --tier 3 --n 100 --concurrency 8
  python -m evals.suite --tier 3 --n 500 --yes        # skip cost prompt
  python -m evals.suite --tier 3 --n 500 --resume     # resume an interrupted run

Max available N per standard dataset (the loader caps at these counts):
  GSM8K       ~1319 cases   (math word problems — non-interference test)
  SQuAD v2    ~5900 answerable cases (context compression — the real test)
  TruthfulQA  ~817 cases    (factual, LLM-judged — non-interference test)
Asking for more than a dataset has simply runs the whole dataset.

COST: before running anything the suite prints an estimated API cost (sampled
from the first few real prompts). If the estimate exceeds $1.00 you are asked to
confirm, unless --yes is passed. Per-case results are streamed to
evals/raw_results.jsonl so a large run can be analyzed (or resumed) later.

The suite works with NO extra dependencies: the standard datasets are pulled
directly from their canonical URLs and cached under ~/.contextpack/eval_cache/.
The optional ``[evals]`` extra (the HuggingFace ``datasets`` library) is NOT
required.
"""
import argparse
import asyncio
import json
import logging
import os
from dataclasses import dataclass

from rich.console import Console
from rich.table import Table

from evals.runner import EvalRunner
from evals.codebook_bench import CodebookBenchRunner
from evals.benchmarks.standard_runner import StandardBenchRunner
from evals.benchmarks.loaders import load_squad, load_gsm8k, load_truthfulqa
from evals.benchmarks.cost import estimate_cost, format_estimate

RAW_RESULTS_PATH = "evals/raw_results.jsonl"
CHECKPOINT_DIR = "evals/checkpoints"

# Approx cap of each dataset (used only for the help/estimate copy).
DATASET_MAX = {"gsm8k": 1319, "squad": 5900, "truthfulqa": 817}
COST_CONFIRM_THRESHOLD = 1.00  # USD

logging.basicConfig(level=logging.INFO, format="%(message)s")
for noisy in ("httpx", "httpcore", "aiosqlite"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


@dataclass
class SuiteRow:
    """One row in the combined benchmark table."""
    name: str
    n: int
    baseline: float        # 0..1
    compressed: float      # 0..1
    delta: float
    compression_pct: float
    tokens_saved: int
    ci_note: str = ""      # optional CI string for compressed/codebook column


# ---------------------------------------------------------------------------
# Tier execution
# ---------------------------------------------------------------------------

async def _run_workload(model: str) -> SuiteRow:
    """Tier 1 — existing EvalRunner over the workload CASES."""
    runner = EvalRunner(model=model)
    results, stats = await runner.run()
    n = sum(s.n for s in stats)
    base = sum(s.baseline_accuracy * s.n for s in stats) / n if n else 0
    comp = sum(s.compressed_accuracy * s.n for s in stats) / n if n else 0
    pct = sum(s.avg_compression_pct * s.n for s in stats) / n if n else 0
    saved = sum(s.total_tokens_saved for s in stats)
    return SuiteRow(
        name="workload", n=n, baseline=base, compressed=comp,
        delta=comp - base, compression_pct=pct, tokens_saved=saved,
    )


async def _run_codebook(model: str) -> tuple[SuiteRow, list]:
    """Tier 1 — codebook benchmark (the differentiator)."""
    runner = CodebookBenchRunner(model=model)
    all_results = await runner.run()
    summaries = runner.summarize(all_results)
    total_turns = sum(s.turns for s in summaries)
    if total_turns == 0:
        return SuiteRow("codebook", 0, 0, 0, 0, 0, 0), summaries
    base = sum(s.baseline_accuracy * s.turns for s in summaries) / total_turns
    comp = sum(s.codebook_accuracy * s.turns for s in summaries) / total_turns
    base_tok = sum(s.baseline_tokens for s in summaries)
    cb_tok = sum(s.codebook_tokens for s in summaries)
    saved = base_tok - cb_tok
    pct = (saved / base_tok * 100) if base_tok else 0
    return SuiteRow(
        name="codebook", n=total_turns, baseline=base, compressed=comp,
        delta=comp - base, compression_pct=pct, tokens_saved=saved,
    ), summaries


def _append_raw_results(name: str, results: list) -> None:
    """Append per-case results to evals/raw_results.jsonl so a run can be analyzed later.

    One JSON object per case: benchmark, case_id, baseline_score, compressed_score,
    original_tokens, compressed_tokens."""
    os.makedirs(os.path.dirname(RAW_RESULTS_PATH) or ".", exist_ok=True)
    with open(RAW_RESULTS_PATH, "a") as f:
        for r in results:
            f.write(json.dumps({
                "benchmark": name,
                "case_id": r.case_id,
                "baseline_score": r.baseline_score,
                "compressed_score": r.compressed_score,
                "original_tokens": r.original_tokens,
                "compressed_tokens": r.compressed_tokens,
            }) + "\n")


async def _run_standard(name: str, cases, model: str, concurrency: int = 8,
                        resume: bool = False) -> SuiteRow | None:
    """Tier 2/3 — a standard benchmark via StandardBenchRunner."""
    if not cases:
        logger.warning("Benchmark '%s' has no cases (download failed or empty); skipping.", name)
        return None
    runner = StandardBenchRunner(model=model, concurrency=concurrency)
    checkpoint_path = None
    if resume:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{name}.jsonl")
    results, summary = await runner.run(
        name, cases, concurrency=concurrency, checkpoint_path=checkpoint_path
    )
    _append_raw_results(name, results)
    ci_note = ""
    if summary.compressed_ci:
        lo, hi = summary.compressed_ci
        ci_note = f"[{lo:.0%}-{hi:.0%}]"
    return SuiteRow(
        name=name, n=summary.n,
        baseline=summary.baseline_mean, compressed=summary.compressed_mean,
        delta=summary.delta, compression_pct=summary.avg_compression_pct,
        tokens_saved=summary.total_tokens_saved, ci_note=ci_note,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _verdict(rows: list[SuiteRow]) -> tuple[bool, float]:
    """Overall pass/fail: weighted-mean compressed accuracy within 2pp of baseline."""
    total_n = sum(r.n for r in rows)
    if total_n == 0:
        return False, 0.0
    base = sum(r.baseline * r.n for r in rows) / total_n
    comp = sum(r.compressed * r.n for r in rows) / total_n
    return (comp >= base - 0.02), comp - base


def print_report(rows: list[SuiteRow], codebook_summaries: list, tier: int):
    console = Console()

    table = Table(title=f"ContextPack Benchmark Suite — Tier {tier}")
    table.add_column("Benchmark", style="cyan")
    table.add_column("N", justify="right")
    table.add_column("Baseline", justify="right")
    table.add_column("Compressed", justify="right")
    table.add_column("Δ", justify="right")
    table.add_column("Compression", justify="right")
    table.add_column("Tokens Saved", justify="right")

    for r in rows:
        delta_style = "green" if r.delta >= -0.02 else "red"
        comp_cell = f"{r.compressed:.1%}"
        if r.ci_note:
            comp_cell += f" {r.ci_note}"
        table.add_row(
            r.name, str(r.n),
            f"{r.baseline:.1%}", comp_cell,
            f"[{delta_style}]{r.delta:+.1%}[/{delta_style}]",
            f"{r.compression_pct:.0f}%", f"{r.tokens_saved:,}",
        )
    console.print(table)

    # Codebook per-scenario detail (the differentiator deserves its own breakout)
    if codebook_summaries:
        cb = Table(title="Codebook benchmark — per scenario (negotiated session compression)")
        cb.add_column("Scenario", style="magenta")
        cb.add_column("Turns", justify="right")
        cb.add_column("Baseline Acc", justify="right")
        cb.add_column("Codebook Acc", justify="right")
        cb.add_column("Baseline Tok", justify="right")
        cb.add_column("Codebook Tok", justify="right")
        cb.add_column("% Saved", justify="right")
        for s in codebook_summaries:
            cb.add_row(
                s.scenario_id, str(s.turns),
                f"{s.baseline_accuracy:.0%}", f"{s.codebook_accuracy:.0%}",
                f"{s.baseline_tokens:,}", f"{s.codebook_tokens:,}",
                f"{s.pct_saved:.0f}%",
            )
        console.print(cb)

    total_n = sum(r.n for r in rows)
    overall_saved = sum(r.tokens_saved for r in rows)
    base = sum(r.baseline * r.n for r in rows) / total_n if total_n else 0
    comp = sum(r.compressed * r.n for r in rows) / total_n if total_n else 0
    console.print(
        f"\n[bold]OVERALL:[/bold] {total_n} cases | "
        f"Baseline {base:.1%} → Compressed {comp:.1%} (Δ {comp - base:+.1%}) | "
        f"{overall_saved:,} tokens saved"
    )

    passed, delta = _verdict(rows)
    if passed:
        console.print("[bold green]✓ VERDICT: Compression preserves accuracy[/bold green]")
    else:
        console.print(
            f"[bold red]✗ VERDICT: Compression degrades accuracy by {-delta:.1%} — investigate[/bold red]"
        )


def save_markdown_report(rows: list[SuiteRow], codebook_summaries: list, tier: int, path="evals/RESULTS.md"):
    lines = [f"# ContextPack Benchmark Suite — Tier {tier}\n"]
    lines.append("| Benchmark | N | Baseline | Compressed | Δ | Compression | Tokens Saved |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        comp = f"{r.compressed:.1%}"
        if r.ci_note:
            comp += f" {r.ci_note}"
        lines.append(
            f"| {r.name} | {r.n} | {r.baseline:.1%} | {comp} | "
            f"{r.delta:+.1%} | {r.compression_pct:.0f}% | {r.tokens_saved:,} |"
        )

    total_n = sum(r.n for r in rows)
    overall_saved = sum(r.tokens_saved for r in rows)
    base = sum(r.baseline * r.n for r in rows) / total_n if total_n else 0
    comp = sum(r.compressed * r.n for r in rows) / total_n if total_n else 0
    passed, delta = _verdict(rows)
    verdict = "✓ Compression preserves accuracy" if passed else f"✗ Compression degrades accuracy by {-delta:.1%}"
    lines.append(
        f"\n**Total: {total_n} cases, {overall_saved:,} tokens saved** "
        f"(baseline {base:.1%} → compressed {comp:.1%}, Δ {comp - base:+.1%}) — {verdict}\n"
    )

    if codebook_summaries:
        lines.append("## Codebook benchmark — per scenario (the differentiator vs headroom)\n")
        lines.append("| Scenario | Turns | Baseline Acc | Codebook Acc | Baseline Tok | Codebook Tok | % Saved |")
        lines.append("|---|---|---|---|---|---|---|")
        for s in codebook_summaries:
            lines.append(
                f"| {s.scenario_id} | {s.turns} | {s.baseline_accuracy:.0%} | "
                f"{s.codebook_accuracy:.0%} | {s.baseline_tokens:,} | {s.codebook_tokens:,} | "
                f"{s.pct_saved:.0f}% |"
            )
        lines.append(
            "\n_Note: codebook token savings reflect the real stateful protocol "
            "(symbol reference after a one-time legend); accuracy tests whether compact "
            "symbolic reference preserves answers in a stateless eval. See "
            "`evals/codebook_bench.py` docstring for the full honest caveat._\n"
        )

    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _estimate_suite_cost(tier: int, model: str, std_cases: dict) -> object:
    """Estimate total API cost for this run BEFORE making any calls.

    Samples the first few real prompts from each loaded standard benchmark to get
    a per-benchmark avg input token count (no API calls), then sums:
      - Tier 1 fixed cost: workload (~30 cases x 2 calls) + codebook (~21 turns x 2)
      - Tier 2/3 standard benchmarks: num_cases x 2 calls (+ judge call for TruthfulQA)
    Returns a single CostEstimate covering the whole run.
    """
    total_calls = 0
    total_in = 0
    total_out = 0

    # --- Tier 1 fixed-ish costs (workload + codebook). Rough but bounded. ---
    # Workload: ~30 cases x 2 calls, prompts ~600 in / 120 out.
    wl = estimate_cost(model, num_cases=30, avg_input_tokens=600)
    # Codebook: ~21 turns total across 3 scenarios x 2 conditions; accumulating
    # message arrays grow, so use a conservative ~900 avg input tokens.
    cb = estimate_cost(model, num_cases=21, avg_input_tokens=900)
    for e in (wl, cb):
        total_calls += e.total_calls
        total_in += e.est_input_tokens
        total_out += e.est_output_tokens

    # --- Standard benchmarks for this tier ---
    runner = StandardBenchRunner(model=model)
    for name, cases in std_cases.items():
        if not cases:
            continue
        avg_in = runner.estimate_avg_input_tokens(cases, sample=5)
        # TruthfulQA uses an LLM judge: +2 judge calls per case (baseline + compressed).
        judge = 2 * len(cases) if name == "truthfulqa" else 0
        e = estimate_cost(model, num_cases=len(cases), avg_input_tokens=avg_in,
                          judge_calls=judge)
        total_calls += e.total_calls
        total_in += e.est_input_tokens
        total_out += e.est_output_tokens

    from evals.benchmarks.cost import CostEstimate, PRICING
    price = PRICING.get(model, PRICING["gpt-4o-mini"])
    cost = (total_in / 1e6) * price["input"] + (total_out / 1e6) * price["output"]
    return CostEstimate(
        total_calls=total_calls, est_input_tokens=total_in,
        est_output_tokens=total_out, est_cost_usd=cost, model=model,
    )


async def run_suite(tier: int, n: int, model: str, concurrency: int = 8,
                    yes: bool = False, resume: bool = False):
    console = Console()
    rows: list[SuiteRow] = []
    codebook_summaries: list = []

    # --- Load standard datasets up front so we can both estimate cost and run ---
    std_cases: dict = {}
    if tier >= 2:
        std_cases["squad"] = load_squad(n)
    if tier >= 3:
        std_cases["gsm8k"] = load_gsm8k(n)
        std_cases["truthfulqa"] = load_truthfulqa(n)

    # --- Cost estimate + confirmation gate ---
    est = _estimate_suite_cost(tier, model, std_cases)
    console.print(f"[bold yellow]Cost estimate (tier {tier}, n={n}):[/bold yellow] "
                  f"{format_estimate(est)}")
    if est.est_cost_usd > COST_CONFIRM_THRESHOLD and not yes:
        console.print(
            f"[bold]This run is estimated to cost ${est.est_cost_usd:.2f} "
            f"(> ${COST_CONFIRM_THRESHOLD:.2f}).[/bold]"
        )
        try:
            reply = input("Proceed? [y/N] ").strip().lower()
        except EOFError:
            reply = ""
        if reply not in ("y", "yes"):
            console.print("[red]Aborted by user — no API calls made.[/red]")
            return
    elif est.est_cost_usd > COST_CONFIRM_THRESHOLD and yes:
        console.print(f"[dim]--yes set: proceeding despite ${est.est_cost_usd:.2f} estimate.[/dim]")

    # Truncate raw results for a fresh (non-resume) run so analysis isn't polluted
    # by an earlier run; on resume we keep appending.
    if not resume and os.path.exists(RAW_RESULTS_PATH):
        open(RAW_RESULTS_PATH, "w").close()

    # --- Tier 1: workload + codebook (always) ---
    console.print(f"[bold]Running workload benchmark (model={model})...[/bold]")
    rows.append(await _run_workload(model))

    console.print(f"[bold]Running codebook benchmark (model={model})...[/bold]")
    cb_row, codebook_summaries = await _run_codebook(model)
    rows.append(cb_row)

    # --- Tier 2: SQuAD context compression ---
    if tier >= 2:
        console.print(f"[bold]Running SQuAD context-compression benchmark (n={n})...[/bold]")
        row = await _run_standard("squad", std_cases.get("squad"), model,
                                  concurrency=concurrency, resume=resume)
        if row:
            rows.append(row)

    # --- Tier 3: GSM8K + TruthfulQA non-interference ---
    if tier >= 3:
        console.print(f"[bold]Running GSM8K benchmark (n={n})...[/bold]")
        row = await _run_standard("gsm8k", std_cases.get("gsm8k"), model,
                                  concurrency=concurrency, resume=resume)
        if row:
            rows.append(row)

        console.print(f"[bold]Running TruthfulQA benchmark (n={n})...[/bold]")
        row = await _run_standard("truthfulqa", std_cases.get("truthfulqa"), model,
                                  concurrency=concurrency, resume=resume)
        if row:
            rows.append(row)

    console.print()
    print_report(rows, codebook_summaries, tier)
    save_markdown_report(rows, codebook_summaries, tier)
    console.print("\n[dim]Markdown report saved to evals/RESULTS.md[/dim]")
    if tier >= 2 and os.path.exists(RAW_RESULTS_PATH):
        console.print(f"[dim]Per-case raw results saved to {RAW_RESULTS_PATH}[/dim]")


def main():
    parser = argparse.ArgumentParser(
        description="ContextPack tiered benchmark suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Max available N per standard dataset:\n"
            "  GSM8K      ~1319 cases\n"
            "  SQuAD v2   ~5900 answerable cases\n"
            "  TruthfulQA ~817 cases\n"
            "Cost is estimated and printed before any API calls; runs over "
            "$1.00 prompt for confirmation unless --yes is passed."
        ),
    )
    parser.add_argument("--tier", type=int, default=1, choices=[1, 2, 3],
                        help="1=workload+codebook, 2=+SQuAD, 3=+GSM8K+TruthfulQA")
    parser.add_argument("--n", type=int, default=20,
                        help="N per standard benchmark (max: gsm8k~1319, squad~5900, truthfulqa~817)")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Concurrent API calls per standard benchmark (default 8)")
    parser.add_argument("--yes", action="store_true",
                        help="Skip the cost-confirmation prompt (for non-interactive runs)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an interrupted run from per-benchmark checkpoints in "
                             "evals/checkpoints/")
    args = parser.parse_args()
    asyncio.run(run_suite(args.tier, args.n, args.model,
                          concurrency=args.concurrency, yes=args.yes, resume=args.resume))


if __name__ == "__main__":
    main()
