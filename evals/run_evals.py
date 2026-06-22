"""Run ContextPack accuracy benchmarks.

Usage:
    python -m evals.run_evals                    # all cases
    python -m evals.run_evals --limit 2          # 2 per category (cheaper)
    python -m evals.run_evals --judge            # use LLM judge for scoring
    python -m evals.run_evals --model gpt-4o     # different model
"""

import argparse
import asyncio
import logging

from evals.runner import EvalRunner
from evals.report import print_report, save_markdown_report

logging.basicConfig(level=logging.INFO, format="%(message)s")
# silence noisy libs
for noisy in ("httpx", "httpcore", "aiosqlite"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="cases per category")
    parser.add_argument("--judge", action="store_true", help="use LLM judge")
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    runner = EvalRunner(model=args.model, use_judge=args.judge)
    print(f"Running ContextPack benchmark (model={args.model}, judge={args.judge})...\n")
    results, stats = await runner.run(limit_per_category=args.limit)
    print_report(results, stats)
    save_markdown_report(results, stats)
    print(f"\nMarkdown report saved to evals/RESULTS.md")


if __name__ == "__main__":
    asyncio.run(main())
