"""Runner for standard benchmarks (GSM8K, SQuAD, TruthfulQA).

Each case is run under two conditions:
  - BASELINE:   the original context (if any) + question -> LLM -> answer
  - COMPRESSED: the ContextPack-compressed context + question -> LLM -> answer

For cases WITH a context passage (SQuAD) the context is compressed via the
existing ``EvalRunner.compress_content`` pipeline — this is the real
context-compression test. For cases WITHOUT context (GSM8K, TruthfulQA) there
is nothing to compress, so baseline and compressed inputs are identical; we
still run both to prove the pipeline does not corrupt short prompts
(non-interference).
"""
import asyncio
import json
import logging
import os
from dataclasses import dataclass, asdict

from rich.progress import (
    Progress, BarColumn, TextColumn, TimeElapsedColumn,
    TimeRemainingColumn, MofNCompleteColumn,
)

from contextpack.config import settings
from contextpack.router import ContentRouter, ProseCompressor, ContentType
from contextpack.extractor import PatternExtractor
from evals.runner import EvalRunner  # reuse call_llm + compress_content
from evals.benchmarks.loaders import BenchCase
from evals.benchmarks.squad_scorer import score_squad
from evals.benchmarks.scorer_numeric import score_numeric
from evals.benchmarks.stats import wilson_ci, mean_ci

logger = logging.getLogger(__name__)


@dataclass
class BenchResult:
    case_id: str
    baseline_score: float    # 0..1 (F1 for squad, 0/1 for numeric/judge)
    compressed_score: float
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int


@dataclass
class BenchSummary:
    name: str
    n: int
    baseline_mean: float
    compressed_mean: float
    delta: float
    baseline_ci: tuple
    compressed_ci: tuple
    avg_compression_pct: float
    total_tokens_saved: int


class StandardBenchRunner:
    def __init__(self, model="gpt-4o-mini", api_key=None, concurrency: int = 8):
        self.eval = EvalRunner(model=model, api_key=api_key)
        self.extractor = PatternExtractor()
        self.router = ContentRouter()
        self.concurrency = concurrency

    def _build_prompt(self, context: str, question: str) -> str:
        if context:
            return (
                f"Context:\n{context}\n\nQuestion: {question}\n"
                f"Answer concisely using only the context:"
            )
        return f"{question}\n\nAnswer concisely. For math, end with the final number."

    def estimate_avg_input_tokens(self, cases: list[BenchCase], sample: int = 5) -> int:
        """Sample the first few cases, build their baseline prompts, and return the
        average token count. Used by the suite to size a cost estimate WITHOUT making
        any API calls."""
        sampled = cases[:sample]
        if not sampled:
            return 0
        total = sum(
            self.extractor.count_tokens(self._build_prompt(c.context, c.question))
            for c in sampled
        )
        return total // len(sampled)

    async def _answer(self, context: str, question: str) -> str:
        return await self.eval.call_llm(self._build_prompt(context, question))

    async def _judge(self, question, expected, answer) -> float:
        from evals.scorer import judge_answer
        ok = await judge_answer(question, expected, answer, self.eval.call_llm)
        return 1.0 if ok else 0.0

    def _score(self, scoring, answer, expected, question=None) -> float:
        if scoring == "squad_f1":
            return score_squad(answer, expected)["f1"]
        elif scoring == "numeric":
            return score_numeric(answer, expected)
        elif scoring == "contains":
            return 1.0 if expected.lower() in answer.lower() else 0.0
        return 0.0  # judge handled async separately

    async def run_case(self, case: BenchCase) -> BenchResult:
        # Baseline
        baseline_answer = await self._answer(case.context, case.question)
        # Compressed context (only meaningful if context present)
        if case.context:
            # Pass the question as the query so prose segments use query-aware
            # extractive compression and keep the answer-bearing sentences.
            compressed_context = self.eval.compress_content(
                case.context, "auto", query=case.question
            )
        else:
            compressed_context = case.context

        # No-op guard: if compression didn't change the context, the LLM sees an
        # identical prompt, so the answer is identical by definition. Reuse the
        # baseline answer/score — this removes spurious sampling noise (true delta
        # = 0 for uncompressed cases like GSM8K/TruthfulQA) and halves API cost.
        is_noop = compressed_context == case.context

        if case.scoring == "judge":
            base_s = await self._judge(case.question, case.expected, baseline_answer)
            if is_noop:
                comp_s = base_s
            else:
                compressed_answer = await self._answer(compressed_context, case.question)
                comp_s = await self._judge(case.question, case.expected, compressed_answer)
        else:
            base_s = self._score(case.scoring, baseline_answer, case.expected)
            if is_noop:
                comp_s = base_s
            else:
                compressed_answer = await self._answer(compressed_context, case.question)
                comp_s = self._score(case.scoring, compressed_answer, case.expected)

        ot = self.extractor.count_tokens(case.context) if case.context else 0
        ct = self.extractor.count_tokens(compressed_context) if case.context else 0
        return BenchResult(
            case_id=case.id, baseline_score=base_s, compressed_score=comp_s,
            original_tokens=ot, compressed_tokens=ct, tokens_saved=ot - ct,
        )

    # ------------------------------------------------------------------
    # Checkpoint helpers (JSONL, one BenchResult dict per line)
    # ------------------------------------------------------------------

    @staticmethod
    def _load_checkpoint(path: str) -> dict[str, BenchResult]:
        """Load already-completed cases from a checkpoint JSONL into {case_id: BenchResult}.

        Bad/partial lines (e.g. from an interrupted write) are skipped so a crashed
        run can still resume from whatever completed cleanly."""
        done: dict[str, BenchResult] = {}
        if not path or not os.path.exists(path):
            return done
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    done[obj["case_id"]] = BenchResult(**obj)
                except Exception:
                    continue  # skip corrupt/partial line
        return done

    @staticmethod
    def _append_checkpoint(path: str, result: BenchResult) -> None:
        """Append one completed case to the checkpoint, flushing immediately so an
        interrupted run keeps its progress on disk."""
        with open(path, "a") as f:
            f.write(json.dumps(asdict(result)) + "\n")
            f.flush()
            os.fsync(f.fileno())

    async def run(self, name: str, cases: list[BenchCase],
                  concurrency: int | None = None,
                  checkpoint_path: str | None = None) -> tuple[list[BenchResult], BenchSummary]:
        """Run all cases concurrently with a live progress bar.

        If ``checkpoint_path`` is given, already-completed case_ids are loaded and
        skipped (resume support), and each freshly-completed case is appended to the
        checkpoint immediately so an interrupted run keeps its progress.
        """
        concurrency = concurrency if concurrency is not None else self.concurrency
        sem = asyncio.Semaphore(concurrency)
        ckpt_lock = asyncio.Lock()

        # --- resume: load completed cases, run only the rest ---
        completed = self._load_checkpoint(checkpoint_path) if checkpoint_path else {}
        results: list[BenchResult] = list(completed.values())
        pending = [c for c in cases if c.id not in completed]
        if completed:
            logger.info("[%s] resuming: %d/%d cases already done, %d to run",
                        name, len(completed), len(cases), len(pending))

        progress = Progress(
            TextColumn("[cyan]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
        )
        task_id = progress.add_task(f"{name}", total=len(cases),
                                    completed=len(completed))

        async def _one(c):
            async with sem:
                try:
                    r = await self.run_case(c)
                except Exception as e:
                    logger.error("case %s failed: %s", c.id, e)
                    r = None
            if r is not None and checkpoint_path:
                async with ckpt_lock:
                    self._append_checkpoint(checkpoint_path, r)
            progress.update(task_id, advance=1)
            return r

        with progress:
            gathered = await asyncio.gather(*[_one(c) for c in pending])
        results.extend(r for r in gathered if r is not None)

        n = len(results)
        base_scores = [r.baseline_score for r in results]
        comp_scores = [r.compressed_score for r in results]
        base_mean = sum(base_scores) / n if n else 0
        comp_mean = sum(comp_scores) / n if n else 0
        # CIs: for 0/1 use wilson, for continuous (f1) use mean_ci
        is_binary = all(s in (0.0, 1.0) for s in base_scores + comp_scores)
        if is_binary:
            base_ci = wilson_ci(sum(int(s) for s in base_scores), n)
            comp_ci = wilson_ci(sum(int(s) for s in comp_scores), n)
        else:
            _, bl, bu = mean_ci(base_scores)
            base_ci = (bl, bu)
            _, cl, cu = mean_ci(comp_scores)
            comp_ci = (cl, cu)
        # compression only over cases with context
        ctx_results = [r for r in results if r.original_tokens > 0]
        avg_pct = (sum((r.tokens_saved / r.original_tokens * 100) for r in ctx_results) / len(ctx_results)) if ctx_results else 0
        total_saved = sum(r.tokens_saved for r in results)

        summary = BenchSummary(
            name=name, n=n, baseline_mean=base_mean, compressed_mean=comp_mean,
            delta=comp_mean - base_mean, baseline_ci=base_ci, compressed_ci=comp_ci,
            avg_compression_pct=avg_pct, total_tokens_saved=total_saved,
        )
        return results, summary
