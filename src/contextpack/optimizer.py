"""
Token Budget Optimizer — given a token budget, decide what to do with each segment.

Strategy per segment (ordered by aggression):
  1. KEEP      — fits in budget, no action needed
  2. COMPRESS  — apply content-type compression (JSON/code/log)
  3. REF       — strip and store as lazy reference
  4. SUMMARIZE — use LLM to summarize (most aggressive)
  5. TRUNCATE  — hard truncate as last resort

The optimizer maximizes information density within the budget.
"""

import logging
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Callable

logger = logging.getLogger(__name__)


class Strategy(Enum):
    KEEP = "keep"
    COMPRESS = "compress"
    REF = "ref"
    SUMMARIZE = "summarize"
    TRUNCATE = "truncate"


@dataclass
class SegmentPlan:
    content: str
    content_type: str
    original_tokens: int
    strategy: Strategy
    estimated_tokens_after: int
    tokens_saved: int


@dataclass
class BudgetPlan:
    segments: list[SegmentPlan]
    total_original_tokens: int
    total_estimated_tokens: int
    total_tokens_saved: int
    budget_met: bool


class TokenBudgetOptimizer:
    """
    Given a token budget, plan the optimal compression strategy for messages.

    Usage:
        optimizer = TokenBudgetOptimizer(budget=8000)
        plan = optimizer.plan(messages, token_counter, content_router)
        # plan.segments tells you what to do with each piece
    """

    def __init__(
        self,
        budget: int = 8000,
        ref_threshold: int = 100,
        compress_threshold: int = 20,
        summarize_threshold: int = 300,
    ):
        self.budget = budget
        self.ref_threshold = ref_threshold
        self.compress_threshold = compress_threshold
        self.summarize_threshold = summarize_threshold

    def plan(
        self,
        messages: list[dict],
        token_counter: Callable[[str], int],
        content_router,
    ) -> BudgetPlan:
        """
        Analyze messages and return an optimal compression plan.

        Does NOT apply the plan — returns what should be done.
        Actual application is done by the compressor / refstore.
        """
        all_segments: list[SegmentPlan] = []
        total_tokens = 0

        for msg in messages:
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue

            role = msg.get("role", "system")
            segments = content_router.split_segments(content)

            for seg_text, seg_type in segments:
                tok = token_counter(seg_text)
                total_tokens += tok

                # Decide strategy
                strategy = self._choose_strategy(tok, seg_type.value, role)
                estimated = self._estimate_after(tok, strategy)

                all_segments.append(
                    SegmentPlan(
                        content=seg_text,
                        content_type=seg_type.value,
                        original_tokens=tok,
                        strategy=strategy,
                        estimated_tokens_after=estimated,
                        tokens_saved=tok - estimated,
                    )
                )

        total_after = sum(s.estimated_tokens_after for s in all_segments)

        return BudgetPlan(
            segments=all_segments,
            total_original_tokens=total_tokens,
            total_estimated_tokens=total_after,
            total_tokens_saved=total_tokens - total_after,
            budget_met=total_after <= self.budget,
        )

    def _choose_strategy(self, tokens: int, content_type: str, role: str) -> Strategy:
        """Choose the least aggressive strategy that saves enough tokens."""
        # System messages: always keep (they define behaviour)
        if role == "system" and tokens < self.summarize_threshold:
            return Strategy.KEEP

        if tokens < self.compress_threshold:
            return Strategy.KEEP

        if tokens < self.ref_threshold:
            if content_type in ("json", "code", "log", "stacktrace"):
                return Strategy.COMPRESS
            return Strategy.KEEP

        # Large content
        if tokens >= self.ref_threshold:
            if content_type in ("code", "json", "log", "stacktrace"):
                return Strategy.REF  # Structural: prefer ref (lossless)
            elif tokens >= self.summarize_threshold:
                return Strategy.SUMMARIZE  # Prose: summarize
            else:
                return Strategy.COMPRESS

        return Strategy.KEEP

    def _estimate_after(self, tokens: int, strategy: Strategy) -> int:
        """Estimate token count after applying strategy."""
        estimates = {
            Strategy.KEEP: tokens,
            Strategy.COMPRESS: max(3, int(tokens * 0.6)),  # ~40% savings typical
            Strategy.REF: 8,                               # placeholder is ~8 tokens
            Strategy.SUMMARIZE: min(tokens, 150),          # summary capped at 150
            Strategy.TRUNCATE: min(tokens, 200),
        }
        return estimates[strategy]

    def summary(self, plan: BudgetPlan) -> str:
        """Return a readable summary of the plan."""
        counts = Counter(s.strategy.value for s in plan.segments)
        return (
            f"Budget: {self.budget} | "
            f"Before: {plan.total_original_tokens} | "
            f"After: {plan.total_estimated_tokens} | "
            f"Saved: {plan.total_tokens_saved} | "
            f"Strategies: {dict(counts)} | "
            f"Budget met: {plan.budget_met}"
        )
