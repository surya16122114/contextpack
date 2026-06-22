"""
Codebook benchmark — tests ContextPack's UNIQUE feature: the negotiated session codebook.

Simulates a multi-turn conversation where a large shared context (e.g. a codebase
description, schema, or doc) repeats across turns. Measures:
  1. Does codebook compression preserve answer correctness across turns?
  2. How many tokens does the codebook save by the final turn?

This is the differentiator vs headroom (which has no negotiated codebook).

METHODOLOGY — real stateful multi-turn conversations.
-----------------------------------------------------
Both conditions are run as genuine accumulating chats (the full message array is
re-sent each turn, exactly like a real session), so the model always has access
to whatever lives in the history.

  BASELINE: the shared context is repeated inside EVERY user turn. Over N turns
            the prompt pays for N copies of the context.
  CODEBOOK: the shared context appears ONCE as a system 'legend'
            ([CP_1] = <context>) — exactly what the negotiator injects in the
            live proxy. Every user turn then references [CP_1] instead of
            repeating the context. The legend persists, so the model keeps every
            fact; it simply stops paying to re-state it.

We measure per turn: (a) was the answer correct, (b) what did the prompt cost.
Token savings come from not repeating the context; correctness tests whether
symbolic reference preserves the answer. This faithfully mirrors the proxy's
real behaviour — no stateless approximation.
"""
import asyncio
import logging
import uuid
from dataclasses import dataclass

from contextpack.config import settings
from contextpack.codebook import CodebookManager
from contextpack.compressor import Compressor
from contextpack.extractor import PatternExtractor
from contextpack import storage
from evals.runner import EvalRunner

logger = logging.getLogger(__name__)


# A multi-turn scenario: shared context + a sequence of (question, expected) turns
@dataclass
class CodebookScenario:
    id: str
    shared_context: str        # repeated every turn
    turns: list[tuple[str, str]]  # (question, expected_substring)
    descriptor: str = "the shared specification defined earlier"  # short name for the symbol reminder


SCENARIOS = [
    CodebookScenario(
        id="auth_service",
        shared_context=(
            "System: The PaymentGateway service processes transactions through Stripe. "
            "It validates card details, applies a 2.9% plus 30 cent fee, stores records in "
            "PostgreSQL table 'transactions', retries failed charges up to 3 times with "
            "exponential backoff, and emits a 'payment.completed' event to Kafka topic 'payments' on success."
        ),
        turns=[
            ("What payment processor does the service use?", "stripe"),
            ("What is the percentage fee?", "2.9"),
            ("Which database table stores records?", "transactions"),
            ("How many retries for failed charges?", "3"),
            ("What Kafka topic gets the success event?", "payments"),
            ("What event name is emitted on success?", "payment.completed"),
        ],
        descriptor="the PaymentGateway service spec",
    ),
    CodebookScenario(
        id="data_schema",
        shared_context=(
            "System: The analytics warehouse defines the 'fact_orders' table with the following columns: "
            "order_id (BIGINT, primary key), customer_id (BIGINT, foreign key to dim_customer.customer_id), "
            "order_ts (TIMESTAMP, in UTC), status (VARCHAR, one of 'pending', 'shipped', 'delivered', 'cancelled'), "
            "total_amount (DECIMAL(12,2)), currency (CHAR(3), defaults to 'USD'), and is_refunded (BOOLEAN, defaults to false). "
            "The table is partitioned by month on order_ts and clustered by customer_id. "
            "Rows are loaded nightly from the OLTP replica via a dbt incremental model keyed on order_id."
        ),
        turns=[
            ("What is the primary key of fact_orders?", "order_id"),
            ("Which column does customer_id reference?", "dim_customer"),
            ("What timezone is order_ts stored in?", "utc"),
            ("What is the default currency?", "usd"),
            ("What boolean column tracks refunds?", "is_refunded"),
            ("How is the table partitioned?", "month"),
            ("What tool loads the rows nightly?", "dbt"),
        ],
        descriptor="the fact_orders warehouse schema",
    ),
    CodebookScenario(
        id="api_spec",
        shared_context=(
            "System: The Inventory REST API is served at base path /api/v2. "
            "GET /api/v2/items lists items and accepts query params 'page' (default 1) and 'limit' (default 50, max 200). "
            "POST /api/v2/items creates an item and requires a JSON body with 'sku' (string) and 'quantity' (integer >= 0); "
            "it returns 201 with the created resource. "
            "All requests must include an 'Authorization: Bearer <token>' header; missing or invalid tokens return 401. "
            "Rate limiting is 100 requests per minute per API key, and exceeding it returns 429 with a Retry-After header."
        ),
        turns=[
            ("What is the base path of the API?", "/api/v2"),
            ("What is the default value of the limit query param?", "50"),
            ("What is the maximum allowed limit?", "200"),
            ("What status code does a successful item creation return?", "201"),
            ("What header is required for authorization?", "bearer"),
            ("What status code is returned for an invalid token?", "401"),
            ("What is the rate limit per minute?", "100"),
            ("What status code is returned when the rate limit is exceeded?", "429"),
        ],
        descriptor="the Inventory REST API spec",
    ),
]


@dataclass
class CodebookTurnResult:
    turn: int
    baseline_correct: bool
    codebook_correct: bool
    baseline_tokens: int
    codebook_tokens: int


@dataclass
class CodebookScenarioSummary:
    scenario_id: str
    turns: int
    baseline_accuracy: float
    codebook_accuracy: float
    baseline_tokens: int
    codebook_tokens: int
    tokens_saved: int
    pct_saved: float


class CodebookBenchRunner:
    def __init__(self, model="gpt-4o-mini", api_key=None):
        self.eval = EvalRunner(model=model, api_key=api_key)
        self.extractor = PatternExtractor()

    def _count_messages_tokens(self, messages: list[dict]) -> int:
        """Total prompt tokens for a message array (what the turn actually costs)."""
        return sum(self.extractor.count_tokens(m.get("content", "")) for m in messages)

    async def run_scenario(self, scenario: CodebookScenario) -> list[CodebookTurnResult]:
        """
        Run the scenario as TWO real, stateful multi-turn conversations.

        This is the honest test: both conditions send the full accumulating
        message array each turn (a real chat), so the model genuinely has access
        to whatever is in the history.

          BASELINE:  the full shared_context is repeated inside EVERY user turn.
                     Over N turns the model pays for N copies of the context.

          CODEBOOK:  the shared_context appears ONCE as a system 'legend'
                     ([CP_1] = <context>) — exactly what the negotiator injects.
                     Every user turn then references [CP_1] instead of repeating
                     the context. The legend persists in history, so the model
                     still has every fact; it just isn't paying to re-state it.

        We measure, per turn: was the answer correct, and what did the prompt cost.
        Token savings come from NOT repeating the context each turn; correctness
        tests whether symbolic reference preserves the answer.
        """
        results = []
        SYMBOL = "[CP_1]"

        # --- Baseline conversation: context repeated in every user turn ---
        baseline_msgs: list[dict] = []
        baseline_correct, baseline_tokens = [], []
        for q, exp in scenario.turns:
            user_content = f"{scenario.shared_context}\n\nQuestion: {q}\nAnswer concisely:"
            baseline_msgs.append({"role": "user", "content": user_content})
            tokens_this_turn = self._count_messages_tokens(baseline_msgs)
            ans = await self.eval.call_llm_messages(baseline_msgs)
            baseline_msgs.append({"role": "assistant", "content": ans})
            baseline_correct.append(exp.lower() in ans.lower())
            baseline_tokens.append(tokens_this_turn)

        # --- Codebook conversation: legend stated once as a system message ---
        codebook_msgs: list[dict] = [
            {"role": "system",
             "content": f"Session codebook: {SYMBOL} = {scenario.shared_context}\n"
                        f"When you see {SYMBOL}, treat it as the full text above."}
        ]
        codebook_correct, codebook_tokens = [], []
        for q, exp in scenario.turns:
            user_content = f"Regarding {SYMBOL}: {q}\nAnswer concisely:"
            codebook_msgs.append({"role": "user", "content": user_content})
            tokens_this_turn = self._count_messages_tokens(codebook_msgs)
            ans = await self.eval.call_llm_messages(codebook_msgs)
            codebook_msgs.append({"role": "assistant", "content": ans})
            codebook_correct.append(exp.lower() in ans.lower())
            codebook_tokens.append(tokens_this_turn)

        for i in range(len(scenario.turns)):
            results.append(CodebookTurnResult(
                turn=i + 1,
                baseline_correct=baseline_correct[i],
                codebook_correct=codebook_correct[i],
                baseline_tokens=baseline_tokens[i],
                codebook_tokens=codebook_tokens[i],
            ))
        return results

    async def run(self) -> dict[str, list[CodebookTurnResult]]:
        """Run every scenario and return {scenario_id: [turn results]}."""
        all_results: dict[str, list[CodebookTurnResult]] = {}
        for scenario in SCENARIOS:
            try:
                all_results[scenario.id] = await self.run_scenario(scenario)
            except Exception as e:
                logger.error("codebook scenario %s failed: %s", scenario.id, e)
                all_results[scenario.id] = []
        return all_results

    def summarize(self, all_results: dict[str, list[CodebookTurnResult]]) -> list[CodebookScenarioSummary]:
        """Per-scenario: baseline accuracy, codebook accuracy, total baseline tokens,
        total codebook tokens, % saved."""
        summaries: list[CodebookScenarioSummary] = []
        for scenario_id, turn_results in all_results.items():
            n = len(turn_results)
            if n == 0:
                summaries.append(CodebookScenarioSummary(
                    scenario_id=scenario_id, turns=0,
                    baseline_accuracy=0.0, codebook_accuracy=0.0,
                    baseline_tokens=0, codebook_tokens=0,
                    tokens_saved=0, pct_saved=0.0,
                ))
                continue
            base_acc = sum(1 for r in turn_results if r.baseline_correct) / n
            cb_acc = sum(1 for r in turn_results if r.codebook_correct) / n
            base_tok = sum(r.baseline_tokens for r in turn_results)
            cb_tok = sum(r.codebook_tokens for r in turn_results)
            saved = base_tok - cb_tok
            pct = (saved / base_tok * 100) if base_tok else 0.0
            summaries.append(CodebookScenarioSummary(
                scenario_id=scenario_id, turns=n,
                baseline_accuracy=base_acc, codebook_accuracy=cb_acc,
                baseline_tokens=base_tok, codebook_tokens=cb_tok,
                tokens_saved=saved, pct_saved=pct,
            ))
        return summaries
