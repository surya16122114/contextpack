"""Estimate API cost before running a benchmark so the user isn't surprised."""
from dataclasses import dataclass

# Price per 1M tokens (USD). Update as needed.
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00},
}


@dataclass
class CostEstimate:
    total_calls: int
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    model: str


def estimate_cost(model: str, num_cases: int, avg_input_tokens: int,
                  calls_per_case: int = 2, avg_output_tokens: int = 120,
                  judge_calls: int = 0) -> CostEstimate:
    """
    Estimate cost. Each case typically makes 2 calls (baseline + compressed).
    judge_calls adds extra calls if LLM-judge scoring is used.
    """
    price = PRICING.get(model, PRICING["gpt-4o-mini"])
    total_calls = num_cases * calls_per_case + judge_calls
    in_tok = total_calls * avg_input_tokens
    out_tok = total_calls * avg_output_tokens
    cost = (in_tok / 1e6) * price["input"] + (out_tok / 1e6) * price["output"]
    return CostEstimate(
        total_calls=total_calls, est_input_tokens=in_tok,
        est_output_tokens=out_tok, est_cost_usd=cost, model=model,
    )


def format_estimate(est: CostEstimate) -> str:
    return (f"~{est.total_calls} API calls | "
            f"~{est.est_input_tokens:,} in + ~{est.est_output_tokens:,} out tokens | "
            f"est. ${est.est_cost_usd:.3f} on {est.model}")
