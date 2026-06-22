"""Numeric answer scoring for GSM8K-style tasks."""
import re


def score_numeric(answer: str, expected: str) -> float:
    nums = re.findall(r'-?\d[\d,]*\.?\d*', answer)
    if not nums:
        return 0.0
    # GSM8K answer is the LAST number in the response
    pred = nums[-1].replace(",", "").rstrip(".")
    exp = expected.replace(",", "").strip()
    try:
        return 1.0 if abs(float(pred) - float(exp)) < 1e-6 else 0.0
    except ValueError:
        return 0.0
