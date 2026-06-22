"""Statistical rigor for benchmark reporting.

Confidence intervals turn a raw accuracy number into an honest range. For
binary (0/1) outcomes we use the Wilson score interval, which is well-behaved
near 0% and 100% where the normal approximation breaks down. For continuous
scores (e.g. SQuAD F1 in [0,1]) we use a normal-approximation interval on the
sample mean.
"""
import math


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def mean_ci(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Return (mean, lower, upper) for a list of values using normal approx."""
    if not values:
        return (0.0, 0.0, 0.0)
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return (mean, mean, mean)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    se = math.sqrt(var / n)
    margin = z * se
    return (mean, max(0.0, mean - margin), min(1.0, mean + margin))
