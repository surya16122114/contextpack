"""SQuAD-style F1 and exact-match scoring.

This is the canonical SQuAD metric: token-level F1 plus exact match, both
computed after a normalization pass (lowercase, strip punctuation, drop
articles, collapse whitespace) and taking the best score across the set of
acceptable gold answers.
"""
import re
import string
from collections import Counter


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize(prediction).split()
    gt_tokens = normalize(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize(prediction) == normalize(ground_truth))


def max_over_answers(metric_fn, prediction: str, gold_answers: list[str]) -> float:
    """Best score across all acceptable answers."""
    return max((metric_fn(prediction, g) for g in gold_answers), default=0.0)


def score_squad(prediction: str, expected_pipe_separated: str) -> dict:
    golds = expected_pipe_separated.split("|")
    return {
        "f1": max_over_answers(f1_score, prediction, golds),
        "em": max_over_answers(exact_match, prediction, golds),
    }
