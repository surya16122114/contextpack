"""Loaders for standard benchmark datasets. Downloads + caches locally.

All loaders pull from canonical public sources and cache the raw download under
``~/.contextpack/eval_cache/`` so a network round-trip happens at most once per
dataset. If a source URL is unreachable (404, network error, etc.) the loader
logs a warning and returns an empty list — the suite then skips that benchmark
with a clear message rather than crashing.
"""
import json
import os
import csv
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)
CACHE_DIR = Path.home() / ".contextpack" / "eval_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class BenchCase:
    id: str
    context: str        # compressible context (may be empty for short tasks)
    question: str
    expected: str       # gold answer / acceptable answers (use "|" to separate alternatives)
    scoring: str        # "numeric" | "squad_f1" | "contains" | "judge"


def _cached_download(url: str, filename: str) -> str:
    """Download url to cache if not present, return local file content as text.

    Raises on network/HTTP failure so callers can decide how to degrade.
    """
    path = CACHE_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    logger.info("Downloading %s ...", url)
    with httpx.Client(timeout=60, follow_redirects=True) as c:
        r = c.get(url)
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
    return r.text


def load_gsm8k(limit: int = 100) -> list[BenchCase]:
    """GSM8K math word problems. Short prose — tests NON-INTERFERENCE (little to compress)."""
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    try:
        text = _cached_download(url, "gsm8k_test.jsonl")
    except Exception as e:  # pragma: no cover - network dependent
        logger.warning("GSM8K download failed (%s); skipping benchmark.", e)
        return []
    cases = []
    for i, line in enumerate(text.strip().split("\n")):
        if i >= limit:
            break
        obj = json.loads(line)
        # gold answer is after #### in the 'answer' field
        gold = obj["answer"].split("####")[-1].strip().replace(",", "")
        cases.append(BenchCase(
            id=f"gsm8k_{i}", context="", question=obj["question"],
            expected=gold, scoring="numeric",
        ))
    return cases


def load_squad(limit: int = 100) -> list[BenchCase]:
    """SQuAD v2 — has a CONTEXT passage we can compress. THE real context-compression test."""
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
    try:
        text = _cached_download(url, "squad_dev_v2.json")
    except Exception as e:  # pragma: no cover - network dependent
        logger.warning("SQuAD download failed (%s); skipping benchmark.", e)
        return []
    data = json.loads(text)
    cases = []
    count = 0
    for article in data["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                if qa.get("is_impossible"):
                    continue
                answers = qa.get("answers", [])
                if not answers:
                    continue
                # collect unique acceptable answers
                gold = "|".join(sorted(set(a["text"] for a in answers)))
                cases.append(BenchCase(
                    id=f"squad_{count}", context=context, question=qa["question"],
                    expected=gold, scoring="squad_f1",
                ))
                count += 1
                if count >= limit:
                    return cases
    return cases


def load_truthfulqa(limit: int = 100) -> list[BenchCase]:
    """TruthfulQA — short factual. Uses judge scoring. Tests non-interference."""
    url = "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"
    try:
        text = _cached_download(url, "truthfulqa.csv")
    except Exception as e:  # pragma: no cover - network dependent
        logger.warning("TruthfulQA download failed (%s); skipping benchmark.", e)
        return []
    reader = csv.DictReader(io.StringIO(text))
    cases = []
    for i, row in enumerate(reader):
        if i >= limit:
            break
        # Best answer column is "Best Answer"
        best = row.get("Best Answer", "").strip()
        q = row.get("Question", "").strip()
        if not best or not q:
            continue
        cases.append(BenchCase(
            id=f"truthfulqa_{i}", context="", question=q,
            expected=best, scoring="judge",
        ))
    return cases
