"""Scoring for eval answers — deterministic methods plus an optional LLM judge."""

import re


def score_answer(answer: str, expected: str, method: str) -> bool:
    """Return True if the answer is correct per the scoring method."""
    a = answer.lower().strip()
    e = expected.lower().strip()

    if method == "exact":
        return a == e
    elif method == "contains":
        return e in a
    elif method == "numeric":
        # Extract numbers from both, compare the expected value against ANY
        # number in the answer by numeric value. Strip thousands separators and
        # any trailing punctuation (e.g. a sentence-final "45." -> 45.0) so a
        # correct answer phrased as a sentence still scores.
        def _nums(s: str) -> list[float]:
            out = []
            for tok in re.findall(r'-?\d[\d,]*\.?\d*', s):
                tok = tok.rstrip('.').replace(',', '')
                if tok:
                    try:
                        out.append(float(tok))
                    except ValueError:
                        pass
            return out

        a_nums = _nums(answer)
        e_nums = _nums(expected)
        if not a_nums or not e_nums:
            return False
        target = e_nums[0]
        return any(abs(n - target) < 1e-9 for n in a_nums)
    elif method == "judge":
        # Fallback to contains for now; judge done separately if needed.
        return e in a
    return False


async def judge_answer(question: str, expected: str, answer: str, call_llm) -> bool:
    """Use a cheap LLM to judge if answer matches expected. call_llm is async fn(prompt)->str."""
    judge_prompt = f'''Question: {question}
Expected answer: {expected}
Given answer: {answer}

Does the given answer contain the same key information as the expected answer? Reply with ONLY "YES" or "NO".'''
    result = await call_llm(judge_prompt)
    return "yes" in result.lower()
