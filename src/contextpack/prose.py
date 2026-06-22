"""
Query-aware extractive prose compression.

Two modes:
  - QUERY-AWARE (when a question/query is provided): score sentences by relevance
    to the query, keep the most relevant within a token budget. Preserves the
    answer-bearing sentences while dropping irrelevant context. (LongLLMLingua-style.)
  - QUERY-AGNOSTIC (no query): safe compression — remove filler phrases, dedupe
    near-duplicate sentences, collapse whitespace.

Pure Python, no ML dependencies. Deterministic.
"""

import re
import math
from collections import Counter

# Common English stopwords (lightweight set)
_STOPWORDS = frozenset("""
a an the and or but if then else of to in on at by for with from up out as is are was were be been being
this that these those it its it's i you he she they we me him her them my your his their our
do does did done have has had having will would shall should can could may might must
not no nor so than too very just about over under again further once here there when where why how
all any both each few more most other some such only own same s t can
""".split())

# Filler phrases safe to remove (they add no factual content)
_FILLER_PATTERNS = [
    r"\bit (?:is|'s) (?:important|worth|interesting) to note that\b",
    r"\bas (?:you can see|we can see|mentioned (?:earlier|above|before))\b",
    r"\bneedless to say\b",
    r"\bit goes without saying that\b",
    r"\bin order to\b",  # -> "to"
    r"\bdue to the fact that\b",  # -> "because"
    r"\bat this point in time\b",  # -> "now"
    r"\bin the event that\b",  # -> "if"
]

_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')
_WORD = re.compile(r"\b\w[\w'-]*\b")


class ProseCompressor:
    """Query-aware extractive prose compressor."""

    def __init__(self, target_ratio: float = 0.6, min_sentences: int = 2,
                 min_chars_to_compress: int = 300):
        # target_ratio: keep approximately this fraction of tokens (0.6 = keep 60%)
        self.target_ratio = target_ratio
        self.min_sentences = min_sentences
        self.min_chars_to_compress = min_chars_to_compress

    def compress(self, text: str, query: str | None = None,
                 token_counter=None) -> tuple[str, int]:
        """
        Compress prose. Returns (compressed_text, chars_saved).

        If `query` is provided, use query-aware extractive compression.
        Otherwise use safe query-agnostic compression.
        """
        original_len = len(text)
        if original_len < self.min_chars_to_compress:
            # Too short to risk compressing — just normalize whitespace
            out = self._normalize_whitespace(text)
            return out, original_len - len(out)

        if query:
            out = self._compress_query_aware(text, query)
        else:
            out = self._compress_query_agnostic(text)

        out = self._normalize_whitespace(out)
        return out, original_len - len(out)

    # ---- Query-aware extractive ----

    def _compress_query_aware(self, text: str, query: str) -> str:
        sentences = self._split_sentences(text)
        if len(sentences) <= self.min_sentences + 1:
            return text  # too few sentences to safely drop any

        query_terms = self._content_terms(query)
        if not query_terms:
            return self._compress_query_agnostic(text)

        # Build IDF over sentences so rare query terms weigh more
        idf = self._compute_idf(sentences)

        scored = []
        for idx, sent in enumerate(sentences):
            score = self._score_sentence(sent, query_terms, idf, idx, len(sentences))
            scored.append((idx, sent, score))

        # Determine how many sentences to keep based on target ratio (by tokens)
        total_tokens = sum(self._approx_tokens(s) for s in sentences)
        target_tokens = max(1, int(total_tokens * self.target_ratio))

        # Sort by score desc, greedily keep until budget, but always keep min_sentences.
        # Tie-break by original position so selection is deterministic.
        ranked = sorted(scored, key=lambda x: (-x[2], x[0]))
        kept_indices = set()
        kept_tokens = 0
        for idx, sent, score in ranked:
            if kept_tokens >= target_tokens and len(kept_indices) >= self.min_sentences:
                break
            kept_indices.add(idx)
            kept_tokens += self._approx_tokens(sent)

        # ALWAYS keep the single highest-scoring sentence (answer-bearing safety)
        if ranked:
            kept_indices.add(ranked[0][0])

        # Reassemble in ORIGINAL order
        kept = [sentences[i] for i in sorted(kept_indices)]
        return " ".join(kept)

    def _score_sentence(self, sentence: str, query_terms: set, idf: dict,
                        position: int, total: int) -> float:
        sent_terms = self._content_terms(sentence)
        if not sent_terms:
            return 0.0
        # Relevance: sum of IDF weights for query terms present in the sentence
        overlap = query_terms & sent_terms
        relevance = sum(idf.get(t, 0.0) for t in overlap)
        # Position bonus: first and last sentences often carry key info
        position_bonus = 0.0
        if position == 0 or position == total - 1:
            position_bonus = 0.5
        # Numeric/entity density: sentences with numbers/capitalized terms are factual
        num_count = len(re.findall(r'\b\d+\b', sentence))
        cap_count = len(re.findall(r'\b[A-Z][a-z]+\b', sentence))
        density = 0.1 * (num_count + 0.5 * cap_count)
        return relevance + position_bonus + density

    def _compute_idf(self, sentences: list[str]) -> dict:
        n = len(sentences)
        df = Counter()
        for sent in sentences:
            for term in set(self._content_terms(sent)):
                df[term] += 1
        return {term: math.log((n + 1) / (count + 0.5)) for term, count in df.items()}

    # ---- Query-agnostic safe compression ----

    def _compress_query_agnostic(self, text: str) -> str:
        # Remove filler phrases
        out = text
        replacements = {
            r"\bin order to\b": "to",
            r"\bdue to the fact that\b": "because",
            r"\bat this point in time\b": "now",
            r"\bin the event that\b": "if",
        }
        for pat in _FILLER_PATTERNS:
            out = re.sub(pat, "", out, flags=re.IGNORECASE)
        for pat, repl in replacements.items():
            out = re.sub(pat, repl, out, flags=re.IGNORECASE)
        # Dedupe near-duplicate sentences
        sentences = self._split_sentences(out)
        seen_fingerprints = []
        kept = []
        for sent in sentences:
            fp = frozenset(self._content_terms(sent))
            if not fp:
                kept.append(sent)
                continue
            is_dup = any(self._jaccard(fp, prev) > 0.85 for prev in seen_fingerprints)
            if not is_dup:
                kept.append(sent)
                seen_fingerprints.append(fp)
        return " ".join(kept)

    # ---- Helpers ----

    def _split_sentences(self, text: str) -> list[str]:
        parts = _SENTENCE_SPLIT.split(text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _content_terms(self, text: str) -> set:
        return {w.lower() for w in _WORD.findall(text)
                if w.lower() not in _STOPWORDS and len(w) > 1}

    def _approx_tokens(self, text: str) -> int:
        # rough token estimate ~ words * 1.3
        return max(1, int(len(text.split()) * 1.3))

    def _jaccard(self, a: frozenset, b: frozenset) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _normalize_whitespace(self, text: str) -> str:
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' *\n *', '\n', text)
        # Clean up stray punctuation left behind by filler-phrase removal,
        # e.g. "Needless to say, X" -> ", X" -> "X"
        text = re.sub(r'(^|[\n.!?]\s*),\s*', r'\1', text)   # leading comma after start/sentence
        text = re.sub(r'\s+,', ',', text)                    # space before comma
        text = re.sub(r',\s*,', ',', text)                   # doubled commas
        text = re.sub(r'\s+([.!?])', r'\1', text)            # space before sentence-end
        return text.strip()
