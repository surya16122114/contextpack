"""Pattern extraction engine for ContextPack."""

import re
import logging
from dataclasses import dataclass
from collections import Counter
from typing import Iterator

import xxhash
import tiktoken

logger = logging.getLogger(__name__)


@dataclass
class Pattern:
    content: str
    content_hash: str
    token_count: int
    pattern_type: str  # "phrase", "json", "code", "structural"


# Regexes for structural patterns
_JSON_BLOCK_RE = re.compile(r'\{[^{}]{20,}\}|\[[^\[\]]{20,}\]', re.DOTALL)
_CODE_BLOCK_RE = re.compile(r'```[\w]*\n.*?```', re.DOTALL)
_MARKDOWN_HEADER_RE = re.compile(r'^#{1,4} .{5,}$', re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')
_WORD_TOKENIZE_RE = re.compile(r'\b\w[\w\'-]*\b')


class PatternExtractor:
    def __init__(self, min_length: int = 20, min_words: int = 3):
        self.min_length = min_length
        self.min_words = min_words
        try:
            self.encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.encoder = None
            logger.warning("tiktoken unavailable; using word-count approximation")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_from_messages(self, messages: list[dict]) -> list[Pattern]:
        """Extract candidate patterns from all messages in a conversation."""
        patterns: list[Pattern] = []
        texts = [m.get("content", "") or "" for m in messages if isinstance(m.get("content"), str)]

        # Structural extractions from each message
        for text in texts:
            for candidate in self._candidates_from_text(text):
                patterns.append(candidate)

        # N-gram extraction from each individual message for cross-request frequency tracking.
        # This is the primary mechanism: the same sub-phrase appearing across multiple
        # separate requests accumulates frequency in storage and eventually enters the codebook.
        for text in texts:
            for ngram in self._ngrams_from_text(text, n_min=6, n_max=20):
                if len(ngram) >= self.min_length:
                    tc = self.count_tokens(ngram)
                    if tc >= self.min_words:
                        patterns.append(Pattern(
                            content=ngram,
                            content_hash=self.hash_content(ngram),
                            token_count=tc,
                            pattern_type="phrase",
                        ))

        # Cross-message repeated phrases (within the same request, e.g. multi-turn history)
        if len(texts) >= 2:
            for phrase in self.extract_repeated_phrases(texts):
                h = self.hash_content(phrase)
                tc = self.count_tokens(phrase)
                if tc >= self.min_words:
                    patterns.append(Pattern(
                        content=phrase,
                        content_hash=h,
                        token_count=tc,
                        pattern_type="phrase",
                    ))

        # Deduplicate by hash
        seen: set[str] = set()
        unique: list[Pattern] = []
        for p in patterns:
            if p.content_hash not in seen:
                seen.add(p.content_hash)
                unique.append(p)
        return unique

    def extract_structural(self, text: str) -> list[str]:
        """Extract JSON blocks, code blocks, markdown headers."""
        results: list[str] = []
        for m in _CODE_BLOCK_RE.finditer(text):
            s = m.group(0).strip()
            if len(s) >= self.min_length:
                results.append(s)
        for m in _JSON_BLOCK_RE.finditer(text):
            s = m.group(0).strip()
            if len(s) >= self.min_length:
                results.append(s)
        for m in _MARKDOWN_HEADER_RE.finditer(text):
            s = m.group(0).strip()
            if len(s) >= self.min_length:
                results.append(s)
        return results

    def extract_repeated_phrases(self, texts: list[str]) -> list[str]:
        """Find phrases (n-grams) that appear in at least 2 different texts."""
        if not texts:
            return []

        # Build n-gram frequency across texts
        ngram_in_texts: dict[str, set[int]] = {}
        for idx, text in enumerate(texts):
            for ngram in self._ngrams_from_text(text, n_min=4, n_max=10):
                if len(ngram) >= self.min_length:
                    ngram_in_texts.setdefault(ngram, set()).add(idx)

        repeated = [ng for ng, idxs in ngram_in_texts.items() if len(idxs) >= 2]
        # Sort longest first to prefer more specific matches
        repeated.sort(key=len, reverse=True)
        return repeated[:100]  # cap

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def hash_content(self, content: str) -> str:
        return xxhash.xxh64(content.encode()).hexdigest()

    def count_tokens(self, text: str) -> int:
        if self.encoder is not None:
            try:
                return len(self.encoder.encode(text))
            except Exception:
                pass
        # Fallback: rough word count
        return len(text.split())

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _candidates_from_text(self, text: str) -> Iterator[Pattern]:
        for s in self.extract_structural(text):
            tc = self.count_tokens(s)
            if tc >= self.min_words:
                ptype = "code" if s.startswith("```") else \
                        "json" if s.startswith(("{", "[")) else "structural"
                yield Pattern(
                    content=s,
                    content_hash=self.hash_content(s),
                    token_count=tc,
                    pattern_type=ptype,
                )
        # Long sentences
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            sentence = sentence.strip()
            if len(sentence) >= self.min_length:
                tc = self.count_tokens(sentence)
                if tc >= self.min_words:
                    yield Pattern(
                        content=sentence,
                        content_hash=self.hash_content(sentence),
                        token_count=tc,
                        pattern_type="phrase",
                    )

    def _ngrams_from_text(self, text: str, n_min: int, n_max: int) -> Iterator[str]:
        """Yield word n-grams as the ACTUAL text spans (punctuation + spacing intact).

        We slice the original string between word boundaries rather than
        re-joining tokenized words. This is critical: the compressor does an
        exact-match substitution against the original message, so a stored
        pattern like "validates carts applies tax" (tokens re-joined) would never
        match the real text "validates carts, applies tax" (with commas). Slicing
        the original span preserves the punctuation so substitution actually fires.
        """
        matches = list(_WORD_TOKENIZE_RE.finditer(text))
        for n in range(n_min, n_max + 1):
            for i in range(len(matches) - n + 1):
                start = matches[i].start()
                end = matches[i + n - 1].end()
                yield text[start:end]
