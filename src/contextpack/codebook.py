"""Codebook management for ContextPack."""

import uuid
import logging
from dataclasses import dataclass
from typing import Optional

import xxhash

from contextpack import storage
from contextpack.config import Settings

logger = logging.getLogger(__name__)

# Symbol prefix used in all codebook entries
_SYMBOL_PREFIX = "CP"


@dataclass
class CodebookEntry:
    id: str
    scope: str
    scope_id: str
    symbol: str
    content: str
    content_hash: str
    token_count: int
    symbol_token_count: int
    use_count: int
    tokens_saved: int
    confirmed_by_llm: bool

    @property
    def net_savings_per_use(self) -> int:
        return self.token_count - self.symbol_token_count

    @classmethod
    def from_row(cls, row: dict) -> "CodebookEntry":
        return cls(
            id=row["id"],
            scope=row["scope"],
            scope_id=row["scope_id"],
            symbol=row["symbol"],
            content=row["content"],
            content_hash=row["content_hash"],
            token_count=row["token_count"],
            symbol_token_count=row.get("symbol_token_count", 3),
            use_count=row.get("use_count", 0),
            tokens_saved=row.get("tokens_saved", 0),
            confirmed_by_llm=bool(row.get("confirmed_by_llm", False)),
        )


class CodebookManager:
    def __init__(self, config: Settings):
        self.config = config

    # ------------------------------------------------------------------
    # Pattern recording
    # ------------------------------------------------------------------

    async def find_semantically_similar(self, content: str, scope_id: str) -> "CodebookEntry | None":
        """
        Check if semantically equivalent content already exists in the codebook.

        Normalizes content (strip whitespace, lowercase) before hashing
        to catch duplicates with minor formatting differences.
        """
        normalized = " ".join(content.lower().split())
        normalized_hash = xxhash.xxh64(normalized.encode()).hexdigest()

        all_entries = await self.get_all_entries_for_session(scope_id)
        for entry in all_entries:
            entry_normalized = " ".join(entry.content.lower().split())
            entry_norm_hash = xxhash.xxh64(entry_normalized.encode()).hexdigest()
            if entry_norm_hash == normalized_hash:
                return entry
        return None

    async def record_pattern(self, scope_id: str, content: str, token_count: int) -> None:
        """Record a pattern occurrence, skipping semantic duplicates."""
        # Normalize before hashing so whitespace/case variants share the same key
        normalized = " ".join(content.lower().split())
        content_hash = xxhash.xxh64(normalized.encode()).hexdigest()
        await storage.record_pattern(scope_id, content_hash, content.strip(), token_count)

    async def _record_pattern_raw(self, scope_id: str, content: str, token_count: int) -> None:
        """Legacy — kept for internal use with raw hashing."""
        from contextpack.extractor import PatternExtractor
        extractor = PatternExtractor()
        content_hash = extractor.hash_content(content)
        await storage.record_pattern(scope_id, content_hash, content, token_count)

    # ------------------------------------------------------------------
    # Entry retrieval
    # ------------------------------------------------------------------

    async def get_codebook_for_session(self, session_id: str) -> list[CodebookEntry]:
        """Return confirmed codebook entries for a session."""
        rows = await storage.get_codebook_entries(session_id, confirmed_only=True)
        return [CodebookEntry.from_row(r) for r in rows]

    async def get_all_entries_for_session(self, session_id: str) -> list[CodebookEntry]:
        """Return all codebook entries (confirmed and unconfirmed)."""
        rows = await storage.get_codebook_entries(session_id, confirmed_only=False)
        return [CodebookEntry.from_row(r) for r in rows]

    async def get_candidate_entries(self, session_id: str) -> list[CodebookEntry]:
        """
        Return high-frequency patterns that are not yet in the codebook
        and would save enough tokens to be worth adding.
        """
        existing = await self.get_all_entries_for_session(session_id)
        existing_hashes = {e.content_hash for e in existing}

        patterns = await storage.get_high_frequency_patterns(
            scope_id=session_id,
            min_freq=self.config.CODEBOOK_MIN_FREQ,
            min_tokens=self.config.CODEBOOK_MIN_TOKEN_SAVINGS,
        )

        candidates: list[CodebookEntry] = []
        existing_symbols = [e.symbol for e in existing]

        for p in patterns:
            if p["content_hash"] in existing_hashes:
                continue
            if len(candidates) + len(existing) >= self.config.CODEBOOK_MAX_ENTRIES:
                break

            symbol = self.next_symbol(existing_symbols + [c.symbol for c in candidates])
            entry_id = str(uuid.uuid4())
            entry = CodebookEntry(
                id=entry_id,
                scope="session",
                scope_id=session_id,
                symbol=symbol,
                content=p["content"],
                content_hash=p["content_hash"],
                token_count=p["token_count"] or 0,
                symbol_token_count=self._estimate_symbol_tokens(symbol),
                use_count=0,
                tokens_saved=0,
                confirmed_by_llm=False,
            )
            candidates.append(entry)

        return candidates

    # ------------------------------------------------------------------
    # Entry management
    # ------------------------------------------------------------------

    async def confirm_entry(self, entry_id: str) -> None:
        await storage.confirm_codebook_entry(entry_id)

    async def add_entry(
        self,
        scope: str,
        scope_id: str,
        content: str,
        token_count: int,
    ) -> CodebookEntry:
        """Create and persist a new (unconfirmed) codebook entry."""
        from contextpack.extractor import PatternExtractor
        extractor = PatternExtractor()
        content_hash = extractor.hash_content(content)

        existing = await self.get_all_entries_for_session(scope_id)
        existing_symbols = [e.symbol for e in existing]
        symbol = self.next_symbol(existing_symbols)

        entry_id = str(uuid.uuid4())
        sym_tokens = self._estimate_symbol_tokens(symbol)

        await storage.add_codebook_entry(
            entry_id=entry_id,
            scope=scope,
            scope_id=scope_id,
            symbol=symbol,
            content=content,
            content_hash=content_hash,
            token_count=token_count,
            symbol_token_count=sym_tokens,
        )

        return CodebookEntry(
            id=entry_id,
            scope=scope,
            scope_id=scope_id,
            symbol=symbol,
            content=content,
            content_hash=content_hash,
            token_count=token_count,
            symbol_token_count=sym_tokens,
            use_count=0,
            tokens_saved=0,
            confirmed_by_llm=False,
        )

    async def get_org_codebook(self, org_id: str) -> list[CodebookEntry]:
        """Return confirmed codebook entries for an org scope."""
        rows = await storage.get_codebook_entries(org_id, confirmed_only=True)
        return [CodebookEntry.from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Symbol generation
    # ------------------------------------------------------------------

    def next_symbol(self, existing_symbols: list[str]) -> str:
        """Generate [CP_1], [CP_2], etc., choosing the lowest unused index."""
        used_indices: set[int] = set()
        for sym in existing_symbols:
            # Parse [CP_N]
            if sym.startswith(f"[{_SYMBOL_PREFIX}_") and sym.endswith("]"):
                try:
                    n = int(sym[len(f"[{_SYMBOL_PREFIX}_"):-1])
                    used_indices.add(n)
                except ValueError:
                    pass
        idx = 1
        while idx in used_indices:
            idx += 1
        return f"[{_SYMBOL_PREFIX}_{idx}]"

    def _estimate_symbol_tokens(self, symbol: str) -> int:
        """A symbol like [CP_1] costs roughly 3-5 tokens."""
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(symbol))
        except Exception:
            return 3
