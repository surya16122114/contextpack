"""Async SQLite storage layer for ContextPack."""

import logging
from pathlib import Path
from typing import Optional
import aiosqlite
from contextpack.config import settings

logger = logging.getLogger(__name__)

CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS codebook_entries (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    symbol_token_count INTEGER DEFAULT 3,
    use_count INTEGER DEFAULT 0,
    tokens_saved INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    confirmed_by_llm BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS pattern_frequencies (
    content_hash TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    content TEXT NOT NULL,
    frequency INTEGER DEFAULT 1,
    token_count INTEGER,
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (content_hash, scope_id)
);

CREATE TABLE IF NOT EXISTS session_analytics (
    session_id TEXT PRIMARY KEY,
    total_turns INTEGER DEFAULT 0,
    total_input_tokens INTEGER DEFAULT 0,
    compressed_input_tokens INTEGER DEFAULT 0,
    tokens_saved INTEGER DEFAULT 0,
    codebook_size INTEGER DEFAULT 0,
    negotiation_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def _db_path() -> str:
    """Ensure parent directory exists and return DB path string."""
    db_path = Path(settings.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return str(db_path)


def _connect() -> aiosqlite.Connection:
    """Return an aiosqlite async context manager for the database."""
    conn = aiosqlite.connect(_db_path())
    return conn


async def init_db() -> None:
    """Initialize all tables."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.executescript(CREATE_TABLES)
        await db.commit()
    logger.info("Database initialized at %s", settings.DB_PATH)


async def record_pattern(scope_id: str, content_hash: str, content: str, token_count: int) -> int:
    """Upsert a pattern frequency record. Returns new frequency."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.execute(
            """
            INSERT INTO pattern_frequencies (content_hash, scope_id, content, token_count, frequency)
            VALUES (?, ?, ?, ?, 1)
            ON CONFLICT(content_hash, scope_id) DO UPDATE SET
                frequency = frequency + 1,
                last_seen = CURRENT_TIMESTAMP
            """,
            (content_hash, scope_id, content, token_count),
        )
        await db.commit()
        async with db.execute(
            "SELECT frequency FROM pattern_frequencies WHERE content_hash = ? AND scope_id = ?",
            (content_hash, scope_id),
        ) as cur:
            row = await cur.fetchone()
            return row["frequency"] if row else 1


async def get_pattern_frequency(scope_id: str, content_hash: str) -> int:
    """Return how many times this pattern has been seen in this scope."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT frequency FROM pattern_frequencies WHERE content_hash = ? AND scope_id = ?",
            (content_hash, scope_id),
        ) as cur:
            row = await cur.fetchone()
            return row["frequency"] if row else 0


async def get_high_frequency_patterns(scope_id: str, min_freq: int, min_tokens: int) -> list[dict]:
    """Return patterns that exceed the minimum frequency and token savings threshold."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT content_hash, content, frequency, token_count
            FROM pattern_frequencies
            WHERE scope_id = ? AND frequency >= ? AND token_count >= ?
            ORDER BY (frequency * token_count) DESC
            """,
            (scope_id, min_freq, min_tokens),
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]


async def add_codebook_entry(
    entry_id: str,
    scope: str,
    scope_id: str,
    symbol: str,
    content: str,
    content_hash: str,
    token_count: int,
    symbol_token_count: int = 3,
) -> None:
    """Insert a new codebook entry (unconfirmed by default)."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.execute(
            """
            INSERT OR IGNORE INTO codebook_entries
                (id, scope, scope_id, symbol, content, content_hash, token_count, symbol_token_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (entry_id, scope, scope_id, symbol, content, content_hash, token_count, symbol_token_count),
        )
        await db.commit()


async def get_codebook_entries(scope_id: str, confirmed_only: bool = True) -> list[dict]:
    """Return codebook entries for a session/scope."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        if confirmed_only:
            async with db.execute(
                "SELECT * FROM codebook_entries WHERE scope_id = ? AND confirmed_by_llm = TRUE ORDER BY created_at",
                (scope_id,),
            ) as cur:
                rows = await cur.fetchall()
        else:
            async with db.execute(
                "SELECT * FROM codebook_entries WHERE scope_id = ? ORDER BY created_at",
                (scope_id,),
            ) as cur:
                rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def confirm_codebook_entry(entry_id: str) -> None:
    """Mark a codebook entry as confirmed by the LLM."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.execute(
            "UPDATE codebook_entries SET confirmed_by_llm = TRUE WHERE id = ?",
            (entry_id,),
        )
        await db.commit()


async def update_entry_usage(entry_id: str, tokens_saved: int) -> None:
    """Increment use_count and tokens_saved for an entry."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.execute(
            """
            UPDATE codebook_entries
            SET use_count = use_count + 1,
                tokens_saved = tokens_saved + ?
            WHERE id = ?
            """,
            (tokens_saved, entry_id),
        )
        await db.commit()


async def get_or_create_session_analytics(session_id: str) -> dict:
    """Fetch or create session analytics row."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM session_analytics WHERE session_id = ?",
            (session_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            await db.execute(
                "INSERT INTO session_analytics (session_id) VALUES (?)",
                (session_id,),
            )
            await db.commit()
            async with db.execute(
                "SELECT * FROM session_analytics WHERE session_id = ?",
                (session_id,),
            ) as cur:
                row = await cur.fetchone()
        return dict(row)


async def update_session_analytics(
    session_id: str,
    total_input_tokens: int = 0,
    compressed_input_tokens: int = 0,
    tokens_saved: int = 0,
    codebook_size: int = 0,
    negotiation_increment: int = 0,
) -> None:
    """Increment session analytics counters."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.execute(
            """
            INSERT INTO session_analytics
                (session_id, total_turns, total_input_tokens, compressed_input_tokens,
                 tokens_saved, codebook_size, negotiation_count, updated_at)
            VALUES (?, 1, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(session_id) DO UPDATE SET
                total_turns = total_turns + 1,
                total_input_tokens = total_input_tokens + ?,
                compressed_input_tokens = compressed_input_tokens + ?,
                tokens_saved = tokens_saved + ?,
                codebook_size = ?,
                negotiation_count = negotiation_count + ?,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                session_id,
                total_input_tokens, compressed_input_tokens, tokens_saved,
                codebook_size, negotiation_increment,
                # ON CONFLICT SET values:
                total_input_tokens, compressed_input_tokens, tokens_saved,
                codebook_size, negotiation_increment,
            ),
        )
        await db.commit()


async def get_global_stats() -> dict:
    """Return aggregated stats across all sessions."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT
                COUNT(*) as total_sessions,
                COALESCE(SUM(total_input_tokens), 0) as total_tokens_processed,
                COALESCE(SUM(tokens_saved), 0) as total_tokens_saved,
                COALESCE(SUM(codebook_size), 0) as total_codebook_entries_active
            FROM session_analytics
            """
        ) as cur:
            row = await cur.fetchone()
            stats = dict(row)

        async with db.execute(
            "SELECT COUNT(*) as cnt FROM codebook_entries WHERE confirmed_by_llm = TRUE"
        ) as cur:
            row = await cur.fetchone()
            stats["total_confirmed_entries"] = row["cnt"]

        return stats


async def get_all_sessions_stats(limit: int = 50) -> list[dict]:
    """Return per-session analytics, most recently updated first."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT * FROM session_analytics
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]


async def delete_session_data(session_id: str) -> None:
    """Remove all data for a session."""
    async with _connect() as db:
        db.row_factory = aiosqlite.Row
        await db.execute("DELETE FROM codebook_entries WHERE scope_id = ?", (session_id,))
        await db.execute("DELETE FROM pattern_frequencies WHERE scope_id = ?", (session_id,))
        await db.execute("DELETE FROM session_analytics WHERE session_id = ?", (session_id,))
        await db.commit()
