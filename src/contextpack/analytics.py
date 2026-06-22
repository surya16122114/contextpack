"""Token savings tracking and analytics for ContextPack."""

import logging
from dataclasses import dataclass

from contextpack import storage

logger = logging.getLogger(__name__)


@dataclass
class GlobalStats:
    total_sessions: int
    total_tokens_processed: int
    total_tokens_saved: int
    overall_compression_ratio: float
    total_codebook_entries: int


class AnalyticsEngine:
    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    async def record_request(
        self,
        session_id: str,
        original_tokens: int,
        compressed_tokens: int,
        codebook_size: int,
        negotiation_increment: int = 0,
    ) -> None:
        """Persist per-request analytics."""
        tokens_saved = max(0, original_tokens - compressed_tokens)
        await storage.update_session_analytics(
            session_id=session_id,
            total_input_tokens=original_tokens,
            compressed_input_tokens=compressed_tokens,
            tokens_saved=tokens_saved,
            codebook_size=codebook_size,
            negotiation_increment=negotiation_increment,
        )
        logger.debug(
            "Analytics: session=%s original=%d compressed=%d saved=%d",
            session_id, original_tokens, compressed_tokens, tokens_saved,
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    async def get_global_stats(self) -> GlobalStats:
        """Return aggregate stats across all sessions."""
        raw = await storage.get_global_stats()
        processed = raw.get("total_tokens_processed", 0) or 0
        saved = raw.get("total_tokens_saved", 0) or 0
        ratio = processed / max(processed - saved, 1) if processed > 0 else 1.0
        return GlobalStats(
            total_sessions=raw.get("total_sessions", 0) or 0,
            total_tokens_processed=processed,
            total_tokens_saved=saved,
            overall_compression_ratio=round(ratio, 3),
            total_codebook_entries=raw.get("total_confirmed_entries", 0) or 0,
        )

    async def get_session_stats(self, session_id: str) -> dict:
        """Return analytics for a single session."""
        row = await storage.get_or_create_session_analytics(session_id)
        original = row.get("total_input_tokens", 0) or 0
        compressed = row.get("compressed_input_tokens", 0) or 0
        saved = row.get("tokens_saved", 0) or 0
        ratio = original / max(original - saved, 1) if original > 0 else 1.0
        return {
            "session_id": session_id,
            "total_turns": row.get("total_turns", 0),
            "total_input_tokens": original,
            "compressed_input_tokens": compressed,
            "tokens_saved": saved,
            "compression_ratio": round(ratio, 3),
            "codebook_size": row.get("codebook_size", 0),
            "negotiation_count": row.get("negotiation_count", 0),
            "created_at": str(row.get("created_at", "")),
            "updated_at": str(row.get("updated_at", "")),
        }

    async def get_top_sessions(self, limit: int = 10) -> list[dict]:
        """Return the most active sessions by tokens saved."""
        rows = await storage.get_all_sessions_stats(limit=limit * 2)
        # Sort by tokens_saved desc
        rows_sorted = sorted(rows, key=lambda r: r.get("tokens_saved", 0) or 0, reverse=True)
        result = []
        for row in rows_sorted[:limit]:
            original = row.get("total_input_tokens", 0) or 0
            saved = row.get("tokens_saved", 0) or 0
            compressed = row.get("compressed_input_tokens", 0) or 0
            ratio = original / max(original - saved, 1) if original > 0 else 1.0
            result.append({
                "session_id": row["session_id"],
                "total_turns": row.get("total_turns", 0),
                "total_input_tokens": original,
                "tokens_saved": saved,
                "compression_ratio": round(ratio, 3),
                "codebook_size": row.get("codebook_size", 0),
                "updated_at": str(row.get("updated_at", "")),
            })
        return result

    async def get_all_sessions(self, limit: int = 50) -> list[dict]:
        """Return all sessions for dashboard display."""
        rows = await storage.get_all_sessions_stats(limit=limit)
        result = []
        for row in rows:
            original = row.get("total_input_tokens", 0) or 0
            saved = row.get("tokens_saved", 0) or 0
            ratio = original / max(original - saved, 1) if original > 0 else 1.0
            result.append({
                "session_id": row["session_id"],
                "total_turns": row.get("total_turns", 0),
                "total_input_tokens": original,
                "tokens_saved": saved,
                "compression_ratio": round(ratio, 3),
                "codebook_size": row.get("codebook_size", 0),
                "negotiation_count": row.get("negotiation_count", 0),
                "updated_at": str(row.get("updated_at", "")),
            })
        return result
