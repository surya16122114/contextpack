"""Codebook negotiation protocol for ContextPack.

The negotiator injects a special system-level instruction into the message list
asking the LLM to acknowledge a proposed codebook. Once the LLM replies with
CODEBOOK_CONFIRMED, those entries are marked confirmed and future messages can
use the compressed symbols.
"""

import logging
from typing import Optional

from contextpack.codebook import CodebookEntry, CodebookManager
from contextpack.config import Settings
from contextpack import storage

logger = logging.getLogger(__name__)

_CONFIRM_KEYWORD = "CODEBOOK_CONFIRMED"
_HEADER = "CONTEXTPACK_SESSION_CODEBOOK_v1"


class Negotiator:
    def __init__(self, codebook_manager: CodebookManager, config: Settings):
        self.codebook = codebook_manager
        self.config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def should_negotiate(self, session_id: str, turn_count: int) -> bool:
        """
        Decide whether to trigger a negotiation on this turn.

        Strategy:
        - On turn N >= CODEBOOK_NEGOTIATE_AFTER, check if there are candidate
          entries not yet confirmed.
        - Don't negotiate on every turn — only when new candidates exist.
        """
        if turn_count < self.config.CODEBOOK_NEGOTIATE_AFTER:
            return False

        candidates = await self.codebook.get_candidate_entries(session_id)
        return len(candidates) > 0

    async def build_negotiation_system_message(self, candidates: list[CodebookEntry]) -> dict:
        """
        Build a system message containing the proposed codebook and asking the
        LLM to acknowledge it.

        Format:
            CONTEXTPACK_SESSION_CODEBOOK_v1
            For efficiency, use these abbreviations in your responses:
            [CP_1] = <content>
            ...
            Reply CODEBOOK_CONFIRMED on a line by itself to acknowledge, then continue normally.
        """
        lines = [
            _HEADER,
            "For efficiency in this session, please use these abbreviations in your responses.",
            "When you see one of these symbols in future messages, expand it mentally to the full content.",
            "",
        ]
        for entry in candidates:
            # Truncate very long content for readability; proxy stores full version
            preview = entry.content if len(entry.content) <= 500 else entry.content[:497] + "..."
            lines.append(f"{entry.symbol} = {preview}")

        lines += [
            "",
            f"Reply {_CONFIRM_KEYWORD} on a line by itself first, then continue your response normally.",
        ]

        return {"role": "system", "content": "\n".join(lines)}

    async def inject_into_messages(
        self,
        messages: list[dict],
        session_id: str,
    ) -> tuple[list[dict], list[CodebookEntry], bool]:
        """
        Decide whether to inject a negotiation message.

        Returns:
            (modified_messages, candidate_entries, did_negotiate)
        """
        analytics = await storage.get_or_create_session_analytics(session_id)
        turn_count = analytics.get("total_turns", 0)

        if not await self.should_negotiate(session_id, turn_count):
            return messages, [], False

        candidates = await self.codebook.get_candidate_entries(session_id)
        if not candidates:
            return messages, [], False

        # Persist candidate entries (unconfirmed) so we can confirm them later
        for candidate in candidates:
            await storage.add_codebook_entry(
                entry_id=candidate.id,
                scope=candidate.scope,
                scope_id=candidate.scope_id,
                symbol=candidate.symbol,
                content=candidate.content,
                content_hash=candidate.content_hash,
                token_count=candidate.token_count,
                symbol_token_count=candidate.symbol_token_count,
            )

        negotiation_msg = await self.build_negotiation_system_message(candidates)

        # Inject negotiation as a leading system message (or before first user turn)
        modified = list(messages)
        # Find position right before the last user message so it's in context
        insert_pos = 0
        for i, msg in enumerate(modified):
            if msg.get("role") == "user":
                insert_pos = i
        modified.insert(insert_pos, negotiation_msg)

        logger.info(
            "Injected negotiation for session %s with %d candidates",
            session_id, len(candidates),
        )
        return modified, candidates, True

    async def parse_confirmation(
        self,
        response_text: str,
        session_id: str,
        candidates: list[CodebookEntry],
    ) -> bool:
        """
        Check whether the LLM acknowledged the codebook.

        If CODEBOOK_CONFIRMED is present, mark all candidate entries as confirmed.
        Returns True if confirmed.
        """
        confirmed = _CONFIRM_KEYWORD in response_text

        if confirmed:
            for entry in candidates:
                await storage.confirm_codebook_entry(entry.id)
            logger.info(
                "Codebook confirmed by LLM for session %s (%d entries)",
                session_id, len(candidates),
            )
        else:
            logger.debug(
                "LLM did not confirm codebook for session %s", session_id
            )

        return confirmed

    def strip_confirmation_keyword(self, text: str) -> str:
        """Remove the CODEBOOK_CONFIRMED keyword from the response before returning to client."""
        lines = text.splitlines()
        filtered = [line for line in lines if _CONFIRM_KEYWORD not in line]
        return "\n".join(filtered).strip()
