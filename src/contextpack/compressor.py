"""Encode/decode messages using the active session codebook."""

import logging
import re
from dataclasses import dataclass

from contextpack.codebook import CodebookEntry, CodebookManager
from contextpack import storage
from contextpack.router import (
    ContentRouter,
    ContentType,
    JsonCompressor,
    CodeCompressor,
    LogCompressor,
    StacktraceCompressor,
    ProseCompressor,
)

logger = logging.getLogger(__name__)

# Module-level router and specialized compressors
_router = ContentRouter()
_json_compressor = JsonCompressor()
_code_compressor = CodeCompressor()
_log_compressor = LogCompressor()
_stacktrace_compressor = StacktraceCompressor()
_prose_compressor = ProseCompressor()


@dataclass
class CompressionStats:
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    entries_used: int
    content_type_savings: int = 0


class Compressor:
    def __init__(self, codebook_manager: CodebookManager):
        self.codebook = codebook_manager

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def compress_messages(
        self,
        messages: list[dict],
        session_id: str,
    ) -> tuple[list[dict], CompressionStats]:
        """
        Replace confirmed codebook content with symbols in the message list.

        Only user/assistant text content is compressed (system prompt is left
        intact so the LLM always has the codebook definition in context).
        Returns modified messages and compression statistics.
        """
        entries = await self.codebook.get_codebook_for_session(session_id)

        original_tokens = self._count_message_tokens(messages)

        # Order matters: codebook substitution MUST run on the ORIGINAL text first.
        # Codebook entries store the original (LLM-negotiated) content verbatim, so
        # if content-type compression ran first it would mangle that text (strip
        # comments, collapse whitespace, abbreviate JSON keys) and the codebook's
        # literal match would silently fail. So per message we: (1) replace any
        # codebook content with its symbol, then (2) content-type-compress whatever
        # remains. The inert [CP_n] symbols are untouched by the content compressors.
        modified_messages: list[dict] = []
        total_entries_used = 0
        ct_saved_chars = 0

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role in ("user", "assistant") and isinstance(content, str) and content:
                # Step 1: codebook substitution on the original content
                if entries:
                    content, used = self.apply_codebook(content, entries)
                    total_entries_used += used
                # Step 2: content-type compression on what's left
                content, ct_chars = self._apply_content_type_compression(content)
                ct_saved_chars += ct_chars
                modified_messages.append({**msg, "content": content})
            else:
                modified_messages.append(msg)

        compressed_tokens = self._count_message_tokens(modified_messages)
        saved = max(0, original_tokens - compressed_tokens)

        stats = CompressionStats(
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            tokens_saved=saved,
            compression_ratio=original_tokens / max(compressed_tokens, 1),
            entries_used=total_entries_used,
            content_type_savings=ct_saved_chars,
        )

        if saved > 0:
            logger.debug(
                "Compressed session %s: %d → %d tokens (saved %d, ratio %.2f, ct_chars %d)",
                session_id, original_tokens, compressed_tokens, saved, stats.compression_ratio,
                ct_saved_chars,
            )

        return modified_messages, stats

    # ------------------------------------------------------------------
    # Content-type-aware pre-compression
    # ------------------------------------------------------------------

    def _apply_content_type_compression(self, text: str) -> tuple[str, int]:
        """
        Detect content type of each segment and apply specialized compression.
        Returns (compressed_text, total_chars_saved).
        """
        segments = _router.split_segments(text)
        if len(segments) == 1 and segments[0][1] == ContentType.PROSE and len(text) <= 500:
            return text, 0

        result_parts: list[str] = []
        total_saved = 0

        for segment_text, content_type in segments:
            if content_type == ContentType.JSON:
                compressed, saved = _json_compressor.compress(segment_text, aggressive=False)
                result_parts.append(compressed)
                total_saved += saved
            elif content_type == ContentType.CODE:
                # Detect language from fence marker if present
                lang = "python"
                fence_match = re.match(r'^```(\w+)', segment_text.strip())
                if fence_match:
                    lang = fence_match.group(1)
                # Strip fence for compression, re-add after
                inner = segment_text
                prefix = ""
                suffix = ""
                if segment_text.strip().startswith("```"):
                    lines = segment_text.split('\n')
                    prefix = lines[0] + '\n'
                    suffix = '\n```' if segment_text.strip().endswith('```') else ''
                    inner = '\n'.join(lines[1:-1]) if suffix else '\n'.join(lines[1:])
                compressed_inner, saved = _code_compressor.compress(inner, language=lang)
                compressed = prefix + compressed_inner + suffix
                result_parts.append(compressed)
                total_saved += saved
            elif content_type == ContentType.LOG:
                compressed, saved = _log_compressor.compress(segment_text)
                result_parts.append(compressed)
                total_saved += saved
            elif content_type == ContentType.STACKTRACE:
                compressed, saved = _stacktrace_compressor.compress(segment_text)
                result_parts.append(compressed)
                total_saved += saved
            elif content_type == ContentType.PROSE:
                compressed, saved = _prose_compressor.compress(segment_text)
                result_parts.append(compressed)
                total_saved += saved
            else:
                # MARKDOWN — light treatment: collapse whitespace only
                compressed, saved = _prose_compressor.compress(segment_text)
                result_parts.append(compressed)
                total_saved += saved

        return ''.join(result_parts), total_saved

    async def decompress_response(self, response_text: str, session_id: str) -> str:
        """
        Expand any [CP_N] symbols in an LLM response back to full content.

        This handles the (unusual) case where the LLM itself uses the symbols
        in its output.
        """
        entries = await self.codebook.get_codebook_for_session(session_id)
        if not entries:
            return response_text
        return self.reverse_codebook(response_text, entries)

    # ------------------------------------------------------------------
    # Core text operations
    # ------------------------------------------------------------------

    def apply_codebook(
        self,
        text: str,
        entries: list[CodebookEntry],
    ) -> tuple[str, int]:
        """
        Replace full content strings with their symbols.

        Returns (compressed_text, number_of_entries_that_matched).
        Entries are sorted longest-first to avoid partial matches.
        """
        # Sort longest content first to replace more specific patterns first
        sorted_entries = sorted(entries, key=lambda e: len(e.content), reverse=True)
        entries_used = 0
        for entry in sorted_entries:
            if entry.content in text:
                text = text.replace(entry.content, entry.symbol)
                entries_used += 1
        return text, entries_used

    def reverse_codebook(self, text: str, entries: list[CodebookEntry]) -> str:
        """Replace symbols with their full content strings."""
        # Sort by symbol length descending to avoid partial replacement (e.g., CP_1 in CP_10)
        sorted_entries = sorted(entries, key=lambda e: len(e.symbol), reverse=True)
        for entry in sorted_entries:
            if entry.symbol in text:
                text = text.replace(entry.symbol, entry.content)
        return text

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _count_message_tokens(self, messages: list[dict]) -> int:
        """Approximate total token count across all message contents."""
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            total = 0
            for msg in messages:
                content = msg.get("content", "") or ""
                if isinstance(content, str):
                    total += len(enc.encode(content))
                elif isinstance(content, list):
                    # Multi-part content (vision, etc.)
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            total += len(enc.encode(block.get("text", "")))
            return total
        except Exception:
            # Fallback: rough word count
            total = 0
            for msg in messages:
                content = msg.get("content", "") or ""
                if isinstance(content, str):
                    total += len(content.split())
            return total
