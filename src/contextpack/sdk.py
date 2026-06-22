"""
ContextPack Python SDK — use compression directly without running the proxy server.

Usage:
    from contextpack import ContextPackClient

    client = ContextPackClient(
        upstream_provider="openai",  # or "anthropic"
        upstream_api_key="sk-...",
        session_id="my-session",     # optional, auto-generated if not provided
    )

    response = client.chat(
        model="gpt-4o",
        messages=[{"role": "user", "content": "..."}]
    )

    print(f"Tokens saved: {response.tokens_saved}")
    print(f"Response: {response.content}")
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response dataclass
# ---------------------------------------------------------------------------

@dataclass
class ChatResponse:
    content: str
    model: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    codebook_size: int
    session_id: str
    finish_reason: str
    usage: dict


# ---------------------------------------------------------------------------
# Model map (mirrors proxy.py)
# ---------------------------------------------------------------------------

_MODEL_MAP_OAI_TO_ANTHROPIC: dict[str, str] = {
    "gpt-4o": "claude-opus-4-8",
    "gpt-4": "claude-opus-4-8",
    "gpt-4-turbo": "claude-opus-4-8",
    "gpt-3.5-turbo": "claude-haiku-4-5",
    "gpt-4o-mini": "claude-haiku-4-5",
}


def _translate_model(model: str) -> str:
    return _MODEL_MAP_OAI_TO_ANTHROPIC.get(model, model)


# ---------------------------------------------------------------------------
# SDK Client
# ---------------------------------------------------------------------------

class ContextPackClient:
    """
    Sync Python SDK for ContextPack compression.

    Can be used standalone without running the proxy server.
    All compression, codebook negotiation, and analytics happen in-process.
    """

    def __init__(
        self,
        upstream_provider: str = "openai",
        upstream_api_key: str = "",
        upstream_base_url: str = "",
        session_id: Optional[str] = None,
        db_path: str = "",
        min_freq: int = 3,
        negotiate_after: int = 2,
        verbose: bool = False,
    ):
        self.session_id = session_id or str(uuid.uuid4())
        self.verbose = verbose

        # Build a Settings-like config object inline to avoid importing global settings
        self._upstream_provider = upstream_provider
        self._upstream_api_key = upstream_api_key

        if upstream_base_url:
            self._upstream_base_url = upstream_base_url.rstrip("/")
        elif upstream_provider.lower() == "anthropic":
            self._upstream_base_url = "https://api.anthropic.com"
        else:
            self._upstream_base_url = "https://api.openai.com"

        if db_path:
            self._db_path = db_path
        else:
            self._db_path = str(Path.home() / ".contextpack" / "contextpack.db")

        # Patch settings so storage/codebook/analytics modules use the right DB
        self._patch_settings(min_freq=min_freq, negotiate_after=negotiate_after)

        # Lazy-initialize storage (done in first achat call)
        self._storage_initialized = False

        # Import here to pick up patched settings
        from contextpack.codebook import CodebookManager
        from contextpack.compressor import Compressor
        from contextpack.extractor import PatternExtractor
        from contextpack.negotiator import Negotiator
        from contextpack.analytics import AnalyticsEngine
        from contextpack.config import settings as _settings

        self._codebook_manager = CodebookManager(config=_settings)
        self._extractor = PatternExtractor()
        self._compressor = Compressor(codebook_manager=self._codebook_manager)
        self._negotiator = Negotiator(codebook_manager=self._codebook_manager, config=_settings)
        self._analytics = AnalyticsEngine()

        if verbose:
            logging.basicConfig(level=logging.DEBUG)

    def _patch_settings(self, min_freq: int, negotiate_after: int) -> None:
        """Patch global settings to use SDK-provided values."""
        from contextpack import config as _config_module
        _config_module.settings.DB_PATH = self._db_path
        _config_module.settings.UPSTREAM_API_KEY = self._upstream_api_key
        _config_module.settings.UPSTREAM_BASE_URL = self._upstream_base_url
        _config_module.settings.UPSTREAM_PROVIDER = self._upstream_provider
        _config_module.settings.CODEBOOK_MIN_FREQ = min_freq
        _config_module.settings.CODEBOOK_NEGOTIATE_AFTER = negotiate_after

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 4096,
        **kwargs,
    ) -> ChatResponse:
        """Synchronous chat with compression. Runs async internally."""
        return asyncio.run(self.achat(model, messages, max_tokens, **kwargs))

    async def achat(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = 4096,
        temperature: float = 1.0,
        **kwargs,
    ) -> ChatResponse:
        """Async chat with compression."""
        from contextpack import storage

        # Initialize DB once
        if not self._storage_initialized:
            await storage.init_db()
            self._storage_initialized = True

        session_id = self.session_id

        # 1. Extract patterns
        try:
            patterns = self._extractor.extract_from_messages(messages)
        except Exception as exc:
            logger.warning("Pattern extraction failed: %s", exc)
            patterns = []

        # 2. Record frequencies
        for pattern in patterns:
            try:
                await self._codebook_manager.record_pattern(
                    scope_id=session_id,
                    content=pattern.content,
                    token_count=pattern.token_count,
                )
            except Exception as exc:
                logger.warning("record_pattern failed: %s", exc)

        # 3. Negotiate if needed
        pending_candidates: list = []
        negotiation_increment = 0
        try:
            messages, pending_candidates, did_negotiate = await self._negotiator.inject_into_messages(
                messages, session_id
            )
            if did_negotiate:
                negotiation_increment = 1
        except Exception as exc:
            logger.warning("Negotiation injection failed: %s", exc)

        # 4. Compress
        compression_stats = None
        compressed_messages = messages
        try:
            compressed_messages, compression_stats = await self._compressor.compress_messages(
                messages, session_id
            )
        except Exception as exc:
            logger.warning("Compression failed: %s", exc)

        # 5. Call upstream
        try:
            upstream_response = await self._call_upstream(
                messages=compressed_messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            raise RuntimeError(f"Upstream call failed: {exc}") from exc

        # 6. Parse confirmation
        response_text = self._get_response_text(upstream_response)
        if pending_candidates:
            try:
                confirmed = await self._negotiator.parse_confirmation(
                    response_text, session_id, pending_candidates
                )
                if confirmed:
                    response_text = self._negotiator.strip_confirmation_keyword(response_text)
                    if upstream_response.get("choices"):
                        upstream_response["choices"][0]["message"]["content"] = response_text
            except Exception as exc:
                logger.warning("Confirmation parsing failed: %s", exc)

        # 7. Decompress response
        try:
            response_text = await self._compressor.decompress_response(response_text, session_id)
            if upstream_response.get("choices"):
                upstream_response["choices"][0]["message"]["content"] = response_text
        except Exception as exc:
            logger.warning("Decompression failed: %s", exc)

        # 8. Update analytics
        orig_tokens = compression_stats.original_tokens if compression_stats else 0
        comp_tokens = compression_stats.compressed_tokens if compression_stats else orig_tokens
        confirmed_entries = []
        try:
            confirmed_entries = await self._codebook_manager.get_codebook_for_session(session_id)
            await self._analytics.record_request(
                session_id=session_id,
                original_tokens=orig_tokens,
                compressed_tokens=comp_tokens,
                codebook_size=len(confirmed_entries),
                negotiation_increment=negotiation_increment,
            )
        except Exception as exc:
            logger.warning("Analytics update failed: %s", exc)

        # 9. Build ChatResponse
        saved = compression_stats.tokens_saved if compression_stats else 0
        ratio = compression_stats.compression_ratio if compression_stats else 1.0
        usage = upstream_response.get("usage", {})
        finish_reason = "stop"
        if upstream_response.get("choices"):
            finish_reason = upstream_response["choices"][0].get("finish_reason", "stop") or "stop"

        return ChatResponse(
            content=response_text,
            model=model,
            original_tokens=orig_tokens,
            compressed_tokens=comp_tokens,
            tokens_saved=saved,
            compression_ratio=ratio,
            codebook_size=len(confirmed_entries),
            session_id=session_id,
            finish_reason=finish_reason,
            usage=usage,
        )

    def stats(self) -> dict:
        """Get compression stats for this session."""
        return asyncio.run(self._async_session_stats())

    def codebook(self) -> list[dict]:
        """Get active codebook entries for this session."""
        return asyncio.run(self._async_codebook())

    def reset(self) -> None:
        """Reset this session's codebook."""
        asyncio.run(self._async_reset())

    @property
    def session_stats(self) -> dict:
        return asyncio.run(self._async_session_stats())

    # ------------------------------------------------------------------
    # Private async helpers
    # ------------------------------------------------------------------

    async def _async_session_stats(self) -> dict:
        from contextpack import storage
        return await storage.get_or_create_session_analytics(self.session_id)

    async def _async_codebook(self) -> list[dict]:
        entries = await self._codebook_manager.get_all_entries_for_session(self.session_id)
        return [
            {
                "id": e.id,
                "symbol": e.symbol,
                "content": e.content,
                "token_count": e.token_count,
                "use_count": e.use_count,
                "tokens_saved": e.tokens_saved,
                "confirmed_by_llm": e.confirmed_by_llm,
            }
            for e in entries
        ]

    async def _async_reset(self) -> None:
        from contextpack import storage
        await storage.delete_session_data(self.session_id)

    # ------------------------------------------------------------------
    # Upstream callers (mirrors proxy.py but self-contained)
    # ------------------------------------------------------------------

    async def _call_upstream(
        self,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        if self._upstream_provider.lower() == "anthropic":
            return await self._call_anthropic(messages, model, max_tokens, temperature)
        else:
            return await self._call_openai(messages, model, max_tokens, temperature)

    async def _call_openai(
        self,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self._upstream_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self._upstream_base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    async def _call_anthropic(
        self,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        anthropic_model = _translate_model(model)
        system_parts: list[str] = []
        conversation: list[dict] = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "") or ""
            if role == "system":
                if isinstance(content, str):
                    system_parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            system_parts.append(block.get("text", ""))
            else:
                if isinstance(content, str):
                    anthropic_content: Any = [{"type": "text", "text": content}]
                elif isinstance(content, list):
                    anthropic_content = content
                else:
                    anthropic_content = [{"type": "text", "text": str(content)}]
                anthropic_role = "user" if role == "user" else "assistant"
                conversation.append({"role": anthropic_role, "content": anthropic_content})

        payload: dict[str, Any] = {
            "model": anthropic_model,
            "messages": conversation,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        headers = {
            "x-api-key": self._upstream_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self._upstream_base_url}/v1/messages",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            anthropic_resp = resp.json()

        # Translate to OpenAI format
        content_blocks = anthropic_resp.get("content", [])
        text_parts = [b.get("text", "") for b in content_blocks if b.get("type") == "text"]
        full_text = "".join(text_parts)
        usage = anthropic_resp.get("usage", {})
        return {
            "id": anthropic_resp.get("id", f"chatcmpl-{uuid.uuid4().hex}"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": anthropic_resp.get("stop_reason", "stop"),
            }],
            "usage": {
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            },
        }

    @staticmethod
    def _get_response_text(response: dict) -> str:
        choices = response.get("choices", [])
        if choices:
            msg = choices[0].get("message", {})
            return msg.get("content", "") or ""
        return ""
