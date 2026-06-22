"""OpenAI-compatible proxy routes for ContextPack."""

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, Optional

import httpx
from fastapi import APIRouter, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from contextpack import storage
from contextpack.analytics import AnalyticsEngine
from contextpack.codebook import CodebookManager
from contextpack.compressor import Compressor
from contextpack.config import settings
from contextpack.extractor import PatternExtractor
from contextpack.negotiator import Negotiator
from contextpack.optimizer import TokenBudgetOptimizer
from contextpack.refstore import ReferenceStore
from contextpack.router import ContentRouter
from contextpack.summarizer import AutoSummarizer

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Singletons (created once at import time; storage is async so init at startup)
# ---------------------------------------------------------------------------
_codebook_manager = CodebookManager(config=settings)
_extractor = PatternExtractor()
_compressor = Compressor(codebook_manager=_codebook_manager)
_negotiator = Negotiator(codebook_manager=_codebook_manager, config=settings)
_analytics = AnalyticsEngine()
_refstore = ReferenceStore(threshold_tokens=settings.REF_THRESHOLD_TOKENS)
_summarizer = AutoSummarizer(settings)
_optimizer = TokenBudgetOptimizer(budget=settings.TOKEN_BUDGET)
_content_router = ContentRouter()


# ---------------------------------------------------------------------------
# Anthropic ↔ OpenAI translation helpers
# ---------------------------------------------------------------------------

_MODEL_MAP_OAI_TO_ANTHROPIC: dict[str, str] = {
    "gpt-4o": "claude-opus-4-8",
    "gpt-4": "claude-opus-4-8",
    "gpt-4-turbo": "claude-opus-4-8",
    "gpt-3.5-turbo": "claude-haiku-4-5",
    "gpt-4o-mini": "claude-haiku-4-5",
}


def _translate_model_to_anthropic(model: str) -> str:
    return _MODEL_MAP_OAI_TO_ANTHROPIC.get(model, model)


def _oai_messages_to_anthropic(messages: list[dict]) -> tuple[Optional[str], list[dict]]:
    """
    Split OpenAI messages into (system_text, non_system_messages).

    Anthropic puts system content in a top-level `system` field, not in the
    messages list.
    """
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
            # Normalize content to Anthropic format
            if isinstance(content, str):
                anthropic_content: Any = [{"type": "text", "text": content}]
            elif isinstance(content, list):
                anthropic_content = content  # pass-through vision blocks etc.
            else:
                anthropic_content = [{"type": "text", "text": str(content)}]

            anthropic_role = "user" if role == "user" else "assistant"
            conversation.append({"role": anthropic_role, "content": anthropic_content})

    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, conversation


def _anthropic_response_to_oai(anthropic_resp: dict, model: str) -> dict:
    """Convert Anthropic /messages response body to OpenAI chat.completion format."""
    content_blocks = anthropic_resp.get("content", [])
    text_parts = [b.get("text", "") for b in content_blocks if b.get("type") == "text"]
    full_text = "".join(text_parts)

    usage = anthropic_resp.get("usage", {})
    prompt_tokens = usage.get("input_tokens", 0)
    completion_tokens = usage.get("output_tokens", 0)

    return {
        "id": anthropic_resp.get("id", f"chatcmpl-{uuid.uuid4().hex}"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": full_text,
                },
                "finish_reason": anthropic_resp.get("stop_reason", "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "_anthropic_raw": anthropic_resp,
    }


# ---------------------------------------------------------------------------
# Upstream call helpers
# ---------------------------------------------------------------------------

async def _call_anthropic(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict,
    api_key: str | None = None,
) -> dict:
    key_to_use = api_key or settings.UPSTREAM_API_KEY
    anthropic_model = _translate_model_to_anthropic(model)
    system_text, conversation = _oai_messages_to_anthropic(messages)

    payload: dict[str, Any] = {
        "model": anthropic_model,
        "messages": conversation,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system_text:
        payload["system"] = system_text

    headers = {
        "x-api-key": key_to_use,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{settings.UPSTREAM_BASE_URL.rstrip('/')}/v1/messages",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        return _anthropic_response_to_oai(resp.json(), model)


async def _call_openai(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict,
    api_key: str | None = None,
) -> dict:
    key_to_use = api_key or settings.UPSTREAM_API_KEY
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **extra_body,
    }
    headers = {
        "Authorization": f"Bearer {key_to_use}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{settings.UPSTREAM_BASE_URL.rstrip('/')}/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


async def _call_upstream(
    messages: list[dict],
    model: str,
    max_tokens: int = 4096,
    temperature: float = 1.0,
    extra_body: dict | None = None,
    api_key: str | None = None,
) -> dict:
    extra_body = extra_body or {}
    if settings.UPSTREAM_PROVIDER.lower() == "anthropic":
        return await _call_anthropic(
            messages, model, max_tokens, temperature, extra_body, api_key=api_key
        )
    else:
        return await _call_openai(
            messages, model, max_tokens, temperature, extra_body, api_key=api_key
        )


# ---------------------------------------------------------------------------
# Streaming upstream helpers
# ---------------------------------------------------------------------------

async def _stream_openai(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    api_key: str | None = None,
) -> AsyncIterator[bytes]:
    """Yield raw SSE byte chunks from OpenAI streaming endpoint."""
    key_to_use = api_key or settings.UPSTREAM_API_KEY
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {key_to_use}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            f"{settings.UPSTREAM_BASE_URL.rstrip('/')}/v1/chat/completions",
            headers=headers,
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                yield chunk


async def _stream_anthropic(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    api_key: str | None = None,
) -> AsyncIterator[bytes]:
    """Stream from Anthropic and translate SSE events to OpenAI SSE format."""
    key_to_use = api_key or settings.UPSTREAM_API_KEY
    anthropic_model = _translate_model_to_anthropic(model)
    system_text, conversation = _oai_messages_to_anthropic(messages)
    payload: dict[str, Any] = {
        "model": anthropic_model,
        "messages": conversation,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if system_text:
        payload["system"] = system_text

    headers = {
        "x-api-key": key_to_use,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            f"{settings.UPSTREAM_BASE_URL.rstrip('/')}/v1/messages",
            headers=headers,
            json=payload,
        ) as resp:
            resp.raise_for_status()
            buffer = ""
            async for raw_chunk in resp.aiter_text():
                buffer += raw_chunk
                # Process complete SSE lines
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str in ("[DONE]", ""):
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    event_type = event.get("type", "")

                    if event_type == "content_block_delta":
                        delta = event.get("delta", {})
                        text_chunk = delta.get("text", "")
                        if text_chunk:
                            oai_chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": text_chunk},
                                    "finish_reason": None,
                                }],
                            }
                            yield f"data: {json.dumps(oai_chunk)}\n\n".encode()

                    elif event_type == "message_stop":
                        oai_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }],
                        }
                        yield f"data: {json.dumps(oai_chunk)}\n\n".encode()
                        yield b"data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Streaming handler
# ---------------------------------------------------------------------------

async def _handle_streaming(
    messages: list[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    session_id: str,
    compression_stats,
    pending_candidates: list,
    api_key: str | None = None,
):
    """Stream response as SSE (Server-Sent Events) in OpenAI format."""

    orig_tokens = compression_stats.original_tokens if compression_stats else 0
    comp_tokens = compression_stats.compressed_tokens if compression_stats else orig_tokens
    saved_tokens = compression_stats.tokens_saved if compression_stats else 0

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    async def generate() -> AsyncIterator[bytes]:
        # Emit a leading metadata chunk with ContextPack stats
        meta_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            "contextpack": {
                "original_tokens": orig_tokens,
                "compressed_tokens": comp_tokens,
                "tokens_saved": saved_tokens,
                "session_id": session_id,
            },
        }
        yield f"data: {json.dumps(meta_chunk)}\n\n".encode()

        # Stream from upstream and collect full text
        full_text_parts: list[str] = []
        is_anthropic = settings.UPSTREAM_PROVIDER.lower() == "anthropic"

        try:
            if is_anthropic:
                stream_iter = _stream_anthropic(
                    messages, model, max_tokens, temperature, api_key=api_key
                )
            else:
                stream_iter = _stream_openai(
                    messages, model, max_tokens, temperature, api_key=api_key
                )

            async for raw_chunk in stream_iter:
                if not raw_chunk:
                    continue

                # Collect text from OpenAI-format SSE chunks (both native and translated)
                chunk_text = raw_chunk.decode("utf-8", errors="replace")
                for sse_line in chunk_text.split("\n"):
                    sse_line = sse_line.strip()
                    if sse_line.startswith("data:"):
                        data_str = sse_line[5:].strip()
                        if data_str and data_str != "[DONE]":
                            try:
                                chunk_obj = json.loads(data_str)
                                choices = chunk_obj.get("choices", [])
                                if choices:
                                    delta_content = choices[0].get("delta", {}).get("content", "")
                                    if delta_content:
                                        full_text_parts.append(delta_content)
                            except (json.JSONDecodeError, KeyError):
                                pass

                yield raw_chunk

        except Exception as exc:
            logger.error("Streaming upstream error: %s", exc)
            error_chunk = {"error": {"message": str(exc), "type": "upstream_error"}}
            yield f"data: {json.dumps(error_chunk)}\n\n".encode()
            return

        # After stream ends, do async post-processing (confirmation + analytics)
        full_response_text = "".join(full_text_parts)
        if full_response_text and pending_candidates:
            try:
                await _negotiator.parse_confirmation(
                    full_response_text, session_id, pending_candidates
                )
            except Exception as exc:
                logger.warning("Stream: confirmation parsing failed: %s", exc)

        try:
            confirmed_entries = await _codebook_manager.get_codebook_for_session(session_id)
            await _analytics.record_request(
                session_id=session_id,
                original_tokens=orig_tokens,
                compressed_tokens=comp_tokens,
                codebook_size=len(confirmed_entries),
                negotiation_increment=0,
            )
        except Exception as exc:
            logger.warning("Stream: analytics update failed: %s", exc)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "X-ContextPack-Session-ID": session_id,
            "X-ContextPack-Original-Tokens": str(orig_tokens),
            "X-ContextPack-Compressed-Tokens": str(comp_tokens),
            "X-ContextPack-Savings": str(saved_tokens),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Utility: extract plain text from a response dict
# ---------------------------------------------------------------------------

def _get_response_text(response: dict) -> str:
    choices = response.get("choices", [])
    if choices:
        msg = choices[0].get("message", {})
        return msg.get("content", "") or ""
    return ""


# ---------------------------------------------------------------------------
# Main proxy endpoint
# ---------------------------------------------------------------------------

@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint with ContextPack compression.

    Pipeline:
      1. Parse request, obtain/generate session_id
      2. Extract patterns from messages, record frequencies
      3. Negotiate codebook if conditions met
      4. Compress messages using confirmed codebook
      5. Forward to upstream LLM
      6. Parse CODEBOOK_CONFIRMED from response
      7. Decompress response symbols
      8. Update analytics
      9. Return OpenAI-format response with X-ContextPack-* headers
    """
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}")

    # -- 1. Session ID --
    session_id = request.headers.get("x-session-id") or str(uuid.uuid4())

    # -- 1b. Bring-Your-Own-Key (BYOK) --
    # If the caller supplies a real Authorization: Bearer key, use it for the
    # upstream call so each user pays their own bill. Otherwise fall back to
    # settings.UPSTREAM_API_KEY (the server's .env key).
    auth_header = request.headers.get("authorization", "")
    user_api_key = None
    if auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
        # Only treat as a real key if it looks like one (not a placeholder)
        if candidate and candidate not in ("anything", "any", "none", "") and len(candidate) > 10:
            user_api_key = candidate

    messages: list[dict] = body.get("messages", [])
    model: str = body.get("model", "claude-opus-4-8")
    max_tokens: int = body.get("max_tokens", 4096)
    temperature: float = body.get("temperature", 1.0)
    stream: bool = body.get("stream", False)

    if not messages:
        raise HTTPException(status_code=400, detail="messages is required")

    # -- 2. Extract patterns & record frequencies --
    try:
        patterns = _extractor.extract_from_messages(messages)
        for pattern in patterns:
            await _codebook_manager.record_pattern(
                scope_id=session_id,
                content=pattern.content,
                token_count=pattern.token_count,
            )
    except Exception as exc:
        logger.warning("Pattern extraction failed: %s", exc)

    # -- 2b. Token budget analysis --
    if settings.TOKEN_BUDGET > 0:
        try:
            plan = _optimizer.plan(messages, _extractor.count_tokens, _content_router)
            logger.info("Budget plan: %s", _optimizer.summary(plan))
        except Exception as exc:
            logger.warning("Budget optimization failed: %s", exc)

    # -- 2c. Lazy ref stripping (ENABLE_LAZY_REFS) --
    ref_tokens_saved = 0
    stored_refs: list = []
    if settings.ENABLE_LAZY_REFS:
        try:
            messages, ref_tokens_saved, stored_refs = _refstore.process_messages(
                messages, session_id, _extractor.count_tokens, _content_router
            )
            if stored_refs:
                # Inject retrieve_context tool into the body for upstream
                body = _refstore.inject_tool(body)
                # Rebuild messages from updated body (in case body was mutated)
                messages = body.get("messages", messages)
        except Exception as exc:
            logger.warning("Lazy ref stripping failed: %s", exc)

    # -- 3. Negotiate codebook if needed --
    negotiation_increment = 0
    pending_candidates = []
    try:
        messages, pending_candidates, did_negotiate = await _negotiator.inject_into_messages(
            messages, session_id
        )
        if did_negotiate:
            negotiation_increment = 1
    except Exception as exc:
        logger.warning("Negotiation injection failed: %s", exc)

    # -- 4. Compress messages --
    compressed_messages = messages
    compression_stats = None
    try:
        compressed_messages, compression_stats = await _compressor.compress_messages(
            messages, session_id
        )
    except Exception as exc:
        logger.warning("Compression failed: %s", exc)
        compressed_messages = messages

    # -- 5. Forward to upstream (streaming or non-streaming) --
    if stream:
        return await _handle_streaming(
            messages=compressed_messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            session_id=session_id,
            compression_stats=compression_stats,
            pending_candidates=pending_candidates,
            api_key=user_api_key,
        )

    try:
        upstream_response = await _call_upstream(
            messages=compressed_messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            api_key=user_api_key,
        )
    except httpx.HTTPStatusError as exc:
        logger.error("Upstream HTTP error: %s", exc)
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=exc.response.text,
        )
    except Exception as exc:
        logger.error("Upstream call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Upstream error: {exc}")

    # -- 5b. Handle retrieve_context tool call --
    try:
        is_tool_call, ref_id = _refstore.has_tool_call(upstream_response)
        if is_tool_call and ref_id:
            ref = _refstore.retrieve(ref_id)
            if ref:
                tool_call_msg = upstream_response["choices"][0]["message"]
                tool_call_id = tool_call_msg.get("tool_calls", [{}])[0].get("id", "tc_0")
                tool_result_messages = compressed_messages + [
                    tool_call_msg,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": ref.content,
                    },
                ]
                upstream_response = await _call_upstream(
                    messages=tool_result_messages,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    api_key=user_api_key,
                )
                logger.info(
                    "Retrieved ref %s for LLM (%d tokens)", ref_id, ref.token_count
                )
    except Exception as exc:
        logger.warning("retrieve_context tool handling failed: %s", exc)

    # -- 6. Parse CODEBOOK_CONFIRMED --
    response_text = _get_response_text(upstream_response)
    confirmed = False
    if pending_candidates:
        try:
            confirmed = await _negotiator.parse_confirmation(
                response_text, session_id, pending_candidates
            )
            if confirmed:
                response_text = _negotiator.strip_confirmation_keyword(response_text)
                # Update response text in the choices
                if upstream_response.get("choices"):
                    upstream_response["choices"][0]["message"]["content"] = response_text
        except Exception as exc:
            logger.warning("Confirmation parsing failed: %s", exc)

    # -- 7. Decompress response symbols --
    try:
        response_text = await _compressor.decompress_response(response_text, session_id)
        if upstream_response.get("choices"):
            upstream_response["choices"][0]["message"]["content"] = response_text
    except Exception as exc:
        logger.warning("Decompression failed: %s", exc)

    # -- 8. Update analytics --
    try:
        orig_tokens = compression_stats.original_tokens if compression_stats else 0
        comp_tokens = compression_stats.compressed_tokens if compression_stats else orig_tokens
        confirmed_entries = await _codebook_manager.get_codebook_for_session(session_id)
        await _analytics.record_request(
            session_id=session_id,
            original_tokens=orig_tokens,
            compressed_tokens=comp_tokens,
            codebook_size=len(confirmed_entries),
            negotiation_increment=negotiation_increment,
        )
    except Exception as exc:
        logger.warning("Analytics update failed: %s", exc)

    # -- 9. Build response with extra headers --
    saved = (compression_stats.tokens_saved if compression_stats else 0)
    orig = (compression_stats.original_tokens if compression_stats else 0)
    comp = (compression_stats.compressed_tokens if compression_stats else orig)
    cb_size = len(await _codebook_manager.get_codebook_for_session(session_id))

    response_obj = JSONResponse(content=upstream_response)
    response_obj.headers["X-ContextPack-Session-ID"] = session_id
    response_obj.headers["X-ContextPack-Original-Tokens"] = str(orig)
    response_obj.headers["X-ContextPack-Compressed-Tokens"] = str(comp)
    response_obj.headers["X-ContextPack-Savings"] = str(saved)
    response_obj.headers["X-ContextPack-Codebook-Size"] = str(cb_size)
    response_obj.headers["X-ContextPack-Ref-Savings"] = str(ref_tokens_saved)
    response_obj.headers["X-ContextPack-Refs-Created"] = str(len(stored_refs))

    return response_obj


# ---------------------------------------------------------------------------
# Analytics endpoints
# ---------------------------------------------------------------------------

@router.get("/v1/analytics")
async def get_global_analytics():
    """Return global token compression statistics."""
    stats = await _analytics.get_global_stats()
    return {
        "total_sessions": stats.total_sessions,
        "total_tokens_processed": stats.total_tokens_processed,
        "total_tokens_saved": stats.total_tokens_saved,
        "overall_compression_ratio": stats.overall_compression_ratio,
        "total_codebook_entries": stats.total_codebook_entries,
    }


# NOTE: specific routes must come BEFORE /{session_id} to avoid shadowing
@router.get("/v1/analytics/sessions/top")
async def get_top_sessions(limit: int = 10):
    """Return the top sessions by tokens saved."""
    return await _analytics.get_top_sessions(limit=limit)


@router.get("/v1/analytics/{session_id}")
async def get_session_analytics(session_id: str):
    """Return token compression statistics for a specific session."""
    return await _analytics.get_session_stats(session_id)


# ---------------------------------------------------------------------------
# Codebook endpoints
# ---------------------------------------------------------------------------

@router.get("/v1/codebook/{session_id}")
async def get_codebook(session_id: str):
    """Return the active codebook for a session."""
    entries = await _codebook_manager.get_all_entries_for_session(session_id)
    return {
        "session_id": session_id,
        "entries": [
            {
                "id": e.id,
                "symbol": e.symbol,
                "content": e.content,
                "token_count": e.token_count,
                "symbol_token_count": e.symbol_token_count,
                "net_savings_per_use": e.net_savings_per_use,
                "use_count": e.use_count,
                "tokens_saved": e.tokens_saved,
                "confirmed_by_llm": e.confirmed_by_llm,
            }
            for e in entries
        ],
        "confirmed_count": sum(1 for e in entries if e.confirmed_by_llm),
        "pending_count": sum(1 for e in entries if not e.confirmed_by_llm),
    }


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

@router.delete("/v1/session/{session_id}")
async def reset_session(session_id: str):
    """Delete all codebook and analytics data for a session."""
    await storage.delete_session_data(session_id)
    return {"status": "deleted", "session_id": session_id}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "version": "0.1.0",
        "upstream_provider": settings.UPSTREAM_PROVIDER,
        "upstream_base_url": settings.UPSTREAM_BASE_URL,
    }


# ---------------------------------------------------------------------------
# Dashboard (delegated to dashboard.app)
# ---------------------------------------------------------------------------

@router.get("/dashboard")
async def dashboard(session_id: Optional[str] = None):
    """Serve the HTML analytics dashboard."""
    from contextpack.dashboard.app import render_dashboard
    html = await render_dashboard(session_id)
    return Response(content=html, media_type="text/html")
