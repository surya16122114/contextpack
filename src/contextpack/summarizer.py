"""
AutoSummarizer — compress long content to a LLM-generated summary.

Unlike ref store (which stores and retrieves on demand), summarizer
permanently reduces content using a fast/cheap model. Best for:
- Very long documents where the LLM only needs key facts
- Old conversation history that can be compressed to bullet points
- RAG chunks that can be distilled

Uses gpt-4o-mini or claude-haiku-4-5 (cheapest available) for summarization.
"""

import logging

import httpx

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """Summarize the following content concisely. \
Preserve all key facts, numbers, names, and technical details.
Output ONLY the summary, no preamble.

Content to summarize:
{content}"""


class AutoSummarizer:
    def __init__(self, config):
        self.config = config
        # Token threshold above which we auto-summarize (if enabled)
        self.threshold = getattr(config, "SUMMARIZE_THRESHOLD", 500)
        self.enabled = getattr(config, "ENABLE_SUMMARIZER", False)

    async def summarize(self, content: str, max_summary_tokens: int = 150) -> tuple[str, int]:
        """
        Summarize content using a cheap model.
        Returns (summary, original_token_count).
        """
        if not self.enabled:
            return content, 0

        try:
            # Use cheapest model for summarization
            model = (
                "gpt-4o-mini"
                if self.config.UPSTREAM_PROVIDER == "openai"
                else "claude-haiku-4-5"
            )

            if self.config.UPSTREAM_PROVIDER == "openai":
                result = await self._summarize_openai(content, model, max_summary_tokens)
            else:
                result = await self._summarize_anthropic(content, max_summary_tokens)

            return result, len(content.split())

        except Exception as e:
            logger.warning("Summarization failed: %s", e)
            return content, 0

    async def _summarize_openai(self, content: str, model: str, max_tokens: int) -> str:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": SUMMARY_PROMPT.format(content=content[:4000]),
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.3,
        }
        headers = {
            "Authorization": f"Bearer {self.config.UPSTREAM_API_KEY}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.config.UPSTREAM_BASE_URL.rstrip('/')}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    async def _summarize_anthropic(self, content: str, max_tokens: int) -> str:
        payload = {
            "model": "claude-haiku-4-5",
            "messages": [
                {
                    "role": "user",
                    "content": SUMMARY_PROMPT.format(content=content[:4000]),
                }
            ],
            "max_tokens": max_tokens,
        }
        headers = {
            "x-api-key": self.config.UPSTREAM_API_KEY,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.config.UPSTREAM_BASE_URL.rstrip('/')}/v1/messages",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["content"][0]["text"]

    async def maybe_summarize_history(
        self,
        messages: list[dict],
        keep_last_n: int = 4,
        token_counter=None,
    ) -> tuple[list[dict], int]:
        """
        Summarize old conversation history to save tokens.

        Keeps the last `keep_last_n` messages verbatim.
        Summarizes everything before that into a single summary message.

        Returns (modified_messages, tokens_saved).
        """
        if not self.enabled or len(messages) <= keep_last_n + 1:
            return messages, 0

        # Split: system messages always kept, old history summarized, recent kept
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        if len(non_system) <= keep_last_n:
            return messages, 0

        old = non_system[:-keep_last_n]
        recent = non_system[-keep_last_n:]

        # Build text of old messages to summarize
        old_text = "\n".join(
            f"{m['role'].upper()}: {m.get('content', '')}"
            for m in old
            if isinstance(m.get("content"), str)
        )

        if not old_text.strip():
            return messages, 0

        original_tokens = token_counter(old_text) if token_counter else len(old_text.split())

        summary, _ = await self.summarize(old_text, max_summary_tokens=200)
        summary_msg = {
            "role": "system",
            "content": f"[CONVERSATION HISTORY SUMMARY]\n{summary}",
        }

        summary_tokens = token_counter(summary) if token_counter else len(summary.split())
        tokens_saved = max(0, original_tokens - summary_tokens)

        return system_msgs + [summary_msg] + recent, tokens_saved
