"""
Lazy Reference Store — strips large content from messages, replaces with [REF_xxxx],
gives the LLM a retrieve_context tool to get it back when needed.

Flow:
  User message has 3000-token code block
  → ReferenceStore detects it (>threshold tokens)
  → Strips it, stores as REF_a1b2c3 in SQLite
  → Sends "[REF_a1b2c3: Python module (247 lines)]" instead
  → Injects retrieve_context tool definition
  → LLM calls retrieve_context("REF_a1b2c3") if it needs it
  → Proxy intercepts tool call, returns content, continues conversation
  → Net saving: 3000 tokens if LLM solves task without reading the file
"""

import hashlib
import json
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

REF_THRESHOLD_TOKENS = 100  # content larger than this gets ref-ified
REF_PREFIX = "REF"

@dataclass
class StoredRef:
    ref_id: str       # e.g. "a1b2c3"
    content: str      # full original content
    token_count: int
    content_type: str  # "code", "json", "prose" etc
    label: str        # human label: "Python module (247 lines)"
    session_id: str

# Tool definition to inject into LLM requests
RETRIEVE_TOOL_OPENAI = {
    "type": "function",
    "function": {
        "name": "retrieve_context",
        "description": "Retrieve the full content of a context reference. Use this when you need to read the actual content of a [REF_xxxx] placeholder.",
        "parameters": {
            "type": "object",
            "properties": {
                "ref_id": {
                    "type": "string",
                    "description": "The reference ID from the [REF_xxxx] placeholder, e.g. 'a1b2c3'"
                }
            },
            "required": ["ref_id"]
        }
    }
}


class ReferenceStore:
    """
    Strips large content segments from messages and stores them locally.

    The LLM gets a retrieve_context tool and only loads content when needed.
    """

    def __init__(self, threshold_tokens: int = REF_THRESHOLD_TOKENS):
        self.threshold = threshold_tokens
        self._store: dict[str, StoredRef] = {}  # in-memory, keyed by ref_id

    def make_ref_id(self, content: str) -> str:
        """Generate a short deterministic ref ID from content hash."""
        return hashlib.sha256(content.encode()).hexdigest()[:8]

    def make_label(self, content: str, content_type: str) -> str:
        """Generate a human-readable label for the ref placeholder."""
        lines = content.count('\n') + 1
        words = len(content.split())
        if content_type == "code":
            return f"code block ({lines} lines)"
        elif content_type == "json":
            return f"JSON data ({words} tokens)"
        elif content_type == "log":
            return f"log output ({lines} lines)"
        else:
            return f"content ({words} words)"

    def store(self, content: str, content_type: str, session_id: str, token_count: int) -> StoredRef:
        """Store content and return a StoredRef with the ref_id."""
        ref_id = self.make_ref_id(content)
        label = self.make_label(content, content_type)
        ref = StoredRef(
            ref_id=ref_id,
            content=content,
            token_count=token_count,
            content_type=content_type,
            label=label,
            session_id=session_id,
        )
        self._store[ref_id] = ref
        logger.debug("Stored ref %s (%d tokens)", ref_id, token_count)
        return ref

    def retrieve(self, ref_id: str) -> StoredRef | None:
        """Retrieve stored content by ref_id."""
        return self._store.get(ref_id)

    def placeholder(self, ref: StoredRef) -> str:
        """Return the placeholder string to embed in the message."""
        return f"[{REF_PREFIX}_{ref.ref_id}: {ref.label}]"

    def process_messages(
        self,
        messages: list[dict],
        session_id: str,
        token_counter,  # callable(text) -> int
        content_router,  # ContentRouter instance
    ) -> tuple[list[dict], int, list[StoredRef]]:
        """
        Scan messages for large content segments, strip and ref them.

        Returns:
            (modified_messages, total_tokens_saved, stored_refs)
        """
        from contextpack.router import ContentRouter  # noqa: F401

        modified = []
        total_saved = 0
        stored_refs = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if not isinstance(content, str) or role == "system":
                modified.append(msg)
                continue

            # Split into segments and check each for size
            segments = content_router.split_segments(content)
            new_content = ""

            for segment_text, segment_type in segments:
                token_count = token_counter(segment_text)

                if token_count >= self.threshold and len(segment_text.strip()) > 50:
                    # Large enough to ref-ify
                    ref = self.store(segment_text, segment_type.value, session_id, token_count)
                    ph = self.placeholder(ref)
                    new_content += ph
                    total_saved += token_count - token_counter(ph)
                    stored_refs.append(ref)
                    logger.info(
                        "Ref-ified %s segment: %d tokens → %s",
                        segment_type.value, token_count, ph,
                    )
                else:
                    new_content += segment_text

            if new_content != content:
                modified.append({**msg, "content": new_content})
            else:
                modified.append(msg)

        return modified, total_saved, stored_refs

    def has_tool_call(self, response: dict) -> tuple[bool, str | None]:
        """Check if the LLM response contains a retrieve_context tool call."""
        choices = response.get("choices", [])
        if not choices:
            return False, None

        msg = choices[0].get("message", {})
        tool_calls = msg.get("tool_calls", [])

        for tc in tool_calls:
            fn = tc.get("function", {})
            if fn.get("name") == "retrieve_context":
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                    return True, args.get("ref_id")
                except Exception:
                    pass

        return False, None

    def inject_tool(self, body: dict) -> dict:
        """Add retrieve_context tool to the request body."""
        tools = list(body.get("tools", []))
        # Don't add duplicate
        existing_names = [
            t.get("function", {}).get("name")
            for t in tools
            if t.get("type") == "function"
        ]
        if "retrieve_context" not in existing_names:
            tools.append(RETRIEVE_TOOL_OPENAI)
        return {**body, "tools": tools}
