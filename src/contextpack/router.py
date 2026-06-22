"""ContentRouter — detect content type and route to specialized compressors."""

import json
import re
from enum import Enum

# The prose compressor lives in its own module now (query-aware extractive
# compression). Re-export it here so existing imports keep working:
#   from contextpack.router import ProseCompressor
from contextpack.prose import ProseCompressor  # noqa: F401


class ContentType(Enum):
    JSON = "json"
    CODE = "code"
    LOG = "log"
    PROSE = "prose"
    MARKDOWN = "markdown"
    STACKTRACE = "stacktrace"


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class ContentRouter:
    """Detect content type and route to specialized compressors."""

    _CODE_KEYWORDS = re.compile(
        r'\b(def |class |import |function |const |var |let |fn |func )\b'
    )
    _LOG_LEVEL = re.compile(r'\b(INFO|WARN|WARNING|ERROR|DEBUG|TRACE|FATAL|CRITICAL)\b')
    _TIMESTAMP = re.compile(
        r'\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}'
        r'|\[\d{2}:\d{2}:\d{2}\]'
        r'|\d{2}/\w{3}/\d{4}'
    )
    _MARKDOWN_HEADER = re.compile(r'^#{1,6}\s+\S', re.MULTILINE)
    _CODE_FENCE = re.compile(r'^```', re.MULTILINE)
    _STACKTRACE_PY = re.compile(r'Traceback \(most recent call last\)', re.IGNORECASE)
    _STACKTRACE_JS = re.compile(r'\s+at\s+\S+\s+\(?\S+:\d+:\d+\)?')
    _STACKTRACE_JAVA = re.compile(r'\s+at\s+[\w\.$]+\([\w\.]+:\d+\)')

    def detect(self, text: str) -> ContentType:
        """Detect the primary content type of a text segment."""
        stripped = text.strip()

        # JSON: try parse or structural check
        if self._is_json(stripped):
            return ContentType.JSON

        # Stacktrace: Python or JS/Java style
        if self._STACKTRACE_PY.search(text) or (
            len(self._STACKTRACE_JS.findall(text)) >= 2 or
            len(self._STACKTRACE_JAVA.findall(text)) >= 2
        ):
            return ContentType.STACKTRACE

        # Code: keyword density check in first 200 chars
        sample = text[:200]
        keyword_hits = len(self._CODE_KEYWORDS.findall(sample))
        if keyword_hits >= 2:
            return ContentType.CODE

        # Log: timestamps + log levels
        has_level = bool(self._LOG_LEVEL.search(text))
        has_ts = bool(self._TIMESTAMP.search(text))
        if has_level and has_ts:
            return ContentType.LOG
        level_count = len(self._LOG_LEVEL.findall(text))
        if level_count >= 2:
            return ContentType.LOG

        # Markdown: headers or fenced code blocks + bullets
        has_header = bool(self._MARKDOWN_HEADER.search(text))
        has_fence = bool(self._CODE_FENCE.search(text))
        bullet_count = len(re.findall(r'^\s*[-*]\s+\S', text, re.MULTILINE))
        if has_header or has_fence or bullet_count >= 3:
            return ContentType.MARKDOWN

        return ContentType.PROSE

    def split_segments(self, text: str) -> list[tuple[str, ContentType]]:
        """Split text into typed segments for mixed content."""
        segments: list[tuple[str, ContentType]] = []

        # Find fenced code blocks
        fence_pattern = re.compile(r'(```[\w]*\n[\s\S]*?```)', re.MULTILINE)
        # Find inline JSON objects/arrays (standalone lines that look like JSON)
        pos = 0
        for match in fence_pattern.finditer(text):
            # Text before this block
            before = text[pos:match.start()]
            if before.strip():
                segments.append((before, self.detect(before)))
            # The code block itself
            block = match.group(0)
            # Strip fence markers to detect inner language
            inner = re.sub(r'^```\w*\n?', '', block)
            inner = re.sub(r'```$', '', inner)
            ct = self.detect(inner.strip()) if inner.strip() else ContentType.CODE
            # Always treat fenced blocks as code unless they're JSON
            if ct != ContentType.JSON:
                ct = ContentType.CODE
            segments.append((block, ct))
            pos = match.end()

        remainder = text[pos:]
        if remainder.strip():
            segments.append((remainder, self.detect(remainder)))

        return segments if segments else [(text, self.detect(text))]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_json(text: str) -> bool:
        if not text:
            return False
        if text[0] in ('{', '['):
            try:
                json.loads(text)
                return True
            except (json.JSONDecodeError, ValueError):
                pass
            # Partial check: starts with { or [ and has at least 2 "key": patterns
            key_pattern = re.compile(r'"[\w_]+":\s*')
            if len(key_pattern.findall(text)) >= 2:
                return True
        return False


# ---------------------------------------------------------------------------
# Specialized Compressors
# ---------------------------------------------------------------------------

_KEY_ABBREV_MAP = {
    "description": "desc",
    "parameters": "params",
    "properties": "props",
    "definitions": "defs",
    "components": "comps",
    "response": "resp",
    "integer": "int",
    "boolean": "bool",
    "string": "str",
    "object": "obj",
    "array": "arr",
}

# Note: "required" -> "req" and "request" -> "req" would collide; skip "request"


class JsonCompressor:
    """Compress JSON by removing whitespace, shortening keys, removing nulls."""

    def compress(self, json_text: str, aggressive: bool = False) -> tuple[str, int]:
        """
        Returns (compressed, chars_saved).

        Levels:
        - Always: strip whitespace (json.dumps with no indent)
        - aggressive=False: remove null values, keep structure
        - aggressive=True: also abbreviate common long keys
        """
        original_len = len(json_text)
        try:
            data = json.loads(json_text)
        except (json.JSONDecodeError, ValueError):
            # Not valid JSON — best-effort whitespace strip
            compressed = re.sub(r'\s+', ' ', json_text).strip()
            return compressed, max(0, original_len - len(compressed))

        if not aggressive:
            data = self._remove_nulls(data)

        compressed = json.dumps(data, separators=(',', ':'), ensure_ascii=False)

        if aggressive and len(compressed) > 80:
            compressed = self._abbreviate_keys(compressed)

        saved = max(0, original_len - len(compressed))
        return compressed, saved

    def _remove_nulls(self, obj):
        if isinstance(obj, dict):
            return {k: self._remove_nulls(v) for k, v in obj.items() if v is not None}
        if isinstance(obj, list):
            return [self._remove_nulls(i) for i in obj]
        return obj

    def _abbreviate_keys(self, json_str: str) -> str:
        for long_key, short_key in _KEY_ABBREV_MAP.items():
            # Replace "longkey": with "shortkey":
            json_str = re.sub(
                r'"' + re.escape(long_key) + r'"\s*:',
                f'"{short_key}":',
                json_str,
            )
        return json_str


class CodeCompressor:
    """Compress code by removing NOISE comments and docstrings, while preserving
    semantically load-bearing comments (constraints, indexing, units, edge cases).

    A naive "strip every comment" pass is unsafe: comments like
    ``# attempt is zero-indexed`` carry information a model uses to reason, even
    when the literal values are still in the code. We classify each comment and
    keep the ones that add information not obvious from the code itself.
    """

    # Python triple-quoted docstrings
    _PY_DOCSTRING_DQ = re.compile(r'"""[\s\S]*?"""', re.DOTALL)
    _PY_DOCSTRING_SQ = re.compile(r"'''[\s\S]*?'''", re.DOTALL)
    # C-style block comments
    _BLOCK_COMMENT = re.compile(r'/\*[\s\S]*?\*/', re.DOTALL)
    # Multiple blank lines → one
    _MULTI_BLANK = re.compile(r'\n{3,}')

    # Comments matching this are NOISE — safe to drop regardless of content.
    _NOISE_RE = re.compile(
        r'\b(author|copyright|licen[sc]e|all rights reserved|created (on|by)|'
        r'last (updated|modified|edited)|maintainer|version\s*[:=]?\s*\d|'
        r'@author|@licen[sc]e|@copyright)\b|\S+@\S+\.\S+',
        re.IGNORECASE,
    )
    # Comments containing these carry semantic signal — KEEP them.
    _SEMANTIC_RE = re.compile(
        r'\b(index|indexed|inclusive|exclusive|based|off.?by|assume[sd]?|'
        r'invariant|must|require[sd]?|note|warning|caution|careful|edge|'
        r'boundary|null|none|empty|negative|positive|thread|lock|race|'
        r'deadlock|immutable|mutat|unit|ms|sec|second|byte|utc|timezone|'
        r'encod|decod|zero|precision|round|overflow|nan|inf|deprecat|'
        r'thread.?safe|atomic|nullable|optional|range|min|max|bound)\b',
        re.IGNORECASE,
    )
    # A comment that is only punctuation/symbols (decorative separators).
    _DECORATIVE_RE = re.compile(r'^[\s#/*=\-_~.+]*$')

    def _keep_comment(self, text: str) -> bool:
        """Decide whether a comment body carries information worth keeping."""
        t = text.strip()
        if not t or self._DECORATIVE_RE.match(t):
            return False  # empty / decorative separator → drop
        if self._NOISE_RE.search(t):
            return False  # metadata → drop
        if self._SEMANTIC_RE.search(t):
            return True   # semantic signal → keep
        if re.search(r'\d', t):
            return True   # contains a number (likely a value/constraint) → keep
        return False      # generic prose / restatement → drop

    def compress(self, code: str, language: str = "python") -> tuple[str, int]:
        """Returns (compressed, chars_saved). Drops noise comments, keeps semantic ones."""
        original_len = len(code)
        lang = language.lower()

        if lang in ("python", "py"):
            # Docstrings: keep only if they carry semantic signal, else drop.
            def _doc_repl(m):
                return m.group(0) if self._keep_comment(m.group(0)) else ''
            code = self._PY_DOCSTRING_DQ.sub(_doc_repl, code)
            code = self._PY_DOCSTRING_SQ.sub(_doc_repl, code)
            # Full-line comments: classify, keep newline when dropping.
            def _pyline_repl(m):
                return m.group(0) if self._keep_comment(m.group(2)) else (m.group(1) and '' or '') + '\n'
            code = re.sub(r'(?m)^([ \t]*)#([^\n]*)\n', _pyline_repl, code)
            # Inline comments (after code): classify.
            def _pyinline_repl(m):
                return m.group(0) if self._keep_comment(m.group(1)) else ''
            code = re.sub(r'(?m)(?<=\S)[ \t]+#([^"\n]*)$', _pyinline_repl, code)
        elif lang in ("javascript", "js", "typescript", "ts", "go", "rust", "rs", "java", "c", "cpp", "c++"):
            def _block_repl(m):
                return m.group(0) if self._keep_comment(m.group(0)) else ''
            code = self._BLOCK_COMMENT.sub(_block_repl, code)
            def _slash_repl(m):
                return m.group(0) if self._keep_comment(m.group(1)) else ''
            code = re.sub(r'(?m)//([^\n]*)$', _slash_repl, code)
        else:
            def _block_repl(m):
                return m.group(0) if self._keep_comment(m.group(0)) else ''
            code = self._BLOCK_COMMENT.sub(_block_repl, code)
            def _slash_repl(m):
                return m.group(0) if self._keep_comment(m.group(1)) else ''
            code = re.sub(r'(?m)//([^\n]*)$', _slash_repl, code)

        # Collapse multiple blank lines
        code = self._MULTI_BLANK.sub('\n\n', code)

        # Strip trailing whitespace per line
        lines = [line.rstrip() for line in code.split('\n')]
        code = '\n'.join(lines).strip()

        saved = max(0, original_len - len(code))
        return code, saved


class LogCompressor:
    """Compress log output by deduplicating repeated lines and truncating."""

    # ANSI escape codes
    _ANSI = re.compile(r'\x1b\[[0-9;]*[mGKHF]')

    def compress(self, log_text: str, max_lines: int = 50) -> tuple[str, int]:
        """
        Returns (compressed, chars_saved).

        Operations:
        - Remove ANSI escape codes
        - Deduplicate consecutive identical lines: "line (x3)"
        - Keep first 10 + "... [truncated N lines] ..." + last 10 if too long
        """
        original_len = len(log_text)

        # Strip ANSI
        log_text = self._ANSI.sub('', log_text)

        lines = log_text.splitlines()

        # Deduplicate consecutive identical lines
        deduped: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            count = 1
            while i + count < len(lines) and lines[i + count] == line:
                count += 1
            if count > 1:
                deduped.append(f"{line} (repeated {count}x)")
            else:
                deduped.append(line)
            i += count

        # Truncate if still too long
        if len(deduped) > max_lines:
            keep = 10
            skipped = len(deduped) - keep * 2
            compressed_lines = (
                deduped[:keep]
                + [f"... [truncated {skipped} lines] ..."]
                + deduped[-keep:]
            )
        else:
            compressed_lines = deduped

        compressed = '\n'.join(compressed_lines)
        saved = max(0, original_len - len(compressed))
        return compressed, saved


class StacktraceCompressor:
    """Compress stacktraces by keeping top/bottom frames, summarizing middle."""

    # Match Python frame lines
    _PY_FRAME = re.compile(r'^\s+File ".+", line \d+', re.MULTILINE)
    # Match JS/Java frame lines
    _JS_FRAME = re.compile(r'^\s+at\s+\S+', re.MULTILINE)

    def compress(self, trace: str, keep_frames: int = 5) -> tuple[str, int]:
        """Keep the first frame (error message) + last keep_frames frames."""
        original_len = len(trace)
        lines = trace.splitlines()

        if len(lines) <= keep_frames + 2:
            return trace, 0

        # Find frame lines
        frame_indices: list[int] = []
        for i, line in enumerate(lines):
            if self._PY_FRAME.match(line) or self._JS_FRAME.match(line):
                frame_indices.append(i)

        if not frame_indices or len(frame_indices) <= keep_frames:
            return trace, 0

        # Keep: header lines (before first frame), last keep_frames frames
        first_frame_idx = frame_indices[0]
        header_lines = lines[:first_frame_idx]

        last_frames_indices = frame_indices[-keep_frames:]
        # Include the line after each frame (code snippet in Python traces)
        kept_line_set: set[int] = set()
        for idx in last_frames_indices:
            kept_line_set.add(idx)
            if idx + 1 < len(lines):
                kept_line_set.add(idx + 1)

        # How many frames are skipped
        skipped = len(frame_indices) - keep_frames
        frame_lines = [f"  ... [{skipped} frames omitted] ..."]
        for idx in sorted(kept_line_set):
            frame_lines.append(lines[idx])

        # Error summary: last non-frame line (usually the exception message)
        trailer_lines: list[str] = []
        if frame_indices:
            last_kept = max(kept_line_set)
            for i in range(last_kept + 1, len(lines)):
                if lines[i].strip():
                    trailer_lines.append(lines[i])

        result_lines = header_lines + frame_lines + trailer_lines
        compressed = '\n'.join(result_lines)
        saved = max(0, original_len - len(compressed))
        return compressed, saved
