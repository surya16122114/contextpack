"""
ContextPack MCP Server — exposes compression tools via Model Context Protocol.

Lets MCP clients (Claude Desktop, Cursor, Claude Code) use ContextPack's
compression directly as tools.

Run with:
    python -m contextpack.mcp_server

Or configure in Claude Desktop / Cursor MCP settings:
    {
      "mcpServers": {
        "contextpack": {
          "command": "python",
          "args": ["-m", "contextpack.mcp_server"]
        }
      }
    }
"""

import asyncio
import json
import logging

logger = logging.getLogger(__name__)

# Tools to expose:
# 1. compress_text(text, content_type) -> {compressed, original_tokens, compressed_tokens, saved}
#    Uses ContentRouter + specialized compressors
# 2. compress_messages(messages_json) -> compressed messages + stats
#    Full pipeline compression
# 3. analyze_tokens(text) -> token count + content type detection + suggested strategy
# 4. get_stats() -> global compression statistics from the DB

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


def build_server():
    """Build the MCP server with ContextPack tools."""
    if not MCP_AVAILABLE:
        raise RuntimeError(
            "MCP package not installed. Run: pip install mcp"
        )

    from contextpack.router import ContentRouter, JsonCompressor, CodeCompressor, LogCompressor, StacktraceCompressor, ProseCompressor, ContentType
    from contextpack.extractor import PatternExtractor

    server = Server("contextpack")
    router = ContentRouter()
    extractor = PatternExtractor()

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="compress_text",
                description="Compress text using ContextPack's content-aware compression. Detects content type (JSON, code, log, prose) and applies the optimal compressor. Returns compressed text and token savings.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "The text to compress"},
                        "aggressive": {"type": "boolean", "description": "Use aggressive compression (default false)", "default": False}
                    },
                    "required": ["text"]
                }
            ),
            Tool(
                name="analyze_tokens",
                description="Analyze text: count tokens, detect content type, and suggest the best compression strategy.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "The text to analyze"}
                    },
                    "required": ["text"]
                }
            ),
            Tool(
                name="get_stats",
                description="Get global ContextPack compression statistics (total tokens saved, sessions, codebook entries).",
                inputSchema={"type": "object", "properties": {}}
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        if name == "compress_text":
            text = arguments["text"]
            aggressive = arguments.get("aggressive", False)
            # Route to right compressor
            segments = router.split_segments(text)
            compressed_parts = []
            total_orig = extractor.count_tokens(text)
            for seg_text, seg_type in segments:
                compressed_parts.append(_compress_segment(seg_text, seg_type, aggressive))
            compressed = "".join(compressed_parts)
            total_comp = extractor.count_tokens(compressed)
            result = {
                "compressed": compressed,
                "original_tokens": total_orig,
                "compressed_tokens": total_comp,
                "tokens_saved": total_orig - total_comp,
                "compression_ratio": round(total_orig / max(total_comp, 1), 3)
            }
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "analyze_tokens":
            text = arguments["text"]
            ctype = router.detect(text)
            tokens = extractor.count_tokens(text)
            strategy = _suggest_strategy(tokens, ctype.value)
            result = {
                "token_count": tokens,
                "content_type": ctype.value,
                "suggested_strategy": strategy,
                "char_count": len(text),
            }
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "get_stats":
            from contextpack import storage
            from contextpack.analytics import AnalyticsEngine
            await storage.init_db()
            analytics = AnalyticsEngine()
            stats = await analytics.get_global_stats()
            result = {
                "total_sessions": stats.total_sessions,
                "total_tokens_processed": stats.total_tokens_processed,
                "total_tokens_saved": stats.total_tokens_saved,
                "overall_compression_ratio": stats.overall_compression_ratio,
                "total_codebook_entries": stats.total_codebook_entries,
            }
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        return [TextContent(type="text", text=f"Unknown tool: {name}")]

    return server


def _compress_segment(text, seg_type, aggressive):
    """Compress a single segment based on its type."""
    from contextpack.router import JsonCompressor, CodeCompressor, LogCompressor, StacktraceCompressor, ProseCompressor, ContentType
    try:
        if seg_type == ContentType.JSON:
            return JsonCompressor().compress(text, aggressive=aggressive)[0]
        elif seg_type == ContentType.CODE:
            return CodeCompressor().compress(text)[0]
        elif seg_type == ContentType.LOG:
            return LogCompressor().compress(text)[0]
        elif seg_type == ContentType.STACKTRACE:
            return StacktraceCompressor().compress(text)[0]
        elif seg_type == ContentType.PROSE:
            return ProseCompressor().compress(text)[0]
    except Exception:
        pass
    return text


def _suggest_strategy(tokens, content_type):
    if tokens < 20:
        return "keep (too small to compress)"
    if content_type in ("json", "code", "log", "stacktrace"):
        return f"compress ({content_type}-aware) or lazy-ref if >100 tokens"
    if tokens > 300:
        return "summarize (long prose)"
    return "compress (light prose)"


async def _run() -> None:
    server = build_server()
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read_stream, write_stream):
        from mcp.server.models import InitializationOptions
        from mcp.server import NotificationOptions
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="contextpack",
                server_version="0.1.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


def main() -> None:
    """Console-script entry point for the ContextPack MCP server."""
    if not MCP_AVAILABLE:
        print("MCP package not installed. Install with: pip install mcp")
        print("ContextPack MCP server requires the 'mcp' package.")
        return
    asyncio.run(_run())


if __name__ == "__main__":
    main()
