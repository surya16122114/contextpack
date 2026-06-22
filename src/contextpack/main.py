"""ContextPack entry point: FastAPI app + Typer CLI."""

import asyncio
import logging
import sys
from typing import Optional

import typer
import uvicorn
from fastapi import FastAPI
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from contextpack.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(application: FastAPI):
    from contextpack.storage import init_db
    await init_db()
    logger.info(
        "ContextPack started — upstream: %s (%s)",
        settings.UPSTREAM_BASE_URL,
        settings.UPSTREAM_PROVIDER,
    )
    yield


app = FastAPI(
    title="ContextPack Proxy",
    version="0.1.0",
    description="Negotiated session codebook compression for LLMs",
    lifespan=lifespan,
)


from contextpack.proxy import router as proxy_router  # noqa: E402

app.include_router(proxy_router)

# ---------------------------------------------------------------------------
# Typer CLI
# ---------------------------------------------------------------------------

app_cli = typer.Typer(
    name="contextpack",
    help="ContextPack — LLM Token Compression Proxy",
    add_completion=False,
)

console = Console()


@app_cli.command()
def serve(
    port: int = typer.Option(settings.PROXY_PORT, "--port", "-p", help="Port to listen on"),
    host: str = typer.Option(settings.PROXY_HOST, "--host", "-H", help="Host to bind"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload (development)"),
):
    """Start the ContextPack proxy server."""
    console.print(
        Panel.fit(
            f"[bold cyan]ContextPack[/bold cyan] v0.1.0\n"
            f"Listening on [bold]{host}:{port}[/bold]\n"
            f"Upstream: [bold]{settings.UPSTREAM_BASE_URL}[/bold] ([italic]{settings.UPSTREAM_PROVIDER}[/italic])\n"
            f"Dashboard: [link]http://localhost:{port}/dashboard[/link]",
            title="Starting",
            border_style="cyan",
        )
    )
    uvicorn.run(
        "contextpack.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=settings.LOG_LEVEL.lower(),
    )


@app_cli.command()
def stats(
    session_id: Optional[str] = typer.Argument(None, help="Session ID (omit for global stats)"),
    host: str = typer.Option("http://localhost:8000", "--host", help="Proxy base URL"),
):
    """Show compression statistics in a rich table."""
    import httpx

    async def _fetch():
        async with httpx.AsyncClient(timeout=10.0) as client:
            if session_id:
                resp = await client.get(f"{host}/v1/analytics/{session_id}")
            else:
                resp = await client.get(f"{host}/v1/analytics")
            resp.raise_for_status()
            return resp.json()

    try:
        data = asyncio.run(_fetch())
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    if session_id:
        _print_session_stats(data)
    else:
        _print_global_stats(data)


@app_cli.command()
def codebook(
    session_id: str = typer.Argument(..., help="Session ID"),
    host: str = typer.Option("http://localhost:8000", "--host", help="Proxy base URL"),
):
    """Show active codebook entries for a session."""
    import httpx

    async def _fetch():
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{host}/v1/codebook/{session_id}")
            resp.raise_for_status()
            return resp.json()

    try:
        data = asyncio.run(_fetch())
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    entries = data.get("entries", [])
    confirmed = data.get("confirmed_count", 0)
    pending = data.get("pending_count", 0)

    console.print(
        Panel.fit(
            f"Session: [bold]{session_id}[/bold]\n"
            f"Confirmed: [green]{confirmed}[/green]  Pending: [yellow]{pending}[/yellow]",
            title="Codebook",
            border_style="blue",
        )
    )

    if not entries:
        console.print("[dim]No codebook entries yet.[/dim]")
        return

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold blue")
    table.add_column("Symbol", style="cyan", no_wrap=True)
    table.add_column("Content (preview)", max_width=50)
    table.add_column("Tokens", justify="right")
    table.add_column("Savings/use", justify="right")
    table.add_column("Uses", justify="right")
    table.add_column("Confirmed", justify="center")

    for e in entries:
        preview = e["content"][:47] + "..." if len(e["content"]) > 50 else e["content"]
        preview = preview.replace("\n", "↵")
        confirmed_mark = "[green]✓[/green]" if e["confirmed_by_llm"] else "[yellow]…[/yellow]"
        table.add_row(
            e["symbol"],
            preview,
            str(e["token_count"]),
            str(e["net_savings_per_use"]),
            str(e["use_count"]),
            confirmed_mark,
        )

    console.print(table)


@app_cli.command(name="mcp-install")
def mcp_install(
    client: str = typer.Option(
        "all", help="Which client: claude-desktop, cursor, claude-code, or all"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be written without writing"
    ),
):
    """Auto-configure ContextPack as an MCP server in Claude Desktop / Cursor / Claude Code."""
    import json
    import shutil
    from pathlib import Path

    server_command = sys.executable
    server_args = ["-m", "contextpack.mcp_server"]
    server_entry = {"command": server_command, "args": server_args}

    valid = {"claude-desktop", "cursor", "claude-code", "all"}
    if client not in valid:
        console.print(
            f"[red]Error:[/red] unknown client '{client}'. "
            f"Choose one of: {', '.join(sorted(valid))}."
        )
        raise typer.Exit(1)

    targets = (
        ["claude-desktop", "cursor", "claude-code"] if client == "all" else [client]
    )

    def _claude_desktop_config_path() -> Optional[Path]:
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        if sys.platform.startswith("win"):
            import os
            appdata = os.environ.get("APPDATA")
            base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
            return base / "Claude" / "claude_desktop_config.json"
        # Linux / other
        return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"

    def _install_file_client(label: str, config_path: Path) -> None:
        """Add/update the contextpack entry in a JSON-based MCP client config."""
        config: dict = {}
        if config_path.exists() and config_path.stat().st_size > 0:
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    raise ValueError("top-level JSON is not an object")
            except (json.JSONDecodeError, ValueError) as exc:
                console.print(
                    f"[yellow]Warning:[/yellow] {label} config at "
                    f"[dim]{config_path}[/dim] is not valid JSON ({exc}); "
                    "skipping to avoid clobbering it."
                )
                return

        servers = config.get("mcpServers")
        if not isinstance(servers, dict):
            servers = {}
        servers["contextpack"] = dict(server_entry)
        config["mcpServers"] = servers

        if dry_run:
            console.print(
                Panel(
                    json.dumps(config, indent=2),
                    title=f"[bold]{label}[/bold] (dry-run) — would write to {config_path}",
                    border_style="yellow",
                )
            )
            return

        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            console.print(f"[red]Error writing {label} config:[/red] {exc}")
            return

        console.print(f"[green]✓[/green] {label}: configured at [dim]{config_path}[/dim]")

    def _install_claude_code() -> None:
        claude_bin = shutil.which("claude")
        manual_cmd = (
            f"claude mcp add contextpack -- {server_command} "
            + " ".join(server_args)
        )
        if dry_run:
            if claude_bin:
                console.print(
                    Panel(
                        manual_cmd,
                        title="[bold]Claude Code[/bold] (dry-run) — would run",
                        border_style="yellow",
                    )
                )
            else:
                console.print(
                    "[yellow]Claude Code:[/yellow] `claude` CLI not found on PATH. "
                    f"Run this once it is installed:\n    [dim]{manual_cmd}[/dim]"
                )
            return

        if not claude_bin:
            console.print(
                "[yellow]Claude Code:[/yellow] `claude` CLI not found on PATH. "
                f"Run this manually:\n    [dim]{manual_cmd}[/dim]"
            )
            return

        import subprocess

        try:
            result = subprocess.run(
                [claude_bin, "mcp", "add", "contextpack", "--", server_command, *server_args],
                capture_output=True,
                text=True,
            )
        except OSError as exc:
            console.print(f"[red]Error invoking claude CLI:[/red] {exc}")
            return

        if result.returncode == 0:
            console.print("[green]✓[/green] Claude Code: registered via `claude mcp add`")
        else:
            detail = (result.stderr or result.stdout or "").strip()
            console.print(
                f"[yellow]Claude Code:[/yellow] `claude mcp add` failed "
                f"({detail or 'unknown error'}). Run manually:\n    [dim]{manual_cmd}[/dim]"
            )

    console.print(
        Panel.fit(
            f"MCP server command:\n[dim]{server_command} {' '.join(server_args)}[/dim]",
            title="ContextPack MCP install",
            border_style="cyan",
        )
    )

    for target in targets:
        if target == "claude-desktop":
            path = _claude_desktop_config_path()
            if path is None:
                console.print("[yellow]Claude Desktop:[/yellow] unsupported platform.")
            else:
                _install_file_client("Claude Desktop", path)
        elif target == "cursor":
            _install_file_client("Cursor", Path.home() / ".cursor" / "mcp.json")
        elif target == "claude-code":
            _install_claude_code()

    if not dry_run:
        console.print(
            "\n[bold]Done.[/bold] Restart the client(s) to load the ContextPack MCP server."
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _print_global_stats(data: dict) -> None:
    table = Table(title="ContextPack Global Statistics", box=box.ROUNDED)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    pct = 0.0
    processed = data.get("total_tokens_processed", 0)
    saved = data.get("total_tokens_saved", 0)
    if processed > 0:
        pct = saved / processed * 100

    table.add_row("Total Sessions", str(data.get("total_sessions", 0)))
    table.add_row("Total Tokens Processed", f"{processed:,}")
    table.add_row("Total Tokens Saved", f"[green]{saved:,}[/green]")
    table.add_row("Savings %", f"[green]{pct:.1f}%[/green]")
    table.add_row("Compression Ratio", f"{data.get('overall_compression_ratio', 1.0):.3f}x")
    table.add_row("Codebook Entries", str(data.get("total_codebook_entries", 0)))
    console.print(table)


def _print_session_stats(data: dict) -> None:
    table = Table(title=f"Session: {data.get('session_id', 'N/A')}", box=box.ROUNDED)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    processed = data.get("total_input_tokens", 0)
    saved = data.get("tokens_saved", 0)
    pct = saved / processed * 100 if processed > 0 else 0.0

    table.add_row("Total Turns", str(data.get("total_turns", 0)))
    table.add_row("Input Tokens", f"{processed:,}")
    table.add_row("Compressed Tokens", f"{data.get('compressed_input_tokens', 0):,}")
    table.add_row("Tokens Saved", f"[green]{saved:,}[/green]")
    table.add_row("Savings %", f"[green]{pct:.1f}%[/green]")
    table.add_row("Compression Ratio", f"{data.get('compression_ratio', 1.0):.3f}x")
    table.add_row("Codebook Size", str(data.get("codebook_size", 0)))
    table.add_row("Negotiations", str(data.get("negotiation_count", 0)))
    table.add_row("Created", str(data.get("created_at", "")))
    console.print(table)


if __name__ == "__main__":
    app_cli()
