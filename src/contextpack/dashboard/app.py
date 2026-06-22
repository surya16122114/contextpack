"""HTML dashboard for ContextPack, served at /dashboard.

The HTML lives in ``static/index.html`` alongside this module so it ships inside
the installed package (not just the source repo).
"""

from pathlib import Path
from typing import Optional

_HTML_FILE = Path(__file__).parent / "static" / "index.html"


async def render_dashboard(session_id: Optional[str] = None) -> str:
    return _HTML_FILE.read_text(encoding="utf-8")
