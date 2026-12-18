"""MCP server 3: mock web search over wiki-style pages (US1.1).

Run standalone:  uv run python -m mcp_servers.web_server
"""
from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from mcp_servers.common import BM25, BENCH_DIR, clamp_k, envelope, format_passage, read_jsonl

SERVER = "web"
app = MCPServer("web-server", log_level="WARNING", instructions="Mock web search engine. Use web_search to find pages and "
                "fetch_page to read one page by URL.")


@lru_cache(maxsize=1)
def _pages():
    pages = read_jsonl(BENCH_DIR / "web" / "pages.jsonl")
    bm = BM25([f"{p['title']} {p['title']} {' '.join(p['sentences'])}" for p in pages])
    return pages, {p["url"]: p for p in pages}, bm


@app.tool()
def web_search(query: str, k: int = 5) -> dict:
    """Search the web pages. Returns the k best-matching pages with their full text."""
    pages, _, bm = _pages()
    results = [format_passage(SERVER, pages[i], pages[i]["url"], s) for i, s in bm.top(query, clamp_k(k))]
    return envelope(SERVER, "web_search", query, results)


@app.tool()
def fetch_page(url: str) -> dict:
    """Fetch one page by its URL."""
    _, by_url, _ = _pages()
    p = by_url.get(url)
    return envelope(SERVER, "fetch_page", url, [format_passage(SERVER, p, url, 1.0)] if p else [])


if __name__ == "__main__":
    app.run()
