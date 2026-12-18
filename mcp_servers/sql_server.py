"""MCP server 2: structured facts in a SQLite database (US1.1).

Tables: passages(pid, title), sentences(pid, idx, text), full-text index sentences_fts (FTS5).
Run standalone:  uv run python -m mcp_servers.sql_server
"""
from __future__ import annotations

import sqlite3
from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from mcp_servers.common import BM25, BENCH_DIR, clamp_k, envelope, format_passage, tokenize

SERVER = "sql"
app = MCPServer("sql-server", log_level="WARNING", instructions="Relational database of entity facts. Use search_facts for "
                "keyword search and lookup_entity for an exact entity name.")


def _con() -> sqlite3.Connection:
    con = sqlite3.connect(BENCH_DIR / "sql" / "facts.sqlite")
    con.row_factory = sqlite3.Row
    return con


def _passage(con, pid: str) -> dict | None:
    row = con.execute("SELECT pid, title FROM passages WHERE pid = ?", (pid,)).fetchone()
    if not row:
        return None
    sents = [r["text"] for r in con.execute("SELECT text FROM sentences WHERE pid = ? ORDER BY idx", (pid,))]
    return {"pid": row["pid"], "title": row["title"], "sentences": sents}


def _resource(pid: str) -> str:
    return f"sql://facts/{pid}"


@lru_cache(maxsize=1)
def _fallback_index():
    """Used only if this SQLite build has no FTS5: BM25 over sentence rows."""
    con = _con()
    rows = [(r["pid"], f"{r['title']} {r['text']}") for r in con.execute(
        "SELECT s.pid, p.title, s.text FROM sentences s JOIN passages p USING(pid)")]
    con.close()
    return [r[0] for r in rows], BM25([r[1] for r in rows])


@app.tool()
def search_facts(query: str, k: int = 5) -> dict:
    """Keyword search over fact sentences. Returns the k best-matching entities with all their facts."""
    k = clamp_k(k)
    con = _con()
    try:
        fts = con.execute("SELECT value FROM meta WHERE key='fts5'").fetchone()["value"] == "1"
        best: dict[str, float] = {}
        terms = tokenize(query)
        if fts and terms:
            match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
            for r in con.execute("SELECT pid, bm25(sentences_fts) AS s FROM sentences_fts "
                                 "WHERE sentences_fts MATCH ? ORDER BY s LIMIT ?", (match, k * 10)):
                best[r["pid"]] = max(best.get(r["pid"], float("-inf")), -r["s"])
        elif terms:
            pids, bm = _fallback_index()
            for i, s in bm.top(query, k * 10):
                best[pids[i]] = max(best.get(pids[i], float("-inf")), s)
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]
        results = [format_passage(SERVER, _passage(con, pid), _resource(pid), s) for pid, s in ranked]
    finally:
        con.close()
    return envelope(SERVER, "search_facts", query, results)


@app.tool()
def lookup_entity(name: str) -> dict:
    """Look up an entity by name (exact match first, then partial match). Returns up to 5 entities."""
    con = _con()
    try:
        rows = con.execute("SELECT pid FROM passages WHERE title = ? COLLATE NOCASE", (name,)).fetchall()
        if not rows:
            rows = con.execute("SELECT pid FROM passages WHERE title LIKE ? LIMIT 5", (f"%{name}%",)).fetchall()
        results = [format_passage(SERVER, _passage(con, r["pid"]), _resource(r["pid"]), 1.0) for r in rows[:5]]
    finally:
        con.close()
    return envelope(SERVER, "lookup_entity", name, results)


if __name__ == "__main__":
    app.run()
