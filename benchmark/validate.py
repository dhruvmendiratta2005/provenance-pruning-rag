"""Check that every gold evidence ID resolves to a stored sentence on its server (US1.3).

Usage: uv run python -m benchmark.validate
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

from mcp_servers.common import read_jsonl
from provenance.ids import parse_evidence_id


def load_server_sentences(bench: Path) -> dict[str, dict[str, list[str]]]:
    store = {"docs": {}, "web": {}, "sql": {}}
    for p in read_jsonl(bench / "docs" / "passages.jsonl"):
        store["docs"][p["pid"]] = p["sentences"]
    for p in read_jsonl(bench / "web" / "pages.jsonl"):
        store["web"][p["pid"]] = p["sentences"]
    con = sqlite3.connect(bench / "sql" / "facts.sqlite")
    for pid, idx, text in con.execute("SELECT pid, idx, text FROM sentences ORDER BY pid, idx"):
        store["sql"].setdefault(pid, []).append(text)
    con.close()
    return store


def validate(bench: Path) -> list[str]:
    store = load_server_sentences(bench)
    errors = []
    for g in read_jsonl(bench / "gold.jsonl"):
        if not g["gold_evidence"]:
            errors.append(f"{g['qid']}: no gold evidence")
        for eid in g["gold_evidence"]:
            server, pid, idx = parse_evidence_id(eid)
            sents = store[server].get(pid)
            if sents is None or idx >= len(sents):
                errors.append(f"{g['qid']}: {eid} does not resolve")
    return errors


if __name__ == "__main__":
    bench = Path(os.getenv("BENCH_DIR", "data/benchmark"))
    errs = validate(bench)
    print(json.dumps({"errors": len(errs)}, indent=2))
    for e in errs[:20]:
        print(e)
    sys.exit(1 if errs else 0)
