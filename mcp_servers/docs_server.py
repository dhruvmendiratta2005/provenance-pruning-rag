"""MCP server 1: document store with dense semantic search (US1.1).

Run standalone:  uv run python -m mcp_servers.docs_server
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# The model is already downloaded by benchmark.build: load it from the local cache (faster, no network).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# MCP servers stand in for independent external services, so they do not share our GPU:
# query embedding runs on the CPU (a few ms per query); the GPU stays free for the pruner and verifier.
SERVER_EMBED_DEVICE = os.getenv("SERVER_EMBED_DEVICE", "cpu")

from mcp.server.mcpserver import MCPServer  # noqa: E402

from mcp_servers.common import BENCH_DIR, clamp_k, envelope, format_passage, read_jsonl  # noqa: E402

SERVER = "docs"
app = MCPServer("docs-server", log_level="WARNING", instructions="Encyclopedia-style document store. Use search_documents for "
                "semantic search; every sentence in a result has an evidence_id to cite.")
_state: dict = {}


def _load() -> dict:
    """Load passages, FAISS index and embedding model once, on first use."""
    if not _state:
        import faiss

        from benchmark.index_docs import load_embedder

        d = BENCH_DIR / "docs"
        meta = json.loads((d / "index_meta.json").read_text(encoding="utf-8"))
        _state["by_pid"] = {p["pid"]: p for p in read_jsonl(d / "passages.jsonl")}
        _state["ids"] = meta["ids"]
        _state["index"] = faiss.read_index(str(d / "index.faiss"))
        _state["model"] = load_embedder(meta["model"], device=SERVER_EMBED_DEVICE)
    return _state


def _resource(pid: str) -> str:
    return f"docs://passages/{pid}"


@app.tool()
def search_documents(query: str, k: int = 5) -> dict:
    """Semantic search over the document store. Returns the k most relevant passages."""
    s = _load()
    from benchmark.index_docs import encode

    q = encode(s["model"], [query])
    scores, idxs = s["index"].search(q, clamp_k(k))
    results = []
    for score, i in zip(scores[0], idxs[0]):
        if i >= 0:
            pid = s["ids"][i]
            results.append(format_passage(SERVER, s["by_pid"][pid], _resource(pid), score))
    return envelope(SERVER, "search_documents", query, results)


@app.tool()
def get_passage(passage_id: str) -> dict:
    """Return one passage by its passage_id."""
    p = _load()["by_pid"].get(passage_id)
    return envelope(SERVER, "get_passage", passage_id,
                    [format_passage(SERVER, p, _resource(passage_id), 1.0)] if p else [])


if __name__ == "__main__":
    app.run()
