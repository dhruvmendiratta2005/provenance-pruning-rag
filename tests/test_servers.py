"""Functional tests for US1.1: three MCP servers reachable from one client, results carry evidence IDs."""
import asyncio
from pathlib import Path

import pytest

from agent.mcp_client import MultiServerClient
from benchmark.build import build, load_fixture
from benchmark.validate import load_server_sentences
from provenance.ids import parse_evidence_id

FIXTURE = Path(__file__).parent / "fixtures" / "hotpot_sample.json"


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench_srv")
    try:
        import faiss, sentence_transformers  # noqa: F401
        skip_index = False
    except ImportError:
        skip_index = True
    build(load_fixture(FIXTURE), out, n=10, seed=42, skip_index=skip_index)
    return out, not skip_index


def run(coro):
    return asyncio.run(coro)


def _check_results(res, server, store):
    assert res["server"] == server
    for r in res["results"]:
        assert r["resource"]
        for s in r["sentences"]:
            srv, pid, idx = parse_evidence_id(s["evidence_id"])
            assert srv == server
            assert store[server][pid][idx] == s["text"]   # ID resolves to the exact original sentence


def test_sql_and_web_servers(bench):
    out, _ = bench
    store = load_server_sentences(out)

    async def go():
        async with MultiServerClient(servers=["sql", "web"], env={"BENCH_DIR": str(out)}) as c:
            tools = await c.list_tools()
            assert {"search_facts", "lookup_entity"} <= set(tools["sql"])
            assert {"web_search", "fetch_page"} <= set(tools["web"])
            for server, res in (await c.search_all("Christopher Nolan film director", k=3)).items():
                _check_results(res, server, store)
            assert (await c.call("web", "fetch_page", {"url": "https://web.mock/wiki/Nope"}))["results"] == []
    run(go())


def test_all_three_servers_in_one_session(bench):
    out, has_index = bench
    if not has_index:
        pytest.skip("docs index needs sentence-transformers + faiss")
    store = load_server_sentences(out)

    async def go():
        async with MultiServerClient(env={"BENCH_DIR": str(out)}) as c:
            assert set(c.sessions) == {"docs", "sql", "web"}
            for server, res in (await c.search_all("Who founded SpaceX?", k=2)).items():
                _check_results(res, server, store)
    run(go())
