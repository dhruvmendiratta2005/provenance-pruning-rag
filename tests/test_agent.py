"""Functional tests for the baseline agent (US1.4), with a fake LLM so no model is needed."""
import asyncio
from pathlib import Path

import pytest

from agent.baseline import answer_question, select_top_k
from agent.llm import LLMResponse
from agent.mcp_client import MultiServerClient
from benchmark.build import build, load_fixture
from mcp_servers.common import read_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "hotpot_sample.json"


class FakeLLM:
    """Answers with the gold answer and cites handles 1 and 2."""
    model = "fake"

    def __init__(self, gold):
        self.gold = gold

    def complete(self, prompt, system=None, max_tokens=64, **_):
        if prompt.startswith("Question:"):          # follow-up query prompt
            return LLMResponse("Search query: founder birthplace", 50, 5, 0.01)
        assert "[1]" in prompt and ":p" not in prompt            # handles, not raw evidence IDs
        return LLMResponse(f"Answer: {self.gold['answer']}\nEvidence: 1, 2", 300, 20, 0.02)


class OverlapScorer:
    """Stand-in for the cross-encoder: word overlap with the question."""
    def score(self, query, texts):
        q = set(query.lower().split())
        return [len(q & set(t.lower().split())) for t in texts]


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench_agent")
    build(load_fixture(FIXTURE), out, n=10, seed=42, skip_index=True)
    return out


@pytest.mark.parametrize("method", ["full_context", "top_k"])
def test_agent_answers_and_logs_metrics(bench, method):
    gold = next(g for g in read_jsonl(bench / "gold.jsonl") if g["qid"] == "fx3")

    async def go():
        async with MultiServerClient(servers=["sql", "web"], env={"BENCH_DIR": str(bench)}) as c:
            return await answer_question(c, FakeLLM(gold), gold, method=method, k_per_server=3,
                                         hops=2, top_k=2, scorer=OverlapScorer())
    r = asyncio.run(go())
    assert r.error is None, r.error
    assert r.pred_answer == "Pretoria"
    assert r.llm_calls == 2 and r.follow_up_query == "founder birthplace"
    assert r.context_tokens > 0 and r.n_passages_in_context > 0
    assert set(r.context_ids) <= set(r.retrieved_ids)
    assert len(r.cited_ids) == 2
    assert all(c in r.context_ids for c in r.cited_ids)          # handles map back to shown evidence IDs
    if method == "top_k":
        assert r.n_passages_in_context <= 2


def test_top_k_keeps_highest_scoring_passages():
    ps = [{"title": t, "sentences": [{"text": t, "evidence_id": f"web:p000000000{i}:s0"}]}
          for i, t in enumerate(["cats", "elon musk pretoria", "dogs", "musk"])]
    kept = select_top_k(ps, "where was elon musk born pretoria", OverlapScorer(), top_k=2)
    assert [p["title"] for p in kept] == ["elon musk pretoria", "musk"]
