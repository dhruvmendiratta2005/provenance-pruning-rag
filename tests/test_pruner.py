"""Functional tests for Epic E2: provenance registry (US2.1) and pruner (US2.2, US2.3)."""
import asyncio
from pathlib import Path

import pytest

from agent.baseline import answer_question
from agent.mcp_client import MultiServerClient
from agent.prompts import format_context
from benchmark.build import build, load_fixture
from experiments.metrics import count_tokens
from mcp_servers.common import read_jsonl
from provenance.registry import ProvenanceRegistry
from pruning.provenance_pruner import prune
from tests.test_agent import FakeLLM, OverlapScorer

FIXTURE = Path(__file__).parent / "fixtures" / "hotpot_sample.json"


def P(server, pid, title, sents):
    return {"server": server, "passage_id": pid, "title": title, "resource": f"{server}://{pid}",
            "sentences": [{"evidence_id": f"{server}:{pid}:s{i}", "idx": i, "text": t} for i, t in enumerate(sents)]}


PASSAGES = [
    P("docs", "p0000000001", "Christopher Nolan", ["Christopher Nolan is a British-American filmmaker.",
                                                  "His films have grossed billions worldwide.",
                                                  "He studied English literature at University College London."]),
    P("web", "p0000000002", "Inception", ["Inception is a 2010 film directed by Christopher Nolan.",
                                         "It stars Leonardo DiCaprio."]),
    P("sql", "p0000000003", "Ashok Leyland", ["Ashok Leyland is an Indian automobile manufacturer.",
                                             "It is headquartered in Chennai."]),
]
Q = "Which university did the director of Inception study at?"


def test_budget_is_never_exceeded():
    for budget in (20, 40, 80, 400):
        r = prune(PASSAGES, [Q], OverlapScorer(), token_budget=budget)
        assert r.tokens_used <= budget
        text, _ = format_context(r.passages)
        assert count_tokens(text) <= budget + 2 * len(r.passages)   # newlines between blocks only


def test_kept_sentences_are_verbatim_with_original_ids():
    reg = ProvenanceRegistry()
    reg.add_passages(PASSAGES, hop=1, query=Q)
    r = prune(PASSAGES, [Q], OverlapScorer(), token_budget=60, registry=reg)
    originals = {s["evidence_id"]: s["text"] for p in PASSAGES for s in p["sentences"]}
    for p in r.passages:
        for s in p["sentences"]:
            assert s["text"] == originals[s["evidence_id"]]
            assert reg.verify(s["evidence_id"], s["text"])


def test_registry_keeps_dropped_evidence():
    reg = ProvenanceRegistry()
    reg.add_passages(PASSAGES, hop=1, query=Q)
    r = prune(PASSAGES, [Q], OverlapScorer(), token_budget=40, registry=reg)
    assert set(reg.ids("kept")) == set(r.kept_ids)
    assert len(reg.ids("dropped")) == len(reg) - len(r.kept_ids) > 0
    dropped = reg.ids("dropped")[0]
    assert reg.resolve(dropped)                       # dropped evidence is still recoverable


def test_sentence_level_selection_can_skip_irrelevant_sentences_in_a_passage():
    r = prune(PASSAGES, [Q], OverlapScorer(), token_budget=400, anchor_first_sentence=False)
    full = prune(PASSAGES, [Q], OverlapScorer(), token_budget=10_000, anchor_first_sentence=False)
    assert len(r.kept_ids) <= len(full.kept_ids)
    small = prune(PASSAGES, [Q], OverlapScorer(), token_budget=45, anchor_first_sentence=False)
    nolan = [p for p in small.passages if p["title"] == "Christopher Nolan"]
    if nolan:   # a passage can be partly kept
        assert len(nolan[0]["sentences"]) < 3


def test_anchor_keeps_first_sentence_and_original_order():
    q = "Which university did he study English literature at"
    r = prune(PASSAGES, [q], OverlapScorer(), token_budget=60, anchor_first_sentence=True)
    nolan = next(p for p in r.passages if p["title"] == "Christopher Nolan")
    ids = [s["evidence_id"] for s in nolan["sentences"]]
    assert "docs:p0000000001:s2" in ids and "docs:p0000000001:s0" in ids   # anchor added
    assert ids == sorted(ids, key=lambda e: int(e.rsplit("s", 1)[1]))      # original sentence order
    assert r.anchors_added >= 1


class WordScorer:
    """Word overlap ignoring punctuation and case (deterministic stand-in for the cross-encoder)."""
    def score(self, query, texts):
        import re
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", t.lower()))) for t in texts]


def test_hop_aware_scoring_uses_follow_up_query():
    target = "sql:p0000000003:s1"            # "It is headquartered in Chennai." - only the follow-up matches it
    only_q = prune(PASSAGES, ["Inception director"], WordScorer(), token_budget=60, anchor_first_sentence=False)
    both = prune(PASSAGES, ["Inception director", "Ashok Leyland headquartered Chennai"], WordScorer(),
                 token_budget=60, anchor_first_sentence=False)
    assert both.scores[target] > only_q.scores[target]          # score = max over question + follow-up
    ranked = sorted(both.scores, key=both.scores.get, reverse=True)
    assert ranked[0] == target                                  # now the top-ranked sentence
    assert target in both.kept_ids


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench_pruner")
    build(load_fixture(FIXTURE), out, n=10, seed=42, skip_index=True)
    return out


def test_agent_with_pruner_end_to_end(bench):
    gold = next(g for g in read_jsonl(bench / "gold.jsonl") if g["qid"] == "fx1")

    async def go():
        async with MultiServerClient(servers=["sql", "web"], env={"BENCH_DIR": str(bench)}, log_dir=None) as c:
            return await answer_question(c, FakeLLM(gold), gold, method="provenance_pruner", k_per_server=3,
                                         hops=2, scorer=OverlapScorer(), token_budget=25)
    r = asyncio.run(go())
    assert r.error is None, r.error
    assert r.context_tokens <= 25 + 5
    assert r.sentences_retrieved >= 2
    assert r.sentences_in_context < r.sentences_retrieved
    assert r.registry_size == r.sentences_retrieved
    assert r.provenance_verified is True
