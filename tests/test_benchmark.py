"""Functional tests for US1.2 and US1.3 (benchmark construction and gold provenance)."""
import json
from pathlib import Path

import pytest

from benchmark.build import build, load_fixture
from benchmark.validate import load_server_sentences, validate
from provenance.ids import parse_evidence_id, passage_id

FIXTURE = Path(__file__).parent / "fixtures" / "hotpot_sample.json"


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    build(load_fixture(FIXTURE), out, n=10, seed=42, skip_index=True, source="fixture")
    return out


def test_every_gold_id_resolves(bench):
    assert validate(bench) == []


def test_gold_text_matches_original_sentence(bench):
    store = load_server_sentences(bench)
    examples = {e["id"]: e for e in load_fixture(FIXTURE)}
    for line in (bench / "gold.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        ex = examples[g["qid"]]
        originals = {s.strip() for t, ss in zip(ex["context"]["title"], ex["context"]["sentences"]) for s in ss}
        for eid in g["gold_evidence"]:
            server, pid, idx = parse_evidence_id(eid)
            assert store[server][pid][idx] in originals


def test_each_passage_on_exactly_one_server(bench):
    store = load_server_sentences(bench)
    seen = [pid for s in store.values() for pid in s]
    assert len(seen) == len(set(seen))


def test_two_gold_paragraph_questions_span_two_servers(bench):
    for line in (bench / "gold.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if len({parse_evidence_id(e)[1] for e in g["gold_evidence"]}) >= 2:
            assert len(g["gold_servers"]) >= 2, g["qid"]


def test_build_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build(load_fixture(FIXTURE), a, n=10, seed=7, skip_index=True)
    build(load_fixture(FIXTURE), b, n=10, seed=7, skip_index=True)
    assert (a / "gold.jsonl").read_text() == (b / "gold.jsonl").read_text()


def test_passage_id_is_stable():
    assert passage_id("X", ["a", "b"]) == passage_id("X", [" a", "b "])
    assert passage_id("X", ["a", "b"]) != passage_id("X", ["a", "c"])
