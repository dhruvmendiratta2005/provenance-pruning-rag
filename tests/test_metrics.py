"""Functional tests for the evaluation metrics and answer parsing (US1.4)."""
from agent.prompts import format_context, is_yes_no, parse_answer, parse_query
from experiments.metrics import evidence_recall, exact_match, f1_score, normalize_answer, set_prf


def test_normalisation_matches_hotpotqa():
    assert normalize_answer("The  University-College London!") == "universitycollege london"


def test_em_and_f1():
    assert exact_match("University College London", "university college london") == 1.0
    assert f1_score("University College London", "College London") > 0.7
    assert f1_score("yes", "no") == 0.0
    assert f1_score("no", "no") == 1.0


def test_set_prf_and_evidence_recall():
    assert set_prf(["a", "b"], ["a", "c"]) == (0.5, 0.5, 0.5)
    assert evidence_recall(["a", "x"], ["a", "c"]) == 0.5


HANDLES = {"1": "docs:p15c158fbc6:s2", "2": "sql:p4be5e7f9ff:s2", "3": "web:pb9790f6ae7:s0"}


def test_parse_answer_maps_handles_to_evidence_ids():
    ans, ids = parse_answer("Answer: Rome\nEvidence: 2, 1", HANDLES)
    assert ans == "Rome"
    assert ids == ["sql:p4be5e7f9ff:s2", "docs:p15c158fbc6:s2"]


def test_parse_answer_tolerates_messy_output():
    ans, ids = parse_answer("**Answer:** Pretoria [3]\nEvidence: [3], [9]", HANDLES)
    assert ans == "Pretoria" and ids == ["web:pb9790f6ae7:s0"]            # [9] does not exist: ignored
    _, ids = parse_answer("Answer: Rome\nEvidence: p4be5e7f9ff:s2", HANDLES)  # server prefix missing
    assert ids == ["sql:p4be5e7f9ff:s2"]
    assert parse_query('Search query: "Elon Musk birthplace"\nextra') == "Elon Musk birthplace"


def test_format_context_gives_one_handle_per_sentence():
    ps = [{"title": "T", "server": "sql", "sentences": [{"evidence_id": "sql:p0000000001:s0", "text": "a"},
                                                         {"evidence_id": "sql:p0000000001:s1", "text": "b"}]}]
    text, handles = format_context(ps)
    assert "[1] a" in text and "[2] b" in text and "sql:p" not in text
    assert handles == {"1": "sql:p0000000001:s0", "2": "sql:p0000000001:s1"}


def test_yes_no_detection():
    assert is_yes_no("Are Tata Motors and Mahindra both in Mumbai?")
    assert not is_yes_no("In what city did the Prince of tenors star in a film?")
