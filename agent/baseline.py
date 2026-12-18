"""Baseline agentic RAG over the three MCP servers (US1.4).

Each question:
  1. Hop 1 - search all three servers with the question.
  2. Hop 2 (optional) - the LLM proposes a follow-up search query from the evidence so far,
     and all servers are searched again (iterative retrieval, as in IRCoT).
  3. Context selection - the part the methods differ in:
       full_context : every retrieved passage (no pruning)
       top_k        : the k passages ranked highest by the cross-encoder
       provenance_pruner : our method - sentence-level, hop-aware, token-budgeted, traceable (US2.2-2.3)
  4. The LLM answers and cites evidence IDs.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from agent.llm import LLMClient
from agent.prompts import (ANSWER_TEMPLATE, FOLLOW_UP_TEMPLATE, SYSTEM, answer_instruction, format_context,
                           parse_answer, parse_query)
from experiments.metrics import count_tokens
from provenance.registry import ProvenanceRegistry
from pruning.provenance_pruner import prune

METHODS = ("full_context", "top_k", "provenance_pruner")


@dataclass
class QAResult:
    qid: str
    question: str
    gold_answer: str
    gold_evidence: list[str]
    method: str
    pred_answer: str = ""
    cited_ids: list[str] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    n_passages_retrieved: int = 0
    n_passages_in_context: int = 0
    context_tokens: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_calls: int = 0
    retrieval_s: float = 0.0
    selection_s: float = 0.0
    llm_s: float = 0.0
    total_s: float = 0.0
    follow_up_query: str | None = None
    token_budget: int | None = None
    sentences_retrieved: int = 0
    sentences_in_context: int = 0
    anchors_added: int = 0
    registry_size: int = 0
    provenance_verified: bool | None = None   # every kept and cited sentence matches its recorded original
    raw_output: str = ""
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(passages: list[dict], results: dict[str, dict]) -> list[dict]:
    """Add search results to the passage list, round-robin by rank across servers, without duplicates."""
    seen = {(p["server"], p["passage_id"]) for p in passages}
    per_server = [[{**r, "server": srv} for r in res["results"]] for srv, res in results.items()]
    for rank in range(max((len(x) for x in per_server), default=0)):
        for lst in per_server:
            if rank < len(lst):
                p = lst[rank]
                key = (p["server"], p["passage_id"])
                if key not in seen:
                    seen.add(key)
                    passages.append(p)
    return passages


def _ids(passages: list[dict]) -> list[str]:
    return [s["evidence_id"] for p in passages for s in p["sentences"]]


def select_full_context(passages: list[dict], **_) -> list[dict]:
    return passages


def select_top_k(passages: list[dict], question: str, scorer, top_k: int = 3, **_) -> list[dict]:
    texts = [f"{p['title']}: {' '.join(s['text'] for s in p['sentences'])}" for p in passages]
    scores = scorer.score(question, texts)
    ranked = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [passages[i] for i in sorted(ranked)]          # keep original order for the prompt


def select_provenance_pruner(passages: list[dict], question: str, scorer, token_budget: int = 384,
                             follow_up: str | None = None, anchor: bool = True, registry=None, **_) -> list[dict]:
    return prune(passages, [question, follow_up], scorer, token_budget=token_budget,
                 anchor_first_sentence=anchor, registry=registry)


SELECTORS = {"full_context": select_full_context, "top_k": select_top_k,
             "provenance_pruner": select_provenance_pruner}


async def answer_question(client, llm: LLMClient, gold: dict, method: str = "full_context",
                          k_per_server: int = 4, hops: int = 2, top_k: int = 3, scorer=None,
                          token_budget: int = 384, anchor: bool = True, max_tokens: int = 64) -> QAResult:
    if method not in SELECTORS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    r = QAResult(qid=gold["qid"], question=gold["question"], gold_answer=gold["answer"],
                 gold_evidence=gold["gold_evidence"], method=method)
    registry = ProvenanceRegistry()
    t0 = time.perf_counter()
    try:
        # Hop 1
        t = time.perf_counter()
        passages = _merge([], await client.search_all(gold["question"], k=k_per_server))
        r.retrieval_s += time.perf_counter() - t
        registry.add_passages(passages, hop=1, query=gold["question"])

        # Hop 2: LLM-generated follow-up query
        if hops >= 2:
            fu = llm.complete(FOLLOW_UP_TEMPLATE.format(question=gold["question"], context=format_context(passages)[0]),
                              system=SYSTEM, max_tokens=32)
            r.llm_calls += 1
            r.llm_input_tokens += fu.input_tokens
            r.llm_output_tokens += fu.output_tokens
            r.llm_s += fu.latency_s
            r.follow_up_query = parse_query(fu.text) or gold["question"]
            t = time.perf_counter()
            passages = _merge(passages, await client.search_all(r.follow_up_query, k=k_per_server))
            r.retrieval_s += time.perf_counter() - t
            registry.add_passages(passages, hop=2, query=r.follow_up_query)

        r.retrieved_ids = _ids(passages)
        r.n_passages_retrieved = len(passages)
        r.sentences_retrieved = len(r.retrieved_ids)
        r.registry_size = len(registry)

        # Context selection (the step our method changes)
        t = time.perf_counter()
        selected = SELECTORS[method](passages, question=gold["question"], scorer=scorer, top_k=top_k,
                                     token_budget=token_budget, follow_up=r.follow_up_query, anchor=anchor,
                                     registry=registry)
        if method == "provenance_pruner":
            r.token_budget = token_budget
            r.anchors_added = selected.anchors_added
            selected = selected.passages
        else:
            registry.mark(set(_ids(selected)))
        r.selection_s = time.perf_counter() - t
        context, handles = format_context(selected)
        r.context_ids = _ids(selected)
        r.n_passages_in_context = len(selected)
        r.sentences_in_context = len(r.context_ids)
        r.context_tokens = count_tokens(context)

        # Answer
        out = llm.complete(ANSWER_TEMPLATE.format(context=context, question=gold["question"],
                                                  answer_type=answer_instruction(gold["question"])),
                           system=SYSTEM, max_tokens=max_tokens)
        r.llm_calls += 1
        r.llm_input_tokens += out.input_tokens
        r.llm_output_tokens += out.output_tokens
        r.llm_s += out.latency_s
        r.raw_output = out.text
        r.pred_answer, r.cited_ids = parse_answer(out.text, handles)
        shown = {s["evidence_id"]: s["text"] for p in selected for s in p["sentences"]}
        r.provenance_verified = all(registry.verify(e, shown[e]) for e in r.context_ids) and \
            all(e in shown for e in r.cited_ids)
    except Exception as e:  # noqa: BLE001  - record and continue with the next question
        r.error = f"{type(e).__name__}: {e}"
    r.total_s = time.perf_counter() - t0
    return r
