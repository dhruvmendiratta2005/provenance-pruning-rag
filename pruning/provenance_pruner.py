"""Provenance-preserving context pruner (US2.2 + US2.3) - the core method of the project.

Differences from passage-level top-k:
  * Sentence-level: selects individual sentences from any passage, so a needed sentence inside an
    otherwise irrelevant passage can survive.
  * Hop-aware scoring: each sentence is scored against the question AND every follow-up query;
    its score is the maximum (bridge evidence often matches the follow-up query best).
  * Anchoring: when a later sentence of a passage is kept, the passage's first sentence (which
    usually names the entity) is also kept if the budget allows, so pronouns stay resolvable.
  * Token budget: greedy selection by score until the budget is used, counting the exact rendered
    lines (handle + text) and one header per passage.
  * Extractive and traceable: kept sentences are copied verbatim with their original evidence IDs;
    every retrieved sentence (kept or dropped) is recorded in the provenance registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from experiments.metrics import count_tokens
from provenance.registry import ProvenanceRegistry


@dataclass
class PruneResult:
    passages: list[dict]                      # same shape as retrieved passages, only kept sentences
    kept_ids: list[str]
    scores: dict[str, float]
    tokens_used: int
    budget: int
    anchors_added: int = 0
    stats: dict = field(default_factory=dict)


def _header(p: dict) -> str:
    return f"## {p['title']} (source: {p['server']})"


def _line(text: str) -> str:
    return f"[00] {text}"                      # handle placeholder: same token cost as a real "[nn]"


def prune(passages: list[dict], queries: list[str], scorer, token_budget: int = 384,
          anchor_first_sentence: bool = True, registry: ProvenanceRegistry | None = None) -> PruneResult:
    queries = [q for q in dict.fromkeys(queries) if q]
    # 1. Flatten to sentences, remembering their passage.
    sents = []                                 # (passage index, sentence dict)
    for pi, p in enumerate(passages):
        for s in p["sentences"]:
            if s["text"].strip():
                sents.append((pi, s))
    if not sents:
        return PruneResult([], [], {}, 0, token_budget)

    # 2. Hop-aware scoring: max over the question and the follow-up queries.
    texts = [f"{passages[pi]['title']}: {s['text']}" for pi, s in sents]
    best = [float("-inf")] * len(sents)
    for q in queries:
        for i, sc in enumerate(scorer.score(q, texts)):
            best[i] = max(best[i], sc)
    scores = {s["evidence_id"]: best[i] for i, (_, s) in enumerate(sents)}

    # 3. Greedy selection under the token budget.
    by_id = {s["evidence_id"]: (pi, s) for pi, s in sents}
    first_of = {pi: p["sentences"][0]["evidence_id"] for pi, p in enumerate(passages) if p["sentences"]}
    kept: set[str] = set()
    opened: set[int] = set()
    used, anchors = 0, 0

    def cost(pi: int, s: dict) -> int:
        return count_tokens(_line(s["text"])) + (0 if pi in opened else count_tokens(_header(passages[pi])))

    def take(pi: int, s: dict) -> None:
        nonlocal used
        used += cost(pi, s)
        opened.add(pi)
        kept.add(s["evidence_id"])

    for i in sorted(range(len(sents)), key=lambda i: best[i], reverse=True):
        pi, s = sents[i]
        if s["evidence_id"] in kept:
            continue
        c = cost(pi, s)
        if used + c > token_budget:
            continue                           # try smaller sentences further down the ranking
        take(pi, s)
        if anchor_first_sentence:
            a_id = first_of.get(pi)
            if a_id and a_id not in kept and a_id in by_id:
                api, a = by_id[a_id]
                if used + cost(api, a) <= token_budget:
                    take(api, a)
                    anchors += 1

    # 4. Rebuild passages: passages ordered by their best kept score, sentences in original order.
    out = []
    for pi, p in enumerate(passages):
        ks = [s for s in p["sentences"] if s["evidence_id"] in kept]
        if ks:
            out.append((max(scores[s["evidence_id"]] for s in ks), {**p, "sentences": ks}))
    out.sort(key=lambda x: x[0], reverse=True)
    pruned = [p for _, p in out]

    if registry is not None:
        registry.mark(kept, scores)
    kept_ids = [s["evidence_id"] for p in pruned for s in p["sentences"]]
    return PruneResult(pruned, kept_ids, scores, used, token_budget, anchors,
                       stats={"sentences_retrieved": len(sents), "sentences_kept": len(kept_ids),
                              "passages_kept": len(pruned), "queries": len(queries)})
