"""Provenance registry (US2.1).

Every sentence the agent retrieves - kept OR dropped by the pruner - is stored as an EvidenceRecord
with a stable ID, its exact original text, a content hash and where it came from. The LLM only ever
sees a small subset, but every citation can be resolved and verified here, and dropped evidence
can be recovered later (Epic E4).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from provenance.ids import content_hash, parse_evidence_id


@dataclass
class EvidenceRecord:
    evidence_id: str          # server:passage:sentence  (stable across runs and machines)
    server: str
    passage_id: str
    title: str
    resource: str             # docs://..., sql://..., or the web URL
    idx: int                  # sentence position in the original passage
    text: str                 # exact original sentence
    content_hash: str
    hop: int                  # retrieval hop that first returned it
    query: str                # search query that returned it
    status: str = "retrieved" # retrieved -> kept | dropped
    score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class ProvenanceRegistry:
    def __init__(self) -> None:
        self._records: dict[str, EvidenceRecord] = {}

    def add_passages(self, passages: list[dict], hop: int, query: str) -> None:
        for p in passages:
            for s in p["sentences"]:
                eid = s["evidence_id"]
                if eid in self._records:
                    continue                              # first retrieval wins
                server, pid, idx = parse_evidence_id(eid)
                self._records[eid] = EvidenceRecord(
                    evidence_id=eid, server=server, passage_id=pid, title=p["title"],
                    resource=p.get("resource", ""), idx=idx, text=s["text"],
                    content_hash=content_hash(s["text"]), hop=hop, query=query)

    def __contains__(self, eid: str) -> bool:
        return eid in self._records

    def __len__(self) -> int:
        return len(self._records)

    def get(self, eid: str) -> EvidenceRecord:
        return self._records[eid]

    def resolve(self, eid: str) -> str:
        """Original text of an evidence ID."""
        return self._records[eid].text

    def verify(self, eid: str, text: str) -> bool:
        """True if `text` is exactly the recorded original sentence."""
        return eid in self._records and content_hash(text) == self._records[eid].content_hash

    def mark(self, kept_ids: set[str], scores: dict[str, float] | None = None) -> None:
        for eid, r in self._records.items():
            r.status = "kept" if eid in kept_ids else "dropped"
            if scores and eid in scores:
                r.score = scores[eid]

    def ids(self, status: str | None = None) -> list[str]:
        return [e for e, r in self._records.items() if status is None or r.status == status]

    def records(self) -> list[EvidenceRecord]:
        return list(self._records.values())
