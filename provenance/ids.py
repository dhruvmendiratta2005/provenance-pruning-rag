"""Stable identifiers for passages and evidence sentences (US2.1).

passage_id   : deterministic hash of title + sentences, identical on every run and machine.
evidence_id  : "<server>:<passage_id>:s<sentence index>", e.g. "sql:p3f9a0c12de:s1".
An evidence ID always resolves back to exactly one original sentence on one server.
"""
from __future__ import annotations

import hashlib

SERVERS = ("docs", "sql", "web")


def passage_id(title: str, sentences: list[str]) -> str:
    raw = title.strip() + "\n" + "\n".join(s.strip() for s in sentences)
    return "p" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def evidence_id(server: str, pid: str, idx: int) -> str:
    if server not in SERVERS:
        raise ValueError(f"unknown server {server!r}")
    return f"{server}:{pid}:s{idx}"


def parse_evidence_id(eid: str) -> tuple[str, str, int]:
    server, pid, s = eid.split(":")
    if server not in SERVERS or not s.startswith("s"):
        raise ValueError(f"malformed evidence id {eid!r}")
    return server, pid, int(s[1:])


def content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]
