"""Helpers shared by the three MCP servers: data location, result format, BM25."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from provenance.ids import evidence_id

load_dotenv()  # settings from .env (never overrides variables already set)

BENCH_DIR = Path(os.getenv("BENCH_DIR", "data/benchmark"))
MAX_K = 20

_STOP = set("a an the of in on at to for from by with and or is are was were be been it its this that "
            "which who whom what when where how did does do as".split())


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in _STOP]


def clamp_k(k: int) -> int:
    return max(1, min(int(k), MAX_K))


def format_passage(server: str, passage: dict, resource: str, score: float) -> dict:
    """One retrieved passage. Every sentence carries its own evidence_id (US1.1)."""
    pid = passage["pid"]
    return {
        "passage_id": pid,
        "title": passage["title"],
        "resource": resource,
        "score": round(float(score), 4),
        "sentences": [
            {"evidence_id": evidence_id(server, pid, i), "idx": i, "text": s}
            for i, s in enumerate(passage["sentences"])
        ],
    }


def envelope(server: str, tool: str, query: str, results: list[dict]) -> dict:
    return {"server": server, "tool": tool, "query": query, "results": results}


class BM25:
    """Minimal Okapi BM25 over a list of documents."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / (self.avg or 1)))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        sc = self.scores(query)
        ranked = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
        return [(i, sc[i]) for i in ranked[:k] if sc[i] > 0]
