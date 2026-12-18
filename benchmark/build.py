"""Build the multi-server benchmark (US1.2 + US1.3).

Takes HotpotQA (distractor setting), samples N questions, and spreads every paragraph
across the three servers (docs / sql / web). The supporting paragraphs of one question
are placed on DIFFERENT servers wherever possible, so answering needs more than one server.
Writes per-server stores, the gold provenance file and statistics.

Usage (from the project folder):
    uv run python -m benchmark.build --n 200 --seed 42
    uv run python -m benchmark.build --fixture tests/fixtures/hotpot_sample.json --skip-index   # offline test
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from collections import Counter
from pathlib import Path

from provenance.ids import SERVERS, evidence_id, passage_id

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def load_hotpotqa(split: str = "validation"):
    from datasets import load_dataset

    last = None
    for repo in ("hotpotqa/hotpot_qa", "hotpot_qa"):
        try:
            return load_dataset(repo, "distractor", split=split)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"Could not load HotpotQA from the Hugging Face Hub: {last}")


def load_fixture(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def distribute(examples, n: int, seed: int):
    """Assign every paragraph to one server and build gold rows."""
    rng = random.Random(seed)
    chosen = sorted(rng.sample(range(len(examples)), min(n, len(examples))))
    passages: dict[str, dict] = {}
    assign: dict[str, str] = {}
    gold, skipped = [], 0

    for i in chosen:
        ex = examples[i]
        paras = []
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            sents = [s.strip() for s in sents]          # keep every sentence so indices stay aligned
            pid = passage_id(title, sents)
            passages.setdefault(pid, {"pid": pid, "title": title, "sentences": sents})
            paras.append((title, pid))
        title2pid = {t: p for t, p in paras}

        # Supporting paragraphs go to distinct servers where possible.
        gold_pids = [title2pid[t] for t in dict.fromkeys(ex["supporting_facts"]["title"]) if t in title2pid]
        used = {assign[p] for p in gold_pids if p in assign}
        free = [s for s in SERVERS if s not in used]
        rng.shuffle(free)
        for p in gold_pids:
            if p not in assign:
                assign[p] = free.pop() if free else rng.choice(SERVERS)
        for _, p in paras:                               # distractors: random server
            if p not in assign:
                assign[p] = rng.choice(SERVERS)

        ev = []
        for t, sid in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]):
            p = title2pid.get(t)
            if p is None or sid >= len(passages[p]["sentences"]):
                skipped += 1
                continue
            ev.append(evidence_id(assign[p], p, sid))
        ev = list(dict.fromkeys(ev))
        gold.append({
            "qid": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex.get("type"),
            "level": ex.get("level"),
            "gold_evidence": ev,
            "gold_servers": sorted({e.split(":")[0] for e in ev}),
            "candidate_passages": [p for _, p in paras],
        })
    return passages, assign, gold, skipped


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def web_url(title: str) -> str:
    return "https://web.mock/wiki/" + title.replace(" ", "_")


def write_sql(path: Path, passages: list[dict]) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE passages(pid TEXT PRIMARY KEY, title TEXT NOT NULL);"
        "CREATE TABLE sentences(pid TEXT NOT NULL, idx INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY(pid, idx));"
        "CREATE INDEX idx_title ON passages(title COLLATE NOCASE);"
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
    )
    try:
        con.execute("CREATE VIRTUAL TABLE sentences_fts USING fts5(text, title, pid UNINDEXED, idx UNINDEXED)")
        fts = True
    except sqlite3.OperationalError:
        fts = False
    for p in passages:
        con.execute("INSERT INTO passages VALUES (?, ?)", (p["pid"], p["title"]))
        for i, s in enumerate(p["sentences"]):
            con.execute("INSERT INTO sentences VALUES (?, ?, ?)", (p["pid"], i, s))
            if fts:
                con.execute("INSERT INTO sentences_fts VALUES (?, ?, ?, ?)", (s, p["title"], p["pid"], i))
    con.execute("INSERT INTO meta VALUES ('fts5', ?)", ("1" if fts else "0",))
    con.commit()
    con.close()
    return fts


def build(examples, out_dir: Path, n: int, seed: int, skip_index: bool = False, source: str = "") -> dict:
    passages, assign, gold, skipped = distribute(examples, n, seed)
    by_server = {s: [p for pid, p in passages.items() if assign[pid] == s] for s in SERVERS}

    _write_jsonl(out_dir / "docs" / "passages.jsonl", by_server["docs"])
    _write_jsonl(out_dir / "web" / "pages.jsonl",
                 [{**p, "url": web_url(p["title"])} for p in by_server["web"]])
    fts = write_sql(out_dir / "sql" / "facts.sqlite", by_server["sql"])
    _write_jsonl(out_dir / "gold.jsonl", gold)

    span = Counter(len(g["gold_servers"]) for g in gold)
    stats = {
        "source": source,
        "seed": seed,
        "questions": len(gold),
        "passages_total": len(passages),
        "passages_per_server": {s: len(v) for s, v in by_server.items()},
        "questions_by_number_of_gold_servers": {str(k): v for k, v in sorted(span.items())},
        "share_needing_2plus_servers": round(sum(v for k, v in span.items() if k >= 2) / max(len(gold), 1), 3),
        "skipped_supporting_facts": skipped,
        "sql_fts5": fts,
        "docs_index_built": False,
    }
    if not skip_index:
        from benchmark.index_docs import build_index
        build_index(out_dir / "docs")
        stats["docs_index_built"] = True
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="number of questions to sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--out", default=os.getenv("BENCH_DIR", "data/benchmark"))
    ap.add_argument("--fixture", help="build from a local JSON file instead of downloading HotpotQA")
    ap.add_argument("--skip-index", action="store_true", help="do not build the dense index for the docs server")
    a = ap.parse_args()

    if a.fixture:
        examples, source = load_fixture(a.fixture), f"fixture:{a.fixture}"
    else:
        examples, source = load_hotpotqa(a.split), f"hotpotqa/distractor/{a.split}"
    stats = build(examples, Path(a.out), a.n, a.seed, a.skip_index, source)
    print(json.dumps(stats, indent=2))

    from benchmark.validate import validate
    errors = validate(Path(a.out))
    print("Gold provenance check:", "all gold evidence IDs resolve" if not errors else f"{len(errors)} errors")
    for e in errors[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
