"""Config-driven experiment runner (US5.1, US1.4).

Usage:
    uv run python -m experiments.run experiments/configs/sprint1_full_context.yaml
    uv run python -m experiments.run experiments/configs/sprint1_top_k.yaml --n 5     # quick check

Writes:
    results/raw/<name>/predictions.jsonl   one line per question (git-ignored)
    results/<name>_summary.json            averaged metrics (committed)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from agent.baseline import answer_question
from agent.llm import LLMClient
from agent.mcp_client import MultiServerClient
from experiments.metrics import evidence_recall, exact_match, f1_score, set_prf
from mcp_servers.common import BENCH_DIR, read_jsonl


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("name", Path(path).stem)
    return cfg


def score_row(row: dict) -> dict:
    gold = row["gold_evidence"]
    cp, cr, cf = set_prf(row["cited_ids"], gold)
    return {
        "em": exact_match(row["pred_answer"], row["gold_answer"]),
        "f1": f1_score(row["pred_answer"], row["gold_answer"]),
        "evidence_recall_retrieved": evidence_recall(row["retrieved_ids"], gold),
        "evidence_recall_context": evidence_recall(row["context_ids"], gold),
        "citation_precision": cp,
        "citation_recall": cr,
        "citation_f1": cf,
    }


def summarise(rows: list[dict], cfg: dict, wall_s: float, emissions: dict | None) -> dict:
    ok = [r for r in rows if not r.get("error")]
    mean = lambda key, src=ok: round(sum(x[key] for x in src) / len(src), 4) if src else None  # noqa: E731
    scores = [score_row(r) for r in ok]
    summary = {
        "name": cfg["name"],
        "method": cfg["method"],
        "llm": cfg.get("llm_model_used"),
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "config": {k: cfg.get(k) for k in ("k_per_server", "hops", "top_k", "token_budget",
                                           "anchor_first_sentence", "seed")},
    }
    for key in ("em", "f1", "evidence_recall_retrieved", "evidence_recall_context",
                "citation_precision", "citation_recall", "citation_f1"):
        summary[key] = mean(key, scores)
    for key in ("context_tokens", "llm_input_tokens", "llm_output_tokens", "n_passages_retrieved",
                "n_passages_in_context", "sentences_retrieved", "sentences_in_context", "anchors_added",
                "llm_calls", "retrieval_s", "selection_s", "llm_s", "total_s"):
        summary["avg_" + key] = mean(key)
    summary["provenance_verified_rate"] = mean("provenance_verified") if ok else None
    summary["wall_clock_s"] = round(wall_s, 1)
    summary["emissions"] = emissions
    return summary


async def run(cfg: dict) -> dict:
    random.seed(cfg.get("seed", 42))
    gold = read_jsonl(BENCH_DIR / "gold.jsonl")[: cfg.get("num_questions", 100)]
    out_raw = Path("results/raw") / cfg["name"]
    out_raw.mkdir(parents=True, exist_ok=True)

    llm = LLMClient()
    cfg["llm_model_used"] = llm.model
    scorer = None
    if cfg["method"] in ("top_k", "provenance_pruner"):
        from pruning.scorer import CrossEncoderScorer
        scorer = CrossEncoderScorer()

    tracker = None
    if cfg.get("track_emissions"):
        try:
            from codecarbon import EmissionsTracker
            tracker = EmissionsTracker(project_name=cfg["name"], output_dir=str(out_raw), log_level="error")
            tracker.start()
        except Exception as e:  # noqa: BLE001
            print(f"CodeCarbon not started: {e}")

    rows, t0 = [], time.perf_counter()
    async with MultiServerClient() as client:
        # Warm-up: the docs server loads its embedding model on the first query; do it before timing starts.
        await client.search_all("warm up", k=1)
        with open(out_raw / "predictions.jsonl", "w", encoding="utf-8") as f:
            for g in tqdm(gold, desc=cfg["name"]):
                r = await answer_question(client, llm, g, method=cfg["method"],
                                          k_per_server=cfg.get("k_per_server", 4), hops=cfg.get("hops", 2),
                                          top_k=cfg.get("top_k") or 3, scorer=scorer,
                                          token_budget=cfg.get("token_budget") or 384,
                                          anchor=cfg.get("anchor_first_sentence", True))
                row = r.to_dict()
                if not row["error"]:
                    row["scores"] = score_row(row)
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    wall = time.perf_counter() - t0

    emissions = None
    if tracker is not None:
        kg = tracker.stop()
        data = getattr(tracker, "final_emissions_data", None)
        emissions = {"co2_kg": kg, "energy_kwh": getattr(data, "energy_consumed", None),
                     "note": "local machine only (LLM API calls not included)"}

    summary = summarise(rows, cfg, wall, emissions)
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"{cfg['name']}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, help="override number of questions (quick runs)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.n:
        cfg["num_questions"] = a.n
        cfg["name"] += f"_n{a.n}"
    summary = asyncio.run(run(cfg))
    print(json.dumps(summary, indent=2))
    if summary["errors"]:
        print(f"\n{summary['errors']} question(s) failed - see the 'error' field in results/raw/{cfg['name']}/predictions.jsonl")


if __name__ == "__main__":
    main()
