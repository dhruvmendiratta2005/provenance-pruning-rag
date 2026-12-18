"""Demo for US1.1: start all three MCP servers, list their tools, and ask each one a question.

Usage: uv run python -m scripts.try_servers            (first question in the gold file)
       uv run python -m scripts.try_servers --q 5      (question number 5)
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

from agent.mcp_client import MultiServerClient
from mcp_servers.common import read_jsonl


async def main(qn: int, k: int) -> None:
    bench = Path(os.getenv("BENCH_DIR", "data/benchmark"))
    g = read_jsonl(bench / "gold.jsonl")[qn]
    gold = set(g["gold_evidence"])
    print(f"Question : {g['question']}\nAnswer   : {g['answer']}\nGold     : {', '.join(gold)}\n")
    async with MultiServerClient() as client:
        for server, tools in (await client.list_tools()).items():
            print(f"[{server}] tools: {', '.join(tools)}")
        print()
        found = set()
        for server, res in (await client.search_all(g["question"], k=k)).items():
            print(f"=== {server.upper()} server - {res['tool']} ({len(res['results'])} results)")
            for r in res["results"]:
                print(f"  {r['title']}  [{r['resource']}]  score={r['score']}")
                for s in r["sentences"]:
                    mark = "  <-- GOLD" if s["evidence_id"] in gold else ""
                    found |= {s["evidence_id"]} & gold
                    print(f"     {s['evidence_id']}: {s['text'][:90]}{mark}")
        print(f"\nGold evidence retrieved: {len(found)}/{len(gold)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    asyncio.run(main(a.q, a.k))
