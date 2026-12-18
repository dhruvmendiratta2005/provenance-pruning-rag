"""Collect results/*_summary.json into one comparison table (results/comparison.md).

Usage: uv run python -m scripts.compare
"""
import json
from pathlib import Path

COLS = [("method", "Method"), ("questions", "Qs"), ("em", "EM"), ("f1", "F1"),
        ("evidence_recall_context", "Gold evidence in context"), ("citation_f1", "Citation F1"),
        ("avg_context_tokens", "Context tokens"), ("avg_llm_input_tokens", "LLM input tokens"),
        ("avg_total_s", "Latency (s)")]


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) and v < 10 else f"{v:,.0f}" if isinstance(v, float) else str(v))


rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path("results").glob("*_summary.json"))]
lines = ["| Run | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
for r in rows:
    lines.append(f"| {r['name']} | " + " | ".join(fmt(r.get(k)) for k, _ in COLS) + " |")
table = "\n".join(lines)
Path("results/comparison.md").write_text(table + "\n", encoding="utf-8")
print(table)
