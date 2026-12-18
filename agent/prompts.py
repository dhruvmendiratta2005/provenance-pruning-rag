"""Prompt templates and answer parsing for the QA agent.

The LLM sees short numbered citation handles ([1], [2], ...) instead of full evidence IDs.
Each handle maps to exactly one evidence ID (server:passage:sentence), so provenance is kept
in code while the prompt stays short and small models cite reliably.
"""
from __future__ import annotations

import re

SYSTEM = ("You answer questions using ONLY the evidence provided. Every evidence sentence starts with a "
          "number in square brackets. Be concise.")

ANSWER_TEMPLATE = """Evidence:
{context}

Question: {question}

Instructions:
- {answer_type}
- Then list the numbers of the evidence sentences that contain the facts you used.

Use exactly this format:
Answer: <short answer>
Evidence: <number>, <number>"""

YES_NO = "This is a yes/no question: answer only \"yes\" or \"no\"."
SPAN = ("This is NOT a yes/no question: answer with a short phrase copied from the evidence "
        "(a name, place, date, number or title).")

FOLLOW_UP_TEMPLATE = """Question: {question}

Evidence found so far:
{context}

What should be searched next to answer the question? Reply with ONE short search query and nothing else."""

EVIDENCE_ID_RE = re.compile(r"(?:docs|sql|web):p[0-9a-f]{10}:s\d+")
SHORT_ID_RE = re.compile(r"\bp[0-9a-f]{10}:s\d+")
_YES_NO_START = re.compile(r"^(are|is|was|were|do|does|did|can|could|has|have|had|will|would|should)\b", re.I)


def is_yes_no(question: str) -> bool:
    return bool(_YES_NO_START.match(question.strip()))


def answer_instruction(question: str) -> str:
    return YES_NO if is_yes_no(question) else SPAN


def format_context(passages: list[dict]) -> tuple[str, dict[str, str]]:
    """Render passages with numbered handles. Returns (text, {handle: evidence_id})."""
    handles: dict[str, str] = {}
    blocks = []
    for p in passages:
        lines = [f"## {p['title']} (source: {p['server']})"]
        for s in p["sentences"]:
            h = str(len(handles) + 1)
            handles[h] = s["evidence_id"]
            lines.append(f"[{h}] {s['text']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), handles


def parse_answer(text: str, handles: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """Extract the short answer and the cited evidence IDs from the model output.

    Accepts numbered handles (mapped back through `handles`), full evidence IDs, and IDs
    missing their server prefix (resolved against the IDs that were in the context).
    """
    handles = handles or {}
    m = re.search(r"answer\s*:\s*(.+)", text, flags=re.IGNORECASE)
    answer = m.group(1).strip() if m else next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    answer = EVIDENCE_ID_RE.sub("", answer)
    answer = re.sub(r"\[\d+\]", "", answer).strip(" []().,;*\"'")

    cited: list[str] = []
    ev = re.search(r"evidence\s*:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    ev_text = ev.group(1) if ev else ""
    cited += EVIDENCE_ID_RE.findall(text)
    by_short = {v.split(":", 1)[1]: v for v in handles.values()}
    cited += [by_short[s] for s in SHORT_ID_RE.findall(ev_text) if s in by_short]
    cited += [handles[n] for n in re.findall(r"\d+", EVIDENCE_ID_RE.sub("", SHORT_ID_RE.sub("", ev_text)))
              if n in handles]
    return answer, list(dict.fromkeys(cited))


def parse_query(text: str) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"^(search\s*query|query)\s*:\s*", "", line, flags=re.IGNORECASE)
    return line.strip(" \"'")
