"""Evaluation metrics.

Answer EM / F1 follow the official HotpotQA evaluation script (normalisation, yes/no handling).
Evidence and citation metrics compare evidence IDs with the gold provenance file.
"""
from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pt), same / len(gt)
    return 2 * precision * recall / (precision + recall)


def set_prf(predicted: list[str], gold: list[str]) -> tuple[float, float, float]:
    """Precision, recall, F1 of two ID sets."""
    ps, gs = set(predicted), set(gold)
    if not ps or not gs:
        return 0.0, (1.0 if not gs else 0.0), 0.0
    tp = len(ps & gs)
    prec, rec = tp / len(ps), tp / len(gs)
    return prec, rec, (2 * prec * rec / (prec + rec) if tp else 0.0)


def evidence_recall(context_ids: list[str], gold: list[str]) -> float:
    """Share of gold evidence sentences that made it into the LLM's context."""
    if not gold:
        return 1.0
    return len(set(context_ids) & set(gold)) / len(gold)


_ENC = None


def count_tokens(text: str) -> int:
    """Token count with the cl100k tokenizer (model-independent reference); falls back to a word estimate."""
    global _ENC
    if _ENC is None:
        try:
            import tiktoken
            _ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001  (e.g. no internet to fetch the tokenizer file)
            _ENC = False
    if _ENC:
        return len(_ENC.encode(text))
    return int(len(text.split()) * 1.3)
