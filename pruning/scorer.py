"""Query-aware relevance scorer (cross-encoder). Used by the top-k baseline now and the pruner (US2.2).

A cross-encoder reads (question, text) together and outputs a relevance score.
Runs on the GPU when available (SCORER_DEVICE=cpu to force the CPU).
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

DEFAULT_SCORER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderScorer:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or os.getenv("SCORER_MODEL", DEFAULT_SCORER)
        device = device or os.getenv("SCORER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(self.model_name, device=device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict([(query, t) for t in texts], batch_size=32, show_progress_bar=False)
        return [float(s) for s in scores]
