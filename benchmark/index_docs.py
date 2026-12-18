"""Dense FAISS index for the docs server (passage embeddings, cosine similarity).

The embedding model runs on the GPU when it works and falls back to the CPU on any CUDA error.
Force a device with EMBED_DEVICE=cpu or EMBED_DEVICE=cuda in .env.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp_servers.common import read_jsonl


def passage_text(p: dict) -> str:
    return f"{p['title']}: {' '.join(p['sentences'])}"


def load_embedder(model_name: str, device: str | None = None):
    """device: explicit choice; otherwise EMBED_DEVICE from .env; otherwise GPU if available."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or os.getenv("EMBED_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(model_name, device=device)


def encode(model, texts: list[str], **kw):
    """model.encode with an automatic CPU fallback if the GPU fails (e.g. out of GPU memory)."""
    kw.setdefault("normalize_embeddings", True)
    kw.setdefault("convert_to_numpy", True)
    try:
        return model.encode(texts, **kw).astype("float32")
    except RuntimeError as e:
        if "CUDA" not in str(e) and "cuda" not in str(e):
            raise
        print(f"[embedder] GPU failed ({str(e)[:80]}...), retrying on CPU", file=sys.stderr)
        model.to("cpu")
        return model.encode(texts, device="cpu", **kw).astype("float32")


def build_index(docs_dir: Path, model_name: str | None = None) -> None:
    import faiss

    model_name = model_name or os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    passages = read_jsonl(docs_dir / "passages.jsonl")
    model = load_embedder(model_name)
    emb = encode(model, [passage_text(p) for p in passages], batch_size=32, show_progress_bar=True)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(docs_dir / "index.faiss"))
    (docs_dir / "index_meta.json").write_text(
        json.dumps({"model": model_name, "ids": [p["pid"] for p in passages]}), encoding="utf-8")
    print(f"docs index: {len(passages)} passages embedded with {model_name} on {model.device}")
