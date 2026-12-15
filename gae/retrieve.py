"""
gae/retrieve.py — hybrid retrieval (BM25 + dense) followed by cross-encoder reranking.

WHY (each stage fixes the other's blind spot):
  - DENSE (vector) search matches MEANING but misses exact terms, acronyms, codes.
  - BM25 (lexical) matches EXACT words but misses synonyms/paraphrase.
  - We take candidates from BOTH (union), then a CROSS-ENCODER RERANKER re-scores every
    (query, chunk) pair jointly — far more precise than cosine — and sorts the final top-k.

Bi-encoder (the embedding model) encodes query and chunk SEPARATELY, then compares — fast,
scales to the whole corpus, but approximate. A cross-encoder reads query+chunk TOGETHER —
much better relevance judgement, but too slow to run over everything. So: cheap retrieval
casts a wide net (dense + BM25), the expensive reranker refines only the top candidates.

SCORE: the cross-encoder outputs a logit; we sigmoid it to a 0–1 'score' so the abstain
gate has an interpretable, reranker-based relevance signal (better than raw cosine).

AREAS TO SOLVE FOR (DECISIONS.md):
  - DENSE_N / BM25_N: how wide a net before reranking? (recall vs rerank cost)
  - Fusion: we UNION candidate ids. Would weighted score fusion (RRF) be better?
  - Reranker model: MiniLM is fast; larger rerankers are more accurate but slower.

RUN:
  python -m gae.retrieve "what is a reranker?" --k 5
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from gae.index import _collection, embed_query

CHUNKS_PATH = "data/chunks.json"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DENSE_N = 20       # candidates from vector search
BM25_N = 20        # candidates from lexical search

_chunks = None
_by_id = None
_bm25 = None
_bm25_tokens = None
_reranker = None


def _load_chunks():
    global _chunks, _by_id
    if _chunks is None:
        _chunks = json.loads(Path(CHUNKS_PATH).read_text(encoding="utf-8"))
        _by_id = {c["id"]: c for c in _chunks}
    return _chunks, _by_id


def _tok(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _get_bm25():
    global _bm25, _bm25_tokens
    if _bm25 is None:
        from rank_bm25 import BM25Okapi
        chunks, _ = _load_chunks()
        _bm25_tokens = [_tok(c["text"]) for c in chunks]
        _bm25 = BM25Okapi(_bm25_tokens)
    return _bm25


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print(f"Loading reranker: {RERANK_MODEL} …")
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def _dense_ids(query: str, n: int) -> list[str]:
    res = _collection().query(query_embeddings=[embed_query(query)], n_results=n)
    return res["ids"][0]


def _bm25_ids(query: str, n: int) -> list[str]:
    import numpy as np
    chunks, _ = _load_chunks()
    scores = _get_bm25().get_scores(_tok(query))
    top = np.argsort(scores)[::-1][:n]
    return [chunks[i]["id"] for i in top]


def retrieve(query: str, k: int = 5, dense_n: int = DENSE_N, bm25_n: int = BM25_N,
             trace: dict = None) -> list[dict]:
    """Hybrid candidates (dense ∪ BM25) -> cross-encoder rerank -> top-k hits.
    Each hit: {id, text, meta, score (0-1), rerank_logit}.
    If `trace` is a dict, it's filled with candidate provenance (dense/bm25 ranks)."""
    _, by_id = _load_chunks()

    dense_ids = _dense_ids(query, dense_n)
    bm25_ids = _bm25_ids(query, bm25_n)
    cand_ids = list(dict.fromkeys(dense_ids + bm25_ids))   # union, de-duplicated
    cands = [by_id[i] for i in cand_ids if i in by_id]
    if not cands:
        return []

    logits = _get_reranker().predict([(query, c["text"]) for c in cands])
    ranked = sorted(zip(cands, logits), key=lambda x: float(x[1]), reverse=True)[:k]

    hits = []
    for c, logit in ranked:
        hits.append({
            "id": c["id"],
            "text": c["text"],
            "meta": {"source": c["source"], "title": c["title"],
                     "section": c.get("section") or "", "position": c.get("position", 0)},
            "rerank_logit": float(logit),
            "score": 1 / (1 + math.exp(-float(logit))),   # sigmoid -> 0..1 relevance
        })

    if trace is not None:
        drank = {cid: i + 1 for i, cid in enumerate(dense_ids)}
        brank = {cid: i + 1 for i, cid in enumerate(bm25_ids)}
        trace["n_dense"], trace["n_bm25"], trace["n_union"] = len(dense_ids), len(bm25_ids), len(cand_ids)
        trace["candidates"] = [{
            "rank": r + 1, "rerank": h["score"],
            "dense_rank": drank.get(h["id"]), "bm25_rank": brank.get(h["id"]),
            "title": h["meta"]["title"], "section": h["meta"]["section"],
        } for r, h in enumerate(hits)]
    return hits


def main():
    ap = argparse.ArgumentParser(description="Hybrid retrieval + cross-encoder reranking.")
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    print(f"\nTop {args.k} for: {args.query!r}\n" + "-" * 60)
    for i, h in enumerate(retrieve(args.query, args.k), 1):
        m = h["meta"]
        print(f"{i}. score={h['score']:.3f} (logit {h['rerank_logit']:+.2f}) | "
              f"{m['title']} › {m['section'] or '—'}")
        print("   " + h["text"][:160].replace("\n", " ") + "…\n")


if __name__ == "__main__":
    main()
