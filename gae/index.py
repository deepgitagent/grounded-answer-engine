"""
gae/index.py — embed the chunks and store them in a persistent vector index (Chroma).

PIPELINE:
  1. Load data/chunks.json (from ingest.py).
  2. Embed each chunk's text with a sentence-transformers model (local, no API cost).
  3. Store vectors + text + metadata in a persistent Chroma collection on disk.
  4. (Sanity) --query lets you retrieve the top-k nearest chunks to a question.

MODEL NOTE — asymmetric search with BGE:
  BAAI/bge-small-en-v1.5 is trained for *asymmetric* retrieval: you embed PASSAGES as-is,
  but you prepend a short INSTRUCTION to QUERIES ("Represent this sentence for searching
  relevant passages:"). We normalize embeddings and use COSINE similarity. Using the wrong
  prefixing (or skipping normalization) quietly hurts recall — a classic RAG gotcha.

AREAS TO SOLVE FOR (your calls — note them in DECISIONS.md):
  - Embedding model: bge-small is fast/cheap; bge-base/large or an API embedder are stronger
    but slower/costlier. What's your quality-vs-latency trade-off?
  - Distance metric: cosine here. Why cosine for normalized text embeddings?
  - Do you rebuild the whole index each run (simple, what we do) or upsert incrementally?

RUN:
  python -m gae.index --build                 # embed + persist
  python -m gae.index --query "what is RAG?"  # sanity-check retrieval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CHUNKS_PATH = "data/chunks.json"
PERSIST_DIR = "data/chroma"
COLLECTION = "gae"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"

_model = None


def get_model():
    """Load the embedding model once (cached)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading embedding model: {MODEL_NAME} …")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_passages(texts: list[str]):
    """Embed documents/passages (no instruction prefix), normalized for cosine."""
    return get_model().encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    ).tolist()


def embed_query(text: str):
    """Embed a query WITH the BGE instruction prefix, normalized for cosine."""
    return get_model().encode(
        QUERY_INSTRUCTION + text, normalize_embeddings=True
    ).tolist()


def _collection(reset: bool = False):
    import chromadb
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    # cosine space matches our normalized BGE vectors
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index(chunks_path: str = CHUNKS_PATH):
    chunks = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
    if not chunks:
        raise SystemExit(f"No chunks in {chunks_path} — run `python -m gae.ingest` first.")

    print(f"Embedding {len(chunks)} chunks …")
    vectors = embed_passages([c["text"] for c in chunks])

    col = _collection(reset=True)  # rebuild cleanly each time
    # Chroma metadata must be str/int/float/bool (no None) — coerce section.
    metadatas = [{
        "source": c["source"],
        "title": c["title"],
        "section": c.get("section") or "",
        "position": int(c.get("position", 0)),
        "n_chars": int(c.get("n_chars", len(c["text"]))),
    } for c in chunks]

    # add in batches (Chroma caps batch size)
    B = 256
    for i in range(0, len(chunks), B):
        col.add(
            ids=[c["id"] for c in chunks[i:i + B]],
            embeddings=vectors[i:i + B],
            documents=[c["text"] for c in chunks[i:i + B]],
            metadatas=metadatas[i:i + B],
        )
    print(f"Indexed {col.count()} chunks -> {PERSIST_DIR} (collection '{COLLECTION}')")


def search(query: str, k: int = 5):
    col = _collection()
    res = col.query(query_embeddings=[embed_query(query)], n_results=k,
                    include=["documents", "metadatas", "distances"])
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "meta": meta, "similarity": 1 - dist})  # cosine sim = 1 - distance
    return hits


def main():
    ap = argparse.ArgumentParser(description="Embed chunks into a Chroma vector index.")
    ap.add_argument("--build", action="store_true", help="embed chunks and (re)build the index")
    ap.add_argument("--query", type=str, help="sanity-check: retrieve top-k chunks for a question")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    if args.build:
        build_index()
    if args.query:
        print(f"\nTop {args.k} for: {args.query!r}\n" + "-" * 60)
        for i, h in enumerate(search(args.query, args.k), 1):
            m = h["meta"]
            print(f"{i}. sim={h['similarity']:.3f} | {m['title']} › {m['section'] or '—'}")
            print("   " + h["text"][:180].replace("\n", " ") + "…\n")
    if not args.build and not args.query:
        ap.print_help()


if __name__ == "__main__":
    main()
