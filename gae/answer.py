"""
gae/answer.py — retrieve relevant chunks and have the LLM write a GROUNDED, CITED answer.

FLOW:
  question -> retrieve top-k chunks (gae.index.search)
           -> build a NUMBERED context block
           -> ask Claude to answer ONLY from that context and cite every claim with [n]
           -> return the answer + the sources it was given.

FORCING HONEST CITATIONS (the Phase-2 "area to solve for"):
  - Each retrieved chunk is numbered [1..k] in the prompt.
  - The model is told to cite every claim with the matching [n], and to REFUSE
    ("I don't have that in my notes.") when the context doesn't cover the question.
  - The [n] markers map back to real sources WE control — so a later phase
    (Phase 5, groundedness) can VERIFY the citations instead of trusting them.
    Prompting gets you honest-ish behaviour; verification makes it checkable.

AREAS TO SOLVE FOR (note in DECISIONS.md):
  - How strict is the refusal? Too strict = unhelpful; too loose = hallucinates.
  - How much context (k) do you pass? More recall vs more noise/cost/latency.
  - Prompt wording: what phrasing actually makes the model cite reliably?

RUN:
  python -m gae.answer "how do I defend against prompt injection?"
  python -m gae.answer "when should I fine-tune instead of using RAG?" --k 6
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from anthropic import Anthropic

from gae.index import search

load_dotenv()

MODEL = "claude-sonnet-5"

# If the best retrieved chunk is below this cosine similarity, the query is only at the
# "noise floor" — nothing in the corpus is actually close — so we refuse WITHOUT calling
# the LLM (saves cost + latency). You measured the gap: ~0.70 relevant vs ~0.40 noise.
# AREA TO SOLVE FOR: calibrate this. Too high = refuses real questions; too low = answers junk.
ABSTAIN_THRESHOLD = 0.45

SYSTEM = (
    "You answer questions using ONLY the numbered context provided by the user. "
    "Cite every factual claim with the matching source marker in square brackets, like [1] or [2]. "
    "You may cite more than one source for a claim, e.g. [1][3]. "
    "If the answer is not contained in the context, reply exactly: "
    '"I don\'t have that in my notes." '
    "Never use outside knowledge or fill gaps from memory. Be concise and specific."
)


def build_context(hits: list[dict]) -> str:
    """Render retrieved chunks as a numbered context block the model can cite by [n]."""
    blocks = []
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        label = f"{m['title']} › {m['section'] or '—'}"
        blocks.append(f"[{i}] ({label})\n{h['text']}")
    return "\n\n".join(blocks)


def answer(question: str, k: int = 5, threshold: float = ABSTAIN_THRESHOLD):
    """Retrieve, maybe abstain, else generate a grounded cited answer.
    Returns (answer_text, hits, info) where info reports the gating decision."""
    hits = search(question, k)
    top_sim = hits[0]["similarity"] if hits else 0.0
    info = {"top_sim": top_sim, "called_llm": False, "abstained": False}

    # --- Phase 4: abstain gating (cheap, pre-LLM) ---
    if not hits or top_sim < threshold:
        info["abstained"] = True
        return "I don't have that in my notes.", hits, info

    context = build_context(hits)
    user = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using ONLY the context above, citing sources with [n]."
    )
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model=MODEL,
        max_tokens=1100,
        system=SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    # a response can contain multiple blocks (e.g. thinking + text) — join the text ones
    text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    info["called_llm"] = True
    return text, hits, info


def main():
    ap = argparse.ArgumentParser(description="Ask a grounded, cited question over your notes.")
    ap.add_argument("question", help="the question to answer")
    ap.add_argument("--k", type=int, default=5, help="how many chunks to retrieve")
    ap.add_argument("--threshold", type=float, default=ABSTAIN_THRESHOLD,
                    help="abstain if top similarity is below this")
    args = ap.parse_args()

    text, hits, info = answer(args.question, args.k, args.threshold)
    print("\n=== Answer ===\n")
    print(text)
    gate = (f"⚡ ABSTAINED before calling the LLM (top sim {info['top_sim']:.3f} < {args.threshold})"
            if info["abstained"]
            else f"✅ Answered (top sim {info['top_sim']:.3f}) — LLM called")
    print(f"\n[{gate}]")
    if hits:
        print("\n=== Sources (retrieved) ===")
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            print(f"[{i}] sim={h['similarity']:.3f}  {m['title']} › {m['section'] or '—'}")


if __name__ == "__main__":
    main()
