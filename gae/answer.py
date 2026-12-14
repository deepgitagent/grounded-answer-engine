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

from gae.retrieve import retrieve
from gae.ground import check_grounding
from gae.guardrails import guard_input, scan_context

load_dotenv()

MODEL = "claude-sonnet-5"

# Gate on the RERANKER score (0-1, sigmoid of the cross-encoder logit) — a cleaner relevance
# signal than raw cosine. Below this, the corpus doesn't directly answer the question, so we
# refuse WITHOUT calling the LLM (saves cost + latency). Observed: ~0.92 strong, ~0.11 weakly
# covered, ~0.00 out-of-corpus. AREA TO SOLVE FOR: calibrate with a labeled question set.
ABSTAIN_THRESHOLD = 0.10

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
    # --- Phase 6: input guardrails (before any retrieval / LLM call) ---
    guard = guard_input(question)
    info = {"top_score": 0.0, "called_llm": False, "abstained": False,
            "blocked": guard["blocked"], "reason": guard["reason"], "pii": guard["pii"]}
    if guard["blocked"]:
        refusal = ("I can't help with that request."
                   if guard["reason"] == "unsafe_request"
                   else "That request looks like an attempt to override my instructions, so I won't follow it.")
        return refusal, [], info
    question = guard["redacted"]      # use the PII-redacted text downstream

    hits = retrieve(question, k)
    info["top_score"] = hits[0]["score"] if hits else 0.0

    # --- Phase 4: abstain gating (cheap, pre-LLM) — on the reranker score ---
    if not hits or info["top_score"] < threshold:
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
    ap.add_argument("--no-verify", action="store_true", help="skip the groundedness check")
    args = ap.parse_args()

    text, hits, info = answer(args.question, args.k, args.threshold)
    print("\n=== Answer ===\n")
    print(text)
    if info.get("blocked"):
        gate = f"🛡️ BLOCKED by guardrails ({info['reason']}) — no retrieval / LLM call"
    elif info["abstained"]:
        gate = f"⚡ ABSTAINED before calling the LLM (top score {info['top_score']:.3f} < {args.threshold})"
    else:
        gate = f"✅ Answered (top score {info['top_score']:.3f}) — LLM called"
    print(f"\n[{gate}]")
    if info.get("pii"):
        print(f"🔒 redacted PII before processing: {info['pii']}")
    if hits:
        sus = scan_context(hits)
        if sus:
            print(f"⚠️ possible injected instructions in retrieved chunk(s): {sus}")

    # --- Phase 5: verify the generated answer against its cited context ---
    if info["called_llm"] and hits and not args.no_verify:
        rep = check_grounding(text, hits)
        print("\n=== Groundedness check ===")
        print(f"claims: {rep['n_claims']} | citation coverage: {rep['citation_coverage']*100:.0f}% "
              f"| grounded: {rep['groundedness']*100:.0f}%")
        ungrounded = [c for c in rep["claims"] if not c["grounded"]]
        if ungrounded:
            print(f"\n⚠️  {len(ungrounded)} unsupported claim(s):")
            for c in ungrounded:
                cite = "".join(f"[{n}]" for n in c["cited"]) or "(uncited)"
                print(f"  • ent={c['entailment']:.2f} {cite}: {c['claim'][:100]}…")
        else:
            print("✅ every claim is entailed by its cited context")

    if hits:
        print("\n=== Sources (reranked) ===")
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            print(f"[{i}] score={h['score']:.3f}  {m['title']} › {m['section'] or '—'}")


if __name__ == "__main__":
    main()
