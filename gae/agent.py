"""
gae/agent.py — agentic multi-hop retrieval (Phase 7).

Plain RAG does ONE retrieval, so it fails when a question needs facts that live in
different places and depend on each other ("multi-hop"). This agent runs a bounded
SELF-ASK loop:

  1. PLAN  — given the original question + what we've learned so far, the LLM decides the
             single NEXT sub-question to look up (resolving references from prior answers,
             so hop 2 can depend on hop 1 — that's what makes it *multi*-hop), or says done.
  2. RETRIEVE + SUB-ANSWER — hybrid+rerank retrieve for that sub-question, grounded short
             answer. Accumulate the retrieved chunks.
  3. REPEAT  up to MAX_HOPS, then SYNTHESIZE a final grounded, cited answer from ALL the
             chunks gathered across hops.

The loop's "do we have enough yet?" check doubles as the ROUTER: a simple question finishes
in one hop; a multi-hop question takes two or three.

AREAS TO SOLVE FOR (DECISIONS.md):
  - MAX_HOPS / stopping: too few = incomplete; too many = cost + drift. How to decide "enough"?
  - Error propagation: a wrong hop-1 answer poisons hop-2. Verify each hop before continuing?
  - Context merging: hops return overlapping chunks — we dedupe; would re-ranking the merged
    set be better? Citation attribution across hops?
  - Evaluation: plain-RAG golden questions won't test this — you need MULTI-HOP questions.

RUN:
  python -m gae.agent "…a two-part question…" --compare
"""

from __future__ import annotations

import argparse
import json
import os
import re

from dotenv import load_dotenv
from anthropic import Anthropic

from gae.retrieve import retrieve
from gae.answer import build_context, SYSTEM, answer as single_shot_answer
from gae.ground import check_grounding

load_dotenv()

MODEL = "claude-sonnet-5"
MAX_HOPS = 3
K_PER_HOP = 4

_client = None


def _llm(system: str, user: str, max_tokens: int = 500) -> str:
    global _client
    if _client is None:
        _client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = _client.messages.create(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")


PLAN_SYSTEM = (
    "You plan retrieval steps for a QA system over a FIXED notes corpus that can only look up "
    "ONE focused sub-question at a time. Given the ORIGINAL question and the sub-questions "
    "already answered, decide the single NEXT sub-question whose answer you still need. "
    "Use the previous answers to resolve any references so the sub-question is SELF-CONTAINED. "
    "If what's already answered is enough to answer the original question, you are done. "
    'Respond with STRICT JSON only: {"next": "<sub-question>"} or {"done": true}. No prose.'
)


def plan_next(question: str, history: list[dict]) -> dict:
    if history:
        answered = "\n".join(f'{i}. Q: {h["q"]}\n   A: {h["a"]}' for i, h in enumerate(history, 1))
    else:
        answered = "(none yet)"
    user = f"ORIGINAL QUESTION: {question}\n\nANSWERED SO FAR:\n{answered}\n\nNext sub-question or done?"
    raw = _llm(PLAN_SYSTEM, user, max_tokens=200).strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.M).strip()   # strip code fences
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"done": True}      # fail safe: stop rather than loop


_STOP = {"the", "a", "an", "what", "which", "do", "does", "to", "of", "and", "is", "are",
         "according", "notes", "my", "in", "for", "on", "how", "that", "this"}


def _norm(q: str) -> set:
    return set(re.findall(r"\w+", q.lower())) - _STOP


def _too_similar(q: str, prior: list[str], thresh: float = 0.6) -> bool:
    """Guard against redundant hops: stop if a sub-question nearly repeats a prior one."""
    a = _norm(q)
    for p in prior:
        b = _norm(p)
        if a and b and len(a & b) / len(a | b) >= thresh:
            return True
    return False


def sub_answer(sub_q: str, k: int = K_PER_HOP):
    """Grounded short answer to a sub-question; returns (answer_text, hits)."""
    hits = retrieve(sub_q, k)
    if not hits:
        return "No relevant information found.", []
    user = (f"Context:\n{build_context(hits)}\n\nQuestion: {sub_q}\n\n"
            "Answer concisely using ONLY the context, with [n] citations.")
    return _llm(SYSTEM, user, max_tokens=300), hits


def agent_answer(question: str, k: int = K_PER_HOP, max_hops: int = MAX_HOPS):
    """Run the multi-hop self-ask loop, then synthesize a final grounded cited answer."""
    history: list[dict] = []
    merged: dict[str, dict] = {}        # dedupe retrieved chunks across hops (by text)
    asked: list[str] = []               # sub-questions asked so far (redundancy guard)

    for _ in range(max_hops):
        step = plan_next(question, history)
        if step.get("done") or "next" not in step:
            break
        sub_q = step["next"]
        if _too_similar(sub_q, asked):   # planner is repeating itself -> stop
            break
        asked.append(sub_q)
        ans, hits = sub_answer(sub_q, k)
        history.append({"q": sub_q, "a": ans})
        for h in hits:
            merged.setdefault(h["text"], h)

    all_hits = list(merged.values())
    if not all_hits:
        return {"answer": "I don't have that in my notes.", "history": history, "hits": []}

    # final synthesis from ALL gathered chunks, renumbered [1..N] for citations
    context = build_context(all_hits)
    user = (f"Context:\n{context}\n\nQuestion: {question}\n\n"
            "Answer the full question using ONLY the context above, citing sources with [n].")
    final = _llm(SYSTEM, user, max_tokens=900)
    return {"answer": final, "history": history, "hits": all_hits}


def main():
    ap = argparse.ArgumentParser(description="Agentic multi-hop RAG over your notes.")
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=K_PER_HOP)
    ap.add_argument("--max-hops", type=int, default=MAX_HOPS)
    ap.add_argument("--compare", action="store_true", help="also run plain single-shot RAG")
    ap.add_argument("--verify", action="store_true", help="run groundedness on the agent answer")
    args = ap.parse_args()

    res = agent_answer(args.question, args.k, args.max_hops)

    print("\n================ AGENT (multi-hop) ================")
    print(f"\n-- reasoning trace ({len(res['history'])} hop(s)) --")
    for i, h in enumerate(res["history"], 1):
        print(f"  hop {i}: {h['q']}")
    print("\n-- final answer --\n")
    print(res["answer"])
    if args.verify and res["hits"]:
        rep = check_grounding(res["answer"], res["hits"])
        print(f"\n[groundedness {rep['groundedness']*100:.0f}% · citation coverage "
              f"{rep['citation_coverage']*100:.0f}% over {rep['n_claims']} claims]")

    if args.compare:
        text, hits, info = single_shot_answer(args.question, max(args.k, 5))
        print("\n================ PLAIN RAG (single-shot) ================\n")
        print(text)
        tag = ("ABSTAINED" if info["abstained"] else "answered")
        print(f"\n[single retrieval, {tag}; top score {info['top_score']:.3f}]")


if __name__ == "__main__":
    main()
