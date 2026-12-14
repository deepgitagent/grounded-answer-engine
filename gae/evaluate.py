"""
gae/evaluate.py — Phase 8, Step 1: run the pipeline over a golden set and score it.

WHAT THIS DOES (deterministic — no new concepts, all from earlier phases):
  For each golden question it calls answer(), then checks:
   1. DECISION — did the system ANSWER or ABSTAIN, and was that the RIGHT call?
        (golden 'abstain' questions SHOULD abstain; 'answerable' ones SHOULD answer)
   2. GROUNDEDNESS % — for answered questions, fraction of claims entailed by their
        cited context (from gae.ground — the NLI + citation check).
   3. CITATION COVERAGE % — fraction of claims that carry a [n] citation.

WHY: up to now you tested one question at a time by eye. An eval runs the WHOLE set every
time, so you get repeatable NUMBERS — the only way to know if a change helped or hurt.

(Step 2 will add an LLM-as-judge for answer CORRECTNESS; Step 3 an HTML report + CI gate.)

RUN:
  python -m gae.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gae.answer import answer
from gae.ground import check_grounding

GOLDEN = "eval/golden.json"


def run(golden_path: str = GOLDEN, k: int = 4):
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    rows = []

    for g in golden:
        text, hits, info = answer(g["question"], k)
        abstained = info["abstained"] or info.get("blocked", False)
        expected_abstain = g["type"] == "abstain"
        decision_ok = (abstained == expected_abstain)

        grounded = coverage = None
        if not abstained and hits:
            rep = check_grounding(text, hits)
            grounded = rep["groundedness"]
            coverage = rep["citation_coverage"]

        rows.append({
            "id": g["id"], "type": g["type"], "question": g["question"],
            "decision": "ABSTAIN" if abstained else "ANSWER",
            "decision_ok": decision_ok,
            "top_score": info["top_score"],
            "grounded": grounded, "coverage": coverage,
        })
    return rows


def _fmt_pct(x):
    return "   -" if x is None else f"{x*100:4.0f}%"


def print_report(rows):
    print("\n" + "=" * 92)
    print(f"{'id':3} {'type':11} {'decision':8} {'ok':3} {'top':6} {'grnd':6} {'cite':6}  question")
    print("-" * 92)
    for r in rows:
        ok = "✓" if r["decision_ok"] else "✗"
        print(f"{r['id']:3} {r['type']:11} {r['decision']:8} {ok:3} "
              f"{r['top_score']:5.2f} {_fmt_pct(r['grounded'])} {_fmt_pct(r['coverage'])}  "
              f"{r['question'][:34]}")
    print("-" * 92)

    n = len(rows)
    decision_acc = sum(r["decision_ok"] for r in rows) / n
    answered = [r for r in rows if r["decision"] == "ANSWER"]
    avg_grounded = (sum(r["grounded"] for r in answered) / len(answered)) if answered else 0.0
    avg_cover = (sum(r["coverage"] for r in answered) / len(answered)) if answered else 0.0
    print(f"SUMMARY  decision accuracy: {decision_acc*100:.0f}%")
    print(f"         answered: {len(answered)}/{n}  |  "
          f"avg groundedness: {avg_grounded*100:.0f}%  |  avg citation coverage: {avg_cover*100:.0f}%")
    print("=" * 92)
    # flag the interesting failures to eyeball
    for r in rows:
        if not r["decision_ok"]:
            print(f"  ⚠ wrong decision on {r['id']} ({r['type']}): it chose {r['decision']}")
        elif r["grounded"] is not None and r["grounded"] < 1.0:
            print(f"  ⚠ {r['id']} answered but groundedness {_fmt_pct(r['grounded']).strip()} "
                  f"— has an unsupported claim")


def main():
    ap = argparse.ArgumentParser(description="Run the eval golden set and print a scorecard.")
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    print_report(run(args.golden, args.k))


if __name__ == "__main__":
    main()
