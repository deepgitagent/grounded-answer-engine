"""
gae/evaluate.py — eval harness: run the pipeline over a golden set, PRINT a table, WRITE an
HTML report, and (optionally) GATE a CI build.

METRICS:
  1. DECISION — answered vs abstained, and was that the right call? (deterministic)
  2. GROUNDEDNESS % — claims entailed by their cited context (NLI model; not an LLM judge)
  3. CITATION COVERAGE % — claims carrying a [n] citation (deterministic)
  4. CORRECTNESS — NEW (Step 2): is the answer actually RIGHT vs a reference `expected`?
        This one uses an LLM-AS-A-JUDGE (Claude), OFFLINE, for grading only. Verdicts:
        correct (1.0) / partial (0.5) / incorrect (0.0). Only runs on rows that have an
        `expected` field.

GROUNDEDNESS vs CORRECTNESS — different questions:
  groundedness = "is the answer supported by the retrieved sources?"
  correctness  = "is the answer actually the right answer?" (an answer can be grounded in a
                 thin source yet still be incomplete/wrong vs the reference)

NOTE on the judge: LLM-as-judge has biases — ideally calibrate it against a few of YOUR
human labels and check agreement. Treat verdicts as a strong signal, not ground truth.

RUN:
  python -m gae.evaluate                 # table + HTML report (+ correctness if `expected` set)
  python -m gae.evaluate --gate          # also exit non-zero if below thresholds (CI)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from anthropic import Anthropic

from gae.answer import answer
from gae.ground import check_grounding

load_dotenv()

GOLDEN = "eval/golden.json"
REPORT = "eval/report.html"
JUDGE_MODEL = "claude-sonnet-5"
_client = None

JUDGE_SYSTEM = (
    "You are grading a RAG system's ANSWER against a REFERENCE answer for the same question. "
    "Judge only whether the answer is factually correct and captures the reference's key points "
    "— ignore wording, extra detail, and citation markers. "
    'Respond with STRICT JSON only: {"verdict": "correct|partial|incorrect", "reason": "<short>"}.'
)


def judge_correctness(question: str, expected: str, candidate: str) -> dict:
    """LLM-as-a-judge: compare candidate answer to the reference. Returns {verdict, score, reason}."""
    global _client
    if _client is None:
        _client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    user = (f"QUESTION: {question}\n\nREFERENCE ANSWER: {expected}\n\n"
            f"SYSTEM ANSWER: {candidate}\n\nGrade the system answer.")
    msg = _client.messages.create(model=JUDGE_MODEL, max_tokens=200,
                                  system=JUDGE_SYSTEM, messages=[{"role": "user", "content": user}])
    raw = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text").strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.M).strip()
    reason = ""
    try:
        out = json.loads(raw)
        verdict = out.get("verdict", "incorrect")
        reason = out.get("reason", "")
    except json.JSONDecodeError:
        verdict = "incorrect"
    score = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}.get(verdict, 0.0)
    return {"verdict": verdict, "score": score, "reason": reason}


def run(golden_path: str = GOLDEN, k: int = 4):
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    rows = []
    for g in golden:
        text, hits, info = answer(g["question"], k)
        abstained = info["abstained"] or info.get("blocked", False)
        decision_ok = (abstained == (g["type"] == "abstain"))

        grounded = coverage = correct = verdict = None
        judge_reason = ""
        if not abstained and hits:
            rep = check_grounding(text, hits)
            grounded, coverage = rep["groundedness"], rep["citation_coverage"]
            if g.get("expected"):
                j = judge_correctness(g["question"], g["expected"], text)
                correct, verdict, judge_reason = j["score"], j["verdict"], j["reason"]

        rows.append({
            "id": g["id"], "type": g["type"], "question": g["question"],
            "decision": "ABSTAIN" if abstained else "ANSWER",
            "decision_ok": decision_ok, "top_score": info["top_score"],
            "grounded": grounded, "coverage": coverage,
            "correct": correct, "verdict": verdict, "judge_reason": judge_reason,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    answered = [r for r in rows if r["decision"] == "ANSWER"]
    judged = [r for r in rows if r["correct"] is not None]
    issues = []
    for r in rows:
        if not r["decision_ok"]:
            issues.append(f"wrong decision on {r['id']} ({r['type']}): chose {r['decision']}")
        elif r["verdict"] and r["verdict"] != "correct":
            issues.append(f"{r['id']}: answer judged {r['verdict'].upper()} vs reference")
    return {
        "n": len(rows),
        "decision_acc": sum(r["decision_ok"] for r in rows) / n,
        "answered": len(answered),
        "avg_grounded": (sum(r["grounded"] for r in answered) / len(answered)) if answered else 0.0,
        "avg_cover": (sum(r["coverage"] for r in answered) / len(answered)) if answered else 0.0,
        "avg_correct": (sum(r["correct"] for r in judged) / len(judged)) if judged else None,
        "judged": len(judged),
        "issues": issues,
    }


def _pct(x):
    return "-" if x is None else f"{x*100:.0f}%"


_VSYM = {1.0: "✓ correct", 0.5: "~ partial", 0.0: "✗ incorrect"}


def _vshort(x):
    return "-" if x is None else {1.0: "✓", 0.5: "~", 0.0: "✗"}[x]


def print_report(rows: list[dict], s: dict):
    print("\n" + "=" * 100)
    print(f"{'id':3} {'type':11} {'decision':8} {'ok':3} {'top':5} {'grnd':5} {'cite':5} {'corr':4}  question")
    print("-" * 100)
    for r in rows:
        ok = "✓" if r["decision_ok"] else "✗"
        print(f"{r['id']:3} {r['type']:11} {r['decision']:8} {ok:3} {r['top_score']:5.2f} "
              f"{_pct(r['grounded']):>5} {_pct(r['coverage']):>5} {_vshort(r['correct']):>4}  {r['question'][:30]}")
    print("-" * 100)
    print(f"SUMMARY  decision accuracy: {s['decision_acc']*100:.0f}%")
    corr = "-" if s["avg_correct"] is None else f"{s['avg_correct']*100:.0f}%"
    print(f"         answered {s['answered']}/{s['n']} | avg groundedness {s['avg_grounded']*100:.0f}% "
          f"| avg citation coverage {s['avg_cover']*100:.0f}% | avg correctness {corr} (judged {s['judged']})")
    print("=" * 100)
    for i in s["issues"]:
        print(f"  ⚠ {i}")
    judged = [r for r in rows if r["verdict"]]
    if judged:
        print("\n  Judge notes (LLM-as-judge reasoning):")
        for r in judged:
            print(f"   {_vshort(r['correct'])} {r['id']} [{r['verdict']}]: {r['judge_reason'][:85]}")


def write_html_report(rows: list[dict], s: dict, path: str, k: int):
    def gcls(x):
        return "" if x is None else ("good" if x >= 1.0 else ("warn" if x >= 0.7 else "bad"))

    def vcls(x):
        return "" if x is None else ("good" if x == 1.0 else ("warn" if x == 0.5 else "bad"))

    trs = ""
    for r in rows:
        ok = '<span class="good">✓</span>' if r["decision_ok"] else '<span class="bad">✗</span>'
        corr = "-" if r["correct"] is None else _VSYM[r["correct"]]
        reason_esc = (r["judge_reason"] or "").replace('"', "'")   # safe for the title attr
        trs += (f"<tr><td>{r['id']}</td><td>{r['type']}</td><td>{r['decision']}</td><td>{ok}</td>"
                f"<td>{r['top_score']:.2f}</td><td class='{gcls(r['grounded'])}'>{_pct(r['grounded'])}</td>"
                f"<td>{_pct(r['coverage'])}</td>"
                f"<td class='{vcls(r['correct'])}' title=\"{reason_esc}\">{corr}</td>"
                f"<td class='q'>{r['question']}</td></tr>")
    issues_html = "".join(f"<li>{i}</li>" for i in s["issues"]) or "<li>none 🎉</li>"
    judge_html = "".join(
        f"<li><b>{r['id']}</b> [{r['verdict']}] — {r['judge_reason']}</li>"
        for r in rows if r["verdict"]) or "<li>no judged rows</li>"
    corr = "-" if s["avg_correct"] is None else f"{s['avg_correct']*100:.0f}%"
    html = f"""<!doctype html><meta charset="utf-8">
<title>Grounded Answer Engine — Eval Report</title>
<style>
 body{{font:14px -apple-system,Segoe UI,sans-serif;background:#0d1117;color:#e6edf3;margin:2rem}}
 h1{{font-size:1.3rem}} .sub{{color:#8b98a9}}
 .cards{{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:.8rem 1.1rem}}
 .card b{{display:block;font-size:1.5rem}}
 table{{border-collapse:collapse;width:100%;margin-top:1rem}}
 th,td{{border-bottom:1px solid #30363d;padding:.45rem .6rem;text-align:left}}
 th{{color:#8b98a9;font-weight:600}} td.q{{color:#b9c4d0}}
 .good{{color:#3fb950}} .warn{{color:#d29922}} .bad{{color:#f85149}}
 ul.flagged{{color:#d29922}} ul.notes{{color:#b9c4d0}} td[title]{{cursor:help}}
</style>
<h1>Grounded Answer Engine — Eval Report</h1>
<div class="sub">{_dt.datetime.now():%Y-%m-%d %H:%M} · {s['n']} questions · k={k}</div>
<div class="cards">
  <div class="card"><span class="sub">decision accuracy</span><b>{s['decision_acc']*100:.0f}%</b></div>
  <div class="card"><span class="sub">answered</span><b>{s['answered']}/{s['n']}</b></div>
  <div class="card"><span class="sub">avg groundedness</span><b>{s['avg_grounded']*100:.0f}%</b></div>
  <div class="card"><span class="sub">avg citation coverage</span><b>{s['avg_cover']*100:.0f}%</b></div>
  <div class="card"><span class="sub">avg correctness (LLM-judge)</span><b>{corr}</b></div>
</div>
<table>
<tr><th>id</th><th>type</th><th>decision</th><th>ok</th><th>top</th><th>grounded</th><th>cite</th><th>correct</th><th>question</th></tr>
{trs}
</table>
<h3>Flagged</h3><ul class="flagged">{issues_html}</ul>
<h3>Judge notes <span class="sub">(hover the ✓/~/✗ in the table too)</span></h3>
<ul class="notes">{judge_html}</ul>
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Run the eval golden set: print a table + write an HTML report.")
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gate", action="store_true", help="exit non-zero if below thresholds (CI)")
    ap.add_argument("--min-decision-acc", type=float, default=1.0)
    ap.add_argument("--min-grounded", type=float, default=0.5)
    ap.add_argument("--min-correct", type=float, default=0.0, help="min avg correctness (0=off)")
    args = ap.parse_args()

    rows = run(args.golden, args.k)
    s = summarize(rows)
    print_report(rows, s)
    write_html_report(rows, s, args.report, args.k)
    print(f"\nwrote report -> {args.report}")

    if args.gate:
        fails = []
        if s["decision_acc"] < args.min_decision_acc:
            fails.append(f"decision_acc {s['decision_acc']:.2f} < {args.min_decision_acc}")
        if s["avg_grounded"] < args.min_grounded:
            fails.append(f"avg_grounded {s['avg_grounded']:.2f} < {args.min_grounded}")
        if s["avg_correct"] is not None and s["avg_correct"] < args.min_correct:
            fails.append(f"avg_correct {s['avg_correct']:.2f} < {args.min_correct}")
        if fails:
            print("GATE: ❌ FAIL — " + "; ".join(fails))
            sys.exit(1)
        print("GATE: ✅ PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()
