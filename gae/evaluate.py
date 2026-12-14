"""
gae/evaluate.py — Phase 8, Step 1: run the pipeline over a golden set, PRINT a table and
WRITE an HTML report.

WHAT THIS MEASURES (deterministic — all from earlier phases):
  1. DECISION — did it ANSWER or ABSTAIN, and was that the RIGHT call vs the golden label?
  2. GROUNDEDNESS % — for answered questions, fraction of claims entailed by cited context.
  3. CITATION COVERAGE % — fraction of claims carrying a [n] citation.

WHY an eval: it runs the WHOLE set every time, so you get repeatable NUMBERS — the only way
to tell if a change (chunk size, k, threshold…) helped or hurt. The HTML report is a shareable
artifact (great for a portfolio / interview).

RUN:
  python -m gae.evaluate                 # prints table + writes eval/report.html
  python -m gae.evaluate --report out.html
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

from gae.answer import answer
from gae.ground import check_grounding

GOLDEN = "eval/golden.json"
REPORT = "eval/report.html"


def run(golden_path: str = GOLDEN, k: int = 4):
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    rows = []
    for g in golden:
        text, hits, info = answer(g["question"], k)
        abstained = info["abstained"] or info.get("blocked", False)
        decision_ok = (abstained == (g["type"] == "abstain"))
        grounded = coverage = None
        if not abstained and hits:
            rep = check_grounding(text, hits)
            grounded, coverage = rep["groundedness"], rep["citation_coverage"]
        rows.append({
            "id": g["id"], "type": g["type"], "question": g["question"],
            "decision": "ABSTAIN" if abstained else "ANSWER",
            "decision_ok": decision_ok, "top_score": info["top_score"],
            "grounded": grounded, "coverage": coverage,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    answered = [r for r in rows if r["decision"] == "ANSWER"]
    issues = []
    for r in rows:
        if not r["decision_ok"]:
            issues.append(f"wrong decision on {r['id']} ({r['type']}): chose {r['decision']}")
        elif r["grounded"] is not None and r["grounded"] < 1.0:
            issues.append(f"{r['id']} answered but groundedness {r['grounded']*100:.0f}% "
                          f"— has an unsupported claim")
    return {
        "n": len(rows),
        "decision_acc": sum(r["decision_ok"] for r in rows) / n,
        "answered": len(answered),
        "avg_grounded": (sum(r["grounded"] for r in answered) / len(answered)) if answered else 0.0,
        "avg_cover": (sum(r["coverage"] for r in answered) / len(answered)) if answered else 0.0,
        "issues": issues,
    }


def _pct(x):
    return "-" if x is None else f"{x*100:.0f}%"


def print_report(rows: list[dict], s: dict):
    print("\n" + "=" * 92)
    print(f"{'id':3} {'type':11} {'decision':8} {'ok':3} {'top':6} {'grnd':6} {'cite':6}  question")
    print("-" * 92)
    for r in rows:
        ok = "✓" if r["decision_ok"] else "✗"
        print(f"{r['id']:3} {r['type']:11} {r['decision']:8} {ok:3} "
              f"{r['top_score']:5.2f} {_pct(r['grounded']):>6} {_pct(r['coverage']):>6}  {r['question'][:34]}")
    print("-" * 92)
    print(f"SUMMARY  decision accuracy: {s['decision_acc']*100:.0f}%")
    print(f"         answered: {s['answered']}/{s['n']}  |  avg groundedness: "
          f"{s['avg_grounded']*100:.0f}%  |  avg citation coverage: {s['avg_cover']*100:.0f}%")
    print("=" * 92)
    for i in s["issues"]:
        print(f"  ⚠ {i}")


def write_html_report(rows: list[dict], s: dict, path: str, k: int):
    def grnd_class(x):
        if x is None:
            return ""
        return "good" if x >= 1.0 else ("warn" if x >= 0.7 else "bad")

    trs = ""
    for r in rows:
        ok = '<span class="good">✓</span>' if r["decision_ok"] else '<span class="bad">✗</span>'
        trs += (
            f"<tr><td>{r['id']}</td><td>{r['type']}</td><td>{r['decision']}</td><td>{ok}</td>"
            f"<td>{r['top_score']:.2f}</td>"
            f"<td class='{grnd_class(r['grounded'])}'>{_pct(r['grounded'])}</td>"
            f"<td>{_pct(r['coverage'])}</td><td class='q'>{r['question']}</td></tr>"
        )
    issues_html = "".join(f"<li>{i}</li>" for i in s["issues"]) or "<li>none 🎉</li>"
    html = f"""<!doctype html><meta charset="utf-8">
<title>Grounded Answer Engine — Eval Report</title>
<style>
 body{{font:14px -apple-system,Segoe UI,sans-serif;background:#0d1117;color:#e6edf3;margin:2rem}}
 h1{{font-size:1.3rem}} .sub{{color:#8b98a9}}
 .cards{{display:flex;gap:1rem;margin:1rem 0}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:.8rem 1.1rem}}
 .card b{{display:block;font-size:1.5rem}}
 table{{border-collapse:collapse;width:100%;margin-top:1rem}}
 th,td{{border-bottom:1px solid #30363d;padding:.45rem .6rem;text-align:left}}
 th{{color:#8b98a9;font-weight:600}} td.q{{color:#b9c4d0}}
 .good{{color:#3fb950}} .warn{{color:#d29922}} .bad{{color:#f85149}}
 ul{{color:#d29922}}
</style>
<h1>Grounded Answer Engine — Eval Report</h1>
<div class="sub">{_dt.datetime.now():%Y-%m-%d %H:%M} · {s['n']} questions · k={k}</div>
<div class="cards">
  <div class="card"><span class="sub">decision accuracy</span><b>{s['decision_acc']*100:.0f}%</b></div>
  <div class="card"><span class="sub">answered</span><b>{s['answered']}/{s['n']}</b></div>
  <div class="card"><span class="sub">avg groundedness</span><b>{s['avg_grounded']*100:.0f}%</b></div>
  <div class="card"><span class="sub">avg citation coverage</span><b>{s['avg_cover']*100:.0f}%</b></div>
</div>
<table>
<tr><th>id</th><th>type</th><th>decision</th><th>ok</th><th>top</th><th>grounded</th><th>cite</th><th>question</th></tr>
{trs}
</table>
<h3>Flagged</h3><ul>{issues_html}</ul>
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Run the eval golden set: print a table + write an HTML report.")
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--report", default=REPORT, help="HTML report output path")
    ap.add_argument("--k", type=int, default=4)
    # --- regression gate: fail (exit 1) if metrics drop below thresholds ---
    ap.add_argument("--gate", action="store_true", help="exit non-zero if below thresholds (for CI)")
    ap.add_argument("--min-decision-acc", type=float, default=1.0,
                    help="min answer/abstain accuracy (stable metric -> strict)")
    ap.add_argument("--min-grounded", type=float, default=0.5,
                    help="min avg groundedness (noisy metric -> lenient)")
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
        if fails:
            print("GATE: ❌ FAIL — " + "; ".join(fails))
            sys.exit(1)
        print("GATE: ✅ PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()
