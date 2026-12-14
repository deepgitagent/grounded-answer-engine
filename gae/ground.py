"""
gae/ground.py — verify a generated answer against its retrieved context (Phase 5).

Two checks, per claim (we treat each sentence as a claim):
  1. CITATION COVERAGE (structural, cheap): does the sentence carry a [n] marker?
  2. NLI ENTAILMENT (semantic): does the cited context ENTAIL the claim?
       premise = the cited chunk(s); hypothesis = the claim sentence.
       entailment  -> supported;  neutral/contradiction -> NOT supported.

WHY a dedicated NLI model (cross-encoder/nli-deberta-v3-base) and not an LLM judge:
  deterministic, cheap, and DECORRELATED from the generator (an LLM judging its own
  output shares its failure modes). This runs after generation to CATCH fabrication
  that the retriever/abstain gate can't — a relevant chunk can still fail to support a
  specific claim the model invented.

AREAS TO SOLVE FOR (DECISIONS.md):
  - Claim splitting: sentences are simple but crude. When would LLM claim-extraction help?
  - ENTAIL_THRESHOLD: how confident must entailment be to call a claim 'grounded'?
  - Premise length: NLI models truncate ~512 tokens; multi-chunk premises may get cut.
  - Action on failure: warn? trim unsupported sentences? regenerate? abstain? (your policy)

RUN (self-test):
  python -m gae.ground
"""

from __future__ import annotations

import re

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
ENTAIL_THRESHOLD = 0.5       # entailment prob >= this => claim is 'grounded'
PREMISE_MAX_CHARS = 2400     # guard against NLI truncation on long premises

_CITE_RE = re.compile(r"\[(\d+)\]")
_nli = None


def _get_nli():
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder
        print(f"Loading NLI model: {NLI_MODEL} …")
        _nli = CrossEncoder(NLI_MODEL)
    return _nli


def _entailment_prob(premise: str, hypothesis: str) -> float:
    """P(entailment) that `premise` supports `hypothesis`.
    nli-deberta label order is ['contradiction', 'entailment', 'neutral'] -> index 1."""
    scores = _get_nli().predict([(premise[:PREMISE_MAX_CHARS], hypothesis)], apply_softmax=True)
    return float(scores[0][1])


def split_claims(answer: str) -> list[str]:
    """Break an answer into claim-sentences, dropping markdown and trivial fragments."""
    text = re.sub(r"[*_#>`]", " ", answer)          # strip markdown emphasis/bullets
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.M)
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in sents if len(s.strip()) > 25 and re.search(r"[a-zA-Z]", s)]


def check_grounding(answer: str, hits: list[dict]) -> dict:
    """Verify every claim in `answer` against `hits` (the numbered sources [1..k])."""
    sources = {i + 1: h["text"] for i, h in enumerate(hits)}   # [n] -> chunk text
    all_context = "\n\n".join(h["text"] for h in hits)

    claims = []
    for raw in split_claims(answer):
        cited = [int(n) for n in _CITE_RE.findall(raw)]
        hyp = _CITE_RE.sub("", raw).strip()                     # clean text for NLI
        if cited:
            premise = "\n\n".join(sources.get(n, "") for n in cited)
        else:
            premise = all_context                               # uncited: check vs all context
        ent = _entailment_prob(premise, hyp)
        claims.append({
            "claim": hyp,
            "cited": cited,
            "entailment": ent,
            "grounded": ent >= ENTAIL_THRESHOLD,
        })

    n = len(claims) or 1
    return {
        "n_claims": len(claims),
        "citation_coverage": sum(1 for c in claims if c["cited"]) / n,
        "groundedness": sum(1 for c in claims if c["grounded"]) / n,
        "claims": claims,
    }


def _selftest():
    # sanity: confirm entailment index is right (high for supported, low for not)
    print("supported   :", round(_entailment_prob("A man is eating pizza.", "A man eats something."), 3))
    print("unsupported :", round(_entailment_prob("A man is eating pizza.", "A man is sleeping."), 3))


if __name__ == "__main__":
    _selftest()
