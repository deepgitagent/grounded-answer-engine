# Grounded Answer Engine

A production-shaped **RAG system that refuses to hallucinate** — it answers only from a
document corpus, verifies its own citations, abstains when it doesn't know, blocks prompt
injection, and chains multi-hop questions agentically. Built with an **eval harness, an
LLM-as-judge, and a CI regression gate** so quality is *measured*, not asserted.

> Built as a hands-on study of the modern GenAI stack: retrieval, reranking, grounding,
> guardrails, agentic multi-hop, and evals.

---

## Architecture

```mermaid
flowchart TD
  Q[User question] --> G[Guardrails<br/>injection · PII · refusal]
  G -->|blocked| X[Refuse]
  G -->|clean| H[Hybrid retrieval<br/>BM25 + dense vectors]
  H --> RR[Cross-encoder rerank]
  RR --> AB{top score ≥ threshold?}
  AB -->|no| ABS[Abstain<br/>'not in my notes']
  AB -->|yes| LLM[LLM answers from context<br/>with n citations]
  LLM --> GR[Groundedness check<br/>NLI entailment + citation coverage]
  GR --> A[Answer + sources]

  subgraph Agentic multi-hop
    AG[Self-ask loop:<br/>plan sub-question → retrieve →<br/>sub-answer → repeat → synthesize]
  end
```

**Defense-in-depth:** guardrails protect the *input*, the abstain gate refuses when nothing's
relevant, and the groundedness check verifies the *output* — so hallucination is attacked at
three different layers.

---

## Pipeline, stage by stage

| Stage | Module | What it does |
|---|---|---|
| **Ingest** | `gae/ingest.py` | Structure-aware chunking on heading/paragraph boundaries (not blind fixed windows), with overlap + section metadata |
| **Index** | `gae/index.py` | Embeds chunks (BGE) into a persistent Chroma vector store; cosine; BGE query-instruction prefix |
| **Retrieve** | `gae/retrieve.py` | **Hybrid** BM25 + dense candidates → **cross-encoder rerank** for precise ordering |
| **Guardrails** | `gae/guardrails.py` | Prompt-injection detection (attack *pattern*, not topic word), PII redaction, refusal, indirect-injection scan |
| **Answer** | `gae/answer.py` | Abstain gate on reranker score → LLM answers **only** from numbered context with `[n]` citations |
| **Ground** | `gae/ground.py` | Verifies each claim: **citation coverage** (structural) + **NLI entailment** (dedicated model, not an LLM judging itself) |
| **Agent** | `gae/agent.py` | Agentic **multi-hop** self-ask loop: decompose → retrieve per sub-question → chain → synthesize |
| **Eval** | `gae/evaluate.py` | Golden-set harness: decision accuracy, groundedness, citation coverage, **LLM-as-judge correctness**; HTML report; CI gate |

---

## Quickstart

```bash
# 1. setup
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-..." > .env

# 2. put documents (.md/.txt/.docx/.pdf) in data/raw/, then:
python -m gae.ingest --raw data/raw --inspect     # chunk
python -m gae.index  --build                       # embed + index

# 3. ask (grounded, cited, with abstain + groundedness check)
python -m gae.answer "how do I defend against prompt injection?"

# 4. agentic multi-hop (vs plain RAG)
python -m gae.agent "What technique handles multi-hop questions, and what pattern does it belong to?" --compare

# 5. evaluate (table + eval/report.html)
python -m gae.evaluate
```

---

## Evaluation

The harness runs the whole pipeline over a hand-curated golden set (`eval/golden.json`) and
reports four metrics, writing an HTML scorecard (`eval/report.html`):

- **Decision accuracy** — did it correctly answer vs abstain? *(deterministic, stable)*
- **Groundedness %** — claims entailed by their cited sources *(NLI model)*
- **Citation coverage %** — claims carrying a `[n]` *(deterministic)*
- **Correctness** — is the answer actually right vs a reference? *(LLM-as-judge, offline)*

```bash
python -m gae.evaluate --gate --min-decision-acc 1.0 --min-grounded 0.5   # CI-style gate
```

**Two-tier CI** (`.github/workflows/ci.yml`): fast deterministic unit tests run on every push
(hard gate); the full LLM eval runs nightly/on-demand on a fixture corpus (soft gate on the
noisy metrics — because LLM outputs vary run-to-run).

---

## Design decisions (the interesting trade-offs)

See [`DECISIONS.md`](DECISIONS.md). Highlights:
- **Structure-aware chunking** over fixed windows — retrieval works better on coherent units.
- **Hybrid + cross-encoder rerank** — cheap retrievers cast a wide net (meaning *and* exact terms); the expensive cross-encoder reads query+chunk *together* for precise ordering.
- **Gate on the reranker score, not raw cosine** — a cleaner relevance signal (out-of-corpus ≈ 0.0 vs cosine's mushy ~0.4 noise floor).
- **NLI for runtime groundedness, LLM-judge only offline** — a dedicated NLI model is deterministic, cheap, and *decorrelated* from the generator; an LLM judging its own output shares its failure modes.
- **Guardrails match the attack pattern, not the topic word** — so an AI-security corpus stays queryable ("how do jailbreaks work?" is allowed).
- **Multi-hop via a self-ask loop** with a redundancy guard — hop 2 forms its sub-question from hop 1's answer.

---

## Component → capability map

| Component | Demonstrates |
|---|---|
| Groundedness (NLI + citation coverage) | Hallucination *verification*; faithfulness metrics |
| Abstain gate | Hallucination *prevention* at the input; calibration |
| Hybrid + rerank | Bi-encoder vs cross-encoder trade-off; retrieval quality |
| Guardrails | Prompt-injection defense; PII; defense-in-depth |
| Agent (multi-hop) | Agentic RAG; query decomposition; self-ask |
| Eval + LLM-judge + CI gate | Evaluation frameworks; LLM-as-judge; regression gating; model governance |

---

## Project layout
```
gae/            ingest · index · retrieve · guardrails · answer · ground · agent · evaluate
eval/           golden.json (hand-curated) · report.html (generated)
tests/          deterministic unit tests (guardrails, chunking)
.github/        CI workflow
DECISIONS.md    design rationale + trade-offs
```

## Notes & limitations
- Groundedness/correctness are **noisy** (LLM generation varies) — track trends, average runs.
- The golden set is small and hand-curated — the quality of an eval lives or dies on its labels.
- Retrieval quality depends on corpus coverage; thin topics produce "correct but under-grounded" answers (the eval surfaces these).
