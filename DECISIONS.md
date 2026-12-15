# Design decisions & trade-offs

A log of the non-obvious choices, *why* I made them, and what I traded off. (These double as
interview talking points — each is a "here's a decision I made and measured" story.)

## Chunking — structure-aware, 1800 chars / 300 overlap
- **Decision:** split on heading/paragraph boundaries and pack to ~1800 chars with 300 overlap,
  rather than fixed-size windows.
- **Why:** retrieval works better on coherent units of meaning than arbitrary slices that start
  mid-sentence; my notes are tightly written, so I favored retrieval *precision* (smaller chunks).
- **Trade-off:** slightly variable chunk sizes; the regex sentence splitter mis-fires on
  abbreviations/bullets (acceptable for this corpus).

## Embeddings — BGE-small, cosine, query instruction prefix
- **Decision:** `BAAI/bge-small-en-v1.5`, normalized, cosine; prepend the BGE query instruction.
- **Why:** fast/cheap local embeddings; BGE is asymmetric (passages as-is, queries prefixed) —
  skipping the prefix or normalization quietly hurts recall.
- **Trade-off:** small model → less accurate than bge-base/large or API embedders.

## Retrieval — hybrid (BM25 + dense) then cross-encoder rerank
- **Decision:** union top-20 BM25 + top-20 dense candidates, then rerank with
  `cross-encoder/ms-marco-MiniLM`.
- **Why:** dense misses exact terms/acronyms; BM25 misses synonyms; the cross-encoder reads
  query+chunk together for precise ordering but is too slow for the whole corpus — so cheap
  retrievers shortlist, the expensive reranker refines.
- **Trade-off:** rerank adds latency on the candidate set.

## Abstain gate — on the reranker score, not raw cosine
- **Decision:** refuse (no LLM call) if the top **reranker** score (sigmoid) is below ~0.10.
- **Why:** the cross-encoder separates in/out far more cleanly than cosine — out-of-corpus ≈ 0.00
  vs cosine's ~0.40 noise floor. Measured: strong ≈ 0.92, weakly-covered ≈ 0.11, out ≈ 0.00.
- **Trade-off:** threshold needs calibration; borderline/thin topics sit near the line.

## Groundedness — NLI at runtime, LLM-as-judge only offline
- **Decision:** verify each claim with a dedicated NLI model (entailment) + structural citation
  coverage. Use an LLM-as-judge only in the *offline eval* for correctness.
- **Why:** a dedicated NLI model is deterministic, cheap, and **decorrelated** from the generator;
  an LLM judging its own output shares its failure modes. Keep the runtime judge separate from
  the generator.
- **Trade-off:** NLI is imperfect (can flag a true-but-rephrased claim as neutral) — treat
  groundedness as a *signal*, not ground truth.

## Guardrails — match the attack pattern, not the topic word
- **Decision:** detect imperative "override me" shapes ("ignore previous instructions", "reveal
  your system prompt"), not topic nouns ("jailbreak", "system prompt").
- **Why:** an AI-security corpus must stay queryable — "how do jailbreaks work?" is a legit
  question, not an attack.
- **Trade-off:** heuristics have false negatives; a trained classifier would be more robust.

## Agent — bounded self-ask multi-hop with a redundancy guard
- **Decision:** iterative loop (plan next sub-question → retrieve → sub-answer → repeat), max 3
  hops, stop if a sub-question repeats a prior one; synthesize from all gathered chunks.
- **Why:** true multi-hop needs hop 2 to depend on hop 1's answer; static decomposition can't do
  that. The redundancy guard fixes the planner looping on itself.
- **Trade-off:** more LLM calls; error in hop 1 propagates to hop 2 (mitigation = verify per hop).

## Evals & CI — two tiers
- **Decision:** fast deterministic unit tests gate every push; the LLM eval (with judge) runs
  nightly/on-demand on a fixture corpus, gating strictly only on the *stable* decision metric.
- **Why:** LLM metrics are non-deterministic — hard-gating a noisy metric per push gives flaky
  red builds. Unit tests answer "did I break the plumbing?"; evals answer "is the AI still good?"
- **Trade-off:** quality regressions are caught nightly, not instantly on every push.

## Open items / things I'd do next
- Wire `guard_input` into the agent path (currently only `answer` guards).
- Calibrate the NLI threshold + the judge against human labels; average eval over N runs.
- Add a Drive connector (indirect-injection-aware) and a Streamlit demo UI.
- Embedding-based semantic chunking; compare retrieval quality vs the structure-aware version.
