# Executive Summary — Mechanistic Interpretability of RAG Grounding

**Applicant:** Dattaram Miruke | dmiruke@gmail.com | May 2026

---

## The Problem

Retrieval-augmented generation (RAG) is widely deployed, yet we have almost no mechanistic understanding of *how* retrieved context actually influences model behavior. When a model produces a hallucination despite having the correct answer in its context window, *why* does that happen — and *where in the computation* does the retrieved information fail to propagate? Answering this requires looking inside the model, not just at its outputs.

## What I Built and Found

I built a mechanistic interpretability testbed using pythia-160m and pythia-410m (via TransformerLens) to answer three targeted questions about RAG grounding:

**Q1 — Where does retrieved context enter the residual stream?**

Using activation patching on a dataset of 20 pattern-retrieval pairs, I found that the dominant causal locus is **layer 0, position 2** — the token embedding of the retrieved pattern's name. The patching effect peaks at 0.901 (160m) and 0.897 (410m) and decays monotonically to near-zero by the final layer. There is no mid-layer retrieval circuit at these scales. The result replicates across model sizes. About half the effect is content-specific (the actual pattern-name embedding); half is a position-based repetition-suppression prior.

**Q2 — Can we detect hallucination from a single layer's residual?**

I trained linear probes on residual-stream activations to distinguish "grounded" (real retrieved context) from "garbled" (length-matched random-token context) at each layer. After fixing a length-confound artifact (the textbook probing pitfall), the clean result is: **L0 = AUC 0.50 (chance), L1 = 0.83, L3 = 1.00** — the model linearly encodes "context is coherent" as a feature computed by the first attention layer and saturated by layer 3. Causal validation via steering vectors confirms the L3 direction is causally upstream of grounded behavior: erasing it degrades component-reference output with p = 0.010 at the highest intervention strength.

## Why This Matters

These two results establish a concrete picture of RAG grounding in small LLMs: context enters as a token-embedding lookup (not a circuit), and coherence-vs-noise is a linearly readable feature by layer 3. The L3 probe direction is a candidate mechanism for scalable hallucination detection — if the direction generalises across model families, it could be used to flag when a model is ignoring its context before the output is generated.

## Fellowship Goals

With Anthropic Fellowship support, I would:

1. **Scale the Q1/Q2 findings** to pythia-1.4b and pythia-6.9b to test whether mid-layer retrieval circuits emerge with scale — a key unknown.
2. **Complete Q3** (CoT faithfulness in RAG): does chain-of-thought reasoning about pattern selection faithfully reflect the L0/L3 computation, or is it post-hoc rationalization? This directly extends Lanham et al. (2023) and Turpin et al. (2023).
3. **Publish on LessWrong/Alignment Forum** — Q1 draft is complete; Q2 draft in progress.
4. **Explore the L1/last-position anomaly** (Producer-Consumer pair) via path patching — a puzzle whose resolution may reveal a second, distinct retrieval mechanism.

## Background

I am an ML systems engineer and independent researcher focused on the intersection of agentic AI safety and mechanistic interpretability. Prior work includes AEGIS Certify (deterministic AI compliance assurance, submitted to OpenAI Preparedness Fellowship) and the pattern-eval-system interpretability testbed (this project). I work in Python/PyTorch with TransformerLens and have a production background in distributed systems and LLM evaluation pipelines.
