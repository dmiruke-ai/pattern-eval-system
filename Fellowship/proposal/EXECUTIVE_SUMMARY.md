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

**Q3 — Is chain-of-thought reasoning over retrieval faithful to the actual computation?**

Using a Lanham et al. (2023) battery of seven faithfulness tests on pythia-160m, I found that the model's categorical pattern-selection decision is **entirely decoupled from its generated chain-of-thought**. Direct/CoT decision agreement = 100%; CoT naming rate = 6.25% (the CoT almost never mentions the correct pattern); truncation sweep is flat (adding more CoT tokens neither helps nor hurts the logit). The CoT is post-hoc confabulation — the decision is committed at the embedding layer (Q1), the CoT generates downstream of that commitment without feeding back into it. The logit *magnitude* (not the decision) remains sensitive to retrieval context (constraint-sensitive rate = 100%), consistent with the Q2 finding that L3 carries a grounding-quality signal.

## Why This Matters

All three results together establish a concrete picture of RAG grounding in small LLMs: context enters as a token-embedding lookup (not a circuit), coherence-vs-noise is linearly readable by layer 3, and generated chain-of-thought has no causal feedback into the committed answer. The L3 probe direction is a candidate mechanism for scalable hallucination detection. The Q3 CoT result directly extends Lanham et al. (2023) and Turpin et al. (2023) to the retrieval-augmented setting.

## Fellowship Goals

With Anthropic Fellowship support, I would:

1. **Scale the Q1/Q2/Q3 findings** to pythia-1.4b and pythia-6.9b to test whether mid-layer retrieval circuits and CoT faithfulness change at scale — a key open question.
2. **Test instruction-tuned models** (Mistral-7B-Instruct, Llama-3.1-8B-Instruct): does RLHF-trained CoT remain causally disconnected from the retrieval decision, or does training on reasoning data change this?
3. **Publish Q1, Q2, Q3 on LessWrong/Alignment Forum** — all three drafts are complete and posting-ready.
4. **Explore the L1/last-position anomaly** (Producer-Consumer pair) via path patching — a puzzle whose resolution may reveal a second, distinct retrieval mechanism.

## Background

I am an ML systems engineer and independent researcher focused on the intersection of agentic AI safety and mechanistic interpretability. Prior work includes AEGIS Certify (deterministic AI compliance assurance, submitted to OpenAI Preparedness Fellowship) and the pattern-eval-system interpretability testbed (this project). I work in Python/PyTorch with TransformerLens and have a production background in distributed systems and LLM evaluation pipelines.
