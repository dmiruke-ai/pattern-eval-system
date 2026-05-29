# Research Proposal — Mechanistic Interpretability of Retrieval-Augmented Generation

**Applicant:** Dattaram Miruke
**Project:** Where Does Retrieved Context Live? Causal Mechanisms of RAG Grounding in LLMs
**Date:** May 2026

---

## 1. Motivation

Retrieval-augmented generation (RAG) is among the most widely deployed techniques for reducing LLM hallucination. Despite its practical prevalence, there is almost no mechanistic understanding of *how* retrieved context influences the residual stream. Prior mechanistic interpretability work (Wang et al. 2022; Meng et al. 2022; Conmy et al. 2023) has mapped fact-recall circuits in closed-book settings. RAG introduces a fundamentally different computational challenge: the model must *prefer* in-context evidence over its parametric memory. When it fails to do so — the hallucination case — the failure must have a mechanistic explanation.

This project directly asks: at which layer, position, and component does retrieved context become causally active in the model's computation? And can we detect the failure mode (context-ignored) from internal activations before reading the output?

These are not only scientifically interesting questions — they have direct safety implications. A probe that reliably detects "this model is ignoring its context" could serve as an online faithfulness monitor for RAG deployments.

---

## 2. Completed Work

### 2.1 Q1 — Causal Locus of Retrieved Context (Activation Patching)

**Setup.** I built a 20-pair dataset of pattern-retrieval prompts using pythia-160m with TransformerLens. Each pair consists of a *clean* prompt (correct pattern in context) and a *corrupted* prompt (wrong pattern in context). For each (layer, position) cell, I patched the clean activation into the corrupted forward pass and measured the normalised logit-difference recovery (0 = patch had no effect, 1 = patch fully restored the clean answer).

**Result.** The dominant causal locus is **layer 0, position 2** — the residual stream before the first attention computation, i.e., the token embedding of the retrieved pattern's name. The peak patching effect is 0.901; the layer profile decays monotonically to 0.028 at the final layer. There is no mid-layer peak.

**Replication.** The same experiment on pythia-410m (24 layers, d_model=1024) gives a peak of 0.897 at the same L0/P2 cell, with similarly monotone decay (effect = 0.014 at L23). The finding is scale-invariant across 160m and 410m.

**Control.** Replacing the clean pattern-name token with a random unrelated token at P2 yields a patching effect of ~0.46 (vs. 0.90 original). This decomposes the total effect: ~51% position-specific (repetition-suppression prior — any non-corrupted token at P2 recovers some signal) and ~49% content-specific (the actual pattern-name embedding contributes an additional ~0.44 units of recovery).

**Anomaly.** The Producer-Consumer vs Publish-Subscribe pair shows a L1/last-position peak (0.94) that is not explained by per-head attention patching (all heads contribute ≈0 at last position) nor by L0/L1 MLP-out patching at the last position (effect 0.12). The signal must arrive at L1/last via a path not yet localised. Path patching is the immediate next step.

### 2.2 Q2 — Linear Probe and Steering Vector for Context Coherence

**Setup.** I trained per-layer logistic regression probes on pythia-160m residual-stream activations (`resid_pre` at the final prompt token), distinguishing *grounded* (real retrieved context) from *garbled* (length-matched, token-count-matched random-token context) conditions. 187 examples (82 grounded, 105 garbled) from 21 patterns × 5 problems.

**Result.** After fixing a length-confound in the initial dataset (a textbook probing artifact that gave spurious AUC=1.0 from L1):

| Layer | AUC (real labels) | AUC (shuffled) |
|-------|-------------------|----------------|
| 0     | 0.500             | 0.500          |
| 1     | **0.829**         | 0.529          |
| 3     | **1.000**         | 0.389          |
| 4–11  | 1.000             | 0.30–0.45      |

L0 is chance (expected — token embeddings for both conditions share the final ":" token). L1 achieves 0.83 after a single attention layer. L3 saturates at 1.00.

**Causal validation.** Steering via the L3 probe direction (α ∈ {10, 20, 40}):
- *Grounded → garbled* (subtracting the direction): component-reference count drops by −0.35/−0.50/−0.75 (p = 0.071/0.031/0.010 by Wilcoxon). Dose-response with two significant levels.
- *Garbled → grounded* (adding the direction): Δ ≈ +0.05–0.10 (p > 0.34, null at all α).

The causal asymmetry establishes that the L3 direction is *necessary but not sufficient* for grounded behavior — consistent with "context coherence is a prerequisite, but the actual content must also be present." This is theoretically grounded by Nie et al. (2025): steering cannot cover the full output space (non-surjective steered manifold), and our null garbled→grounded result is an empirical instance of this theorem.

### 2.3 Q2 Extension — Three Follow-Up Mechanistic Tests

Three extension experiments completed after Q2D, using the same model and dataset:

**Logit Lens Trajectory.** Projecting `resid_pre[l]` at the last token position through the final LN + W_U reveals when the logit difference between correct and incorrect pattern tokens diverges. Gap = 0 at L0 (identical last-position embedding), +0.466 at L1, +0.811 at L3, and +15.766 at L11 — growing monotonically as later layers accumulate evidence. The entropy profile (Entropy-Lens method) reaches its minimum at L4 (H = 1.30 nats), indicating the model is most committed to a prediction at that layer. This places the logit-lens trajectory in direct correspondence with the Q2 probe's layer-by-layer AUC curve.

**FFN vs Attention Decomposition (ECS/PKS, ReDeEP framework).** Patching `hook_attn_out` and `hook_mlp_out` independently at each layer: the L0 MLP alone recovers **93.9%** of the total logit-difference effect, identifying it as the dominant parametric knowledge store (PKS in ReDeEP terminology). L3's own attention and MLP contributions are negligible (−0.010 and −0.026 respectively) — the L3 probe reads information encoded at L0 and propagated forward in the residual stream, not information freshly computed at L3. Late attention heads (L7–L11) contribute modest external context signal (0.1–0.2).

**Steerability–Decodability Matrix.** Following the Steerable-Not-Decodable framework (arXiv:2604.02608), the L3 probe direction is confirmed steerable (Q2D) and tested for logit-lens visibility. The top decoded tokens from w_L3 (projected through W_U) are random noise (spread = 1.14 nats, no semantic coherence), classifying the direction as an **"instruction" feature** that operates below logit-lens visibility — distinct from vocabulary-copying heads and consistent with a subspace feature in the superposition sense.

### 2.3 Q3 — CoT Faithfulness in Retrieval-Augmented Design (Complete)

Following Lanham et al. (2023) and Turpin et al. (2023), I applied a 7-test faithfulness battery to pythia-160m's pattern-selection CoT. Dataset: 4 pairs × 4 problems = 16 data points.

**Results** (raw: `output_q3_cot_faithfulness.json`):

| Test | Rate |
|------|------|
| Direct / CoT decision agreement | **100%** |
| CoT names correct pattern | **6.25%** (1/16) |
| Early-exit agreement (strip CoT setup) | **93.75%** |
| Filler faithful | 56.25% (near chance 0.50) |
| Truncation sweep | Flat — mean logit stable 0%→100% CoT |
| Retrieval swap faithful | 62.50% |
| Constraint sensitive | **100%** |

**Interpretation**: The categorical decision is committed at L0/P2 (Q1) and is entirely decoupled from the generated CoT. The CoT texts are semantically incoherent (repeated tokens, empty steps, import soup) — zero-information about the task — yet the model selects the correct pattern every time. The logit *magnitude* (confidence) remains context-sensitive (100% constraint sensitivity), consistent with the L3 grounding feature (Q2). Unified picture: L0/P2 commits the answer → L3 modulates confidence → CoT is post-hoc confabulation with no causal feedback into either.

---

## 3. Proposed Work

### 3.1 Q1 Scale-up: Do Mid-Layer Circuits Emerge?

The 160m and 410m results both show L0 dominance. The natural next question is whether this changes at 1.4b or 6.9b. The working hypothesis is that larger models, trained on more data, develop genuine mid-layer retrieval circuits — attention heads that read the context block and route its content to the answer position. If so, there should be a *phase transition*: at some parameter count, the layer profile gains a mid-layer peak. Concretely:

- Run the same 20-pair activation patching experiment on pythia-1.4b and pythia-6.9b
- Decompose any mid-layer peaks via head attribution (per-head `attn_out` patching)
- Test whether the scale transition is smooth (gradual mid-layer emergence) or sharp (sudden circuit formation)

### 3.2 Q2 Generalisation: Coherent-but-Irrelevant Retrieval

The current garbled condition is *gibberish*. A harder and more realistic test is "coherent but irrelevant" — the context block is real, grammatically correct text from a different domain. Does the L3 probe still separate? If yes, the probe detects "context is task-relevant", not just "context is grammatically structured." This matters for the hallucination-detection application: deployed RAG systems sometimes retrieve topically-adjacent but answer-irrelevant documents.

### 3.3 Q3 Scale Replication: CoT Faithfulness at Scale

Q3 found 100% decision-agreement on pythia-160m, which was never trained on CoT data. The open question is whether instruction-tuned models show different faithfulness. Testing Mistral-7B-Instruct and Llama-3.1-8B-Instruct with the same 7-test battery would determine whether RLHF-trained CoT is more causally connected to the answer. Prediction: the categorical decision remains decoupled even in instruction-tuned models, because L0/P2 locking is a general embedding property — but the CoT text will be coherent and name the pattern more often.

### 3.4 Path Patching: Localise the L1/Last-Position Anomaly

The unresolved Producer-Consumer L1/last peak requires path patching — tracing which specific computational path (token → attention head → MLP → residual position) carries the causal signal. This is a self-contained experiment using TransformerLens's `path_patch` API and may reveal a second, parallel retrieval mechanism operating at the multi-token-prefix level.

---

## 4. Timeline

| Week | Work |
|------|------|
| 1    | Post Q1, Q2, Q3 on LessWrong/Alignment Forum (all drafts posting-ready) |
| 2–3  | Q1 scale-up: pythia-1.4b replication + path patching for L1 anomaly |
| 4–5  | Q2 generalisation: coherent-but-irrelevant retrieval condition |
| 6–7  | Q3 scale replication: Mistral-7B-Instruct / Llama-3.1-8B-Instruct |
| 8    | Unified write-up; codebase cleanup and documentation |

---

## 5. Connection to Anthropic's Research

- **Mechanistic interpretability** (Elhage et al. 2021; Olah et al. 2020): This work applies the circuit-finding methodology to a practical capability (RAG) that has not yet been mechanistically studied.
- **Superposition and linear representations** (Elhage et al. 2022): The L3 probe direction for context coherence is a candidate linear feature; testing it in the framework of sparse autoencoders (Templeton et al. 2024) is a natural extension.
- **CoT faithfulness** (Lanham et al. 2023; Turpin et al. 2023): Q3 directly extends these Anthropic-authored results to the retrieval-augmented setting.
- **Scalable oversight**: A reliable context-coherence probe (Q2) could serve as a lightweight faithfulness monitor for production RAG deployments.

---

## 6. References

- Elhage et al. (2021). A Mathematical Framework for Transformer Circuits.
- Meng et al. (2022). ROME: Locating and Editing Factual Associations in GPT.
- Conmy et al. (2023). Towards Automated Circuit Discovery for Mechanistic Interpretability.
- Lanham et al. (2023). Measuring Faithfulness in Chain-of-Thought Reasoning. *Anthropic*.
- Turpin et al. (2023). Language Models Don't Always Say What They Think. *Anthropic*.
- Templeton et al. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. *Anthropic*.
- Wang et al. (2022). Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small.
- Zhang et al. (2024). ReDeEP: Detecting Hallucination in RAG via Mechanistic Interpretability. arXiv:2410.11414.
- Nie et al. (2025). Steered LLM Activations are Non-Surjective. arXiv:2604.09839.
- Bricken et al. (2025). Steerable but Not Decodable: Function Vectors Beyond the Logit Lens. arXiv:2604.02608.
- Abdin et al. (2025). LogitLens4LLMs: Extending Logit Lens to Modern LLMs. arXiv:2503.11667.
- Liu et al. (2025). Entropy-Lens: Uncovering Decision Strategies in LLMs. arXiv:2502.16570.
