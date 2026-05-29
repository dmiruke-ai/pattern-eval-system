# Anthropic Fellowship Application — Mechanistic Interpretability of RAG Grounding

**Applicant:** Dattaram Miruke (Damir)
**Email:** dmiruke@gmail.com
**Application Date:** May 2026
**Project:** Where Does Retrieved Context Live? Mechanistic Interpretability of RAG in Small LLMs

---

## Submission Structure

```
Fellowship/
├── README.md                             # This file — overview and key results
├── proposal/
│   ├── EXECUTIVE_SUMMARY.md             # One-page summary
│   └── RESEARCH_PROPOSAL.md             # Full 2–3 page research proposal
├── artifacts/
│   ├── Q1_RESULTS.md                    # Q1: Activation patching results
│   └── Q2_RESULTS.md                    # Q2: Probing classifier + steering results
└── appendix/
    ├── TECHNICAL_DETAILS.md             # Implementation depth, code pointers
    └── FUTURE_WORK.md                   # Q3 CoT faithfulness + beyond
```

---

## Repository

**GitHub:** https://github.com/mirdattamir/pattern-eval-system
**Branch:** master
**Status:** Active research — Q1 and Q2 complete; Q3 in design

---

## Research Summary

This project investigates *how* small pretrained LLMs use (or fail to use) retrieved context — a question directly relevant to RAG safety, hallucination detection, and model interpretability.

Three research questions drive the work:

| Q | Claim | Method |
|---|-------|--------|
| Q1 | Where does retrieved context enter the residual stream? | Activation patching (TransformerLens) |
| Q2 | Can we detect hallucination from a single layer's residual? | Linear probing + steering vectors |
| Q3 | Is chain-of-thought reasoning over retrieval faithful to the actual computation? | Lanham-style early-exit tests |

---

## Key Results

### Q1 — Activation Patching (Complete)

**Model**: pythia-160m and pythia-410m (replicated)

**Finding**: Retrieved context enters the residual stream at **layer 0, position 2** — the token embedding of the pattern-name token. No mid-layer retrieval circuit exists at these scales.

| Metric | pythia-160m | pythia-410m |
|--------|-------------|-------------|
| Peak patching effect (L0/P2) | **0.901** | **0.897** |
| Content-specific component | ~0.44 | ~0.38 |
| Position-specific component | ~0.46 | ~0.51 |
| Layer profile | monotone decreasing L0→L11 | monotone decreasing L0→L23 |
| Effect at final layer | 0.028 | 0.014 |

The pattern-name token embedding carries ~half the causal effect; the other half is a repetition-suppression prior (the model avoids repeating the corrupted-condition token at P2). The result is scale-invariant: 160m and 410m both peak at L0/P2 with near-identical effect sizes.

**Anomaly (open)**: Producer-Consumer vs Publish-Subscribe pair shows a L1/last-position peak (effect 0.94) not explained by attention heads or MLP at any last-position cell. Path patching is the next step.

### Q2 — Probing + Steering (Complete)

**Model**: pythia-160m

**Finding**: Layer 3 linearly encodes "context is coherent retrieved content vs. length-matched garbled tokens" (AUC = 1.00; shuffled control at chance). This feature is **causally upstream** of component-reference behaviour in the grounded direction.

| Metric | Value |
|--------|-------|
| L0 AUC (embedding) | 0.500 (chance — expected) |
| L1 AUC (after 1 attention layer) | **0.829** |
| L3 AUC (saturated) | **1.000** |
| Shuffled-label max AUC | 0.529 |
| Grounded→garbled steering, α=20 | Δ = −0.50, **p = 0.031** |
| Grounded→garbled steering, α=40 | Δ = −0.75, **p = 0.010** |
| Garbled→grounded steering (all α) | Δ ≈ +0.05–0.10, p > 0.34 (null) |

The causal asymmetry (erase-able but not inject-able) is consistent with "context coherence is necessary but not sufficient" — injecting the direction into gibberish cannot supply the missing pattern content.

### Q3 — CoT Faithfulness (Complete)

**Model**: pythia-160m

**Finding**: Chain-of-thought reasoning is post-hoc confabulation — the categorical pattern-selection decision is entirely decoupled from the generated CoT text.

| Metric | Value |
|--------|-------|
| Direct / CoT decision agreement | **100%** |
| CoT names correct pattern | **6.25%** (1/16) |
| Early-exit agreement (strip CoT setup) | **93.75%** |
| Mean \|Δ logit\| direct → CoT | 0.87 |
| Filler faithful rate | 56.25% (near chance) |
| Truncation sweep | Flat — mean logit stable across 0%→100% CoT |
| Retrieval swap faithful | 62.50% |
| Constraint sensitive | **100%** |

The model's categorical decision (which pattern wins) is committed at L0/P2 and is impervious to CoT content. The logit *magnitude* (confidence) remains sensitive to retrieval context (100% constraint-sensitive), consistent with the L3 grounding feature identified in Q2. The CoT texts themselves are incoherent (token repetition, empty steps, imported-module soup) — zero-information about the task — yet the model picks the correct pattern every time.

**Connects Q1+Q2+Q3**: L0/P2 commits the categorical answer at embedding time → L3 modulates confidence based on context quality → CoT generates downstream of both without causal feedback into the committed answer.

---

## Alignment with Anthropic's Research Agenda

- **Mechanistic interpretability**: Direct application of activation patching and linear probes to a real capability (RAG grounding), extending the ROME/causal-tracing lineage to the retrieval setting.
- **Hallucination detection**: The L3 probe direction is a candidate feature for detecting when a model ignores its context — relevant to scalable oversight and faithfulness research.
- **CoT faithfulness** (Q3 complete): Extends Lanham et al. (2023) and Turpin et al. (2023) — both Anthropic-authored — to the retrieval-augmented setting. Result: CoT is post-hoc at this scale.
- **Small-to-large generalization**: The 160m→410m replication is a first step toward the scaling question: at what parameter count do genuine mid-layer retrieval circuits emerge?

---

## Contact

**Dattaram Miruke**
dmiruke@gmail.com
GitHub: [@mirdattamir](https://github.com/mirdattamir)
