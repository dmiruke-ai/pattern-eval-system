# Pattern-Based Design & Evaluation System

> Mechanistic interpretability research testbed: where does retrieved context enter the residual stream, and can we detect when an LLM ignores it?

**Author**: Dattaram Miruke (Damir)
**Repository**: [pattern-eval-system](https://github.com/mirdattamir/pattern-eval-system)
**Status**: Active Research — Q1 and Q2 complete; Q3 in progress
**Last Updated**: May 2026

---

## Research Overview

This project investigates the mechanistic basis of retrieval-augmented generation (RAG) in small pretrained LLMs. The core question: when a model has retrieved context in its prompt, *where* does that context become causally active — and when the model ignores it, can we detect that from internal activations?

Three research questions:

| Q | Question | Status |
|---|----------|--------|
| **Q1** | Where does retrieved context enter the residual stream? | **Complete (Sprints 0–1B)** |
| **Q2** | Can we detect context-ignoring from activations? | **Complete (Sprints 2A–2D)** |
| **Q3** | Is CoT reasoning over retrieval faithful to the actual computation? | In design |

---

## Key Results

### Q1 — Activation Patching

**Finding**: The dominant causal locus is **layer 0, position 2** — the token embedding of the retrieved pattern's name. No mid-layer retrieval circuit exists at 160m or 410m scale.

- Peak patching effect: **0.901** (pythia-160m), **0.897** (pythia-410m)
- Layer profile: monotone decreasing L0 → L_final (no mid-layer peak)
- Scale-invariant: result replicates across 160m and 410m
- Content/position split: ~50/50 (half content-specific, half repetition-suppression prior)

**Anomaly (open)**: Producer-Consumer pair shows L1/last-position peak (0.94) not attributable to attention heads or MLP — path patching pending.

### Q2 — Probing + Steering

**Finding**: Layer 3 linearly encodes "context is coherent retrieved content vs length-matched garbled tokens" (AUC = 1.00; shuffled control at chance). The L3 probe direction is **causally upstream** of grounded output behavior.

| Layer | AUC | Note |
|-------|-----|------|
| L0 | 0.500 | Chance — expected |
| L1 | 0.829 | After one attention pass |
| L3 | **1.000** | Saturated |

- Causal validation (steering): grounded→garbled Δ = −0.75 (p = 0.010) at α=40
- Garbled→grounded: null at all α (floor effect / asymmetric causal structure)

---

## Fellowship Submission

Anthropic Fellowship application materials:

```
Fellowship/
├── README.md                             — Overview and results summary
├── proposal/
│   ├── EXECUTIVE_SUMMARY.md             — One-page summary
│   └── RESEARCH_PROPOSAL.md             — Full research proposal
├── artifacts/
│   ├── Q1_RESULTS.md                    — Activation patching results
│   └── Q2_RESULTS.md                    — Probe + steering results
└── appendix/
    ├── TECHNICAL_DETAILS.md             — Implementation and code map
    └── FUTURE_WORK.md                   — Q3 + scale-up roadmap
```

---

## System Architecture

The system implements a pattern-based design pipeline as the research substrate:

```
Problem → Pattern Retrieval → Pattern Composition → Evaluation → Interpretability
```

The interpretability layer runs mechanistic analysis (TransformerLens activation patching, linear probes, steering vectors) at four hook points: post-retrieval, post-selection, post-composition, post-evaluation.

The LLMs under study (pythia family) are used as the *subjects* of interpretability analysis, not as the design engine. The pattern-retrieval pipeline provides a controlled, reproducible domain for studying RAG grounding.

---

## Codebase Structure

```
pattern-eval-system/
│
├── experiments/                    # Research experiments
│   ├── q1_activation_patching.py   # Q1: main patching loop
│   ├── q1_control.py               # Q1: random-token control
│   ├── q1_head_decomp.py           # Q1: per-head attribution
│   ├── q1_mlp_producer.py          # Q1: MLP-out scan (Sprint 1A.5)
│   ├── q2_build_dataset_lenmatched.py  # Q2: length-matched dataset
│   ├── q2_collect_activations.py   # Q2: resid_pre activation capture
│   ├── q2_train_probes.py          # Q2: per-layer LR probes
│   └── q2_steer.py                 # Q2: steering vector validation
│
├── interpretability/               # Interpretability framework
│   ├── hf_local_client.py          # HuggingFace + TransformerLens client
│   ├── probing_classifiers.py      # LinearProbe, ProbingAnalyzer
│   └── model_steering.py           # SteeringAnalyzer
│
├── patterns/                       # Pattern library (21 patterns)
│   ├── schema.py                   # Pattern dataclass + validation
│   └── pattern_library.json        # Serialized patterns (Circuit Breaker, Saga, ...)
│
├── Fellowship/                     # Anthropic Fellowship submission
├── Q1_FINDINGS.md                  # Q1 sprint-by-sprint findings
├── Q2_FINDINGS.md                  # Q2 sprint-by-sprint findings
├── Q1_LESSWRONG_DRAFT.md          # Q1 LW post (posting-ready)
└── RESEARCH_PLAN_2026.md          # 8-week research plan
```

---

## Running the Research Pipeline

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Q1: Activation patching (pythia-160m)
python experiments/q1_activation_patching.py

# Q2: Full pipeline (dataset → activations → probes → steering)
python experiments/q2_build_dataset_lenmatched.py
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json
python experiments/q2_train_probes.py
python experiments/q2_steer.py
```

---

## Contact

**Dattaram Miruke**
- Email: dmiruke@gmail.com
- GitHub: [@mirdattamir](https://github.com/mirdattamir)

---

**Last Updated**: May 26, 2026 | **Version**: 2.0 (Q1+Q2 complete) | **Status**: Active Research
