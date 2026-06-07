# Q2 — Can You Read "Did the Model Use Its Context?" From a Single Layer?

> **Linear probes on pythia-160m find a coherence feature (AUC=1.00 at L3) distinguishing real context from length-matched garble. The L3 direction is causally upstream (p=0.010, dose-response). Erasing it degrades grounded output; injecting it into gibberish does nothing. Classified as an "instruction" feature (steerable but not logit-lens decodable).**

---

## Plain-English Explanation

### What Q2 asked
Is there a single layer whose activations reveal whether the model is actually using coherent retrieved context? This is the project's first step toward something like an internal grounding detector — ideally one that could flag "this model has no useful context" before the output is generated.

### Why the first result was wrong
Q2 initially found near-perfect probe performance from very early layers. But the dataset had a fatal confound: grounded prompts were ~4× longer than the comparison prompts. The probe was detecting prompt length, not semantic groundedness. This is one of the most important educational moments in the repo — the result was corrected because the method demanded it.

### The fix: garbled but length-matched context
The corrected control kept the same prompt length and token count but replaced coherent text with randomly shuffled tokens from other patterns. Now the question became: can the probe distinguish coherent context from equally long nonsense?

### Corrected result
- Layer 0: chance (expected — the final ":" token is the same in both conditions)
- Layer 1: AUC = 0.829 (after one attention pass)
- Layer 3: AUC = 1.000 (saturated)
- Shuffled-label control: chance throughout (rules out probing fallacy)

### What the feature means
The L3 direction is a **coherence gate**, not a content representation. It encodes "context is real text vs noise" — a prerequisite for grounded behaviour, not the pattern information itself. This explains why:
- Erasing it from grounded prompts suppresses component-reference output (p=0.010)
- Injecting it into gibberish prompts does nothing (the gate can't create content that isn't there)

### Feature classification
Using the steerability-decodability framework (arXiv:2604.02608): the L3 direction is **Steerable + Not Logit-lens Decodable = "Instruction" feature**. It's a categorical control signal, not a vocabulary prediction.

### Connection to Q5
The harder question — can the model distinguish *correct* context from *coherent-but-wrong* context? — is Q5. Preview: no linear relevance feature exists. Q2's feature is a noise filter, not a relevance detector.

---

## Figures

**Summary diagram:**
![Q2 Architecture Diagram](../../figures/diagram2_q2_probing.png)

**Probe AUC by layer (corrected, length-matched):**
![Q2 AUC vs Layer v2](../../q2_figures/q2_auc_vs_layer_v2.png)

**Original (confounded) result:**
![Q2 AUC vs Layer](../../q2_figures/q2_auc_vs_layer.png)

**Coherent-but-irrelevant extension:**
![Q2 CBI AUC](../../q2_figures/q2_cbi_auc_vs_layer.png)

**FFN vs attention decomposition:**
![Q2 FFN Attn Heatmaps](../../q2_figures/q2_ffn_attn_heatmaps.png)
![Q2 FFN Attn L3 Decomp](../../q2_figures/q2_ffn_attn_l3_decomp.png)

**Steerability-decodability matrix:**
![Q2 Steer Decode Matrix](../../q2_figures/q2_steer_decode_matrix.png)

**Scale comparison (pythia-1.4b):**
![Q2 AUC vs Layer 1.4b](../../q2_figures/q2_auc_vs_layer_1.4b.png)

---

## Research Post

# Can You Read "Did the Model Use Its Context?" From a Single Layer? A Probing + Steering Sprint

*Draft for LessWrong / Alignment Forum. Last updated 2026-05-27.*

**TL;DR.**
- After fixing a textbook length-confound artifact, the clean result is: L0=0.500 (chance), L1=0.829, L3=1.000. Shuffled-label control at chance throughout.
- Causal validation: **erasing the L3 direction from grounded prompts degrades output with p=0.010** (dose-response); **injecting it into garbled prompts does nothing**.
- The L3 direction is **steerable but not logit-lens decodable** — an "instruction" feature (control signal, not vocabulary prediction).
- The confound story is at least as useful as the finding.

---

### 1. The question

The [Q1 experiment](PLACEHOLDER_Q1_LW_URL) localised *where* retrieved context enters the residual stream: L0/P2, the pattern-name token embedding. But that's a *causal* question about a specific patching manipulation.

A different question: **can you read "is retrieved context present in this prompt?" from the residual stream at a single layer?** If yes, that feature is a candidate target for faithfulness monitoring.

---

### 2. The dataset — and the confound

**Dataset v1.** Grounded prompts (~60 tokens before problem statement) vs ablated prompts (~15 tokens, problem only).

**Probe result (v1):** L1=1.000, shuffled at chance.

**It isn't.** Grounded prompts are ~4× longer. The trivially separable feature is *prompt length*, not retrieval quality. This is the canonical probing pitfall.

---

### 3. The fix — garbled context (Sprint 2A.5)

For each (pattern, problem), tokenize the grounded context, sample the same number of token IDs from *other* patterns' contexts, decode. Mean |Δtokens| = 0.93, mean prompt length: grounded 68.6 tokens, garbled 69.0.

**Corrected probe results:**

| Layer | Real AUC | Shuffled AUC |
|-------|----------|--------------|
| 0     | 0.500    | 0.500        |
| 1     | **0.829** | 0.529       |
| 3     | **1.000** | 0.389       |
| 4–11  | 1.000    | 0.30–0.45    |

L0=chance (expected). L1 drops from 1.0 to 0.83 (the 0.17 gap was entirely the length confound). Shuffled control at chance throughout.

---

### 4. Causal validation — steering

L3 probe direction w extracted and used as a steering vector on 20 examples per class.

**Grounded → Garbled (erase):**

| α    | Steered mean | Δ | p |
|------|-------------|---|---|
| 10   | 1.95        | −0.35 | 0.071 |
| 20   | 1.80        | −0.50 | **0.031** ✓ |
| 40   | 1.55        | −0.75 | **0.010** ✓ |

**Garbled → Grounded (inject):** Null at all α (p>0.34).

---

### 5. The asymmetry

Erasing the coherence direction suppresses grounded behaviour. Injecting it into gibberish does nothing. The feature is **necessary but not sufficient**: the gate can't conjure content that isn't there.

---

### 6. Feature classification (Sprint 2E-3)

L3 direction projected through W_U: top decoded tokens are random noise (spread=1.14 nats). **Not logit-lens decodable.** Combined with confirmed steerability: **Steerable + Not Decodable = "Instruction" feature.**

---

### 7. Limits
- Garbled ≠ wrong retrieval. CBI extension shows L3 probe drops to AUC=0.29 for coherent-but-irrelevant context — the feature is a coherence gate, not a relevance gate. This sets up Q5.
- Single final token. Single model. LR probe only.

---

### 8. Reproducibility

```bash
python experiments/q2_build_dataset_lenmatched.py
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json
python experiments/q2_train_probes.py
python experiments/q2_steer.py
python experiments/q2_steerability_decodability.py
```

---

## Fellowship Artifact

**Claim**: pythia-160m linearly encodes "context is coherent retrieved content" as a feature emerging after L1 (AUC=0.83) and saturating by L3 (AUC=1.00). The L3 probe direction is causally upstream of grounded output behavior.

### Probe Results

| Layer | Real AUC | Shuffled AUC |
|-------|----------|--------------|
| 0     | 0.500    | 0.500        |
| 1     | **0.829** | 0.529       |
| 3     | **1.000** | 0.389       |
| 4–11  | 1.000    | 0.30–0.45    |

### Steering Results

**Grounded → Garbled (erase the coherence direction):**

| α    | Steered mean | Δ    | p (Wilcoxon)  |
|------|--------------|------|----------------|
| 10   | 1.95         | −0.35 | 0.071          |
| 20   | 1.80         | −0.50 | **0.031** ✓   |
| 40   | 1.55         | −0.75 | **0.010** ✓   |

**Garbled → Grounded (inject):** Null at all α.

### Steerability-Decodability Classification
Projection of w_L3 through W_U: top decoded tokens are random noise (spread=1.14 nats). **Steerable + Not Decodable = "Instruction" Feature.**

### What This Rules Out
1. Length artifact: eliminated by garbled condition (token-count matched).
2. Probing fallacy: eliminated by shuffled-label control (max AUC 0.529 vs 1.000 real).
3. Grammar/structure detection: partially ruled out — garbled is structured but semantically wrong.

---

## Series Navigation

| Q | Title | Status | Link |
|---|-------|--------|------|
| Q1 | Where does context enter? | ← see | [Q1_COMBINED.md](Q1_COMBINED.md) |
| **Q2** | Can we read groundedness? | ← this document | [Q2_COMBINED.md](Q2_COMBINED.md) |
| Q3 | Does CoT actually drive the answer? | → | [Q3_COMBINED.md](Q3_COMBINED.md) |
| Q4 | Why does one pair break the rule? | → | [Q4_COMBINED.md](Q4_COMBINED.md) |
| Q5 | Coherence vs relevance geometry | → | [Q5_COMBINED.md](Q5_COMBINED.md) |
| Q6 | Instruction vs context conflict | → | [Q6_COMBINED.md](Q6_COMBINED.md) |

**LessWrong post:** PLACEHOLDER_Q2_LW_URL

**Code:** `experiments/q2_build_dataset_lenmatched.py`, `experiments/q2_collect_activations.py`, `experiments/q2_train_probes.py`, `experiments/q2_steer.py`, `experiments/q2_steerability_decodability.py`
**GitHub:** https://github.com/dmiruke-ai/pattern-eval-system
