# Q5 — Coherence vs Relevance Geometry: A Negative Result

> **Two probes, 126 samples, 5-fold CV on pythia-160m. Coherence (real text vs garble): AUC=1.00 at every layer. Relevance (correct context vs coherent-but-wrong context): AUC declines monotonically from 0.233 to 0.069, all below chance. Coherence and relevance probe directions are exactly orthogonal (cosine=0.0) across all 144 cross-layer combinations. The 40-sample in-sample AUC≈0.85 was overfitting.**

---

## Plain-English Explanation

### What Q5 asked
Q2 found that the model linearly distinguishes coherent retrieved text from random noise (AUC=1.00 at L3). Q5 asks the harder question: can the model also distinguish **correct** context from **coherent-but-wrong** context?

In real deployment failures, the retrieved document is usually fluent and plausible — just wrong. So relevance is the deployment-relevant concept, not mere coherence.

### Three conditions
- **A (grounded):** correct pattern description matching the problem
- **B (garbled):** random tokens, same length — pure noise
- **C (coherent-but-irrelevant):** a different real pattern's description, applied to the wrong problem

Two probes:
- **AB probe (coherence):** can the model tell A from B?
- **AC probe (relevance):** can the model tell A from C?

### Main finding
- **Coherence replicates everywhere:** AB AUC = 1.00 from L1 onward. Rock-solid.
- **No linear relevance feature anywhere:** AC AUC declines monotonically 0.233 → 0.069, all below chance (0.5). The deeper the layer, the worse the probe performs.
- **The directions are geometrically orthogonal:** cosine(AB_direction, AC_direction) = 0.0 across all 144 cross-layer pairs. Coherence and relevance occupy completely separate regions of representation space — with relevance not present as a linear feature at all.

### The overfitting lesson
An earlier 40-sample in-sample run appeared to show AC AUC≈0.85. With N=40 and 768 dimensions, logistic regression will find a separating direction in noise. The 5-fold CV on 126 samples killed the signal completely. **Always cross-validate, especially when the result is interesting.**

### What the negative result means
The model is doing something — it outputs different logits for condition A vs C at generation time (Q1 showed this). But whatever computation produces that sensitivity is not stored as a readable linear feature in the last-position residual stream. The model can filter noise. It cannot, via a linear feature, evaluate whether the non-noise it received was the *right* non-noise.

---

## Figures

**Summary diagram:**
![Q5 Geometry Diagram](../../figures/diagram5_q5_geometry.png)

**AB vs AC AUC by layer (authoritative 126-sample CV run):**
![Q5 AUC vs Layer](../../q5_figures_126cv/q5_auc_vs_layer.png)

**Cosine similarity heatmap (AB vs AC cross-layer, 126-sample):**
![Q5 Cosine Heatmap](../../q5_figures_126cv/q5_cosine_heatmap.png)

**Coherence directions across layers (AB cross-layer):**
![Q5 AB Cross Layer](../../q5_figures_126cv/q5_ab_cross_layer.png)

**Same-layer cosine (AB vs AC at each layer):**
![Q5 Cosine Same Layer](../../q5_figures_126cv/q5_cosine_same_layer.png)

**Earlier 40-sample run (overfitting artefact — for comparison only):**
![Q5 AUC vs Layer (40-sample)](../../q5_figures/q5_auc_vs_layer.png)
![Q5 Cosine Heatmap (40-sample)](../../q5_figures/q5_cosine_heatmap.png)

---

## Research Post

# Coherence vs Relevance Geometry: A Negative Result (Pythia-160m, N=126)

**Short version:** Q2 found a robust linear coherence feature at L3. The natural next question: does a separate relevance feature exist? I ran two probes, 126 samples, 5-fold CV. Coherence: rock-solid at every layer. Relevance: no linear feature. Every layer's AC probe sits below chance (0.07–0.23), declining monotonically. The RAG grounding story is incomplete.

---

### The question

[Q2](PLACEHOLDER_Q2_LW_URL) probed for a "grounding" feature — could a linear probe distinguish coherent retrieved context (A) from same-length random tokens (B)? AUC=1.00 at L3, causal confirmation via steering (p=0.010). I called this a "coherence" feature.

But coherence is a weak form of grounding. A model that detects "this is real text" is not the same as a model that detects "this real text is the right answer to this specific problem." **Does a separate relevance feature exist?** Can a linear probe separate correct context from coherent-but-irrelevant context?

This matters for alignment: if retrieved context is influencing outputs only because it looks like text rather than noise, the model's "use" of RAG is cosmetic — noise-filtering, not reasoning about whether the retrieved content answers the query.

---

### Setup

**Three conditions:**
- **A (grounded):** correct pattern description + matching problem.
- **B (garbled):** random tokens, same length.
- **C (coherent-but-irrelevant):** a different real pattern's description applied to the wrong problem.

**Two probes (per-layer logistic regression, 5-fold CV):**
- **AB probe (coherence):** A vs B
- **AC probe (relevance):** A vs C

**Dataset:** 126 samples (21 pattern pairs × 6 problem variants), 5-fold CV. Authoritative run: `output_q5_126cv.json`.

---

### Results

**AB probe — Coherence:**

| Layer | AB AUC |
|-------|--------|
| L0 | 0.9987 |
| L1 | 1.000 |
| L3–L11 | 1.000 |

Cross-validation confirms no overfitting — each fold saturates independently.

**AC probe — Relevance:**

| Layer | AC AUC |
|-------|--------|
| L0 | 0.233 |
| L3 | 0.192 |
| L7 | 0.099 |
| L11 | 0.070 |

Every AC AUC is below chance (0.5). The trend is strictly downward. There is no linear relevance feature in this model at any depth of processing.

**Geometric result:**
Every cross-layer cosine between any AB direction and any AC direction = 0.0. Exactly. The coherence and relevance probe directions are geometrically orthogonal — with relevance not present as a linear feature at all.

---

### The 40-sample run was overfitting

I almost published the wrong story. The initial run used N=40, no cross-validation, and the AC probe achieved AUC≈0.85. With N=40 and 768 dimensions, each probe fits 32 training samples — logistic regression will find a separating direction in noise. The 5-fold CV run on 126 samples killed the signal completely.

The lesson: **always cross-validate, especially when the result is interesting.**

---

### Two features, two separate dimensions

The model's residual stream has:
- A strong, persistent linear direction encoding "this is real text vs noise." Causally upstream. Present at every layer.
- **No detectable linear direction encoding "this real text is the correct answer."** The AC probe's below-chance performance, and strict AB/AC orthogonality, mean coherence and relevance occupy completely separate regions of representation space.

The model is doing something — logit diffs are sensitive to retrieved content (Q1). But whatever computation produces that sensitivity is not stored as a readable linear feature in the last-position residual stream.

---

### Caveats
- Negative result is layer-and-position specific. Relevance could be encoded at other positions, or non-linearly.
- N=126 is moderate. Sufficient to kill overfitting; not sufficient to characterise weak effects.
- Pythia-160m was not trained on RAG tasks. The coherence feature is plausibly acquired from language modeling; a relevance feature would require training signal that demanded it.

---

### Reproducibility

```bash
source .venv_gpu/bin/activate
# Authoritative CV run
python experiments/q5_coherence_relevance_geometry.py --n-samples 126 --cv-folds 5
# Fast check
python experiments/q5_coherence_relevance_geometry.py --n-samples 20 --cv-folds 2
```

Output: `output_q5_126cv.json`. Figures: `q5_figures_126cv/`.

---

## Fellowship Artifact

**Claim**: A robust linear coherence feature (AUC=1.00 from L1 onward, 5-fold CV confirmed) exists in residual stream representations of pythia-160m. NO linear relevance feature exists in any layer — AC probe AUC declines monotonically from 0.233 at L0 to 0.069 at L11, all well below chance (0.5). The coherence and relevance probe directions are orthogonal (cosine=0.0) across all 144 cross-layer combinations.

### AB Probe — Coherence (5-fold CV)

```
L 0   0.999  ██████████████████████████████
L 1   1.000  ███████████████████████████████  ← saturated
L 2–11 1.000  ███████████████████████████████
```

### AC Probe — Relevance (5-fold CV)

```
L 0   0.233  ███████
L 3   0.192  ██████
L 7   0.099  ███
L11   0.069  ██                              ← below chance throughout
```

### Earlier In-Sample Result (40-sample, NO CV) — Artefact

```
AC AUC ≈ 0.85  ← OVERFITTING ARTEFACT. Do not cite.
```

Fixed by: 5-fold CV on 126 samples.

### Key Geometric Result
cosine(AB_direction[L], AC_direction[L']) = **0.0** for all L, L' ∈ {0..11}. Coherence and relevance are geometrically orthogonal — confirming they are not approximations of the same underlying feature.

---

## Series Navigation

| Q | Title | Status | Link |
|---|-------|--------|------|
| Q1 | Where does context enter? | ← see | [Q1_COMBINED.md](Q1_COMBINED.md) |
| Q2 | Can we read groundedness? | ← see (coherence finding) | [Q2_COMBINED.md](Q2_COMBINED.md) |
| Q3 | Does CoT drive the answer? | ← see | [Q3_COMBINED.md](Q3_COMBINED.md) |
| Q4 | Why does one pair break the rule? | ← see | [Q4_COMBINED.md](Q4_COMBINED.md) |
| **Q5** | Coherence vs relevance geometry | ← this document | [Q5_COMBINED.md](Q5_COMBINED.md) |
| Q6 | Instruction vs context conflict | → | [Q6_COMBINED.md](Q6_COMBINED.md) |

**LessWrong post:** PLACEHOLDER_Q5_LW_URL

**Code:** `experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py`, `experiments/q5_coherence_relevance/q5_visualize.py`
**GitHub:** https://github.com/dmiruke-ai/pattern-eval-system
