# Q1 — Where Does Retrieved Context Enter the Residual Stream?

> **Activation patching on pythia-160m localises the "retrieved context" signal to L0/position 2 — the pattern-name token embedding — with a roughly 50/50 content/position split. No mid-layer retrieval circuit. Scale-invariant on pythia-410m.**

---

## Plain-English Explanation

### What Q1 asked
When the model is given retrieved context, where inside the network does that context first matter for the answer? This is the foundational mechanistic question. If you don't know where the signal enters, you can't know where to probe, steer, or debug later.

### Core method: activation patching
1. Run the model with the correct retrieved pattern.
2. Run it again with the wrong retrieved pattern.
3. Copy one activation from the correct run into the wrong run.
4. See whether that single repair restores the correct answer.

Score: `0.0` = patch had no effect. `1.0` = patch fully restored clean behaviour.

### Main result
Dominant locus: **layer 0, position 2** — the first content token of the pattern name (e.g., " Circuit" in "Circuit Breaker"). Patching the L0 embedding at that position recovered ~90% of the clean-vs-corrupted logit difference.

**The important correction — the control experiment.** The original reading ("the embedding alone drives the answer") overstated the content piece. A control replacing the clean token with a random word showed ~half the effect survived. This means:
- ~50% of the effect is **content-specific** (the actual pattern-name token)
- ~50% is **position-specific** (the model's repetition-suppression prior)

The content-specific half is concentrated in **L0's MLP at the pattern-name token**, not at the last-output position.

### The anomaly that became Q4
One pair — Producer-Consumer vs Publish-Subscribe — peaked at L1/last-position (effect 0.937) instead of L0/P2. Q4 explains why: the first sub-token of "Producer" is ' Pro', a high-entropy prefix shared with Protocol, Proxy, Proactive, and dozens more. The ambiguity collapses L1 attention to P2.

### Scale result
Same dominant locus on pythia-410m. Key difference: the effect decays much more slowly (still 0.62 at L11 vs near-zero at 160m L11). No mid-layer retrieval circuit emerges at either scale.

---

## Figures

**Summary diagram:**
![Q1 Architecture Diagram](../../figures/diagram1_q1_locus.png)

**Main heatmap (layer × position, averaged over 20 pairs):**
![Q1 Heatmap](../../q1_figures/q1_heatmap.png)

**Per-pair breakdown:**
![Q1 Per Pair](../../q1_figures/q1_per_pair.png)

**Control experiment (position-specific vs content-specific):**
![Q1 Control Heatmap](../../q1_figures/q1_control_heatmap.png)
![Q1 Control Per Pair](../../q1_figures/q1_control_l0p2_per_pair.png)

**Head decomposition (Producer-Consumer anomaly):**
![Q1 Head Decomp L0](../../q1_figures/q1_head_decomp_l0.png)
![Q1 Head Decomp L1](../../q1_figures/q1_head_decomp_l1.png)

**Scale comparison (160m vs 410m):**
![Q1 Scale Layer Max](../../q1_figures/q1_160m_vs_410m_layer_max.png)
![Q1 Scale L0P2](../../q1_figures/q1_160m_vs_410m_l0p2.png)
![Q1 Scale Head Decomp](../../q1_figures/q1_160m_vs_410m_head_decomp.png)

**Logit lens:**
![Q1 Logit Lens Mean](../../q1_figures/q1_logit_lens_mean.png)
![Q1 Logit Lens Entropy](../../q1_figures/q1_logit_lens_entropy.png)
![Q1 Logit Lens Trajectories](../../q1_figures/q1_logit_lens_trajectories.png)

---

## Research Post

# Where Does Retrieved Pattern Context Enter the Residual Stream? A Mech-Interp Sprint on Pythia-160m

*Draft for LessWrong / Alignment Forum. Last updated 2026-05-26.*

**TL;DR.**
- On pythia-160m, activation-patching localises the "retrieved context" signal almost entirely to **L0 / position 2** — the embedding of the pattern-name token. Effect ≈ 0.90 of full clean-vs-corrupted recovery.
- A position-swap control reveals that roughly **half** of that effect is position-specific (breaking a repetition-suppression prior over the corrupted pattern name), and the other half is content-specific. The original "the embedding does it" reading overstated the content half.
- Of the content half, **L0's MLP at the pattern-name token (P2) accounts for ~0.63 of the ~0.44 content-specific component** — so the content-specific signal is concentrated in L0's MLP, *not* at the last-prompt position where the answer is read out.
- For one pair (Producer-Consumer vs Pub-Sub), the original peak at **L1 / last position** (effect 0.94) has no proximate cause in any single attention head or MLP at the last position. Open puzzle. (Explained in [Q4](#series-navigation).)
- **Scale-up to pythia-410m:** same locus, same magnitude. No mid-layer retrieval circuit emerges. The main difference is slower decay: 160m near-zero by L11, 410m sustains 0.62 at L11.

---

### 1. Why this question

In a "design-by-retrieval" agent — the kind that retrieves a pattern and conditions its next action on it — there is a hidden circuit you would like to understand: when the model produces its first downstream token, *where in the model* did the retrieved context actually shape that token? If the answer is "it sits in late-layer features computed by mid-network attention", then steering and constraint enforcement should target those layers. If the answer is "it's just the embedding", then there is no rich circuit to study and steering is fundamentally upstream.

The standard tool for this is activation patching: take a "clean" forward pass with the right context and a "corrupted" forward pass with the wrong context, and substitute clean activations into the corrupted pass cell by cell.

---

### 2. Setup

**Prompts.**
```
Clean:     "Pattern: {correct_desc}. Problem: {problem}. Recommendation:"
Corrupted: "Pattern: {wrong_desc}.   Problem: {problem}. Recommendation:"
```

Five pairs × four problem variants = 20 (clean, corrupted) pairs.

**Metric.**
```
effect(L, P) = (patched_ld − corrupted_ld) / (clean_ld − corrupted_ld)
```
`0` = no causal effect. `1` = patch fully restored the clean answer.

---

### 3. The original finding: L0/P2 wins

Layer-max profile (averaged over 20 pairs):
```
L0  0.901  ███████████████████████████   ← dominant
L1  0.809  ████████████████████████
L2  0.773  ███████████████████████
…
L11 0.028                              ← near zero
```
Peak cell: (L=0, P=2). The clean embedding of the pattern-name token recovers ~90% of the logit difference.

---

### 4. The control: about half is position-specific

| Quantity | Original | Control (random P2) |
|---|---|---|
| Mean L0/P2 effect | **0.901** | **0.463** |

~51% of the L0/P2 effect is position-specific. The remaining ~0.44 is content-specific. I would have made the overclaim a month ago. The control did real work.

---

### 5. Where the content lives: L0's MLP at P2

| Cell | mlp_out avg effect |
|---|---|
| L0 / P2 (pattern-name token) | **0.627** |
| L0 / P_last | 0.123 |
| L1+ / any position | < 0.10 |

The content-specific signal is concentrated at the pattern-name token in L0's MLP — not at the last position. The Producer-Consumer L1/last peak of 0.94 remains mechanistically unattributed.

---

### 6. Scale-up: pythia-410m

| Model | L0/P2 | L1 | L11 | Content-specific share |
|---|---|---|---|---|
| 160m | 0.901 | 0.809 | 0.028 | 49% |
| 410m | 0.897 | 0.902 | 0.623 | 43% |

Same locus, same magnitude, slower decay. No mid-layer retrieval circuit at either scale.

---

### 7. Limits
- Two scales, similar architecture family.
- One prompt template.
- Five pairs (Producer-Consumer pair has multi-token first tokens and anomalous behaviour).
- Single-token tokenization assumption.

---

### 8. Reproducibility

| Script | Runtime (CPU) |
|---|---|
| `experiments/q1_activation_patching.py` | ~25 min |
| `experiments/q1_control.py` | ~17 min |
| `experiments/q1_head_decomp.py` | ~22 s per layer |
| `experiments/q1_mlp_producer.py` | ~4 min |
| `scripts/run_sprint_1b.sh` (410m) | ~4 hr |

Raw outputs: `output_q1_*.json`. Figures: `q1_figures/`.

---

## Fellowship Artifact

**Claim**: Retrieved context enters the residual stream at layer 0, position 2 — the token embedding of the retrieved pattern's name — not at any mid-layer circuit.

**Models**: pythia-160m (12 layers, d_model=768) and pythia-410m (24 layers, d_model=1024)

### Primary Results — pythia-160m

```
L 0   0.901  ███████████████████████████   ← dominant
L 1   0.809  ████████████████████████
…
L11   0.028                              ← near zero
```
Peak cell: **L0, position 2**

### pythia-410m replication

```
L 0   0.897  ← same dominant locus
L 1   0.902  (within noise of L0)
L11   0.623  ← still active; 160m near-zero here
```

### Control Experiment

| Model | Original L0/P2 | Control L0/P2 | Content-specific | Position-specific |
|-------|----------------|---------------|------------------|-------------------|
| 160m  | 0.901          | 0.463         | ~0.44 (49%)      | ~0.46 (51%)       |
| 410m  | 0.897          | 0.515         | ~0.38 (43%)      | ~0.52 (57%)       |

### Per-Pair Breakdown

| Pair | Peak location | Avg max effect | Note |
|------|---------------|----------------|------|
| Circuit Breaker vs Retry | L0/P2 | 0.997 | Single-token names, maximal grounding |
| Saga vs 2PC | L0/P2 | 0.828 | Both transaction-coordination type |
| Event Sourcing vs Cache Aside | L0/P2 | 0.987 | |
| **Producer-Consumer vs Pub-Sub** | **L1/last-pos** | **0.937** | **Multi-token anomaly — see Q4** |
| Observer vs Adapter | L0/P2 | 0.922 | |

### Head Decomposition (Producer-Consumer Anomaly)
No single attention head carries the L1/last-position signal. All per-head effects at last position in [−0.005, +0.009] — noise. **Mechanistically unattributed — explained in Q4.**

### Falsifiability
The L0 embedding claim would be falsified by:
- A model showing a mid-layer peak on the same 20 pairs
- A head-attribution experiment showing a specific attention head at L1+ carries the signal
- Path patching showing a direct path from last-position token to output that bypasses P2

---

## Series Navigation

| Q | Title | Status | Link |
|---|-------|--------|------|
| **Q1** | Where does context enter? | ← this document | [Q1_COMBINED.md](Q1_COMBINED.md) |
| Q2 | Can we read groundedness from a single layer? | → | [Q2_COMBINED.md](Q2_COMBINED.md) |
| Q3 | Does CoT actually drive the answer? | → | [Q3_COMBINED.md](Q3_COMBINED.md) |
| Q4 | Why does one pair break the rule? | → | [Q4_COMBINED.md](Q4_COMBINED.md) |
| Q5 | Coherence vs relevance geometry | → | [Q5_COMBINED.md](Q5_COMBINED.md) |
| Q6 | Instruction vs context conflict | → | [Q6_COMBINED.md](Q6_COMBINED.md) |

**LessWrong post:** PLACEHOLDER_Q1_LW_URL

**Code:** `experiments/q1_activation_patching.py`, `experiments/q1_control.py`, `experiments/q1_head_decomp.py`, `experiments/q1_mlp_producer.py`
**GitHub:** https://github.com/dmiruke-ai/pattern-eval-system
