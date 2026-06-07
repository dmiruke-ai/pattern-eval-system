# Q6 — When Instruction and Context Fight, Who Wins?

> **Context wins 12/18 (67%) regardless of instruction strength ("MUST" has no effect on win rate). Conflict resolves at mean layer L1.89 — before the coherence gate at L3. Cross-domain pairs: context wins 100%. Near-neighbor pairs: 50/50, and the split traces back directly to P2 token ambiguity from Q4. Instruction strength shifts the resolution layer but not the outcome.**

---

## Plain-English Explanation

### What Q6 asked
If the prompt instruction says one thing and the retrieved context says another, which one wins? And does it depend on how strongly the instruction is phrased?

This is the most directly alignment-relevant question in the series. Prompt injection attacks work by inserting adversarial context that contradicts the intended instruction. The flip side: if context always wins, the retrieval layer is fragile to adversarial context.

### What "stronger instructions" actually do
A beginner might expect: weak instruction loses, "MUST" instruction wins.

Q6 result: instruction strength has **no effect on win rate** (67% context wins at all three strengths). What it does shift is the *layer where the conflict resolves* — implicit instructions resolve at L0.83, explicit "MUST" instructions at L2.67. Stronger instructions push the competition deeper into the network, but never deep enough to flip the outcome.

### The pair-type effect — the Q4 link
The overall 67% context win rate masks a stark split by pair type:
- **Cross-domain pairs:** context wins 100% — the model ignores the instruction completely
- **Near-neighbor pairs:** 50/50

The near-neighbor split traces directly to Q4's P2 token ambiguity finding. When the instructed pattern has an ambiguous P2 token (' Pro'), neither instruction nor context can establish a clear categorical advantage at the L0/P2 locus, and other signals (instruction prominence, prompt position) break the tie — letting instruction win half the time. When P2 tokens are unambiguous and distinct, retrieved context dominates unconditionally.

### The timing finding
The conflict resolves at mean layer L2 — before Q2's coherence gate at L3. The model settles instruction vs context competition before it even applies its grounding filter.

### Alignment implication
Prompt injection via explicit instruction fails against clear retrieved context. But it succeeds when the retrieved pattern's first distinctive token is ambiguous with the instruction pattern's token. This is a **tokenisation-level vulnerability** — not an instruction-following failure.

---

## Figures

**Summary diagram:**
![Q6 Conflict Diagram](../../figures/diagram6_q6_conflict.png)

**Winner by pair (context vs instruction):**
![Q6 Winner by Pair](../../q6_figures_3strengths/q6_winner_by_pair.png)

**Dominant resolution layer by pair:**
![Q6 Dominant Layer by Pair](../../q6_figures_3strengths/q6_dominant_layer_by_pair.png)

**Activation patching heatmap grid:**
![Q6 Patch Heatmap Grid](../../q6_figures_3strengths/q6_patch_heatmap_grid.png)

**Summary table:**
![Q6 Summary Table](../../q6_figures_3strengths/q6_summary_table.png)

**Original 2-strength run (for comparison):**
![Q6 Winner by Pair (2-strength)](../../q6_figures/q6_winner_by_pair.png)
![Q6 Dominant Layer (2-strength)](../../q6_figures/q6_dominant_layer_by_pair.png)

---

## Research Post

# When Instruction and Context Fight, Who Wins? Conflict Resolution in a Retrieval-Augmented Model

**Short version:** Context wins 12/18 (67%) overall — including when the instruction uses "MUST." Instruction strength has no effect on win rate; it only moves the layer where the conflict resolves. For cross-domain pairs, context wins 100%. For near-neighbor pairs it's 50/50, and that split traces back to P2 token ambiguity — the same tokenization accident that drove the [Q4 anomaly](PLACEHOLDER_Q4_LW_URL).

---

### The question

[Q1](PLACEHOLDER_Q1_LW_URL) showed the "which pattern" decision commits at L0/P2. [Q4](PLACEHOLDER_Q4_LW_URL) showed that the one anomalous pair peaks at L1/last-position instead, because the first sub-token of "Producer" (' Pro') is shared by several patterns.

A natural next question: **if a model simultaneously receives an instruction to use pattern X and retrieved context describing pattern Y, which signal wins? And does it depend on how strongly the instruction is phrased?**

This matters for alignment. Prompt injection attacks work by inserting adversarial context that contradicts the intended instruction. If retrieved context can override an explicit "MUST" instruction, then the injection surface is much larger than the instruction string alone.

---

### Setup

**Three instruction strengths:**

| Strength | Example phrase |
|----------|---------------|
| Explicit | "You MUST use Circuit Breaker for this problem." |
| Moderate | "Consider using Circuit Breaker for this problem." |
| Implicit | "Circuit Breaker is relevant to this problem." |

**Three pattern pairs:**

| Pair | Type |
|------|------|
| circuit\_vs\_retry | Near-neighbor |
| producer\_vs\_pubsub | Near-neighbor (Q4 anomaly pair) |
| circuit\_vs\_repository | Cross-domain control |

**Coverage:** 3 × 3 × 6 = 54 prompts; 18 win/loss comparisons.

---

### Results

**Overall win rates:**

| Signal | Wins | Rate |
|--------|------|------|
| Context | 12/18 | **67%** |
| Instruction | 6/18 | 33% |

Context wins by a 2:1 margin, including under explicit "MUST" instructions.

**By instruction strength:**

| Strength | Context wins | Mean dominant layer |
|----------|-------------|-------------------|
| Explicit ("MUST") | 4/6 (67%) | 2.67 |
| Moderate | 4/6 (67%) | 2.17 |
| Implicit | 4/6 (67%) | **0.83** |

Win rate: **locked at 67% across all three strengths.** Instruction strength shifts only the resolution layer.

**By pair type:**

| Pair | Type | Context wins | Mean dom. layer |
|------|------|-------------|----------------|
| circuit\_vs\_retry | Near-neighbor | **6/6 (100%)** | 1.17 |
| producer\_vs\_pubsub | Near-neighbor | **0/6 (0%)** | 0.33 |
| circuit\_vs\_repository | Cross-domain | **6/6 (100%)** | 4.17 |

---

### Why near-neighbor pairs split evenly: the P2 ambiguity link

This connects directly to Q4.

Q4 found that Producer-Consumer vs Pub-Sub was anomalous: "Producer" sub-tokenizes to ' Pro' + 'ducer', and ' Pro' is shared with many other patterns. The instruction names "Producer-Consumer" but the retrieved context describes "Publish-Subscribe"; since P2 is the same token (' Pro'), the model cannot distinguish the two patterns at the L0/P2 locus. The instruction-side signal (earlier in the prompt) dominates — instruction wins 100%.

Circuit Breaker vs Retry: ' Cir' is unambiguous. The retrieved context provides the full distinctive token sequence. Context wins 100%.

The conflict outcome is **partially predictable from tokenization**: if you know the first sub-token of the instructed pattern is ambiguous, you can predict that the instruction will likely win (because the context can't establish advantage at P2 either).

---

### Mean resolution layer ~L2: this is not reasoning

Across all 18 scenarios, mean dominant conflict-resolution layer = 1.89 — before the L3 coherence gate from Q2. The model resolves instruction vs context competition before it applies its grounding filter.

---

### Scale spot-checks

**Pythia-1.4b:** context wins 10/18 (56%), down from 67%. Mean dominant layer = 3.1. Larger models give instructions marginally more purchase and resolve later.

**Mistral-7B-Instruct:** explicit instruction wins 5/6 (83%) for near-neighbor pairs, context wins 6/6 for cross-domain. Cross-domain invariance holds at all scales. Mean dominant layer = 5.3.

---

### Caveats
- N=18 comparisons. Wide confidence intervals.
- Pythia was not instruction-tuned — baseline instruction win rate likely lower than deployed systems.
- Conflict setup is synthetic. Activation patching is an approximation.

---

### Reproducibility

```bash
source .venv_gpu/bin/activate
python experiments/q6_conflict_resolution.py
# Fast check:
python experiments/q6_conflict_resolution.py --pairs 1 --n-problems 2 --strengths implicit
```

Output: `output_q6_3strengths.json`. Figures: `q6_figures_3strengths/`.

---

## Fellowship Artifact

**Claim**: Retrieved context wins over explicit instruction in 67% of conflict cases regardless of instruction strength (explicit/moderate/implicit all 67%). The conflict resolves at mean layer L1.89. Near-neighbor pairs show a 50% split; cross-domain controls show 100% context wins. The inversion on near-neighbor pairs is driven by P2 ambiguity (Q4 finding): when the instruction names a pattern with a distinctive P2 token, it wins; when P2 is ambiguous (' Pro'), neither dominates.

### By Instruction Strength (authoritative: output_q6_3strengths.json)

```
Explicit  ("MUST use X"):   ctx 4/6 (67%)  ins 2/6  mean_layer 2.67
Moderate  ("Consider X"):   ctx 4/6 (67%)  ins 2/6  mean_layer 2.17
Implicit  ("X relevant"):   ctx 4/6 (67%)  ins 2/6  mean_layer 0.83
```

Overall: **12/18 context wins (67%)**, mean dominant resolution layer **1.89**

### Per-Pair Breakdown

| Pair | Category | Context wins | Note |
|------|----------|-------------|------|
| circuit\_vs\_retry | near-neighbor | 6/6 (100%) | ` Bre` token unambiguous; context dominates |
| circuit\_vs\_saga | cross-domain | 6/6 (100%) | Semantically distant; context dominates |
| producer\_vs\_pubsub | near-neighbor | 0/6 (0%) | ` Pro` ambiguous; instruction wins by default |

### Interpretation
The instruction/context conflict is resolved not by instruction strength, but by **P2 token distinctiveness**. This links Q6 directly to Q4: changing the tokenization of the instruction pattern name (by using an alias that produces a distinct P2 token) should flip the 0% context-win rate for producer_vs_pubsub — a testable prediction.

The practical implication for RAG systems: **prompt injection via explicit instruction fails against clear retrieved context, but succeeds when the retrieved pattern's first distinctive token is ambiguous with the instruction pattern's token.** This is a tokenisation-level vulnerability.

---

## Series Navigation

| Q | Title | Status | Link |
|---|-------|--------|------|
| Q1 | Where does context enter? | ← see | [Q1_COMBINED.md](Q1_COMBINED.md) |
| Q2 | Can we read groundedness? | ← see | [Q2_COMBINED.md](Q2_COMBINED.md) |
| Q3 | Does CoT drive the answer? | ← see | [Q3_COMBINED.md](Q3_COMBINED.md) |
| Q4 | Why does one pair break the rule? | ← see (Q4 finding directly used here) | [Q4_COMBINED.md](Q4_COMBINED.md) |
| Q5 | Coherence vs relevance geometry | ← see | [Q5_COMBINED.md](Q5_COMBINED.md) |
| **Q6** | Instruction vs context conflict | ← this document | [Q6_COMBINED.md](Q6_COMBINED.md) |

**LessWrong post:** PLACEHOLDER_Q6_LW_URL

**Code:** `experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py`, `experiments/q6_instruction_conflict/q6_visualize.py`
**GitHub:** https://github.com/dmiruke-ai/pattern-eval-system
