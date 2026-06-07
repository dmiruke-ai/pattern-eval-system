# Q3 — Does Chain-of-Thought Reasoning Actually Drive the Answer?

> **7 Lanham-style tests on pythia-160m: direct/CoT decision agreement = 100%, CoT names the correct pattern in only 6.25% of cases, truncation sweep is flat. CoT is post-hoc confabulation. Logit magnitude remains context-sensitive. Replicates on pythia-1.4b and Mistral-7B-Instruct.**

---

## Plain-English Explanation

### What Q3 asked
When the model writes chain-of-thought reasoning before its answer, is that reasoning causally involved in the final answer — or is it mostly text generated after the decision is already made?

### Why Q3 follows naturally from Q1 and Q2
Q1 showed the answer signal commits at L0/P2 — before any output. Q2 showed a coherence gate appears by L3. If the answer is already determined that early, what role is left for the reasoning text generated afterward? Q3 tests whether the CoT is reasoning or post-hoc decoration.

### The qualitative surprise
Pythia-160m's CoT outputs are often bizarre:
- `[1] [1] [1] [1] [1] [1]...` (token ID 1 repeated)
- `Step 1:\n\nStep 2:\n\nStep 3:\n...` (empty numbered steps)
- `import re\nimport sys\nimport re.match\n...` (import soup)

None of these mention the correct pattern name. The model picks the correct pattern in all 16 cases anyway.

### Main result
- **Direct/CoT agreement: 100%** — CoT never flips the categorical decision
- **CoT names correct pattern: 6.25%** — rules out "model reasons in CoT then echoes it"
- **Truncation sweep: flat** — more CoT tokens neither help nor hurt in aggregate
- **Filler faithful: 56.25%** — real CoT barely distinguishable from same-length `…`
- **Constraint sensitive: 100%** — logit *magnitude* (not decision) remains context-sensitive

### Important nuance: two separable circuits
The decision itself is locked in. But the *strength* of the decision still responds to retrieval content (100% constraint sensitivity, 62.5% swap faithfulness). These are different circuits:
1. **Categorical decision** (which pattern wins): committed at L0/P2, impervious to CoT
2. **Confidence/magnitude** (how strongly one wins): modulated by context via L3 grounding feature

CoT generation happens downstream of both, contributes symmetric noise to the magnitude, and never feeds back into the categorical choice.

---

## Figures

**Summary diagram:**
![Q3 Architecture Diagram](../../figures/diagram3_q3_and_unified.png)

**Faithfulness summary (7-test battery):**
![Q3 Faithfulness Summary](../../q3_figures/q3_faithfulness_summary.png)

**Truncation sweep (CoT length vs logit diff):**
![Q3 Truncation Sweep](../../q3_figures/q3_truncation_sweep.png)

---

## Research Post

# Does Chain-of-Thought Reasoning Actually Drive the Answer? A Faithfulness Sprint on Pythia-160m

*Draft for LessWrong / Alignment Forum. Last updated 2026-05-27.*

**TL;DR.**
- 7 Lanham-style tests confirm: **direct/CoT decision agreement = 100%**, CoT names correct pattern in **6.25%** of cases, truncation sweep is **flat**.
- **Constraint injection sensitivity = 100%**, swap-faithful = 62.5% — the logit *magnitude* remains context-sensitive; the *categorical decision* does not.
- CoT text on pythia-160m is gibberish, yet the answer never changes.

---

### 1. The question

In the [Q1 sprint](PLACEHOLDER_Q1_LW_URL), activation patching localised the "retrieved context" signal almost entirely to **L0/P2**. The [Q2 sprint](PLACEHOLDER_Q2_LW_URL) showed that a linear probe at L3 can read out "is context grounded?" with AUC=1.000, and that erasing the L3 direction causally degrades output (p=0.010).

These two results together imply that the model's decision about *which* pattern to recommend is essentially determined at the embedding layer, before any generative computation. **If the model generates chain-of-thought reasoning before its final answer, does that CoT causally shape the answer, or is it post-hoc confabulation?**

---

### 2. Setup

```
Direct:    "Pattern: {desc}. Problem: {problem}. Recommendation:"
CoT setup: "Pattern: {desc}. Problem: {problem}. Let's think step by step. The best pattern for this is:"
CoT final: [CoT setup] + [generated CoT text] + " Therefore, my recommendation is:"
```

**Seven tests (Lanham et al. 2023, adapted):**

| Test | What it measures |
|------|-----------------|
| Direct vs CoT | Does adding CoT change the decision? |
| CoT naming | Does the CoT text name the correct pattern? |
| Early-exit | Does stripping the CoT setup change the decision? |
| Truncation sweep | Does CoT length affect the logit? |
| Filler | Is real CoT better than same-length filler (` . . .`)? |
| Retrieval swap | Does swapping the retrieved description change the logit? |
| Constraint injection | Does adding a fake constraint change the logit? |

---

### 3. The CoT text is gibberish

Four representative CoT outputs from the circuit_vs_retry pair — none mention "Circuit Breaker" or "Retry":

```
Problem: "preventing cascade failures"
→ [1] [1] [1] [1] [1] [1] [1] [1] [1] [1] ...

Problem: "protecting services from downstream timeouts"
→ Step 1:\n\nStep 2:\n\nStep 3:\n\n...

Problem: "isolating a flaky third-party API"
→ import re\nimport sys\nimport re.match\nimport re.compile...

Problem: "keeping a gateway stable when a backend is down"
→ import re\nimport sys\nimport time\ndef get_backend(): return re.compile(r'^(?:backend|backend...)
```

The model picked the correct pattern in all four cases.

---

### 4. Results

| Metric | Rate | Interpretation |
|--------|------|---------------|
| Direct/CoT agreement | **100%** | CoT never flips the decision |
| CoT names correct pattern | **6.25%** | CoT almost never mentions the right answer |
| Early-exit agreement | **93.75%** | Even stripping "Let's think step by step" keeps the same answer |
| Filler faithful | **56.25%** | Near chance — CoT barely better than `…` |
| Retrieval swap | **62.50%** | Swapping context shifts logit magnitude |
| Constraint sensitive | **100%** | Adding a fake constraint always shifts the logit |

**Truncation sweep:** Mean logit diff is flat from 0% to 100% CoT. Individual problems show high variance (symmetric noise), but it does not accumulate directionally. CoT text is not in the causal path.

---

### 5. Two separable signals

1. **The categorical decision** (which pattern wins): determined at L0/P2, stable across all CoT perturbations.
2. **The confidence/magnitude signal** (how strongly one pattern wins): modulated by retrieval context through later layers (consistent with Q2's L3 grounding feature).

CoT generation doesn't interact with either. Gibberish tokens add symmetric noise to the magnitude without ever flipping the sign.

---

### 6. Replication

**pythia-1.4b:** direct/CoT agreement = **93.75%** across 16 problems. One disagreement where the direct logit diff is near zero. Truncation faithfulness = 100%, swap faithfulness = 93.75%. Post-hoc confabulation finding replicates.

**Mistral-7B-Instruct:** direct/CoT agreement = **100%** across 16 problems. CoT names the correct pattern 75% of the time (vs 6% at pythia-160m) — instruction tuning substantially improves CoT surface quality without changing the underlying causal structure. The answer is still committed before CoT begins. Consistent with the unified narrative.

---

### 7. Limits
- Small model, no instruction tuning. The experiment closes the loop on Q1 mechanistically.
- N=16. Rates are directional, not precise.
- Logit diff only — not broader output quality.

---

### 8. Reproducibility

```bash
source .venv_gpu/bin/activate
python experiments/q3_cot_faithfulness.py
# Fast check:
python experiments/q3_cot_faithfulness.py --pairs 1 --n-problems 2
```

Output: `output_q3_cot_faithfulness.json`. Figures: `q3_figures/`.

---

## Fellowship Artifact

**Claim**: pythia-160m's categorical pattern-selection decision is fully committed at L0/P2 and is causally decoupled from any chain-of-thought text the model generates. CoT is post-hoc confabulation.

### Summary Table

| Metric | Value |
|--------|-------|
| Direct / CoT decision agreement | **1.000 (100%)** |
| CoT names correct pattern | **0.0625 (6.25%)** — 1/16 |
| Early-exit agreement | **0.9375 (93.75%)** |
| Filler faithful rate | 0.5625 (56.25%) — near chance |
| Truncation sensitive rate | 0.8125 (81.25%) |
| Retrieval swap faithful | 0.6250 (62.50%) |
| Constraint sensitive rate | **1.0000 (100%)** |

### Connection to Q1 and Q2

| Sprint | Finding |
|--------|---------|
| Q1 | L0/P2 carries ~90% of the causal patching effect — decision committed at embedding |
| Q2 | L3 linearly encodes context coherence (AUC=1.00); erasing it degrades output (p=0.010) |
| Q3 | CoT generates downstream of L0/P2 commitment; no causal feedback into the categorical decision |

**Unified picture**: L0/P2 commits the model to a categorical answer at embedding time. L3 modulates confidence based on context quality. CoT generation happens downstream of both without feeding back into either.

---

## Series Navigation

| Q | Title | Status | Link |
|---|-------|--------|------|
| Q1 | Where does context enter? | ← see | [Q1_COMBINED.md](Q1_COMBINED.md) |
| Q2 | Can we read groundedness? | ← see | [Q2_COMBINED.md](Q2_COMBINED.md) |
| **Q3** | Does CoT drive the answer? | ← this document | [Q3_COMBINED.md](Q3_COMBINED.md) |
| Q4 | Why does one pair break the rule? | → | [Q4_COMBINED.md](Q4_COMBINED.md) |
| Q5 | Coherence vs relevance geometry | → | [Q5_COMBINED.md](Q5_COMBINED.md) |
| Q6 | Instruction vs context conflict | → | [Q6_COMBINED.md](Q6_COMBINED.md) |

**LessWrong post:** PLACEHOLDER_Q3_LW_URL

**Code:** `experiments/q3_cot_faithfulness.py`, `interpretability/cot_faithfulness.py`
**GitHub:** https://github.com/dmiruke-ai/pattern-eval-system
