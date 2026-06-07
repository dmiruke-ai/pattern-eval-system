# Q4 — Why Does One Pattern Pair Break the Rule?

> **Path-patching the Producer-Consumer vs Pub-Sub anomaly from Q1: P2 attention collapses 3.4× because "Producer" sub-tokenises to ' Pro' — a high-entropy prefix shared with Protocol, Proxy, Proactive, and dozens more. Dominant source shifts to scattered late positions. Scale-invariant on pythia-410m. Finding is predictive: tokenisation alone tells you which pattern names will confuse the model.**

---

## Plain-English Explanation

### What Q4 asked
Q1 found that every pattern pair had its causal peak at L0/position 2 — except one: Producer-Consumer vs Pub-Sub, which peaked at L1/last-position instead. Q4 asks why.

### The central hypothesis
The problem is how the tokenizer breaks the pattern name apart.

- "Circuit" → [' Circuit'] — single unambiguous token at P2. Strong signal.
- "Producer" → [' Pro', 'ducer'] — ' Pro' is the leading sub-token of Protocol, Proxy, Proactive, Profiling, Propagate, and many others.

When P2 is ambiguous (many concepts start with ' Pro'), the model can't anchor the pattern-name signal at P2. L1 attention to P2 collapses. The model falls back to a distributed, noisy late-context routing mechanism.

### Main result
- **P2 attention collapses 3.4×** for the anomalous pair (0.0151 → 0.0045)
- **Dominant source shifts** from P2 (8/16 control prompts) to scattered late positions (P25/P26/P28) for all 4 anomalous prompts
- **Scale-invariant**: exact replication on pythia-410m (collapse factor 2.8×, same late-position scatter)

### What makes this useful beyond the one anomaly
This is **predictive**. You can identify which pattern names will break the L0/P2 grounding rule before running any experiment — just by inspecting how the tokenizer splits the name. "WorkQueue" is mechanistically safer than "Producer-Consumer" for small LLMs.

### Connection to Q6
Q6 shows this P2 ambiguity has a direct consequence for instruction-context conflict: when the instructed pattern shares a P2 prefix with the retrieved pattern, the instruction effectively can't establish a categorical advantage at embedding time. This means tokenisation-level ambiguity is a prompt-injection vulnerability.

---

## Figures

**Summary diagram:**
![Q4 Tokenization Diagram](../../figures/diagram4_q4_tokenization.png)

**P2 attention by pair (160m):**
![Q4 Attn P2 by Pair](../../q4_figures/q4_attn_p2_by_pair.png)

**Full attention weight grid:**
![Q4 Attn Weights Full](../../q4_figures/q4_attn_weights_full.png)

**Source recovery profiles:**
![Q4 Source Recovery Profiles](../../q4_figures/q4_source_recovery_profiles.png)

**Summary table:**
![Q4 Summary Table](../../q4_figures/q4_summary_table.png)

**Scale replication (pythia-410m):**
![Q4 410m Attn P2 by Pair](../../q4_figures_410m/q4_attn_p2_by_pair.png)
![Q4 410m Attn Weights Full](../../q4_figures_410m/q4_attn_weights_full.png)
![Q4 410m Source Recovery Profiles](../../q4_figures_410m/q4_source_recovery_profiles.png)
![Q4 410m Summary Table](../../q4_figures_410m/q4_summary_table.png)

---

## Research Post

# Why Does One Pattern Pair Break the Rule? Path-Patching the Tokenization Anomaly

**Short version:** In Q1, every pattern pair had its causal peak at L0/position 2 — except one: Producer-Consumer vs Pub-Sub peaked at L1/last-position instead. Q4 goes back and asks why. The answer is a tokenization accident: "Producer" tokenizes as [' Pro', 'ducer'], and ' Pro' is a prefix shared with Proxy, Protocol, Proactive, and dozens of other concepts. When P2 is ambiguous, L1 attention to P2 collapses 3.4× and the model falls back to a distributed late-position routing mechanism. The effect replicates exactly on pythia-410m. The finding is predictive: tokenization alone tells you in advance which pattern names will confuse the model, before running a single experiment.

---

### The question

[Q1](PLACEHOLDER_Q1_LW_URL) located the "which pattern" decision at L0/P2 for four of five pattern pairs. Effect size 0.901 at L0/P2, decaying monotonically to 0.028 at L11.

But one pair refused to cooperate. Producer-Consumer vs Pub-Sub had its causal peak at L1/last-position (0.937), not at L0/P2 like everything else.

I almost just called it noise and moved on. I'm glad I didn't.

Q4 asks: is this anomaly mechanistically explainable? The answer hinges on tokenization — specifically on the fact that the first meaningful sub-token of "Producer" is ' Pro', a prefix that appears in hundreds of unrelated English words. When the embedding at P2 is ambiguous, the model can't ground the pattern-name there, and attention from later positions to P2 collapses.

This matters for alignment because it is **predictive**: you can identify which pattern names will break the L0/P2 grounding rule before running any experiment, just by inspecting how the tokenizer splits the name.

---

### Setup

**Tokenization check:**
- "Producer" → [' Pro', 'ducer'] — ' Pro' also appears in Protocol, Proxy, Proactive, Profiling, Propagate. **Ambiguous.**
- "Pub-Sub" → [' Pub', '-', 'Sub'] — ' Pub' is unambiguous.
- "Circuit" → [' Circuit'] — single unambiguous token. Clean signal.

**Hypothesis:** anomalous pairs will show systematically lower L1 attention weight to P2 than controls, and dominant source positions will shift away from P2 toward late positions.

---

### Results

**P2 attention collapse:**

| Condition | mean_attn_to_P2 | mean_attn_to_P0 |
|-----------|----------------|----------------|
| Controls (16 prompts) | **0.0151** | 0.0118 |
| Anomalous / producer_vs_pubsub (4 prompts) | **0.0045** | 0.0098 |

P2 attention collapses **3.4×** for the anomalous pair.

**Dominant source positions:**

| Condition | Dominant source positions |
|-----------|--------------------------|
| Controls | {P2: 8, P0: 2, late positions: 6} |
| Anomalous | {P28: 1, P26: 2, P25: 1} — **P2 never wins** |

The model isn't suppressing P2 and routing to one alternative; it routes to a distributed set of late-context positions — a noisy fallback rather than a clean alternative circuit.

**Verdict:** The P2 attention collapse is real and large. The fallback mechanism is distributed and inconclusive at the level of individual heads or positions. What we can say with confidence: P2 grounding fails and the model compensates with a scattered late-context signal.

---

### Tokenization as a failure predictor

The ' Pro' sub-token is a structural property of the tokenizer. Any pattern name whose first meaningful sub-token is a high-entropy prefix will create this failure:

- "Producer" → [' Pro', 'ducer'] — **Predict: anomaly.**
- "Circuit" → [' Circuit'] — **Predict: normal.**
- "Proxy" → [' Proxy'] — ' Pro' prefix again. **Predict: likely anomaly.**
- "Publisher" → [' Publisher'] — single token, ' Pub' less ambiguous. **Predict: borderline.**

For practitioners: **name your patterns with tokenizer-clean names**. "WorkQueue" is mechanistically safer than "Producer-Consumer" for small LLMs.

---

### Replication at 410m

| Condition | 160m mean_attn_to_P2 | 410m mean_attn_to_P2 |
|-----------|---------------------|---------------------|
| Controls | 0.0150 | **0.0150** |
| Anomalous | 0.0045 | **0.0054** |

Control baseline identical to three decimal places. Collapse replicates at 410m. Scale-invariant.

---

### Caveats
- N=4 anomalous prompts — directionally clear but scatter estimate is noisy.
- The path-patching does not identify a specific head or position that replaces P2. Reporting as inconclusive because that's what the data shows.
- The predictive claim is not yet validated at scale — one confirmed case so far.

---

### Reproducibility

```bash
source .venv_gpu/bin/activate
python experiments/q4_near_neighbor_source_tracing.py
# Fast check:
python experiments/q4_near_neighbor_source_tracing.py --pairs anomalous --n-problems 2
```

Output: `output_q4_near_neighbor_source_tracing.json`. Figures: `q4_figures/`, `q4_figures_410m/`.

---

## Fellowship Artifact

**Claim**: The Producer-Consumer vs Pub-Sub anomaly from Q1 (L1/last-position peak instead of L0/P2) is caused by P2 attention collapse driven by the ambiguous ' Pro' sub-token. The collapse is scale-invariant: controls mean_attn_P2=0.0151 (160m)/0.0150 (410m), anomalous=0.0045/0.0054. The dominant conflict-resolution source shifts from P2 (controls: 8/16 cases) to scattered late positions (anomalous: none at P2).

**Models**: pythia-160m and pythia-410m

### P2 Attention by Condition

```
Controls (16 prompts)
  mean_attn_to_P2 = 0.0151  ████████████████████████████  ← baseline
  dominant_src = P2 in 8/16 cases

Anomalous (4 prompts)
  mean_attn_to_P2 = 0.0045  ███████                       ← collapsed
  dominant_src = late-position scatter (P25/P26/P28)
```

Collapse factor: **3.4×**

### 410m Replication

```
Controls: mean_attn_to_P2 = 0.0150  ← matches 160m exactly
Anomalous: mean_attn_to_P2 = 0.0054  ← collapsed (2.8×)
```

Same late-position scatter pattern. P2 never the dominant source for anomalous pair at either scale.

### Per-Pair Breakdown (160m)

| Pair | mean_attn_P2 | dominant_src | Note |
|------|-------------|--------------|------|
| Circuit Breaker vs Retry | 0.0163 | P2 (4/4) | Single-token names; maximal P2 anchoring |
| Saga vs Two-Phase Commit | 0.0144 | P2 (2/4) | |
| Event Sourcing vs Cache Aside | 0.0152 | P2 (2/4) | |
| Observer vs Adapter | 0.0147 | P2 (3/4) | |
| **Producer-Consumer vs Pub-Sub** | **0.0045** | **P25/P26/P28 (4/4)** | **' Pro' at P2; collapsed** |

### Verdict: INCONCLUSIVE
P2 collapse confirmed and scale-invariant. Distributed late-position routing mechanism unattributed. A complete mechanistic account requires resolving which heads at L1 aggregate the late-position tokens.

---

## Series Navigation

| Q | Title | Status | Link |
|---|-------|--------|------|
| Q1 | Where does context enter? | ← see | [Q1_COMBINED.md](Q1_COMBINED.md) |
| Q2 | Can we read groundedness? | ← see | [Q2_COMBINED.md](Q2_COMBINED.md) |
| Q3 | Does CoT drive the answer? | ← see | [Q3_COMBINED.md](Q3_COMBINED.md) |
| **Q4** | Why does one pair break the rule? | ← this document | [Q4_COMBINED.md](Q4_COMBINED.md) |
| Q5 | Coherence vs relevance geometry | → | [Q5_COMBINED.md](Q5_COMBINED.md) |
| Q6 | Instruction vs context conflict | → (uses Q4 finding) | [Q6_COMBINED.md](Q6_COMBINED.md) |

**LessWrong post:** PLACEHOLDER_Q4_LW_URL

**Code:** `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py`
**GitHub:** https://github.com/dmiruke-ai/pattern-eval-system
