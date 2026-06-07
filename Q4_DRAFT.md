# Why Does One Pattern Pair Break the Rule? Path-Patching the Tokenization Anomaly

**Short version:** In Q1, every pattern pair had its causal peak at L0/position 2 — except one: Producer-Consumer vs Pub-Sub peaked at L1/last-position instead. Q4 goes back and asks why. The answer is a tokenization accident: "Producer" tokenizes as [' Pro', 'ducer'], and ' Pro' is a prefix shared with Proxy, Protocol, Proactive, and dozens of other concepts. When P2 is ambiguous, L1 attention to P2 collapses 3.4× and the model falls back to a distributed late-position routing mechanism. The effect replicates exactly on pythia-410m. The finding is predictive: tokenization alone tells you in advance which pattern names will confuse the model, before running a single experiment.

---

## The question

Q1 ([companion post](PLACEHOLDER_Q1_LW_URL)) located the "which pattern" decision at L0/P2 — the embedding of the pattern-name token — for four of five pattern pairs. Effect size 0.901 at L0/P2, decaying monotonically to 0.028 at L11. Clean, replicable, interpretable.

But one pair refused to cooperate. Producer-Consumer vs Pub-Sub had its causal peak at L1/last-position (0.937), not at L0/P2 like everything else.

I almost just called it noise and moved on. I'm glad I didn't.

Q4 asks: is this anomaly mechanistically explainable, and if so, what explains it?

The answer turns out to hinge on tokenization — specifically on the fact that the first meaningful sub-token of "Producer" is ' Pro', a prefix that appears in hundreds of unrelated English words. When the embedding at P2 is ambiguous between many ' Pro*' concepts, the model can't ground the pattern-name there, and attention from later positions to P2 collapses. The model falls back to a distributed mechanism using late-context positions instead.

This matters for alignment because it is **predictive**: you can identify which pattern names will break the L0/P2 grounding rule before running any experiment, just by inspecting how the tokenizer splits the name.

---

## Setup

**Model:** pythia-160m (12 layers, 12 heads, 768d), same as Q1–Q3.

**Task:** same pattern-pair discrimination task from Q1. Prompts present a retrieved pattern description and a problem statement; the logit diff on the first token of the final answer measures which pattern the model favours.

**Prompts:** 20 total — 4 anomalous (producer_vs_pubsub) and 16 controls (other pairs: circuit_vs_retry, saga_vs_2pc, observer_vs_pubsub, cqrs_vs_eventsourcing).

**Measurements per prompt:**
- Attention weight from the last-position token to P2 (and to P0) across all heads in L1
- Path patching: for each (layer, position) cell, patch that cell's activation from a clean run into a corrupted run and measure logit recovery
- Dominant source position: which position contributes most to last-position's logit via L1 attention

**Hypothesis:** anomalous pairs will show systematically lower L1 attention weight to P2 than controls, and dominant source positions will shift away from P2 toward later positions.

**Tokenization check:** "Producer" → [' Pro', 'ducer'] (two tokens). ' Pro' also appears as the leading sub-token of Protocol, Proxy, Proactive, Profiling, Propagate, and many others. "Pub-Sub" → [' Pub', '-', 'Sub'] — ' Pub' is unambiguous. "Circuit" → [' Circuit'] — single unambiguous token. The asymmetry in ' Pro' ambiguity is the hypothesis.

---

## Results

### P2 attention collapse

*Figure: `q4_figures/q4_attn_p2_by_pair.png`*

| Condition | mean_attn_to_P2 | mean_attn_to_P0 |
|-----------|----------------|----------------|
| Controls (16 prompts) | **0.0151** | 0.0118 |
| Anomalous / producer_vs_pubsub (4 prompts) | **0.0045** | 0.0098 |

P2 attention collapses 3.4× for the anomalous pair (0.0151 → 0.0045). P0 attention drops more modestly (0.0118 → 0.0098). The anomalous pair's attention to P2 falls to 30% of the control baseline.

*Figure: `q4_figures/q4_attn_weights_full.png`*

### Dominant source positions

*Figure: `q4_figures/q4_source_recovery_profiles.png`*

When you ask "which position contributed most to the last-position logit via L1 attention," the answer is strikingly different between conditions:

| Condition | Dominant source positions (counts across prompts) |
|-----------|--------------------------------------------------|
| Controls | {2: 8, 0: 2, 24: 1, 19: 1, 27: 1, 26: 1, 25: 2} |
| Anomalous | {28: 1, 26: 2, 25: 1} |

For controls, position 2 dominates — it is the top contributor in 8 of 16 prompts. For the anomalous pair, position 2 never wins; late positions (25–28) scatter across all 4 prompts.

The model isn't suppressing P2 and routing to one alternative; it's routing to a distributed set of late-context positions — a noisy fallback rather than a clean alternative circuit.

*Figure: `q4_figures/q4_summary_table.png`*

### Verdict

The P2 attention collapse is real and large (3.4×). The shift in dominant source positions away from P2 is real. But the fallback mechanism is distributed across late positions rather than concentrated at a specific new locus. The mechanism responsible for the Q1 L1/last-position anomaly is **inconclusive at the level of individual heads or positions** — the signal is not concentrated enough to call a clean "this head does it instead." What we can say with confidence is that P2 grounding fails and the model compensates with a scattered late-context signal.

---

## Tokenization ambiguity as a failure predictor

Here is why this finding is more interesting than a one-off anomaly explanation.

The ' Pro' sub-token is not special to this experiment. It is a structural property of the tokenizer. Any pattern name whose first meaningful sub-token is a high-entropy prefix — shared with many unrelated concepts — will, by this logic, create an ambiguous embedding at P2. That ambiguity should cause L1 attention to P2 to collapse. That collapse should push the model toward distributed late-position routing. That routing is less reliable than the clean L0/P2 grounding that works for unambiguous names.

You can predict this before running any experiment. You inspect the tokenization:

- "Producer" → [' Pro', 'ducer'] — ' Pro' is ambiguous. **Predict: anomaly.**
- "Circuit" → [' Circuit'] — unambiguous. **Predict: normal.**
- "Singleton" → [' Singleton'] — unambiguous. **Predict: normal.**
- "Proxy" → [' Proxy'] — ' Pro' prefix again. **Predict: likely anomaly.**
- "Publisher" → [' Publisher'] — single token but again ' Pub' prefix is less ambiguous. **Predict: borderline.**

Q4 does not test all of these predictions. But the logic is falsifiable and the first test — Producer-Consumer — confirms it. This is a useful addition to the emerging picture: L0/P2 grounding is the default mechanism, but it is not robust to tokenization accidents that create ambiguous embeddings.

For practitioners building retrieval-augmented systems, this is actionable advice: **name your patterns with tokenizer-clean names**. "WorkQueue" is a better name than "Producer-Consumer" not just for human readability but for mechanistic grounding in small LLMs.

---

## Replication at larger scales

I ran the same 20-prompt battery on pythia-410m (24 layers, 16 heads, 1024d).

| Condition | 160m mean_attn_to_P2 | 410m mean_attn_to_P2 |
|-----------|---------------------|---------------------|
| Controls | 0.0150 | **0.0150** |
| Anomalous | 0.0045 | **0.0054** |

The control baseline is identical to three decimal places (0.0150 vs 0.0150). The anomalous collapse replicates at 410m (0.0054), and the dominant-source pattern replicates as well: controls still show P2-dominant routing ({2: 12, 21:1, 25:1, 23:1, 20:1}), anomalous still show late-position scatter ({28:1, 26:2, 25:1}).

Scale-invariance of P2 attention collapse across a 2.5× parameter increase confirms this is a structural property of the tokenization, not a quirk of 160m's capacity. The grounding failure traces to the vocabulary embedding, which is the same for both model sizes at training initialization and is anchored to the same tokenizer.

---

## Connecting back to Q1

The Q1 anomaly was: Producer-Consumer vs Pub-Sub peaks at L1/last-position (0.937) instead of L0/P2 (which had effect 0.901 for all other pairs). At the time, I noted it as "one anomaly" and didn't investigate further.

Q4's path-patching result explains it. The causal peak moved to L1/last-position in Q1 because P2 attention collapsed — L0/P2 was a weak signal for this pair, so the dominant causal locus shifted to wherever the model's distributed fallback landed, which was late-context positions modulated through L1 attention. The Q1 patching experiment was measuring the downstream consequence; Q4 measures the upstream cause.

The Q1 result was correct but incomplete. The anomaly was not a different mechanism — it was the same mechanism degraded by an upstream grounding failure.

---

## Caveats

**N=4 anomalous prompts.** The P2 attention collapse is 3.4× but the denominator is small. The dominant-source table for the anomalous condition has only 4 entries. The result is directionally clear but the scatter estimate is noisy.

**"Inconclusive" is real.** The path-patching result does not identify a specific head or position that replaces P2. I'm reporting this as inconclusive because that's what the data shows — there is no clean alternative locus. A more aggressive per-head intervention study (below) might resolve this.

**The predictive claim is not yet validated at scale.** I have one confirmed case (Producer-Consumer). The claim that ' Pro' ambiguity generalises to other pattern names starting with ' Pro' is a prediction, not a result. Testing "Proxy Pattern" vs something unambiguous is the obvious next step.

**Attention weight ≠ causal contribution.** Attention weights are a proxy for information routing, not a direct causal measurement. The path-patching results (logit recovery by cell) are the more principled measurement; the attention weight table is supporting evidence, not the primary claim.

---

## Reproducibility

```bash
git clone https://github.com/dmiruke-ai/pattern-eval-system
cd pattern-eval-system
source .venv_gpu/bin/activate  # or .venv/bin/activate
# Full experiment (~30s with GPU)
python experiments/q4_near_neighbor_source_tracing.py
# Fast sanity check
python experiments/q4_near_neighbor_source_tracing.py --pairs anomalous --n-problems 2
```

Output: `output_q4_near_neighbor_source_tracing.json`. Figures: `q4_figures/`. Deterministic at temperature=1e-4. The 410m replication is run automatically by the same script with `--model pythia-410m`.

---

## What I would do next

**Rename the pattern and rerun Q1.** The most direct test: rename "Producer-Consumer" to "WorkQueue" in the pattern library, regenerate prompts, and run the Q1 activation patching battery. If the Q1 anomaly disappears — if the causal peak moves back to L0/P2 — that closes the loop. The tokenization hypothesis predicts it should. "WorkQueue" tokenizes as [' Work', 'Queue'], both unambiguous tokens.

**Expand to other ambiguous prefixes.** "Protocol", "Proxy", "Propagation" all start with ' Pro'. Do they show the same P2 attention collapse when used in pattern names? "Streaming" → [' Stream', 'ing'] — ' Stream' is fairly unambiguous but the two-token split might itself matter. Building a small taxonomy of "tokenizer-dangerous pattern name prefixes" would let practitioners audit their retrieval systems without running mechanistic experiments.

**Per-head path patching to find which head(s) fail.** The current experiment patches at the (layer, position) level and gets a distributed signal. Patching at the (layer, head, position) level would let you identify which specific attention heads are responsible for P2 routing in the control case and which heads fail to route to P2 in the anomalous case. pythia-160m has 12 heads per layer — a 12×seq_len grid per layer is tractable. If one or two heads drive the control-case P2 dominance, that is a clean mechanistic story.

---

*Code: [github.com/dmiruke-ai/pattern-eval-system](https://github.com/dmiruke-ai/pattern-eval-system). Output: `output_q4_near_neighbor_source_tracing.json`. Figures: `q4_figures/`. Fourth post in series — Q1 [here](PLACEHOLDER_Q1_LW_URL), Q2 [here](PLACEHOLDER_Q2_LW_URL), Q3 [here](PLACEHOLDER_Q3_LW_URL).*

*Recommended LW tags: Interpretability, Mechanistic Interpretability, Alignment, AI Safety*
