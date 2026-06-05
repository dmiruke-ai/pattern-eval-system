# Can You Read "Did the Model Use Its Context?" From a Single Layer? A Probing and Steering Sprint

**Short version:** I trained per-layer logistic regression probes on pythia-160m to distinguish "retrieved context present and coherent" from "same-length garbled tokens." The first result looked clean — AUC=1.00 from layer 1, shuffled labels at chance — and was wrong. The grounded prompts were 4× longer than the ablated ones. After fixing that with a length-matched garbled control, the real result is: L0=0.500 (chance), L1=0.829, L3=1.000. Causal validation via steering shows erasing the L3 probe direction degrades grounded output (p=0.010, dose-response); injecting it into garbled prompts does nothing. The asymmetry is interpretable. The L3 direction also classifies as an "instruction" feature — steerable but not logit-lens decodable — under the framework in arXiv:2604.02608.

The confound story is at least as useful as the finding.

---

## The question

The Q1 experiment ([companion post](PLACEHOLDER_Q1_LW_URL)) located the *causal* entry point of retrieved context: L0/P2, the pattern-name token embedding. That's a patching experiment — it tells you where a specific intervention lands.

A related but different question: **can you read "does this prompt contain coherent retrieved context?" from the residual stream at a single layer?** If yes, at what layer does that feature emerge, and is it causally active downstream or just passively present?

This matters beyond the toy setting. If models linearly encode "I have coherent context to work from" as an early feature, that feature is a candidate for faithfulness monitoring — a probe running on L3 activations could in principle flag "this model is about to generate without reliable grounding" before you see the output. Whether such a probe would be useful in practice depends on whether the feature is causally upstream of behaviour, not just correlated with the input.

---

## The dataset I built, and the confound I missed

For each of the 21 patterns in my library, I generated 5 problem prompts and two conditions:

- **Grounded**: full pattern description in the prompt — name, components, constraints — roughly 60 tokens before the problem statement.
- **Ablated**: just the problem statement, no pattern context — roughly 15 tokens.

Both conditions end with the same suffix (`... key components needed are:`), so the final token is identical across conditions. After filtering grounded examples where the model didn't reference any pattern components in its completion, I had 187 examples (82 grounded, 105 ablated).

**First probe result:**

| Layer | Real AUC | Shuffled AUC |
|-------|----------|--------------|
| 0 | 0.500 | 0.500 |
| 1 | **1.000** | 0.389 |
| 2–11 | 1.000 | 0.30–0.44 |

That looks excellent: jump from L0=0.5 to L1=1.0, shuffled labels at chance throughout. Clean mechanistic finding about attention aggregation. I almost wrote it up.

Then I noticed that grounded prompts are roughly 4× longer than ablated ones. By L1, the attention mechanism has aggregated either ~60 tokens of pattern-rich context or ~15 tokens of bare problem text. The linearly separable feature is *prompt length and structure*, not "retrieval is present and coherent." The AUC=1.0 result is real but it's not answering my question.

This is the canonical probing pitfall: a probe succeeds at a task that correlates with your concept without being about it. I should have checked the token count distribution before getting excited.

---

## The fix: garbled context (Sprint 2A.5)

For each (pattern, problem) pair, the garbled condition:
1. Tokenizes the grounded context block
2. Samples the same number of token IDs from a pool drawn from every *other* pattern's context
3. Decodes and concatenates with the unchanged problem and suffix

Result: mean |Δtokens| per pair = 0.93, max = 3, exact-match rate = 27%. Mean lengths: grounded 68.6 tokens, garbled 69.0 tokens. The 4× length gap is gone. The garbled condition looks structurally identical to the grounded condition — same format, same length — but is semantically empty: real tokens, no coherent content.

**Corrected probe result:**

| Layer | Real AUC | Real acc | Shuffled AUC |
|-------|----------|----------|--------------|
| 0 | 0.500 | 0.553 | 0.500 |
| 1 | **0.829** | 0.763 | 0.529 |
| 2 | 0.969 | 0.789 | 0.457 |
| 3 | **1.000** | 0.947 | 0.389 |
| 4–11 | 1.000 | 1.000 | 0.30–0.45 |

Three things that give me confidence this is real:

**L0 = chance.** The final ":" token has the same embedding regardless of whether the preceding 60 tokens are coherent or garbled — the token-level representation has no knowledge of sequence coherence. AUC=0.500 is the expected result and it's there.

**L1 drops from 1.0 to 0.83.** The exact amount of the drop expected from removing the length confound. What's left at 0.83 is the signal from a single attention pass over length-matched inputs that differ only in semantic coherence.

**Shuffled control at chance throughout.** If there were any accidental linear leak in the residual stream, the shuffled labels would exploit it. They don't.

![Probe AUC by layer (left): chance at L0, 0.83 at L1, 1.00 from L3. Causal validation (right): erasing the L3 direction degrades grounded output (p=0.010, dose-response); injecting into scrambled prompts has no effect.](figures/diagram2_q2_probing.png)

---

## What the probe is detecting

The most parsimonious reading: pythia-160m linearly encodes "the context block is coherent retrieved content vs. same-length garbled tokens" as a direction that becomes readable at L1 and saturates by L3.

"Linearly readable" is doing real work here. The probe shows that a *direction* in the residual stream separates the two conditions. It doesn't imply the model uses that direction, or that it corresponds to a monosemantic feature, or that it would generalise to other notions of "coherent context." That's what the causal validation is for.

One limit worth naming: the garbled condition is gibberish-but-structured (real tokens, wrong pattern). A harder test — "context for a different real pattern applied to the same problem" — would test whether the feature is "context is semantically coherent with this task" rather than "context is real text." I ran that test later; results in the limits section.

---

## Causal validation: steering (Sprint 2D)

I extracted the unit-normed L3 probe direction `w = probe.coef_[0] / ||probe.coef_[0]||` and ran two interventions on 20 examples per class. Both interventions modify the L3 residual at the last prompt token before generation.

Score: count of pattern component names in the 40-token completion. Grounded baseline = 2.30 components/completion; garbled baseline = 0.15.

**Grounded → garbled (subtract α·w):**

| α | Steered mean | Δ from baseline | p (Wilcoxon) |
|---|---|---|---|
| 10 | 1.95 | −0.35 | 0.071 |
| 20 | 1.80 | **−0.50** | **0.031** |
| 40 | 1.55 | **−0.75** | **0.010** |

Clean dose-response. Two of three α values hit significance. Erasing the probe direction from grounded prompts causally suppresses component-referencing behaviour — the model stops using its retrieved context.

**Garbled → grounded (add α·w):**

| α | Steered mean | Δ from baseline | p (Wilcoxon) |
|---|---|---|---|
| 10 | 0.20 | +0.05 | 0.49 |
| 20 | 0.25 | +0.10 | 0.34 |
| 40 | 0.20 | +0.05 | 0.49 |

Null at every α.

---

## Why the asymmetry makes sense

Erasing the coherence direction suppresses grounded behaviour. Injecting it into garbled prompts does nothing. Two readings that are both probably true:

**Floor effect and missing content.** Garbled completions start at ~0.15 component references — there's barely anything to suppress. More importantly, adding a "context is coherent" signal to a gibberish prompt doesn't supply actual pattern information. The model would need the real content to reference components, not just a signal that content exists.

**The feature is necessary but not sufficient.** The probe direction encodes something like a prerequisite for grounded behaviour — "I have coherent context to work from" — but coherent behaviour also requires the content itself. Injecting the prerequisite signal without the content can't create what's missing.

Both predict the same experimental result. I think the asymmetry is the right thing to find: "you can disrupt grounding by erasing a linear feature, but you can't create grounding by injecting that feature into gibberish" is a sensible causal story that says something real about how the feature functions.

---

## What kind of feature is this? (Sprint 2E-3)

The steering result tells us the L3 probe direction is causally active. It doesn't say what *kind* of representation it encodes. Is it a vocabulary-level prediction (pointing toward specific tokens in the unembedding space)? Or something more abstract?

I applied the steerability-decodability framework ([arXiv:2604.02608](https://arxiv.org/abs/2604.02608)), which classifies latent directions along two axes:
- **Steerable**: adding/subtracting the direction causally changes behaviour (confirmed above)
- **Logit-lens decodable**: projecting through the final LN + unembedding matrix produces a coherent vocabulary distribution

I projected the garbling direction (−w_L3) through LN + W_U and looked at the top-5 tokens:

| Rank | Token |
|------|-------|
| 1 | `' colour'` |
| 2 | `'led'` |
| 3 | `" '"` |
| 4 | `" '"` |
| 5 | `' hunger'` |

No semantic coherence. Decoded-distribution spread = 1.14 nats (roughly uniform). **Not decodable.**

**Classification: Steerable + Not Decodable → "instruction" or "control" feature.**

The L3 retrieval-coherence direction appears to be a categorical control signal — "proceed as if context is grounded / don't" — rather than a semantic prediction. This is consistent with the garbled→grounded null: injecting a coherence instruction into gibberish doesn't synthesise the missing content, because the signal is a gate, not a substitute for what's behind it.

Code: `experiments/q2_steerability_decodability.py`. Output: `output_q2_steer_decode.json`.

---

## Limits

**Garbled ≠ wrong retrieval.** I ran the harder test: replacing the garbled condition with a *different* pattern's real context applied to the same problem — the "coherent but irrelevant" (CBI) condition. The L3 probe drops from AUC=1.00 (garbled) to 0.29 (CBI). The curve recovers to a plateau of 0.71 at L7. The L3 feature is a coherence gate (real text vs noise), not a relevance gate; a partial relevance signal exists at L5–L7 but is substantially weaker. This refines the Q2 finding rather than invalidating it: the model tracks "context is real text" at L3 and "context partially matches this task" at L7, but has no clean "retrieved context is correct" feature at any single layer. Script: `experiments/q2_coherent_irrelevant.py`.

**Single final token.** All activations collected at the last prompt token (`:`) before generation. Probing mid-prompt positions might reveal a richer picture — particularly for the L1/last unattributed peak from Q1.

**Pythia-160m only.** The Q1 result was scale-invariant at 410m; whether the L3 saturation point shifts proportionally (to ~L6 in a 24-layer model) is an open question.

**LR probe only.** Logistic regression at C=1.0, with a shuffled-label control. I didn't run a layer-blind probe control (testing random untrained directions). The gap between real and shuffled is large enough I don't think this matters, but it's a loose end.

---

## Reproducibility

All code and data in [pattern-eval-system](https://github.com/dmiruke-ai/pattern-eval-system) (`master`).

| Script | What it does | Runtime (CPU) |
|---|---|---|
| `experiments/q2_build_dataset_lenmatched.py` | Builds grounded + garbled dataset | ~20 min |
| `experiments/q2_collect_activations.py` | Captures resid_pre × layer for all examples | ~5 min |
| `experiments/q2_train_probes.py` | Per-layer LR probes + shuffled control | < 1 min |
| `experiments/q2_steer.py` | Steering vector causal validation | ~16 min |
| `experiments/q2_steerability_decodability.py` | Steerability-decodability classification | < 1 min |

Full pipeline:

```bash
source .venv/bin/activate
python experiments/q2_build_dataset_lenmatched.py
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json
python experiments/q2_train_probes.py
python experiments/q2_steer.py
python experiments/q2_steerability_decodability.py
```

Raw outputs: `output_q2_dataset_v2.json`, `output_q2_probe_results_v2.json`, `output_q2_steering.json`, `output_q2_steer_decode.json`. Activation arrays (~6.6 MB NPZ) are gitignored but regenerate from the dataset script.

![What a reviewer should see in 2 minutes: hook → 3 findings → reproduce. Target README layout for the series.](figures/demo_A_readme_target.png)

---

## What I would do next

**Layer 1 mechanism.** L1 achieves AUC=0.83 after a single attention pass. Path patching from the last token at L1 would show which source positions L1 attends to when it constructs the coherence feature — does it read the pattern-name token (consistent with Q1's L0/P2 finding) or aggregate the full context block?

**Scale to pythia-410m.** The Q1 locus was scale-invariant; whether the L3 saturation point shifts or stays is worth knowing.

**Q3: CoT faithfulness.** Q1 located the committed decision at L0/P2. Q2 shows L3 is an upstream coherence gate. If chain-of-thought is generated downstream of both, the prediction is that CoT text should be causally irrelevant to the categorical answer. Q3 tests that prediction directly — see the companion post.

Sceptical readings very welcome, especially on the garbled→grounded null interpretation.
