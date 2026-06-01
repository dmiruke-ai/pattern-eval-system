<!-- POSTING NOTE (2026-05-27)
STATUS: POSTING-READY
GitHub URL: https://github.com/mirdattamir/pattern-eval-system (verified)
Companion post to Q1 LW draft (Q1_LESSWRONG_DRAFT.md). Should be posted after Q1.
Sprint 2E-3 (steerability-decodability) incorporated as §7. All sections consistent with master.
To post: copy from the H1 title below through end of file. No edits needed.
-->

# Can You Read "Did the Model Use Its Context?" From a Single Layer? A Probing + Steering Sprint

*Draft for LessWrong / Alignment Forum. Last updated 2026-05-27.*

**TL;DR.**
- Trained per-layer logistic-regression probes on pythia-160m to distinguish "retrieved context present and coherent" from "same-length garbled tokens" using the residual stream at the final prompt token.
- After fixing a textbook length-confound artifact (initial result: spurious AUC=1.000 from layer 1 for the wrong reason), the **clean result is**: L0=0.500 (chance), L1=0.829, L3=1.000. Shuffled-label control sits at chance throughout.
- Causal validation via steering vector (L3 probe direction): **erasing the direction from grounded prompts degrades component-reference output with p=0.010** (α=40, dose-response); **injecting the direction into garbled prompts does nothing** (p>0.34 at all α). The feature is causally upstream in one direction only.
- The confound story is at least as useful as the finding.
- The L3 probe direction is **steerable but not logit-lens decodable** — it classifies as an "instruction" feature (control signal, not vocabulary prediction) under the steerability-decodability framework of arXiv:2604.02608.

---

## 1. The question

The Q1 experiment (see [companion post](https://github.com/mirdattamir/pattern-eval-system/blob/master/Q1_LESSWRONG_DRAFT.md)) localised *where* retrieved context enters the residual stream: L0/P2, the pattern-name token embedding, with a content/position split of ~50/50. But that's a *causal* question about a specific patching manipulation.

A different question: **can you read "is retrieved context present in this prompt?" from the residual stream at a single layer?** If yes, which layer first encodes it, and is the feature causally active downstream?

This matters for at least one practical reason: if the model linearly represents "I have coherent context to work from" as a feature in early layers, then that feature is a candidate target for faithfulness monitoring. A probe running on L3 activations could, in principle, flag "this model is operating without useful context" before the output is generated.

---

## 2. The dataset — and the confound I built in by accident

**Dataset v1 (Sprint 2A).** For each of the 21 patterns in the library, I generated 5 problem prompts and two conditions:

- **Grounded**: full pattern description (name + components + constraints) in the prompt — ~60 tokens before the problem statement.
- **Ablated**: only the problem statement — ~15 tokens.

Both end with the same suffix (`... key components needed are:`), so the final token is identical. After filtering grounded examples where the model didn't reference any pattern components in its completion, I kept 187 examples (82 grounded, 105 ablated).

**Probe result (v1):**

| Layer | Real AUC | Shuffled AUC |
|-------|----------|--------------|
| 0     | 0.500    | 0.500        |
| 1     | **1.000** | 0.389       |
| 2–11  | 1.000    | 0.30–0.44   |

Jump from L0=0.5 to L1=1.0 with shuffled labels at chance — looks like a clean mechanistic finding about attention aggregation.

**It isn't.** The grounded prompts are ~4× longer than the ablated prompts. By L1, the attention mechanism has aggregated either ~60 tokens of pattern-rich context or ~15 tokens of bare problem text. The trivially linearly separable feature is *prompt length / structure*, not "retrieval is present and coherent." The AUC=1.0 result is real but not the claim I set out to make.

This is the canonical probing pitfall: a probe can succeed at a task that correlates with your target concept without being about it. The fix is a length-matched control.

---

## 3. The fix — garbled context (Sprint 2A.5)

For each (pattern P, problem q), the garbled condition:
1. Tokenizes the grounded context block: `ids = tokenizer.encode("Pattern: {name}. Components: ... Constraints: ...")`
2. Samples `len(ids)` token IDs with replacement from a pool of context-block tokens drawn from every *other* pattern.
3. Decodes and concatenates with the unchanged problem+suffix.

**Result**: mean |Δtokens| per pair = 0.93, max = 3, exact-match = 27%. Mean prompt length: grounded 68.6 tokens, garbled 69.0 — the ~4× length gap is gone.

The garbled condition looks structurally identical to the grounded condition (same format, same length) but is semantically empty — a bag of real tokens with no coherent pattern-description content.

**Probe result (v2):**

| Layer | Real AUC | Real acc | Shuffled AUC |
|-------|----------|----------|--------------|
| 0     | 0.500    | 0.553    | 0.500        |
| 1     | **0.829** | 0.763   | 0.529        |
| 2     | 0.969    | 0.789    | 0.457        |
| 3     | **1.000** | 0.947   | 0.389        |
| 4–11  | 1.000    | 1.000    | 0.30–0.45    |

Three things confirm this is the real finding:

1. **L0 = chance.** With garbled prompts, the final ":" token's embedding is the same whether the context is grounded or garbled — the token-level embedding has no knowledge of sequence coherence. AUC=0.500 is expected and reassuring.

2. **L1 = 0.83, not 1.0.** The drop from the v1 result is exactly what you'd expect: attention at L1 aggregates the prior tokens, and for length-matched prompts, the *structural* separation is gone — only the *semantic* separation (coherent vs garbled) survives. The 0.17 gap between v1 and v2 at L1 was entirely the length confound.

3. **Shuffled control at chance for every layer.** If the probe were exploiting any accidental linear leak in the residual stream, the shuffled labels would also separate. They don't.

*Figure: `q2_figures/q2_auc_vs_layer_v2.png`*

---

## 4. What the probe is detecting

The most parsimonious reading: **pythia-160m linearly encodes "the input context block is coherent retrieved content (vs. same-length garbled tokens)" as a feature that is computed by L1's attention and consolidated by L3.**

"Linearly readable" is the key qualifier. The probe only shows that a *direction* in the residual stream carries the information — it doesn't imply the model uses that direction, or that it corresponds to a monosemantic feature. That's what the causal validation is for.

One important limit: the garbled condition is gibberish-but-structured (real tokens from real pattern descriptions, just wrong ones). The probe might be detecting "context tokens are semantically coherent with this pattern" rather than "any coherent context is present." A harder test — "context for a different pattern applied to the same problem" — is a natural follow-up.

---

## 5. Causal validation — steering (Sprint 2D)

I extracted the unit-normed L3 probe direction `w = probe.coef_[0] / ||probe.coef_[0]||` and ran two steering interventions on 20 examples per class:

- *Grounded → garbled*: subtract α·w from the L3 residual at the last prompt token before generating.
- *Garbled → grounded*: add α·w.

Score: count of pattern component names in the 40-token completion. Baseline for grounded = 2.30, for garbled = 0.15.

### Grounded → Garbled

| α    | Steered mean | Δ from baseline | p (Wilcoxon) |
|------|--------------|-----------------|--------------|
| 10   | 1.95         | −0.35           | 0.071        |
| 20   | 1.80         | **−0.50**       | **0.031** ✓  |
| 40   | 1.55         | **−0.75**       | **0.010** ✓  |

Clean dose-response. Two of three α values significant. Erasing the probe direction from grounded prompts causally suppresses component-reference behaviour — the model stops using its retrieved context.

### Garbled → Grounded

| α    | Steered mean | Δ from baseline | p (Wilcoxon) |
|------|--------------|-----------------|--------------|
| 10   | 0.20         | +0.05           | 0.49         |
| 20   | 0.25         | +0.10           | 0.34         |
| 40   | 0.20         | +0.05           | 0.49         |

Null at all α.

---

## 6. The asymmetry

Erasing the coherence direction suppresses grounded behavior. Injecting it into garbled prompts does nothing.

Two consistent readings:

**1. Floor effect.** Garbled completions start at ~0.15 component references. There is barely any room to suppress. More importantly, adding the "coherence" direction into a gibberish context doesn't supply the missing content — the model would need actual pattern information to reference components, not just a "context is coherent" signal.

**2. The feature is necessary but not sufficient.** The probe direction encodes a prerequisite for grounded behaviour — the model knows context is coherent — but coherent context also requires the right content. Injecting the direction without content can't synthesise what's missing.

Both readings predict the same experimental result. The asymmetry is a property of the mechanism, not an artifact. I think it's the right result to find: "you can break grounding by erasing a linear feature, but you can't create grounding by injecting that feature into gibberish" is a sensible causal story.

---

## 7. What kind of feature is this? (Sprint 2E-3)

The steering result (§5–6) tells us the L3 probe direction is causally active — erasing it disrupts grounded behaviour. But it doesn't say what *kind* of representation the direction encodes. Is it a token prediction (a direction pointing toward specific vocabulary items in the unembedding space)? Or something more abstract?

To answer this I applied the *steerability-decodability* framework ([arXiv:2604.02608](https://arxiv.org/abs/2604.02608)), which classifies latent directions along two axes:

- **Steerable**: adding/subtracting the direction causally changes model behaviour.
- **Logit-lens decodable**: projecting the direction through the final LN + unembedding matrix produces a coherent vocabulary distribution.

A direction that is **Steerable but Not Decodable** is classified as an "instruction" or "control" feature — it modulates downstream computation without encoding a vocabulary-level prediction.

**Steerable**: confirmed in §5 — grounded→garbled, α=40, p=0.010, dose-response.

**Logit-lens decodable**: I projected the garbling direction (−w_L3) through LN + W_U and examined the top-5 tokens:

| Rank | Token |
|------|-------|
| 1 | `' colour'` |
| 2 | `'led'` |
| 3 | `" '"` |
| 4 | `" '"` |
| 5 | `' hunger'` |

No semantic coherence — the direction has no interpretable vocabulary-level meaning. Decoded-distribution spread = 1.14 nats (comparable to uniform). **Not decodable.**

**Classification: Steerable + Not Decodable → "Instruction" feature.**

The L3 retrieval-coherence direction appears to be a categorical control signal ("this context is coherent / proceed accordingly") rather than a semantic prediction. This is consistent with the garbled→grounded null from §6: injecting a "coherence instruction" into gibberish doesn't supply the missing content, because the signal is a prerequisite for using content, not a proxy for the content itself. It also places this feature in the class of subspace representations studied in mechanistic interpretability — distinct from "token-copying" heads or direct logit-lens-visible features.

Code: `experiments/q2_steerability_decodability.py`. Output: `output_q2_steer_decode.json`.

---

## 8. Limits

- **Garbled ≠ wrong retrieval.** The hardest practical failure mode is "the model retrieved an irrelevant document and failed to notice." We ran the harder test: replacing garbled tokens with a *different* pattern's real context applied to the same problem (21 patterns × 5 problems, pairing `pattern[i]` with `pattern[(i+10)%21]`). The L3 probe drops from AUC=1.00 (garbled) to 0.29 (CBI), rising to a plateau of 0.71 at L7. The L3 feature is a coherence gate, not a relevance gate; a partial relevance signal emerges at L5–L7 but is substantially weaker. This refines rather than invalidates the Q2 claim: the model tracks "context is real text" at L3 and "context partially matches this problem" at L7, but has no clean "retrieved context is correct" feature.
- **Single final token.** All activations are collected at the last prompt token (`:` before the model generates). Probing mid-prompt positions might reveal a richer picture — in particular, the L1/last-position unattributed peak from Q1 (the Producer-Consumer anomaly) might show up differently in mid-prompt probing.
- **Pythia-160m only.** The same probe pipeline should run on pythia-410m. The Q1 result was scale-invariant at 410m; it's not clear whether the L3 saturation point would stay at L3 or shift proportionally to depth (~L6 in a 24-layer model).
- **LR probe only.** Logistic regression at C=1.0. I ran a shuffled-label control but not a layer-blind probe control (testing random *untrained* directions). The gap between real and shuffled is large enough that this is unlikely to matter, but it's a loose end.

---

## 9. Reproducibility

All code and data are in [pattern-eval-system](https://github.com/mirdattamir/pattern-eval-system) (`master`).

| Script | What it does | Runtime (CPU) |
|--------|-------------|---------------|
| `experiments/q2_build_dataset_lenmatched.py` | Builds grounded+garbled dataset (v2) | ~20 min |
| `experiments/q2_collect_activations.py` | Captures resid_pre × layer for all examples | ~5 min |
| `experiments/q2_train_probes.py` | Per-layer LR probes + shuffled control | <1 min |
| `experiments/q2_steer.py` | Steering vector causal validation | ~16 min |
| `experiments/q2_steerability_decodability.py` | Steerability-decodability classification (§7) | <1 min |

Raw outputs: `output_q2_dataset_v2.json`, `output_q2_probe_results_v2.json`, `output_q2_steering.json`, `output_q2_steer_decode.json`. Activation arrays (NPZ, ~6.6 MB) are gitignored but regenerate from the dataset script.

The full pipeline can be reproduced with:
```bash
source .venv/bin/activate
python experiments/q2_build_dataset_lenmatched.py
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json
python experiments/q2_train_probes.py
python experiments/q2_steer.py
python experiments/q2_steerability_decodability.py
```

---

## 10. What I would do next

**Coherent-but-irrelevant retrieval (done, 2026-05-31).** Replaced the garbled condition with a different pattern's real context applied to the same problem. L3 probe AUC drops from 1.00 (garbled) to 0.29 (CBI); the curve rises to a peak of 0.71 at L7. The L3 direction is a coherence gate; a partial relevance signal exists at L5–L7 but is substantially weaker. Script: `experiments/q2_coherent_irrelevant.py`; output: `output_q2_coherent_irrelevant.json`.

**Layer 1 mechanism.** L1 achieves AUC=0.83 after a single attention pass. Path patching from the last token at L1 would reveal which source positions L1 attends to when it constructs the coherence feature — does it read the pattern-name token (consistent with Q1's L0/P2 finding), or does it aggregate the full context block?

**Q3: CoT faithfulness.** If the model generates chain-of-thought reasoning about pattern selection that is inconsistent with what the L0 embedding and L3 coherence feature would predict, that's a faithfulness failure. I'm planning an early-exit test and a patching-during-CoT experiment — see the [research plan](https://github.com/mirdattamir/pattern-eval-system/blob/master/RESEARCH_PLAN_2026.md).

Questions and sceptical readings very welcome — especially on whether the garbled→grounded null is really "floor effect + necessary-but-not-sufficient" or whether there's a third explanation I'm missing.
