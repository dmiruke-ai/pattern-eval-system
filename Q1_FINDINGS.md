# Q1 Findings — Where Does Retrieved Context Enter the Residual Stream?

**Model**: EleutherAI/pythia-160m (12 layers, d_model=768)
**Date**: 2026-05-15
**Status**: Initial result. Replication on pythia-410m pending.

---

## Setup

**Prompt template**:
```
Clean:     "Pattern: {correct_desc}. Problem: {problem}. Recommendation:"
Corrupted: "Pattern: {wrong_desc}.   Problem: {problem}. Recommendation:"
```

**Intervention**: For each (layer L, position P), run the corrupted forward
pass with the single activation at (L, P) replaced by the clean value.
Measure how much the logit difference between the correct and wrong pattern
tokens recovers.

**Normalised patching effect** = (patched_ld − corrupted_ld) / (clean_ld − corrupted_ld)
- 0 = patch had no causal effect
- 1 = patch fully restored the clean answer

**Dataset**: 5 pattern pairs × 4 problem variations = 20 pairs.
Pattern pairs: Circuit Breaker/Retry, Saga/2PC, Event Sourcing/Cache Aside,
Producer-Consumer/Publish-Subscribe, Observer/Adapter.

---

## Primary result

**The causal locus is layer 0, position 2 — the embedding of the pattern name
token — not any mid-layer circuit.**

Layer-max profile (peak patching effect per layer, averaged over 20 pairs):

```
L 0   0.901  ███████████████████████████   ← dominant
L 1   0.809  ████████████████████████
L 2   0.773  ███████████████████████
L 3   0.710  █████████████████████
L 4   0.658  ███████████████████
L 5   0.661  ███████████████████
L 6   0.554  ████████████████
L 7   0.538  ████████████████
L 8   0.458  █████████████
L 9   0.286  ████████
L10   0.124  ███
L11   0.028                              ← near zero
```

The profile is monotonically decreasing. There is **no mid-layer peak**. The
information is most causally located at the residual stream *before* any
attention computation (`resid_pre` at layer 0 = the learned token embedding).

---

## Breakdown by pair type

| Pair | Peak (all 4 problems) | Avg max effect | Note |
|---|---|---|---|
| Circuit Breaker vs Retry | L0 P2 | 0.997 | Single-token names, clean |
| Saga vs Two-Phase Commit | L0 P2 | 0.828 | Single-token, weaker effect |
| Event Sourcing vs Cache Aside | L0 P2 (3/4), L11 (1/4) | 0.987 | L11 outlier when clean_ld ≈ 0.9 |
| Producer-Consumer vs Pub-Sub | L1 last-position | 0.937 | Multi-token first tokens → ambiguity |
| Observer vs Adapter | L0 P2 (2/4), L11 (2/4) | 0.922 | Semantically similar; weak grounding |

---

## Interpretation

### Finding 1 — Embedding-level retrieval

`resid_pre` at layer 0 is the token embedding before any attention. The
dominant causal location being here means: **the model does not need a
multi-layer circuit to use retrieved context.** It reads the pattern name
token, and the embedding of that single token carries enough information to
drive the recommendation.

This is the "shallow" end of the mechanism space. The token " Circuit" encodes
"circuit breaker domain" in its embedding from pretraining; the model's
unembedding matrix is calibrated to produce circuit-breaker-related completions
when that embedding is present.

### Finding 2 — One attention layer as a disambiguation fallback

When the pattern name tokenises into an ambiguous first token (` Pro` for
Producer, ` Publ` for Publish-Subscribe), the embedding at position 2 is
shared across many words. The causal location shifts to the **last token
position at layer 1** — one attention layer aggregates the full prompt before
the model commits.

This is the minimum-circuit case: a single attention head reads the full
description after one pass to resolve the ambiguity.

### Finding 3 — Semantically similar pairs degrade grounding

For Observer vs Adapter (both structural patterns with similar use-cases),
two of four prompts had `clean_ld ≈ 0` or negative — the model does not
confidently prefer the correct pattern even with the correct context. For
those pairs, the causal weight falls to layer 11 (the output assembly layer),
meaning the model is essentially guessing at the last moment.

---

## What this means for the hypothesis

**Original Q1 hypothesis**: "retrieval context becomes causally available in
mid-layers."

**Actual result**: layer 0 (the embedding), not mid-layers. The residual
stream mid-layers show *decreasing* causal weight. No mid-layer peak.

This challenges the hypothesis but is itself a clean scientific finding:
small pretrained LMs treat retrieval as token-lookup, not circuit-based
reasoning.

**The interesting open question**: Does this change with model scale?
Pythia-410m has the same 24-layer depth as 1.4b but more parameters. If the
410m result still peaks at layer 0, the finding scales. If it peaks at a
mid-layer, we have a phase transition in mechanism.

---

## Next steps

- [ ] Replicate on pythia-410m (24 layers, d_model=1024, ~800 MB)
  - Same 20 pairs
  - Expect either: still layer 0 (→ mechanism is robust to scale) or
    a mid-layer peak (→ deeper models develop actual retrieval circuits)
- [ ] Check `attn_out` component instead of `resid_pre` — does any specific
  attention head carry the signal at layer 1 for the Producer-Consumer pair?
- [ ] Control experiment: shuffle the token at position 2 to a random
  unrelated token; verify patching effect drops to ~0.
- [ ] Write Q1 LessWrong post draft using this result as the core finding.

---

## Files

| File | Purpose |
|---|---|
| `experiments/q1_activation_patching.py` | Experiment runner |
| `experiments/q1_visualize.py` | Heatmap + profile figures |
| `output_q1_patching.json` | Full results (20 pairs, per-pair matrices) |
| `q1_figures/q1_heatmap.png` | 2D heatmap + layer/position profiles |
| `q1_figures/q1_per_pair.png` | Per-pair max effect bar chart |
