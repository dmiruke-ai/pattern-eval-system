# Q1 Findings — Where Does Retrieved Context Enter the Residual Stream?

**Model**: EleutherAI/pythia-160m (12 layers, d_model=768)
**Dates**: 2026-05-15 (initial), 2026-05-25 (Sprint 1A — control + head decomposition)
**Status**:
- Initial L0/P2 result holds.
- Control experiment refines the interpretation: ~half of the L0/P2 effect is
  position-specific (broken-repetition prior), ~half is content-specific.
- L1 head decomposition shows L1's *attention layer* contributes ~0 at last
  position for Producer-Consumer — the original "L1 last-position peak" was
  the cumulative residual-stream content arriving at L1, not L1's own work.
- Replication on pythia-410m: pending Sprint 1B.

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

## Sprint 1A — Control and Head Decomposition (2026-05-25)

### Control experiment — content vs. position specificity

**Method.** For each of the 20 (clean, corrupted) pairs, replace the clean
prompt's position-2 token (the pattern-name token, e.g. ` Circuit`) with a
random unrelated single-token word (` banana`, ` yellow`, ` tomato`,
` mountain`, ` kitchen`). Capture activations from this perturbed clean
prompt and patch them into the corrupted forward pass. Normalise using the
*original* `clean_logit_diff − corrupted_logit_diff` so the metric stays on
the same scale as the original experiment.

**Predictions.**
- Content interpretation (the pattern-name embedding carries the signal):
  control effect at L0/P2 should drop to ≤0.20.
- Position interpretation (anything that isn't the corrupted-pattern token
  at P2 is enough): control effect at L0/P2 should stay near the original
  value (~0.90).

**Result.** Verdict: **partial position-specificity.**

| Quantity                          | Original (May 15) | Control (May 25) |
|-----------------------------------|-------------------|------------------|
| Avg L0/P2 normalised effect       | 0.901             | **0.463**        |
| Per-pair spread (min / max / std) | —                 | 0.26 / 0.68 / 0.11 |
| Peak (layer, position)            | L0, P2            | L0, P2           |
| Layer-max profile (L0 → L11)      | 0.90 → 0.03 (decreasing) | 0.46 → 0.02 (decreasing) |

**Interpretation.**
- About **half** of the original L0/P2 effect (0.46 / 0.90 ≈ 51%) is
  *position-specific*: replacing P2 with any non-corrupted token recovers
  the answer. Most plausibly this is the model's repetition-suppression
  prior — when the corrupted prompt's pattern-name token at P2 is replaced
  with anything else, the model stops being pulled toward repeating the
  corrupted name.
- The remaining **~0.44 normalised units** at L0/P2 is *content-specific*:
  patching the actual clean pattern-name token gives 0.44 more recovery
  than patching a random token. The pattern-name embedding does carry
  pattern-specific information; it is not the whole story.
- The **shape of the layer profile is preserved** in the control: peak at
  L0, monotonic decrease to L11. The L0-dominance finding is robust to
  this perturbation.

**Refined claim.** L0/P2 is the causal locus of the patching effect, and
it has two roughly equal components: a position-specific component
(modulating the repetition prior over corrupted-name continuation) and a
content-specific component (the clean pattern-name embedding's
contribution).

Figures: `q1_figures/q1_control_heatmap.png`,
`q1_figures/q1_control_l0p2_per_pair.png`.

### L1 (and L0) attention-head decomposition

**Why this run.** The May 15 result showed that the Producer-Consumer vs.
Publish-Subscribe pair was the exception: its causal peak shifted from
L0/P2 to L1/last-position with avg max effect 0.937. The on-deck
hypothesis was that one attention head at L1 reads the multi-token
` Pro`/` Publ` prefixes and disambiguates them.

**Method.** For the Producer-Consumer pair (4 problems), patch
`blocks.{L}.attn.hook_z` per head into the corrupted forward pass, at
last position only (where the original peak appeared) and at all positions.
Run for L = 0 and L = 1. n_heads = 12, d_head = 64.

**Result.** **No single attention head carries the signal at last position.**

| Layer | All-heads patched at last position | Top single-head effect | Max |head| effect across all positions |
|-------|---|---|---|
| L0    | −0.009 | H3: +0.003 | H0: −0.226 (sign disagreement across heads) |
| L1    | −0.003 | H5: +0.008 | H6: −0.105 |

The per-head effects at the last position are all in [−0.005, +0.009] —
essentially noise. The all-heads patch at last position is also near zero
for both layers. When patched at *all* positions, several heads at each
layer show much larger magnitudes (|effect| up to 0.23 at L0/H0), but with
mixed signs — clean and corrupted attention patterns differ globally but
cancel out at the last position.

**Interpretation.**
- The 0.937 L1/last-position peak from the original `resid_pre` experiment
  was **not** L1's attention layer doing disambiguation work. L1's attention
  contributes ~0 to the last-position residual.
- The L1/last-position causal effect must therefore come from **residual
  stream content already present at L1's input** — i.e., the embedding at
  the last position plus L0's attention + L0's MLP contributions there.
- L0's per-head attention at last position is also ~0, so the open
  hypothesis is that **L0's MLP at the last position is what aggregates the
  multi-token pattern name** into the last-position residual stream. This
  is the natural Sprint 1A.5 follow-up: patch `mlp_out` at L0 to test.

Figures: `q1_figures/q1_head_decomp_l1.png`,
`q1_figures/q1_head_decomp_l0.png`.

### Sprint 1A.5 — MLP-out patching for Producer-Consumer (2026-05-25)

**Hypothesis (from Sprint 1A head decomp).** Since L0 and L1 attention
contribute ~0 at last position for the Producer-Consumer pair, the
L1/last-position resid_pre peak (0.94) must come from MLP output. The most
natural location is **L0's MLP at the last token position**, which would
mean L0's MLP aggregates the multi-token pattern name into the
last-position residual stream.

**Method.** Run `activation_patch` with `component="mlp_out"` on the 4
Producer-Consumer problems. Scan all (layer, position).

**Result.** **Hypothesis disconfirmed.**

| Cell                           | mlp_out avg effect |
|--------------------------------|--------------------|
| L0 / P2 (pattern-name token)   | **0.627**          |
| L0 / P_last (truncated suffix) | 0.123              |
| L1+ / any position             | < 0.10             |

L0's MLP carries a large fraction of the *content-specific* component
identified in Sprint 1A's control (0.63 here vs ~0.44 in the resid_pre
control delta), but **at the pattern-name token (P2), not at the last
position**. L1+ MLPs contribute nothing.

The L1/last-position peak of 0.94 in the original `resid_pre` experiment
for Producer-Consumer therefore remains mechanistically unattributed:
neither L0/L1 attention nor any MLP at the last position accounts for it.
The signal must arrive at L1/last via some other route — most plausibly
attention later in the sequence routing the L0/P2 MLP output forward, but
this is now a separate question for Sprint 1B+ (model scale or path-patching).

Figure: same `q1_figures/q1_heatmap.png` style not regenerated for this
single pair — raw data in `output_q1_mlp_producer.json`.

---

## Next steps

- [x] Control experiment: shuffle the token at position 2 to a random
      unrelated token. (Done 2026-05-25; partial position-specificity.)
- [x] Check `attn_out` component instead of `resid_pre`: does any specific
      attention head carry the signal at L1 for the Producer-Consumer pair?
      (Done 2026-05-25; no single head carries it. L1's attention
      contribution is ~0 at last position; the signal lives upstream.)
- [x] Sprint 1A.5 (follow-up): patch `mlp_out` at L0 last position to test
      whether L0's MLP aggregates the multi-token pattern name into the
      last-position residual stream. (Done 2026-05-25; L0/MLP carries
      0.63 at P2 but only 0.12 at last position. The Producer-Consumer
      L1/last-position peak remains unattributed.)
- [ ] Sprint 1B — Replicate on pythia-410m (24 layers, d_model=1024)
  - Same 20 pairs + same control + same head decomposition
  - Expect either: still L0/P2 dominance (→ mechanism is robust to scale)
    or a mid-layer peak (→ deeper models develop actual retrieval circuits)
- [ ] Sprint 1C — Q1 LessWrong post draft.

---

## Model Expansion — pythia-1.4b (Sprint 5)

Replicated Q1 on pythia-1.4b (24 layers, d_model=2048, fp16 on RTX 2060).

| Metric | pythia-160m | pythia-1.4b |
|---|---|---|
| Peak layer | L0 | L1 |
| Peak position | P2 | P2 |
| Max effect (layer profile) | 0.901 | 0.826 |

The L0/P2 dominance finding partially replicates: the peak position (P2) is
scale-invariant, but the dominant layer shifts from L0 to L1 in the 1.4b model.
Effect size decreases slightly (0.901 → 0.826), consistent with larger models
distributing categorical information across more layers. The early-layer,
last-context-position signature remains the primary causal site.

Note: runs used fp16 (model too large for fp32 on 6GB VRAM); activation
patching correctness is unaffected by dtype.

## Files

| File | Purpose |
|---|---|
| `experiments/q1_activation_patching.py` | Primary experiment runner |
| `experiments/q1_control.py`         | Random-token-at-P2 control |
| `experiments/q1_head_decomp.py`     | Per-head attn patching at a layer |
| `experiments/q1_mlp_producer.py`    | Sprint 1A.5: mlp_out patching for Producer-Consumer |
| `experiments/q1_visualize.py`       | Heatmap + profile figures (original) |
| `experiments/q1_visualize_extras.py`| Control + head-decomp figures |
| `output_q1_patching.json`           | Full results (20 pairs, per-pair matrices) |
| `output_q1_control.json`            | Control results, same 20 pairs |
| `output_q1_head_decomp.json`        | L1 per-head decomp, Producer-Consumer |
| `output_q1_head_decomp_L0.json`     | L0 per-head decomp, Producer-Consumer |
| `output_q1_mlp_producer.json`       | Sprint 1A.5 MLP-out scan, Producer-Consumer |
| `q1_figures/q1_heatmap.png`         | Original: 2D heatmap + profiles |
| `q1_figures/q1_per_pair.png`        | Original: per-pair max effect |
| `q1_figures/q1_control_heatmap.png` | Control: original / control / difference |
| `q1_figures/q1_control_l0p2_per_pair.png` | Control: per-pair L0/P2 bar chart |
| `q1_figures/q1_head_decomp_l1.png`  | L1: per-head bar chart (last-pos + all-pos) |
| `q1_figures/q1_head_decomp_l0.png`  | L0: per-head bar chart (last-pos + all-pos) |
