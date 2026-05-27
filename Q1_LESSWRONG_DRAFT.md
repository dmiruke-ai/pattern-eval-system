<!-- POSTING NOTE (2026-05-26)
STATUS: POSTING-READY
GitHub URL verified: https://github.com/mirdattamir/pattern-eval-system (confirmed via `git remote -v`)
All section references, figure paths, and script names are consistent with master branch.
Q2 forward-reference in §10 ("now done through Sprint 2A.5...") is accurate as of 2026-05-26.
To post: copy from the H1 title below through end of file. No edits needed.
-->

# Where Does Retrieved Pattern Context Enter the Residual Stream? A Mech-Interp Sprint on Pythia-160m

*Draft for LessWrong / Alignment Forum. Last updated 2026-05-26.*

**TL;DR.**
- On pythia-160m, activation-patching localises the "retrieved context" signal almost entirely to **L0 / position 2** — the embedding of the pattern-name token. Effect ≈ 0.90 of full clean-vs-corrupted recovery.
- A position-swap control reveals that roughly **half** of that effect is position-specific (breaking a repetition-suppression prior over the corrupted pattern name), and the other half is content-specific. The original "the embedding does it" reading overstated the content half.
- Of the content half, **L0's MLP at the pattern-name token (P2) accounts for ~0.63 of the ~0.44 content-specific component** in the control delta — so the content-specific signal is concentrated in L0's MLP, *not* at the last-prompt position where the answer is read out.
- For one pair (Producer-Consumer vs Pub-Sub), the original peak at **L1 / last position** (effect 0.94) has no proximate cause in any single attention head or MLP at the last position. Open puzzle.
- **Scale-up to pythia-410m (24L, 1024d):** same locus, same magnitude. The dominant locus stays L0–L1; no mid-layer retrieval circuit emerges. The main difference is a much slower decay: 160m is near-zero by L11, while 410m sustains 0.62 at L11 and doesn't reach zero until L22. The content/position split is similar (43/57 at 410m vs 49/51 at 160m). The L1/last unattributed peak persists at both scales.

If those bullets are the whole story for you, you can stop reading; the rest unpacks each one.

---

## 1. Why this question

In a "design-by-retrieval" agent — the kind that retrieves a pattern (or document, or example) and conditions its next action on it — there is a hidden circuit you would like to understand: when the model produces its first downstream token, *where in the model* did the retrieved context actually shape that token? If the answer is "it sits in late-layer features computed by mid-network attention", then steering and constraint enforcement should target those layers. If the answer is "it's just the embedding", then there is no rich circuit to study and steering is fundamentally upstream.

The standard tool for this is activation patching: take a "clean" forward pass with the right context and a "corrupted" forward pass with the wrong context, and substitute clean activations into the corrupted pass cell by cell. Whatever combinations of (layer, position) recover the clean answer are the causal loci.

I ran this on a small model with toy context — pythia-160m on a 5-pattern × 4-problem dataset — partly as an end-to-end mech-interp sprint and partly to set up a scale-comparison against pythia-410m. The headline ended up being more interesting than I expected, in a deflationary way.

---

## 2. Setup

**Prompts.**
```
Clean:     "Pattern: {correct_desc}. Problem: {problem}. Recommendation:"
Corrupted: "Pattern: {wrong_desc}.   Problem: {problem}. Recommendation:"
```

A "pair" is two patterns that solve different problems and whose names tokenize to single first tokens — Circuit Breaker vs Retry, Saga vs Two-Phase Commit, Event Sourcing vs Cache-Aside, Producer-Consumer vs Publish-Subscribe, Observer vs Adapter. Five pairs × four problem variants = 20 (clean, corrupted) pairs.

**Metric.** For each (layer L, position P) we run the corrupted pass with the (L, P) activation replaced by the clean value, read the logit difference between the *correct* pattern's first token and the *wrong* pattern's first token, and normalise:

```
effect(L, P) = (patched_ld − corrupted_ld) / (clean_ld − corrupted_ld)
```

`0` = no causal effect. `1` = patch fully restored the clean answer.

**Component patched.** `resid_pre` (the residual stream *before* attention at layer L) for the main scan; `attn.hook_z` for per-head decomposition; `mlp_out` for the MLP follow-up.

---

## 3. The original finding (May 15): L0/P2 wins

Averaged across 20 pairs, the layer-max profile is monotonically decreasing:

```
L0  0.901  ███████████████████████████   ← dominant
L1  0.809  ████████████████████████
L2  0.773  ███████████████████████
…
L9  0.286  ████████
L10 0.124  ███
L11 0.028                              ← near zero
```

Peak cell: (L=0, P=2). P=2 is the first content token of the pattern name (e.g. " Circuit"). The clean embedding of the pattern-name token, by itself, recovers ~90% of the full clean-vs-corrupted logit difference.

**Reading this naively, the mechanism is the embedding.** No mid-layer circuit, no attention head doing retrieval-aware routing — just the token itself. That would be both a clean result and a slightly disappointing one: nothing to interpret.

*Figure: `q1_figures/q1_heatmap.png` — 2D heatmap and layer-max profile.*

---

## 4. The control (Sprint 1A, May 25): about half is position-specific

The naive reading conflates two effects:

- **(A) Content-specific** — the embedding of the *correct* pattern name carries enough information to push the right logit.
- **(B) Position-specific** — the corrupted pass has a strong repetition-suppression prior on the corrupted name token (it just saw " Circuit" two positions earlier; it doesn't want to predict " Circuit" again at the final position). Putting *anything else* at P=2 might partially break this prior, regardless of content.

The control swaps the P=2 token for a content-unrelated single-token word — " banana", " yellow", " tomato", " mountain", " kitchen" — and reruns the patch.

| Quantity | Original (clean → corrupted) | Control (random P2) |
|---|---|---|
| Mean L0/P2 effect | **0.901** | **0.463** |
| Per-pair std | — | 0.11 |
| Peak (layer, position) | L0, P2 | L0, P2 |
| Layer-max at L0 | 0.90 | 0.46 |

**~51% of the L0/P2 effect is position-specific.** The remaining ~0.44 (≈ 0.90 − 0.46) is content-specific. The layer-max *shape* is preserved — L0 still dominates — so the structural finding is robust, but the "the embedding alone drives the answer" reading was overselling the content piece by 2×.

I would have made that claim a month ago. The control did real work.

*Figures: `q1_figures/q1_control_heatmap.png`, `q1_figures/q1_control_l0p2_per_pair.png`.*

---

## 5. Where the content lives (Sprint 1A.5): L0's MLP at P2, not at the last position

For the four Producer-Consumer problems specifically, the original scan showed a second peak at **L1 / last position** (effect 0.937). Naively this looked like "L1's attention has done some routing of the multi-token pattern name forward to the position where the model is about to predict." A per-head decomposition of L0's and L1's attention falsifies that:

| Layer | All-heads patched at last pos | Top single-head effect (last pos) | Max \|head\| effect (all positions) |
|---|---|---|---|
| L0 | −0.009 | H3: +0.003 | H0: −0.226 (heads disagree in sign) |
| L1 | −0.003 | H5: +0.008 | H6: −0.105 |

The per-head last-position effects are all in [−0.005, +0.009] — noise. **No single head, and no full layer of attention, accounts for the L1/last peak.** Wherever the signal lives, it isn't in L0 or L1 attention.

The obvious follow-up: maybe it's in L0's MLP at the last position — L0's MLP could read the multi-token name from the embedding sequence and write a summarised vector into the last position. Wrong:

| Cell | mlp_out avg effect |
|---|---|
| L0 / P2 (pattern-name token) | **0.627** |
| L0 / P_last (truncated suffix) | 0.123 |
| L1+ / any position | < 0.10 |

L0's MLP carries most of the content-specific component identified in §4 (0.63 here vs ~0.44 in the resid_pre control delta — comparable in magnitude). **But it lives at the pattern-name token (P2), not at the last position.** L1+ MLPs contribute nothing meaningful.

The Producer-Consumer L1/last peak of 0.94 in the original `resid_pre` experiment therefore remains mechanistically unattributed: not L0 attention, not L1 attention, not any-layer MLP at the last position, and not the L0 embedding. The signal must arrive at L1/last via the residual stream from somewhere upstream — most plausibly from L0 attention later in the sequence routing L0/P2's content forward to the last position, but the per-head experiment didn't see it because we patched whole heads, not specific (head, source-position) pairs.

This is the natural setup for path-patching or a scale comparison. The latter is Sprint 1B, in the next section.

*Figures: `q1_figures/q1_head_decomp_l0.png`, `q1_figures/q1_head_decomp_l1.png`.*

---

## 6. Does it survive scale-up? (Sprint 1B — pythia-410m)

pythia-410m (24 layers, d_model=1024, 16 heads/layer) on the same 20 pairs.

**Summary:** the headline finding is **(A) same locus, same magnitude, same content/position split** — with one quantitative difference in the mid-layer tail.

### 6.1 Layer-max profile comparison

```
         160m (12L)   410m (24L)
L0       0.901        0.897
L1       0.809        0.902  ← 410m peak (marginally higher than L0)
L2       0.773        0.756
L3–L6    0.71–0.66    0.71–0.67
…
L11      0.028        0.623  ← 160m has already decayed; 410m still at 0.62
L22–L23  —            0.01   ← 410m finally reaches near-zero
```

160m's effect decays to ~0.03 by its final layer. 410m sustains 0.62 at L11 and doesn't fall below 0.05 until L22. **The deeper model carries the context signal much further into the network**, even though the dominant locus at L0–L1 is unchanged.

The 410m peak is technically L1 (0.902) not L0 (0.897) — a reversal from 160m's L0-first profile — but the difference is within noise. What matters: no mid-layer peak emerges. The signal doesn't concentrate at some "retrieval circuit" in the middle; it just decays more slowly.

### 6.2 Content vs. position split at 410m

| Quantity | 160m | 410m |
|---|---|---|
| L0/P2 original | 0.901 | 0.897 |
| L0/P2 control (random P2) | 0.463 | 0.515 |
| Content-specific Δ | 0.438 | 0.382 |
| Position-specific share | 51% | **57%** |
| Content-specific share | 49% | **43%** |

The position-specific share is slightly larger at 410m: swapping P2 for a random token recovers ~57% of the effect (vs 51% at 160m). The content-specific component is proportionally smaller — consistent with (C) in the expected-outcomes list. However the absolute content-specific delta is similar (0.44 vs 0.38), so this is a ratio effect driven by a slightly larger position-specific bias at 410m, not by a weaker content signal.

### 6.3 Head decomposition null at 410m

Same experiment as §5: per-head `attn.hook_z` patching at L0 and L1 for the Producer-Consumer pair.

| Layer | All-heads at last pos | Max single-head at last pos | Max \|head\| all positions |
|---|---|---|---|
| L0 | −0.0023 | H1: −0.0026 | H3: +0.173 |
| L1 | −0.0086 | H8: −0.0045 | H0: −0.077 |

Same null as 160m: per-head last-position effects are all < 0.01. The L1 / last-position peak in `resid_pre` is still mechanistically unattributed after the head decomp.

**The unattributed L1/last residual peak from §5 is not an artifact of pythia-160m's scale.** It persists at 410m. Whatever upstream route carries L0/P2's content to the last position, it's not visible in a whole-head patching scan.

*Figures: `q1_figures/q1_160m_vs_410m_layer_max.png`, `q1_figures/q1_160m_vs_410m_l0p2.png`, `q1_figures/q1_160m_vs_410m_head_decomp.png`.*

---

## 7. Limits

- **Two scales, similar architecture family.** The 160m and 410m findings agree, but both are small pythia models trained on the same pile. The pattern could differ at instruction-tuned or RLHF-trained models, or at 7B+. Sprint 1B is a start, not a conclusion.
- **One prompt template.** All conclusions are about the specific format `Pattern: {desc}. Problem: {p}. Recommendation:`. Different templates may concentrate the signal differently.
- **Five pairs.** Each pair has its own quirks (the Producer-Consumer pair, in particular, has multi-token first tokens and shows an L1/last anomaly nobody else does). The per-pair table makes this visible but the aggregate hides it.
- **Single-token tokenization assumption.** I picked pairs whose names tokenize as a single first token to keep the patching position fixed at P=2. Multi-token pattern names need a different design (Sprint 2 onwards uses prompt-template structure to handle this differently).

---

## 8. What this changes about my mental model

Before this sprint I would have been comfortable saying "for retrieval-style prompts, the retrieved-context information enters at the embedding layer and propagates through the residual stream with minimal modification." The control + MLP follow-up sharpens that to:

> For retrieval-style prompts of this template on pythia-160m, the model uses two roughly equal-sized signals: a position-specific signal from suppressing the corrupted-name continuation, and a content-specific signal whose effective locus is **L0's MLP at the pattern-name token**. The pattern-name embedding itself is necessary but not sufficient. There is no mid-layer "retrieval circuit" to find. For the multi-token-name pair, an unattributed L1/last-position residual peak suggests an upstream MLP→attention path that the per-head experiment didn't see; path-patching or scale-up is needed to localise it.

Less catchy than the original "L0/P2 is everything" version, but truer.

---

## 9. Reproducibility

All code, configs, and data are in [pattern-eval-system](https://github.com/mirdattamir/pattern-eval-system) on the `master` branch.

| Script | Sprint | Runtime (CPU) |
|---|---|---|
| `experiments/q1_activation_patching.py` | Original 160m (May 15) | ~25 min, 20 pairs, 12 layers |
| `experiments/q1_control.py` | Sprint 1A control 160m | ~17 min, 20 pairs |
| `experiments/q1_head_decomp.py --layer 0\|1 --pair producer_vs_pubsub` | Sprint 1A head decomp 160m | ~22 s per layer |
| `experiments/q1_mlp_producer.py` | Sprint 1A.5 MLP scan | ~4 min |
| `scripts/run_sprint_1b.sh` | Sprint 1B full 410m replication | ~4 hr CPU (4 runs) |
| `experiments/q1_b_compare.py` | Sprint 1B comparison figures | seconds (post-run) |

Raw outputs in `output_q1_*.json`; figures in `q1_figures/`. The pattern-pair dataset is hard-coded into `experiments/q1_activation_patching.py` (`PATTERN_PAIRS`). The Sprint 1B runner script handles all four 410m runs sequentially with resume-safe skipping.

The patching is implemented via TransformerLens hooks on a HookedTransformer wrapper around HuggingFace checkpoints. Single-CPU run; no GPU dependency for 160m.

---

## 10. What I would do next

- **Path patching** to localise the upstream source of the L1/last-position peak in the Producer-Consumer pair. The candidate route is "L0 attention at the last position attends to P2 and copies L0/MLP's P2 output into the last-position residual"; the current per-head experiment patched whole hook_z values and would have missed a (head, source-pos) interaction. The null holds at both 160m and 410m, which narrows it further.
- **A wider pair set** with multi-token-name patterns (not the single-first-token design used here), to test whether the L1/last anomaly is a tokenization artifact or a real routing path.
- **Q2** — retrieval-presence probe on the residual stream. This is now done through Sprint 2A.5: a length-matched probe (garbled-context control at equal token count) finds L0=0.50, L1=0.83, L3=1.00, with shuffled labels at chance throughout. The feature is real and linear. Sprint 2D (causal validation via steering vector intervention) shows an asymmetric result: grounded→garbled steering produces a clean dose-response (Δ = −0.35, −0.50, −0.75 for α = 10, 20, 40), while garbled→grounded steering barely moves the floor (Δ ≈ +0.05). Erasing coherent context is mechanistically accessible from L3; injecting coherence into a gibberish prompt is not — which is a reasonable causal story for why the probe feature matters in one direction more than the other.

Comments and pointers are very welcome — especially if the L1/last unattributed peak rings any bells.
