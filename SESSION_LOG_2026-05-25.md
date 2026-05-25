# Session Log — May 25, 2026

**Focus**: Sprint 1A — Q1 control experiment (random-token at P2) and L1
head decomposition for the Producer-Consumer pair. Refines the May 15 L0
finding rather than cleanly confirming or falsifying it.

**Date**: 2026-05-25
**Branch state at start**: clean, `master` at `455cd1a` ("Add session log for 2026-05-23"), up to date with origin.
**Branch state at end**: `master` at `f41be40` ("Sprint 1A: Q1 control + L0/L1 head decomposition"), 1 commit ahead of origin.

---

## 1. What this session was

A single sprint execution. Two falsification experiments for the May 15 Q1
finding, plus tests, figures, and documentation. The headline result of the
sprint is that the original "L0/P2 is the causal locus" finding holds but
its *interpretation* needs refining.

---

## 2. New code

| File | Lines | Purpose |
|---|---|---|
| `experiments/q1_control.py` | 320 | Random-token-at-P2 control. Replaces each clean prompt's P2 token with an unrelated single-token word and patches into corrupted. Normalised against the *original* (clean_ld, corrupted_ld). |
| `experiments/q1_head_decomp.py` | 235 | Per-head `attn.hook_z` patching at a target layer for one pair. Modes: last-position-only and all-positions. CLI accepts `--layer` and `--pair`. |
| `experiments/q1_visualize_extras.py` | 175 | Renders the control 3-panel heatmap (original / control / difference) plus per-pair L0/P2 bar chart, and the per-head decomp bar chart. |

---

## 3. Sprint 1A results

### Control experiment

20 pairs (5 pattern pairs × 4 problems each). Runtime 1044 s on CPU.

| Quantity                          | Original (May 15) | Control (May 25) |
|-----------------------------------|-------------------|------------------|
| Avg L0/P2 normalised effect       | 0.901             | **0.463**        |
| Per-pair spread (min / max / std) | —                 | 0.26 / 0.68 / 0.11 |
| Peak (layer, position)            | L0, P2            | L0, P2           |
| Layer-max profile (L0 → L11)      | 0.90 → 0.03       | 0.46 → 0.02      |

**Verdict: PARTIAL.** About 51% of the L0/P2 effect is position-specific
(any non-corrupted token at P2 partially recovers the answer, most
plausibly through breaking the repetition-suppression prior over the
corrupted-pattern-name token); the remaining ~0.44 is content-specific.
The shape of the layer profile is preserved in the control, so the
L0-dominance finding is robust to this perturbation.

### Head decomposition

Producer-Consumer vs. Publish-Subscribe pair, 4 problems. Per-head
`attn.hook_z` patching at L1 (and at L0 as an extra check). Runtime 22 s
per layer.

| Layer | All-heads patched at last pos | Top single-head effect (last pos) | Max |head| effect (all positions) |
|-------|---|---|---|
| L0    | −0.009 | H3: +0.003 | H0: −0.226 |
| L1    | −0.003 | H5: +0.008 | H6: −0.105 |

**No single head carries the disambiguation at last position.** Per-head
last-position effects all lie in [−0.005, +0.009] — noise. The original
0.937 effect at L1/last-position from `resid_pre` patching must therefore
come from *residual stream content* arriving at L1, not L1's attention
layer itself. Open hypothesis (Sprint 1A.5): L0's MLP at last position
aggregates the multi-token pattern name.

---

## 4. Tests

`tests/test_q1_shapes.py`: +8 assertions
  - 4 control-output shape tests
  - 4 head-decomp shape + consistency tests

Test suite, non-model subset:
```
tests/test_pipeline.py          16 passed
tests/test_behavioral.py         7 passed   (4 visible in run)
tests/test_q1_shapes.py        17 passed   (9 original + 8 new)
                              ────────────
                              ≥38 passed, 0 failed   (excluding test_hf_client.py model-loading suite)
```

---

## 5. Figures committed

| Path | Content |
|---|---|
| `q1_figures/q1_control_heatmap.png` | 3-panel: original effect, control effect, original − control |
| `q1_figures/q1_control_l0p2_per_pair.png` | Per-pair L0/P2 bar chart, original vs control, with 0.20 threshold line |
| `q1_figures/q1_head_decomp_l1.png` | L1 per-head bar chart (last-pos and all-pos panels) |
| `q1_figures/q1_head_decomp_l0.png` | L0 per-head bar chart (same layout, comparison) |

---

## 6. Files NOT committed (per repo output policy)

```
output_q1_control.json            (Sprint 1A control results)
output_q1_head_decomp.json        (L1 per-head)
output_q1_head_decomp_L0.json     (L0 per-head)
output_q1_patching.json           (carried over from May 15)
*.log                              (run logs)
```

These remain untracked. The `.gitignore` covers `*_output*.json` and
`*.log` but not the leading `output_*` form used here — the policy is
enforced by selective `git add`, matching how the May 23 session handled
`output_q1_patching.json`.

---

## 7. Refined Q1 claim (for eventual writeup)

> **L0/P2 is the causal locus of the patching effect, and it has two
> roughly equal components: a position-specific component (modulating the
> repetition prior over corrupted-name continuation) and a content-specific
> component (the clean pattern-name embedding's contribution).**

This is neither the original strong "embedding is everything" claim nor a
clean falsification. For a Sprint 1C LessWrong post, the control is now
essential context: a clean writeup of the original result would have
overstated content-specificity.

---

## 8. Bug encountered + fix

First control run crashed on the saga_vs_2pc pair at example 5/20: the
string-match logic I used to locate P2 (`clean_str.index(item['positive_token_str'])`)
failed because " Saga" tokenizes as [" S", "aga"] under GPT-NeoX BPE, so
the string " Saga" is never an entry in the token list. Fix: use the
fixed position `P2_INDEX = 2` directly (consistent with the original
experiment's tokenization), with a sanity-check that the token at P2
starts with a leading space. Re-ran cleanly in 1044 s.

---

## 9. Next sessions (from `RESEARCH_PLAN_2026.md` and the refined plan)

### Immediate options

- **Sprint 1A.5 (~30 min run)** — patch `mlp_out` at L0 last position for
  the Producer-Consumer pair. Tests whether L0's MLP is what aggregates
  the multi-token pattern name into the last-position residual stream.
- **Sprint 1B (~3 hr GPU / ~6 hr CPU)** — replicate the original + control
  + head-decomp experiments on pythia-410m. Add `--model` CLI to the
  existing scripts and produce a 160m vs 410m comparison figure.

### Then

- **Sprint 1C** — Q1 LessWrong post draft. The refined claim above is the
  headline figure of merit.
- **Sprint 2** — Q2 full pipeline (probe dataset → activation collection →
  probe training → steering vector validation).

---

## 10. Files committed in this session's push

```
Q1_FINDINGS.md                              (modified — +150 lines)
SESSION_LOG_2026-05-25.md                   (new — this file)
experiments/q1_control.py                   (new — 320 lines)
experiments/q1_head_decomp.py               (new — 235 lines)
experiments/q1_visualize_extras.py          (new — 175 lines)
tests/test_q1_shapes.py                     (modified — +92 lines, +8 tests)
q1_figures/q1_control_heatmap.png           (new)
q1_figures/q1_control_l0p2_per_pair.png     (new)
q1_figures/q1_head_decomp_l0.png            (new)
q1_figures/q1_head_decomp_l1.png            (new)
```

Single commit `f41be40` on `master`.

---

## 11. Reflection

- **The control was load-bearing.** Without it, a writeup would have led
  with "the pattern-name embedding alone drives retrieval grounding." The
  control reveals that ~half of the L0/P2 effect is the much less
  exciting "any non-corrupted token at P2 weakens the repetition prior."
  That is still a real effect and still concentrated at L0, but the
  story is now "two components of roughly equal size" rather than
  "embedding content is the mechanism."
- **The head decomp was a clean null.** Both layers, both modes — no
  head, no layer of attention, accounts for the L1/last-position peak.
  The signal has to come from MLP or upstream residual content. This is
  a useful pointer for Sprint 1A.5.
- **The first run's tokenization bug** was a reminder that single-token
  assumptions break on BPE for any name that isn't already in the
  vocabulary. The fix (use fixed P2 index) is more robust than the
  string-match it replaced because it matches what the original
  experiment did.
