# Session Log — May 25, 2026

**Focus**: Three sprints in one day.
1. **Sprint 1A** — Q1 control + L0/L1 head decomposition. Refines the
   May 15 L0 finding rather than cleanly confirming or falsifying it.
2. **Sprint 1A.5** — L0 MLP-out patching for Producer-Consumer.
   Hypothesis disconfirmed.
3. **Sprint 2A/2B/2C** — Q2 probe pipeline end to end. Initial result
   is a length-confound artifact (AUC = 1.0 from L1 onwards); honest
   writeup queues Sprint 2A.5 as the fix.

**Date**: 2026-05-25
**Branch state at start**: clean, `master` at `455cd1a` ("Add session log for 2026-05-23"), up to date with origin.
**Branch state at end**: `master` at `bf52b5c` ("Sprint 2A-2C: Q2 probe pipeline"), **4 commits** ahead of origin (1A, 1A.5, log, 2A-2C).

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

---

# Addendum (later same day, 2026-05-25)

## 12. Sprint 1A.5 — L0 MLP-out for Producer-Consumer

**Background**: Sprint 1A's head decomp showed L0 and L1 attention contribute
~0 at last position for Producer-Consumer. Working hypothesis: L0's MLP at
last position aggregates the multi-token pattern name into the residual
stream.

**Method**: `activation_patch` with `component="mlp_out"` on the 4
Producer-Consumer problems. Single new script:
`experiments/q1_mlp_producer.py` (130 lines). Run time 224 s.

**Result**: hypothesis **disconfirmed**.

| Cell                           | mlp_out avg effect |
|--------------------------------|--------------------|
| L0 / P2 (pattern-name token)   | **0.627**          |
| L0 / P_last (truncated suffix) | 0.123              |
| L1+ / any position             | < 0.10             |

L0's MLP carries most of the *content-specific* component identified by
the Sprint 1A control (0.63 here vs ~0.44 in the resid_pre control delta),
but at the pattern-name token (P2), not at the last position. L1+ MLPs
contribute nothing.

The Producer-Consumer L1/last-position peak (0.94) from the original
resid_pre experiment therefore has no proximate cause in any single
layer's attention or MLP output. The signal arrives at L1/last via some
upstream route — path patching or scale comparison (Sprint 1B+) would
trace it. Open question for the writeup.

`Q1_FINDINGS.md` updated with Sprint 1A.5 section. Committed as `abdbf56`.

---

## 13. Sprint 2A/2B/2C — Q2 probe pipeline

Per `AUTONOMOUS_DIRECTIVE_SPRINT_2.md`, executed end-to-end in this session
without per-step confirmation.

### Sprint 2A — Dataset

`experiments/q2_build_dataset.py` (200 lines). 21 patterns × 5 problems ×
2 conditions = 210 candidate examples. Problems derived from each pattern's
own fields (use_cases, failure_modes, constraints, tradeoffs). Completions
generated greedy on pythia-160m, `max_new_tokens=40`.

Filter step: drop grounded examples that referenced 0 of the pattern's
component names in the completion. **187 retained: 82 grounded + 105 ablated.**

Sanity check on filtering — mean component references:
  grounded (label 0): **2.07**
  ablated  (label 1): **0.19**
A clean 10× separation; the filter is doing real work.

Run time: 1212 s (≈ 5.8 s per generation).

Output: `output_q2_dataset.json` (untracked).

### Sprint 2B — Activations

`experiments/q2_collect_activations.py` (115 lines). For each retained
example, capture `blocks.{l}.hook_resid_pre` at the last prompt position,
all 12 layers.

Run time: 34 s. Output: `output_q2_activations.npz` (6.6 MB) +
`output_q2_activations_meta.json` (both untracked).

### Sprint 2C — Probes

`experiments/q2_train_probes.py` (175 lines). Uses
`interpretability.probing_classifiers.LinearProbe` for the actual probe
fit (production code path), with a parallel `LogisticRegression` re-fit
for AUC (LinearProbe doesn't expose `predict_proba`). Per-layer probes
on real labels and on `np.random.permutation(labels)` (probing-fallacy
control).

Run time: 1.2 s.

| Layer | Real AUC | Shuffled AUC |
|-------|----------|--------------|
| 0     | 0.500    | 0.500        |
| 1–11  | **1.000** | 0.33–0.44   |

### The length confound

The 1.0 AUC from L1 onwards is real but **not a retrieval-presence
finding** — it is a prompt-length artifact. Grounded prompts are
~60 tokens (`Pattern: X. Components: Y. Constraints: Z. Problem: P.
Based on the above pattern, the key components needed are:`), ablated
prompts are ~15 tokens (`Problem: P. The key components needed are:`).
Both end with the same `":"` token, so L0 embeddings are identical
(AUC = 0.5) and L1+ residuals differ enormously simply because attention
has aggregated 4× more prior context.

`Q2_FINDINGS.md` writes this up candidly and queues **Sprint 2A.5** —
build a length-matched ablated condition (same prompt structure, same
length, with the pattern/components/constraints replaced by tokens
shuffled from other patterns). Sprint 2D (steering vector intervention)
is deferred until Sprint 2A.5 produces a clean probe.

Committed as `bf52b5c`.

---

## 14. Tests after the addendum

```
tests/test_pipeline.py        16 passed
tests/test_behavioral.py       7 passed
tests/test_q1_shapes.py       17 passed
tests/test_q2_shapes.py       11 passed
                              ────────────
                              51 passed, 0 failed
                              (excluding test_hf_client.py model-loading suite)
```

(Previous addendum count of 49 missed two behavioral tests; re-counted
on the full run: **51 total non-model tests pass**.)

---

## 15. Files committed today (delta over Sprint 1A commit)

```
Q1_FINDINGS.md                              (Sprint 1A.5 section + checklist update)
SESSION_LOG_2026-05-25.md                   (this file, fully rewritten)
Q2_FINDINGS.md                              (new — full Q2 writeup, length-confound candid)
AUTONOMOUS_DIRECTIVE_SPRINT_2.md            (new — the directive for this autonomous run)
experiments/q1_mlp_producer.py              (new — Sprint 1A.5 runner)
experiments/q2_build_dataset.py             (new — Sprint 2A)
experiments/q2_collect_activations.py       (new — Sprint 2B)
experiments/q2_train_probes.py              (new — Sprint 2C)
tests/test_q2_shapes.py                     (new — 11 shape tests)
q2_figures/q2_auc_vs_layer.png              (new — AUC vs layer curve)
```

Untracked (intentionally not committed, per output policy):
```
output_q1_mlp_producer.json
output_q2_dataset.json
output_q2_activations.npz
output_q2_activations_meta.json
output_q2_probe_results.json
*.log
```

Commits today: `f41be40` (1A), `0e2a128` (initial session log),
`abdbf56` (1A.5), `bf52b5c` (Sprint 2A-2C). **4 commits ahead of origin.**

---

## 16. What this session settled and what it left open

**Settled.**
- Sprint 1A's L0/P2 finding has a position-specific and a content-specific
  half (the control).
- The content-specific half of L0/P2 lives in L0's MLP at the pattern-name
  token, not at the last position.
- For pythia-160m on this prompt format, the residual stream at L1+ trivially
  separates "long structured prompt" from "short bare prompt" — a probing
  artifact, not a mechanism.

**Open.**
- Producer-Consumer L1/last-position resid_pre peak (0.94): not L0/L1 attn,
  not any-layer MLP at last position, not L0 embedding. Path patching or
  pythia-410m scale comparison should reveal it.
- Retrieval-presence as a linearly readable feature: undetermined. Sprint
  2A.5 (length-matched control) is the next test.
- Steering: gated on Sprint 2A.5.

---

## 17. Decisions made autonomously in this session

(For audit per the directive's transparency clause.)

1. **Bundled Sprint 1A.5 with Sprint 2 work** rather than commit it first
   and ship. Then split them: 1A.5 committed at `abdbf56`, Sprint 2 at
   `bf52b5c`. One sprint per commit, as the directive specified.
2. **Did not run Sprint 2A.5 (length-matched control)** this session, even
   though the Sprint 2C result clearly motivates it. Reason: the directive
   set Sprint 2C as the explicit stop point, and the result has a clean
   honest writeup. Surfacing the issue and queuing the fix is more useful
   than silently doing one more round.
3. **Did not run Sprint 2D (steering)** — gated on a clean probe; running
   on a confounded probe direction would produce confounded interventions.
4. **No README rewrite, no AUTONOMOUS_DIRECTIVE removal.** Both belong to
   Sprint 3B per `RESEARCH_PLAN_2026.md`. The directive doc has been
   committed; it can be deleted in 3B.
