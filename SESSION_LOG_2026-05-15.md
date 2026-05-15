# Session Log — May 15, 2026

**Focus**: First Q1 (activation patching) end-to-end run on pythia-160m. The
HFLocalClient built on 2026-05-14 was used to produce the (layer × position)
patching grid for 20 prompt pairs. Result: the causal locus for retrieval
grounding is the embedding layer, not a mid-layer circuit.

**Date**: 2026-05-15
**Branch state at start**: clean, on `master` (`029a5e1` — "Add HFLocalClient").

---

## 1. What was built this session

### `experiments/q1_activation_patching.py` (new)

Q1 experiment runner. Builds the prompt dataset and orchestrates the
patching grid via `HFLocalClient.activation_patch`.

- 5 pattern pairs × 4 problem variations = **20 (clean, corrupted) prompt
  pairs** loaded from the pattern library
- Pairs chosen to span the structural space: Circuit Breaker vs Retry,
  Saga vs 2PC, Event Sourcing vs Cache Aside, Producer-Consumer vs
  Pub-Sub, Observer vs Adapter
- Sequential (CPU) patching mode; runtime ~30 min wall-clock on this box
- Output: `output_q1_patching.json` (228 KB) — full per-pair effect matrices

### `experiments/q1_visualize.py` (new)

Heatmap + per-pair bar chart from the JSON results.
- `q1_figures/q1_heatmap.png` — 2D (layer × position) heatmap + marginal
  profiles (layer-max and position-max)
- `q1_figures/q1_per_pair.png` — peak effect per pair, broken down by problem

### `Q1_FINDINGS.md` (new, 149 lines)

Full writeup: setup, primary result, per-pair breakdown, interpretation,
implications for the hypothesis, and next steps. The headline result is
captured below in §2.

---

## 2. Primary result

**The causal locus is layer 0 / position 2 — the pattern-name token
embedding — not any mid-layer circuit.**

Layer-max profile (peak patching effect per layer, averaged over 20 pairs)
is monotonically decreasing from 0.90 at L0 to 0.03 at L11. No mid-layer
peak. The original Q1 hypothesis (mid-layer circuit) is **rejected** by
this data; the observed mechanism is closer to token-lookup than
circuit-based reasoning.

Two secondary findings:

1. **Multi-token pattern names** (e.g. "Producer-Consumer", "Publish-
   Subscribe") shift the peak to **L1, last position** — one attention
   layer is recruited to disambiguate when the first BPE token is not
   uniquely identifying.
2. **Semantically similar pairs** (Observer vs Adapter) degrade grounding:
   `clean_ld ≈ 0` for 2/4 problems, with causal weight pushed to L11 (the
   model is guessing late, not retrieving).

---

## 3. Technical details / decisions

**Patching effect normalisation**: `(patched − corrupted) / (clean − corrupted)`,
so 0 = no causal effect, 1 = full restoration. Pairs with `|clean_ld − corrupted_ld| < 0.1`
were flagged but not excluded (they showed up as the degenerate cases in
the Observer/Adapter pair — informative, not noise).

**Prompt template choice**: the description goes *before* the question, so
the question is the shared suffix and aligns naturally across the (clean,
corrupted) pair. Position 2 in this template is the pattern-name token,
which is exactly where the signal landed.

**Why pythia-160m first**: ~30 min on CPU vs ~3 hr for 410m vs overnight
for 1.4b. Confirming the pipeline at 160m before scaling up was the right
call — we got a clean, surprising result fast.

---

## 4. What to do next

### Immediate (next session)

- [ ] **Replicate on pythia-410m** (24 layers, d_model=1024, ~800 MB)
      Expect either: still L0 peak (mechanism is scale-robust) or a
      mid-layer peak (deeper models develop actual retrieval circuits).
      This is the critical test for the "shallow retrieval" claim.
- [ ] **Control experiment**: shuffle token at position 2 to a random
      unrelated token, verify patching effect drops to ~0. Rules out the
      possibility that *any* embedding at P2 restores the answer.
- [ ] **`attn_out` decomposition at L1** for the Producer-Consumer pair —
      which specific attention head carries the disambiguation signal?
- [ ] **Draft LessWrong post** using Q1 as the lead finding.

### Carry-forward from prior sessions

- [ ] Streamlit `use_container_width` migration — 18 call sites
- [ ] `READM.md` (typo, untracked) — delete or rename
- [ ] README rewrite (research testbed framing, not application framing)

---

## 5. Files committed this session

```
experiments/q1_activation_patching.py   (new — 297 lines)
experiments/q1_visualize.py             (new — 174 lines)
Q1_FINDINGS.md                          (new — 149 lines)
q1_figures/q1_heatmap.png               (new — 119 KB)
q1_figures/q1_per_pair.png              (new — 142 KB)
SESSION_LOG_2026-05-15.md               (new — this file)
```

Untracked (intentionally not committed, per CLAUDE.md output policy):
```
output_q1_patching.json                 (228 KB — per-pair effect matrices)
READM.md                                (typo from older session)
```
