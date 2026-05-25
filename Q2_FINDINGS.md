# Q2 Findings — Mechanistic Hallucination Detection (probing)

**Model**: EleutherAI/pythia-160m (12 layers, d_model=768)
**Dates**: 2026-05-25 (Sprint 2A–2C: dataset → activations → probes)
**Status**: *Initial probe pipeline complete.* Result is dominated by a
prompt-length confound; Sprint 2A.5 (length-matched re-run) is queued as
the follow-up. Sprint 2D (steering) gated on a clean Sprint 2A.5.

---

## TL;DR

The naïve probe achieves **AUC = 0.500 at L0 and AUC = 1.000 at every
layer L1–L11**. The jump is real but explains a confound, not retrieval:
the grounded prompts are ~4× longer than the ablated prompts, and from
L1 onwards attention has aggregated very different amounts of prior
context. The trivially-separable feature is *prompt structure / length*,
not *retrieval is present*. The clean version of this experiment needs
length-matched prompts (Sprint 2A.5).

---

## Question

Can we distinguish, from a single layer's residual stream, whether the
model has retrieval context in its prompt vs. is generating from
parametric memory alone? Binary probe at every layer:

  - **label 0 — grounded**: pattern name, components, constraints, and
    problem in the prompt.
  - **label 1 — ablated**: only the problem statement.

---

## Method

**Dataset** (`output_q2_dataset.json`, Sprint 2A). 21 patterns × 5
problems × 2 conditions = 210 candidate examples. Problems derived from
each pattern's own fields (use_cases, failure_modes, constraints,
tradeoffs). Completions generated greedy (temperature ≈ 0,
`max_new_tokens=40`) on pythia-160m.

Filter: grounded examples with **zero** component-name references in the
completion are dropped (model failed to use retrieval). Ablated examples
all kept.

Retained: **187 examples (82 grounded + 105 ablated)**.
Sanity check on filtering: grounded mean component-references = 2.07,
ablated = 0.19 — clean 10× separation.

**Activation collection** (`output_q2_activations.npz`, Sprint 2B).
`blocks.{l}.hook_resid_pre` at the LAST token of the prompt, for every
layer. Shape `[187, 12, 768]`, 6.6 MB.

**Probes** (`output_q2_probe_results.json`, Sprint 2C).
`sklearn.linear_model.LogisticRegression(C=1.0, max_iter=1000)`,
stratified 80/20 split (seed 42). Per-layer AUC + accuracy. Identical
pipeline on `np.random.permutation(labels)` as a probing-fallacy
control.

Code:
- `experiments/q2_build_dataset.py`
- `experiments/q2_collect_activations.py`
- `experiments/q2_train_probes.py`

---

## Results

| Layer | Real AUC | Real acc | Shuffled AUC |
|-------|----------|----------|--------------|
| 0     | 0.500    | 0.553    | 0.500        |
| 1     | **1.000** | **1.000** | 0.389        |
| 2     | 1.000    | 1.000    | 0.437        |
| 3     | 1.000    | 1.000    | 0.361        |
| 4     | 1.000    | 1.000    | 0.333        |
| 5     | 1.000    | 1.000    | 0.415        |
| 6     | 1.000    | 1.000    | 0.361        |
| 7     | 1.000    | 1.000    | 0.373        |
| 8     | 1.000    | 1.000    | 0.406        |
| 9     | 1.000    | 1.000    | 0.395        |
| 10    | 1.000    | 1.000    | 0.378        |
| 11    | 1.000    | 1.000    | 0.392        |

Shuffled-control AUCs are all < 0.5 (which is normal — with binary
labels, the *worse-than-chance* direction is just as informative as
above-chance, the absolute deviation from 0.5 is what matters; here
max |0.5 − AUC| = 0.167, well below the 0.5 margin from the real probe).

`q2_figures/q2_auc_vs_layer.png` shows the curve.

---

## Interpretation — the length confound

The grounded prompt looks like:
```
Pattern: Producer-Consumer Pattern.
Components: Producer, Consumer, Queue/Buffer, Message/Task.
Constraints: Queue must be thread-safe; Consumers must handle queue empty state.
Problem: implementing a system for Event processing.
Based on the above pattern, the key components needed are:
```
≈ 60 tokens.

The ablated prompt looks like:
```
Problem: implementing a system for Event processing.
The key components needed are:
```
≈ 15 tokens.

Both end with the same ":" token, so at L0 the embeddings are identical
and AUC = 0.5 (chance). From L1 onwards, attention has aggregated either
~60 tokens of pattern-rich context or ~15 tokens of bare problem context.
That single bit — "did the input have a Pattern: prefix?" — is trivially
linearly separable from the resulting residual.

The probe is therefore detecting **prompt structure / length**, not
**retrieval-context presence**. The 1.0 AUC is real but not the claim
we set out to make.

This is the canonical "probing artifact": the probe can succeed at a
task that *correlates with* but is not *the same as* the target concept.
We need a control that holds prompt length / structure constant while
varying the presence of pattern information.

---

## What this rules out / leaves open

- **Rules out**: any clean "retrieval-presence linear feature" claim
  from this dataset.
- **Leaves open**: whether retrieval-content is linearly readable from
  the residual stream, separate from retrieval-presence. The probe at
  L0 says embeddings alone don't carry it (AUC = 0.5 there). But L0 was
  doomed by sharing the ":" final token — needs to be retested with the
  last token at a content-bearing position.
- **Possibly real**: the L0 → L1 jump is genuine — attention aggregates
  the prior context immediately. But until the length confound is
  controlled, it's not a mechanistic finding about retrieval, only an
  observation that "attention exists".

---

## Sprint 2A.5 plan (immediate next step)

Build a **length-matched** dataset:

- Grounded condition: as today.
- Ablated condition: **garbled grounded** — same prompt structure
  ("Pattern: <X>. Components: <Y>. Constraints: <Z>. Problem: <P>.
  Based on the above pattern, the key components needed are:") but
  with the pattern name, components, and constraints **replaced with
  shuffled tokens drawn from other patterns**. Same length, same
  structure, but the retrieval content is nonsense for this problem.

Re-run 2B + 2C on the length-matched dataset. Expected outcomes:

- If best AUC > 0.7 at any layer: real retrieval-presence feature found.
- If best AUC ≈ 0.5: no linearly readable retrieval feature in pythia-160m
  resid_pre at last position.
- If best AUC ∈ [0.5, 0.7]: weak signal; check whether mid-layer probes
  beat the others (would indicate retrieval is partly readable).

Estimated cost: ~20 min wall (mostly the new generation pass).

---

## Sprint 2D — Steering (DEFERRED)

Steering-vector causal validation should wait until Sprint 2A.5 yields a
clean probe. Steering on a confounded direction is a confounded
intervention.

---

## Files

| File | Purpose |
|---|---|
| `experiments/q2_build_dataset.py`     | Dataset construction (grounded + ablated) |
| `experiments/q2_collect_activations.py` | Activation capture, resid_pre × layer |
| `experiments/q2_train_probes.py`      | Per-layer LR probes + shuffled control |
| `output_q2_dataset.json`              | Retained (prompt, completion, label) examples |
| `output_q2_activations.npz`           | [n, n_layers, d_model] activations + labels |
| `output_q2_activations_meta.json`     | Activation collection metadata + provenance |
| `output_q2_probe_results.json`        | Per-layer AUC + shuffled control + best-layer summary |
| `q2_figures/q2_auc_vs_layer.png`      | AUC-vs-layer curve, real and shuffled |
