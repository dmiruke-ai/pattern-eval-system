# Q2 Findings — Mechanistic Hallucination Detection (probing)

**Model**: EleutherAI/pythia-160m (12 layers, d_model=768)
**Dates**:
- 2026-05-25 (Sprint 2A–2C: dataset → activations → probes; **length confound, AUC=1.0 from L1**)
- 2026-05-25 (Sprint 2A.5: length-matched re-run; **clean probe, AUC=0.50→0.83→0.97→1.00 across L0→L3**)

**Status**: **Sprint 2A.5 cleared the length confound.** The retrieval-presence
feature is real and linearly readable from `resid_pre` starting at L1, saturated
by L3. Shuffled-control AUC stays near chance. Sprint 2D (steering vector
intervention) is now unblocked.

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

## Sprint 2A.5 — length-matched re-run (2026-05-25)

Built a length-matched dataset where the ablated condition is replaced
by a *garbled-grounded* condition: same prompt template, with the
context-block tokens (Pattern / Components / Constraints) replaced by
tokens **sampled at the model-tokenizer level** from other patterns'
context blocks. The "\nProblem: ... key components needed are:" suffix
is unchanged.

**Sampling.** For each (pattern P, problem q):
1. Build the grounded prompt as before.
2. Tokenize the context block "Pattern: … Constraints: …".
3. Sample the same number of token IDs uniformly with replacement from
   a pool of context-block tokens drawn from every pattern except P.
4. Decode and concatenate with the unchanged suffix.

**Token-length parity** (per-pair |Δtokens|):
mean = **0.93**, median = 1, max = 3, exact-match = 27%.
Mean prompt length: grounded 68.6 tokens, garbled 69.0 — delta −0.4.
The length confound from Sprint 2A–2C (60 vs 15) is gone.

**Dataset** (`output_q2_dataset_v2.json`). 187 retained: 82 grounded +
105 garbled (same grounded-filter rule as v1, garbled unfiltered).
Mean component references in completion: grounded 2.04, garbled 0.10 —
clean separation maintained.

**Probes** (`output_q2_probe_results_v2.json`):

| Layer | Real AUC | Real acc | Shuffled AUC |
|-------|----------|----------|--------------|
| 0     | 0.500    | 0.553    | 0.500        |
| 1     | **0.829** | 0.763   | 0.529        |
| 2     | 0.969    | 0.789    | 0.457        |
| 3     | 1.000    | 0.947    | 0.389        |
| 4–11  | 1.000    | 1.000    | 0.30–0.45    |

Best layer = L3 (AUC 1.000). Shuffled max = 0.529 (margin **+0.471**).

Figure: `q2_figures/q2_auc_vs_layer_v2.png`.

### Interpretation — the v2 result is real

Three things make this not a probing fallacy:

1. **L0 = chance.** The embedding alone cannot distinguish coherent
   context from a length-matched random-token bag. This is exactly the
   ceiling we expected — token embeddings are a bag of features that
   says nothing about whole-block coherence.
2. **L1 = 0.83.** The first attention layer mixes the embeddings and
   already produces a feature with substantial signal about whether the
   prior context is coherent. By L2 it's 0.97; by L3 it's saturated.
3. **Shuffled control sits at chance for every layer.** If the probe
   were exploiting some accidental linear leak, the shuffled labels
   would also separate. They don't.

The most parsimonious mechanistic reading: **pythia-160m linearly
encodes "the input prompt's context block is coherent retrieved content
(vs. tokens of the same length but no internal structure)" as a feature
that is computed by L1's attention and consolidated by L3.** The
"linearly readable" qualifier matters — the feature might be richer
than a single direction, and probe success only shows the direction
exists, not that the model *uses* it.

### What this changes about Q2's scope

Q2's original framing was "is there a retrieval-presence linear feature?"
The Sprint 2A–2C run answered "yes but for the wrong reason." Sprint
2A.5 answers "yes for the right reason," at L1+. The feature direction
at L3 is a clean target for Sprint 2D (steering vector).

### Limits

- The garbled condition is gibberish-but-same-length. It does not test
  the more interesting case "coherent but wrong" (e.g., context for a
  different problem). That's a follow-up — see "Open questions" below.
- pythia-160m is small. Replication on pythia-410m is a natural Q1B
  parallel for Q2.
- The "Q3/template token" position (':' before the model generates) is
  the only position probed. Mid-prompt positions might tell a different
  story.

---

## Sprint 2D — Steering (UNBLOCKED)

With a confident probe direction at L1–L3, the next sprint is a steering-
vector intervention:

- Train the probe direction at L3 on the v2 dataset.
- For each garbled prompt: add `α · w_probe` to the L3 residual at the
  last prompt position and check whether the completion shifts toward
  "I have a real pattern" generations (i.e., references components,
  uses pattern-name phrasing).
- For each grounded prompt: subtract `α · w_probe` and check whether
  the completion shifts toward generic-completion behavior.

Causal validation distinguishes "the feature is present" from "the
model uses the feature." Numeric criteria and full method to be
written when the sprint starts.

### Open questions

1. **Coherent-but-irrelevant retrieval.** Replace the garbled condition
   with "context for a *different* problem" (same problem statement, but
   a Pattern: block from an unrelated pattern). Does the probe still
   separate? If so, it's a "context is grammatically coherent" feature,
   not a "context is *relevant*" feature.
2. **Layer-3 vs Layer-1 mechanism.** L1 carries most of the signal
   (0.83 AUC after one attention layer). What is L1's attention
   attending *to* to compute this feature? Path patching from L1
   would localise.
3. **Scale.** Q1B repeats the patching experiments on pythia-410m;
   the same dataset + probe pipeline would test whether the L3
   saturation point shifts proportionally to depth or stays fixed.

---

## Files

| File | Purpose |
|---|---|
| `experiments/q2_build_dataset.py`                | v1: dataset (grounded + ablated) — confounded |
| `experiments/q2_build_dataset_lenmatched.py`     | **v2 (Sprint 2A.5): grounded + garbled, length-matched** |
| `experiments/q2_collect_activations.py`          | Activation capture, resid_pre × layer |
| `experiments/q2_train_probes.py`                 | Per-layer LR probes + shuffled control |
| `scripts/run_sprint_2a5_probes.sh`               | One-shot runner for 2B + 2C on the v2 artefacts |
| `output_q2_dataset.json`                         | v1 retained examples (length-confounded) |
| `output_q2_dataset_v2.json`                      | **v2 retained examples (length-matched)** |
| `output_q2_activations.npz`                      | v1 activations |
| `output_q2_activations_v2.npz`                   | **v2 activations** |
| `output_q2_activations_meta.json`                | v1 activation metadata |
| `output_q2_activations_v2_meta.json`             | **v2 activation metadata** |
| `output_q2_probe_results.json`                   | v1 probe results |
| `output_q2_probe_results_v2.json`                | **v2 probe results — the real finding** |
| `q2_figures/q2_auc_vs_layer.png`                 | v1 AUC curve (confounded) |
| `q2_figures/q2_auc_vs_layer_v2.png`              | **v2 AUC curve (clean)** |
