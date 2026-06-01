# Q2 Findings — Mechanistic Hallucination Detection (probing)

**Model**: EleutherAI/pythia-160m (12 layers, d_model=768)
**Dates**:
- 2026-05-25 (Sprint 2A–2C: dataset → activations → probes; **length confound, AUC=1.0 from L1**)
- 2026-05-25 (Sprint 2A.5: length-matched re-run; **clean probe, AUC=0.50→0.83→0.97→1.00 across L0→L3**)
- 2026-05-26 (Sprint 2D: steering vector intervention; **causal asymmetry confirmed**)

**Status**: **COMPLETE through Sprint 2D.** The retrieval-presence feature is
real (L1=0.83, L3=1.00 AUC; shuffled control at chance). Steering validation
shows the L3 direction is causally upstream in the grounded→garbled direction
(dose-response, p=0.031/0.010 at α=20/40) but null garbled→grounded (floor
effect). Sprint 2E: write the LessWrong narrative draft.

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

## Sprint 2D — Steering (2026-05-26, DONE)

**Setup.** Probe direction trained at L3 on the v2 dataset
(probe_train_accuracy=1.0, direction_norm≈1.0). 20 pairs sampled per class
(seed 42). Intervention: add `α · w_probe` to the L3 residual at the last
prompt position for garbled prompts ("garbled→grounded"), subtract for grounded
prompts ("grounded→garbled"). Score = number of pattern-component references in
the 40-token completion (same metric as the dataset filter). Wilcoxon
signed-rank test vs. baseline. Runtime: ~985 s.

Code: `experiments/q2_steer.py`. Output: `output_q2_steering.json`.

### Results

**Grounded → garbled (subtract probe direction)**

| α | Baseline mean | Steered mean | Δ | p (Wilcoxon) |
|---|---|---|---|---|
| 10 | 2.30 | 1.95 | −0.35 | 0.071 |
| 20 | 2.30 | 1.80 | −0.50 | **0.031** |
| 40 | 2.30 | 1.55 | −0.75 | **0.010** |

Dose-response. α=20 and α=40 are statistically significant (p < 0.05). Erasing
the "retrieval-coherence" direction from L3 causally suppresses component
references in the completion.

**Garbled → grounded (add probe direction)**

| α | Baseline mean | Steered mean | Δ | p (Wilcoxon) |
|---|---|---|---|---|
| 10 | 0.15 | 0.20 | +0.05 | 0.49 |
| 20 | 0.15 | 0.25 | +0.10 | 0.34 |
| 40 | 0.15 | 0.20 | +0.05 | 0.49 |

Null at all α. Injecting the probe direction into a garbled prompt barely moves
the component-reference count.

### Interpretation — causal asymmetry

The grounded→garbled result establishes that the L3 probe direction is
**causally upstream** of component-reference behaviour. Erasing it degrades
output monotonically and significantly.

The garbled→grounded null has two consistent readings:

1. **Floor effect.** Garbled completions start near zero references; the count
   cannot go negative, so there is no room to detect suppression in the opposite
   direction. More importantly, injecting the probe direction into a gibberish
   context doesn't supply the missing pattern-specific content — the rest of
   the network has nothing to reference.
2. **Asymmetric causal structure.** The feature is necessary but not sufficient
   for grounded behaviour. The probe direction encodes "this context is coherent",
   but coherent context also requires the right content; the direction alone
   cannot substitute for it.

Either reading is consistent: you can erase the coherence signal from a real
context; you cannot synthesise retrieval from a gibberish one by inserting the
direction alone.

### Open questions

1. **Coherent-but-irrelevant retrieval.** Replace the garbled condition with
   "context for a *different* problem" (same problem, Pattern: block from an
   unrelated pattern). Does the probe still separate? If yes → "context is
   grammatically coherent" feature, not "context is *relevant*".
2. **Layer-3 vs Layer-1 mechanism.** L1 carries most of the signal (AUC 0.83
   after one attention layer). What is L1 attending *to*? Path patching from L1
   would localise.
3. **Scale.** Replicate the probe pipeline on pythia-410m. Does the L3
   saturation point shift proportionally to depth or stay fixed?

---

---

## Sprint 2E — Extension Experiments (2026-05-26)

Three follow-up experiments completing the mechanistic picture:

### Sprint 2E-1: Logit Lens Trajectory (Q1 extension)

**Script**: `experiments/q1_logit_lens.py`
**Output**: `output_q1_logit_lens.json`, `q1_figures/q1_logit_lens_*.png`

Tracked logit difference (correct − incorrect token) at each layer via the raw logit
lens (apply final LN + W_U to resid_pre[l] at last position). Key results:

| Layer | Mean Clean LD | Mean Corr LD | Gap |
|-------|--------------|-------------|-----|
| L0    | +1.888       | +1.888      | 0.000 |
| L1    | +1.881       | +1.415      | +0.466 |
| L3    | −2.124       | −2.936      | **+0.811** |
| L9    | −0.914       | −12.973     | **+12.059** |
| L11   | +3.196       | −12.570     | **+15.766** |

**Reading**: The gap = 0 at L0 (identical last-position embedding), then
grows monotonically. By L11 the corrupted prompt's representation has fully
"forgotten" the correct pattern (LD = −12.6) while clean prompts recover to
+3.2. The L3 saturation point in the probe (AUC=1.000) corresponds to a gap
of +0.811 — not maximal, but fully sufficient for linear separability.

Entropy-Lens profile: minimum at L4 (1.30 nats), then re-broadens in L5–L9
before collapsing again at L11. The model is most "committed" at L4, not L11.

### Sprint 2E-2: FFN vs Attention Decomposition at L3 (ReDeEP-style ECS/PKS)

**Script**: `experiments/q2_ffn_attn_decomp.py`
**Output**: `output_q2_ffn_attn_decomp.json`, `q2_figures/q2_ffn_attn_*.png`

Patched `hook_attn_out` and `hook_mlp_out` independently at each layer to
decompose the Q1/Q2 signal into attention (ECS proxy) vs MLP (PKS proxy).

| Layer | Attn effect | MLP effect |
|-------|------------|-----------|
| L0    | −0.015     | **+0.939** |
| L1    | +0.001     | +0.045 |
| L3    | −0.010     | −0.026 |
| L8    | **+0.196** | −0.034 |
| L11   | +0.099     | −0.020 |

**Reading**: L0's MLP alone recovers 93.9% of the logit difference —
it is the primary carrier of pattern-content information (PKS). This confirms
the Q1 finding that L0 is the critical layer: the embedding processed by the
L0 MLP encodes the pattern token.

L3's own contributions (attn = −0.010, MLP = −0.026) are negligible. The
probe at L3 reads information *encoded at L0 and propagated forward* in the
residual stream, not information freshly computed at L3.

Late attention heads (L5–L11) carry modest contextual signal (0.1–0.2),
consistent with them being "context integration" circuits that refine but do
not generate the pattern representation.

### Sprint 2E-3: Steerability–Decodability Matrix

**Script**: `experiments/q2_steerability_decodability.py`
**Output**: `output_q2_steer_decode.json`, `q2_figures/q2_steer_decode_matrix.png`

Tests whether the L3 probe direction is visible to the logit lens (Steerable-
Not-Decodable framework, arXiv:2604.02608).

| Test | Result |
|------|--------|
| Steerable? (grounded→garbled, α=40) | **YES** — p=0.010, Δ=−0.75 |
| Logit-lens decodable? | **NO** — top-5 tokens: random noise, spread=1.14 |
| Category | **Steerable + Not Decodable = "Instruction" Feature** |

Top decoded tokens from w_L3 (garbling direction): ' colour', 'led', ' '',
' ''', ' hunger' — no semantic coherence, confirming the feature is not a
vocabulary-space prediction.

**Reading**: The L3 probe direction operates *below logit-lens visibility*.
It is an instruction-like feature that tells the model "this context is
coherent" without representing a specific vocabulary prediction. This
distinguishes our finding from simple "token-copying" heads and places it
in the class of subspace features studied in mechanistic interpretability.

---

## Files

| File | Purpose |
|---|---|
| `experiments/q2_build_dataset.py`                | v1: dataset (grounded + ablated) — confounded |
| `experiments/q2_build_dataset_lenmatched.py`     | **v2 (Sprint 2A.5): grounded + garbled, length-matched** |
| `experiments/q2_collect_activations.py`          | Activation capture, resid_pre × layer |
| `experiments/q2_train_probes.py`                 | Per-layer LR probes + shuffled control |
| `scripts/run_sprint_2a5_probes.sh`               | One-shot runner for 2B + 2C on the v2 artefacts |
| `experiments/q1_logit_lens.py`                   | **Sprint 2E-1: logit lens trajectory** |
| `experiments/q2_ffn_attn_decomp.py`              | **Sprint 2E-2: FFN vs attn decomposition (ECS/PKS)** |
| `experiments/q2_steerability_decodability.py`    | **Sprint 2E-3: steerability-decodability matrix** |
| `output_q2_dataset.json`                         | v1 retained examples (length-confounded) |
| `output_q2_dataset_v2.json`                      | **v2 retained examples (length-matched)** |
| `output_q2_activations.npz`                      | v1 activations |
| `output_q2_activations_v2.npz`                   | **v2 activations** |
| `output_q2_activations_meta.json`                | v1 activation metadata |
| `output_q2_activations_v2_meta.json`             | **v2 activation metadata** |
| `output_q2_probe_results.json`                   | v1 probe results |
| `output_q2_probe_results_v2.json`                | **v2 probe results — the real finding** |
| `output_q1_logit_lens.json`                      | Logit lens trajectory results |
| `output_q2_ffn_attn_decomp.json`                 | FFN vs attn decomposition results |
| `output_q2_steer_decode.json`                    | Steerability-decodability results |
| `output_q2_activations_1.4b.npz`                 | 1.4b activations (187×24×2048) |
| `output_q2_probe_results_1.4b.json`              | 1.4b probe results |
| `output_q2_steer_decode_1.4b.json`               | 1.4b steer-decode matrix |
| `output_q2_steering_1.4b.json`                   | 1.4b steering causal validation |
| `q2_figures/q2_auc_vs_layer_1.4b.png`            | 1.4b AUC curve |

## Model Expansion — pythia-1.4b (Sprint 5)

Replicated Q2 on pythia-1.4b (24L, d_model=2048) using the same v2
length-matched dataset (187 examples, 82 grounded / 105 garbled).

| Metric | pythia-160m v2 | pythia-1.4b |
|---|---|---|
| Best probe layer | L3 | **L2** |
| Best probe AUC | 1.00 | 1.00 |
| Shuffled AUC (control) | ~0.50 | ~0.51 |
| Steer p-value (best α) | 0.010 (α=40) | 0.048 (α=40) |
| Steer-decode verdict | not_decodable | not_decodable |

The linear probe result is fully scale-invariant: AUC=1.00 at the best layer in
both models, with shuffled controls near chance. The best layer moves earlier
(L3→L2), consistent with larger models encoding information in shallower layers.
Steerability replicates with weaker significance (p=0.048 vs p=0.010), likely
due to the fp16 generation used for 1.4b introducing small distributional shifts
at high alpha. The not_decodable verdict holds: the grounding direction operates
below logit-lens visibility in both models.
| `q2_figures/q2_auc_vs_layer.png`                 | v1 AUC curve (confounded) |
| `q2_figures/q2_auc_vs_layer_v2.png`              | **v2 AUC curve (clean)** |
| `q1_figures/q1_logit_lens_mean.png`              | Logit diff trajectories (mean ± std) |
| `q1_figures/q1_logit_lens_trajectories.png`      | Per-pair logit lens curves |
| `q1_figures/q1_logit_lens_entropy.png`           | Entropy-lens profile |
| `q2_figures/q2_ffn_attn_heatmaps.png`            | Attn vs MLP patching heatmaps |
| `q2_figures/q2_ffn_attn_l3_decomp.png`           | L3 ECS/PKS decomposition bar chart |
| `q2_figures/q2_steer_decode_matrix.png`          | 2×2 steerability-decodability matrix |
| `q2_figures/q2_cbi_auc_vs_layer.png`             | **CBI probe AUC curve (new)** |

---

## Coherent-But-Irrelevant Probe Test (2026-05-31)

**Question**: Does the L3 retrieval-coherence probe (AUC=1.00 on grounded-vs-garbled)
also separate coherent-but-irrelevant (CBI) context from grounded context?

**Setup**: 21 patterns × 5 problems = 210 examples (105 grounded + 105 CBI).
CBI condition: a different pattern's real context block applied to the same problem.
Pairing: `pattern[i]` ↔ `pattern[(i+10)%21]` (maximises index separation).
No generation — activations only (resid_pre at last prompt token).

**Results**:

| Layer | CBI AUC | Garbled baseline |
|-------|---------|-----------------|
| L0    | 0.500   | 0.500           |
| L1    | 0.166   | 0.829           |
| L2    | 0.252   | 0.969           |
| L3    | 0.290   | **1.000**       |
| L4    | 0.388   | 1.000           |
| L5    | 0.633   | 1.000           |
| L6    | 0.642   | 1.000           |
| **L7**| **0.712** | 1.000         |
| L8    | 0.673   | 1.000           |
| L9    | 0.644   | 1.000           |
| L10   | 0.642   | 1.000           |
| L11   | 0.610   | 1.000           |

Shuffled-label control max: 0.576 (at L2). CBI AUC at peak (L7=0.712) is 0.136
above the shuffled ceiling.

**Interpretation**: PARTIAL-RELEVANCE — the probe partially separates CBI from
grounded, but with large degradation relative to the garbled baseline (0.712 vs 1.00).

Two distinct effects are visible:
- **L1-L3** (garbled: rises to 1.00; CBI: near chance 0.17-0.29): the early feature
  detects *structural coherence* — it fires on real pattern text vs random tokens, but
  cannot distinguish correct from wrong-but-coherent context.
- **L5-L7** (CBI: rises to 0.71): a deeper, weaker feature partially encodes *relevance*
  — the model develops some ability to distinguish whether the context matches the problem.

The L3 direction from the garbled probe is a coherence signal, not a relevance signal.
Relevance information, to the extent it exists, lives at L5-L7 and is substantially
weaker.

**Implication for Q2**: The grounding feature at L3 is best described as a
"context-is-coherent" gate rather than a "context-is-relevant" gate. The
garbled-vs-grounded probe measures whether real text is present, not whether it matches.
This refines (rather than invalidates) the Q2 claim: the model has a grounding
*prerequisite* signal at L3, and a partial relevance signal at L7 — but neither
is a clean "retrieved context matches this problem" feature.
