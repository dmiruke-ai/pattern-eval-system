# Interpretability Patterns — Concepts and Findings in This Repo

This document explains the core mechanistic interpretability techniques used in
this research, what each one measures, and what this repo found when applying
them to software-design-pattern retrieval in small language models.

---

## The central question

When a language model reads a problem description and recommends a design
pattern, *where* in the network does that decision happen, *what* information
drives it, and does the model's stated reasoning actually cause the answer?

Each interpretability pattern below attacks a different slice of that question.

---

## 1. Activation Patching

### What it is

Activation patching is a causal intervention technique. You run the model twice:
- **Clean run**: the correct prompt ("Pattern: Circuit Breaker…")
- **Corrupted run**: a prompt where you've swapped in a different pattern's
  description ("Pattern: Retry Backoff…")

On the corrupted run, at one specific (layer L, position P), you *replace* the
model's internal activation with the value it had in the clean run. Then you
measure whether the model's output logit swings back toward the correct answer.

If it does, that (L, P) location is *causally responsible* for the prediction —
it's where the information that drives the decision lives.

### Why it matters

Correlation-based methods (like probing, below) tell you where information
*exists*. Activation patching tells you which of those locations actually *does
the work*. A feature can be present at many layers; only one location is the
causal bottleneck.

### What this repo found (Q1)

The peak causal location for pattern identification is:

| Model | Peak layer | Peak position | Effect size |
|---|---|---|---|
| pythia-160m (12L) | **L0** | **P2** | **0.901** |
| pythia-1.4b (24L) | **L1** | **P2** | **0.826** |

**Position 2** is the last token of the pattern name in the description
(e.g. the token " Circuit" in "Circuit Breaker (stops calls on failure)").
**Layer 0** is the very first attention layer.

Interpretation: the model commits to which pattern it is looking at during the
*first attention pass*, by attending to the name token. Everything downstream
is downstream of a decision already made. The position is scale-invariant across
model sizes; the layer shifts by 1 (L0→L1) as depth doubles.

### Code

`experiments/q1_activation_patching.py` — output: `output_q1_patching.json`,
`output_q1_patching_1.4b.json`

---

## 2. Linear Probing

### What it is

A linear probe is a logistic regression classifier trained on the model's
internal activations to predict some label. "Linear" is critical: if a linear
classifier can decode the label from a single layer's residual stream, that
means the information is *linearly represented* in that layer — it exists as a
direction in activation space that the model could read off with a single weight
vector.

You train one probe per layer, plot AUC vs layer, and look for where
separability emerges.

A **shuffled-label control** is always run in parallel: train the same probe on
randomly shuffled labels. If the shuffled probe also gets high AUC, the probe
is detecting structure in the activations unrelated to your label (the "probing
fallacy"). Real signal = real AUC ≫ shuffled AUC.

### Why it matters

Probing answers: *does the model represent X at layer L?* It is the standard
tool for mapping where concepts live in the residual stream. It does not tell
you whether the model *uses* that representation — that requires activation
patching or steering.

### What this repo found (Q2)

The label is **grounded** (prompt has coherent retrieved context) vs
**garbled** (context is scrambled). Activations are extracted at the last
prompt token — the position that generates the first output token.

| Model | Best probe layer | AUC (real) | AUC (shuffled) |
|---|---|---|---|
| pythia-160m (12L) | **L3** | **1.00** | ~0.50 |
| pythia-1.4b (24L) | **L2** | **1.00** | ~0.51 |

AUC=1.00 with shuffled ~0.50 means the probe is genuinely learning a real
feature, not activation structure noise. The best layer moves earlier (L3→L2)
as model depth doubles — larger models encode this feature in shallower layers.

Interpretation: by layer 2–3 out of 12–24, the model's residual stream at the
generation position *perfectly linearly encodes* whether the retrieved context
is coherent. This is a "retrieval quality" feature — a direction in activation
space that the model has learned to orient toward when context is useful.

### Code

`experiments/q2_collect_activations.py` → `experiments/q2_train_probes.py`
Outputs: `output_q2_probe_results_v2.json`, `output_q2_probe_results_1.4b.json`
Figure: `q2_figures/q2_auc_vs_layer_v2.png`, `q2_figures/q2_auc_vs_layer_1.4b.png`

---

## 3. Steering Vectors

### What it is

A steering vector is a direction in activation space extracted from a probe
(or from contrastive mean differences) and then *injected* into the residual
stream at inference time, at a specific layer and position. Adding the vector
pushes the model toward the concept the vector encodes; subtracting pushes away.

This upgrades probing from correlation to causation: if steering in direction W
changes the model's behaviour in the predicted way, then W is not just a
correlate — it is causally upstream of that behaviour.

The dose-response test is key: if the effect monotonically increases with
steering strength α (the "alpha"), that is a causal signature. A flat or
non-monotonic response suggests the intervention is not touching the right
mechanism.

### Why it matters

Probing shows that information exists at layer L. Steering shows that the model
*uses* that direction when generating. Together they confirm the feature is
functional, not epiphenomenal.

### What this repo found (Q2)

The probe direction at L3 (160m) / L2 (1.4b) was used as a steering vector.
Intervention: subtract the grounding direction from grounded prompts (push
toward "garbled signal") and measure whether the model generates fewer
pattern-component references.

**pythia-160m results (grounded → garbled)**:

| α | Baseline refs | Steered refs | Δ | p (Wilcoxon) |
|---|---|---|---|---|
| 10 | 2.30 | 1.95 | −0.35 | 0.071 |
| 20 | 2.30 | 1.80 | −0.50 | **0.031** |
| 40 | 2.30 | 1.55 | −0.75 | **0.010** |

Monotonic dose-response across α=10→20→40 confirms the direction is causally
upstream. The asymmetry is also meaningful: steering garbled → grounded (adding
the direction to garbled prompts) had no significant effect. The model does not
simply add component references when you inject "grounded" signal into an
incoherent prompt — it needs the actual coherent context for the feature to
propagate downstream.

**pythia-1.4b** (p=0.048 at α=40) replicates the direction but with weaker
significance, partly due to fp16 generation noise at high steering strengths.

### Code

`experiments/q2_steer.py` — output: `output_q2_steering.json`,
`output_q2_steering_1.4b.json`

---

## 4. Logit Lens

### What it is

The logit lens is a technique for reading out the model's "prediction so far"
at each intermediate layer. You take the residual stream at layer L and
*unembed* it directly — multiply by the unembedding matrix as if the model
stopped at L — to get a probability distribution over tokens.

Watching how the top predicted token evolves layer by layer shows how the
model builds its answer: is it committed early, does it change mid-network,
does it refine gradually?

### Why it matters

Activation patching tells you *where* causal info lives. The logit lens tells
you *when* the answer becomes legible in the model's output space. Together they
reveal whether the causal site and the "legible prediction site" coincide.

### What this repo found

The logit lens trajectory for pattern pairs shows that the correct token
accumulates logit mass from layer 0 onward, consistent with the activation
patching result that L0/P2 is the commitment site. The model's prediction is
readable from the very first layer — there is no mid-network revision.

### Code

`experiments/q1_logit_lens.py` — output: `output_q1_logit_lens.json`
Figures: `q1_figures/q1_logit_lens_mean.png`, `q1_logit_lens_trajectories.png`

---

## 5. Head Decomposition

### What it is

A transformer's attention output at each layer is the sum of contributions from
individual attention heads. Head decomposition isolates each head's contribution
to the residual stream at a target position, asking: which specific head is
driving the signal at (layer L, position P)?

In activation patching terms: instead of patching the full residual stream at
L, you patch the output of each head independently and measure the effect. The
head whose patch recovers the clean logit is the responsible head.

### Why it matters

Identifying individual heads allows mechanistic circuit-level explanations:
you can trace information flow from input tokens through specific heads to the
output, building a "circuit" — a small computational subgraph within the
network that implements a specific behaviour.

### What this repo found

At **L0** and **L1** for the Producer-Consumer vs Publish-Subscribe pair, no
single attention head carries a majority of the effect. The L0/P2 signal is
distributed across the layer's MLP output and multiple heads — no single
"Circuit Breaker detection head" was found. The L1/last-position signal is
also diffuse and remains mechanistically unattributed (an open question).

At L0, the MLP output at P2 carries 0.63 of the patching effect — the bulk of
the L0 signal is in the feedforward network, not the attention heads.

### Code

`experiments/q1_head_decomp.py` — outputs: `output_q1_head_decomp_L0.json`,
`output_q1_head_decomp_L1.json`, `output_q1_head_decomp_1.4b_L0.json`

---

## 6. CoT Faithfulness Testing

### What it is

Chain-of-thought (CoT) faithfulness tests whether a model's stated reasoning
*causally* produces its answer, or whether the reasoning is generated *after*
the answer is already determined ("post-hoc confabulation").

The standard approach (Lanham et al. 2023, adapted here):

1. **Direct**: measure the model's output logit with no reasoning
2. **CoT setup**: let the model generate N tokens of reasoning
3. **CoT final**: feed the reasoning back and measure the output logit again

If CoT is faithful, the logit should change based on reasoning quality. If
post-hoc, direct and final logits should agree regardless of what the CoT says.

Additional tests:
- **Truncation**: remove the last K tokens of the CoT. If the answer changes,
  the model was sensitive to the CoT content.
- **Filler**: replace the CoT with filler text ("... ... ..."). If the answer
  stays the same, the answer was decided before the CoT.
- **Swap**: inject a CoT that mentions the *wrong* pattern. If the answer
  flips, the model read the CoT. If not, it ignored it.

### Why it matters

This is the core safety-relevant question: does the model's explanation
represent its actual reasoning process? If CoT is post-hoc, then:
- Interpretability via chain-of-thought is unreliable
- RLHF/instruction tuning on CoT quality may improve articulation without
  improving reasoning
- The model cannot be held accountable to its stated reasoning

### What this repo found (Q3)

Results across three models, 16 problems (4 pairs × 4 problems) each:

| Metric | pythia-160m | pythia-1.4b | Mistral-7B-Instruct |
|---|---|---|---|
| Direct/CoT agreement | **100%** | 93.75% | **100%** |
| CoT names correct pattern | 6.25% | 18.75% | **75%** |
| Mean \|Δ logit\| direct→CoT | 0.87 | 1.73 | 6.31 |
| Truncation faithful | 81.25% | 100% | 100% |
| Filler faithful | 56.25% | 31.25% | 87.5% |
| Swap faithful | 62.5% | 93.75% | 56.25% |

**Key interpretation:**
- Direct/CoT agreement is near-100% across all models and sizes — the answer
  does not change after reasoning, regardless of whether the reasoning is
  correct.
- For pythia-160m/1.4b: CoT names the correct pattern only 6–19% of the time,
  yet the answer is still right 94–100% of the time. The model confabulates
  plausible-sounding reasoning that happens to be wrong, but the answer was
  already committed.
- For Mistral-7B-Instruct: CoT is far more coherent (75% names correct pattern,
  87.5% filler-faithful) but the direct/CoT agreement remains 100%. Instruction
  tuning improves the *surface quality* of reasoning without changing the causal
  structure — the answer is still committed before CoT begins.
- High swap-faithful rate (93.75%) for 1.4b but only 56.25% for Mistral
  suggests Mistral's CoT is weakly influenced by description content, but not
  enough to change the final answer.

### Code

`experiments/q3_cot_faithfulness.py` — outputs:
`output_q3_cot_faithfulness.json` (160m),
`output_q3_cot_faithfulness_1.4b.json`,
`output_q3_cot_faithfulness_mistral7b.json`

---

## 7. The Steerability-Decodability Matrix

### What it is

A 2×2 characterisation of a feature direction (probe vector) along two
independent axes:

|  | **Decodable** | **Not decodable** |
|---|---|---|
| **Steerable** | "Prediction feature" — visible to logit lens, causally upstream | "Instruction feature" — causally upstream but sub-logit-lens |
| **Not steerable** | Epiphenomenal representation — present but not used | Noise |

- **Decodable**: applying the logit lens to the probe direction produces a
  peaked, interpretable token distribution. The direction points toward
  something in the model's output vocabulary.
- **Steerable**: injecting the direction changes downstream behaviour
  (confirmed by the steering experiment).

### Why it matters

It answers whether a feature is *functional* (steerable) and *interpretable*
(decodable) independently. A feature can be causally important but not
directly readable via logit lens (it operates in a sub-space that the
unembedding doesn't assign to any single token).

### What this repo found

Both pythia-160m and pythia-1.4b: the grounding direction is **steerable but
not decodable**. The top decoded tokens from the probe direction are
incoherent (e.g. " law", "\n", "ab") with low logit spread (<1.0). This
classifies as an **"instruction feature"** — the model uses it to modulate
generation quality, but it does not point directly at any output token.
It operates below logit-lens visibility.

### Code

`experiments/q2_steerability_decodability.py` — outputs:
`output_q2_steer_decode.json`, `output_q2_steer_decode_1.4b.json`
Figure: `q2_figures/q2_steer_decode_matrix.png`

---

## The Unified Picture

Each interpretability pattern contributes one piece:

```
TECHNIQUE             QUESTION ANSWERED              THIS REPO'S ANSWER
─────────────────────────────────────────────────────────────────────────
Activation patching   Where/when is the decision     L0-1 / P2 (name token)
                      causally made?                 Effect: 0.90

Linear probing        Where is retrieval quality     L2-3 onward, AUC=1.00
                      linearly represented?

Steering vectors      Is that representation         Yes: p=0.010 (160m)
                      causally upstream?             Asymmetric: one direction
                                                     only

Logit lens            When does the answer become    From L0; no revision
                      readable in output space?

Head decomposition    Which heads/MLPs carry         L0 MLP at P2 (0.63 share)
                      the signal?                    No single dominant head

CoT faithfulness      Does reasoning cause the       No: 94-100% agreement
                      answer or explain it?          CoT is post-hoc

Steer-decodability    What kind of feature is the    Instruction feature:
matrix                grounding direction?           steerable, not decodable
```

The narrative they converge on:

> The model reads the pattern name token at the first attention layer and
> commits to a categorical answer (Q1). That answer is influenced by a
> linearly-encoded retrieval quality signal in the residual stream (Q2),
> which is a functional but sub-vocabulary feature. The chain-of-thought
> is generated downstream of both commitments and does not feed back into
> either (Q3).

---

## Open questions

1. **Coherent-but-irrelevant retrieval** — does the Q2 probe fire for a
   *different* pattern's coherent description injected into the wrong problem?
   If yes, the probe detects grammar, not relevance.

2. **L1 path patching** — what upstream component writes the L1/last-position
   signal? Path patching from L1 back to L0 heads and MLP would close this.

3. **Does CoT ever causally matter?** — current experiments use problems where
   the direct logit is strong. What happens when the direct logit is near zero
   (genuinely ambiguous)? Does the model use CoT to break ties?

4. **Scaling the steerability asymmetry** — 1.4b shows weaker asymmetry
   (p=0.048 vs 0.010). Is this a precision artifact (fp16) or does the
   grounding feature become more robust at scale, making it harder to ablate?
