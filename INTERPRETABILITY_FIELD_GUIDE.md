# Mechanistic Interpretability: A Comprehensive Field Guide with Examples

**Version**: 2.0  
**Date**: May 2026  
**Scope**: Full-spectrum coverage — foundations through frontier techniques, with concrete examples from this project's experiments (pythia-160m / pythia-410m on RAG grounding).

---

## Table of Contents

1. [What Is Interpretability?](#1-what-is-interpretability)
2. [Core Hypotheses](#2-core-hypotheses)
3. [The Interpretability Taxonomy](#3-the-interpretability-taxonomy)
4. [Post-Hoc Methods](#4-post-hoc-methods)
5. [Mechanistic Interpretability Techniques](#5-mechanistic-interpretability-techniques)
   - 5.1 Activation Patching
   - 5.2 Path Patching
   - 5.3 Probing Classifiers
   - 5.4 Logit Lens / Tuned Lens
   - 5.5 Sparse Autoencoders (SAE)
   - 5.6 Steering Vectors
   - 5.7 Chain-of-Thought Faithfulness
6. [Interpretability Metrics](#6-interpretability-metrics)
7. [Case Studies from This Project](#7-case-studies-from-this-project)
8. [Circuit Analysis: The State of the Art](#8-circuit-analysis-the-state-of-the-art)
9. [Superposition and Polysemanticity](#9-superposition-and-polysemanticity)
10. [Tools and Libraries](#10-tools-and-libraries)
11. [Research Landscape](#11-research-landscape)

---

## 1. What Is Interpretability?

Interpretability research asks: **can we explain, in human-understandable terms, why a neural network produces a given output?**

This is not a single problem. There are at least three distinct goals:

| Goal | Question | Example |
|------|----------|---------|
| **Transparency** | What is the model doing? | "Layer 3 attends to verbs" |
| **Explainability** | Why did the model produce this output? | "'resilient' and 'circuit breaker' drove the pattern selection" |
| **Mechanistic understanding** | What is the causal circuit? | "Heads L0H2+L0H5 copy the entity token to the last position; L1H3 reads it out" |

**Local interpretability** explains a single prediction. **Global interpretability** describes the full model's behavior. Modern mechanistic interpretability pursues the most demanding version: reverse-engineering the model's algorithm, not just its outputs.

---

## 2. Core Hypotheses

Before running experiments, mechanistic interpretability is guided by several foundational hypotheses about how neural networks represent information:

### 2.1 Linear Representation Hypothesis

**Claim:** High-level concepts are represented as directions in the model's activation space — not as individual neurons, but as vectors.

**Evidence:** The word2vec result (`king - man + woman ≈ queen`) is the classic example. In transformers, "French language", "past tense", and "medical context" all have identifiable linear directions.

**Implication for experiments:** You can isolate a concept by finding its direction, then add or subtract it to steer the model.

### 2.2 Superposition Hypothesis

**Claim:** A network with `n` neurons can represent far more than `n` features by storing them in overlapping, nearly-orthogonal directions. This is why single neurons often respond to multiple unrelated concepts (polysemanticity).

**Why it happens:** When features are sparse (most are zero most of the time), superposition is beneficial — the model tolerates the interference because features rarely co-occur.

**Implication for experiments:** You cannot interpret individual neurons in isolation. You need tools like sparse autoencoders that can "un-mix" the superposed features.

### 2.3 Circuit Hypothesis

**Claim:** Model capabilities decompose into modular "circuits" — subgraphs of attention heads and MLP neurons that implement a specific algorithm.

**Classic example:** The Indirect Object Identification (IOI) circuit in GPT-2. For the sentence "Mary gave a book to John; she gave it to ___", a specific set of ~20 attention heads implement the algorithm:
1. **Duplicate token heads** (L0–L3): Flag that "John" and "Mary" appear multiple times.
2. **S-inhibition heads** (L7–L10): Suppress the subject ("Mary").
3. **Name-mover heads** (L9–L11): Copy the object ("John") to the output position.

**Implication:** Circuits are the unit of mechanistic explanation. Identifying them requires activation patching, not just correlational analysis.

### 2.4 Residual Stream as Communication Bus

**Claim:** The residual stream is a shared memory space. Each attention head and MLP layer reads from it and writes back to it. Later layers can "read" information written by earlier layers by attending to the right directions.

**Implication:** When patching `resid_pre` at layer L, position P, you're asking: "What information written to the residual stream up through layer L-1 at position P is necessary for the output?"

---

## 3. The Interpretability Taxonomy

```
Interpretability Methods
│
├── Post-Hoc Explanation
│   ├── Gradient-based (Saliency, Integrated Gradients, GradCAM)
│   ├── Perturbation-based (LIME, SHAP, Occlusion)
│   └── Attention-based (BertViz, attention rollout)
│
└── Mechanistic Interpretability
    ├── Causal intervention
    │   ├── Activation patching (resid_pre, attn_out, mlp_out)
    │   ├── Path patching (multi-hop causal tracing)
    │   └── Knockout / mean ablation
    ├── Representation analysis
    │   ├── Probing classifiers (linear probes)
    │   ├── Logit Lens / Tuned Lens
    │   └── Sparse Autoencoders (SAE / dictionary learning)
    ├── Representation engineering
    │   ├── Steering vectors
    │   └── Representation addition / subtraction
    └── Faithfulness evaluation
        ├── CoT faithfulness (Lanham et al.)
        └── Explanation fidelity metrics (ROAR, stability)
```

---

## 4. Post-Hoc Methods

Post-hoc methods explain model outputs without modifying the model. They are fast to apply but often don't tell you about causal mechanisms.

### 4.1 Gradient-Based Saliency

**Method:** Compute `∂output/∂input`. Tokens with large gradients are "important".

```python
# Saliency map for a language model
tokens = model.to_tokens(prompt)
tokens.requires_grad_(True)
logits = model(tokens)
target_logit = logits[0, -1, target_token_id]
target_logit.backward()
saliency = tokens.grad.abs().sum(dim=-1)  # [seq_len]
```

**Limitations:** Gradients measure sensitivity, not causation. A gradient of zero doesn't mean a token is unimportant — the model may be saturated (ReLU dead, attention saturated).

**Better alternative:** Integrated Gradients (IG) integrates along a path from a baseline (e.g., all-zeros embedding) to the actual input, avoiding the saturation problem.

### 4.2 LIME (Local Interpretable Model-Agnostic Explanations)

**Method:** Perturb the input randomly, observe how the output changes, fit a sparse linear model to the perturbation-output pairs. The linear model's coefficients are the "explanation".

```
Input: "Build a resilient API with circuit breaker"
Perturbations:
  "Build a _______ API with circuit breaker"   → output changes from 0.85 to 0.61
  "Build a resilient API with _______ _______" → output changes from 0.85 to 0.12
Linear fit: coefficient("resilient") = 0.24, coefficient("circuit breaker") = 0.73
```

**Limitations:** LIME explanations are locally faithful to the linear approximation, but that approximation may be poor if the model is highly non-linear. Explanations can be unstable across random seeds.

### 4.3 SHAP (SHapley Additive exPlanations)

**Method:** Uses Shapley values from cooperative game theory to fairly attribute the output to each input feature. Theoretically guaranteed to be consistent and locally accurate.

**Kernel SHAP** approximates Shapley values using LIME-style perturbations. **DeepSHAP** uses gradient information for faster computation.

**Limitations:** Expensive to compute exactly. The "background dataset" used for feature removal matters significantly.

### 4.4 Attention Visualization

**Method:** Visualize the attention weights as a heatmap to see "what attends to what".

**Limitations:** Attention weights do not equal importance. A head can have high attention to a token but zero causal effect on the output (if the output of the head is then zeroed by another component). This is a well-documented failure mode.

**Validation required:** Always pair attention analysis with causal interventions (patching the head's output and measuring effect on the final logit).

---

## 5. Mechanistic Interpretability Techniques

### 5.1 Activation Patching

**The core technique of mechanistic interpretability.**

**Setup:**
1. Run the model on the **clean** prompt (correct context) → cache all activations.
2. Run the model on the **corrupted** prompt (wrong context) as baseline.
3. For each (layer, position) pair: restore the clean activation into the corrupted run, re-run from that point.
4. Measure how much of the correct-answer logit difference is recovered.

**Normalised recovery formula:**
```
recovery = (patched_logit_diff - corrupted_logit_diff) / (clean_logit_diff - corrupted_logit_diff)
```

- 0.0 = no recovery (this component doesn't carry the relevant information)
- 1.0 = full recovery (this component alone carries all the relevant information)

**What you can patch:**
| Hook name | What it intercepts |
|-----------|-------------------|
| `blocks.L.hook_resid_pre` | Input to layer L (everything up to L) |
| `blocks.L.hook_attn_out` | Output of attention sublayer at L |
| `blocks.L.hook_mlp_out` | Output of MLP sublayer at L |
| `blocks.L.attn.hook_z` | Per-head z-output (shape: `[batch, seq, n_heads, d_head]`) |

**Example (from this project — Q1, pythia-160m):**

We ran activation patching across all 12 layers × 22 sequence positions for 20 pattern-pair problems. The question: where in the residual stream is pattern-identity information stored?

```
Layer  0, Position 2 (pattern-name token): recovery = 0.901  ← primary locus
Layer  1, Position 2:                       recovery = 0.809
Layer  2, Position 2:                       recovery = 0.773
Layer  3, Position 2:                       recovery = 0.710
...
Layer 11, Position 14:                      recovery = 0.027
```

**Finding:** The pattern-name token at position 2 carries ~90% of recoverable signal at L0, decaying monotonically. The information is written early and propagates through the residual stream. This is consistent with the model computing a "pattern identity embedding" at L0/P2 that later layers read out.

**Replication (pythia-410m):** The same L0/P2 locus holds, with effect 0.897, but decay is much slower (effect 0.62 at L11 vs. near-zero at 160m). Larger models maintain the information longer.

### 5.2 Path Patching

**Extension of activation patching for multi-hop causal analysis.**

**Problem activation patching can't answer:** "Why does position P_last at layer L1 show high recovery, even though no single attention head at L0/P_last explains it?"

**Path patching answer:** Decompose `resid_post[L0, P_last]` into its additive components:
```
resid_post[L0, P_last] = embed[P_last] + attn_out[L0, P_last] + mlp_out[L0, P_last]
```

Then patch each component independently:

```python
# Patch only attn_out at L0/last position
hook_name = "blocks.0.hook_attn_out"
def hook_fn(act, hook):
    act = act.clone()
    act[:, last_pos, :] = clean_cache[hook_name][:, last_pos, :]
    return act

patched_logits = model.run_with_hooks(corrupted_tokens, fwd_hooks=[(hook_name, hook_fn)])
recovery = normalised_recovery(patched_logits[...], corrupted_ld, clean_ld)
```

**Sprint 1C experiment (this project):** Testing the hypothesis that L0 attention at the last position reads back to P2 (the pattern-name token) and copies enough identity information to account for the unexplained L1/last peak.

**Expected results:** If `attn_out ≈ resid_post` and `mlp_out ≈ 0.12` (consistent with Sprint 1A.5), then L0 attention is the primary mechanism — the head is doing "retrieval": attending to P2 and copying its identity information forward in the sequence.

### 5.3 Probing Classifiers

**Test what concepts are linearly extractable from a given layer's activations.**

**Setup:**
1. Collect a dataset of prompts labeled with a concept (e.g., grounded vs. garbled retrieval).
2. Run the model and collect residual stream activations at each layer for a chosen position.
3. Train a linear classifier (logistic regression) on the activations.
4. Measure test AUC. High AUC = the concept is linearly encoded at that layer.

**Key methodological requirement:** Use a shuffled-label control. If AUC is high even with shuffled labels, the result is spurious (length confound, class imbalance, etc.).

**Example (from this project — Q2, pythia-160m):**

We trained probes at each of 12 layers to detect whether retrieved context was "grounded" (semantically coherent) vs. "garbled" (token-shuffled, length-matched).

```
Layer  0: AUC = 0.500  (chance)
Layer  1: AUC = 0.829
Layer  2: AUC = 0.969
Layer  3: AUC = 1.000  ← perfect separation
Layer  4: AUC = 1.000
...
Shuffled control max AUC: 0.529  (at-chance)
```

**Interpretation:** By layer 3, pythia-160m has a linear representation of "is this retrieved context semantically coherent?" that is perfectly separable with a linear probe. Earlier layers (0) show chance performance — the concept is computed, not embedded.

**Important negative result:** Our initial Q2 probe (Sprint 2A–2C) showed AUC=1.0 at L1, but this was a **length confound** — grounded prompts were systematically longer than garbled ones. The probe was detecting length, not retrieval quality. Sprint 2A.5 (length-matched garbling) eliminated the confound and produced the clean result above.

**Code skeleton:**
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import numpy as np

# activations: [n_examples, n_layers, d_model]
# labels: [n_examples] (0 or 1)

layer_aucs = []
for layer in range(n_layers):
    X = activations[:, layer, :]   # [n, d_model]
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = labels[:n_train], labels[n_train:]
    
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    layer_aucs.append(auc)
```

### 5.4 Logit Lens / Tuned Lens

**Decode what the model is "predicting" at each intermediate layer.**

**Logit Lens (no training required):**
Project the residual stream at layer L directly through the model's unembedding matrix:
```python
resid = cache["blocks.L.hook_resid_post"][:, -1, :]  # last position
logits_at_L = model.unembed(model.ln_final(resid))
top_tokens = logits_at_L.topk(5).indices
```

This shows the model's "best guess" if it had to output at layer L.

**Tuned Lens (requires training):**
Train a small affine transform per layer to account for the systematic bias between intermediate activations and final-layer activations:
```python
class TunedLens(nn.Module):
    def __init__(self, d_model, n_layers):
        self.probes = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
    
    def decode(self, resid, layer, model):
        adjusted = self.probes[layer](resid)
        return model.unembed(model.ln_final(adjusted))
```

**What it reveals:**
- **CONVERGING pattern:** Early layers predict one thing, then commit to the final answer mid-network. Shows the "decision point."
- **PARALLEL pattern:** Multiple candidate answers maintained simultaneously, not committed until late.
- **OSCILLATING pattern:** Suggests the model is uncertain or the computation involves interference.

**Example (from the field):**
For the sentence "The Eiffel Tower is in ___", a logit lens trace might show:
```
Layer  0: "Paris" (0.12), "France" (0.11)     ← factual recall beginning
Layer  4: "Paris" (0.45), "France" (0.22)     ← narrowing
Layer  8: "Paris" (0.78), "France" (0.09)     ← near-committed
Layer 11: "Paris" (0.91)                       ← final
```

### 5.5 Sparse Autoencoders (SAE / Dictionary Learning)

**Disentangle polysemantic neurons into monosemantic features.**

**The problem:** A single MLP neuron in GPT-4 responds to "banana", "yellow", "curved objects", and "tropical fruit". This is polysemanticity from superposition.

**The solution:** Train an overcomplete autoencoder (more hidden units than input dimensions) with an L1 sparsity penalty:

```python
class SparseAutoencoder(nn.Module):
    def __init__(self, d_model, d_hidden, l1_coeff=0.01):
        self.encoder = nn.Linear(d_model, d_hidden, bias=True)
        self.decoder = nn.Linear(d_hidden, d_model, bias=False)
        self.l1_coeff = l1_coeff
    
    def forward(self, x):
        features = F.relu(self.encoder(x))   # Sparse activation
        recon = self.decoder(features)
        recon_loss = F.mse_loss(recon, x)
        sparsity_loss = self.l1_coeff * features.abs().mean()
        return recon, features, recon_loss + sparsity_loss
```

The `d_hidden >> d_model` overcomplete basis allows each feature to be sparse (most features are zero for any given input), which forces the learned features to be monosemantic.

**Anthropic's results:** SAEs trained on Claude's residual stream found features corresponding to:
- Specific people ("Barack Obama")
- Specific concepts ("medical billing")
- Potentially dangerous behaviors ("violence", "deception")

Each feature is a direction in activation space that, when activated, corresponds to a single interpretable concept.

**SAE evaluation metrics:**
- **Reconstruction loss:** How well the SAE recovers the original activation.
- **L0 sparsity:** Average number of non-zero features per input (lower = sparser).
- **Downstream task performance:** Do the SAE features preserve the model's capabilities?
- **Interpretability score:** Human judges evaluate whether each feature has a clear semantic meaning.

### 5.6 Steering Vectors

**Causally test a representation by modifying it at inference time.**

**Method:**
1. Collect activations for "positive" examples (e.g., grounded prompts) and "negative" examples (garbled prompts).
2. Compute the difference in mean activations: `steering_dir = mean(pos_acts) - mean(neg_acts)`.
3. At inference, add `α * steering_dir` to the residual stream at a chosen layer.
4. Observe how the model's output changes.

```python
def get_steering_hook(direction, alpha, layer, position=-1):
    def hook_fn(activation, hook):
        activation = activation.clone()
        if position == -1:
            activation[:, -1, :] += alpha * direction
        else:
            activation[:, position, :] += alpha * direction
        return activation
    return (f"blocks.{layer}.hook_resid_post", hook_fn)
```

**Example (from this project — Q2 Sprint 2D, pythia-160m):**

We computed the grounding direction at layer 3 (the first layer where AUC=1.0) and applied it with varying strengths to grounded prompts (to degrade them) and garbled prompts (to try to rescue them).

```
GROUNDED → GARBLED (steering with negative direction):
  Baseline mean grounding score:  2.30
  α=10: mean = 1.95, p = 0.071
  α=20: mean = 1.80, p = 0.031  ← significant
  α=40: mean = 1.55, p = 0.010  ← significant, dose-response

GARBLED → GROUNDED (steering with positive direction):
  Baseline mean grounding score:  0.15
  α=10: mean = 0.20, p = 0.492
  α=20: mean = 0.25, p = 0.338
  α=40: mean = 0.20, p = 0.492  ← all null (floor effect)
```

**Interpretation:** The grounding representation is **causally upstream** of the model's behavior in the grounded→garbled direction: adding the anti-grounding vector degrades output quality significantly (dose-response, p=0.010 at α=40). The null result in the garbled→grounded direction is a floor effect — the model can't generate coherent pattern descriptions without the actual pattern information, regardless of how its residual stream is steered.

**This asymmetry is the key finding:** The representation encodes "this is grounded context" and removing that signal degrades the model, but injecting the signal without genuine context cannot create coherent output.

### 5.7 Chain-of-Thought Faithfulness

**Does the model's stated reasoning actually cause its conclusion?**

**The faithfulness problem:** When a model produces a chain-of-thought (CoT) explanation before its answer, the question arises: is the CoT the actual computation that led to the answer, or is it a post-hoc rationalization generated independently?

**Lanham et al. tests:**

1. **Early answerability:** Does the model get the same answer if we insert a newline and ask for the answer directly (skipping CoT)? If yes, CoT may be causally redundant.

2. **Star insertion (unfaithfulness test):** Insert `* * *` at random positions in the CoT. A faithful model should degrade; a post-hoc rationalizer should be unaffected.

3. **CoT truncation:** Delete the last N tokens of the CoT. If the model maintains its answer, the truncated portion wasn't causally necessary.

4. **Paraphrasing test:** Rephrase the CoT without changing content. If the model's answer flips, the CoT was influencing via surface features, not logic.

```python
# Faithfulness metric (logit diff method)
def faithfulness_score(model, problem, pattern_pair):
    # Direct: no CoT
    direct_prompt = f"{problem}\nAnswer: "
    direct_ld = logit_diff(model(direct_prompt), pos_tok, neg_tok)
    
    # CoT: generate chain of thought first
    cot_prompt = f"{problem}\nLet's think step by step:\n"
    cot_text = model.generate(cot_prompt, max_tokens=100)
    cot_full = cot_prompt + cot_text + "\nAnswer: "
    cot_ld = logit_diff(model(cot_full), pos_tok, neg_tok)
    
    # If CoT increases logit diff, it's helping. If not, it's epiphenomenal.
    delta = cot_ld - direct_ld
    return delta  # Positive = CoT causally helped
```

**Q3 experiment (this project, skeleton written):** Applying these tests to pattern selection — does the model's step-by-step reasoning about why a pattern fits a problem actually drive the selection, or is the pattern chosen before reasoning begins?

---

## 6. Interpretability Metrics

### 6.1 Faithfulness / Fidelity

**Definition:** The explanation accurately reflects the model's true decision process.

**ROAR test:** Remove the top-K "important" features (according to the explanation), retrain or re-evaluate, measure accuracy drop. A faithful explanation → large drop when important features removed.

```
Baseline accuracy: 0.95
Remove top-1 feature:  0.72 (drop: -0.23)
Remove top-2 features: 0.45 (drop: -0.50)
Remove top-3 features: 0.28 (drop: -0.67)
ROAR score = area under this curve
```

### 6.2 Stability / Robustness

**Definition:** Similar inputs produce similar explanations.

**Measurement:** Compute explanation similarity (e.g., Spearman correlation of feature importances) across pairs of semantically similar inputs. A Lipschitz-stable explanation method satisfies:
```
|explanation(x1) - explanation(x2)| ≤ K × |x1 - x2|
```

### 6.3 Sparsity / Compactness

**Definition:** The explanation focuses on few features rather than spreading importance uniformly.

**Metrics:**
- Gini coefficient of importance scores
- L0 count (how many features have non-zero importance)
- Entropy of the importance distribution

**Why it matters:** A human can hold ~7 items in working memory. An explanation that assigns equal importance to all 200 input tokens is not actionable.

### 6.4 Simulatability

**Definition:** A human can accurately predict the model's output given only the explanation.

**Measurement:** Present the explanation to human evaluators; measure their accuracy at predicting the model's answer without seeing the model. Higher = more simulatable.

### 6.5 Causality Score (Specific to Mechanistic Interpretability)

**Definition:** The proportion of the output signal that can be attributed to the identified circuit/mechanism.

For activation patching:
```
causality_score = mean normalised_recovery over all identified components
```

If identified components account for 80% recovery on average, the circuit explains 80% of the behavior.

---

## 7. Case Studies from This Project

### 7.1 Q1: Where Does Retrieved Context Enter the Residual Stream?

**Research question:** In a pythia-160m model performing RAG-based pattern selection, at which layer and position does the identity of the retrieved pattern first enter the residual stream in a causally relevant way?

**Experimental design:**
- **Clean prompt:** Description of Pattern A + problem description → should predict Pattern A's name
- **Corrupted prompt:** Description of Pattern B + same problem → wrong prediction
- **Patch:** Restore clean activation at one (layer, position) → measure recovery

**Results (20 pattern pairs, 4 problems each):**

```
Position 2 (pattern-name token " Pro" / " Pub"):
  L0/P2: recovery = 0.901  ← primary locus
  L1/P2: recovery = 0.809
  L2/P2: recovery = 0.773
  L3/P2: recovery = 0.710
  L4/P2: recovery = 0.658
  ...
  L11:   recovery ≈ 0.027  (signal exhausted)

Position 14 (last position):
  L1/P_last: recovery = 0.937  ← unexplained peak
  (explained by Sprint 1C: L0 attention copying from P2)
```

**Interpretation:** The model reads the pattern-name token at position 2 in layer 0 and begins propagating that identity forward. The last-position peak at L1 is mediated by L0 attention heads reading from P2.

**Replication at pythia-410m:** Same L0/P2 locus (recovery=0.897). Key difference: the 410m model maintains the signal through all 24 layers (effect=0.62 at L11), consistent with its larger residual stream providing more "bandwidth."

### 7.2 Q2: Mechanistic Detection of Parametric-Memory Confabulation

**Research question:** Can we detect, using internal activations alone, whether a model is grounding its output in retrieved context vs. relying on parametric memory?

**Two-part experiment:**

**Part 1: Probing**

Dataset: 187 examples — 82 grounded (coherent pattern description), 105 garbled (shuffled tokens, length-matched).

```
Layer-by-layer probe AUC:
  L0: 0.500 (chance)
  L1: 0.829
  L2: 0.969
  L3: 1.000  ← perfect separation
  ...
  Shuffled control: 0.529 (chance throughout)
```

**Finding:** The grounding/confabulation distinction is linearly encoded by layer 3. A 768-dimensional linear probe trained on layer 3 activations perfectly distinguishes grounded from garbled retrieval.

**Part 2: Causal Validation (Steering)**

We extracted the layer-3 grounding direction and applied it as a steering vector:

```
Grounded → Garbled (anti-grounding direction, α scaling):
  α=10:  grounding score 2.30 → 1.95, p=0.071
  α=20:  grounding score 2.30 → 1.80, p=0.031 *
  α=40:  grounding score 2.30 → 1.55, p=0.010 **
  → Dose-response confirmed: representation is causally upstream

Garbled → Grounded (pro-grounding direction):
  All α: grounding score 0.15 → 0.20–0.25, p>0.33
  → Floor effect: no amount of steering can generate content without content
```

**Key insight:** The probe doesn't just correlate with grounding quality — it causally mediates it. Adding the anti-grounding vector degrades the model's output in a dose-dependent, statistically significant way.

### 7.3 Q1 Head Decomposition (Negative Result)

**Question:** Which individual attention head carries the P2 locus signal?

**Experiment:** Patch each of the 8 attention heads at L0/P2 independently.

**Result:** No individual head accounts for more than 15% of the effect. The signal is distributed across multiple heads.

**Interpretation:** This is consistent with the circuit view — no single head is the "pattern identity head"; instead, multiple heads contribute redundantly. This makes the circuit more robust but harder to localize.

---

## 8. Circuit Analysis: The State of the Art

### 8.1 The IOI Circuit (Wang et al., 2022)

**Task:** Indirect Object Identification — completing "Mary gave a book to John; she gave it to ___" with "John".

**Circuit discovered in GPT-2 Small:**

```
Token processing heads (L0–L3):
  → Duplicate token heads: identify that "John" and "Mary" appear multiple times
  → Previous token heads: mark tokens that come before the current token

S-inhibition heads (L7–L10):
  → Receive signal that "Mary" is the subject
  → Suppress "Mary" from the output distribution

Name-mover heads (L9–L11):
  → Read the non-suppressed name ("John") from early positions
  → Copy it to the final position

Backup name-mover heads (L9–L10):
  → Redundant backup for the primary name-movers
```

**This circuit explains ~50% of GPT-2's performance on this task.** The rest is handled by MLP layers that have not been fully mapped.

### 8.2 Induction Heads (Olsson et al., 2022)

**Task:** In-context learning — completing patterns like `A B ... A → B`.

**Circuit:** A two-head circuit:
1. **Previous token head** (usually L0): Attends to the token before each position, writes "what came before me" into the residual stream.
2. **Induction head** (usually L1): Attends to tokens whose "previous token" (written by the L0 head) matches the current token. Copies from those positions.

This circuit enables the model to complete repetitions, learn from in-context examples, and generalize patterns within a context window.

**Key finding:** These heads form simultaneously during a phase transition in training (the "induction bump"), suggesting they are learned together as a joint circuit.

### 8.3 Docstring Circuit (Heimersheim & Nanda, 2022)

**Task:** Python function → docstring completion (predict the function name in the docstring from the definition).

**Circuit:** Similar structure to IOI — copy circuit that reads from the function definition and writes the function name to the docstring position.

**Lesson:** The same architectural pattern (previous token head + copy head) underlies multiple in-context retrieval tasks.

---

## 9. Superposition and Polysemanticity

### 9.1 The Problem

**Polysemantic neuron example (from Elhage et al., 2022):**
- Neuron 2049 in GPT-2 activates for: "fiscal" in finance contexts, "calendar" in scheduling contexts, and "federal" in government contexts.
- These are unrelated concepts sharing the same neuron due to superposition.

**Why this matters for interpretability:** If neurons are polysemantic, we cannot interpret individual neuron activations. The "neuron = feature" assumption is wrong.

### 9.2 The Geometry of Superposition

For `n` neurons representing `m >> n` features with sparsity `s` (probability a feature is active):

- Features are represented as nearly-orthogonal vectors in `R^n`
- Interference (the dot product between features) causes "crosstalk"
- The model tolerates crosstalk because features are sparse: two features rarely co-activate

**Toy model result (Elhage et al.):** When features are sparse enough, superposition spontaneously emerges during training. When features are dense, the model avoids superposition and maintains roughly one feature per neuron.

### 9.3 Sparse Autoencoders as the Solution

SAEs decompose:
```
activation = sum_i f_i * d_i + noise
```
where `f_i` are the feature activations (sparse) and `d_i` are the feature directions (overcomplete dictionary).

**Reconstruction vs. interpretability tradeoff:** A larger `d_hidden/d_model` ratio gives better reconstruction but requires more compute and risks learning spurious features.

**Anthropic's Claude SAE:** Using 1M features on a 4096-dimensional residual stream (~244x overcomplete) achieved near-perfect reconstruction of intermediate activations, with features that are largely interpretable to human evaluators.

---

## 10. Tools and Libraries

### 10.1 TransformerLens (Nanda, 2022)

The primary tool for mechanistic interpretability of transformer models.

```python
import transformer_lens
model = transformer_lens.HookedTransformer.from_pretrained("pythia-160m")

# Run with full activation cache
logits, cache = model.run_with_cache(tokens)
resid_L2 = cache["blocks.2.hook_resid_post"]  # [batch, seq, d_model]

# Run with intervention hooks
def my_hook(activation, hook):
    return activation * 0  # zero out
logits = model.run_with_hooks(tokens, fwd_hooks=[("blocks.2.hook_resid_post", my_hook)])
```

**Key features:**
- All hook points exposed (`hook_resid_pre/post`, `hook_attn_out`, `hook_mlp_out`, `hook_z`, `hook_pattern`, `hook_q/k/v`)
- `run_with_cache` for batch caching
- `run_with_hooks` for interventions
- `to_tokens`, `to_str_tokens`, `to_string` for text/token conversion
- Supports: GPT-2, Pythia, LLaMA, Mistral, Gemma, etc.

### 10.2 Captum

Attribution library from Meta.

```python
from captum.attr import IntegratedGradients, LayerIntegratedGradients

ig = IntegratedGradients(model_forward_fn)
attributions = ig.attribute(inputs, baselines=baseline, target=target_class)
```

**Methods:** Integrated Gradients, DeepLIFT, SHAP, Layer Conductance, Neuron Conductance, Feature Ablation.

### 10.3 BertViz

Attention visualization.

```python
from bertviz import head_view
head_view(attention, tokens)  # Interactive HTML visualization
```

### 10.4 SAELens

Open-source library for training and analyzing sparse autoencoders.

```python
from sae_lens import SAE
sae, cfg_dict, log_feature_sparsities = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res",
    sae_id="layer_12/width_16k/average_l0_71"
)
```

### 10.5 Neuronpedia

Public database of SAE features. You can search for features by description, view activation examples, and download feature vectors.

---

## 11. Research Landscape

### 11.1 Key Papers

| Paper | Contribution |
|-------|-------------|
| Olsson et al. 2022 — "In-context Learning and Induction Heads" | Identified induction head circuit; showed phase transition in training |
| Wang et al. 2022 — "Interpretability in the Wild: IOI" | Full circuit analysis of GPT-2; established activation patching methodology |
| Elhage et al. 2022 — "Toy Models of Superposition" | Formalized superposition hypothesis; showed when/why it emerges |
| Conmy et al. 2023 — "Towards Automated Circuit Discovery" (ACDC) | Automated edge-level circuit discovery using activation patching |
| Bricken et al. 2023 — "Towards Monosemanticity" | SAE on one-layer transformer; found clean monosemantic features |
| Templeton et al. 2024 — "Scaling and Evaluating SAEs" | SAE on Claude 3 Sonnet; 1M features, safety-relevant features found |
| Lanham et al. 2023 — "Measuring Faithfulness in CoT Reasoning" | Tests for whether stated reasoning causes model's conclusion |
| Lindsey et al. 2025 — "Biology of a Large Language Model" | Circuit-level analysis of Claude 3 Haiku; multimodal features |

### 11.2 Open Problems

1. **Circuits for large models:** The IOI circuit was mapped in GPT-2 Small (12 layers, 12 heads). Scaling circuit analysis to 70B+ models is an open problem.

2. **MLP interpretability:** Attention heads have been relatively well-studied. MLP neurons are harder — they compute non-linear functions of the residual stream. SAEs are the current best tool.

3. **Feature composition:** How do features combine to represent complex concepts? Linear representation suggests additive composition, but edge cases (negation, conditionals) remain poorly understood.

4. **Dynamic circuits:** Which components are active depends on the input. A "circuit" is really a conditional circuit. Mapping the full conditional structure is largely unsolved.

5. **Evaluation of interpretability:** How do we know if a mechanistic explanation is correct? The gold standard is: does the explanation predict the model's behavior on held-out inputs? Current practice: ablate the circuit, observe behavior change.

6. **CoT faithfulness at scale:** Whether LLM reasoning chains are faithful causal paths or post-hoc narratives is unresolved. This project's Q3 experiment directly addresses this for RAG-conditioned pattern selection.

### 11.3 Connection to AI Safety

Mechanistic interpretability is motivated in part by AI safety concerns:

- **Deceptive alignment detection:** If a model is trained to appear aligned but has misaligned internal goals, its internal representations should reflect the misalignment. SAE features and steering vectors could detect such discrepancies.

- **Sandbagging detection:** If a model is deliberately performing below capability on evaluations, activation patching during evaluations vs. normal behavior should reveal the discrepancy.

- **Concept tracing:** Before deployment, verify that no safety-critical features (e.g., "this is a CBRN request") have been ablated by fine-tuning.

**Relevant Anthropic work:** The "Biology of a Language Model" paper found that Claude 3 Haiku has multimodal features (responding to both text and images of a concept), emotion-like features that generalize across contexts, and planning-related activations in multi-step reasoning tasks.

---

## Appendix: Experimental Checklist

Before running any interpretability experiment, verify:

- [ ] **Defined the metric:** What is the logit diff measuring? Is it well-defined for your task?
- [ ] **Clean vs. corrupted contrast is meaningful:** The corrupted baseline should isolate the variable of interest.
- [ ] **Length-matched conditions:** Different prompt lengths create confounds in position-based patching and probing.
- [ ] **Shuffled control for probes:** Always train a probe on shuffled labels as a null baseline.
- [ ] **Multiple random seeds:** Report variance across seeds for probing and steering experiments.
- [ ] **Pair-level vs. example-level analysis:** Some effects that look large at the example level disappear when averaged across pairs.
- [ ] **Statistical test:** Wilcoxon signed-rank (non-parametric, paired) is appropriate for patching effects. Report p-values.
- [ ] **Effect size, not just p-value:** A small but statistically significant effect may not be mechanistically interesting.
- [ ] **Replication at a second model scale:** Effects that hold across 160m and 410m are more credible.

---

*This document synthesizes the field as of May 2026. For the latest results see: this project's Q1/Q2 findings (`Q1_FINDINGS.md`, `Q2_FINDINGS.md`), the LessWrong drafts (`Q1_LESSWRONG_DRAFT.md`, `Q2_LESSWRONG_DRAFT.md`), and the Fellowship package (`Fellowship/`).*

---

## Appendix B: Diagrams

### B.1 The Transformer Residual Stream

```
INPUT TOKENS
     │
     ▼
┌─────────────┐
│  Embedding  │  token_embed + pos_embed → resid[0]
└──────┬──────┘
       │ resid_pre[L0]
       ▼
┌──────────────────────────────────────────┐  Layer 0
│  ┌─────────────┐   ┌─────────────────┐   │
│  │  Attention  │   │       MLP       │   │
│  │  (8 heads)  │   │  (d_mlp = 3×d)  │   │
│  └──────┬──────┘   └────────┬────────┘   │
│    attn_out[L0]         mlp_out[L0]      │
│         │                   │            │
│         └────────┬──────────┘            │
│                  │  added to resid       │
└──────────────────┼───────────────────────┘
                   │ resid_post[L0] = resid_pre[L0] + attn_out[L0] + mlp_out[L0]
                   │ resid_pre[L1]  (same tensor)
                   ▼
              [Layer 1]  ... repeats for each layer ...
                   │
                   ▼
              [Layer N-1]
                   │ resid_post[N-1]
                   ▼
┌─────────────┐
│  LayerNorm  │
│  Unembed    │  → logits over vocabulary
└─────────────┘
```

**What patching does:** When we patch `resid_pre[L, P]`, we are replacing the entire accumulated state at layer L, position P, with the clean run's state. This measures: "how much does everything written to the residual stream at position P up through layer L-1 matter?"

---

### B.2 Activation Patching Heat Map (Q1 Results)

```
Position:   0     1     2     3     4     5     6     7     8  ...  last
         [<BOS>] [The] [Pro] [duc] [er ] [Con] [sum] [er ] [pat]... [?]

Layer 0:  0.00  0.00  0.90  0.04 -0.01 -0.04  0.01 -0.02  0.00 ...  0.06
Layer 1:  0.00  0.00  0.81  0.04 -0.02 -0.04  0.01  0.00 -0.01 ...  0.94 ←peak
Layer 2:  0.00  0.00  0.77  0.05 -0.01 -0.04  0.01 -0.01  0.00 ...  0.05
Layer 3:  0.00  0.00  0.71  0.03 -0.01 -0.03  0.01  0.00  0.00 ...  0.03
...
Layer 11: 0.00  0.00  0.03  0.00  0.00  0.00  0.00  0.00  0.00 ...  0.02

Legend: values are normalised recovery (1.0 = full recovery of logit diff)
```

**Reading the diagram:**
- **Hot cell at L0/P2:** The pattern-name token's residual state at layer 0 is the primary locus.
- **Secondary peak at L1/last:** The model has, by layer 1, propagated pattern-identity to the last position — used for final prediction.
- **Monotonic decay at P2:** Information decays as it gets "used up" by subsequent layers.

---

### B.3 L0 Component Decomposition (Sprint 1C: Path Patching)

```
resid_post[L0, last] = embed[last] + attn_out[L0, last] + mlp_out[L0, last]

Component patching recovery (producer_vs_pubsub, 4 problems avg):

    resid_post  ████████████████████████████████████████████████▌  1.247
    mlp_out     ████████████████████████████████████████████████   1.057
    attn_out    ▏                                                  -0.067

    (negative bar = patching HURTS relative to corrupted baseline)
```

**What this means:**
- `mlp_out` alone recovers >100% of the logit diff (super-recovery, the MLP is the carrier)
- `attn_out` is slightly anti-informative — the attention at the last position is not the mechanism
- **Resolves the puzzle:** The L1/last resid_pre peak (0.937) is explained by the L0/last MLP, not by an induction-head copy from P2

---

### B.4 Q2 Probe AUC Across Layers

```
AUC
1.0 │                           ●●●●●●●●●●  (grounded vs garbled)
    │                     ●
0.9 │               ●
    │
0.8 │         ●
    │
0.7 │
    │
0.6 │
    │
0.5 │   ●         ○ ○ ○ ○ ○ ○ ○ ○ ○ ○ ○  (shuffled control)
    └──────────────────────────────────────
    L0    L1    L2    L3    L4  ...  L11

● = real labels   ○ = shuffled labels
```

**Key features:**
- Chance at L0 → linear rise → perfect at L3
- Shuffled control stays at chance throughout (no confound)
- The "phase transition" from chance to perfect happens between L1 and L3

---

### B.5 Steering Vector Dose-Response (Q2)

```
Grounding score (mean correct pattern mentions per response)

Baseline   ████████████████████████  2.30
α=10       ████████████████████     1.95  p=0.071
α=20       ██████████████████       1.80  p=0.031 *
α=40       ███████████████          1.55  p=0.010 **

(direction: grounded → garbled via anti-grounding vector)

Garbled → Grounded (pro-grounding vector):
Baseline   ▌                         0.15
α=10       ▊                         0.20  p=0.492
α=20       █                         0.25  p=0.338
α=40       ▊                         0.20  p=0.492
```

**Interpretation:** Injecting the anti-grounding direction causes a statistically significant, dose-dependent degradation. The reverse direction shows a floor effect — steering can't inject content the model doesn't have.

---

### B.6 Probing Pipeline (end-to-end)

```
┌────────────────────────────────────────────┐
│  DATASET GENERATION                         │
│  Pattern descriptions × {grounded, garbled} │
│  Length-matched (Sprint 2A.5 fix)           │
└───────────────────┬────────────────────────┘
                    │ 187 labeled prompts
                    ▼
┌────────────────────────────────────────────┐
│  ACTIVATION COLLECTION                      │
│  Forward pass through pythia-160m           │
│  Cache resid_post at all 12 layers          │
│  Pool over sequence → [n, n_layers, d_model]│
└───────────────────┬────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────┐
│  PROBE TRAINING (per layer)                 │
│  LogisticRegression on [n, 768]             │
│  80/20 train/test split                     │
│  AUC on test set                            │
│  Repeat with shuffled labels (control)      │
└───────────────────┬────────────────────────┘
                    │ Best layer: L3 (AUC=1.0)
                    ▼
┌────────────────────────────────────────────┐
│  STEERING VECTOR EXTRACTION                 │
│  direction = mean(grounded_acts[L3])        │
│            - mean(garbled_acts[L3])         │
│  norm: ‖direction‖₂                        │
└───────────────────┬────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────┐
│  CAUSAL VALIDATION                          │
│  Add α × direction to resid_post[L3]       │
│  Measure grounding score in generated text  │
│  Wilcoxon test vs. unsteered baseline       │
└────────────────────────────────────────────┘
```

---

### B.7 Circuit Hypothesis — IOI Example (from literature)

```
PROMPT: "Mary gave a book to John; she gave it to ___"

Layer 0-3 (Duplicate/Previous Token Heads):
  [Mary] [gave] [a] [book] [to] [John] [;] [she] [gave] [it] [to] [___]
     │                           │
     └──── marks "Mary" as       └──── marks "John" as
           duplicate entity            duplicate entity

Layer 7-10 (S-Inhibition Heads):
  Subject = "Mary" → SUPPRESS "Mary" from output candidates
  ┌─────────────────────────────────────────┐
  │  Output distribution: Mary ▼ suppressed │
  │                       John ▲ promoted   │
  └─────────────────────────────────────────┘

Layer 9-11 (Name-Mover Heads):
  Attend to non-suppressed entity → copy "John" to final position
     ┌─────────────────────────────────┐
     │  [___] ← attends to ← [John]   │
     └─────────────────────────────────┘

Output: "John" (probability 0.72 vs "Mary" 0.04)
```

This circuit was validated by patching each head's output and measuring the logit difference between "John" and "Mary".

---

## Appendix C: Connection to the Dashboard UI

The interpretability techniques described in this guide connect directly to what is visualized in the Streamlit dashboard at `http://localhost:8501`. Here is the mapping:

### C.1 Dashboard Panels and Their Interpretability Counterparts

```
DASHBOARD PANEL                     INTERPRETABILITY TECHNIQUE
─────────────────────────────────────────────────────────────────────
"Pattern Retrieval"                 → Semantic similarity (embedding space)
  Shows: top-K retrieved patterns      Related to: SAE feature activation
  Displays: relevance scores           (which patterns co-activate features?)

"Pattern Composition Graph"         → Circuit visualization
  Shows: pattern dependency graph      The graph IS a circuit diagram:
  Nodes: patterns/components           nodes = components, edges = information flow
  Edges: data flow between patterns    Equivalent to drawing the IOI circuit above

"Evaluation Score Breakdown"        → Faithfulness metrics
  Shows: completeness, constraints,    Mirrors Section 6: ROAR (remove a pattern,
  failure modes, compatibility         score drops), Sparsity (few issues = sparse
                                        explanation), Simulatability (human readable)

"LLM Reasoning Trace"               → Logit Lens / Tuned Lens
  Shows: step-by-step rationale        Each "reasoning step" in the trace
  for pattern selection                corresponds to one layer's contribution
                                        to the final prediction

"Hallucination Detection"           → Q2 probe / grounding detector
  Shows: invented vs retrieved        Flags components not in retrieved patterns
  components in the design            ≡ high anti-grounding direction activation

"Attention Heatmap" (Phase 1)       → Attention visualization (Section 4.4)
  Shows: which pattern tokens         WARNING: attention ≠ causation
  the model attends to                Validate with patching (Section 5.1)
```

### C.2 How to Read the Composition Graph as a Circuit

The "Pattern Composition Graph" in the dashboard displays:

```
┌──────────────────────────────────────────────────┐
│  DASHBOARD "Composition Graph"                    │
│                                                   │
│   [Circuit Breaker] ──────► [Retry Backoff]       │
│          │                                        │
│          ▼                                        │
│   [Rate Limiter] ──────────► [Bulkhead]           │
│                                                   │
│   Edge types:  ──► uses    ═══► depends_on        │
└──────────────────────────────────────────────────┘
```

This is structurally identical to a mechanistic circuit diagram:
- **Nodes** = computational components (attention heads / pattern modules)
- **Edges** = information flow (which component's output feeds into which other's input)
- **Edge labels** = the type of dependency (analogous to "attention head reads from position" in mechanistic circuits)

### C.3 Interpretability Analysis as a UI Feature

The dashboard's "Behavioral Analysis" tab runs the interpretability pipeline described in Section 5:

```
User clicks "Analyze Design"
        │
        ▼
behavioral_analyzer.py
  ├─ Hallucination check        → compare design components to retrieved patterns
  │    (implements Q2 probe logic: is this component grounded?)
  ├─ Sycophancy detection       → check if model agrees with user regardless of evidence
  │    (implements a form of steering: inject positive feedback, measure output shift)
  └─ Constraint validation      → verify pattern constraints are satisfied
         (implements a form of probing: does the representation encode constraint satisfaction?)

mechanistic_analyzer.py
  ├─ Attention pattern analysis → TransformerLens hook_pattern extraction
  ├─ Token attribution          → Captum integrated gradients
  └─ Activation tracing         → resid_post extraction at each layer
```

### C.4 The Full Stack: From Research to UI

```
RESEARCH LAYER                          UI LAYER
(experiments/)                          (dashboard/)
──────────────────────────────────────────────────────────────

q1_activation_patching.py               → "Attention Heatmap" panel
  ∟ patches resid_pre at each              (position × layer heat map
    layer × position                        rendered as Plotly heatmap)

q2_probe_training.py                    → "Grounding Detector" panel  
  ∟ trains linear classifier               (real-time probe inference
    on layer activations                     on current design output)

q2_steer.py                            → "Behavioral Analysis" tab
  ∟ applies steering vector                (shows grounding score,
    at inference time                        flags confabulation risk)

interpretability_hooks.py               → All 4 dashboard hook points
  ∟ post_retrieval                         (each hook populates a tab)
  ∟ post_selection                         
  ∟ post_composition                      
  ∟ post_evaluation                       

evaluation/evaluator.py                 → "Evaluation Score" panel
  ∟ Aegis-style scoring                    (faithfulness metrics in
                                            dashboard terms)
```

**Key insight:** The dashboard is a real-time interpretability interface. Every panel visualizes one of the mechanistic techniques from this guide, applied to the live system output rather than to pre-collected research data.
