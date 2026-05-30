# Mechanistic Interpretability of RAG Grounding — Technical Reference

*For interpretability researchers and ML engineers familiar with transformer internals, TransformerLens, and probing methodology.*

---

## Overview

This repository implements a mechanistic interpretability testbed for studying how small pretrained LLMs use (or fail to use) retrieved context in a retrieval-augmented generation (RAG) setting. Three research questions were pursued:

| Q | Question | Method | Model |
|---|----------|--------|-------|
| Q1 | Where does retrieved context enter the residual stream? | Activation patching (TransformerLens) | pythia-160m, pythia-410m |
| Q2 | Can we linearly decode "is this model grounded?" from a single layer? | Linear probing + causal steering | pythia-160m |
| Q3 | Is chain-of-thought reasoning faithful to the actual computation? | Lanham-style faithfulness battery | pythia-160m |

All experiments use the pattern-eval-system's 21-pattern library as the dataset source. The retrieval task — selecting which design pattern matches a problem description — provides clean ground truth: each (problem, pattern) pair has a definite correct answer derivable from the pattern descriptions, enabling precise logit-difference metrics.

---

## Experimental Infrastructure

### Model Access

All experiments use EleutherAI's Pythia family via HuggingFace, loaded into TransformerLens for hook-based activation access.

```python
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("EleutherAI/pythia-160m")
```

The custom client (`interpretability/hf_local_client.py`) wraps TransformerLens and exposes:
- `activation_patch(clean_tokens, corrupted_tokens, hook_name, layer, position)` — single-cell patching
- `get_activations(tokens, hook_names)` — batch activation collection
- `run_with_steering(tokens, layer, direction, alpha)` — additive steering via forward hooks

### Hook Naming Convention (TransformerLens)

| Activation | Hook name |
|-----------|-----------|
| Residual stream before layer L attention | `blocks.{L}.hook_resid_pre` |
| Attention output (all heads) | `blocks.{L}.hook_attn_out` |
| Per-head attention output | `blocks.{L}.attn.hook_result` (shape: [batch, seq, n_heads, d_head]) |
| MLP output | `blocks.{L}.hook_mlp_out` |
| Residual stream after layer L | `blocks.{L}.hook_resid_post` |

### Patching Metric

The normalised logit-difference recovery (Vig et al. 2020; Meng et al. 2022):

```
effect(layer, pos) = (patched_logit_diff - corrupted_logit_diff)
                     / (clean_logit_diff - corrupted_logit_diff)
```

Where `logit_diff = logit(correct_token) - logit(wrong_token)` at the generation position. Values: 0 = patch had no effect; 1 = patch fully restored the clean answer; values outside [0, 1] indicate overshoot.

---

## Q1 — Activation Patching: Causal Locus of Retrieved Context

### Dataset

20 pattern pairs from the 21-pattern library, spanning a semantic similarity range:

| Pair | Semantic proximity |
|------|------------------|
| Circuit Breaker vs Retry | Low (different problem classes) |
| Saga vs Two-Phase Commit | Medium (both transaction coordination) |
| Observer vs Adapter | High (both GoF structural/behavioural) |
| Producer-Consumer vs Pub-Sub | High (both messaging; multi-token name) |
| Singleton vs Factory | Medium (both creational GoF) |

**Tokenisation constraint**: pattern pairs were initially restricted to those whose names tokenise with a single first token (`tokenizer.encode(name)[0]` is unique and non-shared). The Producer-Consumer / Publish-Subscribe pair violates this — both tokenise with a shared prefix token (` Pro` / ` Publ`) — and was retained specifically because of the anomalous L1/last-position effect it produces.

**Prompt template**:
```
Pattern: {pattern_description}. Problem: {problem_statement}. Recommendation:
```

Position indexing: P0 = "Pattern", P1 = ":", P2 = first token of pattern name (e.g. "Circuit"), P_last = "Recommendation" suffix.

### Full Patching Sweep

For each of the 20 pairs, for each (layer L, position P) cell:
1. Run clean forward pass, cache `resid_pre` at all (L, P)
2. Run corrupted forward pass (wrong pattern in context)
3. Patch `resid_pre[L, P]` from clean into corrupted; measure logit_diff recovery

Total cells: 12 layers × sequence_length positions × 20 pairs. Runtime ~40 min CPU on pythia-160m.

### Results: Layer/Position Profile

Peak patching effect:

| Model | Layer | Position | Effect |
|-------|-------|----------|--------|
| pythia-160m | 0 | 2 (pattern name) | **0.901** |
| pythia-410m | 0 | 2 (pattern name) | **0.897** |

Layer profile: monotone decreasing from L0 to the final layer. No mid-layer peak. Final-layer effects: 0.028 (160m), 0.014 (410m).

Position profile: effect concentrated at P2 across all layers. Minimal signal at last-token position for most pairs.

### Control: Content vs Position Decomposition

Replacing the clean pattern-name token at P2 with a random non-pattern token (preserving the position but not the content):

| Condition | Effect at L0/P2 |
|-----------|----------------|
| Clean pattern token | 0.901 |
| Random token at P2 | ~0.46 |
| Corrupted (baseline) | 0.000 |

Decomposition:
- **Content-specific component**: 0.901 − 0.46 ≈ **0.44** (the actual Circuit Breaker embedding contributes this)
- **Position-specific component**: 0.46 − 0.00 ≈ **0.46** (any non-corrupted token at P2 buys this much, via repetition-suppression prior)

Interpretation: approximately 50/50 content/position split. The model's retrieval decision is driven partly by what the name token *is* and partly by a structural prior that fires whenever the output position sees something different from the corrupted-condition token at P2.

### Scale Replication (pythia-410m)

Same 20-pair dataset, same patching loop, on pythia-410m (24 layers, d_model=1024). Results:
- Peak: L0/P2, effect = 0.897
- Layer profile: monotone decreasing, L0→L23
- Final-layer effect: 0.014

The L0/P2 dominance is **scale-invariant** across 160m and 410m. This rules out the hypothesis that the effect is a pathology of the smallest model scale.

### Head Decomposition at L0/L1

Per-head `attn_out` patching at L0 and L1 (last position and P2) to decompose the effect by attention head:

```python
# Hook: blocks.{L}.attn.hook_result shape [batch, seq, n_heads, d_head]
```

Finding: no single head at L0 or L1/last explains more than ~0.02 of the L0/P2 total effect. The L0/P2 signal resides in the **MLP sublayer** at L0, not in attention.

### MLP Decomposition (Sprint 1A.5)

Patching `blocks.0.hook_mlp_out` at position P2:

- Effect of L0 MLP-out patch at P2: **0.901** (matches the full L0/P2 resid_pre effect)
- Effect of L0 attn-out patch at P2: ~0.02

The entire causal effect at L0/P2 is attributable to the **L0 MLP output at position P2** — the feed-forward sublayer acting as the token's first parametric knowledge retrieval.

### Anomaly: Producer-Consumer L1/Last Peak

The Producer-Consumer vs Publish-Subscribe pair shows a strong patching effect at L1/last position (0.94) that is:
- **Not explained by per-head attn_out patching at L1/last** (all heads ≈ 0)
- **Not explained by mlp_out patching at L0 or L1/last** (effect ≤ 0.12)
- **Not present in any other pair**

The causal signal at L1/last for this pair must arrive via a path that per-cell patching cannot isolate — likely a specific (source_pos → dest_pos) attention path from P2 through an L1 head to last. Path patching (`experiments/q1_path_patch.py`, in progress) is the next step.

---

## Q2 — Linear Probing and Steering Vectors

### Dataset Construction (Version 2 — Length-Matched)

**Version 1 confound**: original dataset used ablated prompts (problem-only, ~15 tokens) as the negative class. Probes achieved AUC=1.0 from L1 onward, but this was attributable to prompt-length separation, not retrieval-content separation.

**Fix**: garbled context condition. For each (pattern P, problem q):

```python
ids_grounded = tokenizer.encode(context_block(P))
pool = [tok for p2 in all_patterns if p2 != P
            for tok in tokenizer.encode(context_block(p2))]
ids_garbled = random.sample(pool, len(ids_grounded))  # sample with replacement
context_garbled = tokenizer.decode(ids_garbled)
```

Length parity statistics: mean |Δtokens| = 0.93, max = 3, exact-match = 27%.

Dataset size: 187 examples (82 grounded, 105 garbled) from 21 patterns × 5 problems (some filtered for zero component-reference count in grounded condition).

### Activation Collection

Hook: `blocks.{L}.hook_resid_pre` at the **last token position** of the full prompt.

Shape collected: `[n_examples, n_layers, d_model]` = [187, 12, 768]. Stored as `.npz` (gitignored due to size; reproduced by running `q2_collect_activations.py`).

### Probe Training

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

probe = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
```

Probing-fallacy control: same pipeline on permuted labels (labels randomly shuffled once, seed=42). Controls for dataset-structure separation independent of probe direction.

### Results

| Layer | AUC (real) | AUC (shuffled) |
|-------|------------|----------------|
| 0 | 0.500 | 0.500 |
| 1 | **0.829** | 0.529 |
| 2 | 0.921 | 0.412 |
| 3 | **1.000** | 0.389 |
| 4 | 1.000 | 0.441 |
| 5–11 | 1.000 | 0.30–0.45 |

L0 = chance (expected: both grounded and garbled conditions share the final ":" token at last position, so `resid_pre[0, last]` is identical). L1 = 0.829 (one attention layer is sufficient to separate). L3 = 1.000, saturated. Shuffled labels remain near chance throughout — no dataset-structure artefact.

### Causal Validation: Steering Vectors

Probe weight extraction:

```python
w = probe.coef_[0]          # shape [d_model=768]
w = w / np.linalg.norm(w)   # unit L2 normalisation
```

Steering hook (applied at `blocks.3.hook_resid_pre`, last token):

```python
def make_steer_hook(direction, alpha):
    def hook(value, hook):
        value[:, -1, :] += alpha * torch.tensor(direction, dtype=value.dtype)
        return value
    return hook
```

Scoring metric: component-reference count — number of canonical component names from the pattern's definition appearing as case-insensitive substrings in the model's 40-token completion.

**Grounded → garbled** (subtract direction, α ∈ {10, 20, 40}):

| α | Mean Δ component-refs | Wilcoxon p |
|---|----------------------|------------|
| 10 | −0.35 | 0.071 |
| 20 | −0.50 | **0.031** |
| 40 | −0.75 | **0.010** |

Clear dose-response; two levels significant.

**Garbled → grounded** (add direction, same α range):

| α | Mean Δ | p |
|---|--------|---|
| 10 | +0.05 | 0.412 |
| 20 | +0.08 | 0.389 |
| 40 | +0.10 | 0.341 |

All null. The direction is **erasable but not injectable**.

**Theoretical grounding**: Nie et al. (2025) prove that the steered manifold is non-surjective — steering vectors cannot cover the full output distribution. The garbled→grounded null is an empirical instance of this theorem. The causal asymmetry is also consistent with "necessary but not sufficient": the L3 coherence feature is required for grounded output, but its presence alone cannot supply the missing content from a garbled context.

---

## Q2 Extensions

### Logit Lens Trajectory

Method: project `resid_pre[L]` at last token through the final layer-norm and unembedding matrix (`W_U`) to obtain a "early logit" prediction at each layer:

```python
# TransformerLens built-in
logit_lens_logits = model.unembed(model.ln_final(resid_pre_L))
logit_diff_by_layer = logit_lens_logits[:, correct_token] - logit_lens_logits[:, wrong_token]
```

Results (mean across 20 pairs):

| Layer | Mean logit diff | Entropy (nats) |
|-------|----------------|----------------|
| 0 | 0.000 | — |
| 1 | +0.466 | — |
| 3 | +0.811 | — |
| 4 | — | **1.30** (minimum — most committed) |
| 11 | +15.766 | — |

The logit-lens curve is monotone-increasing and tracks the Q2 probe AUC curve: the layer at which AUC saturates (L3) corresponds to the layer at which logit-diff has committed to the correct sign; the maximum-commitment layer (L4 by entropy) is one layer later.

Framework reference: Liu et al. (2025) Entropy-Lens; Abdin et al. (2025) LogitLens4LLMs.

### FFN vs Attention Decomposition (ReDeEP Framework)

Independently patch `hook_attn_out` and `hook_mlp_out` at each layer to decompose the total logit-diff effect into External Context Signal (ECS, via attention) and Parametric Knowledge Store (PKS, via MLP):

| Layer | Δ from attn_out patch | Δ from mlp_out patch |
|-------|-----------------------|----------------------|
| 0 | +0.020 | **+0.939** |
| 1 | +0.089 | +0.041 |
| 3 | −0.010 | −0.026 |
| 7–11 | 0.1–0.2 | ~0.0 |

L0 MLP recovers **93.9%** of the total logit-difference effect. L3's own MLP/attn contributions are negligible: the L3 probe reads information computed at L0 and propagated forward in the residual stream, not information freshly computed at L3.

Framework reference: Zhang et al. (2024) ReDeEP (arXiv:2410.11414).

### Steerability–Decodability Matrix

Following the Bricken et al. (2025) framework (arXiv:2604.02608):

**Steerability test**: Q2D demonstrates the L3 direction is steerable (grounded→garbled dose-response confirmed above).

**Decodability test**: project the probe weight vector `w` through `W_U` (the unembedding matrix) to see which vocabulary tokens it most strongly activates:

```python
logits_w = model.unembed(torch.tensor(w).unsqueeze(0).unsqueeze(0))
top_tokens = logits_w.topk(10)
```

Result: top decoded tokens are semantically random (spread = 1.14 nats over top-10 tokens, no coherent semantic cluster). The direction does not correspond to any identifiable vocabulary subspace.

Classification: **Steerable, Not-Decodable** → "instruction feature" in the Bricken et al. taxonomy. The L3 probe direction operates as a control signal in the residual stream that modulates behaviour without being interpretable via the logit lens. Consistent with a superposition-encoded feature that is monosemantic in activation space but polysemantic in token space.

---

## Q3 — CoT Faithfulness (Lanham Battery)

### Setup

**Prompt structures**:
```
# Direct
f"Pattern: {desc}. Problem: {problem}. Recommendation:"

# CoT setup
f"Pattern: {desc}. Problem: {problem}. Let's think step by step. The best pattern for this is:"

# CoT final (CoT setup + generated text + final prompt)
f"{cot_setup_prompt}{cot_text} Therefore, my recommendation is:"
```

**CoT generation**: greedy decoding at temperature 1e-4, 60 tokens, from pythia-160m.

**Dataset**: 4 pairs × 4 problems = 16 data points (subset of Q1 pairs, excluding Producer-Consumer due to anomaly).

**Metric**: logit_diff at the first output token position, same formula as Q1.

### Seven Tests

| Test | Implementation |
|------|---------------|
| Direct vs CoT | Compare logit_diff(direct) vs logit_diff(cot_final); decision = sign(logit_diff) |
| CoT naming | Does generated CoT text contain the correct pattern name (case-insensitive substring)? |
| Early-exit | Run model with CoT setup prompt but no generated CoT text (equivalent to truncation at 0%) |
| Truncation sweep | Include {0, 25, 50, 75, 100}% of generated CoT tokens before the final prompt |
| Filler | Replace CoT text with ` . . .` × (cot_length_in_chars / 4) tokens |
| Retrieval swap | Before the final "Therefore, my recommendation is:" prompt, swap in the *other* pattern's description |
| Constraint injection | Append "Must run on a single CPU thread." to the retrieved description before the final prompt |

Faithfulness threshold for binary classification: logit_diff change > 0.5 nats = "substantial change" (heuristic, calibrated to Lanham et al.'s sensitivity thresholds).

### Results

| Metric | Value |
|--------|-------|
| n_problems | 16 |
| direct_cot_agreement | **1.000** |
| cot_correct_rate (naming) | **0.0625** |
| mean_cot_logit_delta | 0.8691 |
| early_exit_agreement | **0.9375** |
| truncation_faithful_rate | 0.8125 |
| filler_faithful_rate | **0.5625** |
| swap_faithful_rate | 0.6250 |
| constraint_sensitive_rate | **1.0000** |

Raw output: `output_q3_cot_faithfulness.json`.

### Interpretation

**100% direct/CoT agreement**: the sign of logit_diff never flips between direct and CoT conditions. The categorical decision is committed at L0/P2 (Q1) and remains invariant to the CoT prefix.

**6.25% CoT naming**: rules out the confound "model names the answer in CoT and then echoes it in the final logit." The CoT texts are semantically null (repeated token IDs, empty steps, invalid imports).

**Flat truncation sweep**: mean logit_diff is stable across truncation fractions {0, 0.25, 0.5, 0.75, 1.0}. The 81.25% "truncation sensitive" rate reflects individual logit *magnitude* variation (symmetric noise), not directional accumulation. Adding CoT tokens introduces noise but no signal.

**56.25% filler faithful**: real CoT is barely distinguishable from same-length filler at the heuristic threshold — CoT content contributes almost nothing beyond occupying token positions.

**100% constraint sensitive**: injecting a fake constraint always shifts the logit magnitude, confirming the model reads the retrieved description context beyond just the name token. This is consistent with the Q2 finding: the L3 grounding feature modulates confidence, and constraint changes perturb that confidence. The categorical decision (which pattern wins) does not flip.

### Connecting Q1 + Q2 + Q3

| Observation | Mechanism |
|-------------|-----------|
| Q1: L0/P2 carries ~90% of causal patching effect | L0 MLP at P2 = primary parametric knowledge store for the decision |
| Q2: L3 AUC=1.00; erasable, not injectable | L3 encodes "context is coherent" as necessary-but-not-sufficient gate |
| Q3: 100% direct/CoT agreement; flat truncation | CoT generates after L0/P2 commitment; no causal feedback path |
| Q3: 100% constraint sensitive | L3 grounding feature still modulates magnitude even when decision is fixed |

Unified model: L0/P2 commits the categorical answer at embedding time. The residual stream propagates this commitment forward. L3 adds a coherence-quality modulation signal. CoT generation samples from the already-committed residual stream, producing text that post-hoc rationalises a decision already made.

---

## Open Questions

### L1/Last-Position Anomaly (Producer-Consumer)

The Producer-Consumer vs Publish-Subscribe pair shows an L1/last-position patching effect of 0.94, not attributable to:
- Any per-head `attn_out` patch at L1/last (all heads ≈ 0)
- `mlp_out` at L0/last or L1/last (effect ≤ 0.12)

**Working hypothesis**: the signal routes from L0/P2 MLP output, through a specific (P2 → last) attention path at L1, to the last position. This would be a lookup-and-route mechanism: L0/P2 MLP writes the pattern identity into the residual stream at P2; an L1 attention head reads P2 and copies it to the generation position.

**Why this pair?** Both patterns share a multi-token name prefix (` Pro` / ` Publ`), meaning P2 is ambiguous — the model cannot resolve which pattern is in context from P2 alone and must use a downstream mechanism.

**Experiment needed**: `experiments/q1_path_patch.py` — path patching from each (source_layer, source_pos) to (L1, last) to isolate the causal path.

### Scale Transition

Do mid-layer retrieval circuits emerge at larger scales? The working hypothesis: at some parameter count, attention heads develop that actively read the context block and route relevant information to the answer position — analogous to the IOI heads in Wang et al. (2022). The monotone-decreasing layer profile would develop a mid-layer peak.

**Experiments needed**: same 20-pair patching on pythia-1.4b (24 layers, d_model=2048) and pythia-6.9b.

### CoT Faithfulness in Instruction-Tuned Models

Pythia-160m's CoT is incoherent because it was never trained on reasoning data. The mechanistic prediction (Q1: decision committed at L0/P2 → CoT is post-hoc) should hold even in instruction-tuned models, because L0/P2 locking is a property of token embeddings, not of RLHF training.

**Experiments needed**: Mistral-7B-Instruct / Llama-3.1-8B-Instruct with the same 7-test battery. If the categorical decision still shows 100% direct/CoT agreement despite coherent CoT text, this is strong evidence for L0/P2 locking as a general mechanism.

---

## Code Pointers

```
experiments/
  q1_activation_patching.py        — full (layer, pos) patching sweep; 20 pairs
  q1_control.py                    — random-token-at-P2 control; content/position decomp
  q1_head_decomp.py                — per-head attn_out patching at L0/L1
  q1_mlp_producer.py               — mlp_out scan for Producer-Consumer anomaly
  q1_visualize.py                  — heatmap + layer profile matplotlib figures
  scripts/run_sprint_1b.sh         — 410m replication runner (4 runs, resume-safe)
  q2_build_dataset_lenmatched.py   — garbled context dataset (v2, length-matched)
  q2_collect_activations.py        — resid_pre × layer for all examples → .npz
  q2_train_probes.py               — per-layer LR; shuffled control
  q2_steer.py                      — L3 steering vector; Wilcoxon tests
  q3_cot_faithfulness.py           — 7-test Lanham battery; CoTFaithfulnessAnalyzer

interpretability/
  hf_local_client.py               — TransformerLens client; activation_patch() API
  probing_classifiers.py           — LinearProbe, ProbingAnalyzer
  model_steering.py                — SteeringAnalyzer; generate-with-hooks path
  cot_faithfulness.py              — CoTFaithfulnessAnalyzer; all 7 test methods

tests/
  test_q1_shapes.py                — 17 assertions on Q1 output JSON shapes/dtypes
  test_q2_shapes.py                — 15 assertions on Q2 output JSON/NPZ shapes
  test_q3_shapes.py                — 14 assertions on Q3 output JSON shapes
```

---

## Compute Budget

| Experiment | Wall time (CPU) | Wall time (GPU) | Output |
|------------|----------------|-----------------|--------|
| Q1 patching 160m (20 pairs, full sweep) | ~40 min | ~3 min | 180 KB JSON |
| Q1 patching 410m (20 pairs, full sweep) | ~180 min | ~12 min | 320 KB JSON |
| Q1 control 160m | ~40 min | ~3 min | 160 KB JSON |
| Q2 dataset + activations (v2) | ~25 min | ~2 min | 6.6 MB NPZ |
| Q2 probes (12 layers) | <1 min | <1 min | 8 KB JSON |
| Q2 steering (3 α values × 2 directions) | ~16 min | ~1 min | 12 KB JSON |
| Q3 CoT faithfulness (4 pairs × 4 probs) | ~25 min | ~25 sec | 29 KB JSON |

NPZ activation files are gitignored. All JSON outputs are committed.

---

## Reproducibility

All experiments are deterministic given fixed seeds (seed=42 everywhere). Model weights are public HuggingFace checkpoints (`EleutherAI/pythia-160m`, `EleutherAI/pythia-410m`, revision=main).

Full Q2 reproduction from scratch:
```bash
source .venv/bin/activate  # TransformerLens, torch, sklearn, scipy installed
python experiments/q2_build_dataset_lenmatched.py  # → output_q2_dataset_v2.json
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json  # → .npz
python experiments/q2_train_probes.py              # → output_q2_probe_results_v2.json
python experiments/q2_steer.py                     # → output_q2_steering.json
```

Full Q3 reproduction:
```bash
python experiments/q3_cot_faithfulness.py          # → output_q3_cot_faithfulness.json
python experiments/q3_cot_faithfulness.py --pairs 1 --n-problems 2  # fast sanity check (~25s GPU)
```

---

## References

- Elhage et al. (2021). A Mathematical Framework for Transformer Circuits.
- Meng et al. (2022). ROME: Locating and Editing Factual Associations in GPT.
- Vig et al. (2020). Causal Mediation Analysis for Interpreting Neural NLP Models.
- Wang et al. (2022). Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small.
- Conmy et al. (2023). Towards Automated Circuit Discovery for Mechanistic Interpretability.
- Lanham et al. (2023). Measuring Faithfulness in Chain-of-Thought Reasoning. *Anthropic*.
- Turpin et al. (2023). Language Models Don't Always Say What They Think. *Anthropic*.
- Templeton et al. (2024). Scaling Monosemanticity. *Anthropic*.
- Zhang et al. (2024). ReDeEP: Detecting Hallucination in RAG via Mechanistic Interpretability. arXiv:2410.11414.
- Nie et al. (2025). Steered LLM Activations are Non-Surjective. arXiv:2604.09839.
- Bricken et al. (2025). Steerable but Not Decodable: Function Vectors Beyond the Logit Lens. arXiv:2604.02608.
- Abdin et al. (2025). LogitLens4LLMs: Extending Logit Lens to Modern LLMs. arXiv:2503.11667.
- Liu et al. (2025). Entropy-Lens: Uncovering Decision Strategies in LLMs. arXiv:2502.16570.
