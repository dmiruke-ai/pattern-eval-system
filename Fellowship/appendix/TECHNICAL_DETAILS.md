# Technical Details — Mechanistic Interpretability of RAG Grounding

## Stack

| Component | Tool / Version |
|-----------|----------------|
| Models | EleutherAI/pythia-160m, pythia-410m (HuggingFace) |
| Interpretability | TransformerLens ≥1.14 |
| Probes | scikit-learn LogisticRegression |
| Statistics | scipy.stats.wilcoxon |
| Deep learning | PyTorch ≥2.0 |
| Figures | matplotlib |
| Data | JSON + NumPy .npz |

---

## Q1 Technical Details

### Activation Patching API

Using TransformerLens `ActivationCache` with the `activation_patch` utility. Hook names follow TransformerLens conventions:
- `resid_pre` at layer L = residual stream before L's attention
- `attn_out` per head = per-head attention output (shape [batch, seq, n_heads, d_head])
- `mlp_out` = MLP sublayer output

The patching loop over all (layer, position) cells for 20 pairs takes ~40 min on pythia-160m CPU, ~180 min on pythia-410m CPU.

### Dataset Construction

Pattern pairs are selected to span semantic similarity range:
- **High confidence**: Circuit Breaker vs Retry (different problem types: error tripping vs retry scheduling)
- **Mid**: Saga vs 2PC (both transaction coordination; differ in compensation strategy)
- **Low**: Observer vs Adapter (both structural GoF patterns; semantically proximate)

The multi-token challenge (Producer-Consumer starts with ` Pro`, Publish-Subscribe with ` Publ`) is intentional — it tests what happens when the embedding at P2 is a shared prefix token.

### Normalised Patching Effect

```python
effect = (patched_logit_diff - corrupted_logit_diff) / (clean_logit_diff - corrupted_logit_diff)
```

This normalisation is standard (Vig et al. 2020, Meng et al. 2022). Values outside [0, 1] are possible when the patch overshoots.

---

## Q2 Technical Details

### Length Matching Algorithm

For each (pattern P, problem q):
1. Tokenize the grounded context block: `ids_grounded = tokenizer.encode(context_block_text)`
2. Build a pool of context-block tokens from all other patterns: `pool = [tok for p' ≠ P for tok in tokenizer.encode(context_block(p'))]`
3. Sample `len(ids_grounded)` tokens uniformly with replacement from `pool`
4. Decode and concatenate with the unchanged problem+suffix

Length parity: mean |Δtokens| = 0.93, max = 3, exact-match = 27%.

### Probe Extraction for Steering

After training LR at L3, extract the weight vector `w = probe.coef_[0]` (shape [768]), normalise to unit L2. Use as steering direction.

```python
w = probe.coef_[0]
w /= np.linalg.norm(w)
```

Steering hook:
```python
def steer_hook(value, hook):
    value[:, -1, :] += alpha * torch.tensor(w, dtype=value.dtype)
    return value

model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.3.hook_resid_pre", steer_hook)])
```

### Scoring Metric

Component-reference count: for each completion, count how many of the pattern's canonical component names (from `pattern.components`) appear as substrings (case-insensitive). This is the same metric used to filter the dataset (grounded examples with 0 references are dropped).

---

## File Map

```
experiments/
  q1_activation_patching.py    — main patching loop (resid_pre, all layers/positions)
  q1_control.py                — random-token-at-P2 control
  q1_head_decomp.py            — per-head attn_out patching
  q1_mlp_producer.py           — Sprint 1A.5: mlp_out scan for Producer-Consumer
  q1_visualize.py              — heatmap + layer profile figures
  q1_visualize_extras.py       — control + head-decomp figures
  q2_build_dataset.py          — v1: grounded + ablated (length-confounded, archived)
  q2_build_dataset_lenmatched.py — v2: grounded + garbled (length-matched, canonical)
  q2_collect_activations.py    — resid_pre × layer for all examples
  q2_train_probes.py           — per-layer LR + shuffled control
  q2_steer.py                  — Sprint 2D: steering vector causal validation
  q3_cot_faithfulness.py       — Sprint 3: 7-test Lanham battery + CoTFaithfulnessAnalyzer

interpretability/
  hf_local_client.py           — HuggingFace + TransformerLens client; activation_patch()
  probing_classifiers.py       — LinearProbe, ProbingAnalyzer (real training path)
  model_steering.py            — SteeringAnalyzer with real generate + hook path
  cot_faithfulness.py          — CoTFaithfulnessAnalyzer: direct/CoT, early-exit, truncation, filler, swap, constraint

tests/
  test_q1_shapes.py            — shapes + dtype for Q1 output files
  test_q2_shapes.py            — shapes + dtype for Q2 output files
  test_q3_shapes.py            — shapes + dtype for Q3 output files (14 assertions)
```

---

## Compute Budget

| Experiment | Wall time (CPU) | Output size |
|------------|----------------|-------------|
| Q1 patching, 160m, 20 pairs | ~40 min | 180 KB JSON |
| Q1 patching, 410m, 20 pairs | ~180 min | 320 KB JSON |
| Q1 control, 160m | ~40 min | 160 KB JSON |
| Q1 control, 410m | ~180 min | 300 KB JSON |
| Q2 dataset + activations (v2) | ~25 min | 6.6 MB NPZ |
| Q2 probes (per-layer) | <1 min | 8 KB JSON |
| Q2 steering (α × 3) | ~16 min | 12 KB JSON |
| Q3 CoT faithfulness (4 pairs × 4 problems) | ~25 min CPU / ~25s GPU | 29 KB JSON |

NPZ files are gitignored (size); JSON results are committed.

---

## Reproducibility

All experiments use fixed seeds (seed=42 for probe/steering splits). The dataset construction is deterministic given a fixed tokenizer vocabulary. The HuggingFace model weights are public checkpoints (EleutherAI/pythia-160m and EleutherAI/pythia-410m, revision main).

To reproduce Q2 from scratch:
```bash
source .venv/bin/activate
python experiments/q2_build_dataset_lenmatched.py   # → output_q2_dataset_v2.json
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json  # → .npz
python experiments/q2_train_probes.py               # → output_q2_probe_results_v2.json
python experiments/q2_steer.py                      # → output_q2_steering.json
```
