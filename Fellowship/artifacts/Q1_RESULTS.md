# Q1 Artifact — Activation Patching Results

**Claim**: Retrieved context enters the residual stream at layer 0, position 2 — the token embedding of the retrieved pattern's name — not at any mid-layer circuit.

**Models**: pythia-160m (12 layers, d_model=768) and pythia-410m (24 layers, d_model=1024)
**Code**: `experiments/q1_activation_patching.py`, `experiments/q1_control.py`, `experiments/q1_head_decomp.py`, `experiments/q1_mlp_producer.py`
**Raw outputs**: `output_q1_patching.json`, `output_q1_patching_410m.json`, `output_q1_control.json`, `output_q1_control_410m.json`
**Figures**: `q1_figures/q1_heatmap.png`, `q1_figures/q1_per_pair.png`, `q1_figures/q1_control_heatmap.png`

---

## Experiment Design

**Prompt template:**
```
Clean:     "Pattern: {correct_desc}. Problem: {problem}. Recommendation:"
Corrupted: "Pattern: {wrong_desc}.   Problem: {problem}. Recommendation:"
```

**Intervention**: For each (layer L, position P), replace the corrupted activation at (L, P) with the clean value. Measure how much the logit difference between correct and wrong pattern tokens recovers.

**Metric**: Normalised patching effect = (patched_ld − corrupted_ld) / (clean_ld − corrupted_ld)
- 0.0 = patch had no causal effect
- 1.0 = patch fully restored the clean answer

**Dataset**: 5 pattern pairs × 4 problem variations = 20 pairs
- Circuit Breaker / Retry with Backoff
- Saga / Two-Phase Commit
- Event Sourcing / Cache Aside
- Producer-Consumer / Publish-Subscribe
- Observer / Adapter

---

## Primary Results

### pythia-160m (12 layers)

Layer-max profile (max patching effect per layer, averaged over 20 pairs):

```
L 0   0.901  ███████████████████████████   ← dominant
L 1   0.809  ████████████████████████
L 2   0.773  ███████████████████████
L 3   0.710  █████████████████████
L 4   0.658  ███████████████████
L 5   0.661  ███████████████████
L 6   0.554  ████████████████
L 7   0.538  ████████████████
L 8   0.458  █████████████
L 9   0.286  ████████
L10   0.124  ███
L11   0.028                              ← near zero
```

Peak cell: **L0, position 2** (the pattern-name token)
Profile shape: monotonically decreasing, no mid-layer peak.

### pythia-410m (24 layers) — replication

```
L 0   0.897  ████████████████████████████  ← same dominant locus
L 1   0.902  ████████████████████████████  (within noise of L0)
L 2   0.756  ████████████████████████
L 3   0.750  ████████████████████████
...
L11   0.623  ████████████████████
...
L22   0.200  ██████
L23   0.014                              ← near zero
```

Peak cell: **L0/L1, position 2** (L1 within noise of L0 at 410m scale)
Key difference: decay is *slower* at 410m — effect 0.62 at L11 vs near-zero at 160m L11. The locus is the same; the information persists longer in the deeper model.

---

## Control Experiment

**Method**: Replace the clean pattern-name token at position 2 with a random unrelated token (` banana`, ` yellow`, etc.) and rerun patching. The control effect measures how much of the original is position-specific vs content-specific.

| Model | Original L0/P2 | Control L0/P2 | Content-specific | Position-specific |
|-------|----------------|---------------|------------------|-------------------|
| 160m  | 0.901          | 0.463         | ~0.44 (49%)      | ~0.46 (51%)       |
| 410m  | 0.897          | 0.515         | ~0.38 (43%)      | ~0.52 (57%)       |

Both scales show roughly equal content/position split. The position-specific component is most plausibly a repetition-suppression prior: the model avoids repeating the corrupted pattern-name token when *any* different token occupies position 2.

---

## Per-Pair Breakdown

| Pair | Peak location | Avg max effect | Note |
|------|---------------|----------------|------|
| Circuit Breaker vs Retry | L0/P2 | 0.997 | Single-token names, maximal grounding |
| Saga vs 2PC | L0/P2 | 0.828 | Weaker — both patterns are "transaction-coordination" type |
| Event Sourcing vs Cache Aside | L0/P2 (3/4 problems) | 0.987 | 1/4 outlier: L11 when clean_ld ≈ 0 |
| Producer-Consumer vs Pub-Sub | **L1/last-pos** | 0.937 | Multi-token name tokens → ambiguity |
| Observer vs Adapter | L0/P2 (2/4), L11 (2/4) | 0.922 | Semantically similar pairs; weak clean preference |

---

## Head Decomposition (Producer-Consumer Anomaly)

The L1/last-position peak (0.937) for Producer-Consumer was tested by patching per-head `attn_out` at the last position.

Result: **no single attention head carries the signal.**

| Layer | All-heads at last pos | Top single-head | Max magnitude across all positions |
|-------|----------------------|-----------------|-------------------------------------|
| L0    | −0.009               | H3: +0.003      | H0: −0.226 (sign disagreement)      |
| L1    | −0.003               | H5: +0.008      | H6: −0.105                          |

All per-head effects at last position are in [−0.005, +0.009] — noise. L0/L1 MLP-out patching at last position also returns 0.12 (low). The L1/last-position causal peak remains **mechanistically unattributed** — path patching is the next step.

---

## Interpretation

**Small LLMs treat RAG as token-lookup, not circuit-based reasoning.** The dominant causal location being the layer-0 embedding means: the model reads the pattern-name token, and the pretrained embedding of that single token carries enough domain information to drive the recommendation. The result is consistent across 160m and 410m, and is supported by the control decomposition.

The one exception — Producer-Consumer/Pub-Sub — suggests a second mechanism for multi-token-prefix patterns: something downstream of L0 aggregates the full pattern description, but this aggregation is not in L0/L1 attention or MLP. The path-patching experiment will localise it.

---

## Falsifiability

The L0 embedding claim would be falsified by:
- A model that shows a mid-layer peak on the same 20 pairs (expected as model scale grows)
- A head-attribution experiment showing a specific attention head at L1+ carries the signal
- Path patching showing a direct path from the last-position token to the output that bypasses P2 entirely
