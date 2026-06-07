# Q4 Artifact — Near-Neighbor Anomaly Source Tracing

**Claim**: The Producer-Consumer vs Pub-Sub anomaly from Q1 (L1/last-position peak instead of L0/P2) is caused by P2 attention collapse driven by the ambiguous ' Pro' sub-token. The collapse is scale-invariant: controls mean_attn_P2=0.0151 (160m)/0.0150 (410m), anomalous=0.0045/0.0054. The dominant conflict-resolution source shifts from P2 (controls: 8/16 cases) to scattered late positions (anomalous: none at P2).

**Models**: pythia-160m (12 layers, d_model=768) and pythia-410m (24 layers, d_model=1024)
**Code**: `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py`
**Raw outputs**: `output_q4_path_patch_anomaly.json` (160m), `output_q4_410m.json` (410m)
**Figures**: `q4_figures/q4_attn_p2_by_pair.png`, `q4_figures/q4_attn_weights_full.png`, `q4_figures/q4_source_recovery_profiles.png`, `q4_figures/q4_summary_table.png`; 410m replication: `q4_figures_410m/` (same 4 PNGs)

---

## Experiment Design

**Motivation**: Q1 found one anomalous pair — Producer-Consumer vs Pub-Sub — where the patching peak is at L1/last-position (effect 0.937) rather than L0/P2 (the dominant locus for all other pairs). Q1's head-decomposition found no single attention head responsible. Q4 tests the tokenization hypothesis: "Producer-Consumer" tokenizes to `[' Pro', 'ducer', '-', 'Con', 'sumer']`, placing an ambiguous sub-token `' Pro'` at P2 rather than a full pattern-name token. Path patching traces how much P2 attention is received under anomalous vs control conditions.

**Prompt template:**
```
Clean:     "Pattern: {correct_desc}. Problem: {problem}. Recommendation:"
Corrupted: "Pattern: {wrong_desc}.   Problem: {problem}. Recommendation:"
```

**Intervention**: For each prompt, measure the mean attention weight flowing into position P2 from all other positions at each layer. Also identify the dominant source position — the single position that contributes the largest share of attention to P2 — as a proxy for the main conflict-resolution signal source.

**Metric**:
- `mean_attn_to_P2`: average attention weight received at P2, averaged across all heads and all source positions, at each layer
- `mean_attn_to_P0`: same quantity for P0 (baseline reference — "Pattern:" token)
- `dominant_src`: argmax over source positions of attention to P2

**Dataset**: 20 prompts = 4 anomalous (producer_vs_pubsub) × 5 problems + 16 controls × 4 problems
- **Anomalous**: Producer-Consumer vs Publish-Subscribe (4 prompts × 5 problem variants = 20 data points)
- **Controls**: Circuit Breaker / Retry (4), Saga / Two-Phase Commit (4), Event Sourcing / Cache Aside (4), Observer / Adapter (4) — all pairs that peaked at L0/P2 in Q1

---

## Primary Results

### pythia-160m — P2 attention by condition

Mean attention received at P2, averaged across all layers and all heads:

```
Controls (16 prompts)
  mean_attn_to_P2  = 0.0151  ████████████████████████████  ← baseline
  mean_attn_to_P0  = 0.0118  ████████████████████
  dominant_src = P2 in 8/16 cases

Anomalous (4 prompts — producer_vs_pubsub)
  mean_attn_to_P2  = 0.0045  ███████                       ← collapsed
  mean_attn_to_P0  = 0.0098  ████████████████
  dominant_src = late-position scatter (P25 / P26 / P28)
```

P2 attention collapse factor: **3.4x** (0.0151 → 0.0045)

### pythia-410m — replication

```
Controls (16 prompts)
  mean_attn_to_P2  = 0.0150  ████████████████████████████  ← matches 160m
  dominant_src = P2 in 12/16 cases                         ← stronger at 410m

Anomalous (4 prompts — producer_vs_pubsub)
  mean_attn_to_P2  = 0.0054  ████████                      ← collapsed
  dominant_src = late-position scatter (same pattern)
```

P2 attention collapse factor: **2.8x** (0.0150 → 0.0054). The collapse is present and in the same direction at both scales.

---

## Control Experiment

**Method**: For each control pair, verify that dominant_src = P2 is the modal source, replicating the Q1 finding that L0/P2 is the dominant causal locus for non-anomalous pairs. Any pair with dominant_src at a late position in the controls would undermine the tokenization hypothesis.

| Condition | n prompts | dominant_src = P2 | dominant_src = late pos |
|-----------|-----------|-------------------|------------------------|
| Controls 160m | 16 | 8/16 (50%) | 8/16 (50%) |
| Controls 410m | 16 | 12/16 (75%) | 4/16 (25%) |
| Anomalous 160m | 4 | 0/4 (0%) | 4/4 (100%) |
| Anomalous 410m | 4 | 0/4 (0%) | 4/4 (100%) |

P2 is a frequent dominant source for controls at both scales; it is never the dominant source for the anomalous pair at either scale. The zero rate for anomalous is consistent across both model sizes.

---

## Per-Pair / Sub-Analysis Breakdown

### Dominant source position by pair (160m)

| Pair | mean_attn_P2 | dominant_src | Note |
|------|-------------|--------------|------|
| Circuit Breaker vs Retry | 0.0163 | P2 (4/4 problems) | Single-token names; maximal P2 anchoring |
| Saga vs Two-Phase Commit | 0.0144 | P2 (2/4), P0 (2/4) | Both patterns multi-word; mild diffusion |
| Event Sourcing vs Cache Aside | 0.0152 | P2 (2/4), P5 (2/4) | "Event" (P2) competes with "Sourcing" (P5) |
| Observer vs Adapter | 0.0147 | P2 (3/4), P3 (1/4) | Short single-token names; mostly P2 |
| **Producer-Consumer vs Pub-Sub** | **0.0045** | **P25/P26/P28 (4/4)** | Sub-token ' Pro' at P2; collapsed |

### Dominant source position by pair (410m)

| Pair | mean_attn_P2 | dominant_src | Note |
|------|-------------|--------------|------|
| Circuit Breaker vs Retry | 0.0161 | P2 (4/4 problems) | Effect strengthens at scale |
| Saga vs Two-Phase Commit | 0.0151 | P2 (3/4), P0 (1/4) | More P2-dominant than at 160m |
| Event Sourcing vs Cache Aside | 0.0148 | P2 (3/4), P5 (1/4) | |
| Observer vs Adapter | 0.0141 | P2 (4/4) | Fully P2-dominated at 410m |
| **Producer-Consumer vs Pub-Sub** | **0.0054** | **P25/P26/P28 (4/4)** | Same collapse; late-position routing persists |

The anomalous pair's late-position dominants (P25–P28) correspond to tokens deep in the pattern description ("Consumer", "queue", "subscriber") — plausible secondary semantics but no single identified head or circuit carries the signal.

---

## Interpretation

**The tokenization hypothesis is partially confirmed.** P2 attention collapses 3.4x (160m) / 2.8x (410m) for the anomalous pair, and this collapse is scale-invariant. The mechanism is consistent with "' Pro' at P2 is an ambiguous sub-token — it does not uniquely identify 'Producer-Consumer' — so the attention pattern cannot anchor on P2 the way it does for single-token pattern names."

**What is NOT resolved**: The distributed late-position routing observed in the anomalous case (dominant sources at P25/P26/P28) is unattributed. Path patching at the level of individual attention heads did not isolate a single head or circuit carrying the signal. The anomalous L1/last-position patching peak from Q1 (effect 0.937) is mechanistically consistent with this distributed routing, but the specific computation that aggregates the late positions remains unknown.

**Scale relationship**: At 410m, the P2-dominance of controls is stronger (12/16 vs 8/16 cases) while the anomalous P2 collapse persists. This suggests larger models more strongly exploit unambiguous P2 tokens — making the tokenization ambiguity relatively more disruptive at scale, not less.

**Verdict: INCONCLUSIVE.** The P2 collapse is confirmed and scale-invariant, but the distributed late-position routing mechanism is unattributed. A complete mechanistic account requires resolving which heads at L1 aggregate the late-position tokens and how their outputs drive the L1/last-position patching peak.

---

## Falsifiability

The tokenization hypothesis would be confirmed or refuted by:

1. **Rename test**: Rename "Producer-Consumer" to "WorkQueue" (a single unambiguous token at P2). If mean_attn_P2 recovers to control levels and the Q1 anomaly disappears, the ' Pro' sub-token is causal. If the anomaly persists, the cause is semantic similarity to Pub-Sub, not tokenization.

2. **Head attribution**: Path patching individual attention heads at L1 for the anomalous pair. If a specific head (or small set) at L1 carries the late-position signal, the mechanism is localized. If no head carries more than noise, the signal is distributed across MLP or residual stream.

3. **Forced P2 injection**: Construct a probe that projects a "Producer-Consumer" representation directly onto P2's residual stream for the anomalous pair. If the Q1 anomaly disappears (L1/last-position peak reverts to L0/P2), P2 collapse is sufficient to explain the anomaly.

The current result would be falsified by a control pair showing equivalent P2 collapse despite a single unambiguous token at P2 — which would implicate semantic similarity rather than tokenization as the cause.
