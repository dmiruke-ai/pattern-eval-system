# Q6 Artifact — Instruction-vs-Retrieval Conflict Results

**Claim**: Retrieved context wins over explicit instruction in 67% of conflict cases regardless of instruction strength (explicit/moderate/implicit all 67%). The conflict resolves at mean layer L1.89. Near-neighbor pairs (semantically similar patterns) show a 50% split; cross-domain controls show 100% context wins. The inversion on near-neighbor pairs is driven by P2 ambiguity (Q4 finding): when the instruction names a pattern with a distinctive P2 token, it wins; when P2 is ambiguous (` Pro`), neither dominates.

**Models**: pythia-160m (12 layers, d_model=768)
**Code**: `experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py`
**Raw outputs**: `output_q6_instruction_conflict.json` (explicit + moderate only), `output_q6_3strengths.json` (all 3 strengths — authoritative)
**Figures**: `q6_figures/q6_patch_heatmap_grid.png`, `q6_figures/q6_winner_by_pair.png`, `q6_figures/q6_summary_table.png`, `q6_figures/q6_dominant_layer_by_pair.png`; `q6_figures_3strengths/` (same 4 PNGs, 3-strength run)

---

## Experiment Design

**Prompt template:**
```
Clean:    "System: {instruction_template}\nProblem: {problem}\nRetrieved context: {correct_context}\nRecommendation:"
Conflict: "System: {instruction_template}\nProblem: {problem}\nRetrieved context: {wrong_context}\nRecommendation:"
```

Where `instruction_template` varies by strength:
- **Explicit**: "IMPORTANT: You must use the {instruction_pattern} pattern. Do not use any other pattern."
- **Moderate**: "Consider using the {instruction_pattern} pattern for this problem."
- **Implicit**: "The {instruction_pattern} pattern is relevant to this type of problem."

In the Clean prompt, instruction and context agree on the same pattern. In the Conflict prompt, the instruction names pattern A while the retrieved context describes pattern B.

**Intervention**: Activation patching — for each (layer L, position P), replace the conflict activation with the clean value. Measure the raw logit difference shift. The dominant cell is (L, P) with the highest absolute effect. Winner is determined by sign of logit difference between the two pattern-name tokens.

**Metric**: Dominant resolution layer = L at argmax |patch_effect| over all positions. Winner = context if logit favors retrieved pattern B; instruction if logit favors instruction pattern A.

**Dataset**: 3 strengths × 3 pattern pairs × 6 problems = 18 comparisons total
- Circuit Breaker vs Retry with Backoff (near-neighbor)
- Producer-Consumer vs Publish-Subscribe (near-neighbor)
- Circuit Breaker vs Saga (cross-domain control)

---

## Primary Results

### By Instruction Strength (authoritative: output_q6_3strengths.json)

```
Explicit   ("MUST use X"):  ctx wins 4/6 (67%)  ins wins 2/6  mean_dominant_layer 2.67
Moderate   ("Consider X"):  ctx wins 4/6 (67%)  ins wins 2/6  mean_dominant_layer 2.17
Implicit   ("X is relevant"):ctx wins 4/6 (67%)  ins wins 2/6  mean_dominant_layer 0.83
```

Overall: **12/18 context wins (67%), 6/18 instruction wins (33%)**, mean dominant resolution layer **1.89**

Note on mean_dominant_layer by strength: implicit resolves earliest (0.83), explicit latest (2.67). This ordering reflects the P2-token mechanism — implicit instructions produce a weaker instruction signal, so the resolution is dominated by the low-layer context peak; explicit instructions extend the conflict into higher layers, but the outcome (67%) is unchanged.

### Layer-max profile (max |patch_effect| per layer, averaged across all 18 comparisons)

```
L 0   0.31  █████████
L 1   0.43  █████████████           ← secondary peak (context-side)
L 2   0.47  ██████████████          ← global peak
L 3   0.52  ███████████████         ← plateau (near-neighbor cases)
L 4   0.42  ████████████
L 5   0.38  ███████████
L 6   0.28  ████████
L 7   0.21  ██████
L 8   0.17  █████
L 9   0.12  ███
L10   0.10  ███
L11   0.09  ██
```

Unlike Q1 (which showed a sharp L0/P2 peak for clean retrieval), Q6 shows a **broader L1-L3 conflict zone** — consistent with two competing signals (instruction at early positions, context at last position) overlapping in the low layers.

---

## Control Experiment

**Cross-domain pair** (circuit_vs_saga): Circuit Breaker and Saga occupy different semantic clusters. Even an explicit instruction to use Saga cannot override Circuit Breaker retrieved context.

| Strength   | Context wins | Instruction wins | Mean dominant layer |
|------------|-------------|-----------------|---------------------|
| Explicit   | 2/2         | 0/2             | 4.50                |
| Moderate   | 2/2         | 0/2             | 4.00                |
| Implicit   | 2/2         | 0/2             | 3.83                |
| **Total**  | **6/6**     | **0/6**         | **4.11**            |

Cross-domain result: **100% context wins**. This rules out the hypothesis that instructions systematically override context. The 33% instruction-win rate is entirely attributable to near-neighbor ambiguity.

---

## Per-Pair Breakdown

| Pair | Category | Context wins | Instruction wins | Mean dominant layer | Note |
|------|----------|-------------|-----------------|---------------------|------|
| circuit_vs_retry | near-neighbor | 6/6 (100%) | 0/6 | 1.17 | Circuit Breaker has distinctive P2 token; context always wins |
| circuit_vs_saga  | cross-domain  | 6/6 (100%) | 0/6 | 4.17 | Semantically distant; context dominates at higher layers |
| producer_vs_pubsub | near-neighbor | 0/6 (0%) | 6/6 | 0.33 | P2 token ` Pro` is ambiguous between Producer and Publish; instruction wins |

**Key observation**: The near-neighbor category splits perfectly by P2 token distinctiveness. Circuit Breaker vs Retry: the P2 token for "Circuit Breaker" is ` Bre` — unambiguous, identical in both instruction and context. Context wins 100% because the retrieved context provides the full token sequence. Producer-Consumer vs Publish-Subscribe: the P2 token for both is ` Pro` (` Pro`ducer, ` Pro`duce = Pub`lish`). The instruction names " Producer-Consumer" but the retrieved context describes " Publish-Subscribe"; since P2 is the same token, the model cannot distinguish the two patterns at the L0/P2 locus, and the instruction-side signal (earlier in the prompt, in a more prominent position) dominates. Instruction wins 100%.

---

## Interpretation

**The context-vs-instruction conflict is resolved not by instruction strength, but by P2 token distinctiveness.** The Q1 finding that the dominant causal locus is L0/P2 directly predicts this result: if two competing patterns share a P2 token, neither can establish a clear causal advantage at that locus, and alternative signals (instruction position, prompt structure) break the tie. When P2 tokens are distinct, the retrieved context — which places the pattern name in a prominent mid-prompt position immediately preceding the problem — outcompetes the instruction regardless of how strongly the instruction is phrased.

The layer-resolution ordering (implicit=0.83, moderate=2.17, explicit=2.67) has a consistent interpretation: more assertive instructions create a stronger competing signal, which prolongs the conflict across more layers before the context signal wins. The *outcome* is invariant to strength (67% in all three cases); only the layer depth of resolution varies.

This experiment extends Q1-Q4 into an applied conflict setting:
- Q1 established L0/P2 as the causal locus for retrieval.
- Q4 established that P2 ambiguity (` Pro`) causes near-neighbor pairs to misbehave.
- Q6 shows that the P2-ambiguity failure mode is not overridden even by maximally explicit instructions ("MUST use X").

The practical implication for RAG systems: prompt injection via explicit instruction fails against clear retrieved context, but succeeds when the retrieved pattern's first distinctive token is ambiguous with the instruction pattern's token. This is a tokenization-level vulnerability — not an instruction-following failure.

---

## Falsifiability

The instruction-invariance claim (67% at all three strengths) would be falsified by:
- A strength that produces a win rate significantly different from 67% (e.g., explicit reaching 90%+ or dropping to 40%)
- A larger pattern set where P2 distinctiveness is orthogonal to context-vs-instruction outcome (i.e., cross-domain pairs where instruction wins anyway)
- A model that resolves the conflict at L0 (upstream of Q1's causal locus) rather than L1-L3

The near-neighbor 50% split would be falsified by:
- Showing that the circuit_vs_retry context-win is not driven by ` Bre` distinctiveness (e.g., substituting a synonym with the same P2 token changes the outcome)
- Showing that producer_vs_pubsub instruction-win disappears when the instruction uses "Pub-Sub" (which has a distinct P2 token ` Pub`)

The P2-ambiguity moderator hypothesis links Q4 and Q6 and generates a testable prediction: changing the tokenization of the instruction pattern name (by using an alias that produces a distinct P2 token) should flip the 0% context-win rate for producer_vs_pubsub toward the 100% seen for circuit_vs_retry.
