# Interpretability Terminology

Repo-aligned glossary for the main interpretability terms used in the Q1-Q6 research arc.

This document is not a generic ML glossary. It follows the meanings used in this repository's experiments, figures, and writeups.

## Diagram Roadmap

These existing repo figures are the fastest visual orientation:

![Q1 causal locus](../figures/diagram1_q1_locus.png)

Q1 focuses on where retrieved context first matters.

![Q2 probing and steering](../figures/diagram2_q2_probing.png)

Q2 focuses on readable features, probes, and causal steering.

![Q5 coherence vs relevance geometry](../figures/diagram5_q5_geometry.png)

Q5 focuses on the distinction between coherence and relevance.

![Q6 instruction vs context conflict](../figures/diagram6_q6_conflict.png)

Q6 focuses on conflict resolution when instruction and retrieved context disagree.

## 1. Core Framing Terms

### Interpretability

Interpretability means understanding why the model made a choice and how it computed that choice.

Repo example:
- The dashboard can show not just which pattern was selected, but also whether the model stayed grounded in retrieved context and which internal signals predicted that behavior.

### Mechanistic Interpretability

Mechanistic interpretability means looking inside the model's actual computation rather than only judging the final output.

Repo example:
- Q1 uses activation patching to find the causal location of the pattern-selection signal.
- Q2 uses linear probes and steering vectors to study a context-coherence feature.
- Q3 tests whether chain-of-thought text actually drives the answer.

### Behavioral Analysis

Behavioral analysis looks only at outputs and external behavior.

Repo example:
- Hallucination rate, constraint adherence, and sycophancy checks are behavioral measurements.

### Mechanistic Analysis

Mechanistic analysis inspects internal states such as activations, attention patterns, and residual-stream directions.

Repo example:
- `interpretability/mechanistic_analyzer.py`
- `interpretability/probing_classifiers.py`
- `interpretability/model_steering.py`

## 2. Model-Internal Terms

### Token

A token is the unit of text the model processes.

Detailed example:
- The string `Producer-Consumer` may be split into multiple tokens.
- Q4 shows that tokenization details can materially change routing and explain anomalies in the patching results.

### Position

A position is where a token sits in the prompt.

Detailed example:
- Q1's most important finding is not just "which token matters" but "which token at which position matters."
- The dominant causal cell is `layer 0, position 2`, abbreviated `L0/P2`.

### Layer

A layer is one stage of transformer computation.

Detailed example:
- Early layers often carry routing and lookup effects.
- In this repo, Q1 finds the main pattern-selection signal extremely early, while Q2 finds a strong coherence-related feature by layer 3.

### Attention Head

An attention head is a sub-component that reads information from one position and routes it to another.

Detailed example:
- A head might read the pattern-name token and copy useful information toward the output position.
- Q1's decomposition work asks whether one or more heads explain the main effect.

### MLP or FFN

The MLP, also called the feed-forward network, is the non-attention sublayer that transforms representations at each position.

Detailed example:
- Q1 finds that much of the decisive signal at `L0/P2` lives in the `L0` MLP output rather than in any single attention head.

### Residual Stream

The residual stream is the running representation that every layer reads from and writes to.

Simple diagram:

```text
input embedding
   -> layer 0 writes to residual stream
   -> layer 1 reads the same stream and adds its update
   -> layer 2 reads the updated stream and adds again
   -> ...
   -> output logits
```

Why it matters here:
- Q1 localizes which residual-stream cell causally determines the answer.
- Q2 and Q5 ask whether specific concepts are readable as directions in the residual stream.

### Activation

An activation is the numeric internal state at a specific hook point, layer, and position.

Detailed example:
- Q2 collects activations from the final prompt token across layers, then trains probes on those activation vectors.

### Hook

A hook is an instrumentation point where the code can read or modify activations.

Repo example:
- `blocks.{L}.hook_resid_pre`
- `blocks.{L}.hook_resid_post`
- `blocks.{L}.hook_attn_out`
- `blocks.{L}.hook_mlp_out`

## 3. Causal Analysis Terms

### Activation Patching

Activation patching means replacing an activation from one run with the corresponding activation from another run to test whether that internal state causally matters.

Detailed example:
- Run A: prompt with the correct retrieved pattern.
- Run B: prompt with a conflicting or corrupted pattern.
- Patch one cell from A into B.
- If the answer flips back toward the correct one, that cell was causally important.

### Path Patching

Path patching is a more specific causal test that isolates a route through the computation rather than only a single cell.

Detailed example:
- Instead of asking "does `L0/P2` matter?", path patching asks something like "does information flow from `P2` through an `L1` route into the last position?"

### Causal Locus

The causal locus is the layer-position region most responsible for a behavior.

Repo example:
- Q1 identifies `L0/P2` as the dominant causal locus for pattern selection.

### Normalized Recovery

Normalized recovery measures how much a patch restores the correct behavior.

Detailed example:
- A high recovery score means that patching a specific internal state repairs much of the error caused by the corrupted prompt.

### Head Decomposition

Head decomposition asks which attention heads account for an observed causal effect.

Detailed example:
- If no single head explains the effect, the signal may live elsewhere, such as in the MLP or in distributed multi-head structure.

### MLP Decomposition

MLP decomposition asks how much of an effect is attributable to the feed-forward sublayer rather than attention.

Repo example:
- The Q1 decomposition result points strongly at the `L0` MLP as the main content-specific store.

## 4. Probe and Feature Terms

### Linear Probe

A linear probe is usually a logistic-regression classifier trained on activations from a single layer.

What it tells you:
- If the probe separates two conditions above chance, the distinction is linearly readable at that layer.

Detailed example:
- Q2 trains per-layer probes to separate grounded coherent context from garbled context.

### Probe Direction

The probe direction is the weight vector learned by the probe.

Why it matters:
- It is treated as the direction in activation space that best separates the target concept.
- That same direction can later be used for steering.

### Feature

In this repo, a feature means a direction or structured pattern in activation space associated with some concept.

Detailed example:
- "Context is coherent" is treated as a candidate feature.
- "Retrieved context is relevant to this problem" is another candidate feature.

### Linearly Readable

A concept is linearly readable if a linear classifier can recover it from the activations.

Important caveat:
- Linearly readable does not mean the model explicitly "thinks in words."
- It only means the information is accessible via a linear boundary.

### AUC

AUC, area under the ROC curve, measures how well a probe separates classes.

Interpretation:
- `0.50` means chance.
- `1.00` means perfect separation.
- Below `0.50` means the held-out probe is systematically wrong.

Repo example:
- Q2 coherence probe reaches very high AUC.
- Q5 relevance probe collapses under cross-validation.

### Cross-Validation

Cross-validation evaluates the probe on held-out data rather than on the same examples used for fitting.

Why it matters:
- It is the main defense against overfitting.
- Q5's apparent relevance result in the smaller run disappeared when tested with 126-sample, 5-fold cross-validation.

### Shuffled-Label Control

A shuffled-label control reruns probe training after randomizing the labels.

Why it matters:
- If the shuffled probe still performs well, the probe is exploiting artefacts rather than the target concept.

### Probing Fallacy

The probing fallacy is when a probe succeeds for the wrong reason.

Detailed example:
- If grounded prompts are longer than corrupted prompts, a probe may detect prompt length rather than groundedness.
- Q2 explicitly fixes this with length-matched controls.

## 5. Readout and Geometry Terms

### Logit Lens

The logit lens projects intermediate activations into vocabulary space using the model's unembedding matrix.

What it is good for:
- Asking whether an internal state already points toward specific output tokens.

Detailed example:
- A feature may be causally important but still fail to decode into a clean vocabulary distribution.

### Decodable

A direction is decodable if projecting it through the unembedding yields an interpretable token distribution.

### Steerable but Not Decodable

This repo uses this phrase for directions that causally change behavior when injected or removed, but do not look semantically clean under the logit lens.

Repo example:
- The Q2 coherence direction is described this way.

### Cosine Similarity

Cosine similarity measures geometric alignment between two vectors.

Interpretation:
- Near `+1`: same direction.
- Near `0`: orthogonal or unrelated.
- Near `-1`: opposite directions.

### Orthogonal

Orthogonal means near-zero cosine similarity.

Detailed example:
- Q5 asks whether the coherence and relevance probe directions are aligned or orthogonal.
- The corrected interpretation in the repo is subtle: near-zero cosine does not automatically prove two meaningful separate features; it can also mean one real direction and one noisy direction.

### Subspace

A subspace is a region of representation space that may contain one or more related features.

### Superposition

Superposition means multiple features share overlapping dimensions rather than each having a perfectly isolated axis.

Why it matters:
- A feature can matter causally even if it is not cleanly decodable into human-readable vocabulary.

## 6. Retrieval-Grounding Terms

### Grounded Context

Grounded context means the retrieved context actually matches the current problem.

Detailed example:
- If the problem is about `Producer-Consumer` and the prompt includes the correct `Producer-Consumer` description, that is grounded context.

### Garbled Context

Garbled context means the text has been corrupted so semantic coherence is destroyed while token statistics may remain similar.

Detailed example:
- Q2 uses word-shuffled descriptions as a length-matched garbled control.

### Coherent-but-Wrong Context

Coherent-but-wrong context is real, meaningful text for the wrong pattern.

Detailed example:
- Giving a clean `Publish-Subscribe` description for a `Producer-Consumer` problem.

### Coherence

Coherence means the context is real, well-formed, meaningful text rather than noise.

Detailed example:
- A clean but wrong pattern description is still coherent.
- A word-shuffled description is not coherent.

### Relevance

Relevance means the context is not just coherent but also the correct context for the current task.

Detailed example:
- Correct `Producer-Consumer` text for a `Producer-Consumer` problem is relevant.
- Correctly written `Publish-Subscribe` text for that same problem is coherent but irrelevant.

### Coherence Feature

The coherence feature is the candidate internal direction that separates coherent retrieved text from garbled text.

Repo example:
- Q2 finds a robust readable coherence-related direction by layer 3.

### Relevance Feature

The relevance feature is the candidate internal direction that would separate correct context from coherent-but-wrong context.

Repo example:
- Q5 tests for this and treats the final result as negative for a robust linear relevance feature in the tested residual-stream slice.

### Gate

A gate is a control-like signal that changes whether the model can use information, rather than storing the missing information itself.

Detailed example:
- Removing the coherence direction hurts grounded behavior.
- Injecting the same direction into garbled context does not create the missing factual content.
- This is why the repo describes the coherence signal as a gate.

### Necessary but Not Sufficient

This means the feature is required for a behavior, but the feature alone cannot produce the full behavior.

Detailed example:
- The coherence direction helps the model use real context.
- But adding it without the right context does not magically create the correct answer.

## 7. Steering Terms

### Steering Vector

A steering vector is a direction added to or subtracted from activations during inference.

Detailed example:
- Take the normalized Q2 probe direction.
- Add it to a run to push the model toward the probed concept.
- Subtract it to push away from the concept.

### Steering

Steering is the act of intervening on activations using such a vector.

### Dose-Response

Dose-response means stronger steering produces a stronger effect.

Why it matters:
- A monotonic dose-response is evidence that the intervention is causally upstream rather than accidental.

## 8. Faithfulness Terms

### Chain-of-Thought or CoT

Chain-of-thought is the model's generated reasoning text.

### Faithfulness

Faithfulness asks whether that reasoning text actually causes the final answer.

Detailed example:
- A model may produce plausible reasoning after the decision is already fixed.
- In that case the reasoning is not faithful to the real internal computation.

### Post-Hoc Confabulation

Post-hoc confabulation means the model tells a plausible story after the answer has effectively already been chosen.

Repo example:
- Q3 argues that much of the generated reasoning behaves this way.

### Constraint Sensitivity

Constraint sensitivity asks whether changing a constraint in the prompt changes the model's confidence or decision.

### Swap Faithfulness

Swap faithfulness asks whether swapping reasoning-relevant content changes the answer the way genuine reasoning should.

## 9. One-Pass Worked Example

Suppose the task really requires `Producer-Consumer`.

Condition A:
- Prompt includes the correct `Producer-Consumer` description.
- This is coherent and relevant.

Condition B:
- Prompt includes a word-shuffled version of that description.
- This is not coherent and not relevant.

Condition C:
- Prompt includes a clean `Publish-Subscribe` description.
- This is coherent but not relevant.

What each experiment asks:

```text
Q1: Where does the decision signal first enter?
-> Finds an early causal locus around L0/P2.

Q2: Can we linearly read "context is coherent"?
-> Yes, strongly.

Q2 steering: Does that direction matter causally?
-> Yes, removing it hurts grounded behavior.

Q5: Can we linearly read "context is relevant" as a separate robust feature?
-> In the tested residual-stream slice, no.

Q3: Does the model's written reasoning cause the answer?
-> Often no; the answer may already be committed.
```

## 10. Fast Reading Map

If you want the shortest route from terminology to experiments:

1. `docs/INTERPRETABILITY_INTRO.md`
2. `docs/beginner_guides/Q1_EXPLAINED.md`
3. `docs/beginner_guides/Q2_EXPLAINED.md`
4. `docs/beginner_guides/Q5_EXPLAINED.md`
5. `docs/beginner_guides/Q3_EXPLAINED.md`
6. `docs/PROJECT_DOCUMENTATION.md`

## 11. Main Repo References

- `experiments/q1_activation_patching.py`
- `experiments/q1_path_patch.py`
- `experiments/q2_train_probes.py`
- `experiments/q2_steer.py`
- `experiments/q2_coherent_irrelevant.py`
- `experiments/q3_cot_faithfulness.py`
- `experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py`
- `interpretability/probing_classifiers.py`
- `interpretability/model_steering.py`
- `interpretability/cot_faithfulness.py`
