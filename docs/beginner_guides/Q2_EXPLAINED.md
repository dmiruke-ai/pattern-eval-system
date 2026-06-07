# Q2 Explained: Can We Read Groundedness From a Single Layer?

## What Q2 asked

Q2 asks:

> Is there a single layer whose activations reveal whether the model is actually using coherent retrieved context?

This is the project’s first step toward something like an internal grounding detector.

## Why this matters

A practical safety dream would be:

> Before the model answers, inspect its activations and tell whether it has real usable context or is effectively hallucinating.

Q2 is an attempt to move toward that.

## Core method: probing

Q2 trains linear probes on residual-stream activations.

Simple idea:
- collect activations from prompts with good context
- collect activations from prompts with bad context
- train a lightweight classifier to distinguish them

If the classifier succeeds at a given layer, that means the distinction is linearly readable from that layer.

Important beginner warning:
- readable does not automatically mean causal

That is why Q2 later adds steering.

## The first result was wrong for the right reason

Q2 initially found a striking result:
- near-perfect probe performance from very early layers

That looked like strong evidence of a clean grounding feature.

But the dataset had a confound:
- grounded prompts were much longer than the comparison prompts

So the probe could have been detecting:
- context length
- prompt structure
- amount of text

instead of actual semantic groundedness.

This is one of the most important educational moments in the repo. The result was not thrown away because it was inconvenient. It was corrected because the method demanded it.

## The fix: garbled but length-matched context

The corrected comparison condition kept:
- similar prompt length
- similar token count
- similar overall structure

but replaced coherent retrieved text with garbled tokens.

Now the question became cleaner:

> Can the probe distinguish coherent context from equally long nonsense?

## Experiments actually run for Q2

Q2 is a multi-stage question in the repo:

1. Build the grounded-vs-control dataset.
2. Collect residual-stream activations layer by layer.
3. Train linear probes per layer.
4. Repair the original dataset mistake with a length-matched garbled condition.
5. Use the learned probe direction as a steering vector to test causality.
6. Extend the analysis with coherent-but-irrelevant retrieval and representation-type follow-ups.

This matters because Q2 is not just "train a classifier." It is a progression from detection to causal validation.

## Corrected result

After the fix, the result became:
- layer 0: chance
- layer 1: good separation
- layer 3: perfect separation

This is much more believable.

Interpretation:
- layer 0 cannot know sequence coherence yet
- after one or a few layers, the model has already formed a strong internal distinction between coherent context and garbage

## What the feature seems to mean

The Q2 interpretation is not:
- "the model knows the context is correct"

It is closer to:
- "the model knows the context is coherent enough to be usable"

That is an important difference.

Later work in the repo makes this distinction sharper:
- coherence is detectable
- relevance is much harder

That is one reason Q5 exists.

## Why steering was necessary

A probe can tell you a direction is readable.
It cannot by itself tell you whether the direction matters to behavior.

So Q2 uses the probe direction as a steering vector:
- subtract it from grounded prompts
- add it to garbled prompts

Then observe what happens.

## Causal result

When the direction was removed from grounded prompts:
- grounded behavior degraded

When the direction was added to garbled prompts:
- performance did not become grounded

This asymmetry is the key result.

## What the asymmetry means

The feature seems to be:
- necessary for grounded behavior
- not sufficient to create grounded behavior by itself

Good intuition:

It behaves more like a gate, readiness condition, or control signal than like the actual content of the retrieved pattern.

In plain English:
- the model can internally represent "I have coherent context"
- but that signal alone cannot conjure the missing pattern information if the context is still nonsense

## Why this is scientifically useful

Q2 gives a more realistic interpretability target than "find the answer neuron."

Instead it suggests:
- some internal features act as control states
- some carry content
- some may mediate whether the model is willing or able to use what it received

That is a richer and more plausible picture of model computation.

## Connection to the other questions

- Q1 showed where the answer signal first enters.
- Q2 shows that by layer 3 the model has a strong coherence-related internal direction.
- Q3 asks whether later chain-of-thought text changes the answer after these early states have already formed.
- Q5 asks whether relevance can be read the same way coherence can.

## Important extension from the repo

The repo also tested a harder condition:
- coherent but irrelevant context

This matters because real deployment failures are often not "garbage text" failures. They are:
- plausible but wrong document
- coherent but mismatched retrieval

That extension showed the Q2 feature is much stronger for coherence than for relevance.

That sharpened the conclusion:

> Q2 found a coherence gate, not a clean correctness-or-relevance detector.

## Files to read after this

Primary writeups:
- [Q2_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_DRAFT.md)
- [Q2_FINDINGS.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_FINDINGS.md)
- [Q2_LESSWRONG_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_LESSWRONG_DRAFT.md)

Key scripts:
- [experiments/q2_build_dataset_lenmatched.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_build_dataset_lenmatched.py)
- [experiments/q2_collect_activations.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_collect_activations.py)
- [experiments/q2_train_probes.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_train_probes.py)
- [experiments/q2_steer.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_steer.py)
- [experiments/q2_coherent_irrelevant.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_coherent_irrelevant.py)
- [experiments/q2_ffn_attn_decomp.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_ffn_attn_decomp.py)
- [experiments/q2_steerability_decodability.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q2_steerability_decodability.py)

## One-sentence takeaway

Q2 shows that the model quickly forms a strong internal signal for context coherence, but that signal is a causal gate for grounded behavior rather than a full representation of relevant content.
