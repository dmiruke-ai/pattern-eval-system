# Q5 Explained: Coherence vs Relevance Geometry

## What Q5 asked

Q5 asks:

> Does the model contain a readable linear feature for relevance, separate from its feature for coherence?

This is a direct follow-up to Q2.

Q2 already suggested the model can distinguish:
- coherent retrieved text
- garbled nonsense

Q5 asks the harder and more important question:

> Can the model also distinguish "the right coherent text for this problem" from "coherent but wrong text"?

## Why this matters

In real systems, many failures do not look like garbage.

They look like this:
- the retrieved document is fluent
- the retrieved document is plausible
- the retrieved document is simply the wrong one

So relevance is a more deployment-relevant concept than mere coherence.

## Experimental design

Q5 uses three conditions:
- A: correct and coherent context
- B: garbled context
- C: coherent but wrong context

Then it trains two kinds of probes:
- AB probe: coherence test
- AC probe: relevance test

This design is conceptually clean and easy for beginners to understand.

## Experiments actually run for Q5

The Q5 sequence is straightforward but methodologically important:

1. Construct a three-condition dataset with correct, garbled, and coherent-but-wrong retrieval.
2. Train one family of probes for coherence and another for relevance.
3. Evaluate with 5-fold cross-validation rather than relying on a single in-sample score.
4. Compare the learned directions geometrically across layers.
5. Contrast the authoritative CV result with the earlier smaller run that appeared to show relevance.

For a new researcher, this is one of the clearest examples in the repo of how to turn an attractive preliminary signal into a more defensible final conclusion.

## Main finding

The coherence result replicates strongly.
The relevance result does not.

In other words:
- the model has a very strong readable signal for "real text vs noise"
- the model does not expose a clean readable linear signal for "right text vs wrong text" in the tested representation slice

This is the central negative result.

## Why the negative result matters

A beginner may hear "negative result" and think "failed experiment."

That is the wrong frame.

Q5 is valuable because it sharply separates two things that are often blurred together:
- context quality
- context relevance

The model can appear grounded in one sense while still failing in the other.

That is exactly the kind of distinction mechanistic interpretability is good at revealing.

## The methodological lesson

Q5 also contains a major scientific correction.

An earlier smaller run seemed to show a relevance feature.
With a larger dataset and cross-validation, that signal disappeared.

This is not an embarrassment. It is one of the strengths of the repo.

It demonstrates:
- small-sample probing can overfit badly
- cross-validation is essential
- interesting results deserve stress-testing, especially when they fit a neat story

## Geometric interpretation

Q5 also frames the result geometrically.

The coherence direction is stable and strong.
The relevance direction is not cleanly readable and appears effectively absent as a linear feature in the tested slice.

That means:
- the model’s internal geometry supports one distinction clearly
- it does not support the other distinction in the same simple way

This is a good beginner example of why "the model knows X" is too vague.

You need to ask:
- where is X represented?
- is X linearly readable?
- is X causal?
- is X localized or distributed?

## What Q5 does not say

Q5 does not say:
- the model has no notion of relevance at all
- relevance could not be encoded nonlinearly
- other positions or attention patterns would also fail

It says something narrower:

> In the tested residual-stream slice, relevance is not exposed as a clean linear feature the way coherence is.

That precision is one reason the result is useful.

## Why this is one of the most important docs for a new researcher

Q5 teaches three research habits very clearly:

1. Separate similar concepts before measuring them.
2. Treat negative results as valuable if they carve the space cleanly.
3. Use cross-validation before claiming a new internal feature.

Those habits matter beyond this one repo.

## Files to read after this

Primary writeup:
- [Q5_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q5_DRAFT.md)

Key scripts:
- [experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py)
- [experiments/q5_coherence_relevance/q5_visualize.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q5_coherence_relevance/q5_visualize.py)

Related context:
- [Q2_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_DRAFT.md)
- [Q2_FINDINGS.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_FINDINGS.md)

## One-sentence takeaway

Q5 shows that the model can cleanly recognize "real text" without cleanly representing "the right text for this task," which is a much deeper challenge for trustworthy retrieval.
