# MATS Application Fact Sheet

This document is a non-prose evidence sheet.

Use it as source material when writing your own application text. It is intentionally factual and compressed rather than essay-like.

## Core Project Description

- Repo focus: mechanistic interpretability of retrieval-augmented language-model behavior
- Task framing: software design pattern recommendation from retrieved context
- Model family emphasized in writeups: Pythia small models, with some larger-model spot checks
- Main research arc: Q1-Q6

## Why This Project Is Mechanistically Interesting

- It separates retrieval grounding into sharper subquestions rather than treating "used context" as one vague concept
- It uses controlled prompt pairs rather than only free-form qualitative examples
- It repeatedly combines representation reading with causal interventions
- It includes correction steps when early findings were confounded or overstated

## Q1 Facts

- Main question: where retrieved context first enters the model causally
- Main method: activation patching across layer-position cells
- Main headline: dominant locus at layer 0, position 2, the pattern-name token
- Important refinement: roughly half the dominant effect was position-specific, not purely content-specific
- Follow-ups: control experiment, head decomposition, MLP-out follow-up, scale comparison
- Main lesson: early token-level signals can dominate more than expected

## Q2 Facts

- Main question: whether groundedness or usable context is readable from a layer
- Main method: linear probes on residual-stream activations plus steering
- Important correction: first strong result was confounded by prompt length
- Corrected result: coherence-like signal emerges strongly after early layers
- Causal test: erasing the direction hurts grounded behavior; injecting it into gibberish does not create grounded behavior
- Main lesson: readable features can act like gates or control states rather than full content features

## Q3 Facts

- Main question: whether chain-of-thought actually drives the answer
- Main method: faithfulness-style battery with direct/CoT comparisons, truncation, filler, swaps, and constraint tests
- Main headline: categorical answer remains highly stable even when CoT is poor or altered
- Main lesson: explanation text can be post-hoc rather than causally central

## Q4 Facts

- Main question: why one pattern pair broke the Q1 rule
- Main hypothesis: tokenization ambiguity weakens the usual early-token mechanism
- Main headline: anomalous behavior appears linked to ambiguous early sub-tokenization
- Main lesson: tokenization is mechanistically important, not merely preprocessing

## Q5 Facts

- Main question: whether there is a readable relevance feature separate from coherence
- Main method: compare correct context, garbled context, and coherent-but-wrong context
- Main headline: strong coherence feature, no clean linear relevance feature in the tested slice
- Important correction: earlier small-sample relevance signal was likely overfitting
- Main lesson: negative results are valuable when they precisely separate nearby concepts

## Q6 Facts

- Main question: when instruction and retrieved context disagree, which signal wins
- Main method: conflict prompts varying instruction strength and pair type, plus activation patching
- Main headline: context often wins overall; stronger instruction shifts the resolution layer more than the win rate
- Main lesson: instruction-context conflict can be resolved early and is shaped by representational factors like ambiguity and pair similarity

## Cross-Experiment Lessons

- Controls matter
- Confounds matter
- Readability is not causality
- Tokenization can materially affect the mechanism
- Coherence and relevance should be separated analytically
- Explanation text should not be assumed faithful

## Background / Motivation Themes You May Want To Reference

- symbolic AI vs neural computation
- conceptual spaces / geometry of meaning
- network-science style thinking about structured interactions
- infrastructure reliability, observability, and assurance
- need for observability-style tooling for large models

## Distinctive Research Taste Themes

- interest in internal computation, not only outputs
- interest in assurance and trustworthiness, not only capabilities
- preference for controlled experiments plus causal validation
- attention to tooling, observability, and reproducibility

## Safe Uses For This Document

- source of factual points when drafting your own text
- memory aid for interviews
- checklist to ensure you do not forget the methodological corrections

## Unsafe Use

- do not submit this document as application prose
- do not paraphrase it lazily into near-identical text
- do not treat it as a replacement for your own judgment or voice

