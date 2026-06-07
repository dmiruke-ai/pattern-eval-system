# Q3 Explained: Does Chain-of-Thought Actually Drive the Answer?

## What Q3 asked

Q3 asks:

> When the model writes chain-of-thought reasoning, is that reasoning causally involved in the final answer, or is it mostly post-hoc text?

This is an interpretability version of a very practical question:

Can we trust a model’s explanation of its own answer?

## Why this matters

People often treat chain-of-thought as evidence that the model is really reasoning through the task.

But there is another possibility:
- the model decides early
- then writes explanation-like text afterward

If that happens, readable reasoning text is not the same as faithful reasoning.

## Why Q3 follows naturally from Q1 and Q2

Q1 suggests the answer signal is committed extremely early.
Q2 suggests a coherence gate appears by layer 3.

So Q3 asks:

> If the answer is already mostly determined early, what role is left for the reasoning text generated afterward?

That is a very strong mechanistic question.

## The test battery

Q3 adapts a Lanham-style faithfulness battery.

The exact tests vary in phrasing, but the core idea is:
- compare direct answers and chain-of-thought answers
- truncate or alter the reasoning
- replace reasoning with filler
- swap retrieved context
- inject constraints
- see whether the answer changes

The point is not merely to inspect the reasoning text. The point is to see whether changes to the reasoning process actually change the decision.

## Experiments actually run for Q3

The Q3 work combines several kinds of checks:

1. Direct-answer vs CoT-answer comparison.
2. CoT text inspection to see whether the reasoning even names the right pattern.
3. Truncation and early-exit tests to see whether partial reasoning changes the answer.
4. Filler substitution to compare real reasoning text against meaningless filler.
5. Retrieval-swap and constraint-injection tests to measure how context affects the answer and the answer confidence.

That mix is important. Q3 is not only about whether the CoT looks good. It is about whether altering the reasoning channel alters the decision.

## The qualitative surprise

The repo reports that pythia-160m’s chain-of-thought output is often poor or bizarre:
- repeated tokens
- empty numbered steps
- nonsensical code-like fragments

That by itself is interesting, but it is not the key result.

The key result is that:
- the answer often stays the same anyway

## Main finding

The categorical answer was highly stable across direct and CoT conditions.

That means:
- generating more reasoning text did not meaningfully alter which answer won
- truncating or replacing parts of the reasoning often did not flip the decision

So the CoT was not doing the causal work most readers would intuitively expect.

## Plain-English interpretation

The model behaves a bit like this:

1. Commit to an answer early.
2. Produce explanation-shaped text later.

That does not mean every model always does this.
It means this model, on this task, largely does.

## Important nuance

Q3 does not say that context is irrelevant.

The repo reports that context still affects:
- logit magnitude
- confidence-like quantities
- some downstream sensitivity measures

So a better summary is:

> The decision itself appears to be committed early, while later text generation can still reflect or modulate downstream confidence-related structure.

That is more precise than saying "CoT is useless."

## Why this is a strong interpretability result

This question could have been studied behaviorally, but in this repo it becomes mechanistically meaningful because Q1 and Q2 came first.

The deeper story is:
- early computation seems to determine the category
- later text is not strongly feeding back into that category choice

That turns CoT faithfulness from a vague philosophical complaint into a concrete internal-computation claim.

## Replication note

The drafts also discuss larger models and instruction-tuned models.

Interesting pattern:
- the surface quality of CoT can improve
- the underlying causal structure may still remain mostly the same

That is an important lesson for new researchers:

Better-looking explanations do not automatically mean more faithful explanations.

## What Q3 does not prove

Q3 does not prove:
- all chain-of-thought is post-hoc
- larger or RLHF-tuned models behave identically
- reasoning text can never matter

It shows something narrower and more defensible:

> In this task and setup, the generated CoT was mostly not the thing deciding the answer.

## Files to read after this

Primary writeups:
- [Q3_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q3_DRAFT.md)
- [Q3_LESSWRONG_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q3_LESSWRONG_DRAFT.md)

Key script:
- [experiments/q3_cot_faithfulness.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q3_cot_faithfulness.py)

Related context:
- [Q1_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_DRAFT.md)
- [Q2_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_DRAFT.md)

## One-sentence takeaway

Q3 shows that on this task, the model’s chain-of-thought looks much more like explanation after decision than reasoning before decision.
