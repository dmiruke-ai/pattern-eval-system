# Q6 Explained: When Instruction and Context Fight

## What Q6 asked

Q6 asks:

> If the prompt instruction says one thing and the retrieved context says another, which one wins inside the model?

This is the most directly alignment-relevant question in the series.

## Why this matters

Many real failures can be understood as conflicts between signals:
- a system instruction says "follow policy"
- retrieved context says something else
- user text implies a third thing

If we want robust AI systems, we need to know how these competing signals are resolved.

Q6 studies one simplified version of that conflict.

## Experimental setup

Each prompt contains:
- an instruction that nominates one pattern
- retrieved context that supports a different pattern

The experiments vary:
- instruction strength
- pattern pair type
- problem instance

Then they examine:
- which signal wins behaviorally
- where in the network the conflict seems to resolve

## Experiments actually run for Q6

Q6 combines behavioral conflict testing with mechanistic localization:

1. Create prompts where instruction and retrieved context deliberately disagree.
2. Vary instruction strength from weak to strong phrasing.
3. Compare cross-domain pairs and near-neighbor pairs.
4. Measure which signal wins for each scenario.
5. Use activation patching to estimate the dominant layer where the conflict resolves.
6. Compare the small-model result against larger-model spot checks.

This gives Q6 more depth than a simple prompt-following benchmark. It asks both who wins and where the winner seems to be determined.

## Main result

Overall, context wins more often than instruction.

More specifically, the drafts report:
- context wins in about two thirds of tested scenarios
- stronger instructions do not change the win rate much
- stronger instructions mostly shift the layer where conflict resolves

This is a subtle and important finding.

## Plain-English interpretation

A beginner might expect:
- weak instruction loses
- strong `MUST` instruction wins

Q6 suggests the situation is more interesting:
- making the instruction stronger does not automatically make it more powerful in outcome
- it mostly changes how long the competition persists internally before one side wins

That means instruction strength may affect process more than result.

## The pair-type effect

Q6 reports a strong difference between:
- cross-domain pairs
- near-neighbor pairs

Cross-domain pairs are easier to separate.
Near-neighbor pairs are much more competitive.

This is where Q6 reconnects to Q4:
- token ambiguity helps explain why some near-neighbor conflicts are hard

So the model is not just weighing "instruction vs context" abstractly.
It is doing so under representation constraints created by tokenization and semantic similarity.

## Why the layer result matters

The conflict tends to resolve early, around layer 2 in the small-model setup.

That matters because it suggests:
- the model is not performing a long, deliberate comparison late in generation
- the conflict is settled relatively early in the forward pass

This is consistent with the broader story from Q1-Q3:
- early layers commit a lot
- later reasoning text is not where the main categorical decision happens

## Why this matters for safety and prompt injection

Q6 is not a full prompt-injection study, but it points in that direction.

If retrieved context can override a strong instruction in many cases, then:
- instruction-following alone is not enough for safety
- retrieval quality and conflict-aware system design matter

If the conflict outcome depends on lexical ambiguity and pair structure, then:
- prompt-injection risk is partly a representational issue, not just a policy issue

That is a useful interpretability lens for security-minded readers.

## What Q6 does not prove

Q6 does not prove:
- context always beats instruction
- all instruction-tuned models behave this way
- real prompt-injection attacks reduce to this simple setup

It gives a disciplined first answer:

> In this controlled conflict task, context often wins, and stronger instructions change the internal resolution layer more than they change the final winner.

## Files to read after this

Primary writeup:
- [Q6_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q6_DRAFT.md)

Key scripts:
- [experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q6_instruction_conflict/q6_instruction_vs_retrieval.py)
- [experiments/q6_instruction_conflict/q6_visualize.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q6_instruction_conflict/q6_visualize.py)

Related context:
- [Q4_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q4_DRAFT.md)
- [Q5_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q5_DRAFT.md)

## One-sentence takeaway

Q6 shows that instruction-context conflict is usually resolved early and often in favor of context, with token ambiguity and task similarity playing a major role.
