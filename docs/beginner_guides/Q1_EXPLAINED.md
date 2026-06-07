# Q1 Explained: Where Retrieved Context First Enters the Model

## What Q1 asked

Q1 asks:

> When the model is given retrieved context, where inside the network does that context first matter for the answer?

This is the first mechanistic question in the project. If you do not know where the signal enters, it is hard to know where to probe, steer, or debug later.

## Why this matters

A beginner might assume the model reads the retrieved description, reasons over it for several layers, and only later decides what pattern to recommend.

Q1 tests whether that story is true.

If the answer came from a rich mid-layer circuit, that would suggest:
- retrieval grounding is distributed and algorithmic
- later layers are doing the important work

If the answer came mostly from an early embedding, that would suggest:
- the model may be using a much shallower shortcut
- token identity matters more than deeper reasoning

## Core method: activation patching

Q1 uses activation patching.

Simple version:

1. Run the model with the correct retrieved pattern.
2. Run the model again with the wrong retrieved pattern.
3. Copy one activation from the correct run into the wrong run.
4. See whether that single repair helps restore the correct answer.

If repairing one cell changes the answer a lot, that cell mattered causally.

The repo's systems analogy from `MATS-Application-Research-Summary.pdf` is useful:
- clean run = healthy cluster
- corrupted run = bad configuration
- patching = inject known-good state at one location and see if the system recovers

## The setup used here

The prompts had the form:

```text
Pattern: {pattern description}. Problem: {problem}. Recommendation:
```

The experiment compared:
- clean prompt: correct pattern description
- corrupted prompt: wrong pattern description

The main metric was a normalized recovery score:
- `0.0` means patching that location did nothing
- `1.0` means patching that location fully restored the clean behavior

## Experiments actually run for Q1

The repo's Q1 work is not a single script. It is a small sequence:

1. A full activation-patching sweep across layers and positions to find the dominant causal cell.
2. A position-control experiment to separate content-specific from position-specific effects.
3. An attention-head decomposition follow-up to test whether a specific head explained the anomaly.
4. An MLP-out patching follow-up to see whether the content-specific part lived in early MLP computation.
5. A scale-up comparison on a larger Pythia model to test whether the same mechanism persisted.

That sequence is worth noticing because it shows how one mechanistic result gets refined rather than merely reported.

## Main result

The dominant locus was:
- layer 0
- position 2

Position 2 is the first content token of the pattern name, such as `Circuit` in `Circuit Breaker`.

Headline finding:

> Patching the layer-0 embedding at the pattern-name token recovered about 90% of the clean-vs-corrupted logit difference.

For a beginner, the surprising part is that this is before any deep reasoning. The strongest signal is at the very start of processing.

## What this means in plain English

The model often behaves as though the earliest distinctive token in the pattern name already carries most of the answer signal.

That does not mean the later layers do nothing. It means:
- the earliest part of the computation is doing far more of the work than expected
- there is no obvious "mid-layer retrieval circuit" dominating the task

This is one of the main reasons Q1 matters. It reorients the rest of the research agenda.

## The important correction: the control experiment

The first reading of Q1 could have been too strong:

> The pattern-name embedding itself fully explains the result.

That interpretation did not survive the control.

The control replaced the clean token at position 2 with a random unrelated token and reran the same patching logic.

Why?

Because the original effect could mix together two things:
- content-specific information
- position-specific prompt effects

The result:
- about half the effect was content-specific
- about half was position-specific

This is one of the most important scientific corrections in the repo.

Practical interpretation:
- the model is partly using the actual content of the pattern-name token
- but part of the effect also comes from how that token sits in the prompt and how replacing it changes the model's continuation bias

## Where the content-specific part seems to live

Follow-up analysis suggested that the content-specific signal is concentrated in:
- layer 0
- MLP output
- pattern-name token position

That is a subtler result than "the embedding alone does everything."

Better phrasing:

> The dominant causal region is still extremely early, but the signal includes both token-content and prompt-position effects, and the content-specific contribution is strongly tied to layer-0 MLP processing at the pattern-name token.

## The anomaly that led to Q4

Most pattern pairs followed the Q1 rule.
One did not:
- Producer-Consumer vs Publish-Subscribe

That pair showed a peak at a later location, around layer 1 and the last position, instead of the usual layer 0 / position 2 locus.

That anomaly became the central question of Q4.

This is a good example of how science in the repo progresses:
- Q1 finds the main rule
- one pair breaks it
- Q4 asks why the exception exists

## Scale result

The repo reports that the same broad structure holds at pythia-410m:
- same dominant early locus
- slower decay through the network
- no new strong mid-layer retrieval circuit emerges

This makes the Q1 result more credible because it is not just a one-model fluke.

## What Q1 does not prove

Q1 does not prove that:
- large instruction-tuned models behave the same way
- all retrieval tasks are embedding-dominated
- the model "understands nothing"

It proves something narrower and more useful:

> In this task and prompt format, the strongest causal contribution to the correct answer appears extremely early, at the pattern-name token.

## Files to read after this

Primary writeups:
- [Q1_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_DRAFT.md)
- [Q1_FINDINGS.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_FINDINGS.md)
- [Q1_LESSWRONG_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_LESSWRONG_DRAFT.md)

Key scripts:
- [experiments/q1_activation_patching.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q1_activation_patching.py)
- [experiments/q1_control.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q1_control.py)
- [experiments/q1_head_decomp.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q1_head_decomp.py)
- [experiments/q1_mlp_producer.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q1_mlp_producer.py)
- [experiments/q1_path_patch.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q1_path_patch.py)

## One-sentence takeaway

Q1 shows that in this retrieval task, the answer signal enters much earlier and more shallowly than you would expect, and careful controls are necessary to separate true content effects from prompt-position artifacts.
