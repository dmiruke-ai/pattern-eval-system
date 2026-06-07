# Q4 Explained: Why One Pattern Pair Broke the Rule

## What Q4 asked

Q4 asks:

> Why did one pattern pair violate the main Q1 result?

This is exactly the kind of question good mechanistic work should ask. A strong rule is useful. An exception to a strong rule is often even more useful.

## The Q1 rule that got broken

Q1 found that the dominant causal locus was usually:
- layer 0
- position 2

That is the early pattern-name token embedding.

But one pair, Producer-Consumer vs Publish-Subscribe, did not behave that way.

Instead, it showed a later and different-looking peak.

## Why this mattered

If the exception were random noise, it would not deserve a whole follow-up question.

If the exception had a real cause, then it could reveal:
- an important failure mode
- a hidden dependency of the mechanism
- a predictive variable that Q1 had not measured directly

Q4 argues that the predictive variable is tokenization ambiguity.

## The central hypothesis

The problem is not only the concept. It is how the tokenizer breaks the concept apart.

Example:
- `Circuit` is relatively distinctive
- `Producer` starts with ` Pro`, which is a shared prefix appearing in many other words and concepts

That means the early token at position 2 is less informative for `Producer` than for `Circuit`.

If Q1's main mechanism depends heavily on that early token, then a weaker or more ambiguous early token should weaken the mechanism.

That is the idea Q4 tests.

## Experiments actually run for Q4

Q4 focuses on one anomaly and examines it from several angles:

1. Revisit the anomalous pair from Q1.
2. Compare tokenization structure between anomalous and normal pairs.
3. Measure whether attention to the key early token position collapses in the anomalous case.
4. Use path-patching style analysis to see whether routing shifts to other positions.
5. Check whether the same story appears again at a larger scale.

This is a useful template for anomaly analysis: isolate the exception, test a concrete mechanism, then ask whether the same mechanism predicts other cases.

## What Q4 found

Q4 reports that for the anomalous pair:
- attention to the key early token position collapses
- the model stops relying on the usual clean early-token route
- the signal becomes more distributed or routed differently

The exact replacement route is less tidy than the original Q1 rule, which is itself informative.

This suggests:
- the model’s preferred shallow mechanism failed
- it had to fall back to something less direct

## Plain-English interpretation

The model usually likes to grab the earliest distinctive part of the pattern name and use that as a shortcut.

If that token is ambiguous, the shortcut is less reliable.

Then the model has to do more downstream work to disambiguate the pattern.

That is why Q4 matters:
- it turns tokenization from a nuisance detail into a mechanistic predictor

## Why this is broader than one anomaly

Q4 implies a general warning for interpretability and retrieval work:

> If the key pattern or document identifiers tokenize ambiguously, the model may route information differently and appear less grounded or less stable for reasons that have little to do with high-level semantics.

That matters for:
- prompt design
- retrieval chunk titles
- naming conventions
- choosing labels in controlled experiments

## Scientific value of Q4

Q4 is valuable even though it does not produce a perfectly neat replacement circuit.

It shows:
- the exception is not arbitrary
- tokenization can predict when the shallow mechanism will break
- interpretability conclusions can depend on representational details at the tokenizer level

That is a high-value lesson for new researchers.

## What remains open

The repo treats the tokenization explanation as strong but still open to broader validation.

Natural next steps:
- rename the pattern and rerun the experiment
- test more `Pro...` pattern names
- look for other tokenizer-dangerous prefixes

These follow-ups are exactly the sort of crisp research extensions a new researcher can understand and build on.

## Files to read after this

Primary writeup:
- [Q4_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q4_DRAFT.md)

Key scripts:
- [experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py)
- [experiments/q4_near_neighbor_anomaly/q4_visualize.py](/home/damir/PORTFOLIOS/pattern-eval-system/experiments/q4_near_neighbor_anomaly/q4_visualize.py)

Related context:
- [Q1_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_DRAFT.md)
- [Q1_FINDINGS.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_FINDINGS.md)

## One-sentence takeaway

Q4 shows that one of the most important hidden variables in retrieval interpretability can be tokenization itself: if the early key token is ambiguous, the model’s usual shallow route can break.
