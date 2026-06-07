# Beginner Guides

This folder contains beginner-oriented documentation derived from the repo's research drafts, findings notes, and background materials.

## Files

### 1. INTERPRETABILITY_BEGINNER_RESEARCH_GUIDE.md

The main orientation guide for:
- lay readers who want a plain-English explanation of interpretability
- new researchers who need the core concepts, research framing, and experiment arc
- readers trying to understand how Q1-Q6 fit together as one story

### 1b. INTERPRETABILITY_LONGFORM_REPORT.md

A single merged narrative report that:
- combines the background motivation, core concepts, and Q1-Q6 arc
- is easier to share as one document
- works as the best single-file starting point for a serious first read

### 1c. MATS_SELF_WRITING_TEMPLATE.md

A self-writing template pack containing:
- a bare outline
- prompted sections
- a fill-in-the-blanks worksheet
- a self-writing draft scaffold

### 1d. MATS_APPLICATION_FACT_SHEET.md

A compressed factual reference for:
- Q1-Q6 headlines
- methodological lessons
- motivation themes
- research-taste themes

Designed to support your own writing, not replace it.

### 2. Q1_EXPLAINED.md

Beginner-friendly explanation of the Q1 activation patching work:
- what activation patching is
- why layer 0 / position 2 matters
- what the control experiment changed
- what remains unresolved

### 3. Q2_EXPLAINED.md

Beginner-friendly explanation of the Q2 probing and steering work:
- what linear probes measure
- how a length confound created a false result
- how the corrected dataset changed the conclusion
- what the steering intervention showed causally

### 4. Q3_EXPLAINED.md

Beginner-friendly explanation of the Q3 chain-of-thought faithfulness work:
- why CoT can be misleading
- what the seven tests checked
- why post-hoc reasoning is still important even when it looks bad

### 5. Q4_EXPLAINED.md

Beginner-friendly explanation of the Q4 tokenization anomaly work:
- why one pattern pair broke the Q1 rule
- how tokenization ambiguity changes routing
- why this matters for interpreting retrieval results

### 6. Q5_EXPLAINED.md

Beginner-friendly explanation of the Q5 coherence-vs-relevance work:
- the difference between "real text" and "right text"
- why a negative result can still be scientifically valuable
- how cross-validation corrected an overfitting artifact

### 7. Q6_EXPLAINED.md

Beginner-friendly explanation of the Q6 instruction-vs-context conflict work:
- when instructions and retrieved context disagree
- why context often wins
- how token ambiguity and model scale affect the result

## Suggested Reading Order

1. `INTERPRETABILITY_BEGINNER_RESEARCH_GUIDE.md`
2. `Q1_EXPLAINED.md`
3. `Q2_EXPLAINED.md`
4. `Q3_EXPLAINED.md`
5. `Q4_EXPLAINED.md`
6. `Q5_EXPLAINED.md`
7. `Q6_EXPLAINED.md`

## Source Materials

These guides synthesize material from:
- `Research-Motivation.pdf`
- `Important-Interpretability-Papers.pdf`
- `Network-Science-MI.pdf`
- `MATS-Application-Research-Summary.pdf`
- `Q1_DRAFT.md` through `Q6_DRAFT.md`
- `Q1_FINDINGS.md`, `Q2_FINDINGS.md`
- `Q1_LESSWRONG_DRAFT.md`, `Q2_LESSWRONG_DRAFT.md`, `Q3_LESSWRONG_DRAFT.md`
- experiment scripts in `experiments/`
