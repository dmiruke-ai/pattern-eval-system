# Interpretability for a Layman and a New Researcher

This guide is for two readers at once:
- a layman who wants to understand what mechanistic interpretability is and why it matters
- a new researcher who wants enough structure to read the repo's Q1-Q6 experiments without getting lost

It is a derived guide based on the repo's research drafts, findings notes, and background PDFs.

## 1. The Big Picture

The central question in this repository is simple:

> When a language model is given retrieved context, does it actually use that context, and if it does, how can we see that inside the model?

That question matters because many practical AI systems are retrieval-augmented. They fetch documents, policies, manuals, or database snippets and pass them to the model before the model answers. If the model ignores the retrieved text, then the system may look grounded on the surface while still behaving like a guesser underneath.

This repository studies that issue using a concrete testbed: software design patterns. The model is given a problem, shown a retrieved pattern description, and asked to recommend the right pattern. Then the experiments inspect the model's internal states to see where the retrieved information enters, how it is represented, whether the model can tell good context from bad context, whether chain-of-thought actually matters, and what happens when instruction and context conflict.

## 2. Why This Topic Matters

The motivation running through the repo is not just "LLMs are interesting." It is closer to an engineering safety question:

- Can we trust models used inside real systems?
- Can we observe what they are doing internally?
- Can we distinguish a grounded answer from a hallucinated one before the answer is produced?
- Can we build interpretability tooling for models the way we build observability tooling for distributed systems?

The background PDFs make that motivation explicit.

`Research-Motivation.pdf` frames mechanistic interpretability as a bridge between:
- symbolic AI
- neural computation
- geometry of meaning
- reliability and governance concerns from infrastructure engineering

`Important-Interpretability-Papers.pdf` gives the reading ladder:
- transformers
- circuits
- superposition
- sparse autoencoders
- causal validation
- representation engineering

`Network-Science-MI.pdf` adds a useful mental model:
- neurons are not the right unit
- features are more useful than neurons
- circuits are more useful than isolated activations
- capabilities emerge from structured interactions, not single scalar values

`MATS-Application-Research-Summary.pdf` gives one of the best beginner intuitions in the repo:

Activation patching is like fault injection plus known-good state replacement for neural networks.

That analogy is excellent for anyone with systems experience.

## 3. What Mechanistic Interpretability Is

Mechanistic interpretability tries to answer:

> What computation inside the network caused this behavior?

This is more specific than ordinary explainability.

Useful distinction:
- Behavioral analysis asks what the model did.
- Mechanistic analysis asks how the model did it internally.

Examples:
- Behavioral: "The model recommended Circuit Breaker."
- Mechanistic: "The recommendation was largely driven by the embedding of the token `Circuit` at layer 0, position 2."

That second kind of statement is what this repository is after.

## 4. Core Concepts You Need Before Reading Q1-Q6

### Transformer

A transformer processes tokens through a stack of layers. Each layer contains:
- attention, which lets positions read from other positions
- an MLP, which transforms the representation at each position

### Residual stream

The residual stream is the model's running internal state. Every layer reads from it and writes back into it.

Practical beginner intuition:
- If you want to know where information "lives" at a certain point in processing, the residual stream is one of the first places to look.

### Tokenization

Words are broken into tokens or sub-tokens. This matters much more than beginners usually expect.

Example from this repo:
- `Circuit` is a clean, distinctive token.
- `Producer` begins with ` Pro`, which is shared by many other words.

That difference turns out to matter mechanistically.

### Activation patching

Run the model twice:
- clean run: correct context
- corrupted run: wrong context

Then copy one internal activation from the clean run into the corrupted run and ask:

> Did that single repaired state move the model back toward the correct answer?

If yes, that activation mattered causally.

### Linear probe

A linear probe is a simple classifier trained on internal activations. It asks whether a concept is readable from a layer.

Important caveat:
- Readable does not automatically mean causal.

That is why Q2 follows probing with steering.

### Steering vector

If a probe finds a useful direction in activation space, you can add or subtract that direction during inference and see whether the model changes behavior.

That helps answer:
- Is this feature merely detectable?
- Or is it actually involved in producing the behavior?

### Faithfulness

Faithfulness asks whether a model's explanation reflects the real computation that produced its answer.

Chain-of-thought can look persuasive while still being post-hoc or causally irrelevant.

## 5. What This Repo Is Actually Built Around

The repo is not a generic interpretability sandbox. It has a concrete research setup.

### Task

The model is given:
- a retrieved design pattern description
- a software design problem
- a recommendation slot

Then the model is evaluated on whether it selects the right pattern.

### Why design patterns?

This is a useful middle ground:
- structured enough to build careful prompt pairs
- semantic enough to study retrieval grounding
- rich enough to create near-neighbor confusion and ambiguity

### Main code areas

- `experiments/` contains the research scripts for Q1-Q6
- `interpretability/` contains reusable tooling and analysis components
- `patterns/`, `retrieval/`, `evaluation/`, and `api/` define the testbed
- `dashboard/` provides visualization surfaces for results

### Main research question

The experiments build a progression:

1. Where does retrieved context first matter?
2. Can we read "groundedness" from a single layer?
3. Does generated reasoning actually drive the answer?
4. Why does one pattern pair violate the rule from Q1?
5. Is there a representation of relevance, not just coherence?
6. When instruction and context disagree, which signal wins?

## 6. The Q1-Q6 Story in One Pass

### Q1

Question:
- Where does retrieved context enter the model?

Headline:
- The dominant causal locus is layer 0, position 2, the pattern-name token embedding.

Why this is surprising:
- Many people expect a richer mid-layer retrieval circuit.
- Instead, the earliest token embedding carries most of the recoverable signal.

Important refinement:
- About half of the effect is content-specific.
- About half is position-specific.

Meaning:
- The model is not purely "understanding the pattern."
- Part of the effect comes from how the token sits in the prompt structure.

### Q2

Question:
- Can we tell from a layer whether the model has usable context?

Headline:
- Yes for coherence, not cleanly for relevance.
- After fixing a length confound, layer 3 contains a strong coherence signal.

Important causal result:
- Erasing that direction hurts grounded output.
- Injecting it into garbage does not create grounded output.

Meaning:
- The feature is necessary but not sufficient.
- It acts more like a gate or control signal than a content payload.

### Q3

Question:
- Does chain-of-thought drive the answer?

Headline:
- Not here.
- The model's CoT is mostly gibberish and changing it does not change the categorical decision.

Meaning:
- The decision appears to be committed before the model writes its explanation.
- The explanation is largely post-hoc.

### Q4

Question:
- Why does one pair break the Q1 rule?

Headline:
- Tokenization ambiguity.

Meaning:
- If the pattern-name token is weak or ambiguous at the embedding layer, the model cannot rely on the same easy mechanism.
- It falls back to a more distributed routing pattern.

### Q5

Question:
- Is there a linear feature for relevance, not just coherence?

Headline:
- Not in the tested representation slice.

Meaning:
- The model can separate real text from garbage.
- It does not expose a clean linear direction for "this retrieved text is the correct one for this problem."

This is a negative result, but a valuable one.

### Q6

Question:
- If instruction and retrieved context disagree, who wins?

Headline:
- Context usually wins overall.
- Stronger instruction changes the resolution layer more than the win rate.

Meaning:
- Conflict resolution happens early, around layer 2.
- Token ambiguity and pair type strongly affect the outcome.

## 7. What a Layman Should Take Away

If you want the shortest non-technical interpretation of the whole project, it is this:

1. Small language models can look like they are using retrieved documents while actually relying heavily on shallow token cues.
2. The model can tell the difference between real text and nonsense very well.
3. That does not mean it can tell whether the real text is the right text for the problem.
4. The model's written reasoning can be much less trustworthy than its final answer makes it seem.
5. Seemingly tiny preprocessing details, like how a word tokenizes, can change the internal mechanism.

## 8. What a New Researcher Should Take Away

The biggest methodological lessons in this repo are not just the findings. They are the corrections.

### Lesson 1: controls matter

Q1 looked cleaner before the position control.
Q2 looked stronger before the length-matched rerun.
Q5 had an apparent relevance feature before cross-validation removed it.

That is good science:
- find an exciting result
- attack your own interpretation
- keep the result only if it survives

### Lesson 2: readable is not the same as causal

Probes tell you what is linearly accessible.
Steering or patching tells you whether it matters causally.

You usually want both.

### Lesson 3: tokenization is part of the mechanism

Do not treat tokenization as preprocessing trivia.
In a transformer, tokenization can determine what information is available early and how ambiguity enters the system.

### Lesson 4: negative results are useful when sharply framed

Q5 does not say "the model has no relevance understanding whatsoever."
It says:

> No linear relevance feature was readable from the tested residual-stream slice under the tested setup.

That is precise, useful, and honest.

## 9. How to Read the Repo as a Beginner

Suggested sequence:

1. Read [README.md](/home/damir/PORTFOLIOS/pattern-eval-system/README.md) for the high-level project map.
2. Read [INTERPRETABILITY_FOR_LAYMEN.md](/home/damir/PORTFOLIOS/pattern-eval-system/INTERPRETABILITY_FOR_LAYMEN.md) for the short plain-English summary.
3. Read this guide.
4. Read the Q explainers in this folder.
5. Read the original drafts:
   [Q1_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_DRAFT.md),
   [Q2_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q2_DRAFT.md),
   [Q3_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q3_DRAFT.md),
   [Q4_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q4_DRAFT.md),
   [Q5_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q5_DRAFT.md),
   [Q6_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q6_DRAFT.md)
6. Then inspect the corresponding experiment scripts in `experiments/`.

## 10. Recommended Reading Ladder Outside This Repo

Based on the repo's PDF background list, a strong beginner-to-researcher reading order is:

1. *Attention Is All You Need*
2. *A Mathematical Framework for Transformer Circuits*
3. *Interpretability in the Wild: A Circuit for Indirect Object Identification*
4. *Toy Models of Superposition*
5. *Towards Monosemanticity*
6. *Scaling Monosemanticity*
7. *In-Context Learning and Induction Heads*
8. *Causal Scrubbing*
9. *Attribution Patching*
10. *Representation Engineering*

If your interests lean philosophical or geometric, also read:
- Gärdenfors on conceptual spaces
- geometric deep learning work
- papers on representation geometry and truthfulness

## 11. The Most Important Scientific Theme in This Repo

The deepest theme across Q1-Q6 is that "using context" is not one thing.

It can mean at least four different things:
- the answer changed when context changed
- the model can distinguish real text from garbage
- the model encoded a representation of task relevance
- the model's explanation text faithfully reflected the computation

This repository shows those are different questions with different answers.

That is exactly why mechanistic interpretability matters.

