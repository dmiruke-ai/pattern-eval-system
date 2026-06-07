# Understanding Interpretability Through Q1-Q6

This report is a consolidated, beginner-friendly explanation of the interpretability work in this repository. It is written for:
- a lay reader who wants a grounded plain-English introduction
- a new researcher who wants the full arc of the experiments in one place

It draws on:
- the project README and documentation
- the motivation and background PDFs
- the Q1-Q6 drafts and findings notes
- the experiment scripts in `experiments/`

## 1. Why This Repository Exists

At the center of this repository is a practical engineering question:

> If you give a language model relevant retrieved context, how do you know it actually used that context rather than guessing, pattern-matching, or confabulating?

That question matters because modern AI systems increasingly work in a retrieval-augmented way. They fetch documents, descriptions, policies, database entries, or reference text and then ask a model to answer using that material. On the surface, this looks like a straightforward way to make models more reliable. But if the model only appears to use the retrieved text while actually leaning on shallow cues or prior associations, then the system remains fragile.

This repository turns that broad concern into a concrete scientific program. The model is placed in a tightly controlled software-design-pattern task. It receives:
- a problem description
- a retrieved pattern description
- a prompt asking for a recommendation

Then the experiments inspect the model internally to ask where the retrieved signal enters, how it is represented, whether the model can distinguish good from bad context, whether chain-of-thought matters, and what happens when instructions and retrieval disagree.

## 2. The Background Motivation

The motivation PDFs in the repo are useful because they show that this is not only an ML curiosity project. It is also an observability, assurance, and reliability project.

`Research-Motivation.pdf` frames the work as an attempt to connect several older intellectual threads:
- symbolic AI
- neural computation
- conceptual spaces and geometry of meaning
- network science
- infrastructure reliability and trust

That matters because mechanistic interpretability becomes more than "looking inside a neural network." It becomes part of a broader question:

> How do abstractions, symbols, and reliable behavior emerge from distributed numerical computation?

`Important-Interpretability-Papers.pdf` provides the implied reading order behind the project. It points to:
- transformers
- circuits
- induction heads
- superposition
- sparse autoencoders
- causal scrubbing
- attribution patching
- representation engineering

`Network-Science-MI.pdf` supplies a compact hierarchy that is especially useful for beginners:

neurons → features → feature interactions → circuits → modules → algorithms → capabilities

That hierarchy is one of the clearest ways to understand why modern interpretability rarely stops at single neurons. The meaningful units often sit at the level of features and circuits rather than isolated cells.

`MATS-Application-Research-Summary.pdf` gives perhaps the most accessible systems-style explanation in the repo:

Activation patching is like fault injection plus known-good state replacement for neural networks.

That analogy is worth keeping in mind throughout the entire report.

## 3. Core Concepts Before the Experiments

### Transformer

A transformer is a stack of layers. Each layer has two especially important subcomputations:
- attention, which lets one token position read from others
- an MLP, which transforms the representation at a position

### Residual stream

The residual stream is the running internal representation passed through the network. It acts like a shared communication channel. Layers read from it and write back to it.

This repo uses the residual stream heavily because if you want to know where a concept or signal becomes available in the computation, it is one of the first places to look.

### Tokenization

Words are not processed whole. They are broken into tokens or sub-tokens. That can shape the mechanism far more than a beginner might expect.

Example:
- `Circuit` is a distinctive token
- `Producer` begins with ` Pro`, which is shared by many words

That seemingly small detail becomes central in Q4 and Q6.

### Activation patching

You run the model twice:
- clean run with correct context
- corrupted run with wrong context

Then you replace one internal activation in the corrupted run with the corresponding activation from the clean run and ask:

> Did that single substitution help restore the correct behavior?

If yes, that activation mattered causally.

### Probing

A probe asks whether some concept is linearly readable from a layer's activations.

This is valuable, but a probe alone is not enough. A readable feature may still be causally idle.

### Steering

If a probe finds a direction in activation space, you can add or subtract that direction during inference and see whether the model's behavior changes.

That helps separate:
- readable features
- causally useful features

### Faithfulness

Faithfulness asks whether the model's explanation reflects the real computation that produced its answer.

This becomes the focus of Q3.

## 4. Why the Design-Pattern Task Is Useful

This repository does not study an arbitrary benchmark. It uses a design-pattern retrieval setting for good reasons.

It is:
- structured enough to make careful clean/corrupted prompt pairs
- semantic enough to test retrieval grounding
- small enough to analyze repeatedly
- rich enough to create confusion cases, near neighbors, and retrieval conflicts

That makes it a good interpretability testbed. It is simple enough to study, but not so trivial that every answer reduces to syntax.

## 5. The Full Experimental Arc

The repo's six main research questions form a progression:

1. Q1: Where does retrieved context first matter?
2. Q2: Can we read groundedness from a single layer?
3. Q3: Does chain-of-thought drive the answer?
4. Q4: Why does one pattern pair violate the Q1 rule?
5. Q5: Is there a representation of relevance, not just coherence?
6. Q6: When instruction and context fight, which signal wins?

The important thing is that these are not isolated essays. Each question builds on the previous ones.

## 6. Q1: Where Retrieved Context First Enters

Q1 uses activation patching to ask where the retrieved context becomes causally important for the model's final recommendation.

### What was run

The Q1 work includes:
- a full layer-position activation patching sweep
- a control to separate content-specific from position-specific effects
- a head-decomposition follow-up
- an MLP-out follow-up
- a scale-up comparison on a larger Pythia model

### Main result

The dominant causal location is:
- layer 0
- position 2

That is the pattern-name token embedding.

In plain English:

> The earliest distinctive token in the retrieved pattern name carries most of the recoverable answer signal.

This is a striking result because many people would expect a richer mid-layer retrieval circuit.

### The correction that mattered

The result was too easy to overstate. A control experiment showed that the dominant effect at layer 0 / position 2 was roughly split between:
- content-specific signal
- position-specific prompt effect

That made the interpretation more honest and more scientifically valuable.

Better summary:

> The strongest causal locus is still extremely early, but not all of that effect is semantic content. Some of it comes from prompt-position structure and continuation bias.

### Why Q1 matters

Q1 changes the default mental model of retrieval grounding in this task. It suggests the model often leans on an early token-level shortcut rather than a deep mid-layer reasoning circuit.

## 7. Q2: Reading Groundedness From the Residual Stream

Q2 asks whether one can detect groundedness from internal activations using linear probes.

### What was run

The Q2 work includes:
- dataset construction
- activation collection
- per-layer probing
- a corrected length-matched rerun
- steering-based causal validation
- follow-ups on coherent-but-irrelevant retrieval and related representation questions

### The false start

The first probe result looked extremely strong.
It was also confounded by prompt length.

This is one of the best educational examples in the repo. The original result was not protected because it was exciting. It was attacked because it might be wrong.

### Corrected result

After switching to a length-matched garbled control:
- layer 0 is at chance
- layer 1 already shows separation
- layer 3 cleanly separates coherent context from nonsense

### Causal test

Steering then showed:
- erasing the learned direction harms grounded behavior
- injecting it into garbage does not create grounded behavior

That asymmetry matters.

### Best interpretation

The Q2 feature is not a full "correct answer" feature.
It behaves more like:
- a coherence gate
- a control state
- a prerequisite for grounded behavior

It is necessary but not sufficient.

That distinction becomes crucial in Q5.

## 8. Q3: Chain-of-Thought and Faithfulness

Q3 asks whether generated reasoning text actually drives the answer.

### What was run

The Q3 faithfulness battery includes:
- direct-answer vs CoT-answer comparison
- CoT inspection
- truncation and early-exit tests
- filler substitution
- retrieval swap
- constraint injection

### Main result

The categorical decision remains highly stable across these CoT manipulations.

Meanwhile, the CoT text in pythia-160m is often poor or bizarre:
- repeated tokens
- empty numbered steps
- malformed code-like text

Yet the answer usually does not change.

### Interpretation

The model behaves as though:
- the answer is committed early
- explanation-like text is generated afterward

That does not mean context no longer matters. It does mean that the visible reasoning text is not doing the main causal work in this setup.

### Why Q3 matters

Q3 turns a vague concern about "unfaithful explanations" into a mechanistically grounded claim connected to Q1 and Q2.

## 9. Q4: The Tokenization Anomaly

Q4 investigates the main exception to the Q1 rule.

### What was run

The Q4 work:
- revisits the anomalous pair from Q1
- compares tokenization patterns
- measures attention to the key early token position
- uses path-patching style analysis to inspect routing
- checks whether the same story appears at larger scale

### Main result

The anomaly appears to be driven by tokenization ambiguity.

`Producer` begins with ` Pro`, a weak and shared prefix token.
`Circuit` is more distinctive.

When the early token is ambiguous, the model cannot rely on the same clean shallow route.

### Why this matters

Q4 is important because it shows that tokenization is not a preprocessing footnote. It can be a mechanistic variable.

That matters for:
- retrieval titles
- pattern names
- prompt construction
- interpretability conclusions

## 10. Q5: Coherence vs Relevance

Q5 asks a harder question than Q2.

Q2 asked whether the model can distinguish coherent context from garbage.
Q5 asks whether it can linearly distinguish:
- correct coherent context
- coherent but wrong context

### What was run

Q5 builds a three-condition dataset and trains:
- AB coherence probes
- AC relevance probes

with 5-fold cross-validation.

### Main result

Coherence remains highly detectable.
Relevance does not appear as a clean linear feature in the tested residual-stream slice.

That is the headline negative result.

### Why this matters

Real retrieval failures are often not nonsense failures. They are plausible-but-wrong-document failures.

Q5 shows that:
- the model can strongly represent "real text vs noise"
- it does not cleanly expose "right text vs wrong text" in the same simple way

### Methodological importance

Q5 also demonstrates why cross-validation matters. An earlier smaller run seemed to show a relevance feature. The larger cross-validated run removed it.

That makes Q5 one of the best examples in the repo of careful negative-result work.

## 11. Q6: Instruction vs Context Conflict

Q6 asks what happens when two prompt signals disagree:
- the instruction says one pattern
- the retrieved context supports another

### What was run

Q6 combines:
- deliberate instruction/context conflicts
- multiple instruction strengths
- near-neighbor and cross-domain pairs
- behavioral winner tracking
- activation-patching-based conflict localization

### Main result

Context wins more often than instruction overall.

Stronger instruction tends to shift the layer where conflict resolves more than it shifts the final winner.

### Additional pattern

Cross-domain pairs are easier.
Near-neighbor pairs are harder.

This reconnects to Q4:
- token ambiguity and representational closeness affect conflict outcomes

### Why this matters

Q6 does not fully solve prompt injection. But it gives a mechanistic lens on one simplified version of instruction-context conflict.

It suggests that:
- conflict is resolved early
- the winner depends on the representational quality of the competing signals
- stronger language alone is not a guaranteed override mechanism

## 12. The Most Important Lessons Across the Whole Repo

### Lesson 1: controls rescue interpretation

Q1 needed a position control.
Q2 needed a length-matched rerun.
Q5 needed cross-validation.

This is a repo where the strongest results often became better by becoming narrower.

### Lesson 2: readability is not causality

Probes can tell you what is accessible.
Steering and patching tell you what matters.

Beginners often stop at detection. This repo repeatedly pushes toward causal validation.

### Lesson 3: tokenization is part of the mechanism

Tokenization can shape:
- what signal is available early
- how ambiguity enters
- whether a shallow route works or fails

That makes it mechanistically significant, not merely preprocessing.

### Lesson 4: "using context" is not one thing

The experiments separate at least four notions:
- answer changed when context changed
- model can detect real text vs garbage
- model encoded task relevance
- explanation text faithfully reflects the computation

Those are different questions, and the answers are not the same.

## 13. How a Beginner Should Read the Project

Suggested order:

1. [README.md](/home/damir/PORTFOLIOS/pattern-eval-system/README.md)
2. [INTERPRETABILITY_FOR_LAYMEN.md](/home/damir/PORTFOLIOS/pattern-eval-system/INTERPRETABILITY_FOR_LAYMEN.md)
3. [docs/beginner_guides/INTERPRETABILITY_BEGINNER_RESEARCH_GUIDE.md](/home/damir/PORTFOLIOS/pattern-eval-system/docs/beginner_guides/INTERPRETABILITY_BEGINNER_RESEARCH_GUIDE.md)
4. The per-question explainers in `docs/beginner_guides/`
5. The original research drafts: [Q1_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q1_DRAFT.md) through [Q6_DRAFT.md](/home/damir/PORTFOLIOS/pattern-eval-system/Q6_DRAFT.md)
6. The experiment scripts in `experiments/`

## 14. Final Summary

The deepest contribution of this repository is not a single number or a single heatmap.

It is the experimental separation of several questions that are often collapsed into one:
- Did retrieval affect the output?
- Where did the effect first become causal?
- Can the model tell coherence from nonsense?
- Can it tell relevance from mere plausibility?
- Does written reasoning explain the real computation?
- What happens when instruction and context conflict?

The answer across Q1-Q6 is that these are distinct layers of the problem.

That is exactly why mechanistic interpretability is valuable. It forces us to stop treating "the model used context" as a single vague claim and replace it with a set of sharper, testable statements about internal computation.

