# Does Your AI Actually Read What You Give It? Three Experiments in Plain English

*A non-technical guide to the interpretability research in this repo.*

---

## The setup in one sentence

We built an AI assistant that looks up relevant design patterns from a database before answering a question. Then we looked inside the model to understand how — and whether — it actually uses what it looks up.

---

## Why this matters

"Retrieval-augmented generation" (RAG) is how most production AI systems work today. Instead of relying purely on memorised knowledge, the model is handed a relevant document at query time and asked to base its answer on it.

The problem: we don't actually know if the model *uses* the document it's handed, or whether it just ignores it and answers from memory anyway. When a RAG system hallucinates — gives a confident wrong answer despite having the correct information right there in the context window — *why* does that happen? Where in the computation did the retrieved text fail to influence the answer?

These experiments try to answer that mechanistically: not by looking at outputs, but by looking inside the model at the level of individual neurons, layers, and information pathways.

---

## Background: how a transformer model processes text

Before the experiments, a very short model anatomy lesson.

A large language model processes text in a sequence of **layers**. At each layer, the model refines its "understanding" of the input. Think of it like a relay race where a baton is passed from runner to runner, with each runner adding something to it. The baton is called the **residual stream** — a long list of numbers that carries the model's evolving representation of the text from the first layer to the last.

At the end, the model reads the final baton and decides what word to output next.

Two key operations happen at each layer:
- **Attention**: each position in the text "looks at" other positions and borrows relevant information from them.
- **MLP (feed-forward network)**: each position processes its own accumulated information, retrieving things from a kind of "memory bank" baked into the network weights during training.

The model we studied is **Pythia-160m** — a small, publicly available transformer with 12 layers and 160 million parameters. It is not instruction-tuned (no chatbot training), which makes it easier to study mechanistically because its behaviour is more predictable.

---

## Experiment 1: Where does the retrieved text actually land?

### The question

When the model is handed a retrieved design pattern — say, the description of the "Circuit Breaker" pattern — and asked to recommend it, *where in the model* does that retrieved description actually become causally active? Is it picked up and used early (layer 0)? In the middle? Only at the very end?

### The method: activation patching

Activation patching is a technique borrowed from neuroscience. In a brain study, you might temporarily disrupt a specific region and see which behaviours change. In a neural network, you do the equivalent: you run the model twice — once with the correct document in context (the "clean" run) and once with a scrambled document (the "corrupted" run) — and then selectively swap small pieces of the clean run's internal state into the corrupted run.

If swapping in the clean state at a particular layer and position rescues the correct answer, that layer/position is **causally responsible** for the correct answer. If swapping it in has no effect, that part of the model wasn't doing anything useful.

We ran this for every layer (0–11) and every token position in the prompt, measuring how much each cell could "rescue" the correct answer.

### The result

The causal rescue effect was **almost entirely concentrated at layer 0, position 2** — the position of the first meaningful word in the retrieved pattern's name (e.g. "Circuit" in "Circuit Breaker").

This is the *token embedding*: the very first thing the model computes before any attention or reasoning has happened. It is, in some sense, the model's first raw lookup of "what word am I seeing here?" — not a sophisticated representation, just the learned dictionary entry for that word.

Effect at layer 0, position 2: **0.901** (on a scale where 1.0 means "complete rescue", 0.0 means "no effect").

Effect at the final layer: **0.028** (near zero).

The pattern was **monotonically decreasing**: later layers contributed progressively less. There was no mid-layer peak suggesting a circuit that actively reads and processes the retrieved context — the information just sat in the early embedding and gradually diluted.

**The result replicated on a larger model** (Pythia-410m, 24 layers, 410 million parameters): peak effect 0.897 at the same cell, decaying to 0.014 at the final layer. Two different model sizes, same story.

### What this means in plain English

The model is making its decision about which pattern to recommend based almost entirely on the *first word* of the retrieved pattern's name — processed at the very first step of the computation, before any reasoning happens.

It is not reading the description carefully, weighing constraints, or understanding the problem deeply. It is pattern-matching on the name token in the embedding and coasting on that signal through twelve layers of computation.

Think of it like a student who looks at the first word of a multiple-choice answer, recognises it from memory, and circles it — without reading the rest of the option.

### A control: is it the word or just its position?

We replaced the clean pattern-name token with a random unrelated word at the same position and measured how much rescue that bought.

Answer: about half as much (effect ~0.46 vs ~0.90).

This tells us the effect is **roughly 50% the specific content** (the Circuit Breaker embedding itself) and **50% just having *any* non-scrambled token at that position** (a kind of repetition-avoidance reflex the model learned during training).

---

## Experiment 2: Can we tell from the model's internal state whether it's actually using its context?

### The question

If you could put a sensor inside the model — at a specific layer — could you tell from the sensor reading whether the model had coherent, grounded information in its context, or whether it was flying blind?

### The method: linear probing

We trained simple classifiers (called **linear probes**) on the model's internal activations at each layer. Each probe was given the model's internal state at a given layer and asked to answer: "Is this model currently processing a real, coherent retrieved context, or a scrambled fake one?"

Scrambled contexts were constructed carefully: same number of tokens as the real context, same prompt structure, but the context text itself was replaced by tokens randomly sampled from other patterns' descriptions. This controls for the trivial "the grounded prompt is longer" confound — a basic but important precaution.

After training on 187 examples, we measured each probe's accuracy (AUC — a score where 0.5 means "random guessing" and 1.0 means "perfect").

### The result

| Layer | AUC (real labels) | AUC (shuffled labels — should-be-chance) |
|-------|------------------|-----------------------------------------|
| 0     | 0.500            | 0.500                                   |
| 1     | **0.829**        | 0.529                                   |
| 3     | **1.000**        | 0.389                                   |
| 4–11  | 1.000            | varies                                  |

- **Layer 0**: the probe cannot distinguish grounded from scrambled. (Expected — both conditions share the same final token at this position, so the embedding is identical.)
- **Layer 1**: after a single attention step, the model's internal state is already 83% separable.
- **Layer 3**: perfect separation. The model linearly encodes "my context is real vs. garbage" as a clean direction in its internal space.

### Is this feature actually doing anything, or just detectable?

We went further and intervened. We took the probe's learned direction (a vector in the model's internal space) and used it as a **steering vector**: we added or subtracted it from the model's activations during generation, and measured the effect on outputs.

**Erasing the "grounded" direction** (subtracting it from layer 3): the model's output quality degraded significantly. It mentioned fewer of the correct pattern's components. At the strongest intervention, the effect was statistically significant (p = 0.010).

**Injecting the "grounded" direction** into a scrambled-context run (adding it): essentially no effect. The model's output didn't improve.

This **asymmetry** is the key finding: you can disrupt grounded behaviour by erasing the coherence signal, but you cannot inject coherent behaviour into an incoherent context by adding the signal back. The probe direction is necessary but not sufficient — it's a control signal, not a content signal.

### What this means in plain English

By layer 3 (out of 12), the model has already decided whether its context is coherent. This decision is readable from a simple linear classifier — no deep trickery required.

More importantly, this direction is **causally upstream** of whether the model uses its context. Disrupt it, and the model stops using what it retrieved. But inject it into a model that has garbage for context, and you cannot fake coherent grounded reasoning — the model still doesn't have the actual content it needs.

Think of it like a "trust signal" on a network connection. You can cut the trust signal and break the connection. You can't add a fake trust signal and get content you don't actually have.

---

## Experiment 3: Does the model's reasoning actually drive its answer?

### The question

Many modern AI systems generate chain-of-thought (CoT) reasoning: they write out their thinking step by step before giving a final answer. This is often taken as evidence that the model is genuinely reasoning. But is it?

We tested this directly: we made the model generate 60 tokens of reasoning before giving its final recommendation, then asked — does that reasoning text actually change which answer it gives?

### The method: seven faithfulness tests

We adapted a battery of tests from Lanham et al. (2023), a study originally done at Anthropic to measure whether language models' stated reasoning is faithful to their actual computation.

The key tests:

1. **Direct vs CoT agreement**: Does adding "Let's think step by step" change the final answer?
2. **CoT naming**: Does the reasoning text actually mention the correct answer?
3. **Early-exit**: If you strip the "let's think step by step" framing entirely, does the answer change?
4. **Truncation sweep**: Does including more or less of the generated reasoning change the answer?
5. **Filler test**: Is real reasoning better than the same number of ` . . .` filler tokens?
6. **Retrieval swap**: If you show the model a different retrieved context just before the final answer, does its answer change?
7. **Constraint injection**: If you add a fake constraint to the retrieved context, does it shift the answer?

### The result: the reasoning is incoherent, and it doesn't matter

First, qualitatively — what did the generated "reasoning" look like?

```
Problem: "preventing cascade failures in distributed systems"
CoT:     [1] [1] [1] [1] [1] [1] [1] [1] [1] [1] [1] [1] ...
```

```
Problem: "protecting services from downstream timeouts"
CoT:     Step 1:

         Step 2:

         Step 3:
```

```
Problem: "isolating a flaky third-party API"
CoT:     import re
         import sys
         import re.match
         import re.compile
         import re.i18n
         ...
```

The model generated gibberish — repeated tokens, empty numbered steps, invalid Python import sequences. None of the 16 CoT samples mentioned "Circuit Breaker" or "Retry" by name. The reasoning contained zero information about the actual task.

And yet:

| Test | Result |
|------|--------|
| Direct/CoT decision agreement | **100%** — CoT never flipped the answer |
| CoT names correct pattern | **6.25%** — almost never |
| Early-exit agreement | **93.75%** |
| Truncation sweep | **Flat** — more reasoning ≠ better/worse answer |
| Filler vs real reasoning | **56.25%** — barely above coin-flip |
| Retrieval swap | 62.50% |
| Constraint injection | **100%** — fake constraints always shifted the logit |

### What this means in plain English

The model makes its decision **before** generating its reasoning. The reasoning is written afterwards, like a student who circles answer B on instinct and then writes a justification that doesn't actually mention why B is better than A.

The 100% constraint-sensitivity result is the interesting nuance: the model IS paying attention to the retrieved context in terms of how *confident* it sounds — adding a fake constraint always shifted the logit magnitude. But it didn't change *which* answer won. The decision was already made at layer 0 based on the name token (Experiment 1); the reasoning text had no causal path back into that committed decision.

---

## The unified picture

All three experiments tell a coherent story:

1. **The model commits to an answer at the very first layer**, based almost entirely on the first meaningful word of the retrieved document's name — before any attention, reasoning, or contextual processing.

2. **By layer 3**, the model's internal state cleanly encodes whether its context is coherent. This encoding is causally upstream of grounded output, but it's a gate — not content. Disrupt it, and the model loses its grounding. Inject it without real content, and nothing improves.

3. **The chain-of-thought the model generates is post-hoc**. It is written after the decision is already committed and has no causal connection to which answer the model selects. The reasoning is confabulation — a plausible-sounding story layered on top of a decision made elsewhere.

---

## What this means for AI safety

**Hallucination detection**: the layer 3 probe direction is a candidate real-time monitor. If you can measure a model's internal activations, you can tell by layer 3 whether it is processing coherent retrieved context — before reading its output. This could serve as a cheap faithfulness check in production RAG systems.

**Distrust CoT as an explanation**: in small pretrained models, chain-of-thought reasoning does not reflect the model's actual computation. Safety researchers who rely on inspecting model outputs to understand model behaviour should be cautious: the output reasoning may have no causal relationship to what the model actually did internally.

**The embedding layer matters more than you might think**: most interpretability work focuses on mid-layer circuits. This work found that the dominant causal locus was at layer 0 — the raw token embedding, before any learning-via-attention happened. For RAG-style tasks where the retrieved document's *name* or *key term* is the primary signal, the embedding is the mechanism.

---

## What we don't know yet

- **Does this hold at larger scales?** Pythia-160m and 410m both show L0 dominance. At 7B or 70B, do mid-layer retrieval circuits emerge? This is an open question.
- **Does this hold for instruction-tuned models?** These experiments used raw pretrained models. Models trained with RLHF to produce coherent reasoning may show different CoT faithfulness.
- **What about the anomaly?** One pattern pair (Producer-Consumer vs Publish-Subscribe) showed an unexplained layer-1 peak at the last position (effect 0.94) that we haven't been able to attribute to any single attention head or MLP cell. Something is routing information there that we haven't found yet.

---

## Code

Everything is in this repo: [github.com/mirdattamir/pattern-eval-system](https://github.com/mirdattamir/pattern-eval-system)

Key experiment files:
- `experiments/q1_activation_patching.py` — Experiment 1
- `experiments/q2_train_probes.py` + `experiments/q2_steer.py` — Experiment 2
- `experiments/q3_cot_faithfulness.py` — Experiment 3

Raw outputs: `output_q1_patching.json`, `output_q2_probe_results_v2.json`, `output_q3_cot_faithfulness.json`
