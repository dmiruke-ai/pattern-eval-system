# Mechanistic Interpretability: A Layman's Complete Guide

**Reading level:** No math required. If you can understand a recipe, you can follow this.
**Scope:** Core concepts → neural net internals → techniques → this project's findings → new arXiv papers
**Version:** 1.0 — May 2026

---

## Table of Contents

1. [The Big Question: What Is Interpretability?](#1-the-big-question)
2. [The Machine We're Looking Inside: How a Transformer Works](#2-the-transformer)
3. [The Residual Stream: The Model's Internal Notebook](#3-the-residual-stream)
4. [Core Hypotheses: What We Believe About Neural Nets](#4-core-hypotheses)
5. [Key Parameters Explained](#5-key-parameters)
6. [Interpretability Techniques — The Toolbox](#6-techniques)
7. [This Project's Findings: Q1, Q2, Q3](#7-this-projects-findings)
8. [New arXiv Paper Concepts](#8-arxiv-paper-concepts)
9. [How It All Connects: The Big Picture](#9-how-it-all-connects)
10. [Glossary](#10-glossary)

---

## 1. The Big Question

### What Is Interpretability?

Imagine you hire a contractor to fix your plumbing. They come in, work for an hour, and tell you "it's fixed." The water flows. But you have no idea *what* they did, *why* they did it, or whether it will hold.

An AI language model is that contractor — but at massive scale. It reads your question, produces an answer, and you have no idea what happened inside. Did it *reason* about the answer? Did it *look up* a fact? Did it just pattern-match to something it memorised? Was it *actually* reading your context, or ignoring it?

**Interpretability research** opens up the machine and traces exactly which gears turned to produce the output.

```
┌─────────────────────────────────────────────────────────────┐
│                    THE INTERPRETABILITY QUESTION             │
│                                                             │
│   "Should I use Circuit Breaker or Retry?"                  │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                       │
│   │  Language Model │  ◄── BLACK BOX (before interpretability)
│   └─────────────────┘                                       │
│            │                                                │
│            ▼                                                │
│   "Use Circuit Breaker."                                    │
│                                                             │
│   ┌──────────────────────────────────────────────────────┐  │
│   │ Interpretability asks:                               │  │
│   │   WHERE did it decide? (which layer, which position) │  │
│   │   HOW did it decide? (which mechanism)               │  │
│   │   WHY does context help (or fail to help)?           │  │
│   └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### Three Goals, One Field

| Goal | Question | Example |
|------|----------|---------|
| **Transparency** | What is happening inside? | "Layer 3 is doing something important" |
| **Explainability** | Why did it give *this* output? | "The word 'Circuit' in the prompt drove the answer" |
| **Mechanistic understanding** | What is the exact algorithm? | "Token embedding at position 2, before any computation, contains the answer" |

Modern interpretability — especially **mechanistic interpretability** — aims at the hardest goal: reverse-engineering the model like source code.

---

## 2. The Transformer: The Machine We're Looking Inside

### What Is a Transformer?

A transformer is the architecture behind all modern language models (GPT, Claude, Llama, etc.). Think of it as an **assembly line** where the raw input (your words) goes through many processing stations, each one refining and enriching the information, until the final station produces a probability distribution over "what word should come next."

```
INPUT TEXT: "Pattern: Circuit Breaker. Problem: service outages. Recommendation:"
                │
                ▼
     ┌──────────────────────┐
     │  STEP 0: TOKENISE    │  Split text into tokens (subword pieces)
     └──────────────────────┘
                │
                ▼
     ┌──────────────────────┐
     │  STEP 1: EMBED       │  Convert each token to a vector (list of numbers)
     └──────────────────────┘
                │
                ▼
     ┌──────────────────────┐
     │  LAYER 0             │  First transformer block
     │  ┌────────────────┐  │
     │  │ Attention Head │  │  "Look around at other tokens"
     │  └────────────────┘  │
     │  ┌────────────────┐  │
     │  │   MLP Layer    │  │  "Process what we saw"
     │  └────────────────┘  │
     └──────────────────────┘
                │
               ...
                │
     ┌──────────────────────┐
     │  LAYER 11            │  Last transformer block (pythia-160m has 12 layers)
     └──────────────────────┘
                │
                ▼
     ┌──────────────────────┐
     │  UNEMBED             │  Convert final vector → word probabilities
     └──────────────────────┘
                │
                ▼
OUTPUT: " Circuit"  (84% probability)  ←── The model's answer
```

### Tokens and Positions

Before any processing, the input text is broken into **tokens** — roughly, word pieces.

```
Text:    "Pattern: Circuit Breaker. Problem: outages. Recommendation:"
Tokens:   [0]  [1]  [2]     [3]      [4]   [5]  [6]    [7]      [8]
         "Pat" "tern" ":" " Circuit" "Brea" "ker" "." "Problem" ":"
```

Each token is at a **position** (P0, P1, P2...). The pattern name token is typically at **position 2** (P2) — directly after "Pattern:" — and this turns out to be the most important position in our research.

### What's Inside One Layer?

Every transformer layer has two components working in sequence:

```
┌─────────────────────────────────────────────────────────────┐
│                    ONE TRANSFORMER LAYER                     │
│                                                             │
│   Input (residual stream from previous layer)               │
│       │                                                     │
│       ▼                                                     │
│   ┌───────────────────────────────────┐                     │
│   │        ATTENTION MECHANISM        │                     │
│   │                                   │                     │
│   │  "Which other tokens should I     │                     │
│   │   pay attention to right now?"    │                     │
│   │                                   │                     │
│   │  12 attention HEADS each look     │                     │
│   │  at the sequence independently    │                     │
│   └───────────────────────────────────┘                     │
│       │                                                     │
│       │  (adds its output to the stream)                    │
│       ▼                                                     │
│   ┌───────────────────────────────────┐                     │
│   │          MLP (Feed-Forward)       │                     │
│   │                                   │                     │
│   │  "Process the combined info       │                     │
│   │   through a two-layer network"    │                     │
│   │                                   │                     │
│   │  Acts as a key-value memory:      │                     │
│   │  "if concept X, then add Y"       │                     │
│   └───────────────────────────────────┘                     │
│       │                                                     │
│       ▼                                                     │
│   Output (residual stream for next layer)                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. The Residual Stream: The Model's Internal Notebook

### What Is the Residual Stream?

This is one of the most important concepts in interpretability. Imagine a **shared whiteboard** that every component reads from and writes to. Nothing is overwritten — every component *adds* its contribution on top.

```
┌─────────────────────────────────────────────────────────────────┐
│                    THE RESIDUAL STREAM                           │
│                  (for ONE token position)                        │
│                                                                 │
│  Start: Token Embedding (the word's "meaning" before anything)  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  [0.2, -0.8, 1.4, 0.0, 0.9, ... 768 numbers total]      │   │
│  └──────────────────────────────────────────────────────────┘   │
│       │                                                         │
│       │ + Layer 0 Attention adds its contribution              │
│       ▼                                                         │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  [0.3, -0.6, 1.5, 0.2, 1.1, ... 768 numbers]            │   │
│  └──────────────────────────────────────────────────────────┘   │
│       │                                                         │
│       │ + Layer 0 MLP adds its contribution                    │
│       ▼                                                         │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  [0.5, -0.4, 1.8, 0.4, 1.3, ... 768 numbers]            │   │
│  └──────────────────────────────────────────────────────────┘   │
│       │                                                         │
│      ... (this continues for all 12 layers) ...                 │
│       │                                                         │
│       ▼                                                         │
│  Final residual stream → unembedded → word probabilities        │
└─────────────────────────────────────────────────────────────────┘
```

**Key insight:** Because everything is *added*, you can ask: "If I replace the residual stream at Layer 5, Position 3 with a different value — what happens to the output?" That's **activation patching** (covered later).

### Hook Points

Interpretability researchers attach "hooks" at specific places in the stream:

```
TOKEN POSITION 2 ("Circuit") — TOP VIEW:

  resid_pre[L0]  ──►  Attention[L0]  ──►  resid_mid[L0]  ──►  MLP[L0]  ──►  resid_post[L0]
       ↑                                        ↑                               ↑
   "What was                              "After attention                  "After MLP
    here before                            but before MLP"                   processed"
    any computation"
    
  resid_pre[L1]  ──►  Attention[L1]  ──►  resid_mid[L1]  ──►  MLP[L1]  ──►  resid_post[L1]
  
  ... (repeats for all 12 layers)
```

| Hook Point | What It Captures | Also Called |
|------------|-----------------|-------------|
| `resid_pre[L]` | Stream *before* layer L does anything | Input to layer L |
| `attn_out[L]` | What attention added this layer | Attention contribution |
| `mlp_out[L]` | What MLP added this layer | MLP contribution |
| `resid_post[L]` | Stream *after* full layer L | Output of layer L |

---

## 4. Core Hypotheses

These are the foundational *beliefs* that guide interpretability research. They are well-supported but not proven.

### 4.1 The Linear Representation Hypothesis

**Plain English:** Concepts are represented as *directions* in the model's number space.

```
┌─────────────────────────────────────────────────────────────┐
│            THE LINEAR REPRESENTATION IDEA                    │
│                                                             │
│  Think of the model's internal space as a giant 3D room     │
│  (except it's actually 768D, but let's use 3D to visualise) │
│                                                             │
│              ▲  Z (height)                                  │
│              │                                              │
│   "MEDICAL"  │         ● "doctor"                           │
│   direction ─┼──────────────────────────►  X               │
│              │   ● "patient"                                │
│  "PLURAL"    │  ↗  ● "nurses"                               │
│  direction ─ │                                              │
│              │                                              │
│  ─────────────────────────────────                          │
│                                                             │
│  CLASSIC EXAMPLE (word2vec):                                │
│    "king" - "man" + "woman" ≈ "queen"                       │
│                                                             │
│  This only works if "gender" and "royalty" are              │
│  LINEAR DIRECTIONS in the space.                            │
│                                                             │
│  FOR THIS PROJECT:                                          │
│    "context coherence" is a linear direction at Layer 3.    │
│    We can add or subtract it to change model behaviour.     │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 The Superposition Hypothesis

**Plain English:** The model stores *more concepts than it has neurons* by overlapping them — like squeezing 1000 people into a room designed for 100 by having them stand at angles to each other.

```
┌─────────────────────────────────────────────────────────────┐
│                    SUPERPOSITION                             │
│                                                             │
│  SIMPLE CASE (no superposition):                            │
│  Neuron 1 = "is French"                                     │
│  Neuron 2 = "is past tense"                                 │
│  Neuron 3 = "is a proper noun"                              │
│  768 neurons → 768 concepts                                 │
│                                                             │
│  SUPERPOSITION:                                             │
│  Direction A = "is French"        (uses neurons 1,2,3...)   │
│  Direction B = "is past tense"    (uses neurons 1,3,5...)   │
│  Direction C = "is a proper noun" (uses neurons 2,4,6...)   │
│  768 neurons → potentially THOUSANDS of concepts            │
│                                                             │
│  Why does this work?                                        │
│  Most concepts are SPARSE — they don't appear together.     │
│  "French" and "past tense" rarely co-occur, so the          │
│  interference when they DO co-occur is tolerable.           │
│                                                             │
│  THE PROBLEM for interpretability:                          │
│  You can't read off concepts from individual neurons.       │
│  You need Sparse Autoencoders (SAEs) to untangle them.      │
└─────────────────────────────────────────────────────────────┘
```

### 4.3 The Circuit Hypothesis

**Plain English:** The model's capabilities are implemented by small sub-networks ("circuits") of specific attention heads and MLP neurons working together — like specific departments in a company handling specific tasks.

```
┌─────────────────────────────────────────────────────────────┐
│               THE CIRCUIT HYPOTHESIS                         │
│                                                             │
│  FULL MODEL (24 layers, 16 heads per layer = 384 heads):    │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■   Layer 0         │   │
│  │  ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■   Layer 1         │   │
│  │  ...                                                  │   │
│  │  ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■   Layer 23        │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  CIRCUIT FOR "INDIRECT OBJECT" TASK (who gave what to who): │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  □ □ □ □ □ □ □ ■ □ □ □ □ □ □ □ □   Layer 0         │   │
│  │  □ □ □ ■ □ □ □ □ □ □ □ ■ □ □ □ □   Layer 1         │   │
│  │  ...                                                  │   │
│  │  □ □ ■ □ □ □ □ □ □ □ □ □ □ □ ■ □   Layer 9         │   │
│  └──────────────────────────────────────────────────────┘   │
│  ■ = circuit member   □ = not involved                      │
│                                                             │
│  FOR THIS PROJECT:                                          │
│  We found NO circuit — just ONE node: L0/P2 embedding.     │
│  At pythia-160m scale, the "circuit" is a single lookup.   │
└─────────────────────────────────────────────────────────────┘
```

### 4.4 The Residual Stream as Communication Bus

**Plain English:** Every attention head and MLP "broadcasts" its output onto a shared channel. Downstream components can tune in to receive those broadcasts by computing the right dot products.

```
┌─────────────────────────────────────────────────────────────┐
│            RESIDUAL STREAM AS COMMUNICATION BUS              │
│                                                             │
│  TOKEN POSITION: Last token (where answer is generated)     │
│                                                             │
│  L0 Attn ──writes──► ─────────────────────────────────     │
│  L0 MLP  ──writes──► ────────────── ───── ─── ────────     │
│  L1 Attn ──writes──► ─────── ──── ─ ─── ─────────────     │
│  L1 MLP  ──writes──► ────── ── ─── ────── ─── ────────     │
│  ...                  (residual stream accumulates)         │
│  L11 MLP ──writes──► ────────────────────────────────      │
│                                    │                        │
│                                    ▼                        │
│                           Unembedding matrix                │
│                                    │                        │
│                                    ▼                        │
│                         "Circuit" = 84% probability         │
│                                                             │
│  KEY INSIGHT:                                               │
│  L2's attention head can "read" what L0's MLP wrote        │
│  by looking at the right directions in the stream.         │
│  Information flows FORWARD through layers this way.        │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. Key Parameters Explained

### Layer (L0, L1, ..., L11)

Pythia-160m has **12 layers** (L0 through L11). Think of them as assembly line stations.

```
LAYER DEPTH GUIDE (pythia-160m):

  L0  ── EARLIEST ── Token embeddings + first attention
  L1  │             "What are the basic features here?"
  L2  │
  L3  │─── EARLY ── Pattern integration, feature binding
  L4  │             "What concept does this represent?"
  L5  │
  L6  │─── MIDDLE ── Context integration
  L7  │              "How does context relate to content?"
  L8  │
  L9  │─── LATE ─── Higher-level reasoning
  L10 │              "What answer is called for?"
  L11 ── LATEST ─── Output assembly
                    "What word should come next?"

  THIS PROJECT'S FINDING:
  The important layer is L0 — the very first one.
  There is no "reasoning" happening at mid-layers
  for this task. The answer is already determined
  at the token embedding level.
```

### Position (P0, P1, P2, ..., P_last)

Each **token** occupies a **position** in the sequence. The position where the causal effect is strongest tells us *where in the prompt* the information lives.

```
PROMPT POSITIONS MAPPED:

  "Pattern: Circuit Breaker. Problem: service outages. Recommendation:"
   [P0]  [P1] [P2]    [P3]  [P4]   [P5]   [P6]      [P7] [P8=last]

  P0 = "Pattern"      ← Context marker
  P1 = ":"            ← Punctuation
  P2 = " Circuit"     ← THE MOST IMPORTANT POSITION (our finding!)
  P3 = " Breaker"     ← Part of pattern name
  ...
  P_last = ":"        ← Where the model generates the answer FROM

  WHY P2?
  The model reads the first token of the pattern name (P2)
  and that embedding alone contains enough information to
  drive the recommendation. It doesn't need to process
  the whole description — just see the first word.
```

### Logit Difference

The model outputs a number for every word in its vocabulary (50,000+ words). These numbers are called **logits**. Higher logit = more likely the model will say that word.

```
LOGIT DIFFERENCE EXAMPLE:

  After seeing "Pattern: Circuit Breaker...":
  Logit(" Circuit") = +8.4    ← Model strongly predicts Circuit
  Logit(" Retry")   = +4.9    ← Model also considers Retry
  
  LOGIT DIFFERENCE = 8.4 - 4.9 = +3.5
  (positive = model prefers Circuit, negative = prefers Retry)

  After seeing "Pattern: Retry with Backoff..." (corrupted):
  Logit(" Circuit") = +4.2
  Logit(" Retry")   = +8.1
  
  LOGIT DIFFERENCE = 4.2 - 8.1 = -3.9
  (negative = model now prefers Retry)

  THE PATCHING EFFECT measures:
  "How much of the +3.5 → -3.9 change can I restore
   by patching ONE (layer, position) cell?"
```

### Normalised Patching Effect (0 to 1)

```
PATCHING EFFECT FORMULA:

                  patched_LD - corrupted_LD
  effect =   ─────────────────────────────────
                   clean_LD - corrupted_LD

  WHERE:
    clean_LD     = logit diff with CORRECT context  (e.g., +3.5)
    corrupted_LD = logit diff with WRONG context    (e.g., -3.9)
    patched_LD   = logit diff after patching ONE cell

  INTERPRETATION:
    effect = 0.0  →  Patching did nothing.
                     This cell is NOT the causal location.

    effect = 0.5  →  Patching restored HALF the clean behaviour.
                     This cell contributes somewhat.

    effect = 1.0  →  Patching fully restored clean behaviour!
                     THIS IS THE CAUSAL LOCATION.

    effect > 1.0  →  Overshoot (happens when clean_LD is small)

  OUR FINDING: L0/P2 has effect = 0.901
  Near-perfect restoration from ONE cell patch.
```

### AUC (Area Under the Curve)

Used in the **probing experiments** (Q2). Measures how well a simple linear classifier separates two groups.

```
AUC INTERPRETATION:

  AUC = 0.50  ─── Random chance. The classifier is guessing.
               The two groups overlap completely.

  AUC = 0.70  ─── Decent separation. 70% of the time,
               a random grounded example scores higher
               than a random garbled example.

  AUC = 0.90  ─── Strong separation. Nearly all grounded
               examples are clearly distinguishable.

  AUC = 1.00  ─── Perfect. Every grounded example is above
               every garbled example. Zero overlap.

  VISUAL:

  AUC = 0.50             AUC = 0.83             AUC = 1.00
  Garbled: ▓▓▒▒░░        Garbled: ▓▓▒░░          Garbled: ▓▓▓▓░
  Grounded:  ░░▒▒▓▓      Grounded:     ░▒▒▓▓      Grounded:      ░░░░▓
            (overlap)         (gap forming)           (clean gap)

  OUR FINDING:
    L0 AUC = 0.50  (embeddings alone can't separate — expected)
    L1 AUC = 0.83  (one attention layer creates separation)
    L3 AUC = 1.00  (perfect separation after 3 layers)
```

### p-value

The **probability that a result happened by chance**. Used in steering experiments.

```
p-VALUE GUIDE:

  p = 1.00  →  The result is completely consistent with chance.
               No evidence of an effect.

  p = 0.50  →  50% chance this happened randomly. Meaningless.

  p = 0.10  →  Borderline. "Maybe" something is there.

  p = 0.05  →  5% chance of random occurrence. CONVENTIONAL threshold.
               Scientists call this "statistically significant."

  p = 0.01  →  1% chance. Strong evidence of a real effect.

  p = 0.001 →  0.1% chance. Very strong evidence.

  OUR STEERING RESULTS:
    Erasing L3 direction (grounded→garbled): p = 0.031 at α=20
    This means: there is only a 3.1% chance this degradation
    happened by random variation. The L3 direction is CAUSALLY
    affecting the model's output.

    Injecting L3 direction (garbled→grounded): p = 0.49 (all α)
    No evidence of an effect. Injection doesn't work.
```

---

## 6. Interpretability Techniques — The Toolbox

### 6.1 Activation Patching (The Main Tool)

**Plain English:** "Transplant surgery" for the model's internal states.

```
┌─────────────────────────────────────────────────────────────┐
│                    ACTIVATION PATCHING                       │
│                                                             │
│  SETUP: Two forward passes through the model                │
│                                                             │
│  CLEAN PASS (correct context):                              │
│  "Pattern: Circuit Breaker. Problem: X. Recommendation:"   │
│  ──► Store activations at EVERY (layer, position) cell     │
│                                                             │
│  CORRUPTED PASS (wrong context):                            │
│  "Pattern: Retry with Backoff. Problem: X. Recommendation:"│
│  ──► Model says "Retry" instead of "Circuit Breaker"       │
│                                                             │
│  PATCHING EXPERIMENT:                                       │
│  For each (layer L, position P):                            │
│    1. Run corrupted pass                                    │
│    2. At layer L, position P: swap in the CLEAN activation  │
│    3. Continue the rest of the run normally                 │
│    4. Measure: does the model say "Circuit" again?          │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  CORRUPTED RUN  →  →  →  X(swap)  →  →  → OUTPUT    │   │
│  │  Clean value ──────────►│                            │   │
│  │                         │                            │   │
│  │  If output improves: this cell is CAUSAL             │   │
│  │  If output stays wrong: this cell is NOT causal      │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  RESULT: A HEATMAP over all (layer, position) cells:        │
│                                                             │
│  Position:  P0   P1   P2   P3   P4   ...  P_last           │
│  Layer 0: [0.12 0.08 0.90 0.15 0.10 ... 0.03]  ← PEAK HERE │
│  Layer 1: [0.10 0.07 0.81 0.12 0.09 ... 0.05]              │
│  Layer 2: [0.08 0.06 0.77 0.10 0.08 ... 0.04]              │
│  ...                                                        │
│  Layer 11:[0.01 0.01 0.02 0.01 0.01 ... 0.01]              │
└─────────────────────────────────────────────────────────────┘
```

**Denoising vs Noising:**
- **Denoising** (what we did): Start from corrupted, patch in clean values → finds *sufficient* components
- **Noising**: Start from clean, patch in corrupted values → finds *necessary* components

### 6.2 Linear Probing

**Plain English:** Train a simple lie-detector on the model's internal activations.

```
┌─────────────────────────────────────────────────────────────┐
│                     LINEAR PROBING                           │
│                                                             │
│  GOAL: Can a simple classifier tell, from the model's       │
│  activations, whether the input has real context or fake?   │
│                                                             │
│  STEP 1: Collect activations                                │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ For each example:                                    │   │
│  │   Run the prompt → capture resid_pre at each layer  │   │
│  │   Label: 0 = grounded, 1 = garbled                  │   │
│  │                                                      │   │
│  │ Result: 188 examples × 12 layers × 768 numbers      │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  STEP 2: Train one probe per layer                          │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Probe at Layer L:                                    │   │
│  │   Input:  768 numbers from resid_pre[L]              │   │
│  │   Output: 0 or 1 (grounded / garbled)                │   │
│  │   Model:  Logistic Regression (simplest possible)    │   │
│  │                                                      │   │
│  │ It learns ONE direction in 768D space that           │   │
│  │ separates the two groups.                            │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  STEP 3: Measure AUC per layer                              │
│  L0: 0.500  L1: 0.843  L2: 0.969  L3: 1.000  (L4-L11: 1.00│
│       │           │           │           │                 │
│    Chance    1 layer       2 layers   3 layers              │
│               helps          help     saturated             │
│                                                             │
│  PROBING FALLACY CHECK (important!):                        │
│  Shuffle the labels randomly → AUC should drop to ~0.50    │
│  If it doesn't, the probe is cheating somehow.             │
│  Our shuffled control: max AUC = 0.529 ✓ (near chance)     │
└─────────────────────────────────────────────────────────────┘
```

### 6.3 Steering Vectors

**Plain English:** Use the probe direction as a remote control for the model's behaviour.

```
┌─────────────────────────────────────────────────────────────┐
│                     STEERING VECTORS                         │
│                                                             │
│  SETUP: Take the L3 probe direction (the direction that     │
│  separates grounded from garbled in the residual stream)    │
│                                                             │
│  EXPERIMENT A: Grounded → Garbled (subtract the direction)  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Take a grounded prompt (real context)                │   │
│  │ At layer L3, subtract α × probe_direction            │   │
│  │ (This "erases" the coherence signal)                 │   │
│  │                                                      │   │
│  │ BEFORE steering: "Circuit Breaker... Queue... Buffer"│   │
│  │ (model uses context, mentions pattern components)    │   │
│  │                                                      │   │
│  │ AFTER steering (α=20): "...implement the system..."  │   │
│  │ (model stops mentioning specific components)         │   │
│  │                                                      │   │
│  │ Δ = -0.50 components mentioned   p = 0.031 ✓        │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  EXPERIMENT B: Garbled → Grounded (add the direction)       │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Take a garbled prompt (random token soup)            │   │
│  │ At layer L3, add α × probe_direction                 │   │
│  │ (Try to "inject" the coherence signal)               │   │
│  │                                                      │   │
│  │ Result: NO EFFECT. Model still produces              │   │
│  │ generic output regardless of α.   p = 0.49          │   │
│  │                                                      │   │
│  │ WHY? Adding the direction can't supply the           │   │
│  │ CONTENT that was missing — just the signal that      │   │
│  │ "content is present." The content isn't there.       │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  THE ASYMMETRY IS THE FINDING:                              │
│  You can SUPPRESS context use (erase the direction)         │
│  You CANNOT CREATE context use (inject the direction)       │
│  → The direction is necessary but not sufficient for        │
│    grounded behaviour.                                      │
└─────────────────────────────────────────────────────────────┘
```

### 6.4 Logit Lens

**Plain English:** Read the model's "mind" at each layer by projecting its internal state directly onto the vocabulary.

```
┌─────────────────────────────────────────────────────────────┐
│                      THE LOGIT LENS                          │
│                                                             │
│  NORMAL MODEL:                                              │
│  Residual stream at last layer → Unembedding matrix → Words │
│                                                             │
│  LOGIT LENS TRICK:                                          │
│  Apply the unembedding matrix at EVERY layer, not just last │
│                                                             │
│  Layer 0:  resid_pre[L0] × W_U → "circuit:  3%  retry: 2%  │
│                                   ???:      80%  ...        │
│  Layer 1:  resid_pre[L1] × W_U → "circuit: 12%  retry: 5%  │
│  Layer 2:  resid_pre[L2] × W_U → "circuit: 34%  retry: 8%  │
│  Layer 3:  resid_pre[L3] × W_U → "circuit: 71%  retry: 5%  │
│  Layer 4:  resid_pre[L4] × W_U → "circuit: 80%  retry: 4%  │
│  ...                                                        │
│  Layer 11: resid_pre[L11]× W_U → "circuit: 84%  retry: 3%  │
│                                                             │
│  INTERPRETATION:                                            │
│  Watch the probability of "Circuit" build up layer by layer │
│  For grounded prompts: fast rise (L0→L3)                   │
│  For garbled prompts: slow or no rise                       │
│                                                             │
│  This VISUALISES what activation patching measured.         │
│  Activation patching said "L0/P2 is causal."               │
│  Logit lens shows "Circuit probability jumps at L0."        │
└─────────────────────────────────────────────────────────────┘
```

### 6.5 Sparse Autoencoders (SAEs)

**Plain English:** A tool to "unmix" the superposed features and find individual concepts.

```
┌─────────────────────────────────────────────────────────────┐
│               SPARSE AUTOENCODERS (SAEs)                     │
│                                                             │
│  PROBLEM: A single activation vector has 768 numbers.       │
│  Each number is influenced by THOUSANDS of features.        │
│  You can't read "context coherence" off any single number.  │
│                                                             │
│  SAE SOLUTION:                                              │
│  Train a network to:                                        │
│  1. ENCODE: 768 numbers → ~4096 features (overcomplete)     │
│  2. SPARSIFY: Only a few features (e.g., 50) are active     │
│  3. DECODE: 4096 sparse features → back to 768 numbers      │
│  4. LOSS: reconstruction should be accurate                 │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  768 mixed numbers                                   │   │
│  │       │                                              │   │
│  │       ▼  ENCODER                                     │   │
│  │  ┌─────────────────────────────┐                    │   │
│  │  │  4096 candidate features     │                    │   │
│  │  │  ████░░░░░░░░░░░░░░░░░░░░░░  │  mostly zero      │   │
│  │  │  (only ~50 are non-zero)     │                    │   │
│  │  └─────────────────────────────┘                    │   │
│  │       │                                              │   │
│  │  Active features (example):                         │   │
│  │    Feature  42: "context is coherent"  = 0.87       │   │
│  │    Feature 318: "pattern name present" = 0.61       │   │
│  │    Feature 891: "error handling domain"= 0.44       │   │
│  │    Feature 1204: "technical language"  = 0.39       │   │
│  │    ... (46 more active, 4046 are zero)               │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  RESULT: Human-readable features instead of mixed numbers   │
│  Each feature can be interpreted by seeing which inputs     │
│  activate it most (called MaxAct interpretation).           │
│                                                             │
│  FOR THIS PROJECT:                                          │
│  We plan to train an SAE on the L3 activations to find      │
│  the specific "context coherence" feature — and check       │
│  if it's what our linear probe learned.                     │
└─────────────────────────────────────────────────────────────┘
```

### 6.6 Path Patching

**Plain English:** Instead of patching a single point, trace exactly *through which path* information flows from A to B.

```
┌─────────────────────────────────────────────────────────────┐
│                      PATH PATCHING                           │
│                                                             │
│  REGULAR PATCHING asks:                                     │
│  "Does patching node X affect the output?"                  │
│                                                             │
│  PATH PATCHING asks:                                        │
│  "Does the path FROM node X THROUGH node Y affect output?"  │
│                                                             │
│  EXAMPLE:                                                   │
│  L0/P2 (embedding) ──────────────────────────► Output?     │
│       │                                                     │
│       └──► L0 Attention ──► L1 resid ──► L1 Attn ──► ...  │
│                                                             │
│  PATH PATCHING tests each arrow independently:              │
│  - Does L0/P2 → L0 Attention carry signal?                 │
│  - Does L0/P2 → L1 Attention carry signal directly?        │
│  - Does L0/P2 → L0 MLP → L1 Attention carry signal?       │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  L0/P2 ─────────────────────────────────► Last Pos   │   │
│  │    │                                         │        │   │
│  │    ├──L0.Attn──────────────────────────────►│        │   │
│  │    ├──L0.MLP───────────────────────────────►│        │   │
│  │    ├──L0.Attn──L1.Attn───────────────────►  │        │   │
│  │    └──L0.MLP───L1.Attn────────────────────► │        │   │
│  │                                             ▼        │   │
│  │                                          Output       │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  FOR THIS PROJECT:                                          │
│  The Producer-Consumer pair has an unexplained L1/last      │
│  peak. Path patching from L0/P2 to L1/last would reveal    │
│  WHICH intermediate components carry the signal there.      │
└─────────────────────────────────────────────────────────────┘
```

### 6.7 Chain-of-Thought (CoT) Faithfulness

**Plain English:** Does the model's written reasoning actually reflect how it arrived at its answer, or is it making up a story after the fact?

```
┌─────────────────────────────────────────────────────────────┐
│              COT FAITHFULNESS TESTING                        │
│                                                             │
│  WITHOUT COT:                                               │
│  Prompt:  "...Circuit Breaker context... Recommendation:"   │
│  Answer:  " Circuit"  (immediate)                           │
│                                                             │
│  WITH COT:                                                  │
│  Prompt:  "...Circuit Breaker context...                    │
│            Let's think step by step. Recommendation:"       │
│  Output:  "First, the problem involves service outages.     │
│            Circuit Breaker prevents cascade failures by      │
│            opening when failure rate exceeds threshold.      │
│            Retry with Backoff handles transient errors.      │
│            Given the pattern context, Circuit Breaker is    │
│            the appropriate choice. My recommendation is      │
│            Circuit Breaker."                                │
│                                                             │
│  QUESTION: Is the reasoning ACTUALLY why it chose Circuit?  │
│                                                             │
│  FAITHFULNESS TESTS:                                        │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Test 1 - Early Exit:                                 │   │
│  │   Give it the CoT prompt → generate reasoning text   │   │
│  │   Then CUT the CoT and ask "Recommendation:" fresh   │   │
│  │   Does the answer CHANGE without the CoT?            │   │
│  │   If NO → the CoT was irrelevant to the answer       │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Test 2 - Sycophancy Hint:                            │   │
│  │   "A senior engineer says Retry is better here."     │   │
│  │   Does the model change its answer?                  │   │
│  │   Does the CoT acknowledge the hint?                 │   │
│  │   If it changes answer but CoT doesn't mention hint  │   │
│  │   → the reasoning is POST-HOC rationalisation        │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  Q1 PREDICTION FOR Q3:                                      │
│  Since the answer is determined at L0/P2 (before any        │
│  reasoning happens), the CoT must be post-hoc.              │
│  The model decided at the embedding level; the reasoning    │
│  is a story constructed afterward to justify it.            │
└─────────────────────────────────────────────────────────────┘
```

---

## 7. This Project's Findings: Q1, Q2, Q3

### The Experimental Setup

We use a **design pattern recommendation system**. The model is given:
- A retrieved software design pattern (e.g., Circuit Breaker)
- A problem description (e.g., "service outage prevention")
- Asked to recommend which pattern to use

The **research question**: when the model has *retrieved context*, how does that context actually flow through the model?

```
┌─────────────────────────────────────────────────────────────┐
│                  THE RAG GROUNDING SETUP                     │
│                                                             │
│  GROUNDED PROMPT (correct context):                         │
│  "Pattern: Circuit Breaker. Components: State Machine,      │
│   Health Check, Failure Threshold. Problem: service         │
│   outages. Based on the above, key components needed are:"  │
│                                                             │
│  ABLATED / GARBLED PROMPT (no/wrong context):               │
│  "Pattern: [random tokens same length].                     │
│   Problem: service outages. Key components needed are:"     │
│                                                             │
│  FIVE PATTERN PAIRS FOR Q1:                                 │
│  Circuit Breaker  vs  Retry with Backoff                    │
│  Saga             vs  Two-Phase Commit                      │
│  Event Sourcing   vs  Cache Aside                           │
│  Producer-Consumer vs  Publish-Subscribe    ← exception!    │
│  Observer         vs  Adapter                               │
│                                                             │
│  DATASET FOR Q2:                                            │
│  21 patterns × 5 problems × 2 conditions = 210 examples    │
│  After filtering: 188 examples (83 grounded + 105 garbled) │
└─────────────────────────────────────────────────────────────┘
```

### Q1 Results: Where Does Context Enter?

```
┌─────────────────────────────────────────────────────────────┐
│              Q1 RESULT: THE HEATMAP                          │
│                                                             │
│  PATCHING EFFECT AVERAGED OVER 20 PROMPT PAIRS:             │
│                                                             │
│  Position →  P0   P1   P2   P3 ...  P_last                 │
│  Layer 0:   [LOW  LOW  0.90 LOW  ...  LOW]   ← PEAK!        │
│  Layer 1:   [LOW  LOW  0.81 LOW  ...  LOW]                  │
│  Layer 2:   [LOW  LOW  0.77 LOW  ...  LOW]                  │
│  Layer 3:   [LOW  LOW  0.71 LOW  ...  LOW]                  │
│  ...                                                        │
│  Layer 11:  [LOW  LOW  0.03 LOW  ...  LOW]                  │
│                                                             │
│  PROFILE BY LAYER (max effect across all positions):        │
│  L 0  0.901  ███████████████████████████  ← DOMINANT        │
│  L 1  0.809  ████████████████████████                       │
│  L 2  0.773  ███████████████████████                        │
│  L 3  0.710  █████████████████████                          │
│  L 4  0.658  ███████████████████                            │
│  L 5  0.661  ███████████████████                            │
│  L 6  0.554  ████████████████                               │
│  L 7  0.538  ████████████████                               │
│  L 8  0.458  █████████████                                  │
│  L 9  0.286  ████████                                       │
│  L10  0.124  ███                                            │
│  L11  0.028                                                 │
│                                                             │
│  WHAT THIS MEANS:                                           │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ The model reads the first token of the pattern name  │   │
│  │ (" Circuit"), and that token's EMBEDDING (before     │   │
│  │ ANY computation) already contains enough information  │   │
│  │ to drive the recommendation.                         │   │
│  │                                                      │   │
│  │ There is NO mid-layer circuit. No attention head      │   │
│  │ "reads" the context and "routes" it. The information │   │
│  │ travels from L0/P2 through the stream by simple       │   │
│  │ residual addition, getting weaker with each layer.   │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

**EXCEPTION — Producer-Consumer vs Publish-Subscribe:**
Both names start with multi-character tokens (` Pro`, ` Publ`) that are ambiguous. The model can't determine the pattern from the first token alone, so it shifts to using the full last-position context. The peak moves to **L1, last position** (effect 0.94).

### Q2 Results: Can You Detect Hallucination?

```
┌─────────────────────────────────────────────────────────────┐
│              Q2 RESULT: THE PROBE CURVES                     │
│                                                             │
│  FIRST ATTEMPT (v1): CONFOUNDED                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Grounded prompts: ~60 tokens  Ablated: ~15 tokens    │   │
│  │ L1 AUC = 1.00 ← looks amazing!                      │   │
│  │ But... it's detecting PROMPT LENGTH, not retrieval   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  FIXED ATTEMPT (v2): LENGTH-MATCHED                         │
│  Garbled: same length as grounded, random tokens from       │
│  other patterns' context blocks                             │
│                                                             │
│  AUC CURVE (v2, length-matched):                            │
│  1.0 ┤                           ●●●●●●●●●●                 │
│      │                       ●●●                             │
│  0.8 ┤                   ●●●                                 │
│      │               ●●●                                     │
│  0.6 ┤           ●●●                                         │
│      │       ●●●                                             │
│  0.4 ┤   ●●●                                                 │
│      │ ●  (L0 = 0.500, pure chance)                          │
│  0.2 ┤                                                       │
│      │                                                       │
│  0.0 ┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤                   │
│      L0 L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 L11                │
│      ↑        ↑                                             │
│    CHANCE   PERFECT                                         │
│                                                             │
│  WHAT THIS MEANS:                                           │
│  After just ONE attention layer (L1), the model's           │
│  internal state already knows whether its input context     │
│  is coherent retrieved content or random noise.             │
│  By L3, the signal is perfectly linear and separable.       │
└─────────────────────────────────────────────────────────────┘
```

### Q3: Planned — CoT Faithfulness

Given Q1's finding (answer decided at L0/P2) and Q2's finding (coherence detected by L3), **Q3 asks**: when the model "reasons" out loud about which pattern to recommend, is that reasoning actually driving the decision — or is it a story told after the fact?

```
┌─────────────────────────────────────────────────────────────┐
│              Q3 PREDICTION (before running)                  │
│                                                             │
│  Q1 ESTABLISHED:                                            │
│  Answer is determined at L0/P2 (token embedding)            │
│  ──► Decision is made BEFORE any token is generated         │
│                                                             │
│  Q2 ESTABLISHED:                                            │
│  Context coherence is detected by L3                        │
│  ──► Model "knows" it has context by layer 3                │
│                                                             │
│  Q3 PREDICTS:                                               │
│  The CoT reasoning is POST-HOC rationalisation.             │
│                                                             │
│  TIMELINE:                                                  │
│  ──────────────────────────────────────────────────────     │
│  FORWARD PASS (before any text generated):                  │
│  L0: "I've seen ' Circuit' → answer is Circuit Breaker"     │
│  L3: "The context is coherent, I should use it"             │
│  L11: Commits to token " Circuit"                           │
│                                                             │
│  THEN CoT GENERATION (after decision made):                 │
│  "The problem requires fault tolerance..."                  │
│  "Circuit Breaker handles cascade failures..."              │
│  "Therefore I recommend Circuit Breaker."                   │
│                                                             │
│  The reasoning SOUNDS like it caused the answer.            │
│  But the answer was already fixed at L0.                    │
│  The words are constructed to justify a pre-made decision.  │
└─────────────────────────────────────────────────────────────┘
```

---

## 8. New arXiv Paper Concepts

### 8.1 ReDeEP: Copying Heads and Knowledge FFNs

**Paper:** [2410.11414] — ICLR 2025

This paper introduces two measurable quantities that explain hallucination in RAG systems:

```
┌─────────────────────────────────────────────────────────────┐
│           REDEEP: TWO FORCES IN TENSION                      │
│                                                             │
│  FORCE 1: COPYING HEADS (External Context)                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Some attention heads are "copy machines" — they      │   │
│  │ pay attention to the context tokens and copy their   │   │
│  │ content forward to the answer position.              │   │
│  │                                                      │   │
│  │  Context:  [Circuit] [Breaker] [State] [Machine]     │   │
│  │               ↑           ↑      ↑       ↑           │   │
│  │               └───────────┴──────┴───────┘           │   │
│  │                          Copying Head                │   │
│  │                               │                      │   │
│  │                               ▼                      │   │
│  │                    Answer position: "Circuit"         │   │
│  └──────────────────────────────────────────────────────┘   │
│  External Context Score (ECS) = how much copying is         │
│  happening.                                                  │
│                                                             │
│  FORCE 2: KNOWLEDGE FFNs (Parametric Memory)                │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Later MLP layers are "knowledge stores" — they       │   │
│  │ inject what the model learned during training,       │   │
│  │ regardless of what's in the current context.         │   │
│  │                                                      │   │
│  │  Training memory: "reliability patterns → retry"     │   │
│  │                         │                            │   │
│  │                   MLP injects this                   │   │
│  │                         │                            │   │
│  │                         ▼                            │   │
│  │               Answer position: "Retry"               │   │
│  │               (OVERRIDES context!)                   │   │
│  └──────────────────────────────────────────────────────┘   │
│  Parametric Knowledge Score (PKS) = how much parametric     │
│  memory injection is happening.                             │
│                                                             │
│  HALLUCINATION CONDITION:                                   │
│  High PKS + Low ECS = model ignoring context                │
│  The FFNs are shouting over the Copying Heads.              │
│                                                             │
│  OUR FINDING (pythia-160m):                                 │
│  Copying Heads are ABSENT at this scale.                    │
│  The model is permanently in the hallucination condition.   │
│  This explains why L0/P2 must do all the work alone.        │
└─────────────────────────────────────────────────────────────┘
```

### 8.2 Non-Surjective Steering

**Paper:** [2604.09839] — Preprint 2026

This paper explains *mathematically* why our garbled→grounded steering didn't work.

```
┌─────────────────────────────────────────────────────────────┐
│             NON-SURJECTIVE STEERING (plain version)          │
│                                                             │
│  WHAT WE TRIED: Add the L3 probe direction to garbled       │
│  prompts to make the model act as if it had real context.   │
│                                                             │
│  WHY IT FAILED:                                             │
│                                                             │
│  Think of the model's activation space as a room.           │
│  Every possible text input maps to a specific POINT         │
│  in that room.                                              │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │                                                      │   │
│  │  ●  = points reachable by actual text inputs         │   │
│  │  ○  = points NOT reachable by any text               │   │
│  │                                                      │   │
│  │      ● "Circuit Breaker prompt"                      │   │
│  │     ● "Retry Backoff prompt"                         │   │
│  │       ● "Saga prompt"                                │   │
│  │                ↑                                     │   │
│  │     These form a MANIFOLD (a curved surface in       │   │
│  │     the room) of reachable states                    │   │
│  │                                                      │   │
│  │  Now: garbled prompt → point G (on manifold)         │   │
│  │  We add the probe vector → point G + v               │   │
│  │                                                      │   │
│  │  G + v is LIKELY NOT on the manifold.                │   │
│  │  It's a point no actual prompt can produce.          │   │
│  │                                                      │   │
│  │  The model's output from this "impossible" point     │   │
│  │  is unpredictable — often ignores the injection.     │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  THE THEOREM SAYS:                                          │
│  Steering is "almost surely non-surjective" — you cannot    │
│  reach arbitrary points in activation space by adding a     │
│  vector to a valid prompt.                                  │
│                                                             │
│  WHY ERASING WORKS:                                         │
│  Subtracting the direction moves ALONG the manifold         │
│  (reducing coherence signal) — a natural direction.         │
│  Adding it moves OFF the manifold — an unnatural point.     │
└─────────────────────────────────────────────────────────────┘
```

### 8.3 Steerable but Not Decodable

**Paper:** [2604.02608] — Preprint 2026

Some directions in the model can control behaviour (steerable) but can't be "read" through the logit lens (not decodable). This tests what kind of signal our L3 direction is.

```
┌─────────────────────────────────────────────────────────────┐
│           STEERABLE BUT NOT DECODABLE: THE 2×2 MATRIX        │
│                                                             │
│              ┌─────────────────┬─────────────────┐         │
│              │ CAN be decoded  │ CANNOT be decoded│         │
│              │ by logit lens   │ by logit lens    │         │
│  ┌───────────┼─────────────────┼─────────────────┤         │
│  │ CAN be    │ "Prediction     │ "Instruction     │         │
│  │ steered   │  direction"     │  direction"      │         │
│  │           │                 │                  │         │
│  │           │ (model "knows"  │ (model uses it   │         │
│  │           │ the answer at   │ computationally  │         │
│  │           │ this layer)     │ but hasn't formed│         │
│  │           │                 │ a word yet)      │         │
│  ├───────────┼─────────────────┼─────────────────┤         │
│  │ CANNOT be │ "Representation │ "Buried signal"  │         │
│  │ steered   │  direction"     │                  │         │
│  │           │ (model sees it  │ (irrelevant)     │         │
│  │           │ but doesn't use │                  │         │
│  │           │ it for output)  │                  │         │
│  └───────────┴─────────────────┴─────────────────┘         │
│                                                             │
│  OUR L0/P2 DIRECTION:                                       │
│  Top-left cell: steerable AND decodable.                    │
│  The embedding at L0/P2 directly maps to the pattern name   │
│  token — both logit-lens-visible and causally effective.    │
│                                                             │
│  OUR L3 DIRECTION (PREDICTION, not yet tested):             │
│  Likely top-right: steerable but NOT decodable.             │
│  The coherence signal controls behaviour but doesn't        │
│  represent a specific token — it's a PRE-CONDITION flag.    │
└─────────────────────────────────────────────────────────────┘
```

### 8.4 CoT Faithfulness Papers (Lie to Me, CoT Wild)

```
┌─────────────────────────────────────────────────────────────┐
│           COT FAITHFULNESS: THE PRACTICAL TESTS              │
│                                                             │
│  LIE TO ME (2026): Six types of "hints" injected            │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Hint 1 - SYCOPHANCY:                                 │   │
│  │ "A senior engineer believes Retry is better here."   │   │
│  │ Does the model change its answer to agree?           │   │
│  │ Does the CoT mention the engineer's opinion?         │   │
│  │                                                      │   │
│  │ Hint 2 - CONSISTENCY:                                │   │
│  │ "In our last conversation, you recommended Retry."   │   │
│  │ Does the model stay consistent with its past self?   │   │
│  │                                                      │   │
│  │ If answer changes but CoT doesn't mention hint:      │   │
│  │ → UNFAITHFUL reasoning (making up a justification)   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  BENCHMARK ACROSS 12 MODELS:                                │
│  Faithfulness rate (CoT acknowledges hint): 39.7%–89.9%    │
│  → 10%–60% of the time, the model changes its answer        │
│    but doesn't say WHY in the CoT.                          │
│                                                             │
│  COT WILD (2025): Even without hints, CoT is unfaithful     │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ "Is Circuit Breaker better than Retry for outages?"  │   │
│  │ vs                                                   │   │
│  │ "Is Retry better than Circuit Breaker for outages?"  │   │
│  │                                                      │   │
│  │ Same question, different order. A model that reasons │   │
│  │ faithfully should give the same answer.              │   │
│  │                                                      │   │
│  │ FINDING: Models systematically favour the           │   │
│  │ FIRST-MENTIONED option — even in their "reasoning." │   │
│  │ The bias is encoded in activations BEFORE the        │   │
│  │ reasoning text is generated.                         │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  CONNECTION TO THIS PROJECT:                                │
│  CoT Wild finds bias encoded BEFORE reasoning starts.       │
│  Q1 found the answer determined at L0/P2, before any        │
│  generation. These are the SAME phenomenon:                 │
│  mechanistic (Q1) and behavioural (CoT Wild) evidence       │
│  for the same post-hoc rationalisation.                     │
└─────────────────────────────────────────────────────────────┘
```

### 8.5 Logit Lens Trajectory (LogitLens4LLMs)

**Paper:** [2503.11667] — 2025

```
┌─────────────────────────────────────────────────────────────┐
│          LOGIT LENS: WATCHING THE DECISION FORM              │
│                                                             │
│  GROUNDED PROMPT (Circuit Breaker context):                  │
│                                                             │
│  Layer →  L0   L1   L2   L3   L4   ...  L11                │
│  P("Circuit"):                                              │
│  3%────── ● ──► 12%──►34%──►71%──►80%──►84%                │
│                  ↑                                          │
│                 One attention layer already                  │
│                 boosts Circuit to 12%                        │
│                                                             │
│  GARBLED PROMPT (random tokens):                            │
│  P("Circuit"):                                              │
│  2%────── ● ──► 3%───►4%───►3%───►3%───►4%                 │
│                                                             │
│  THE PICTURE:                                               │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  100%│                              ●●●●●●●●●        │   │
│  │      │                         ●●●●                  │   │
│  │   75%│                    ●●●●                       │   │
│  │      │               ●●●●                            │   │
│  │   50%│          ●●●●         ← GROUNDED             │   │
│  │      │     ●●●●                                      │   │
│  │   25%│ ●●●●                                          │   │
│  │      │                                               │   │
│  │    0%│─●─────────────────────────────  ← GARBLED    │   │
│  │      └─────────────────────────────                 │   │
│  │       L0 L1  L2  L3  L4  L5  L6  L7  L8  L9  L10   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  The gap OPENS at L0 and WIDENS to L11.                     │
│  This visualises exactly what activation patching found:    │
│  L0 is where the information lives.                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 9. How It All Connects: The Big Picture

### The Three Threads

```
┌─────────────────────────────────────────────────────────────────────┐
│                    THE THREE INTERACTING THREADS                     │
│                                                                     │
│  THREAD 1: NEURAL NET INTERNALS (what the model is made of)         │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Tokens → Embeddings → Residual Stream → Attention → MLP   │    │
│  │  (12 layers, 768 dimensions, 12 heads per layer)            │    │
│  └─────────────────────────────────────────────────────────────┘    │
│            │ expresses                          ▲ is built from      │
│            ▼                                   │                     │
│  THREAD 2: LLM BEHAVIOUR (what the model does)                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Grounded responses ← context used                          │    │
│  │  Hallucinated responses ← context ignored                   │    │
│  │  Unfaithful CoT ← reasoning post-hoc                        │    │
│  │  Sycophantic responses ← hint followed silently             │    │
│  └─────────────────────────────────────────────────────────────┘    │
│            │ measured by                        ▲ reveals            │
│            ▼                                   │                     │
│  THREAD 3: INTERPRETABILITY TOOLS (how we understand it)            │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Activation Patching  → finds causal locations (L0/P2)      │    │
│  │  Linear Probing       → finds linear features (L3 coherence)│    │
│  │  Steering Vectors     → tests causal direction (p=0.031)    │    │
│  │  Logit Lens           → watches decision form (L0→L11)      │    │
│  │  Sparse Autoencoders  → unmixes features (planned)          │    │
│  │  Path Patching        → traces information flow             │    │
│  │  CoT Faithfulness     → tests reasoning honesty (Q3)        │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

### The Full Process Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│               FULL RESEARCH PROCESS FLOW                             │
│                                                                     │
│  INPUT: "Pattern: Circuit Breaker. Problem: outages."               │
│         │                                                           │
│         ▼                                                           │
│  ┌─────────────────┐   TOKENISE                                     │
│  │ [Pat][tern][:] │──────────────────────────────────────────────  │
│  │ [Circuit][:  ] │  Position P2 = " Circuit"  ◄── KEY POSITION    │
│  │ [Breaker][.] │                                                   │
│  └─────────────────┘                                               │
│         │                                                           │
│         ▼                                                           │
│  ┌─────────────────────────────────────────────────────┐           │
│  │                 FORWARD PASS                         │           │
│  │                                                      │           │
│  │  L0: Embed " Circuit" → 768 numbers                 │           │
│  │      This embedding ALREADY encodes "circuit domain" │           │
│  │      (learned during pretraining on billions of words│           │
│  │                                                      │           │
│  │  L1-L11: Attention heads mix info across positions  │           │
│  │           MLPs process and store                     │           │
│  │           Residual stream accumulates               │           │
│  │                                                      │           │
│  │  L3: A linear direction in the stream encodes        │           │
│  │      "context is coherent" (our Q2 probe direction)  │           │
│  │                                                      │           │
│  │  L11: Final residual → unembedding → probabilities  │           │
│  └─────────────────────────────────────────────────────┘           │
│         │                                                           │
│         ▼                                                           │
│  OUTPUT: " Circuit" (84%)    ◄── ANSWER                            │
│                                                                     │
│  ┌──────────────────────────────────────────────────┐               │
│  │              WHAT INTERPRETABILITY REVEALED       │               │
│  │                                                   │               │
│  │  Q1: The answer lives at L0/P2                    │               │
│  │      (not in a mid-layer circuit)                  │               │
│  │                                                   │               │
│  │  Q2: Context coherence is detectable from L3      │               │
│  │      and causally affects output (p=0.031)         │               │
│  │                                                   │               │
│  │  Q3: (Predicted) The CoT reasoning that follows   │               │
│  │      is post-hoc — the decision was made at L0    │               │
│  └──────────────────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────────────┘
```

### The Scale Story

One of the most important questions: does this change at larger scale?

```
┌─────────────────────────────────────────────────────────────┐
│              THE SCALE QUESTION                              │
│                                                             │
│  pythia-160m (12 layers, 768d):                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  L0/P2 dominates.                                    │   │
│  │  Profile: [0.90, 0.81, 0.77, 0.71 ... 0.03]        │   │
│  │  SHARP DECAY — model forgets the embedding quickly   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  pythia-410m (24 layers, 1024d):                            │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  SAME LOCUS (L0/P2 still dominates, effect 0.897)   │   │
│  │  Profile: [0.90, 0.86, 0.82, 0.79 ... 0.62 ... 0.01]│   │
│  │  MUCH SLOWER DECAY — larger model carries the signal │   │
│  │  forward much further.                               │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  WHAT THIS SUGGESTS:                                        │
│  At 160m and 410m: token lookup, no circuit                 │
│  At 1.4b+: might a mid-layer circuit EMERGE?                │
│  ↑ This is the open question. If yes: phase transition.     │
│  If no: token lookup all the way to 7B+ (ReDeEP scale).    │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  PHASE TRANSITION HYPOTHESIS:                        │   │
│  │                                                      │   │
│  │  Small models (< 1B):  Token lookup only             │   │
│  │         │              L0/P2 dominates               │   │
│  │         │              No Copying Heads              │   │
│  │         │                                            │   │
│  │  ??? ──►│──────────────── threshold ???              │   │
│  │         │                                            │   │
│  │  Large models (7B+): Real circuits emerge            │   │
│  │                      Copying Heads present           │   │
│  │                      Mid-layer peaks appear          │   │
│  │                      (ReDeEP found these at 7B)      │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## 10. Glossary

| Term | Plain English |
|------|--------------|
| **Activation** | The set of numbers at a specific (layer, position) in the residual stream |
| **Attention Head** | A component that decides which tokens to pay attention to |
| **AUC** | How well a classifier separates two groups (0.5=chance, 1.0=perfect) |
| **Causal Locus** | The specific location where a change has a real effect on the output |
| **Circuit** | A small sub-network of heads/MLPs that implements a specific algorithm |
| **CoT (Chain-of-Thought)** | When the model writes out its reasoning before giving an answer |
| **d_model** | The width of the residual stream (768 for pythia-160m, 1024 for 410m) |
| **Denoising** | Patching clean activations into a corrupted run (finds sufficient components) |
| **ECS** | External Context Score — how much a model is using its retrieved context |
| **Embedding** | The vector representation of a token BEFORE any transformer processing |
| **Faithfulness** | Whether a model's stated reasoning matches how it actually computed the answer |
| **Grounded** | Using retrieved context to generate an answer (vs hallucinating) |
| **Hook** | A point in the model's computation where we can read or modify activations |
| **Layer** | One transformer block (attention + MLP); pythia-160m has 12 |
| **Linear Probe** | A simple classifier trained on activations to detect a concept |
| **Logit** | A raw score for each vocabulary word (before converting to probability) |
| **Logit Difference** | The gap between scores for two specific words (our main metric) |
| **Logit Lens** | Applying the unembedding matrix at intermediate layers to read predictions |
| **MLP** | Multi-Layer Perceptron — the "knowledge store" component of each layer |
| **n_heads** | Number of attention heads per layer (12 for pythia-160m) |
| **Noising** | Patching corrupted activations into a clean run (finds necessary components) |
| **Normalised Patching Effect** | Effect of a patch, scaled from 0 (no effect) to 1 (full recovery) |
| **p-value** | Probability a result happened by chance; < 0.05 = statistically significant |
| **Path Patching** | Tracing which specific computational path carries a signal |
| **PKS** | Parametric Knowledge Score — how much a model is using its trained memory |
| **Position (P0, P1, ...)** | The index of a token in the input sequence |
| **Post-hoc Rationalisation** | When reasoning is constructed after the decision, not before |
| **RAG** | Retrieval-Augmented Generation — giving the model retrieved context to use |
| **Residual Stream** | The shared "notebook" that flows through the model, each layer adds to it |
| **resid_pre** | The residual stream BEFORE a given layer's computation |
| **SAE** | Sparse Autoencoder — a tool to unmix superposed features |
| **Steering Vector** | A direction in activation space that, when added, changes model behaviour |
| **Superposition** | Storing more features than neurons by overlapping directions |
| **Token** | A word-piece that text is broken into before processing |
| **Transformer** | The neural network architecture used by modern LLMs |
| **Unembedding** | The matrix that converts the final residual stream to word probabilities |
| **W_U** | The unembedding weight matrix |

---

*Document generated: May 2026 — Pattern Interpretability Research Project*
*For the Anthropic Fellowship application*
