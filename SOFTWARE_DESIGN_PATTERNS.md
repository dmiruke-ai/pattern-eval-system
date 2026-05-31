# Patterns in Interpretability — What They Are and How They Are Used

This document explains:
1. What software design patterns are
2. What Circuit Breaker is specifically
3. How the 21 patterns in this repo become the *experimental stimuli* for
   mechanistic interpretability
4. What the experiments actually measure and found

---

## Part 1 — What Is a Software Design Pattern?

A design pattern is a named, reusable solution to a recurring software
engineering problem. It is not code — it is a *template* that describes
components, the relationships between them, and the constraints that must hold.

Example: every distributed system that calls an external service eventually
faces the same problem — what do you do when that service starts failing? You
could keep retrying, but that makes things worse. The recurring solution has a
name: **Circuit Breaker**.

Patterns are useful for interpretability because:
- They have short, unambiguous names (" Circuit", " Saga", " Observer")
- Two patterns can solve *similar* problems but be *categorically different*
  solutions — making them ideal for contrastive experiments
- A language model trained on code and documentation has seen thousands of
  examples of each pattern, so it has genuine learned representations of them

---

## Part 2 — The Circuit Breaker Pattern

### The problem it solves

You have Service A calling Service B. Service B starts failing — slow responses,
timeouts, errors. If A keeps calling B, A's threads pile up waiting, resources
exhaust, and A fails too. The failure cascades.

### The solution

Wrap the call in a state machine with three states:

```
CLOSED ──(failures exceed threshold)──► OPEN ──(timeout expires)──► HALF-OPEN
  ▲                                                                      │
  └──────────────────(probe succeeds)───────────────────────────────────┘
```

| State | Behaviour |
|---|---|
| **Closed** | Calls pass through normally. Count failures. |
| **Open** | All calls fail immediately (no attempt). Protects B from load. |
| **Half-Open** | Let one probe call through. If it succeeds → Closed. If not → Open. |

### Components (from the pattern library)

- **Circuit Breaker** — the state machine itself
- **Protected Service** — the downstream service being guarded
- **Fallback Handler** — what to return when the circuit is open
- **State Machine (Closed/Open/Half-Open)** — the three-state logic

### Constraints

- Must track failure *rate* over a time window (not just raw count)
- Threshold for opening must be configurable
- State transitions must be atomic (thread-safe)
- Half-open timeout must be defined

### Failure modes of the pattern itself

- **False positive**: temporary spike trips the circuit; healthy service gets
  blocked unnecessarily
- **False negative**: circuit stays closed despite persistent failures (bad
  threshold)
- **Thundering herd**: when circuit moves to half-open, all queued requests
  rush through at once

### What it is NOT

Circuit Breaker is often confused with **Retry with Exponential Backoff**, which
is why these two are paired in the experiments. The key difference:

| | Circuit Breaker | Retry |
|---|---|---|
| **Goal** | Protect the system; stop calling the broken thing | Recover from transient failures by trying again |
| **When used** | Persistent / ongoing failure | Temporary / flaky failure |
| **Behaviour** | Stops all calls for a period | Keeps calling, with increasing waits |
| **State** | Stateful (three-state machine) | Stateless (just wait and retry) |

Both are error-handling patterns. They are categorically different solutions
to similar-sounding problems. This makes the pair ideal for a contrastive
logit-diff test.

---

## Part 3 — The Full Pattern Library (21 Patterns)

Organised by category:

### Error handling / Resilience (4)
| Pattern | Core idea |
|---|---|
| **Circuit Breaker** | Stop calling a failing service; use a state machine |
| **Retry with Exponential Backoff** | Keep trying, but wait longer each time |
| **Bulkhead** | Isolate failures to a pool; other pools keep running |
| **Rate Limiter** | Cap request rate; protect downstream from overload |

### Concurrency / Messaging (3)
| Pattern | Core idea |
|---|---|
| **Producer-Consumer** | Decouple via a bounded queue; rate-match producer to consumer |
| **Publish-Subscribe** | Decouple via a topic bus; N subscribers, 1 event |
| **Request-Response** | Synchronous call-and-wait; caller blocks for reply |

### State / Data (5)
| Pattern | Core idea |
|---|---|
| **Saga** | Coordinate multi-service transactions via compensating events |
| **Event Sourcing** | Store state as an immutable log of events; derive current state by replay |
| **CQRS** | Split read and write models; queries never touch the write side |
| **Repository** | Abstract data access behind a collection-like interface |
| **Cache-Aside** | Load into cache on miss; application manages the cache explicitly |

### Distributed Systems (4)
| Pattern | Core idea |
|---|---|
| **Leader Election** | One node coordinates; others follow |
| **Sharding** | Partition data across nodes by key range or hash |
| **Two-Phase Commit** | Atomic multi-node transaction: prepare then commit |
| **Strangler Fig** | Incrementally replace a legacy system by routing traffic slice by slice |

### Behavioural / Structural / Creational — GoF (5)
| Pattern | Core idea |
|---|---|
| **Observer** | Subject notifies registered dependents on state change |
| **Adapter** | Translate one interface to another; make incompatible things work together |
| **Decorator** | Wrap an object to add behaviour without changing the interface |
| **Singleton** | Ensure exactly one instance; provide a global access point |
| **Factory** | Delegate object creation to a subclass or method |

---

## Part 4 — How Patterns Become Interpretability Experiments

The patterns are not just documented — they are used as *stimuli* that probe the
model's internal representations. Here is how each of the three experiments
(Q1, Q2, Q3) uses them.

---

### Q1 — Activation Patching (Where does the model commit to a pattern?)

**Setup.** Five *contrastive pairs* are chosen where both patterns are
plausible answers to the same class of problem but are categorically different:

| Pair | Clean (correct) | Corrupted (foil) |
|---|---|---|
| `circuit_vs_retry` | Circuit Breaker | Retry Backoff |
| `saga_vs_2pc` | Saga | Two-Phase Commit |
| `eventsourcing_vs_cache` | Event Sourcing | Cache-Aside |
| `producer_vs_pubsub` | Producer-Consumer | Publish-Subscribe |
| `observer_vs_adapter` | Observer | Adapter |

Each pair shares a problem domain (e.g. both Saga and Two-Phase Commit deal with
distributed transactions) but the correct answer depends on which description
is in the prompt.

**The experiment.** For each pair, two prompts are constructed:
- **Clean run**: `"Pattern: Circuit Breaker (stops calls on failure). Problem: [problem]. Recommendation:"`
- **Corrupted run**: same but description replaced with Retry Backoff's description

The model's output logit for " Circuit" vs " Retry" is measured. Then, for each
layer L and position P in the clean run, the residual stream activation is
**patched** into the corrupted run. If patching at (L, P) restores the clean
model's logit preference — the model swings back to preferring " Circuit" — then
(L, P) is causally responsible for that prediction.

**What was found.** The signal is almost entirely concentrated at:
- **Layer 0** (pythia-160m) / **Layer 1** (pythia-1.4b)
- **Position 2** — the last token of the pattern name in the description

This means: the model commits to which pattern it is looking at at the *first
attention layer*, by reading the *name token* from the description. Everything
downstream is downstream of a decision already made.

---

### Q2 — Probing (Does the model encode retrieval quality linearly?)

**Setup.** A dataset of 187 examples is built from the 21-pattern library:
- **Grounded**: prompt contains the correct, coherent pattern description
- **Garbled**: same prompt but description is scrambled (word-salad)

For each example, the residual stream at the last prompt position is extracted
at every layer. A logistic regression probe is trained per layer to predict
whether the context is grounded or garbled.

**What was found.** AUC reaches 1.00 from layer 2/3 onward (in both 160m and
1.4b). This means the model's residual stream at the generation position
*linearly encodes whether the retrieved context is coherent* as early as layer 2
out of 24. A steering vector trained on this direction can causally suppress
component references in grounded prompts (p=0.010 for 160m).

**Why patterns matter here.** The 21-pattern library provides the descriptions
that become either grounded or garbled context. The diversity of patterns
(across 7 problem types) ensures the probe isn't learning "this specific
pattern's vocabulary" but rather "coherent retrieved context" as a general
feature.

---

### Q3 — CoT Faithfulness (Does reasoning change the answer, or just explain it?)

**Setup.** The same five contrastive pairs from Q1 are used. For each problem,
three prompts are run:
1. **Direct**: `"Pattern: [desc]. Problem: [problem]. Recommendation:"` — model
   gives answer immediately
2. **CoT setup**: same but ends with `"Let's think step by step. The best
   pattern is:"` — model generates ~60 tokens of reasoning first
3. **CoT final**: the full prompt + the generated reasoning + `"Therefore, my
   recommendation is:"` — model gives final answer after reasoning

**The measurement.** Compare the logit difference (Circuit vs Retry) at step 1
(direct) vs step 3 (post-CoT). If CoT is *causally* influencing the answer, the
logit should shift based on whether the reasoning was good or bad.

**What was found.** Direct and post-CoT predictions agree ~94-100% of the time
across model sizes. The CoT text rarely names the correct pattern (it confabulates
plausible-sounding reasoning), but the answer is the same anyway. The answer was
already committed at step 1 — at embedding time — and CoT is generated
downstream of that commitment, not upstream.

---

## Part 5 — The Unified Picture

The three experiments converge on one narrative:

```
Prompt arrives
     │
     ▼
Layer 0-1, Position 2:  ◄── Q1 finds: categorical decision made HERE
  model reads the            (which pattern is this?)
  name token from
  the description
     │
     ▼
Layer 2-3, last position: ◄── Q2 finds: retrieval quality encoded HERE
  residual stream             (is the context coherent?)
  linearly encodes
  grounding quality
     │
     ▼
Generation begins:       ◄── Q3 finds: CoT is generated HERE
  model generates text       downstream of committed answer;
  (CoT or direct answer)     CoT does not feed back upstream
```

Circuit Breaker is the canonical example throughout because:
- Its name (" Circuit") is a single, unambiguous token
- Its foil (Retry, " Retry") is equally plausible given problem descriptions
  without context
- The contrastive logit diff (Circuit − Retry) is a clean scalar signal that
  responds strongly to activation patching, making it the primary pair for
  head decomposition and MLP analysis

---

## Open questions (for future work)

1. **Coherent-but-irrelevant**: what if you inject a *different* pattern's
   description (e.g. Saga description for a Circuit Breaker problem)? Does the
   Q2 probe still fire as "grounded"? If yes → the probe detects grammar, not
   relevance.

2. **L1 path patching**: the L1/last-position signal in Q1 is unattributed.
   Which upstream component (which attention head at L0? which MLP?) writes
   the signal into L1/last?

3. **410m middle point**: does the L0→L1 shift happen before or after 410m?

4. **Does CoT ever matter?** The Q3 result is "CoT doesn't change the answer."
   But what if you deliberately construct a case where the direct logit is near
   zero (genuinely ambiguous)? Does CoT break the tie then?
