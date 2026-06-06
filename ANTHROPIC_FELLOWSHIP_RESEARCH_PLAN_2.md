# Current Work and Research Proposal

---

## What I Have Actually Done

Reading about mechanistic interpretability is one thing. I wanted to run experiments myself — not to replicate someone else's result, but to pick a question I genuinely did not know the answer to and find out.

I built a retrieval-augmented system that fetches software design patterns (Circuit Breaker, Saga, Observer, etc.) and conditions a small model's outputs on them. The system became a testbed. The question I kept returning to was: when the model produces its first token, what actually happened inside? Where did the retrieved pattern land? Did it land anywhere at all in a mechanistic sense, or was it just passively present in the context window?

**The testbed — compact reference.**

```
patterns/pattern_library.json          ← 21 patterns (Circuit Breaker, Saga, Observer …)
                                          each entry: components · constraints ·
                                          failure_modes · implementations (Python/Go/TS)
        │
        │  PatternLibrary.load()
        ▼
retrieval/pattern_retrieval.py
  PatternRetriever.retrieve(query)     ← Jaccard keyword or cosine embedding similarity
  PatternRetriever.retrieve_structured()  returns ranked RetrievalResult(pattern, score,
                                          reasoning) list
        │
        ▼
api/pattern_system.py
  PatternBasedDesignSystem.design()    ← full pipeline in 4 steps:
    1. retrieve()      top-2K candidates from library
    2. _select_patterns()  constraint filter, cap at max_patterns
    3. _compose_design()   build nodes + edges graph across selected patterns
    4. evaluator.evaluate_composition()  Aegis-style score (completeness,
                                         constraints, failure modes, compatibility)
  → DesignResponse  { retrieved_patterns, selected_patterns,
                      composition, evaluation, reasoning }
        │
        │  experiments bypass the pipeline here:
        │  they call PatternLibrary.load() directly,
        │  build prompts from pattern.name + pattern description,
        │  and instrument the Pythia forward pass with TransformerLens hooks
        ▼
experiments/
  q1_activation_patching.py   q2_train_probes.py   q3_cot_faithfulness.py  …
```

Full function-level reference: `docs/PROJECT_DOCUMENTATION.md §9`.

That led to three experiments, run on Pythia-160m (and partially replicated on 410m, 1.4b, and Mistral-7B-Instruct). I am writing these up as a three-part series for LessWrong.

---

### Experiment 1 — Where does retrieved context actually enter the model?

**The question:** Activation patching to find the causal locus of retrieved context.

**Setup:** Clean pass uses the correct retrieved pattern description; corrupted pass uses the wrong one. For each (layer, position) cell, I patch in the clean activation and measure how much of the clean logit difference is recovered. 20 pattern pairs × 4 problem variants = 80 data points.

**What I found:** The dominant cell is L0, position 2 — the embedding of the first token of the pattern name — with a causal effect of **0.901**. It decays monotonically to 0.028 by L11. No mid-layer retrieval circuit. No attention routing peak.

**But I almost published the wrong story.** A position-swap control (patch in a random unrelated token at position 2 instead of the correct pattern name) recovered **0.463** — about 51% of the original effect. That means roughly half the L0/P2 effect is positional (breaking a repetition-suppression prior on the corrupted name) and only half is content-specific. The "the embedding alone drives the answer" narrative was overstating the content contribution by 2×. The control did real work.

The content-specific half lives in **L0's MLP** at the pattern-name token, not at the output position where you would naturally look. L1+ MLPs add almost nothing.

**Scale:** Replicated on Pythia-410m. The dominant locus is identical (L0/P2, effect 0.897). 410m carries the signal further through the network — still 0.62 at layer 11 — but develops no new circuit. One unexplained anomaly (Producer-Consumer vs Publish-Subscribe: strong peak at L1/last position, 0.94) persists at both scales and resists per-head decomposition.

---

### Experiment 2 — Can you read "is the model grounded?" from a single layer?

**The question:** Train a linear probe per layer to separate coherent retrieved context from garbled context. Is the feature causally active, or just correlated?

**The confound I nearly missed:** My first dataset had grounded prompts roughly 4× longer than ablated prompts. The probe achieved AUC=1.00 at L1 — and was detecting prompt length, not retrieval coherence. I caught this before writing it up. The fix was a length-matched garbled condition: same token count as the grounded prompt, real tokens from other patterns, no coherent content.

**Corrected result:**
- L0: AUC = 0.500 (chance, as expected — the final token has the same embedding regardless)
- L1: AUC = 0.829
- L3: AUC = **1.000** (saturates and stays there through L11)
- Shuffled labels: chance throughout

**Causal validation:** I extracted the unit-normed L3 probe direction and ran two interventions — subtracting it from grounded prompts, and adding it to garbled prompts.

- Subtracting (erasing grounding): output quality drops, dose-response across α=10/20/40, **p=0.010** at α=40
- Adding (injecting grounding into garbled): **null at every α**

The asymmetry is the most interpretable part. You can disrupt grounding by erasing the direction. You cannot create grounding by injecting the direction into gibberish — because the direction is a gate, not a substitute for the content that was never there.

Under the steerability-decodability framework (arXiv:2604.02608), the L3 direction is **steerable but not logit-lens decodable** — it classifies as an instruction or control feature, not a vocabulary prediction.

**Harder test:** Replacing garbled with a different real pattern's context applied to the same problem ("coherent but irrelevant"). The L3 probe drops from AUC=1.00 to 0.29. A partial relevance signal recovers to 0.71 at L7. So L3 is a coherence gate (real text vs noise), not a relevance gate. The model has no clean single-layer feature for "retrieved context is correct for this task."

---

### Experiment 3 — Does chain-of-thought reasoning actually drive the answer?

**The question:** Q1 located the "which pattern" decision at L0/P2, before generation. Q2 showed L3 modulates confidence based on context quality. Both suggest the categorical decision is committed before any CoT is written. I adapted Lanham et al.'s faithfulness battery to test this directly.

**Setup:** Pythia-160m generates 60 tokens of chain-of-thought before the final answer token. Seven tests measure whether that CoT causally influences the decision.

**What the CoT actually looks like:** Repeated `[1]` tokens. Empty numbered steps. Invalid Python import strings. None of it mentions the correct pattern. None of it contains any reasoning about failure modes or tradeoffs. It is, technically, zero-information about the task.

**Results:**
- Direct/CoT decision agreement: **100%** — CoT never flips the categorical answer
- CoT names the correct pattern: **6.25%** (1/16 cases)
- Early-exit agreement (strip "Let's think step by step"): **93.75%**
- Truncation sweep (vary what fraction of CoT is included): **flat mean**
- Filler faithfulness (real CoT vs same-length dots): **56.25%** — coin-flip

The one real signal: logit *magnitude* remains sensitive to retrieval content (100% constraint sensitivity, 62.5% swap faithfulness). Injecting a fake constraint always shifted the logit — but never changed which side of zero it fell on. Two separable signals: categorical decision locked at L0/P2, confidence modulated by later layers (consistent with Q2's L3 direction).

**Scale:** At Pythia-1.4b, agreement = 93.75%. At Mistral-7B-Instruct (int4), agreement = 100%. Mistral's CoT is dramatically more coherent — it names the correct pattern 75% of the time — but it is still post-hoc. The answer was already decided; the CoT elaborates rather than causes. Instruction tuning improves the quality of the rationalization without making it causal.

---

### The picture that emerges

These three experiments form a closed loop.

**Q1** asks: *where* does the retrieved context enter? Answer: L0/P2, the embedding of the first token of the pattern name, before any reasoning.

**Q2** asks: *can we read and steer the "grounding" state?* Answer: yes, at L3, but it is a gate (erasable, not injectable) and a coherence gate rather than a relevance gate.

**Q3** asks: *does CoT reflect this internal state, or confabulate around it?* Answer: confabulates. The decision is locked before generation begins. CoT is downstream noise.

The unified picture: **the model commits a categorical answer at embedding time, uses later layers to modulate confidence based on context quality, and then generates reasoning text that has no causal path back to the decision it explains.**

---

## Research Proposal

The three experiments above were run on small base models (Pythia-160m/410m/1.4b) with a toy RAG-style prompt format. They are not a finished research programme — they are a proof of concept and a source of open questions. Here is what I want to do next.

---

### Proposal 1 — The L3 grounding direction as a real-time hallucination monitor

The L3 probe separates coherent from garbled context with AUC=1.00 on Pythia-160m. If a direction this clean exists at a single layer and is causally upstream of output quality, it is a candidate for a **pre-generation hallucination signal** — something you could read from the model's internals before it emits a single token, without needing to sample or evaluate the output.

What I want to know: does an analogous direction exist in larger models (7B, 13B, 70B), and if so, at what relative depth? Does it generalize from toy pattern-matching to real retrieval tasks — open-domain QA, code generation with retrieved context, factual summarization?

The safety relevance is direct: a probe that fires reliably when the model is about to generate from garbled or absent context is a practical tool. It does not require a separate evaluation model and is not subject to the LLM-as-judge failure mode.

---

### Proposal 2 — The causal structure under instruction tuning and RLHF

The Mistral-7B result is the most interesting comparison in Q3. The CoT is coherent and names the correct pattern 75% of the time — but the categorical decision was still committed before the CoT was written. Instruction tuning improves the rationalization without making it causal.

I want to understand *why*. Specifically: does instruction tuning move the commitment point (the layer and position where the decision is locked), or does it only change what gets written downstream? If the commitment point shifts — say, from L0 to L8 in a 32-layer instruction-tuned model — then the causal structure is genuinely different, not just the surface text.

This connects directly to AI safety. If we want to use CoT as a monitoring tool — read what the model "is thinking" to detect deception or misalignment — we need to know whether the text reflects the computation or is generated after the fact. My Q3 results say post-hoc for small base models. The question for larger instruction-tuned models is open.

---

### Proposal 3 — A scalable observability stack for large transformer models

This is the longer-term goal that motivates everything above — and where my infra background is most directly relevant.

**The tooling gap.** TransformerLens is excellent for mechanistic interpretability research on small models. For Pythia-160m or GPT-2, you can hook every layer, cache every activation, and run activation patching interactively. But there is no production-grade equivalent of this for 70B-parameter models, and nothing at all that resembles the observability stack we take for granted in infrastructure engineering.

In infra, we have:

- **Grafana / Prometheus** — persistent metrics collection, dashboards, trend lines over time. If a service starts behaving differently, you see it in a chart before users report it.
- **Jaeger / Zipkin** — distributed tracing. A single request spawns dozens of spans across services; you can reconstruct the causal chain, find the slow hop, identify where a decision was made.
- **Datadog / PagerDuty** — production monitoring with anomaly detection and alerting. You define what "normal" looks like; deviations page someone.

None of this exists for transformer internals. The field currently has no answer to: *did this model's internal representations drift between last week's checkpoint and this week's fine-tune?* There is no dashboard that shows you that the L12 attention head which tracks subject-verb agreement has started firing on different token patterns after RLHF. There is no trace that lets you follow a single forward pass through 80 layers and reconstruct which components were causally responsible for the final token.

**What the analogues would look like.**

A *Grafana equivalent* for transformers would track activation statistics — layer norms, MLP gate activations, attention entropy — across model versions, fine-tuning runs, and prompt distributions. It would let you ask: after this RLHF step, which layers changed the most? Did the grounding direction I found in Q2 survive the fine-tune, or did it shift to a different subspace?

A *Jaeger equivalent* for transformers would instrument a single forward pass and produce a causal trace: which attention heads fired on which tokens, which MLPs were saturated, how the residual stream at each position evolved from embedding through final logit. The analogue of a "span" in distributed tracing is a (layer, position, component) triplet. You would be able to filter: show me only the attention operations that changed the top-1 prediction.

A *Datadog equivalent* for transformers would run continuously against a deployed model, sampling activations from production traffic, comparing against a baseline, and alerting when the internal distribution shifts outside expected bounds — before the output quality degradation is visible in downstream evals.

**Why this is hard.** The engineering challenges are real. A 70B model has ~140 transformer layers with multi-head attention and MLP blocks at each. Logging every activation for every forward pass would produce terabytes per hour. The right approach is selective instrumentation: identify which layers and positions carry the most diagnostically useful signal (Q1 and Q2 gave partial answers for small models), instrument those, and aggregate the rest into summary statistics. This is exactly the problem infra engineers solve with trace sampling — you do not keep every request, you keep the representative and the anomalous ones.

The research question I want to pursue is: what are the right abstractions for interpretability observability at scale? What is the minimal instrumentation set that gives you enough signal to detect when a model is about to confabulate (Q2's L3 direction is a candidate), detect when internal representations have drifted after fine-tuning, and trace causal responsibility for a specific output? And can those abstractions be implemented with latency overhead low enough that they run at inference time rather than only in offline analysis?

This connects directly to the safety applications in Proposals 1 and 2. The L3 grounding probe and the CoT commitment-point analysis are only useful if they can be computed at inference time, across large models, without prohibitive overhead. The observability stack is the infrastructure that makes the research findings deployable.

---

### What I am asking for from MATS

Access to compute, to researchers who can tell me when my experimental designs are flawed, and to a community where these questions are taken seriously. The three experiments above were run on CPU and a single consumer GPU. The questions I want to pursue next require larger models and more rigorous evaluation than I can do alone.

I am not coming in with a polished research agenda. I am coming in with a set of experiments I actually ran, findings that surprised me, and questions those findings left open. That is what I have to offer.
