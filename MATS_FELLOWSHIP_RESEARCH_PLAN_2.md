# Current Work and Research Proposal — MATS Fellowship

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
  q1_activation_patching.py   q2_train_probes.py   q3_cot_faithfulness.py
  q4_near_neighbor_tracing.py q5_coherence_relevance_geometry.py
  q6_context_instruction_conflict.py  …
```

Full function-level reference: `docs/PROJECT_DOCUMENTATION.md §9`. Codebase: `github.com/dmiruke-ai/pattern-eval-system`.

That led to six experiments, run on Pythia-160m (and partially replicated on 410m, 1.4b, and Mistral-7B-Instruct). I am writing these up as a series for LessWrong.

---

### Experiment 1 — Where does retrieved context actually enter the model?

**The question:** Activation patching to find the causal locus of retrieved context.

**Setup:** Clean pass uses the correct retrieved pattern description; corrupted pass uses the wrong one. For each (layer, position) cell, I patch in the clean activation and measure how much of the clean logit difference is recovered. 20 pattern pairs × 4 problem variants = 80 data points.

**What I found:** The dominant cell is L0, position 2 — the embedding of the first token of the pattern name — with a causal effect of **0.901**. It decays monotonically to 0.028 by L11. No mid-layer retrieval circuit. No attention routing peak.

**But I almost published the wrong story.** A position-swap control (patch in a random unrelated token at position 2 instead of the correct pattern name) recovered **0.463** — about 51% of the original effect. That means roughly half the L0/P2 effect is positional (breaking a repetition-suppression prior on the corrupted name) and only half is content-specific. The "the embedding alone drives the answer" narrative was overstating the content contribution by 2×. The control did real work.

The content-specific half lives in **L0's MLP** at the pattern-name token, not at the output position where you would naturally look. L1+ MLPs add almost nothing.

**Scale:** Replicated on Pythia-410m. The dominant locus is identical (L0/P2, effect 0.897). 410m carries the signal further through the network — still 0.62 at layer 11 — but develops no new circuit. One unexplained anomaly (Producer-Consumer vs Publish-Subscribe: strong peak at L1/last position, 0.94) persists at both scales and resists per-head decomposition. Q4 later explains why.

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

**Harder test:** Replacing garbled with a different real pattern's context applied to the same problem ("coherent but irrelevant"). The L3 probe drops from AUC=1.00 to 0.29. A partial relevance signal appears to recover to 0.71 at L7 — but Q5 later shows that recovery was overfitting on a 40-sample in-sample estimate, not a real feature. The clean finding from Q2: L3 is a coherence gate (real text vs noise), not a relevance gate.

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

### Experiment 4 — What drives the Q1 anomaly? Near-neighbor source tracing.

**The question:** Q1 left one unexplained anomaly: the Producer-Consumer vs Publish-Subscribe pair peaked at L1/last-position (effect 0.937) rather than L0/P2 (0.005 vs controls at 0.015). Every other pair followed the L0/P2 pattern. Why does this pair behave differently?

**Setup:** Targeted attention analysis on the anomalous pair and matched controls. Key observation: "Producer" tokenizes as `[' Pro', 'ducer']` — a split sub-token where P2 carries `' Pro'`, a prefix shared with dozens of unrelated tokens. The P2 sub-token is semantically ambiguous in a way that "Circuit" or "Observer" are not.

**What I found:** For normal pairs, mean attention from the last position to P2 (`attn[last→P2]`) = 0.015. For the Producer-Consumer anomaly, `attn[last→P2]` = 0.005 — the model's attention to P2 collapses, and the signal shifts downstream to L1/last-position where context integration happens later. The scale replication (Pythia-410m) shows the same pattern.

**Verdict: INCONCLUSIVE on mechanism.** No single attention head was identified as responsible. The effect is distributed. But the practical upshot is sharper than the mechanistic story: **tokenization tells you in advance which pairs will confuse the model.** Any pattern name that tokenizes with an ambiguous P2 sub-token (shared prefix with unrelated vocabulary) will show this inversion. The test is cheap — tokenize the name, check whether P2 is distinctive — and predicts the anomaly before running a single activation patch.

---

### Experiment 5 — Coherence vs relevance geometry (NEGATIVE RESULT)

**The question:** Q2 found that the L3 coherence probe drops from AUC=1.00 to 0.29 when garbled is replaced by coherent-but-irrelevant context, with a partial recovery to 0.71 at L7 on 40 samples. Does L7 carry a linear relevance feature?

**Setup:** 126-sample 5-fold cross-validation — a proper out-of-sample test replacing the earlier in-sample estimate. Two probes: coherence (grounded vs garbled) and relevance (grounded vs coherent-but-irrelevant). Measurements across all layers.

**What I found:**

Coherence probe: AUC = **1.00 at all layers** from L1 onward. Robust, stable, confirmed at scale.

Relevance probe: AUC **declines from 0.233 to 0.069** across layers — consistently and substantially below chance (0.5). There is no layer where the model linearly separates "this context is relevant to the task" from "this context is coherent but wrong."

Geometry: `cosine(coherence direction, relevance direction) = 0.0` everywhere. The two notions are represented in orthogonal subspaces — the model is not confusing them, it simply does not have a linear relevance feature to confuse.

**This is a correction of Q2.** The partial AUC of 0.71 at L7 reported earlier was in-sample overfitting on 40 data points. With proper cross-validation it vanishes. The clean story: the model has a sharp, causally active coherence gate at L3. It has no analogous relevance gate. The question "is the retrieved context actually correct for this task?" has no linear answer readable from any single layer.

---

### Experiment 6 — What happens when context and explicit instruction disagree?

**The question:** In a RAG system, the retrieved context and the user's instruction can point in opposite directions. Which wins? Does instruction strength matter? Does the mechanism differ by pattern similarity?

**Setup:** Conflict pairs across three strength conditions: explicit instruction ("definitely use Circuit Breaker"), moderate instruction ("consider Circuit Breaker"), and implicit instruction (framing that favors Circuit Breaker). Crossed with cross-domain pairs (patterns from unrelated problem families) and near-neighbor pairs (semantically similar patterns, including the ambiguous P2 pairs from Q4).

**What I found:**

Context beats explicit instruction **67% of the time** — and this rate is **identical across all three instruction strengths** (explicit/moderate/implicit, all 67%). Varying how forcefully the instruction is phrased changes nothing. The context wins by a fixed margin regardless of how hard the instruction pushes back.

Mean conflict-resolution layer: **L1.89**. The decision of which signal wins is settled in the first two layers, before any deeper processing has occurred.

Cross-domain pairs: **context always wins (100%).** When the instruction and context point to unrelated pattern families, context is decisive.

Near-neighbor pairs: **50/50 split.** This is the Q4 connection: near-neighbor pairs where P2 is ambiguous (split sub-token, low `attn[last→P2]`) show the inversion. The flip is not caused by instruction phrasing — it is caused by tokenization ambiguity in the pattern name disrupting the L0/P2 commitment mechanism.

The practical upshot: in a deployed RAG system, if you want explicit instructions to override stale or wrong retrieved context, you cannot get there by making the instruction more emphatic. The routing decision is made too early and by a mechanism insensitive to instruction strength.

---

### The picture that emerges

Six experiments now form a connected architecture rather than a list of findings.

**L0 embedding → L1 attention: answer committed at P2 (Q1, Q4).**
The categorical decision — which pattern — is locked at L0/P2, the embedding of the first sub-token of the pattern name, before any reasoning occurs. Effect 0.901 at L0/P2, decays to 0.028 by L11. The Q1 anomaly (Producer-Consumer peaking at L1/last-pos, effect 0.937) is explained by Q4: when the pattern name tokenizes with an ambiguous P2 sub-token (`' Pro'`), `attn[last→P2]` collapses from 0.015 to 0.005 and the mechanism shifts downstream. Tokenization predicts which pairs will show this inversion.

**L1–L3: coherence gate — robust (Q2, Q5).**
By L3, the model has a linear, causally active feature separating coherent context from garbled context. AUC=1.00, confirmed by 5-fold CV on 126 samples. Erasable (p=0.010), not injectable — a gate, not a content store. This feature is stable across scales and robust to the in-sample confound caught in Q5.

**L4–L7: no confirmed linear relevance feature (Q5 NEGATIVE).**
The partial AUC of 0.71 at L7 reported after Q2 was overfitting. Cross-validation eliminates it: relevance probe AUC = 0.069–0.233 at all layers, below chance. `cosine(coherence direction, relevance direction) = 0.0`. The model cannot linearly distinguish "correct context" from "coherent but wrong context" at any layer. This is the most significant negative result in the series — it sets a hard limit on what linear probing can recover about retrieval quality.

**L7+: no causal revision; CoT is post-hoc confabulation (Q3).**
The categorical decision is not revised in later layers. CoT generation is post-hoc: direct/CoT agreement = 100%, truncation sweep flat, filler faithfulness at chance. Instruction tuning (Mistral) produces more coherent CoT that names the correct pattern 75% of the time — but the decision was already committed. Better rationalization, no causal path.

**Q6 cross-cut: context beats instruction 67% regardless of strength, resolves at L2.**
Context overrides explicit instruction by a fixed margin independent of instruction phrasing. Conflict resolution settles at mean layer 1.89. Cross-domain: context wins 100%. Near-neighbor: 50/50, driven by P2 ambiguity from Q4, not by instruction strength. You cannot override wrong retrieved context by rephrasing the instruction.

**Q4 cross-cut: tokenization predicts mechanism failure.**
`attn[last→P2] < 0.01` for split sub-tokens is a cheap pre-run predictor of L0/P2 commitment failure and context-instruction flip susceptibility. No mechanistic single-head explanation — distributed — but the diagnostic test is practical.

The unified picture: **the model commits a categorical answer at embedding time based on the P2 sub-token, checks whether the context is real text or noise by L3, never acquires a linear relevance signal, and generates reasoning text that has no causal path back to the decision it explains. Context wins over instruction because that decision is already settled before instruction-following circuits have a chance to run.**

---

## Research Proposal

The six experiments above were run on small base models (Pythia-160m/410m/1.4b) with a toy RAG-style prompt format. They are not a finished research programme — they are a proof of concept and a source of open questions. Here is what I want to do next, and how it sits relative to existing work.

---

### Proposal 1 — A pre-generation grounding signal: extending the L3 probe

**What already exists.** Marks and Tegmark (2023) found a linear "truthfulness" direction in LLaMA using mass-mean probing. Li et al.'s ITI (2023) trains probes on truthfulness and steers at inference time, improving TruthfulQA scores. Zou et al.'s Representation Engineering (2023) is a systematic framework for reading and steering behavioral directions across many dimensions. All of this is real, important, and well-known to MATS reviewers.

**What my results add — four things.** First, the setting is different: a RAG task where the ground truth about grounding is known by construction, not inferred from human truthfulness ratings. This gives clean causal ground truth. Second, the intervention asymmetry is mechanistically informative: erasing the L3 direction degrades grounded outputs (p=0.010), but injecting it into garbled context produces no improvement — the direction is a gate, not a content store. Third, Q5's negative result is important prior art for this line of work: proper cross-validation (126 samples, 5-fold CV) eliminates the apparent relevance signal at L7. The L3 coherence gate is real; a relevance gate at any layer is not. Anyone pursuing probe-based grounding detection needs to know that coherence and relevance are orthogonal (`cosine = 0.0`) and only one of them has a linear representation. Fourth, Q6 shows that even a reliable coherence gate at L3 may not be sufficient for a useful grounding monitor: context already won the conflict-resolution race at L1.89, before L3 has finished computing.

**What I want to do next.** Does an analogous coherence direction exist in larger models (7B, 13B, 70B), at what relative depth, and does it generalize from toy pattern-matching to real retrieval tasks — open-domain QA, code generation with retrieved context, factual summarization? If the coherence direction is consistent across scales and tasks, it is a practical pre-generation signal readable before the model emits a single token, without an LLM judge. The Q5 negative result means any such probe should be validated out-of-sample by default; in-sample AUC on small datasets is uninformative.

---

### Proposal 2 — Where does the commitment point move under instruction tuning?

**What already exists.** Lanham et al. (2023) introduced the faithfulness battery I adapted for Q3. Anthropic's work on sycophancy (Perez et al., 2022) and on model-written evals documents how instruction-tuned models give socially expected answers regardless of their "beliefs." The post-hoc rationalization finding is not new in spirit — it echoes decades of work in cognitive psychology on confabulation.

**What my results add — the mechanistic and practical question.** Prior faithfulness work asks whether CoT is faithful (behavioral). Q3 asks where the decision is mechanistically committed (layer and position), and the Mistral comparison raises a specific new question: does instruction tuning move the commitment point, or only change what gets written after it? Q6 sharpens this further: if conflict resolution settles at mean layer 1.89, and instruction tuning does not move the commitment point earlier than L0/P2, then no amount of instruction-following RLHF can make instructions reliably override retrieved context. The 67%-vs-67% finding across explicit/moderate/implicit instruction strengths says the routing decision is not just early — it is also instruction-strength-blind. These are specific mechanistic predictions that a base-vs-instruct comparison can test.

**What I want to do next.** Run the Q1 activation patching experiment on a matched pair of base model and instruction-tuned model (e.g., Llama-3-8B and Llama-3-8B-Instruct). If the dominant locus shifts from early layers (L0/L1) to mid layers (L8–L16), the causal structure is genuinely different and CoT monitoring becomes more viable. If the locus stays early, instruction tuning is changing the surface text without moving the computation — and CoT monitoring has a fundamental limit regardless of how coherent the reasoning looks. Extend the Q6 conflict experiment to the same base/instruct pair: does instruction tuning change the 67% context-win rate or the L1.89 resolution layer?

This is the most directly safety-relevant question in the three proposals. If CoT does not causally drive answers even in large instruction-tuned models, and if instructions cannot override context because the conflict is resolved before instruction-following circuits activate, then monitoring schemes that read CoT or rely on instruction-following to correct grounding failures are operating on the wrong signal at the wrong layer.

---

### Proposal 3 — A scalable interpretability observability stack

**Where my background is non-redundant.** Most MATS fellows come from ML research or AI safety theory. I spent over a decade in infrastructure engineering — network routing at Cisco, distributed systems, production observability. The frame I keep returning to is one that nobody in the field is applying systematically: *what would it mean to have Grafana, Jaeger, and Datadog for transformer internals?*

This is not just an analogy. The problems are structurally identical. In distributed systems, you have a large system with many components, you cannot log everything, you need to decide what to instrument and at what granularity, and you need anomaly detection that fires before users notice a problem. Mechanistic interpretability faces exactly those constraints at 70B scale.

**The tooling gap.** TransformerLens is a research tool for small models — excellent for offline analysis of GPT-2 or Pythia, not designed for production monitoring of large models. Neuronpedia is a feature browser, not a monitoring system. There is currently no answer to: *did this model's internal representations drift between last week's checkpoint and this week's fine-tune?* No dashboard shows which layer changed most after an RLHF step. No trace reconstructs the causal path through 80 layers for a single forward pass.

**The three missing tools, concretely.**

A *metrics layer* (Grafana/Prometheus analogue) would track activation statistics — layer norms, MLP gate activations, attention entropy, probe scores — across model versions, fine-tuning runs, and prompt distributions. You would be able to ask: did the L3 coherence direction from Q2 (confirmed robust in Q5) survive this fine-tune, or shift to a different subspace? Did the `attn[last→P2]` statistic that Q4 identified as a tokenization-ambiguity predictor drift across checkpoints?

A *tracing layer* (Jaeger analogue) would instrument a single forward pass and produce a causal trace: which attention heads fired on which tokens, how the residual stream evolved position by position. The unit of a trace span is a (layer, position, component) triplet. Filtering to "show only operations that changed the top-1 prediction" is the mechanistic equivalent of filtering traces by latency. Q6's conflict-resolution analysis — detecting at which layer context won over instruction — is a prototype of exactly this kind of single-pass causal trace.

A *monitoring layer* (Datadog analogue) would run continuously against a deployed model, sample activations from production traffic, compare against a baseline distribution, and alert when internal state shifts outside expected bounds — before output quality degrades in downstream evals. The Q5 finding that relevance has no linear representation at any layer sets a concrete design constraint: a coherence monitor is feasible; a relevance monitor must use a different approach (non-linear, or multi-layer aggregation).

**The engineering challenge.** A 70B model has ~140 layers. Logging every activation is infeasible at inference time. The right solution is selective instrumentation: instrument the layers and positions that carry the most diagnostic signal (Q1 and Q4 identify L0/P2 and `attn[last→P2]`; Q2 and Q5 identify L3 coherence; Q6 identifies L1–L2 conflict resolution), aggregate the rest into summary statistics, and apply trace sampling — keep representative passes and anomalous ones, discard the routine. This is standard practice in distributed tracing and entirely absent from interpretability tooling.

**The research question.** What is the minimal instrumentation set that gives enough signal to detect pre-generation confabulation, detect representation drift after fine-tuning, and trace causal responsibility for a specific output — at latency overhead that is viable at inference time? This is a question with both a scientific answer (which features are load-bearing) and an engineering answer (how to compute them efficiently at scale). The six experiments above are a first partial answer for small models. The combination is where my background is most directly useful, and where I think the field has the largest gap.

This proposal ties back to Proposals 1 and 2. The L3 coherence probe is only deployable if it can be computed at inference time on large models without prohibitive overhead. The commitment-point analysis is only useful for safety monitoring if it can run continuously, not just in offline research. The Q6 finding that context beats instruction at L1.89 is only actionable as a safety signal if it can be detected in production traffic. The observability stack is the infrastructure that makes the other findings actionable.

---

### What I am asking for from MATS

Access to compute, to researchers who can tell me when my experimental designs are wrong, and to a community where these questions are taken seriously.

The six experiments above were run on CPU and a single consumer GPU. Pythia-160m fits in 4GB of VRAM; Mistral-7B ran in int4. The questions I want to pursue — scaling the commitment-point analysis to 70B, testing the L3 coherence probe on real QA benchmarks, extending the Q5 negative result to confirm whether any non-linear relevance feature exists, prototyping the tracing layer — require larger models and more rigorous evaluation infrastructure than I can build alone.

I am not coming in with a finished research agenda. I am coming in with a set of experiments I actually ran, confounds I caught and fixed (the length confound in Q2, the in-sample overfitting in Q5), findings that surprised me (the 67%-constant context-win rate in Q6, the tokenization predictor in Q4), and questions those findings left open.

The prior work is real and I am not claiming to have missed it. What I am claiming is that the specific angles above are open, and that one of them — the observability stack — is an angle almost nobody in mechanistic interpretability is approaching from the direction I can approach it from. I spent over a decade building and operating production infrastructure: network routing at Cisco, distributed systems, the kind of engineering where if the monitoring breaks and you cannot see inside the system, something critical fails. That experience gave me a specific intuition about what is missing in the interpretability tooling landscape. TransformerLens is a research instrument. What does not exist yet is the equivalent of Prometheus, Jaeger, and Datadog for transformer internals — tools that run at inference time, scale to 70B parameters, track representation drift across fine-tuning runs, and alert before output quality degrades rather than after. The gap between what infra observability can do and what interpretability tooling can do is not a matter of effort — it is a matter of nobody having brought the two frames together. That is what I want to do. That is what I have to offer.

---

## References

Papers directly cited in this proposal. PDFs in `PAPERS/` at the repository root (`github.com/dmiruke-ai/pattern-eval-system`).

**[1]** Lanham, T., Chen, A., Radhakrishnan, A., et al. (2023).
*Measuring Faithfulness in Chain-of-Thought Reasoning.*
Anthropic. arXiv:2307.13702.
`PAPERS/cot_faithfulness/lanham_2023_measuring_faithfulness_cot.pdf`
→ Faithfulness battery adapted for Q3: early answering, paraphrasing, truncation sweep, filler tokens — seven tests measuring whether CoT causally drives model outputs. Q6 extends the behavioral question to cross-signal conflict (context vs instruction), finding resolution at mean layer 1.89.

**[2]** Marks, S., & Tegmark, M. (2023).
*The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets.*
arXiv:2310.06824.
`PAPERS/steering/marks_tegmark_2023_geometry_of_truth.pdf`
→ Linear truthfulness direction in LLaMA via mass-mean probing. Primary prior work for Proposal 1; Q2's L3 direction is a RAG-grounding analogue found in a controlled setting with causal validation. Q5 adds a negative result: a linear *relevance* direction does not exist at any layer, correcting an in-sample overfit in Q2.

**[3]** Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023).
*Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.*
arXiv:2306.03341.
`PAPERS/steering/li_2023_inference_time_intervention.pdf`
→ Probe-based steering at inference time improves TruthfulQA. Prior work for Proposal 1; Q2 extends this to a RAG coherence setting and reports causal asymmetry (erase works, inject does not) not present in ITI. Q5 confirms the coherence probe is robust across CV folds; a relevance probe is not.

**[4]** Zou, A., Phan, L., Chen, S., et al. (2023).
*Representation Engineering: A Top-Down Approach to AI Transparency.*
arXiv:2310.01405.
`PAPERS/steering/zou_2023_representation_engineering.pdf`
→ Systematic framework for reading and steering behavioral directions across many dimensions. Prior work for Proposal 1; Q2's steerability-decodability classification situates the L3 direction within this framework. Q5's orthogonality result (`cosine = 0.0`) is a concrete application of the geometric analysis this framework enables.

**[5]** Perez, E., Ringer, S., Lukošiūtė, K., et al. (2022).
*Discovering Language Model Behaviors with Model-Written Evaluations.*
Anthropic. arXiv:2212.09251.
`PAPERS/surveys/perez_2022_model_written_evaluations.pdf`
→ Sycophancy and socially expected answers in instruction-tuned models. Prior work for Proposal 2; Q6 adds a mechanistic complement: context overrides instruction 67% of the time regardless of instruction strength, with conflict resolution at L1.89 — before instruction-following circuits activate.

**[6]** (2026).
*Steerable but Not Decodable: Function Vectors Beyond the Logit Lens.*
arXiv:2604.02608.
`PAPERS/steering/steerable_not_decodable_function_vectors.pdf`
→ Steerability-decodability framework used in Q2 to classify the L3 direction as an instruction/control feature (steerable but not logit-lens decodable). Q5 adds geometry: the coherence direction and the (non-existent) relevance direction are orthogonal, placing them in entirely separate representational subspaces.

**[7]** Voss, C., Hernandez-Garcia, L., Merullo, J., et al. (2023).
*Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models.*
arXiv:2401.06102.
→ Framework for tracing how information flows across layers via targeted patching. Methodologically relevant to Q4's near-neighbor source tracing and to Proposal 3's tracing layer design; provides prior art for single-pass causal attribution beyond residual stream decomposition.

**[8]** Geva, M., Bastings, J., Filippova, K., & Globerson, A. (2023).
*Dissecting Recall of Factual Associations in GPT Models.*
arXiv:2304.14767.
→ Factual recall committed at early MLP layers via subject token processing. Prior art for Q1's L0/P2 finding; Q4 extends this to tokenization-driven ambiguity in multi-token names as a predictor of mechanism failure — a practical diagnostic not addressed in factual recall work.
