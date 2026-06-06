# PAPERS — Interpretability Literature for pattern-eval-system

Downloaded: 2026-05-26 (original), 2026-06-05 (Q4/Q5/Q6 additions)
Total: 38 papers across 10 topics
Purpose: Inform Q1/Q2/Q3 experiments and three new experiments (Q4 near-neighbor anomaly, Q5 coherence vs relevance geometry, Q6 instruction-vs-retrieval conflict).

---

## rag_hallucination/  — RAG + Hallucination Detection

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `redeep_hallucination_rag_mech_interp.pdf` | **ReDeEP**: Detecting Hallucination in RAG via Mechanistic Interpretability | [2410.11414](https://arxiv.org/abs/2410.11414) | Finds hallucinations occur when Knowledge FFNs overweight parametric memory while Copying Heads fail to integrate context. Directly explains Q2D's causal asymmetry. → **New experiment: decompose L3 probe into FFN vs attn-head components** |
| `interpdetect_interpretable_rag_hallucination.pdf` | **InterpDetect**: Interpretable Signals for Detecting RAG Hallucinations | [2510.21538](https://arxiv.org/abs/2510.21538) | Computes per-layer external-context score vs parametric-knowledge score as lightweight hallucination signal. → **New experiment: replace binary Q2 probe with these two continuous scores** |
| `raglens_faithful_rag_sparse_autoencoder.pdf` | **RAGLens**: Toward Faithful RAG with Sparse Autoencoders | [2512.08892](https://arxiv.org/abs/2512.08892) | Uses SAEs to disentangle activations; lightweight detector from SAE features outperforms linear probes. → **New experiment: Q2 variant with SAE features as probe input instead of raw resid_pre** |

---

## steering/  — Steering Vectors & Causal Intervention

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `steered_activations_non_surjective.pdf` | **Steered LLM Activations are Non-Surjective** | [2604.09839](https://arxiv.org/abs/2604.09839) | Formally proves the garbled→grounded null found in Sprint 2D: steering cannot cover the full output space. Our causal asymmetry is an empirical instance of this theorem. → **Cite in Q2 LessWrong post** |
| `sae_ssv_supervised_steering_sparse_spaces.pdf` | **SAE-SSV**: Supervised Steering in Sparse Representation Spaces | [2505.16188](https://arxiv.org/abs/2505.16188) | Steers with SAE-refined direction instead of raw probe direction. Addresses Sprint 2D's weaker p-value; SAE refinement may sharpen the grounded→garbled effect. → **New experiment: SAE-refined steering vector for Q2D** |
| `steerable_not_decodable_function_vectors.pdf` | **Steerable but Not Decodable**: Function Vectors Beyond the Logit Lens | [2604.02608](https://arxiv.org/abs/2604.02608) | Steering works even when logit lens cannot decode the answer at any layer. Tests whether our L3 direction operates below logit-lens visibility. → **New experiment: logit-lens decode test on Q2's probe direction** |

---

## cot_faithfulness/  — Chain-of-Thought Faithfulness

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `lie_to_me_cot_faithfulness_reasoning_models.pdf` | **Lie to Me**: How Faithful Is CoT in Open-Weight Reasoning Models? | [2603.22582](https://arxiv.org/abs/2603.22582) | Unfaithful CoT widespread even in frontier models; evaluation framework matches `experiments/q3_cot_faithfulness.py` design. → **Primary methodology reference for Q3** |
| `cot_reasoning_wild_not_always_faithful.pdf` | **CoT Reasoning In The Wild Is Not Always Faithful** | [2503.08679](https://arxiv.org/abs/2503.08679) | CoT selectively interprets evidence to reach predetermined conclusions (post hoc rationalization). Q1's L0/P2 finding predicts exactly this for our prompt format. → **Theoretical grounding for Q3 predictions** |
| `how_does_cot_think_mech_interp_sae.pdf` | **How Does CoT Think?** Mech. Interp. of CoT Reasoning with SAEs | [2507.22928](https://arxiv.org/abs/2507.22928) | Uses SAEs to identify which features activate during CoT generation. → **Q3 extension: SAE feature analysis of CoT tokens** |

---

## logit_lens/  — Logit Lens & Vocabulary Projection

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `logitlens4llms_extending_to_modern_llms.pdf` | **LogitLens4LLMs**: Extending Logit Lens to Modern LLMs | [2503.11667](https://arxiv.org/abs/2503.11667) | Full HuggingFace compatibility; early layers establish semantics, later layers resolve lexical specificity. Implements `interpretability/tuned_lens.py` stub. → **New experiment: watch "Circuit" vs "Retry" token probability evolve L0→L11** |
| `entropy_lens_decision_strategies_llms.pdf` | **Entropy-Lens**: Uncovering Decision Strategies in LLMs | [2502.16570](https://arxiv.org/abs/2502.16570) | Entropy-based variant of logit lens; reveals when model is uncertain vs committed at each layer. → **Complement to logit lens trajectory experiment** |

---

## activation_patching/  — Activation Patching Extensions

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `patch_effect_graph_kernels_llm_interp.pdf` | **Patch-Effect Graph Kernels** for LLM Interpretability | [2605.06480](https://arxiv.org/abs/2605.06480) | Reframes activation patching as graph ML — nodes=(layer,pos), edges=patch-effect similarity. Our `output_q1_patching.json` is the direct input. → **New experiment: graph kernel visualization on Q1 heatmap data** |
| `adversarial_activation_patching_deception.pdf` | **Adversarial Activation Patching**: Detecting Deception in Transformers | [2507.09406](https://arxiv.org/abs/2507.09406) | Uses patching adversarially to induce/detect deception. → **New experiment: patch L0/P2 with adversarial wrong-pattern embedding; measure output degradation** |

---

## sae/  — Sparse Autoencoders

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `survey_sparse_autoencoders_llm_mechanisms.pdf` | **Survey on Sparse Autoencoders** for LLM Interpretability | [2503.05613](https://arxiv.org/abs/2503.05613) | Comprehensive survey; canonical implementation recipe for `interpretability/sparse_autoencoder.py` stub. → **Foundation for SAE-based Q2 variant and Q3 extension** |

---

## surveys/  — Background & Methodology

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `mech_interp_llm_alignment_survey.pdf` | **Mechanistic Interpretability for LLM Alignment** — Survey | [2602.11180](https://arxiv.org/abs/2602.11180) | Frames the full research agenda; logit lens / tuned lens / probing / steering all covered. → **Cite in Fellowship proposal background section** |
| `how_to_use_interpret_activation_patching.pdf` | **How to Use and Interpret Activation Patching** | [2404.15255](https://arxiv.org/abs/2404.15255) | AND/OR structures in transformers; definitive methodological reference for Q1. → **Methodology citation for Q1 LessWrong post** |

---

## Proposed Experiments (Priority Order)

| # | Experiment | Papers | Effort |
|---|-----------|--------|--------|
| 1 | Q2 ext: FFN vs Copying Head decomposition at L3 | ReDeEP | 1 sprint |
| 2 | Q3: CoT faithfulness (script scaffolded) | Lie to Me, CoT Wild | 1 sprint |
| 3 | Logit lens trajectory L0→L11 for pattern tokens | LogitLens4LLMs | 0.5 sprint |
| 4 | Q2 variant: external-context vs parametric-knowledge scores | InterpDetect | 1 sprint |
| 5 | SAE on L3 activations — find "pattern coherence" feature | RAGLens, SAE Survey | 2 sprints |
| 6 | Patch-Effect Graph Kernel on Q1 heatmap data | Graph Kernels | 1 sprint |
| 7 | SAE-refined steering vector (sharpen Q2D result) | SAE-SSV | 1 sprint |
| 8 | Adversarial patching: wrong-pattern embedding at L0/P2 | Adversarial Patching | 0.5 sprint |

---

## near_neighbor_confusion/  — Q4: Producer-Consumer Anomaly (Path Patching)

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `wang_2022_ioi_circuit_gpt2.pdf` | **IOI**: Interpretability in the Wild — Circuit for Indirect Object Identification | [2211.00593](https://arxiv.org/abs/2211.00593) | Introduces path patching as a method for tracing how competing token candidates propagate through attention heads. Direct methodological precedent for Q4. |
| `goldowsky_dill_2023_path_patching.pdf` | **Localizing Model Behavior with Path Patching** | [2304.05969](https://arxiv.org/abs/2304.05969) | Formalizes path patching as a hypothesis-testing tool; shows how anomalous peaks identify unexpected information routes. Core technique for Q4. |
| `mcdougall_2023_copy_suppression.pdf` | **Copy Suppression**: Comprehensively Understanding an Attention Head | [2310.04625](https://arxiv.org/abs/2310.04625) | Explains copy-suppression heads that down-weight tokens predicted early when those tokens appear in context. Candidate mechanism for the L1/last-position anomaly. |
| `xiao_2023_attention_sinks_streaming.pdf` | **Attention Sinks** in Streaming Language Models | [2309.17453](https://arxiv.org/abs/2309.17453) | Characterizes attention-sink phenomenon (disproportionate mass on first token). Alternative candidate mechanism for the L1/last-position peak. |
| `zhang_nanda_2023_best_practices_activation_patching.pdf` | **Best Practices of Activation Patching** in Language Models | [2309.16042](https://arxiv.org/abs/2309.16042) | Systematically evaluates how corruption methods produce spurious or real peaks. Essential for distinguishing genuine anomaly from methodological artifact. |

---

## feature_geometry/  — Q5: Coherence vs Relevance Gate Geometry

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `elhage_2022_toy_models_superposition.pdf` | **Toy Models of Superposition** | [2209.10652](https://arxiv.org/abs/2209.10652) | Foundational proof that distinct features coexist at non-orthogonal angles. Motivates the question of whether L3 coherence and L7 relevance are the same or orthogonal directions. |
| `shai_2024_belief_state_geometry_residual_stream.pdf` | **Transformers Represent Belief State Geometry** in Their Residual Stream | [2405.15943](https://arxiv.org/abs/2405.15943) | Shows residual stream linearly encodes full belief-state geometry across layers. Establishes that coherence and relevance can be simultaneously represented at different layers. |
| `engels_2024_not_all_features_one_dimensional.pdf` | **Not All Language Model Features Are Linear** | [2405.14860](https://arxiv.org/abs/2405.14860) | Demonstrates some features are irreducibly multi-dimensional. Adversarial check on assuming coherence and relevance are both clean linear probes. |

*Note: Marks & Tegmark 2023 (2310.06824) and Zou et al. 2023 (2310.01405) also directly relevant — already in* `steering/`.

---

## knowledge_conflict/  — Q6: Instruction vs Retrieved Context Conflict

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `zhao_2024_residual_stream_knowledge_conflicts.pdf` | **Analysing the Residual Stream** Under Knowledge Conflicts | [2410.16090](https://arxiv.org/abs/2410.16090) | Probes residual stream at intermediate layers during parametric-vs-contextual conflict; finds a detectable skewness signal before token generation. Closest existing work to Q6. |
| `zhang_2026_simulated_adoption_conflict_resolution.pdf` | **Simulated Adoption**: Decoupling Magnitude and Direction in LLM Conflict Resolution | [2602.04918](https://arxiv.org/abs/2602.04918) | Layer-wise geometric analysis of conflict resolution via orthogonal interference vectors. Direct precedent for Q6's residual-stream geometry approach. |
| `wang_2025_when_truth_is_overridden_sycophancy.pdf` | **When Truth Is Overridden**: Internal Origins of Sycophancy | [2508.02087](https://arxiv.org/abs/2508.02087) | Mechanistic account of sycophancy — late-layer output preference shift and representational divergence. Identifies the layer range where instruction pressure overrides knowledge. |
| `xie_2023_adaptive_chameleon_stubborn_sloth.pdf` | **Adaptive Chameleon or Stubborn Sloth**: LLM Behavior in Knowledge Conflicts | [2305.13300](https://arxiv.org/abs/2305.13300) | Behavioral ground truth for when LLMs adopt conflicting external evidence. Calibration baseline for Q6 residual-stream experiments. |
| `wu_2024_clasheval_tug_of_war.pdf` | **ClashEval**: Quantifying the Tug-of-War Between Internal Prior and External Evidence | [2404.10198](https://arxiv.org/abs/2404.10198) | Benchmarks parametric-vs-contextual conflict at scale (>60% override rate). Dataset and behavioral baseline for Q6. |

---

## circuit_formation/  — Q3 Extension: Grounding Circuit Formation During Training

| File | Paper | arXiv | Relevance |
|------|-------|-------|-----------|
| `olsson_2022_induction_heads_icl.pdf` | **In-Context Learning and Induction Heads** | [2209.11895](https://arxiv.org/abs/2209.11895) | Documents abrupt phase change (~2.5–5B tokens) when induction heads form. Canonical template for studying circuit formation via checkpoint analysis. |
| `nanda_2023_progress_measures_grokking.pdf` | **Progress Measures for Grokking** via Mechanistic Interpretability | [2301.05217](https://arxiv.org/abs/2301.05217) | Defines gradient-step-level progress measures decomposing training into memorization → circuit formation → cleanup. Methodological blueprint for Q3. |
| `singh_2024_what_needs_to_go_right_induction_head.pdf` | **What Needs to Go Right for an Induction Head?** | [2404.07129](https://arxiv.org/abs/2404.07129) | Isolates three sub-circuits that must co-emerge for an induction head to form. Applicable to studying RAG grounding circuit prerequisites. |
| `hoffmann_2023_eureka_moments_transformers.pdf` | **Eureka-Moments in Transformers**: Multi-Step Tasks | [2310.12956](https://arxiv.org/abs/2310.12956) | Characterizes training plateau followed by abrupt circuit acquisition traced to softmax saturation. Explains why grounding circuits can take unexpectedly many steps to form. |
| `meng_2022_rome_locating_editing_factual.pdf` | **ROME**: Locating and Editing Factual Associations in GPT | [2202.05262](https://arxiv.org/abs/2202.05262) | Causal tracing across checkpoints to localize factual associations in mid-layer FFNs. Reusable framework for asking at which gradient step the L0/P2 commitment point emerges. |
