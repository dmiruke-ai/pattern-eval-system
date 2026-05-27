# PAPERS — Interpretability Literature for pattern-eval-system

Downloaded: 2026-05-26  
Total: 15 papers across 6 topics  
Purpose: Inform new experiments extending Q1 / Q2 / Q3 of the RAG-grounding mechanistic interpretability research.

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
