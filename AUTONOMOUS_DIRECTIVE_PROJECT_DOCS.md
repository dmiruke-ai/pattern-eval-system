# Autonomous Execution Directive — Project-Wide Documentation

**Date created**: 2026-05-31
**Output**: `docs/PROJECT_DOCUMENTATION.md` — one authoritative reference file
that maps every major feature to the code that implements it.
**Constraint**: documentation only. No logic changes.

---

## What "done" means

1. `docs/PROJECT_DOCUMENTATION.md` exists and contains all sections listed below.
2. Every section that describes a component includes at least one
   `file.py → ClassName.method_name()` citation.
3. Every ASCII diagram renders correctly in a monospace font (no broken box edges).
4. `git diff --stat HEAD` shows only `docs/PROJECT_DOCUMENTATION.md` added
   (plus any intermediate commits for safety).

---

## Document structure

Create `docs/PROJECT_DOCUMENTATION.md` with exactly these sections, in this order.

---

### Section 1 — System Overview

**Title**: `# Pattern-Based Design & Evaluation System`

One paragraph: what the system does and its core philosophy
(`Problem → Pattern Retrieval → Pattern Composition → Evaluation → Refinement`).

Then the top-level pipeline ASCII diagram:

```
┌──────────────────────────────────────────────────────────────────┐
│                        Design Request                            │
│              api/pattern_system.py · DesignRequest               │
└─────────────────────────────┬────────────────────────────────────┘
                              │
              ┌───────────────▼───────────────┐
              │       Pattern Retrieval        │
              │  retrieval/pattern_retrieval.py│
              │  PatternRetriever.retrieve()   │
              │                               │
              │  ┌─ keyword search (default)  │
              │  └─ semantic search (ChromaDB)│
              │     semantic_retriever.py     │
              └───────────────┬───────────────┘
                              │  List[RetrievedPattern]
              ┌───────────────▼───────────────┐
              │      Pattern Composition       │
              │  composition/graph_composer.py │
              │  GraphComposer.compose()       │
              │                               │
              │  strategies:                  │
              │  ┌─ SEQUENTIAL                │
              │  ├─ PARALLEL                  │
              │  ├─ HIERARCHICAL              │
              │  └─ LAYERED                   │
              └───────────────┬───────────────┘
                              │  CompositionGraph
              ┌───────────────▼───────────────┐
              │          Evaluation            │
              │  evaluation/evaluator.py       │
              │  PatternEvaluator              │
              │  .evaluate_composition()       │
              │                               │
              │  checks:                      │
              │  ┌─ missing components        │
              │  ├─ constraint coverage       │
              │  ├─ failure-mode awareness    │
              │  └─ graph validity            │
              └───────────────┬───────────────┘
                              │  EvaluationResult
              ┌───────────────▼───────────────┐
              │         Design Response        │
              │  api/pattern_system.py         │
              │  DesignResponse (JSON)         │
              └───────────────────────────────┘
```

---

### Section 2 — Package Map

**Title**: `## Package Map`

A table listing every package and its single-sentence role:

| Package | Role |
|---------|------|
| `api/` | Top-level orchestrator — assembles all layers into a single `design()` call |
| `patterns/` | Schema definitions and the pattern library JSON (21 patterns) |
| `retrieval/` | Keyword and semantic pattern retrieval |
| `composition/` | Graph-based pattern composition with 4 strategies |
| `evaluation/` | Aegis-style scoring and issue detection |
| `llm/` | LLM client abstraction (Ollama, Claude, OpenAI, HuggingFace) |
| `interpretability/` | Behavioral, mechanistic, and hook-based analysis |
| `experiments/` | Research scripts for Q1/Q2/Q3 interpretability questions |
| `dashboard/` | Streamlit web UI for exploring results |
| `tests/` | pytest suite covering pipeline, shapes, and behavioral properties |
| `scripts/` | Standalone utilities (PDF report generator) |

Then an ASCII package dependency diagram showing what imports what:

```
api/pattern_system.py
 ├── retrieval/pattern_retrieval.py
 │    ├── patterns/schema.py
 │    └── retrieval/semantic_retriever.py
 │         └── (chromadb — optional)
 ├── composition/graph_composer.py
 │    ├── patterns/schema.py
 │    └── (networkx)
 ├── evaluation/evaluator.py
 │    ├── patterns/schema.py
 │    └── llm/ (suggestions, optional)
 └── llm/
      ├── base_client.py
      ├── config.py  ──────────────── reads config/llm_config.yaml
      ├── hf_local_client.py          (transformer_lens, torch)
      ├── hf_quantized_client.py      (bitsandbytes, torch)
      ├── ollama_client.py
      ├── claude_cli_client.py
      └── openai_client.py
```

---

### Section 3 — Core Data Schemas

**Title**: `## Core Data Schemas`

Show the key dataclasses/Pydantic models and how they flow through the pipeline.
For each, show: defined in, fields, and which layer produces/consumes it.

```
patterns/schema.py
┌──────────────────────────────────────────────────┐
│  Pattern                                         │
│  ─────────────────────────────────────────────   │
│  id, name, problem_type                          │
│  components: List[str]                           │
│  relationships: List[Dict]                       │
│  constraints: List[str]                          │
│  failure_modes: List[str]                        │
│  tradeoffs: List[str]                            │
│  implementations: PatternImplementation          │
│    └── python, go, typescript: str               │
└──────────────────────────────────────────────────┘
        │ stored in
        ▼
┌──────────────────────────────────────────────────┐
│  PatternLibrary                                  │
│  patterns/pattern_library.json  (21 patterns)    │
│  PatternLibrary.load() / .save()                 │
│  PatternLibrary.get_pattern(id)                  │
│  PatternLibrary.find_by_problem_type(type)       │
└──────────────────────────────────────────────────┘
```

```
api/pattern_system.py
┌──────────────────────────────────────────────────┐
│  DesignRequest                                   │
│  ─────────────────────────────────────────────   │
│  problem: str          ← user input              │
│  context: str          ← optional constraints    │
│  max_patterns: int     ← retrieval limit         │
└─────────────────┬────────────────────────────────┘
                  │ drives
                  ▼
┌──────────────────────────────────────────────────┐
│  DesignResponse                                  │
│  ─────────────────────────────────────────────   │
│  problem: str                                    │
│  retrieved_patterns: List[Dict]                  │
│  selected_patterns:  List[Dict]                  │
│  composition:        Dict  (nodes, edges, ...)   │
│  evaluation:         Dict  (score, issues, ...)  │
└──────────────────────────────────────────────────┘
```

---

### Section 4 — Feature-to-Code Map

**Title**: `## Feature-to-Code Map`

This is the core of the document. For every named feature of the system,
state which file, class, and method implements it.

Format each entry as:

```
### Feature Name
File: `path/to/file.py`
Implemented by: `ClassName.method_name()`
Calls into: [other methods this delegates to]
Brief: one sentence on what this code does.
```

Cover every feature in this list (add sub-items where helpful):

#### 4.1 Pattern Storage & Schema
- Pattern schema definition → `patterns/schema.py · Pattern` (dataclass)
- Pattern library load/save → `patterns/schema.py · PatternLibrary.load()`, `.save()`
- Pattern validation → `patterns/schema.py · Pattern.validate()`
- Sample pattern creation → `patterns/sample_patterns.py · create_*_pattern()` functions

#### 4.2 Pattern Retrieval
- Keyword retrieval → `retrieval/pattern_retrieval.py · PatternRetriever.retrieve()`
- Structured retrieval (returns scores + reasoning) → `PatternRetriever.retrieve_structured()`
- Semantic retrieval (embedding-based) → `retrieval/semantic_retriever.py · HybridRetriever.retrieve()`
- Embedding a pattern for vector search → `SemanticEmbedder.embed_pattern()`
- Vector store add/search → `VectorStore.add()`, `VectorStore.search()`
- LLM retrieval reasoning → `llm/prompt_templates.py · PromptTemplates.format_retrieval_reasoning()`

#### 4.3 Pattern Composition
- Main composition entry point → `composition/graph_composer.py · GraphComposer.compose()`
- Strategy selection (LLM-assisted) → `GraphComposer.suggest_strategy()`
- Compatibility checking → `PatternCompatibilityChecker.check_compatibility()`
- Dependency resolution (topological sort) → `DependencyResolver.resolve_dependencies()`
- Graph serialization → `CompositionGraph.to_json()`
- The 4 composition strategies → describe each briefly:
  - SEQUENTIAL: patterns linked in execution order
  - PARALLEL: independent patterns with no ordering constraint
  - HIERARCHICAL: one root pattern, others nested as children
  - LAYERED: patterns grouped in execution layers with cross-layer edges

#### 4.4 Evaluation
- Single-pattern evaluation → `evaluation/evaluator.py · PatternEvaluator.evaluate_pattern()`
- Composition evaluation (5 checks) → `PatternEvaluator.evaluate_composition()`
- Score calculation → `PatternEvaluator._calculate_score()`
- Risk assessment → `PatternEvaluator._assess_risk()`
- LLM improvement suggestions → `PatternEvaluator._generate_llm_suggestions()`
- Suggestion prompt formatting → `llm/prompt_templates.py · PromptTemplates.format_evaluation_suggestions()`

#### 4.5 LLM Client Layer
Show the client hierarchy as ASCII, then map each client to its file:

```
BaseLLMClient          llm/base_client.py
├── OllamaClient       llm/ollama_client.py       local Ollama server
├── ClaudeCliClient    llm/claude_cli_client.py   Claude API via subprocess
├── OpenAIClient       llm/openai_client.py       OpenAI-compatible endpoint
├── HFLocalClient      llm/hf_local_client.py     TransformerLens (GPU, mech-interp)
└── HFQuantizedClient  llm/hf_quantized_client.py bitsandbytes int4 (inference only)
```

- Client selection by integration point → `llm/config.py · get_llm_client_for()`
- LLM response caching (diskcache) → `llm/llm_cache.py · LLMCache.get()`, `.set()`
- Cache key generation → `LLMCache.get_cache_key()`
- Config file parsing → `llm/config.py · LLMConfigManager` reads `config/llm_config.yaml`

#### 4.6 Mechanistic Interpretability — Activation Patching (Q1)
- Activation patching over all (layer × position) pairs → `llm/hf_local_client.py · HFLocalClient.activation_patch()`
- Sequential patching (one pass per cell) → `HFLocalClient._activation_patch_sequential()`
- Batched patching (one pass per layer) → `HFLocalClient._activation_patch_batched()`
- Main Q1 experiment → `experiments/q1_activation_patching.py · run_q1()`
- Position-specific vs content-specific control → `experiments/q1_control.py · run_q1_control()`
- Per-head attribution → `experiments/q1_head_decomp.py · run_head_decomp()`
- MLP vs attention decomposition → `experiments/q1_mlp_producer.py · main()`
- Path patching (L1/last anomaly) → `experiments/q1_path_patch.py · run_path_patch()`
- Scale comparison (160m vs 410m) → `experiments/q1_b_compare.py · layer_max_compare()`
- Logit lens (belief formation) → `llm/hf_local_client.py · HFLocalClient.logit_lens()`
  and `experiments/q1_logit_lens.py · run_logit_lens()`

#### 4.7 Mechanistic Interpretability — Grounding Probe (Q2)
- Dataset construction (grounded vs garbled, length-matched) → `experiments/q2_build_dataset_lenmatched.py · main()`
- Activation collection (resid_pre at last token) → `experiments/q2_collect_activations.py · main()`
  uses `llm/hf_local_client.py · HFLocalClient.get_activations()`
- Per-layer logistic-regression probe training → `experiments/q2_train_probes.py · train_and_score_one_layer()`
  uses `interpretability/probing_classifiers.py · LinearProbe.train()`
- Steering vector extraction and application → `experiments/q2_steer.py · train_probe()`, `run_steering()`
- Steerability + decodability analysis → `experiments/q2_steerability_decodability.py · run_steer_decode()`
- Coherent-but-irrelevant probe test → `experiments/q2_coherent_irrelevant.py · main()`
- FFN vs attention decomposition → `experiments/q2_ffn_attn_decomp.py · run_decomp()`

#### 4.8 Mechanistic Interpretability — CoT Faithfulness (Q3)
- Full 7-test CoT faithfulness battery → `experiments/q3_cot_faithfulness.py · main()`
- Direct vs CoT logit difference → `q3_cot_faithfulness.py · logit_diff()`
- Truncation test (does CoT length matter?) → `q3_cot_faithfulness.py · build_cot_setup()`, `build_cot_final()`
- Retrieval swap test (proxy for coherent-but-irrelevant in Q3) → same script

#### 4.9 Interpretability Framework (library layer)
Show the 3-layer architecture:

```
interpretability/
├── behavioral_analyzer.py     Layer 1: what the model outputs
│   ├── HallucinationDetector  — are generated components in retrieved patterns?
│   ├── SycophancyScorer       — does model agree regardless of query valence?
│   └── ConstraintValidator    — are constraints satisfied in output?
│
├── mechanistic_analyzer.py    Layer 2: what happens inside the model
│   ├── AttentionExtractor     — per-head attention patterns
│   ├── TokenAttributor        — Captum-based token attribution
│   └── MechanisticAnalyzer    — orchestrates extraction + attribution
│
├── probing_classifiers.py     Layer 2 (probing)
│   ├── LinearProbe            — logistic regression on residual stream
│   └── ProbingAnalyzer        — multi-concept probe runner
│
├── model_steering.py          Layer 2 (steering)
│   └── ModelSteering          — extract and apply steering vectors
│
├── interpretability_hooks.py  Layer 3: integration into the pipeline
│   └── InterpretabilityHooks  — 4 hook points wired into api/pattern_system.py
│       ├── on_retrieval_complete()
│       ├── on_selection_complete()
│       ├── on_composition_complete()
│       └── on_evaluation_complete()
│
├── circuit_discovery.py       — identifies computational subgraphs
├── cot_faithfulness.py        — library version of Q3 tests
├── faithfulness_metrics.py    — ROAR, stability, sparsity, simulatability
├── perturbation_analyzer.py   — feature ablation + masking studies
├── sparse_autoencoder.py      — SAE for monosemantic feature extraction
└── tuned_lens.py              — tuned lens for layer-by-layer prediction
```

For each of the 7 named files, add one sentence on what its key class does
and which public method is the main entry point.

#### 4.10 API Orchestrator
- Main design entry point → `api/pattern_system.py · PatternBasedDesignSystem.design()`
- Internal pattern selection (score threshold + LLM reasoning) → `PatternBasedDesignSystem._select_patterns()`
- Constraint validation (deterministic + LLM) → `PatternBasedDesignSystem._check_constraints()`, `_check_constraints_llm()`
- Composition justification (LLM-generated) → `PatternBasedDesignSystem._generate_justification()`
- Design explanation (natural language) → `PatternBasedDesignSystem.explain_design()`

#### 4.11 Dashboard
- Pattern system dashboard (scores, compositions, LLM cache) → `dashboard/app.py`
  - Score gauge chart → `create_score_gauge()`
  - Composition graph visualisation → `create_composition_graph_viz()`
  - Overview, retrieval, composition pages → `show_overview_page()`, etc.
- Interpretability dashboard (attention, probes, circuits) → `dashboard/interpretability_app.py`
  - Layer heatmap → `create_layer_heatmap()`
  - Attention head grid → `create_attention_head_grid()`
  - Reasoning trace → `create_reasoning_trace_viz()`

#### 4.12 Experiment Framework
- A/B experiment runner with statistical significance → `experiments/experiment_runner.py · ExperimentRunner.run()`
- Hallucination detection experiment → `HallucinationExperiment.create_test_cases()`
- Constraint adherence experiment → `ConstraintExperiment.create_test_cases()`
- Sycophancy detection experiment → `SycophancyExperiment.create_test_cases()`

#### 4.13 Tests
Show which test file covers which component:

| Test file | Covers |
|-----------|--------|
| `tests/test_pipeline.py` | end-to-end: library → retrieval → composition → evaluation |
| `tests/test_behavioral.py` | `BehavioralAnalyzer` hallucination + sycophancy |
| `tests/test_hf_client.py` | `HFLocalClient` generate, activations, logit lens, patching |
| `tests/test_q1_shapes.py` | Q1 output JSON schema validation |
| `tests/test_q2_shapes.py` | Q2 dataset + activations + probe results schema |
| `tests/test_q3_shapes.py` | Q3 CoT faithfulness output schema |

---

### Section 5 — Data Flow: End-to-End Example

**Title**: `## Data Flow: End-to-End Example`

Walk through one concrete call to `PatternBasedDesignSystem.design()`, showing
what data exists at each step and which function produced it. Use a numbered
flow with code snippets for the key types at each boundary:

```
1. User calls design(DesignRequest(problem="build a resilient API client"))
   └── api/pattern_system.py · PatternBasedDesignSystem.design()

2. Retrieval
   └── retrieval/pattern_retrieval.py · PatternRetriever.retrieve()
       returns: [RetrievalResult(pattern=CircuitBreaker, score=0.91),
                 RetrievalResult(pattern=RetryBackoff,   score=0.88), ...]

3. Pattern selection + LLM reasoning
   └── api/pattern_system.py · _select_patterns()
       returns: [Pattern(circuit_breaker), Pattern(retry_exponential_backoff)]

4. Composition
   └── composition/graph_composer.py · GraphComposer.compose()
       returns: CompositionGraph(
           nodes=[{id:"circuit_breaker",...}, {id:"retry",...}],
           edges=[{from:"retry", to:"circuit_breaker"}],
           strategy=SEQUENTIAL
       )

5. Evaluation
   └── evaluation/evaluator.py · PatternEvaluator.evaluate_composition()
       returns: EvaluationResult(score=0.82, risk_level=MEDIUM,
                    issues=[Issue(KNOWN_FAILURE_MODE, medium, ...)])

6. Response assembly
   └── api/pattern_system.py · design()
       returns: DesignResponse(score=0.82, ...)
```

---

### Section 6 — Configuration

**Title**: `## Configuration`

- LLM provider selection → `config/llm_config.yaml` parsed by `llm/config.py · LLMConfigManager`
- Integration point mapping (which LLM call goes to which provider) → same file, `integration_points` section
- Pattern library location → `patterns/pattern_library.json` (hard-coded path, loaded by `PatternLibrary.load()`)
- Cache directory → `.llm_cache/` for LLM responses, `.chroma_*/` for ChromaDB vectors
- GPU/CPU selection → automatic in `llm/hf_local_client.py · HFLocalClient._load_model()` via `torch.cuda.is_available()`

---

### Section 7 — Running the System

**Title**: `## Running the System`

List every runnable entry point with its command and what it does:

```bash
# Full pipeline demo
python3 run_full_demo.py

# Individual layers
python3 patterns/sample_patterns.py        # generate pattern library
python3 retrieval/pattern_retrieval.py     # test keyword retrieval
python3 evaluation/evaluator.py            # test evaluation

# API orchestrator
python3 api/pattern_system.py

# Dashboard
streamlit run dashboard/app.py             # http://localhost:8501
streamlit run dashboard/interpretability_app.py

# Research experiments (requires .venv_gpu + GPU for 1.4b+)
python3 experiments/q1_activation_patching.py
python3 experiments/q2_build_dataset_lenmatched.py
python3 experiments/q2_collect_activations.py
python3 experiments/q2_train_probes.py
python3 experiments/q2_coherent_irrelevant.py
python3 experiments/q3_cot_faithfulness.py

# Test suite
pytest tests/
```

---

## Writing standards for this document

- Every code citation uses backtick-path · ClassName.method() format, e.g.
  `retrieval/pattern_retrieval.py · PatternRetriever.retrieve()`
- ASCII diagrams use box-drawing characters (┌ ─ ┐ │ └ ┘ ├ ┤ ┬ ┴ ┼ ▼ ▶)
  or plain ASCII (-->, |, +) if box-drawing causes rendering issues — be consistent
- No prose longer than 4 sentences per sub-section — this is a reference, not a tutorial
- Do not copy docstrings verbatim — synthesise into reference format
- Do not invent behaviour — read the source before writing a citation

---

## Execution steps

1. `mkdir -p docs` (if it doesn't exist)
2. Read the key files before writing each section — do not write from memory:
   - Section 3: read `patterns/schema.py`, `api/pattern_system.py`
   - Section 4.2: read `retrieval/pattern_retrieval.py`, `retrieval/semantic_retriever.py`
   - Section 4.3: read `composition/graph_composer.py`
   - Section 4.4: read `evaluation/evaluator.py`
   - Section 4.5: read `llm/base_client.py`, `llm/config.py`
   - Section 4.6–4.8: read relevant experiment scripts
   - Section 4.9: read `interpretability/interpretability_hooks.py`,
     `interpretability/probing_classifiers.py`, `interpretability/behavioral_analyzer.py`
   - Section 4.10: read `api/pattern_system.py`
3. Write sections in order 1 → 7.
4. After writing, verify: does every code citation in Section 4 match an actual
   function/class that exists in the codebase? Run:
   ```bash
   grep -r "PatternRetriever\|GraphComposer\|PatternEvaluator" --include="*.py" -l
   ```
   to confirm key class names are correct.
5. Commit:
   ```bash
   git add docs/PROJECT_DOCUMENTATION.md
   git commit -m "Add project-wide documentation with architecture diagrams and feature-to-code map

   Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
   ```
   Push via `bash scripts/code-push.sh mirdattamir/pattern-eval-system`

---

## Stop conditions

- If a section's cited code cannot be found after reading the file, write
  `[TODO: verify — could not locate in source]` and continue rather than guessing.
- If the document exceeds ~600 lines, that is expected and acceptable.
- Do not split into multiple files — one file is the requirement.
