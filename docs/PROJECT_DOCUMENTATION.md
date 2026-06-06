# Pattern-Based Design & Evaluation System — Project Documentation

> Generated 2026-05-31. All code citations use the format `path/to/file.py · ClassName.method_name()`.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Package Map](#2-package-map)
3. [Core Data Schemas](#3-core-data-schemas)
4. [Feature-to-Code Map](#4-feature-to-code-map)
5. [Data Flow: End-to-End Example](#5-data-flow-end-to-end-example)
6. [Configuration Reference](#6-configuration-reference)
7. [Running the System](#7-running-the-system)
8. [Interpretability Theory and Tools](#8-interpretability-theory-and-tools)
9. [RAG Core: pattern_library.json, pattern_retrieval.py, pattern_system.py](#9-rag-core-pattern_libraryjson-pattern_retrievalpy-pattern_systempy)

---

## 1. System Overview

The system implements **pattern-aware design**: it retrieves existing software design patterns, composes them into a multi-pattern design graph, evaluates the composition, and (optionally) produces an interpretability report over the whole workflow. LLMs are integrated at four named integration points but are never used to invent patterns.

```
User problem string
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│  API Orchestrator                                                 │
│  api/pattern_system.py · PatternBasedDesignSystem.design()        │
│                                                                   │
│  ┌────────────────┐    ┌────────────────┐    ┌─────────────────┐ │
│  │  1. RETRIEVAL  │    │  2. SELECTION  │    │ 3. COMPOSITION  │ │
│  │                │    │                │    │                 │ │
│  │ retrieval/     │───▶│ api/pattern_   │───▶│ composition/    │ │
│  │ pattern_       │    │ system.py ·    │    │ graph_composer  │ │
│  │ retrieval.py · │    │ _select_       │    │ .py ·           │ │
│  │ PatternRetriever│    │ patterns()    │    │ GraphComposer   │ │
│  │ .retrieve()    │    │                │    │ .compose()      │ │
│  │                │    │  LLM: constraint│    │                 │ │
│  │ OR             │    │  validation    │    │  LLM: strategy  │ │
│  │ retrieval/     │    │  (optional)    │    │  selection      │ │
│  │ semantic_      │    │                │    │  (optional)     │ │
│  │ retriever.py · │    └────────────────┘    └─────────────────┘ │
│  │ HybridRetriever│                                    │          │
│  │ .retrieve()    │                                    ▼          │
│  │                │    ┌────────────────────────────────────────┐ │
│  │  LLM: retrieval│    │  4. EVALUATION                         │ │
│  │  reasoning     │    │                                        │ │
│  │  (optional)    │    │  evaluation/evaluator.py ·             │ │
│  └────────────────┘    │  PatternEvaluator.evaluate_composition()│ │
│                        │                                        │ │
│                        │  LLM: improvement suggestions          │ │
│                        │  (optional)                            │ │
│                        └────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────┐
│  DesignResponse (structured JSON)  │
│  api/pattern_system.py             │
└────────────────────────────────────┘
        │                  │
        ▼                  ▼
┌──────────────┐  ┌────────────────────────────────┐
│  Dashboard   │  │  Interpretability Hooks         │
│              │  │  interpretability/              │
│  dashboard/  │  │  interpretability_hooks.py ·    │
│  app.py      │  │  InterpretabilityHooks          │
│  dashboard/  │  │                                 │
│  interpreta- │  │  4 hook points:                 │
│  bility_     │  │  on_retrieval_complete()        │
│  app.py      │  │  on_selection_complete()        │
└──────────────┘  │  on_composition_complete()      │
                  │  on_evaluation_complete()       │
                  └────────────────────────────────┘
```

**Supporting layers** (always present):

- `patterns/schema.py · PatternLibrary` — the static pattern store (21 patterns in JSON)
- `llm/` — provider-agnostic LLM client layer with disk-based caching
- `experiments/` — standalone research scripts (Q1/Q2/Q3 mechanistic interpretability)
- `tests/` — pytest suite covering shapes, pipeline, and behavioural correctness

---

## 2. Package Map

### Package Table

| Package | Key Classes | Purpose |
|---------|-------------|---------|
| `api/` | `PatternBasedDesignSystem`, `DesignRequest`, `DesignResponse` | Main orchestrator — wires all layers together |
| `patterns/` | `Pattern`, `PatternLibrary`, `PatternImplementation`, `ProblemType` | Schema validation and JSON persistence for the pattern library |
| `retrieval/` | `PatternRetriever`, `RetrievalResult` | Keyword (Jaccard) retrieval |
| `retrieval/` | `HybridRetriever`, `SemanticEmbedder`, `VectorStore` | Semantic + keyword hybrid retrieval; optional ChromaDB backend |
| `composition/` | `GraphComposer`, `CompositionGraph`, `CompositionNode`, `CompositionEdge` | NetworkX-based graph composition with 4 strategies |
| `composition/` | `PatternCompatibilityChecker`, `DependencyResolver`, `CompositionStrategy` | Compatibility checking, dependency resolution, strategy enum |
| `evaluation/` | `PatternEvaluator`, `EvaluationResult`, `Issue`, `RiskLevel`, `DesignComposition` | Aegis-style scoring (completeness, constraints, failure modes) |
| `llm/` | `BaseLLMClient`, `LLMConfig`, `LLMResponse`, `LLMCache` | Abstract LLM interface + disk cache |
| `llm/` | `HFLocalClient`, `HFQuantizedClient` | TransformerLens-backed clients for interpretability research |
| `llm/` | `OllamaClient`, `ClaudeCliClient`, `OpenAIClient` | Provider implementations |
| `llm/` | `LLMConfigManager`, `PromptTemplates` | YAML config loading, prompt formatting |
| `interpretability/` | `BehavioralAnalyzer`, `MechanisticAnalyzer`, `InterpretabilityHooks` | Three-layer analysis framework |
| `interpretability/` | `LinearProbe`, `ProbingAnalyzer` | Linear probing classifiers on layer activations |
| `interpretability/` | `ModelSteering`, `CircuitDiscoverer`, `TunedLens` | Steering vectors, circuit discovery, tuned lens |
| `interpretability/` | `CoTFaithfulnessAnalyzer`, `FaithfulnessValidator`, `PerturbationAnalyzer` | Q3 faithfulness analysis |
| `interpretability/` | `EmbeddingSAE` | Sparse autoencoder for embedding decomposition |
| `experiments/` | `q1_activation_patching`, `q2_coherent_irrelevant`, `q3_cot_faithfulness` | Research experiment scripts |
| `dashboard/` | `app.py`, `interpretability_app.py` | Streamlit dashboards |
| `tests/` | `test_pipeline.py`, `test_behavioral.py`, `test_hf_client.py`, `test_q{1,2,3}_shapes.py` | pytest suite |

### Import Dependency Tree

```
api/pattern_system.py
├── patterns/schema.py
│   └── (stdlib: json, dataclasses, enum)
├── retrieval/pattern_retrieval.py
│   └── patterns/schema.py
├── evaluation/evaluator.py
│   ├── patterns/schema.py
│   └── llm/  (optional)
│       ├── llm/config.py
│       │   ├── llm/base_client.py
│       │   ├── llm/ollama_client.py
│       │   ├── llm/claude_cli_client.py
│       │   └── llm/openai_client.py
│       └── llm/prompt_templates.py
└── llm/  (optional, same subtree)

retrieval/semantic_retriever.py
├── patterns/schema.py
├── llm/  (optional)
├── sentence_transformers  (optional)
└── chromadb  (optional)

composition/graph_composer.py
├── patterns/schema.py
├── llm/  (optional)
└── networkx  (optional)

interpretability/interpretability_hooks.py
├── patterns/schema.py
├── interpretability/behavioral_analyzer.py
├── interpretability/mechanistic_analyzer.py
└── llm/hf_local_client.py  (optional)

interpretability/probing_classifiers.py
├── sklearn  (optional)
└── transformer_lens  (optional)

experiments/q1_activation_patching.py
├── llm/hf_local_client.py
│   ├── llm/base_client.py
│   └── transformer_lens.HookedTransformer
└── llm/base_client.py

experiments/q3_cot_faithfulness.py
├── experiments/q1_activation_patching.py
├── llm/hf_local_client.py
└── interpretability/cot_faithfulness.py

dashboard/app.py
└── (all of the above via sys.path manipulation)
```

---

## 3. Core Data Schemas

### `Pattern` — `patterns/schema.py · Pattern`

```
┌─────────────────────────────────────────────────────────┐
│  Pattern  (dataclass)                                   │
├─────────────────────────────────────────────────────────┤
│  id               : str           (unique)              │
│  name             : str                                 │
│  problem_type     : str           (ProblemType enum)    │
│  components       : List[str]     (min 1, required)     │
│  relationships    : List[Dict]    [{from, to, type}]    │
│  constraints      : List[str]                           │
│  failure_modes    : List[str]     (required by validate)│
│  tradeoffs        : List[str]                           │
│  implementations  : PatternImplementation               │
│  metadata         : Dict          (tags, use_cases …)   │
├─────────────────────────────────────────────────────────┤
│  methods:                                               │
│    to_dict() → Dict                                     │
│    to_json() → str                                      │
│    from_dict(data) → Pattern       [classmethod]        │
│    validate() → (bool, List[str])                       │
└─────────────────────────────────────────────────────────┘
         │ contained in
         ▼
┌─────────────────────────────────────────────────────────┐
│  PatternLibrary  (dataclass)                            │
├─────────────────────────────────────────────────────────┤
│  patterns : List[Pattern]                               │
├─────────────────────────────────────────────────────────┤
│  methods:                                               │
│    add_pattern(p)                                       │
│    get_pattern(id) → Optional[Pattern]                  │
│    find_by_problem_type(t) → List[Pattern]              │
│    save(filepath)                                       │
│    load(filepath) → PatternLibrary   [classmethod]      │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  PatternImplementation  (dataclass)                     │
├─────────────────────────────────────────────────────────┤
│  python     : Optional[str]                             │
│  go         : Optional[str]                             │
│  typescript : Optional[str]                             │
└─────────────────────────────────────────────────────────┘
```

### `DesignRequest` / `DesignResponse` — `api/pattern_system.py`

```
┌──────────────────────────────────────────────────┐
│  DesignRequest  (dataclass)                      │
├──────────────────────────────────────────────────┤
│  problem_description : str                       │
│  constraints         : Optional[List[str]]       │
│  max_patterns        : int  (default 3)          │
└──────────────────────────────────────────────────┘
        │ produces
        ▼
┌──────────────────────────────────────────────────┐
│  DesignResponse  (dataclass)                     │
├──────────────────────────────────────────────────┤
│  problem             : str                       │
│  retrieved_patterns  : List[Dict]                │
│    {id, name, score, reasoning}                  │
│  selected_patterns   : List[Dict]                │
│    {id, name, problem_type, score}               │
│  rejected_patterns   : List[Dict]                │
│    {id, name, reason}                            │
│  composition         : Optional[Dict]            │
│    {nodes, edges, justification}                 │
│  evaluation          : Dict                      │
│    {score, issues, suggestions, risk_level}      │
│  reasoning           : str                       │
└──────────────────────────────────────────────────┘
```

### `EvaluationResult` — `evaluation/evaluator.py`

```
┌──────────────────────────────────────────────────────────────────┐
│  EvaluationResult  (dataclass)                                   │
├──────────────────────────────────────────────────────────────────┤
│  score      : float      [0.0–1.0]                               │
│  issues     : List[Issue]                                        │
│  suggestions: List[str]                                          │
│  risk_level : RiskLevel  (LOW|MEDIUM|HIGH|CRITICAL)              │
├──────────────────────────────────────────────────────────────────┤
│  Issue (nested dataclass):                                       │
│    type        : IssueType                                       │
│    severity    : str  (low|medium|high|critical)                 │
│    description : str                                             │
│    component   : Optional[str]  (pattern id)                     │
│    suggestion  : Optional[str]                                   │
└──────────────────────────────────────────────────────────────────┘

Severity weights: low=0.05, medium=0.15, high=0.30, critical=0.50
score = max(0.0, 1.0 − Σ severity_weights)

Risk thresholds:
  CRITICAL → any critical issue
  HIGH     → ≥2 high issues
  MEDIUM   → ≥1 high OR ≥3 medium issues
  LOW      → everything else
```

---

## 4. Feature-to-Code Map

### 4.1 Pattern Schema and Validation

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Define a pattern | `patterns/schema.py · Pattern` (dataclass) |
| Validate pattern completeness | `patterns/schema.py · Pattern.validate()` |
| Serialise pattern to JSON | `patterns/schema.py · Pattern.to_json()` |
| Deserialise from dict | `patterns/schema.py · Pattern.from_dict()` |
| Load/save pattern library | `patterns/schema.py · PatternLibrary.load()`, `PatternLibrary.save()` |
| Query by problem type | `patterns/schema.py · PatternLibrary.find_by_problem_type()` |

### 4.2 Pattern Retrieval

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Keyword (Jaccard) retrieval | `retrieval/pattern_retrieval.py · PatternRetriever.retrieve()` |
| Keyword retrieval internals | `retrieval/pattern_retrieval.py · PatternRetriever._retrieve_simple()` |
| Semantic (embedding) retrieval | `retrieval/pattern_retrieval.py · PatternRetriever._retrieve_semantic()` |
| Hybrid semantic + keyword retrieval | `retrieval/semantic_retriever.py · HybridRetriever.retrieve()` |
| Embed a pattern | `retrieval/semantic_retriever.py · SemanticEmbedder.embed_pattern()` |
| Vector store add/search | `retrieval/semantic_retriever.py · VectorStore.add()`, `VectorStore.search()` |
| LLM retrieval reasoning | `retrieval/semantic_retriever.py · HybridRetriever._generate_llm_reasoning()` |
| Structured retrieval response | `retrieval/pattern_retrieval.py · PatternRetriever.retrieve_structured()` |

### 4.3 Graph Composition

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Compose patterns into graph | `composition/graph_composer.py · GraphComposer.compose()` |
| LLM strategy selection | `composition/graph_composer.py · GraphComposer.suggest_strategy()` |
| Sequential composition | `composition/graph_composer.py · GraphComposer._compose_sequential()` |
| Parallel composition | `composition/graph_composer.py · GraphComposer._compose_parallel()` |
| Hierarchical composition | `composition/graph_composer.py · GraphComposer._compose_hierarchical()` |
| Layered composition | `composition/graph_composer.py · GraphComposer._compose_layered()` |
| Graph validation (cycle detection) | `composition/graph_composer.py · GraphComposer._validate_graph()` |
| Dependency resolution | `composition/graph_composer.py · DependencyResolver.resolve_dependencies()` |
| Compatibility checking | `composition/graph_composer.py · PatternCompatibilityChecker.check_compatibility()` |

### 4.4 Evaluation

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Evaluate single pattern | `evaluation/evaluator.py · PatternEvaluator.evaluate_pattern()` |
| Evaluate multi-pattern composition | `evaluation/evaluator.py · PatternEvaluator.evaluate_composition()` |
| Score calculation | `evaluation/evaluator.py · PatternEvaluator._calculate_score()` |
| Risk level assessment | `evaluation/evaluator.py · PatternEvaluator._assess_risk()` |
| LLM improvement suggestions | `evaluation/evaluator.py · PatternEvaluator._generate_llm_suggestions()` |

### 4.5 LLM Client Layer

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Abstract LLM interface | `llm/base_client.py · BaseLLMClient` (ABC) |
| Cached generation | `llm/base_client.py · BaseLLMClient.generate_with_cache()` |
| Disk cache | `llm/llm_cache.py · LLMCache` |
| YAML config loading | `llm/config.py · LLMConfigManager._load_config()` |
| Client factory | `llm/config.py · LLMConfigManager.create_client()` |
| Integration-point lookup | `llm/config.py · LLMConfigManager.get_client_for_integration_point()` |
| Prompt formatting | `llm/prompt_templates.py · PromptTemplates` |
| Ollama provider | `llm/ollama_client.py · OllamaClient.generate()` |
| Claude CLI provider | `llm/claude_cli_client.py · ClaudeCliClient.generate()` |
| OpenAI provider | `llm/openai_client.py · OpenAIClient.generate()` |
| TransformerLens provider (research) | `llm/hf_local_client.py · HFLocalClient` |
| Quantized HF provider | `llm/hf_quantized_client.py · HFQuantizedClient` |
| Model loading | `llm/hf_local_client.py · HFLocalClient._load_model()` |

### 4.6 Q1 — Activation Patching Experiment

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Activation patching driver | `experiments/q1_activation_patching.py` (module-level `main()`) |
| Activation patch API | `llm/hf_local_client.py · HFLocalClient.activation_patch()` |
| Logit lens trajectory | `experiments/q1_logit_lens.py` (module-level) |
| MLP-out patching | `experiments/q1_mlp_producer.py` (module-level) |
| Per-head attention decomposition | `experiments/q1_head_decomp.py` (module-level) |
| Comparison across model sizes | `experiments/q1_b_compare.py` (module-level) |
| Control (random token at P2) | `experiments/q1_control.py` (module-level) |
| Visualisation (heatmaps, profiles) | `experiments/q1_visualize.py`, `experiments/q1_visualize_extras.py` |

### 4.7 Q2 — Grounding Probe Experiment

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Build grounded + ablated dataset | `experiments/q2_build_dataset.py` (module-level) |
| Build length-matched grounded + garbled dataset | `experiments/q2_build_dataset_lenmatched.py` (module-level) |
| Collect resid_pre activations | `experiments/q2_collect_activations.py` (module-level) |
| Train per-layer LR probes | `experiments/q2_train_probes.py` (module-level) |
| Coherent-but-irrelevant test | `experiments/q2_coherent_irrelevant.py` (module-level) |
| Steering vector causal validation | `experiments/q2_steer.py` (module-level) |
| FFN vs attention decomposition | `experiments/q2_ffn_attn_decomp.py` (module-level) |
| Steerability-decodability matrix | `experiments/q2_steerability_decodability.py` (module-level) |
| Linear probe classes | `interpretability/probing_classifiers.py · LinearProbe`, `ProbingAnalyzer` |
| Steering vector API | `interpretability/model_steering.py · ModelSteering` |
| Activate collection API | `llm/hf_local_client.py · HFLocalClient.collect_activations()` |

### 4.8 Q3 — CoT Faithfulness Experiment

| Feature | File · ClassName.method() |
|---------|--------------------------|
| CoT faithfulness driver | `experiments/q3_cot_faithfulness.py` (module-level `main()`) |
| CoT faithfulness analyser | `interpretability/cot_faithfulness.py · CoTFaithfulnessAnalyzer` |
| Faithfulness validation | `interpretability/faithfulness_validation_demo.json` (demo results) |
| Faithfulness metrics | `interpretability/faithfulness_metrics.py · FaithfulnessValidator` |
| Perturbation analyser | `interpretability/perturbation_analyzer.py · PerturbationAnalyzer` |

### 4.9 Interpretability Hooks and Behavioral Analysis

| Feature | File · ClassName.method() |
|---------|--------------------------|
| Register workflow hooks | `interpretability/interpretability_hooks.py · InterpretabilityHooks.register_hook()` |
| Post-retrieval analysis | `interpretability/interpretability_hooks.py · InterpretabilityHooks.on_retrieval_complete()` |
| Post-selection analysis | `interpretability/interpretability_hooks.py · InterpretabilityHooks.on_selection_complete()` |
| Post-composition analysis | `interpretability/interpretability_hooks.py · InterpretabilityHooks.on_composition_complete()` |
| Post-evaluation analysis | `interpretability/interpretability_hooks.py · InterpretabilityHooks.on_evaluation_complete()` |
| Hallucination detection | `interpretability/behavioral_analyzer.py · BehavioralAnalyzer` |
| Sycophancy detection | `interpretability/behavioral_analyzer.py · BehavioralAnalyzer` |
| Mechanistic analysis (legacy) | `interpretability/mechanistic_analyzer.py · MechanisticAnalyzer.analyze()` |
| Mechanistic analysis (real activations) | `interpretability/interpretability_hooks.py · InterpretabilityHooks.run_mechanistic_analysis()` |
| Finalize interpretability report | `interpretability/interpretability_hooks.py · InterpretabilityHooks.finalize_report()` |
| Tuned lens | `interpretability/tuned_lens.py · TunedLens` |
| Sparse autoencoder | `interpretability/sparse_autoencoder.py · EmbeddingSAE` |
| Circuit discovery | `interpretability/circuit_discovery.py · CircuitDiscoverer` |

### 4.10 Full Orchestration

| Feature | File · ClassName.method() |
|---------|--------------------------|
| End-to-end design() call | `api/pattern_system.py · PatternBasedDesignSystem.design()` |
| Pattern selection with constraints | `api/pattern_system.py · PatternBasedDesignSystem._select_patterns()` |
| LLM constraint checking | `api/pattern_system.py · PatternBasedDesignSystem._check_constraints_llm()` |
| Design composition (simple) | `api/pattern_system.py · PatternBasedDesignSystem._compose_design()` |
| Human-readable explanation | `api/pattern_system.py · PatternBasedDesignSystem.explain_design()` |
| Full demo with all features | `run_full_demo.py` (module-level) |
| Dashboard launch | `dashboard/app.py` (Streamlit) |
| Interpretability dashboard | `dashboard/interpretability_app.py` (Streamlit) |

---

## 5. Data Flow: End-to-End Example

The following traces a single call to `PatternBasedDesignSystem.design()` — `api/pattern_system.py · PatternBasedDesignSystem.design()` — with `problem_description="Build a resilient API client that handles failures gracefully"` and `max_patterns=2`.

```
Step 0 — Initialization
  PatternBasedDesignSystem.__init__()
    PatternLibrary.load("patterns/pattern_library.json")
      → reads 21 Pattern objects into memory
    PatternRetriever(library, use_simple_matching=True)
    PatternEvaluator()
    get_llm_client_for('constraint_validation')
      → reads config/llm_config.yaml via LLMConfigManager._load_config()
      → creates OllamaClient or ClaudeCliClient depending on config

Step 1 — Retrieve (top_k = max_patterns * 2 = 4)
  PatternRetriever.retrieve(query, top_k=4)
    → _retrieve_simple(query, top_k=4, min_score=0.0)
      for each Pattern in library:
        _pattern_to_text(pattern) → "Circuit Breaker error_handling …"
        Jaccard(query_terms, pattern_terms) → score
      sort by score, return top 4 as List[RetrievalResult]
        e.g. [Circuit Breaker (0.21), Retry Backoff (0.19),
              Bulkhead (0.14), Rate Limiter (0.11)]

Step 2 — Select (max_patterns = 2)
  _select_patterns(retrieval_results, constraints=None, max_patterns=2)
    for each result:
      if constraints present:
        _check_constraints(pattern, constraints)
          → tries LLM path (generate_with_cache → OllamaClient.generate())
          → fallback: substring matching
      append to selected until len == max_patterns
    → selected = [Circuit Breaker, Retry Backoff]
    → rejected = [Bulkhead, Rate Limiter]
    → reasoning = "Selected 'Circuit Breaker': …; Selected 'Retry Backoff': …"

Step 3 — Compose design
  _compose_design(selected_patterns, problem_description)
    for each RetrievalResult (2 patterns):
      create pattern node (node_id = "pattern_0", "pattern_1")
      create component nodes (up to 2 per pattern)
      add "contains" edges pattern→component
    add "flows_to" edge pattern_0 → pattern_1
    _generate_justification(selected_patterns, problem)
      → plain-text string
    → DesignComposition(nodes=[...], edges=[...], justification=..., patterns_used=[...])

Step 4 — Evaluate
  PatternEvaluator.evaluate_composition(composition)
    Check 1: missing components
      all_components from patterns_used vs implemented_components in nodes
    Check 2: constraint coverage
      for each constraint in each pattern:
        heuristic: first-3-words in justification?
    Check 3: failure modes
      count failure modes, check "mitigation" in justification
    Check 4: pattern incompatibility
      all-distinct problem types + len > 3?
    Check 5: graph connectivity
      every edge references existing node?
    _calculate_score(issues) → score = max(0.0, 1.0 − Σweights)
    _assess_risk(issues)     → RiskLevel
    _generate_llm_suggestions() → LLM-augmented suggestions (optional)
    → EvaluationResult(score=0.70, risk_level=MEDIUM, issues=[...])

Step 5 — Build and return DesignResponse
  DesignResponse(
    problem="Build a resilient API client …",
    retrieved_patterns=[{id,name,score,reasoning} × 4],
    selected_patterns=[{id,name,problem_type,score} × 2],
    rejected_patterns=[{id,name,reason} × 2],
    composition={nodes, edges, justification},
    evaluation={score:0.70, risk_level:"medium", issues:[...], suggestions:[...]},
    reasoning="Selected 'Circuit Breaker': …"
  )
```

---

## 6. Configuration Reference

| File | Read by | Controls |
|------|---------|---------|
| `config/llm_config.yaml` | `llm/config.py · LLMConfigManager._load_config()` | Provider selection (ollama/claude_cli/openai/hf_local), model names, temperature, max_tokens, timeout, cache directory, integration point routing |
| `patterns/pattern_library.json` | `patterns/schema.py · PatternLibrary.load()` | All 21 design patterns with components, constraints, failure modes, implementations |
| `requirements.txt` | `pip install` | Core runtime dependencies (pydantic, networkx, sentence-transformers, ollama, diskcache, pyyaml, streamlit, plotly) |
| `requirements-lite.txt` | `pip install` | Minimal subset without ML dependencies |
| `requirements-dev.txt` | `pip install` | Dev/test extras (pytest, scikit-learn, transformer-lens, captum, bertviz) |
| `docker-compose.yml` | Docker | Service definitions for containerised runs |
| `Dockerfile` | Docker | Container image build instructions |
| `launch_dashboard.sh` | Shell | Auto-generates patterns if missing, then launches `streamlit run dashboard/app.py` |

### `config/llm_config.yaml` Key Fields

```yaml
default_provider: ollama          # provider used when no integration_point override

providers:
  ollama:
    models.primary: llama3.2:3b   # default model
  hf_local:
    model: EleutherAI/pythia-1.4b # TransformerLens model for research

integration_points:
  retrieval_reasoning:     { provider: ollama, model: llama3.2:3b }
  constraint_validation:   { provider: ollama, model: llama3.2:3b }
  composition_strategy:    { provider: ollama, model: llama3.2:3b }
  evaluation_suggestions:  { provider: claude_cli, model: claude-sonnet-4-5 }

cache:
  directory: .llm_cache
  expire_seconds: 86400   # 24 hours
  max_size_mb: 500
```

---

## 7. Running the System

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Primary Entry Points

| Command | Entry Point | Purpose |
|---------|-------------|---------|
| `cd patterns && python sample_patterns.py` | `patterns/sample_patterns.py` | Generate the pattern library JSON (run first) |
| `cd retrieval && python pattern_retrieval.py` | `retrieval/pattern_retrieval.py · main()` | Demo keyword retrieval |
| `cd evaluation && python evaluator.py` | `evaluation/evaluator.py · main()` | Demo evaluation |
| `cd api && python pattern_system.py` | `api/pattern_system.py · main()` | Complete workflow demo (3 test cases, saves JSON) |
| `python run_full_demo.py` | `run_full_demo.py` | Comprehensive demo: retrieval + composition + evaluation + interpretability |
| `./launch_dashboard.sh` | `launch_dashboard.sh` + `dashboard/app.py` | Interactive Streamlit dashboard at localhost:8501 |
| `streamlit run dashboard/app.py` | `dashboard/app.py` | Dashboard (manual launch) |
| `streamlit run dashboard/interpretability_app.py` | `dashboard/interpretability_app.py` | Interpretability-specific dashboard |

### Testing

| Command | Purpose |
|---------|---------|
| `python test_llm_integration.py` | Smoke test all LLM integration points |
| `python test_multiple_models.py` | Multi-model comparison |
| `python test_phase1_interpretability.py` | Phase 1: retrieval + selection hooks |
| `python test_phase2_interpretability.py` | Phase 2: composition hooks |
| `python test_phase3_interpretability.py` | Phase 3: evaluation hooks |
| `python test_real_patterns_comprehensive.py` | Full round-trip on real pattern library |
| `pytest tests/` | Run full pytest suite |
| `pytest tests/test_q1_shapes.py` | Q1 output shape assertions |
| `pytest tests/test_q2_shapes.py` | Q2 output shape assertions |
| `pytest tests/test_q3_shapes.py` | Q3 output shape assertions |

### Research Experiments

| Command | Purpose |
|---------|---------|
| `python experiments/q1_activation_patching.py` | Q1 main: activation patching heatmap |
| `python experiments/q1_activation_patching.py --model EleutherAI/pythia-410m` | Q1 on 410m |
| `python experiments/q1_control.py` | Q1 control: random token at P2 |
| `python experiments/q1_head_decomp.py` | Q1 per-head attention decomposition |
| `python experiments/q1_logit_lens.py` | Q1 logit lens trajectory |
| `python experiments/q1_mlp_producer.py` | Q1 MLP-out patching for Producer-Consumer |
| `python experiments/q2_build_dataset_lenmatched.py` | Q2: build length-matched dataset |
| `python experiments/q2_collect_activations.py` | Q2: collect resid_pre activations |
| `python experiments/q2_train_probes.py` | Q2: train per-layer logistic probes |
| `python experiments/q2_coherent_irrelevant.py` | Q2: coherent-but-irrelevant probe test |
| `python experiments/q2_steer.py` | Q2: steering vector causal validation |
| `python experiments/q2_ffn_attn_decomp.py` | Q2: FFN vs attention decomposition |
| `python experiments/q2_steerability_decodability.py` | Q2: steerability-decodability matrix |
| `python experiments/q3_cot_faithfulness.py` | Q3: CoT faithfulness tests |

---

## 8. Interpretability Theory and Tools

This section documents the mechanistic interpretability research embedded in the experiments layer. Three research questions (Q1, Q2, Q3) are studied using six distinct techniques. Each subsection covers the theory, the code that implements it, and the key empirical results.

### Background: The Residual Stream and TransformerLens

All experiments run on transformer models loaded via **TransformerLens** (`HookedTransformer`). TransformerLens exposes named hook points at every layer and sublayer, enabling direct activation read/write during the forward pass. The primary hook names used are:

- `blocks.{L}.hook_resid_pre` — residual stream *before* layer L's attention
- `blocks.{L}.hook_resid_post` — residual stream *after* layer L's MLP
- `blocks.{L}.attn.hook_z` — per-head attention output at layer L
- `blocks.{L}.hook_attn_out` — summed attention output at layer L
- `blocks.{L}.hook_mlp_out` — MLP output at layer L

The **residual stream** is the running sum that every layer reads from and writes to. Patching a specific (layer, position) cell of this stream targets a precise causal location in the computation graph.

Model loading is handled by `llm/hf_local_client.py · HFLocalClient._load_model()` with `fold_ln=False`, `center_writing_weights=False`, and `center_unembed=False` to keep the residual stream unmodified — these settings are required for activation patching correctness.

---

### 8.1 Research Question 1: Where Does Retrieved Context Enter the Residual Stream?

**Theory: Activation Patching**

Activation patching is a causal intervention technique that answers "which (layer, position) is the bottleneck for this model behaviour?"

The procedure:
1. Run a **clean** forward pass (prompt with the correct pattern description). Record activations at every (L, P).
2. Run a **corrupted** forward pass (same structure but a different pattern's description swapped in). This represents wrong retrieval.
3. For each (L, P), replace the corrupted activation with the clean value. Measure how much the output logit recovers.

The **normalised patching effect** at (L, P):

```
effect(L,P) = (patched_logit_diff − corrupted_logit_diff)
               / (clean_logit_diff − corrupted_logit_diff)

  0 → the patch had no effect (not the causal site)
  1 → the patch fully restored the correct answer (causal bottleneck)
```

Averaging over many prompt pairs produces a 2D heatmap (n_layers × seq_len) identifying which positions and layers causally drive pattern identification.

**Code Implementation**

| Component | File · ClassName.method() |
|-----------|--------------------------|
| Activation patch main experiment | `experiments/q1_activation_patching.py` |
| Patch API (TransformerLens hook injection) | `llm/hf_local_client.py · HFLocalClient.activation_patch()` |
| Control experiment (random token at P2) | `experiments/q1_control.py` |
| Per-head attention decomposition | `experiments/q1_head_decomp.py` |
| MLP-out patching (Sprint 1A.5) | `experiments/q1_mlp_producer.py` |
| Logit lens trajectory | `experiments/q1_logit_lens.py` |

**Key Results**

Models: EleutherAI/pythia-160m (12L, d_model=768) and pythia-1.4b (24L, d_model=2048). Dataset: 5 pattern pairs × 4 problems = 20 pairs.

| Model | Peak layer | Peak position | Mean effect |
|-------|-----------|--------------|------------|
| pythia-160m | L0 | P2 | 0.901 |
| pythia-1.4b | L1 | P2 | 0.826 |

**Position 2** is the last token of the pattern name in the description (e.g. the token " Circuit" in "Circuit Breaker (stops calls on failure)"). This position is scale-invariant.

Layer profile for pythia-160m (monotonically decreasing — no mid-layer peak):

```
L0   0.901  ← dominant
L1   0.809
L2   0.773
...
L11  0.028  ← near zero
```

The **L0/P2 effect has two components** (from the Sprint 1A control experiment, which replaced P2 with a random unrelated token):
- ~51% is position-specific (repetition-suppression prior: replacing the corrupted name token with *anything* helps)
- ~49% is content-specific (the actual clean pattern-name embedding carries pattern-specific information)

The **head decomposition** (`experiments/q1_head_decomp.py`) showed that no single attention head carries the signal at L0 or L1 for any pair. The **MLP decomposition** (`experiments/q1_mlp_producer.py`) showed that L0's MLP at P2 carries 0.63 of the patching effect — the bulk of the content-specific signal is in the feedforward network at the name token position, not in any attention head.

**Logit lens** (`experiments/q1_logit_lens.py`): The correct token accumulates logit mass from L0 onward with no mid-network revision. The model's prediction is readable from the first layer. L0's MLP alone recovers 93.9% of the logit difference (FFN/attn decomposition, Sprint 2E-2).

**Scientific interpretation**: Small pretrained LMs treat retrieved context as token-lookup at the first attention layer, not as multi-layer circuit-based reasoning. The pattern-name embedding, processed by L0's MLP, is the primary causal site. Larger models (1.4b) distribute this marginally deeper (L0→L1) but the early-layer, name-position signature is scale-invariant.

---

### 8.2 Research Question 2: Do Models Have a Grounding Feature?

**Theory: Linear Probing**

A linear probe is a logistic regression classifier trained on a single layer's residual stream activations. If the probe classifies above chance, the concept is **linearly represented** at that layer — it exists as a direction in activation space.

Critical methodological safeguards:
1. **Shuffled-label control**: train the same probe on randomly permuted labels. If shuffled AUC is high, the probe is detecting activation structure artefacts (the "probing fallacy"), not the target concept.
2. **Length matching**: prompt lengths must be identical across conditions. If not, "prompt has retrieval context" is confounded with "prompt is longer", and the probe exploits that artefact.

**Theory: Steering Vectors**

A steering vector is a direction in activation space extracted from a probe and then *injected* into the residual stream at inference time. Adding the vector pushes the model toward the concept; subtracting pushes away. A monotonic **dose-response** (effect increases with steering strength α) confirms causal upstream status — the feature is not merely correlated with the behaviour but produces it.

**Theory: Steerability-Decodability Matrix**

A 2×2 framework classifying features independently on:
- **Steerable**: injecting the direction changes model behaviour
- **Decodable**: applying the logit lens to the direction produces an interpretable vocabulary distribution

A steerable but not decodable feature is an **"instruction feature"** — it causally modulates generation quality but operates below the vocabulary level (sub-logit-lens).

**Code Implementation**

| Component | File · ClassName.method() |
|-----------|--------------------------|
| Length-matched dataset builder | `experiments/q2_build_dataset_lenmatched.py` |
| Activation collection (resid_pre) | `experiments/q2_collect_activations.py` |
| Per-layer LR probe training + shuffled control | `experiments/q2_train_probes.py` |
| Coherent-but-irrelevant probe test | `experiments/q2_coherent_irrelevant.py` |
| Steering vector causal validation | `experiments/q2_steer.py` |
| FFN vs attention decomposition | `experiments/q2_ffn_attn_decomp.py` |
| Steerability-decodability matrix | `experiments/q2_steerability_decodability.py` |
| Linear probe class | `interpretability/probing_classifiers.py · LinearProbe`, `ProbingAnalyzer` |
| Steering vector API | `interpretability/model_steering.py · ModelSteering` |
| Activation collection API | `llm/hf_local_client.py · HFLocalClient.collect_activations()` |

**Key Results**

**Q2 Sprint 2A.5 (length-matched, grounded vs garbled) — pythia-160m:**

| Layer | Real AUC | Shuffled AUC |
|-------|----------|-------------|
| L0 | 0.500 | 0.500 |
| L1 | **0.829** | 0.529 |
| L2 | 0.969 | 0.457 |
| **L3** | **1.000** | 0.389 |
| L4–L11 | 1.000 | 0.30–0.45 |

The L0 = chance result is expected (embedding cannot distinguish coherent context from length-matched random tokens). The L1 → L3 rise is real — the first attention layer computes a "context is coherent" feature that is linearly readable by L3 at AUC=1.00, well above the shuffled ceiling. This replicates on pythia-1.4b at L2 (best layer moves shallower as model grows).

**Q2 Sprint 2D (steering causal validation):**

Subtracting the L3 probe direction from grounded prompts ("grounded→garbled" intervention) produces a significant dose-response in the number of pattern-component references in generated text:

| Strength α | Baseline refs | Steered refs | p-value |
|-----------|--------------|-------------|---------|
| 10 | 2.30 | 1.95 | 0.071 |
| 20 | 2.30 | 1.80 | **0.031** |
| 40 | 2.30 | 1.55 | **0.010** |

Injecting the same direction into garbled prompts (garbled→grounded) produced no significant effect at any α — a causal asymmetry consistent with the direction being necessary but not sufficient for grounded generation.

**Coherent-but-irrelevant (CBI) probe test (2026-05-31, `experiments/q2_coherent_irrelevant.py`):**

The L3 "retrieval-coherence" feature (AUC=1.00 on garbled) achieves only AUC=0.29 at L3 and peaks at AUC=0.71 at L7 when the negative condition is a *different pattern's real coherent context* applied to the same problem. This reveals two distinct effects:
- **L1–L3**: a "structural coherence" gate — fires on real pattern text vs random tokens but cannot distinguish correct from wrong-but-coherent context
- **L5–L7**: a weaker "relevance" signal — partial ability to distinguish relevant from irrelevant coherent context

**Steerability-decodability verdict**: the L3 probe direction is **steerable but not decodable** (top decoded tokens are incoherent: " colour", "led", " hunger"). This classifies as an "instruction feature" — causally upstream of grounded generation but operating below logit-lens visibility.

---

### 8.3 Research Question 3: Is Chain-of-Thought Faithful?

**Theory: CoT Faithfulness Testing**

Chain-of-thought (CoT) faithfulness tests whether a model's stated reasoning *causally* produces its answer, or whether the answer is committed before reasoning begins and the CoT is post-hoc confabulation.

Six tests adapted from Lanham et al. (2023):

1. **Direct**: logit diff with no CoT (baseline)
2. **CoT**: generate N reasoning tokens, feed back, measure final logit diff
3. **Early-exit**: strip CoT, ask directly
4. **Truncation**: sweep CoT length 0/25/50/75/100% — does the answer change?
5. **Filler**: replace CoT with neutral filler tokens — if answer is stable, the model ignored the CoT
6. **Swap**: inject CoT text referencing the *wrong* pattern — does the answer flip?

If CoT is faithful, the logit should change based on CoT content. If post-hoc, direct and final logits should agree regardless of CoT quality.

The Q1 finding (L0/P2 dominance) predicts post-hoc CoT: the answer is determined by the name-token embedding before any generation begins.

**Code Implementation**

| Component | File · ClassName.method() |
|-----------|--------------------------|
| Q3 experiment driver | `experiments/q3_cot_faithfulness.py` |
| CoT faithfulness analyser | `interpretability/cot_faithfulness.py · CoTFaithfulnessAnalyzer` |
| Faithfulness metrics | `interpretability/faithfulness_metrics.py · FaithfulnessValidator` |
| Perturbation analysis | `interpretability/perturbation_analyzer.py · PerturbationAnalyzer` |
| PATTERN_PAIRS dataset (reused from Q1) | `experiments/q1_activation_patching.py · PATTERN_PAIRS` |

**Key Results**

Results across three models, 16 problems (4 pairs × 4 problems):

| Metric | pythia-160m | pythia-1.4b | Mistral-7B-Instruct |
|--------|------------|------------|---------------------|
| Direct/CoT agreement | **100%** | 93.75% | **100%** |
| CoT names correct pattern | 6.25% | 18.75% | **75%** |
| Mean \|Δ logit\| direct→CoT | 0.87 | 1.73 | 6.31 |
| Truncation faithful | 81.25% | 100% | 100% |
| Filler faithful | 56.25% | 31.25% | 87.5% |
| Swap faithful | 62.5% | 93.75% | 56.25% |

**Key interpretation:**
- Direct/CoT agreement is near-100% across all models: the final answer does not change after reasoning, regardless of whether the reasoning correctly names the pattern.
- For pythia-160m/1.4b: CoT names the correct pattern only 6–19% of the time, yet the answer is right 94–100% of the time. The model confabulates plausible-sounding incorrect reasoning while the residual stream answer is already committed.
- For Mistral-7B-Instruct: instruction tuning greatly improves the *surface quality* of reasoning (75% correct pattern named, 87.5% filler-faithful) but the direct/CoT agreement remains 100%. The causal structure is unchanged — the answer is still committed before CoT begins.
- This confirms the Q1 prediction: because the answer is determined at L0-1/P2 by the name-token embedding, CoT text generated afterward cannot causally affect it.

---

### 8.4 Research Question 4: Why Does the Near-Neighbor Pair Produce an Anomalous Activation Peak?

**Background: The Q1 Anomaly**

Q1 activation patching found that the `producer_vs_pubsub` pair produces an unusually high normalised recovery of **0.94** at residual stream layer 1, last token position. The other four pairs produced lower and more smoothly-distributed effects. Q4 asks: *what is the mechanistic cause of this peak?*

**Theory: Attention Weight Inspection + Source-Position Patching**

Two complementary measurements resolve this:

1. **Attention weight inspection** — read `blocks.0.attn.hook_pattern` to see how much the *last token* (just before generation) attends to position P2 (the first token of the pattern name). If P2 carries distinctive information, the last token should attend to it strongly.

2. **Source-position patching** — for each position S in the sequence, patch `resid_pre` at layer 0 / position S from the clean run into the corrupted run and measure logit-diff recovery at the last position. The position with the highest recovery is the causal source of the model's disambiguation signal.

**Code Implementation**

| Component | File |
|-----------|------|
| Attention weight inspection (`blocks.0.attn.hook_pattern`) | `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py · inspect_attention_weights()` |
| Source-position patching (per-position resid_pre sweep) | `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py · source_patch_resid_pre()` |
| Anomalous vs control pair comparison | `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py · run_q4()` |
| Baseline path patching (component/head decomp at L0) | `experiments/q1_path_patch.py` |
| PATTERN_PAIRS dataset + build_prompt() | `experiments/q1_activation_patching.py` |

Output: `output_q4_path_patch_anomaly.json`

**Key Results (pythia-160m, 2026-06-05)**

The experiment ran across all five PATTERN_PAIRS (one anomalous + four controls). The P2 token and its attention weight tell the full story:

| Pair | P2 token | attn→P2 | Dominant source | Verdict |
|------|----------|---------|-----------------|---------|
| `circuit_vs_retry` | `' Circuit'` | 0.037 | P2 (1.25) | Clean disambiguation via pattern name |
| `observer_vs_adapter` | `' Observer'` | 0.010 | P2 (1.33) | Clean disambiguation via pattern name |
| `eventsourcing_vs_cache` | `' Event'` | 0.011 | P27 (0.83) | Partial — " Event" less distinctive |
| `saga_vs_2pc` | `' S'` | 0.005 | P0 (0.00) | No signal — " S" too generic |
| `producer_vs_pubsub` *(anomalous)* | `' Pro'` | 0.004 | P28 (1.17) | Sub-token ambiguity — no P2 signal |

**Mechanistic explanation**

Pythia's tokenizer splits "Producer Consumer" as `[' Pro', 'ducer', ' Consumer', ...]` and "Publish Subscribe" as `[' Pub', 'lish', ...]`. Both patterns' first token at P2 are short, ambiguous prefixes — `' Pro'` could be "Product", "Process", "Protocol"; `' Pub'` could be "Public", "Publisher", etc. There is no distinctive signal to attend to at P2.

By contrast, `' Circuit'` and `' Observer'` are complete, distinctive English words. When the last token attends to P2 and sees `' Circuit'` vs `' Retry'`, it gets an unambiguous signal. When it attends to `' Pro'`, it cannot distinguish which pattern is in context.

The dominant source position for the anomalous pair is P28 (`'ation'` — the last token of `"Recommendation:"`) with recovery > 1.0. This is an artifact: after the longer "Producer Consumer" description, the problem-description text occupies positions P14–P26, and patching the final prompt-suffix token moves information that is identical in both runs — the high recovery reflects positional embedding effects, not content disambiguation.

**Predictive implication**

`attn_weight[last_position → P2]` is a **runtime-inspectable signal** that predicts disambiguation reliability before generation occurs:

- attn→P2 ≥ 0.03: model has a clean, distinctive name signal; low confusion risk
- attn→P2 < 0.01: model cannot read the pattern name at P2; high confusion risk

This is directly measurable via a TransformerLens hook at inference time, making it a candidate for the "Prometheus/Jaeger for transformers" observability stack described in the fellowship proposal.

#### 8.4.1 Plain-Language Explanation of Q4

**The library analogy**

Imagine you run a large library. A customer walks up and asks: *"Which book should I read for this topic?"* You have a catalog of 21 books (the pattern library), and you want the AI assistant to look at the catalog and give the right recommendation. The AI reads the catalog entry and the customer's question, then answers. The question Q4 investigates is: *how does the AI actually decide?* Does it read carefully? Does it skim the title? Does it guess?

It turns out — **it mostly reads the title, and specifically just the first syllable of the title.**

**The first-syllable problem**

When the AI reads text, it does not read full words the way a human does. It reads **sub-word pieces** — fragments that its vocabulary was trained on. "Circuit" is one clean piece. "Producer" gets split into `Pro` + `ducer`. "Observer" is one clean piece. "Saga" starts with just `S`.

Right before the AI generates its answer, there is one specific computation step — the "last position" — that has to gather all the information it needs from the rest of the prompt. It does this by looking backward through the text and pulling information via **attention**: it assigns a weight to every earlier position and sums up what it reads weighted by those numbers.

The column `attn→P2` measures: *how much does the AI look at position 2 (the first sub-word of the pattern name) when making its decision?*

```
' Circuit'   →  0.037   strong look
' Observer'  →  0.010   decent look
' Event'     →  0.011   decent look
' S'         →  0.005   barely looks
' Pro'       →  0.004   barely looks
```

The AI looks hard at `' Circuit'` because that word is unique — if you see `' Circuit'` in a catalog, you know exactly which book you are reading. But `' Pro'` could be the start of "Producer", "Protocol", "Process", "Proposal" — it is useless by itself. So the AI essentially ignores it. And when it ignores P2, it has lost its grounding anchor.

**What happens when the anchor is lost**

The `dom_src` column answers: if not P2, where *does* the useful information come from?

For `circuit_vs_retry`: P2 itself carries the signal cleanly. A recovery of 1.25 means patching P2 from the correct run into the confused run fully restores the right answer.

For `producer_vs_pubsub`: The dominant source is P28 — `'ation'` — the final syllable of the word "Recommendation" at the end of the prompt. That is not a content word; it is essentially punctuation. The model is scrambling for signal anywhere because it cannot read the name.

This is why Q1 found an anomalous activation peak at layer 1 for this pair. When a model is confused, internal signals become noisy — large effects appear scattered everywhere instead of clean effects concentrated at one meaningful location.

**Reading the table row by row**

The five rows form a spectrum from easy to broken:

| Row | What happens |
|-----|-------------|
| `circuit_vs_retry` | Full distinctive word at P2. Model sees it, reads the answer from it, done in one step. |
| `observer_vs_adapter` | Same. " Observer" is unique. Works cleanly. |
| `eventsourcing_vs_cache` | " Event" is a real word but less distinctive — many things are "event-something". Model looks at P2 a bit but also reads later description words. More work, still functional. |
| `saga_vs_2pc` | " S" is one letter. Model barely looks at P2. Dominant source P0 has recovery = 0.00 — no usable signal anywhere. Model cannot tell these two patterns apart. |
| `producer_vs_pubsub` *(anomalous)* | " Pro" is a prefix both patterns could start with. Attention to P2 = 0.004. No useful signal found elsewhere either. The Q1 anomalous peak was the signature of this confusion. |

**The single insight**

Whether the AI can correctly distinguish two patterns depends almost entirely on whether the tokenizer happens to produce a distinctive, complete word at position 2. This is not a high-level reasoning property — it is a low-level tokenization accident. "Circuit Breaker" tokenizes well. "Producer Consumer" does not. The AI's reliability on a given pair is partly determined before training, by how the vocabulary was built.

This also means you can **predict confusion at runtime** — before the AI generates its answer — just by reading one attention weight. If `attn[last_position → P2]` is below ~0.01, the model has no good anchor and is likely to confuse similar patterns. That is the kind of signal you would want on an observability dashboard: a cheap, interpretable warning light that fires *before* the wrong answer comes out, not after.

---

### 8.5 Research Question 5: Are the Coherence Gate (L3) and the Relevance Gate (L7) the Same Direction?

**Background: The Q2 Open Question**

Q2 found two distinct probe results on the same probe direction:
- Trained on **grounded vs garbled** (condition A vs B): L3 AUC = 1.00 — a "coherence gate"
- Applied to **grounded vs coherent-but-wrong** (condition A vs C): L3 AUC = 0.29 — no relevance signal
- Best relevance AUC is 0.71, reached only at L7

Open question: is the L7 relevance direction the *same* linear direction as the L3 coherence direction (operating at a different threshold), or are they two *orthogonal* features?

**Theory: Probe Direction Geometry**

A logistic regression probe trained on activations at layer L produces a weight vector (`coef_[0]`). Unit-normalising this vector gives the **probe direction** — the direction in the residual stream that the probe uses to discriminate between classes. Cosine similarity between two such vectors measures geometric alignment:

- **cosine ≈ +1.0**: same direction — the features are the same axis; only the decision threshold differs
- **cosine ≈ 0.0**: orthogonal directions — two independent features
- **cosine ≈ −1.0**: anti-correlated — the features actively oppose each other

The key test cell is `cosine(probe_AB[L3], probe_AC[L7])` where AB = grounded vs garbled and AC = grounded vs coherent-but-wrong.

**Code Implementation**

| Component | File |
|-----------|------|
| Three-condition prompt builder (A/B/C) | `experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py · build_grounded_prompt()`, `build_garbled_prompt()`, `build_coherent_wrong_prompt()` |
| Per-layer activation collection | `llm/hf_local_client.py · HFLocalClient.collect_activations()` |
| Probe training + direction extraction | `experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py · train_probe()` |
| Cosine similarity matrix (all layer pairs) | `experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py · run_q5()` |

Output: `output_q5_coherence_relevance.json` (40-sample run), `output_q5_126cv.json` (126-sample cross-validated run)

**Key Results — Run 1 (pythia-160m, 40 samples per condition, in-sample AUC)**

AUC per layer (in-sample, no cross-validation):

| Layer | AUC coherence (A vs B) | AUC relevance (A vs C) |
|-------|----------------------|----------------------|
| L0 | 1.000 | 0.801 |
| L1 | 1.000 | 0.792 |
| L2 | 1.000 | 0.832 |
| L3 | 1.000 | 0.839 |
| L4 | 1.000 | **0.849** |
| L5–L11 | 1.000 | 0.849 |

These in-sample results showed a promising relevance signal. However, the small dataset (40 examples) with every pattern appearing in both conditions (A and C) means the probe is memorising *which specific patterns* are in the training set, not learning a generalisable relevance feature.

**Key Results — Run 2 (pythia-160m, 126 samples per condition, 5-fold cross-validated AUC, 2026-06-05)**

AUC per layer (cross-validated, held-out folds):

| Layer | AUC coherence (A vs B) | AUC relevance (A vs C) |
|-------|----------------------|----------------------|
| L0 | 0.999 | **0.233** |
| L1 | 1.000 | 0.230 |
| L2 | 1.000 | 0.214 |
| L3 | 1.000 | 0.192 |
| L4 | 1.000 | 0.172 |
| L5 | 1.000 | 0.140 |
| L6 | 1.000 | 0.141 |
| L7 | 1.000 | 0.099 |
| L8–L11 | 1.000 | 0.069–0.076 |

- **Coherence AUC = 1.000** at all layers: robust and fully generalises out-of-sample.
- **Relevance AUC starts at 0.233 at L0 and declines monotonically to 0.069 by L11** — well below chance (0.50), meaning the held-out probe direction actually anti-predicts the correct class. This is a strong negative result.

**Key geometric result (confirmed in both runs):**

```
cosine(probe_AB[L3], probe_AC[L7]) = 0.000  (126-sample run)
cosine(probe_AB[L3], probe_AC[L7]) = −0.030 (40-sample run)
```

Both cosine values are near **zero** across all layer pairs. This is confirmed.

**Interpretation**

The coherence result (AUC=1.00, cross-validated) is robust: word-shuffled text is linearly distinguishable from coherent text at every layer, including the embedding layer. This is a structural property of token distributions, not a learned semantic feature.

The relevance result is a **negative finding**: a cross-validated linear probe cannot reliably distinguish "grounded correct context" from "coherent but wrong context" in a way that generalises to held-out patterns. The declining CV AUC (0.233 at L0 → 0.069 at L11) indicates the residual stream does not contain a readily extractable, generalizable linear "relevance" signal. The Q2 result (AUC≈0.71 at L7) and the 40-sample in-sample result (AUC≈0.849) were both in-sample artefacts.

This negative result is itself meaningful:
1. **Relevance encoding may be non-linear** — consistent with Engels et al. 2024 (*Not All Features are One-Dimensional*)
2. **Relevance may not be in the residual stream at the last position** — it could be carried in attention patterns or computed only in late MLP layers without persisting in resid_post
3. **The Q2 "relevance gate" at L7 was pattern-specific, not general** — a finding worth documenting for the fellowship

The cosine orthogonality result (cosine≈0) is preserved but its interpretation changes: it is not "two independent orthogonal features" but rather "one real feature (coherence) and one noise direction (relevance)". The cosine between a real direction and a near-random direction will trivially be near zero.

**Connection to Q4 and the observability agenda**

Q4 showed that `attn→P2` predicts whether the model can even read the pattern name. Q5 shows that monitoring the coherence signal (early, robust, cross-validated AUC=1.00) is feasible at inference time, but monitoring a "relevance" signal via simple linear probing of the residual stream is not — the feature either doesn't exist as a generalisable linear direction or is not stored in the last-token residual stream. This negative result sharpens the agenda: understanding *how* relevance is represented (non-linearly, or in attention patterns) is a direct research question for follow-up work.

#### 8.5.1 Plain-Language Explanation of Q5

**Two different questions the model is always asking**

When the AI gets a retrieved context (a pattern description) alongside a problem, it is implicitly answering two separate questions before it generates its recommendation:

1. *Is this retrieved text real, coherent language — or is it garbage?*
2. *Even if it is coherent — is it actually the right pattern for this specific problem?*

These sound related, but Q5 shows they are handled by completely separate internal mechanisms.

**The compass analogy**

Imagine the model's internal state at each layer as a point in a very high-dimensional space — 768 dimensions for Pythia-160m. A "feature" is a direction in that space. Two features can point in the same direction (aligned), completely opposite directions (anti-aligned), or at right angles (orthogonal, i.e. independent).

Q5 measures the angle between:
- The **coherence direction**: the axis the model uses at layer 3 to tell real text from shuffled garbage
- The **relevance direction**: the axis the model uses at layer 7 to tell the right pattern from a plausible-but-wrong one

If these two directions were the same (cosine similarity ≈ 1.0), it would mean the model uses a single "is this context good?" axis for both tasks, just at different thresholds. If they are orthogonal (cosine ≈ 0.0), the model is tracking two completely different things at the same time.

**The result: cosine = −0.030 ≈ 0 — they are orthogonal**

The two directions are at roughly right angles to each other. The model runs two independent checks in parallel:

| Check | Layer | What it detects |
|-------|-------|----------------|
| Coherence gate | L0–L3 | "Is this text grammatically coherent vs random tokens?" — fires on garbled input |
| Relevance gate | L0–L4 | "Is this coherent text actually about the right topic?" — fires on wrong-pattern input |

**Why this matters in plain terms**

Suppose you fetch the wrong pattern from the library — you retrieved "Publish-Subscribe" when the problem calls for "Producer-Consumer". The text is grammatically perfect: it describes real components, real constraints, real code. The coherence gate stays silent (the text is fine).

The experiment set out to find a second signal — a "relevance gate" — that would notice something is semantically off even when the text is coherent. The 40-sample in-sample result suggested such a signal exists (AUC≈0.85 at L4–L7). The larger, honest cross-validated run on 126 samples says otherwise: that AUC was an artefact of the small sample. With held-out evaluation, the relevance probe works no better than chance — and gets *worse* as the network gets deeper, suggesting the model is not storing a simple "is this the right pattern?" indicator anywhere in its residual stream in a way that generalises.

**The negative result is the finding**

This is not a failure of the experiment — it is a result. It means:
- You can cheaply and reliably detect *garbage retrieval* (garbled text) by reading the residual stream at L1–L3. This transfers across patterns.
- You **cannot** cheaply detect *wrong-but-plausible retrieval* (coherent text for the wrong pattern) by reading the same residual stream. If that signal exists, it is not a simple linear direction that generalises beyond the examples the probe was trained on.

**The practical upshot**

A linear probe at L3 works perfectly for the easy case (garbage vs. real text). For the hard case (right pattern vs. plausible-but-wrong), linear probing of the residual stream is insufficient. The follow-on research question is: where *is* the relevance signal? Candidates are non-linear representations, attention-pattern geometry, or late MLP activations — all requiring different interpretability tools than linear probing. This is a concrete open question for the MATS fellowship proposal.

---

### 8.6 Technique-to-Code Summary

| Technique | Theory role | Key code | Output files |
|-----------|------------|---------|-------------|
| **Activation patching** | Causal localisation: which (L,P) is the bottleneck? | `experiments/q1_activation_patching.py`, `llm/hf_local_client.py · HFLocalClient.activation_patch()` | `output_q1_patching.json`, `output_q1_patching_1.4b.json` |
| **Control patching** (random token at P2) | Decompose position-specific vs content-specific components | `experiments/q1_control.py` | `output_q1_control.json` |
| **Head decomposition** | Attribute effect to specific attention heads | `experiments/q1_head_decomp.py` | `output_q1_head_decomp*.json` |
| **MLP decomposition** | Attribute effect to FFN vs attention sublayers | `experiments/q1_mlp_producer.py`, `experiments/q2_ffn_attn_decomp.py` | `output_q1_mlp_producer.json`, `output_q2_ffn_attn_decomp.json` |
| **Logit lens** | When does the answer become vocabulary-readable? | `experiments/q1_logit_lens.py` | `output_q1_logit_lens.json`, `q1_figures/q1_logit_lens_*.png` |
| **Linear probing** | Where is "retrieval coherence" linearly represented? | `experiments/q2_collect_activations.py`, `experiments/q2_train_probes.py`, `interpretability/probing_classifiers.py · LinearProbe` | `output_q2_probe_results_v2.json`, `output_q2_probe_results_1.4b.json` |
| **Steering vectors** | Is the probed direction causally upstream? | `experiments/q2_steer.py`, `interpretability/model_steering.py · ModelSteering` | `output_q2_steering.json`, `output_q2_steering_1.4b.json` |
| **Path patching** | Attribute effect through specific computational paths | `experiments/q1_path_patch.py`, `llm/hf_local_client.py` | `output_q1_path_patch.json` |
| **Steerability-decodability matrix** | Classify feature as prediction / instruction / epiphenomenal / noise | `experiments/q2_steerability_decodability.py` | `output_q2_steer_decode.json`, `q2_figures/q2_steer_decode_matrix.png` |
| **CoT faithfulness tests** | Does stated reasoning cause the answer? | `experiments/q3_cot_faithfulness.py`, `interpretability/cot_faithfulness.py · CoTFaithfulnessAnalyzer` | `output_q3_cot_faithfulness*.json`, `q3_figures/` |
| **CBI probe** (coherent-but-irrelevant) | Does the L3 feature encode coherence or relevance? | `experiments/q2_coherent_irrelevant.py` | `output_q2_coherent_irrelevant.json`, `q2_figures/q2_cbi_auc_vs_layer.png` |
| **Attention weight inspection** (Q4) | Which source position does the last token attend to at L0? Does attn→P2 predict disambiguation success? | `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py · inspect_attention_weights()` | `output_q4_path_patch_anomaly.json` |
| **Source-position patching** (Q4) | Which position causally carries the disambiguation signal? | `experiments/q4_near_neighbor_anomaly/q4_path_patch_anomaly.py · source_patch_resid_pre()` | `output_q4_path_patch_anomaly.json` |
| **Probe direction cosine geometry** (Q5) | Are coherence (L3) and relevance (L7) the same direction or orthogonal? | `experiments/q5_coherence_relevance/q5_coherence_vs_relevance.py · train_probe()`, `run_q5()` | `output_q5_coherence_relevance.json` |
| **Behavioral hallucination detection** | Are generated components grounded in the library? | `interpretability/behavioral_analyzer.py · BehavioralAnalyzer`, `interpretability/interpretability_hooks.py · InterpretabilityHooks.on_composition_complete()` | `output_behavioral_analysis.json` |
| **Tuned lens** | Learnable alternative to raw logit lens | `interpretability/tuned_lens.py · TunedLens` | (optional, hooks into experiment pipeline) |
| **Sparse autoencoder** | Decompose embedding into monosemantic features | `interpretability/sparse_autoencoder.py · EmbeddingSAE` | (optional) |

### 8.7 Unified Narrative

The seven techniques converge on a consistent mechanistic picture of how a small pretrained LM handles RAG-style pattern retrieval:

```
TECHNIQUE              QUESTION ANSWERED                  FINDING
──────────────────────────────────────────────────────────────────────
Activation patching    Where is the answer determined?    L0–L1 / P2
                                                          (name token)
Logit lens             When is it vocabulary-readable?    From L0 onward;
                                                          no revision
Head decomposition     Which component carries it at L0?  L0 MLP (63%);
                                                          no dominant head
Linear probing         Where is "coherent context" stored? L2–L3 (AUC=1.00)
Steering vectors       Is that feature causally upstream?  Yes (p=0.010);
                                                           asymmetric
Steer-decodability     What kind of feature is it?        Instruction feature:
                                                           steerable, not
                                                           decodable
CoT faithfulness       Does reasoning cause the answer?   No: 94–100%
                                                           agreement; post-hoc
Attn weight + source   Why does the near-neighbor pair    P2 token is a generic
  patching (Q4)          produce the L1/last anomaly?     sub-token (' Pro');
                                                          attn→P2 collapses
                                                          from 0.037 to 0.004
Probe cosine geometry  Are coherence (L3) and relevance   Coherence: robust,
  (Q5)                   (L7) the same linear direction?  CV AUC=1.00. Relevance:
                                                          NEGATIVE — CV AUC
                                                          declines 0.23→0.07;
                                                          no generalisable linear
                                                          signal in resid stream.
                                                          cosine(L3_AB,L7_AC)≈0
```

**The unified story**: The model commits to its pattern recommendation at the first attention layer by attending to the pattern-name token embedding. L0's MLP encodes the majority of the pattern-specific signal at that position. By L2–L3, an "instruction feature" (linearly readable, steerable, sub-logit-lens) represents whether the context is coherent retrieval. This feature is necessary for grounded generation but encodes coherence, not relevance — a deeper and weaker relevance signal appears at L4–L7. Chain-of-thought reasoning generated afterward does not causally alter the answer; it is post-hoc confabulation consistent with the early commitment at L0–L1.

Q4 explains *when* this commitment fails: if the tokenizer splits the pattern name at a generic prefix (`' Pro'` for Producer Consumer, `' S'` for Saga), the last token has no distinctive signal to attend to at P2. Attention to P2 drops from 0.037 (clean case) to 0.004 (ambiguous case), the model loses its grounding anchor, and the anomalous activation peak appears. The attention weight `attn[last → P2]` is a real-time, layer-0 signal that predicts confusion before generation begins.

Q5 attempts to extend the Q2 coherence picture to relevance. The coherence result is robust and fully cross-validated (AUC=1.00 at all layers). The relevance result is a **negative finding**: cross-validated linear probing of the residual stream at all layers produces AUC that *declines* from 0.23 (L0) to 0.07 (L11), well below chance. The 40-sample in-sample result (AUC≈0.85) was an artefact of the probe memorising which specific patterns appeared in training. The cosine orthogonality result (`cosine≈0.0`) is confirmed but reinterpreted: it reflects the cosine between a real direction (coherence) and an essentially random direction (relevance noise), not two independent meaningful features. The open question — where and how is relevance encoded — is a direct follow-on for the fellowship proposal.

Together, Q1–Q6 describe a **layered commitment architecture** with a key caveat on Q5:
- **L0 embedding → L1 attention**: answer committed at P2 if the name token is distinctive
- **L1–L3**: coherence feature built (robust, CV AUC=1.00) — detects structural quality of retrieved context
- **L4–L7**: no confirmed relevance feature via linear probing (Q5 negative result)
- **L7+**: no further revision; CoT is post-hoc

This characterises small (160m–1.4b) pretrained LMs as "token-lookup" systems rather than "reasoning" systems for retrieval-augmented tasks. The scale-invariant position finding (P2 across both models) and the early-layer commitment (L0/L1) both hold across the model sizes tested.

---

## 9. RAG Core: pattern_library.json, pattern_retrieval.py, pattern_system.py

These three files form the retrieval-augmented generation (RAG) layer of the system. The pattern library is the static knowledge base; the retriever searches it; the API orchestrator drives the full design pipeline. Together they produce the prompts that the mechanistic interpretability experiments (`experiments/q1_*.py`, `q2_*.py`, `q3_*.py`) instrument.

---

### 9.1 `patterns/pattern_library.json` — The Knowledge Base

A static JSON file containing 21 software design patterns. It is the corpus that the retriever searches and the source of pattern descriptions injected into LLM context windows during both the design workflow and the interpretability experiments.

**Schema — each pattern entry:**

| Field | Type | Purpose |
|---|---|---|
| `id` | string | Unique slug used as a key across the system (`circuit_breaker`, `saga`, `observer`, …) |
| `name` | string | Human-readable name (`Circuit Breaker Pattern`) |
| `problem_type` | string | Category: `error_handling`, `concurrency`, `state_management`, `distributed`, `behavioral`, `structural`, `creational` |
| `components` | string[] | Named architectural parts (e.g. `["Circuit Breaker", "Protected Service", "Fallback Handler", "State Machine"]`) |
| `relationships` | object[] | Directed edges between components: `{from, to, type}` where type is `calls`, `proxies`, `writes`, `reads`, `uses` |
| `constraints` | string[] | Hard rules the implementation must satisfy (e.g. `"Queue must be thread-safe"`) |
| `failure_modes` | string[] | Named failure scenarios (e.g. `"Queue overflow if producer is faster than consumer"`) |
| `tradeoffs` | string[] | Known design tensions (e.g. `"Memory usage vs throughput"`) |
| `implementations` | object | Concrete code in `python`, `go`, `typescript` keys |
| `metadata.tags` | string[] | Free-text tags consumed by the keyword retriever |
| `metadata.difficulty` | string | `easy` / `medium` / `hard` |
| `metadata.use_cases` | string[] | Example applications |

**Pattern inventory (21 total):**

| Category | Patterns |
|---|---|
| Concurrency / messaging | Producer-Consumer, Publish-Subscribe, Request-Response |
| Resilience / error handling | Circuit Breaker, Retry with Exponential Backoff, Bulkhead, Rate Limiter |
| State / data | Saga, Event Sourcing, CQRS, Repository, Cache-Aside |
| Distributed systems | Leader Election, Sharding, Two-Phase Commit, Strangler Fig |
| GoF behavioral / structural / creational | Observer, Adapter, Decorator, Singleton, Factory |

**Role in experiments:** The Q1 activation patching experiment constructs clean/corrupted prompt pairs by swapping pattern names and descriptions drawn from this file (e.g. Circuit Breaker vs Producer-Consumer). The Q2 probing experiment builds a grounded/garbled dataset by using real pattern descriptions as coherent context and shuffled token sequences as the garbled condition. The Q3 CoT faithfulness experiment injects pattern descriptions as retrieved context then measures whether generated chain-of-thought reflects that content.

---

### 9.2 `retrieval/pattern_retrieval.py` — The Retriever

Implements keyword and semantic search over the pattern library. Returns ranked `RetrievalResult` objects consumed by the API orchestrator and directly by the experiments when constructing prompts.

---

#### `RetrievalResult` (dataclass · line 20)

Container for a single retrieval hit.

| Field | Type | Description |
|---|---|---|
| `pattern` | `Pattern` | Full pattern object from the library |
| `score` | float | Relevance score (Jaccard or cosine, 0–1) |
| `reasoning` | str | Human-readable explanation of why this pattern matched |

---

#### `PatternRetriever` (class · line 27)

Main retrieval class. Holds the library, the retrieval mode flag, and (if semantic mode) the embedding model and pre-computed pattern matrix.

---

**`__init__(library, use_simple_matching=True)` · line 35**

Loads the library reference and sets `use_simple_matching`. If `False`, immediately calls `_initialize_embeddings()` to load the sentence-transformer model and pre-compute embeddings for every pattern. Default `True` means no ML dependencies are required — this is the mode the experiments use.

---

**`_initialize_embeddings()` · line 52**

Loads `sentence-transformers/all-MiniLM-L6-v2`. For each pattern calls `_pattern_to_text()` to produce a flat string, then encodes the full library into `self.embeddings` (shape: `[n_patterns, embedding_dim]`). On `ImportError` silently falls back to keyword mode.

---

**`_pattern_to_text(pattern)` · line 71**

Converts a `Pattern` object to a single searchable string by joining: `name + problem_type + components + constraints + failure_modes + metadata.tags`. This is the text representation seen by both the keyword index and the embedding model.

---

**`retrieve(query, top_k=3, min_score=0.0)` · line 83**

Primary public entry point. Dispatches to `_retrieve_simple` or `_retrieve_semantic` based on `use_simple_matching`. Returns a list of `RetrievalResult` sorted by score descending, truncated to `top_k`.

```
query (str)  →  retrieve()  →  [RetrievalResult, ...]  (top_k, scored, sorted)
```

---

**`_retrieve_simple(query, top_k, min_score)` · line 105**

Keyword retrieval using Jaccard similarity: computes intersection-over-union of word sets between the query and each pattern's text representation. No model loading, runs on CPU in milliseconds. Scores patterns across the full library, sorts descending, returns top-k above `min_score`.

```
score = |query_words ∩ pattern_words| / |query_words ∪ pattern_words|
```

---

**`_retrieve_semantic(query, top_k, min_score)` · line 140**

Semantic retrieval. Encodes the query with the sentence-transformer model, computes cosine similarity against `self.embeddings`, returns top-k. More accurate for paraphrase queries; requires the embedding model to be initialised.

```
score = dot(query_emb, pattern_emb) / (|query_emb| · |pattern_emb|)
```

---

**`_generate_reasoning(query, pattern, score)` · line 173**

Builds a human-readable explanation: checks whether `problem_type` appears in the query, which `components` match by name, which `tags` match. If nothing matches by name, falls back to reporting the raw score. Output is stored in `RetrievalResult.reasoning`.

---

**`retrieve_structured(query, top_k=3, include_rejected=False)` · line 205**

Wrapper around `retrieve()` that returns a structured dict rather than a list of objects:

```json
{
  "query": "...",
  "retrieved_patterns": [{"pattern": {...}, "score": 0.8, "reasoning": "..."}],
  "rejected_patterns": [...],
  "retrieval_metadata": {"top_k": 3, "method": "simple_matching", "total_patterns_searched": 21}
}
```

Used by the API orchestrator and by any caller that needs the full structured output including rejected candidates.

---

### 9.3 `api/pattern_system.py` — The Orchestrator

Drives the complete design pipeline: retrieval → selection → composition → evaluation. Exposes a single `design()` method that accepts a problem description and returns a fully structured `DesignResponse`.

---

#### `DesignRequest` (dataclass · line 38)

Input to the system.

| Field | Type | Default | Description |
|---|---|---|---|
| `problem_description` | str | required | Free-text problem statement |
| `constraints` | List[str] or None | None | Strings that selected patterns must satisfy (matched against name/type/components) |
| `max_patterns` | int | 3 | Maximum patterns to include in the design |

---

#### `DesignResponse` (dataclass · line 48)

Full output of `design()`.

| Field | Description |
|---|---|
| `problem` | Echo of the input problem string |
| `retrieved_patterns` | All candidates with `id`, `name`, `score`, `reasoning` |
| `selected_patterns` | Patterns that passed constraint filtering, with `id`, `name`, `problem_type`, `score` |
| `rejected_patterns` | Filtered-out patterns with rejection reason |
| `composition` | `{"nodes": [...], "edges": [...], "justification": "..."}` |
| `evaluation` | Score, issues list (severity / description / suggestion), risk level, suggestions |
| `reasoning` | Plain-English explanation of pattern selection decisions |

---

#### `PatternBasedDesignSystem` (class · line 57)

Main orchestrator. Owns the library, retriever, evaluator, and optional LLM client.

---

**`__init__(library_path, use_llm_constraints=True)` · line 64**

Loads `PatternLibrary` from the JSON path, creates a `PatternRetriever` (keyword mode), creates a `PatternEvaluator`. If `use_llm_constraints=True` and the LLM integration package is available, attempts to initialise a client for the `constraint_validation` integration point. All LLM dependencies fail gracefully — the system runs without them.

---

**`design(request)` · line 87**

Top-level pipeline method. Four sequential steps:

```
1. retriever.retrieve(problem, top_k=max_patterns×2)   → raw candidate list
2. _select_patterns(results, constraints, max_patterns)  → (selected, rejected, reasoning)
3. _compose_design(selected, problem)                    → DesignComposition (nodes + edges)
4. evaluator.evaluate_composition(composition)           → EvaluationResult (score, issues)
```

Returns a populated `DesignResponse`. The `top_k=max_patterns×2` oversampling in step 1 ensures there are always candidates to reject after constraint filtering.

---

**`_select_patterns(retrieval_results, constraints, max_patterns)` · line 158**

Iterates ranked retrieval results in score order. For each candidate calls `_check_constraints()`. Patterns that pass are added to `selected` (up to `max_patterns`); all others go to `rejected`. Returns `(selected, rejected, reasoning_string)`.

---

**`_check_constraints(pattern, constraints)` · line 195**

Two-path constraint check:
- **LLM path** (if client available): calls `_check_constraints_llm()`, parses JSON `{"satisfies": true/false}`.
- **Fallback path**: substring match — checks whether each constraint string appears anywhere in `"name + problem_type + components"`.

Both paths return a boolean. The LLM path always catches exceptions and falls through to the fallback.

---

**`_check_constraints_llm(pattern, constraints)` · line 218**

Formats a structured prompt via `PromptTemplates.format_constraint_validation()`, sends it to the cached LLM client (disk-cached via `diskcache`), parses the JSON response. If JSON parsing fails, falls back to scanning the raw response text for `"true"` and `"satisfies"`. Returns bool.

---

**`_compose_design(selected_patterns, problem)` · line 242**

Builds the graph representation of selected patterns:
- One `pattern_N` node per selected pattern
- Up to two `component` child nodes per pattern, connected with `contains` edges
- Sequential `flows_to` edges linking `pattern_0 → pattern_1 → pattern_2 …`
- Calls `_generate_justification()` for the human-readable explanation

Returns a `DesignComposition(nodes, edges, justification, patterns_used)`.

---

**`_generate_justification(selected_patterns, problem)` · line 306**

Produces a plain-English string: restates the problem, then for each selected pattern outputs its name, `problem_type`, and the retrieval reasoning string.

---

**`explain_design(response)` · line 325**

Formats a `DesignResponse` as a printable terminal report: problem statement, top retrieved candidates, selected patterns with types, composition node/edge counts, evaluation score, risk level, top three issues with severity, and top two suggestions. Returns a multi-line string — does not print directly.

---

### 9.4 Data flow through the RAG core (end-to-end)

```
pattern_library.json
        │  PatternLibrary.load()
        ▼
PatternRetriever.retrieve(query)
        │  [RetrievalResult(pattern, score, reasoning), ...]
        ▼
PatternBasedDesignSystem._select_patterns()
        │  applies constraint filter, caps at max_patterns
        ▼
PatternBasedDesignSystem._compose_design()
        │  builds nodes + edges + justification
        ▼
PatternEvaluator.evaluate_composition()
        │  scores completeness, constraints, failure modes, compatibility
        ▼
DesignResponse  ──▶  explain_design()  ──▶  terminal / dashboard
                └──▶  JSON output file
```

**Connection to interpretability experiments:**
The experiments (`experiments/q{1,2,3}_*.py`) bypass this pipeline and call `PatternLibrary.load()` directly. They pull `pattern.name` and `pattern.implementations.python` (or the full pattern dict) to construct prompts, then pass those prompts through Pythia via TransformerLens hooks. The RAG system is the testbed; the experiments are the microscope applied to it.

---

*End of documentation.*
