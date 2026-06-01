# Autonomous Execution Directive — Full Codebase Documentation

**Date created**: 2026-05-31
**Authorized scope**: Add docstrings at module, class, and function level across
the entire codebase. Add ASCII block diagrams at module and component level where
the structure is non-obvious. Create `docs/ARCHITECTURE.md` for the system-level
view. Do NOT change any behaviour — documentation only.
**Constraint**: No logic changes. If a function does something surprising,
document it accurately rather than "fixing" it.

---

## What "done" means

Session ends when ALL of:
1. `docs/ARCHITECTURE.md` exists with system-level ASCII diagram + per-layer
   component map.
2. Every module in `llm/`, `api/`, `composition/`, `evaluation/`, `retrieval/`
   has a module-level docstring with an ASCII diagram if the internal structure
   is architectural.
3. Every public class and public method in those modules has a docstring.
4. `interpretability/` modules each have a module-level docstring + class/method
   docstrings for the 7 named files.
5. `experiments/` scripts each have a module-level docstring explaining the
   experiment, its inputs/outputs, and the scientific question it answers.
   Public helper functions have one-line docstrings.
6. `tests/` and top-level test files have module-level docstrings; individual
   test functions need only a one-line docstring if the name isn't self-explanatory.
7. `python3 -c "import ast, os; ..."` audit (see §Verification) reports
   < 10 public symbols missing docstrings across the non-test codebase.
8. A single commit lands on `master` with message "Add full codebase documentation".

---

## Documentation standards

### Module-level docstrings

Every `.py` file gets a module-level docstring. Required elements:

```
"""
<One-sentence purpose — what this module does, not how.>

<Optional: 2-4 sentence elaboration if the module's role is non-obvious.>

[ASCII diagram here if the module has internal structure worth showing]

Key classes:
    ClassName   — one-line role description

Key functions (for script modules):
    func_name   — one-line role description

Usage:
    python3 <path/to/script.py> [--arg value]   # if it's runnable
"""
```

### Class docstrings

```python
class Foo:
    """
    <One-sentence purpose.>

    <Optional: elaboration on design decisions, constraints, or notable behaviour.>

    Attributes:
        attr_name (type): description — only if not obvious from __init__
    """
```

### Method/function docstrings

**One-liner** (for simple helpers whose name explains everything):
```python
def build_context_block(p):
    """Return the context substring of a grounded prompt for pattern `p`."""
```

**Full form** (for non-obvious, multi-parameter, or side-effecting functions):
```python
def activation_patch(self, clean_prompt, corrupted_prompt, ...):
    """
    <What it does — one sentence.>

    <Why it works this way if non-obvious.>

    Args:
        name (type): description
        ...

    Returns:
        type: description

    Raises:
        ErrorType: condition (only if not already obvious)
    """
```

**Rule**: default to the one-liner. Use the full form only when the function
has ≥3 parameters, returns a complex structure, or has a non-obvious algorithm.

### ASCII diagrams

Use only when the diagram adds understanding that prose cannot provide cheaply.
Good candidates:
- Class hierarchies with multiple levels
- Data flow through a multi-step pipeline
- Composition strategy variants

Bad candidates:
- A single class with three methods (just use prose)
- Anything already described clearly in the module prose

Format:
```
┌─────────────────┐     ┌─────────────────┐
│  PatternSchema  │────▶│  PatternLibrary  │
└─────────────────┘     └─────────────────┘
```
Or plain ASCII if box-drawing chars cause issues:
```
PatternSchema --> PatternLibrary --> PatternRetriever
                                         |
                                         v
                                    GraphComposer --> PatternEvaluator
```

---

## Execution order and specific instructions

Work in this order. Complete each tier before moving to the next.

---

### Tier 0 — `docs/ARCHITECTURE.md` (new file)

Create `docs/ARCHITECTURE.md`. It must contain:

**Section 1 — System Overview**

ASCII diagram of the end-to-end pipeline:

```
                    ┌─────────────────────────────────────────────────┐
                    │              PatternBasedDesignSystem            │
                    │                  api/pattern_system.py           │
                    └──────────────────────┬──────────────────────────┘
                                           │ DesignRequest
                    ┌──────────────────────▼──────────────────────────┐
                    │            Pattern Retrieval Layer               │
                    │   retrieval/pattern_retrieval.py                 │
                    │   retrieval/semantic_retriever.py                │
                    └──────────────────────┬──────────────────────────┘
                                           │ List[RetrievedPattern]
                    ┌──────────────────────▼──────────────────────────┐
                    │           Pattern Composition Layer              │
                    │   composition/graph_composer.py                  │
                    │   Strategies: Sequential | Parallel |            │
                    │               Hierarchical | Layered             │
                    └──────────────────────┬──────────────────────────┘
                                           │ CompositionGraph
                    ┌──────────────────────▼──────────────────────────┐
                    │             Evaluation Layer                     │
                    │   evaluation/evaluator.py                        │
                    │   Aegis-style: completeness · constraints ·      │
                    │               failure modes · compatibility      │
                    └──────────────────────┬──────────────────────────┘
                                           │ EvaluationResult
                    ┌──────────────────────▼──────────────────────────┐
                    │             DesignResponse (JSON)                │
                    └─────────────────────────────────────────────────┘
```

**Section 2 — LLM Integration Points**

Describe the 4 places LLMs are called (retrieval reasoning, constraint
validation, composition strategy, evaluation suggestions) with a note that
all degrade gracefully to deterministic fallbacks.

**Section 3 — Interpretability Framework**

```
Interpretability layer (interpretability/)

  1. Behavioral analysis     behavioral_analyzer.py
     ├── hallucination_rate  (are components invented or retrieved?)
     ├── sycophancy_score    (agreement bias)
     └── constraint_adherence

  2. Mechanistic analysis    mechanistic_analyzer.py
     ├── attention patterns  (TransformerLens-ready)
     ├── token attribution   (Captum)
     └── activation tracing

  3. Hook integration        interpretability_hooks.py
     ├── post_retrieval
     ├── post_selection
     ├── post_composition
     └── post_evaluation
```

**Section 4 — Experiment Pipeline (Q1/Q2/Q3)**

```
Q1: Activation Patching (where does retrieved context enter the residual stream?)
    q1_activation_patching.py  →  output_q1_*.json  →  q1_figures/
    q1_control.py              (position-specific vs content-specific split)
    q1_head_decomp.py          (per-head attribution)
    q1_mlp_producer.py         (MLP vs attention attribution)
    q1_path_patch.py           (path patching for L1/last anomaly)

Q2: Grounding Probe (does the model linearly encode "context is coherent/relevant"?)
    q2_build_dataset_lenmatched.py  →  output_q2_dataset_v2.json
    q2_collect_activations.py       →  output_q2_activations.npz
    q2_train_probes.py              →  output_q2_probe_results_v2.json
    q2_steer.py                     →  output_q2_steering.json
    q2_steerability_decodability.py →  output_q2_steer_decode.json
    q2_coherent_irrelevant.py       →  output_q2_coherent_irrelevant.json

Q3: CoT Faithfulness (does chain-of-thought reasoning causally influence output?)
    q3_cot_faithfulness.py   →  output_q3_cot_faithfulness.json  →  q3_figures/
```

**Section 5 — LLM Client Hierarchy**

```
BaseLLMClient  (llm/base_client.py)
├── OllamaClient          (local Ollama server)
├── ClaudeCLIClient       (Claude API via subprocess)
├── OpenAIClient          (OpenAI-compatible endpoint)
├── HFLocalClient         (TransformerLens, GPU, mechanistic interp)
└── HFQuantizedClient     (bitsandbytes int4, inference-only)
```

**Section 6 — Key Data Schemas**

List the 5 most important dataclasses/Pydantic models with their fields:
`Pattern`, `DesignRequest`, `DesignResponse`, `CompositionGraph`,
`EvaluationResult`.

---

### Tier 1 — `llm/` package

Files in order:

1. **`llm/base_client.py`** — add docstrings to `BaseLLMClient`, `LLMConfig`,
   `LLMResponse` and all public methods. Include a one-line class docstring for
   each. The `LLMConfig` dataclass fields should have inline comments if they
   aren't self-explanatory.

2. **`llm/hf_local_client.py`** — already has a module docstring. Add/improve:
   - Class docstring for `HFLocalClient` (mention the GPU/fp16/TransformerLens context)
   - Docstrings for `_activation_patch_sequential` and `_activation_patch_batched`
     (these are the most complex private methods; document the tradeoff)
   - `logit_lens`, `collect_activations`, `hook_names_for_component` already have
     docstrings — review for completeness only

3. **`llm/ollama_client.py`**, **`llm/openai_client.py`**, **`llm/claude_cli_client.py`**,
   **`llm/hf_quantized_client.py`** — add module docstrings and class/method
   docstrings. These are thin wrappers; one-liners suffice for most methods.

4. **`llm/llm_cache.py`** — add module and class docstrings.

5. **`llm/prompt_templates.py`** — add module docstring + docstrings for any
   public template functions.

6. **`llm/__init__.py`** — add a brief module docstring listing the exported names.

---

### Tier 2 — `api/`, `composition/`, `evaluation/`, `retrieval/`

For each file: read the file first, then add docstrings. Do not guess — if a
function's behaviour is unclear from reading, document what the code actually does.

**`api/pattern_system.py`**
- `PatternBasedDesignSystem` class: docstring explaining it's the top-level
  orchestrator and listing the 4 pipeline stages.
- `design()`: full-form docstring (most important public method in the system).
- `_select_patterns()`, `_compose_design()`, `_check_constraints()`: one-liners.
- `explain_design()`: full-form docstring.

**`composition/graph_composer.py`**
- `GraphComposer` class: add an ASCII diagram of the 4 composition strategies
  inside the class docstring.
- `CompositionGraph`: docstring explaining it wraps a NetworkX DiGraph.
- `PatternCompatibilityChecker.check_compatibility()`: full-form docstring.
- `DependencyResolver.resolve_dependencies()`: full-form docstring.
- Remaining public methods: one-liners.

**`evaluation/evaluator.py`**
- `PatternEvaluator` class: docstring explaining Aegis-style scoring.
- `evaluate_composition()`: full-form docstring (include the scoring formula:
  `score = max(0, 1.0 - sum(severity_weights)`).
- `_calculate_score()`, `_assess_risk()`: one-liners with the severity weights
  mentioned in `_calculate_score`.
- `Issue`, `EvaluationResult`, `DesignComposition` dataclasses: inline field
  comments where field names aren't self-explanatory.

**`retrieval/pattern_retrieval.py`**
- Module docstring with a note on the two retrieval modes (keyword vs semantic).
- `PatternRetriever` class + all public methods.

**`retrieval/semantic_retriever.py`**
- Module docstring explaining ChromaDB dependency and graceful degradation.
- `SemanticRetriever` class + `retrieve()`, `add_patterns()`.

---

### Tier 3 — `interpretability/` package

All 7 files. Each file already has a module docstring — review and expand if
the diagram or class inventory is missing.

For each file, add:
- Class docstrings for every class (one-liner or full-form as appropriate)
- Method docstrings: full-form for methods with complex parameters or side effects;
  one-liner for everything else

Priority within the package:
1. `interpretability_hooks.py` — the integration layer; add an ASCII diagram of
   the 4 hook points in the module docstring
2. `probing_classifiers.py` — `LinearProbe.train()` and `test()` need full-form
3. `behavioral_analyzer.py` — `detect_hallucination()`, `detect_sycophancy()`
4. `mechanistic_analyzer.py` — key analysis methods
5. `model_steering.py`, `perturbation_analyzer.py`, `circuit_discovery.py`,
   `faithfulness_metrics.py`, `sparse_autoencoder.py`, `tuned_lens.py`

---

### Tier 4 — `experiments/` scripts

Each script already has a module docstring (usage instructions). Review and
expand if the scientific question is not stated.

**Required for every experiment script:**
Module docstring must contain:
```
Scientific question:
    <one sentence>

Method:
    <two sentences max>

Inputs:
    <list of input files or args>

Outputs:
    <output file names and what they contain>
```

Public helper functions (build_prompt, make_problems, etc.): one-liners only.
`main()`: no docstring needed (the module docstring + arg parser cover it).

Experiments to process:
- `q1_activation_patching.py`, `q1_control.py`, `q1_head_decomp.py`
- `q1_mlp_producer.py`, `q1_b_compare.py`, `q1_path_patch.py`, `q1_logit_lens.py`
- `q2_build_dataset.py`, `q2_build_dataset_lenmatched.py`
- `q2_collect_activations.py`, `q2_train_probes.py`, `q2_steer.py`
- `q2_steerability_decodability.py`, `q2_ffn_attn_decomp.py`
- `q2_coherent_irrelevant.py`
- `q3_cot_faithfulness.py`
- `experiment_runner.py`, `embedding_comparison.py`

---

### Tier 5 — `patterns/`, `tests/`, top-level scripts

**`patterns/schema.py`** — docstrings on `Pattern`, `PatternImplementation`,
`PatternLibrary` and their key methods.

**`patterns/sample_patterns.py`** — module docstring.

**`tests/`** — module docstring for each file explaining what it tests.
Individual test functions: one-liner only if the test name isn't fully clear.

**Top-level scripts** (`run_full_demo.py`, `example.py`, `test_llm_integration.py`,
etc.) — module docstring explaining what the script demonstrates and how to run it.

---

## Inline comments for complex logic

Inside function bodies, add comments when the logic is non-trivial. Three tiers:

**Tier A — magic constant or constraint** (one end-of-line comment):
```python
temperature = max(float(temperature), 1e-4)  # TL generate() rejects temp=0.0
```

**Tier B — non-obvious single step** (one-line comment above the line):
```python
# N//2 pairing maximises index separation across the 21-pattern library
j = (i + N // 2) % N
```

**Tier C — complex block** (short block comment before the section):
```python
# Batched patching: stack max_patch_pos copies of the corrupted input so
# each element i patches exactly position i. One forward pass per layer
# instead of one per (layer, position). Trades VRAM for wall-clock time.
batch_tokens = corrupted_tokens.repeat(max_patch_pos, 1)
```

**Decision rule**: add a comment if a competent Python reader who hasn't seen
this codebase would pause and ask "why?" when reading the line. Skip it if
the variable name or context already answers that question.

Apply this to:
- All non-trivial loops, conditionals, or mathematical expressions in
  `llm/hf_local_client.py` (patching logic, fp16 handling)
- Scoring formulas in `evaluation/evaluator.py`
- Graph traversal logic in `composition/graph_composer.py`
- Probe training splits and AUC calculations in `interpretability/probing_classifiers.py`
- Any experiment script section whose logic implements a research design decision
  (e.g. why garbled tokens are sampled from *other* patterns' context blocks,
  why resid_pre is used instead of resid_post, why the last token position is
  chosen for probing)

---

## What NOT to do

- Do not add docstrings to `__init__` methods that only do `self.x = x` for
  each argument — the class docstring + type annotations cover that.
- Do not add `:param:` / `:returns:` RST-style tags — use the Google-style
  `Args:` / `Returns:` format shown above.
- Do not add `# type: ignore` or change any type annotations.
- Do not change any logic, even "obviously wrong" logic — document it as-is.
- Do not narrate obvious code (`i += 1  # increment i`).
- Do not create a `docs/` directory except for `docs/ARCHITECTURE.md`.

---

## Verification

After completing all tiers, run this audit and confirm < 10 hits in the
non-test, non-experiment codebase:

```bash
python3 -c "
import ast, os
missing = []
SKIP_DIRS = {'.venv', '.venv_gpu', '__pycache__', '.chroma', 'docs'}
SKIP_PREFIXES = ('test_', 'tests/')
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.')]
    for f in files:
        if not f.endswith('.py'): continue
        path = os.path.join(root, f).lstrip('./')
        if any(path.startswith(p) for p in SKIP_PREFIXES): continue
        try:
            tree = ast.parse(open(os.path.join(root, f)).read())
        except:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith('_'): continue
                if not ast.get_docstring(node):
                    missing.append(f'{path}::{node.name}')
print(f'Missing: {len(missing)}')
for m in missing: print(' ', m)
"
```

Also check that no file changed in a non-documentation way:
```bash
git diff --stat HEAD
```
All changes should be in `.py` files only, and `git diff HEAD -- <file>` should
show only additions inside docstrings.

---

## Commit

```bash
git add -u
git add docs/ARCHITECTURE.md
git commit -m "$(cat <<'EOF'
Add full codebase documentation

Module, class, and function docstrings across all packages. ASCII block
diagrams in docs/ARCHITECTURE.md and in key module docstrings
(api/pattern_system.py, composition/graph_composer.py,
interpretability/interpretability_hooks.py). Experiment scripts now
state scientific question, method, inputs, and outputs explicitly.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
EOF
)"
```

Push via:
```bash
bash scripts/code-push.sh mirdattamir/pattern-eval-system
```

---

## Stop conditions

- If a file cannot be parsed by `ast.parse` (syntax error): skip it, note it.
- If a class or function's behaviour is genuinely ambiguous from reading the
  code alone: write `# TODO: verify behaviour` and move on — do not invent.
- If the session runs long: commit Tiers 0–2 as a partial commit, note
  remaining tiers in the commit message.
