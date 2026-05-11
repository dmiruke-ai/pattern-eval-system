# Interpretability Extensions — Survey & Design Sketches

This document catalogs the broader landscape of interpretability methods for
DNNs / classical ML / LLMs, then sketches how each could be implemented as a
module inside `pattern-eval-system`. It is the companion to
`INTERPRETABILITY_GUIDE.md` (which covers what's already shipped) — this file
covers what could be added next, with file paths, public APIs, and effort
estimates.

---

## 0. Where the repo stands today

The pipeline is:

```
Problem → Pattern Retrieval → Pattern Composition → Evaluation → Refinement
```

Interpretability stack already in place:

- `interpretability/behavioral_analyzer.py` — hallucination, sycophancy,
  constraint adherence
- `interpretability/mechanistic_analyzer.py` — attention patterns
  (TransformerLens-ready), token attribution (Captum), activation tracing
- `interpretability/interpretability_hooks.py` — 4 hook points (post-retrieval,
  post-selection, post-composition, post-evaluation)
- `experiments/experiment_runner.py` — A/B harness with p-values for 4
  experiment types
- Dashboard surfaces all of this from pre-generated `output_*.json` files

LLM access is currently **API-only** via `llm/` clients (Ollama, Claude CLI,
OpenAI). Several methods below need direct model internals — that requires
adding a local HuggingFace client.

---

## 1. Taxonomy of interpretability methods

Organized by the question each approach answers.

### 1.1 Post-hoc attribution — "which inputs mattered?"

- **SHAP / LIME** — model-agnostic feature attribution via local surrogates.
  Classic ML baseline.
- **Integrated Gradients, SmoothGrad, GradCAM** — gradient-based saliency.
  Captum has all of these; the repo currently uses a subset.
- **Influence functions** (Koh & Liang) — "which *training examples* most
  shaped this prediction?" Tractable approximations exist for LLMs
  (Grosse et al. 2023).
- **Attention rollout / flow** — multi-layer attention aggregation. Cheap, but
  faithfulness is contested.

### 1.2 Mechanistic interpretability — "what circuits are firing?"

- **Activation patching / causal tracing** (ROME, Meng et al.) — swap
  activations between two prompts to localize where a fact lives. The current
  go-to causal method.
- **Sparse autoencoders (SAEs)** — Anthropic/DeepMind frontier. Decompose
  dense activations into thousands of monosemantic features, then steer/ablate
  features to confirm causal role.
- **Transcoders / crosscoders** — newer variants that handle MLPs better than
  SAEs.
- **Circuit discovery** (ACDC, EAP, attribution patching) — automated search
  for the subgraph responsible for a behavior.
- **Logit lens / tuned lens** — decode hidden states layer-by-layer to watch
  beliefs form.
- **Probing classifiers** — train linear probes on hidden states to detect
  "does this layer encode X?" Watch out for the *probing fallacy* (information
  present ≠ used).

### 1.3 Concept-based — "which human concepts does the model use?"

- **TCAV** (Testing with Concept Activation Vectors) — define a concept by
  examples, measure directional sensitivity.
- **Concept bottleneck models** — force the network through a layer of
  human-named concepts. Interpretable by construction, costs some accuracy.
- **SAE-feature labeling** — auto-label discovered SAE features with an LLM.

### 1.4 Causal & counterfactual — "would the output change if…?"

- **Counterfactual explanations** (Wachter et al.) — minimal input change that
  flips the prediction.
- **Causal mediation analysis** — quantify how much of an effect flows through
  a given component.
- **Ablation studies** — zero out heads/layers/neurons, measure capability
  loss. Crude but informative.
- **Representation engineering / RepE** — find linear directions for concepts
  (honesty, refusal) and intervene.

### 1.5 Example-based & retrieval

- **Prototypes & criticisms** (MMD-critic) — "the model sees this input as
  similar to these training points."
- **k-NN over hidden states** — same idea, scales to LLMs.
- **Influence functions** (also fits here) — links predictions back to
  training data.

### 1.6 Behavioral / black-box (extends what's already in the repo)

- **Contrast sets / minimal pairs** — hand-crafted near-duplicates to test
  specific capabilities.
- **CheckList** (Ribeiro et al.) — behavioral test suites for NLP.
- **Adversarial probing** — red-teaming, jailbreak suites, prompt
  perturbations.
- **Chain-of-thought faithfulness tests** — does the model's stated reasoning
  actually drive its answer? Often no (Turpin et al. 2023).
- **Sycophancy / sandbagging benchmarks** — partially covered by the repo
  already; Anthropic's evals have more.

### 1.7 Visualization

- **Feature visualization** (Olah et al.) — synthesize inputs that maximally
  activate a neuron. Vision-heavy.
- **Activation atlases** — 2D maps of activation space (UMAP/t-SNE).
- **BertViz / exBERT** — interactive attention viz (`bertviz` already in
  requirements).

### 1.8 Surrogate & distillation

- **Train a decision tree / linear model to mimic the DNN** — fits well for
  tabular ML, less so for LLMs.
- **Symbolic distillation** — extract rules or programs from neural behavior.

### 1.9 Methodology — how to *evaluate* interpretability itself

Often missed. Methods themselves need scoring:

- **Faithfulness** — does the explanation actually reflect what the model
  does? (Sanity checks per Adebayo et al.)
- **Plausibility** — does it look reasonable to a human? Easy to game.
- **Simulatability** — can a human predict the model's output given the
  explanation?
- **Stability** — small input change → small explanation change?

### 1.10 LLM- and agent-specific frontier

- **Steering vectors** (activation addition) — add a vector to residual stream
  to shift behavior. Cheap intervention.
- **Process supervision / step-level RM** — interpretable scoring of reasoning
  chains.
- **Tool-use trace analysis** — for agentic systems: which tool calls causally
  determined the outcome?
- **Debate, weak-to-strong generalization, scalable oversight** —
  alignment-flavored interpretability for capabilities humans can't directly
  verify.
- **Honest-AI probes** — linear probes for the model's "internal belief" vs.
  its stated answer.

---

## 2. Design sketches by feasibility tier

Three tiers, ordered by how much new infrastructure each requires. Each method
follows the same template: question answered, repo integration point, public
API, output JSON, effort estimate.

### Tier 1 — Black-box, works with existing LLM clients

No new dependencies. Each = new module in `interpretability/` + experiment in
`experiments/` + `output_*.json` for the dashboard.

#### 1A. Counterfactual retrieval — `interpretability/counterfactual_analyzer.py`

**Answers**: which retrieved pattern was actually load-bearing for the LLM's
output?

**Integration**: post-retrieval hook (after `retrieval/pattern_retrieval.py`).

**API**:

```python
class CounterfactualAnalyzer:
    def analyze(self, query: str, retrieved: list[Pattern], llm_fn: Callable) -> CounterfactualReport:
        # 1. Get baseline output: llm_fn(query, retrieved)
        # 2. For each pattern p in retrieved:
        #      output_minus_p = llm_fn(query, retrieved \ {p})
        #      delta[p] = edit_distance(baseline, output_minus_p)  # or semantic sim
        # 3. Rank patterns by delta — high delta = load-bearing
```

**Output** (`output_counterfactual_analysis.json`):

```json
{
  "baseline_hash": "...",
  "patterns": [
    {"id": "circuit_breaker", "delta": 0.62, "load_bearing": true}
  ]
}
```

**Cost**: N+1 LLM calls per query (N = retrieved patterns). Cache-friendly.
**~1 day.**

#### 1B. CoT faithfulness — `interpretability/cot_faithfulness.py`

**Answers**: does the LLM's stated reasoning actually drive its conclusion, or
is it post-hoc rationalization? (Turpin et al. 2023)

**Integration**: post-evaluation hook — runs on the *Evaluation Suggestions*
LLM output, which already generates a justification.

**API**:

```python
class CoTFaithfulnessChecker:
    def check(self, prompt: str, reasoning: str, conclusion: str, llm_fn) -> FaithfulnessScore:
        # Method 1 (paraphrase): rewrite reasoning, re-prompt for conclusion.
        #   If conclusion flips, reasoning wasn't faithful.
        # Method 2 (early-answering): truncate reasoning at k tokens,
        #   check if conclusion stable across k.
        # Method 3 (adding mistakes): inject a wrong step, see if conclusion
        #   still claims to follow.
```

**Output**: per-hook faithfulness score in `output_cot_faithfulness.json`;
aggregate into the Overview tile.

**Cost**: 3–5× LLM calls per check. **~2 days.**

#### 1C. Contrast sets / minimal pairs — `experiments/contrast_set_runner.py`

**Answers**: does the model handle small, targeted perturbations correctly?

**Integration**: extends `experiments/experiment_runner.py` with a fifth
experiment type.

**Design**: hand-author (or LLM-generate then human-review) pairs of queries
that differ in one design-relevant dimension:

- "API client with retry" vs. "API client without retry" → must produce
  different pattern sets
- "high-throughput queue" vs. "high-reliability queue" → must surface
  different tradeoff patterns

Score = fraction of pairs where retrieval correctly diverges.

**Output**: `output_contrast_results.json` — sample size, accuracy, failed
pairs for manual review.

**Cost**: **~2–3 days** (most of the work is curating the dataset).

#### 1D. Influence-function-lite — `interpretability/pattern_influence.py`

**Answers**: which pattern in the *library* (not just retrieved) most shapes
the output distribution?

**Design**: true ablation across the library is too expensive; approximate:

- For each pattern p, compute
  `embedding_similarity(query, p) * retrieval_rank(p)` as a proxy
- Better: leave-one-out at the library level for a small held-out query set,
  regress output similarity on which patterns were present

**Cost**: O(library_size × eval_set). **~2 days.** Closest cheap analog to
influence functions.

#### 1E. Interpretability-method evaluation — `interpretability/method_evaluator.py`

**Answers**: are *your interpretability methods themselves* trustworthy?
(Sanity checks per Adebayo et al.)

**Integration**: a meta-layer over the existing analyzers. Runs the analyzer
on (a) the real model and (b) a randomized-weights / shuffled-retrieval
control. If outputs are identical, the analyzer isn't measuring anything.

**API**:

```python
class MethodEvaluator:
    def faithfulness(self, analyzer, real_input, control_input) -> float: ...
    def stability(self, analyzer, input, perturbations: list) -> float: ...
    def simulatability(self, analyzer_output, human_predictions) -> float: ...
```

**Cost**: low — re-uses existing analyzers. **~2 days.** Likely the most novel
contribution since most repos skip self-evaluation of interpretability tools.

---

### Tier 2 — Requires a local HuggingFace model

These need direct access to model internals (residual stream, attention,
MLPs). The current Ollama path won't work — add `llm/hf_local_client.py`
wrapping a small open model (e.g., `google/gemma-2-2b`,
`meta-llama/Llama-3.2-1B`) via `transformer_lens.HookedTransformer`.

**One-time setup cost**: ~1 day for the HF client + integration. Each method
below is incremental after that.

#### 2F. Activation patching — `interpretability/activation_patcher.py`

**Answers**: which *layer* and *token position* of the forward pass is
causally responsible for hallucinating a pattern component?

**API**:

```python
class ActivationPatcher:
    def patch(self, clean_prompt, corrupted_prompt, target_token,
              component='resid_pre'):
        # Cache clean activations
        # Run corrupted forward pass, patching one layer/position at a time
        # Return 2D grid: how much does patching restore the clean output?
```

**Use case**: corrupted = query with retrieved patterns *removed* from
context; clean = query with retrieved patterns *present*. Patching reveals
where retrieved-pattern information enters the answer.

**Output**: 2D heatmap (layer × position) → new dashboard page.

**Cost**: **~3–5 days.**

#### 2G. Logit lens / tuned lens — `interpretability/logit_lens.py`

**Answers**: at which layer does the LLM "decide" on each output token?

**Implementation**: project every layer's residual stream through the
unembedding (or a tuned affine map for tuned lens). Plot top-k tokens per
layer.

**Use case**: when LLM outputs a hallucinated component name, watch which
layer first promotes it into the top-k. Early = memorized from pretraining;
late = synthesized from context.

**Cost**: **~1 day** once HF client exists. Very visual — dashboard-friendly.

#### 2H. Probing classifiers — `interpretability/probes.py`

**Answers**: does layer L *encode* "is this retrieval relevant?" (vs. just
"is this token English?")

**API**:

```python
class LinearProbe:
    def fit(self, activations: Tensor, labels: Tensor): ...  # logistic regression
    def evaluate(self, test_activations, test_labels) -> AUC: ...
```

**Workflow**: for each of the 4 hook points, collect activations + ground-truth
labels (e.g., "did the LLM hallucinate?" "did it satisfy the constraint?").
Train a probe per layer. Plot AUC-vs-layer.

**Caveat**: the probing fallacy — pair with activation patching to confirm
information is *used*, not just *present*.

**Cost**: **~2–3 days.** Small extra dependency (`scikit-learn`).

#### 2I. Steering vectors / activation addition — `interpretability/steering.py`

**Answers**: can we *intervene* to reduce hallucination by adding a vector to
the residual stream?

**API**:

```python
class SteeringVector:
    def derive(self, positive_examples, negative_examples, layer) -> Tensor:
        # mean(activations_pos) - mean(activations_neg) at chosen layer
    def apply(self, model, vector, layer, strength) -> patched_model:
        # forward hook that adds strength*vector to layer output
```

**Use case**: derive a "stay grounded" direction from (hallucinating,
grounded) example pairs. Apply at inference. Measure hallucination delta with
the existing behavioral analyzer.

**Significance**: this is the bridge from "interpret" to "control."

**Cost**: **~3 days.**

#### 2J. Pre-trained SAE features — `interpretability/sae_analyzer.py`

**Answers**: which monosemantic features activate when the LLM processes
pattern descriptions?

**Do not train your own** — use existing: GemmaScope (Google), Llama-Scope,
or Anthropic's released SAEs.

**Workflow**:

1. Load pre-trained SAE for chosen model+layer
2. Run forward pass on pattern descriptions, capture residual stream
3. Encode through SAE → sparse feature vector
4. Find top-activating features, look up human labels (Neuronpedia API has
   these)
5. Correlate features ↔ pattern categories

**Cost**: **~3–5 days.** Highest research-payoff in this tier; SAEs are the
current frontier.

#### 2K. Circuit discovery (ACDC / Attribution Patching) — `interpretability/circuit_finder.py`

**Answers**: what is the *minimal subgraph* of attention heads + MLPs that
implements "retrieving a circuit-breaker pattern when asked about API
resilience"?

**Use existing libraries**: `acdc` or `eap` (edge attribution patching).

**Cost**: **~5+ days.** Methodology is fiddly and small models have weaker
circuits than published GPT-2 results. **Lowest-priority Tier-2 method**
unless a paper is the goal.

---

### Tier 3 — Heavyweight / specialized

Listed for completeness; each is a multi-week project.

| Method | Why heavyweight | When worth it |
|---|---|---|
| Train your own SAE | Millions of activation samples + days of GPU | Only if no pre-trained SAE exists for chosen model |
| Transcoders / crosscoders | Newer, fewer tools | Active research — wait 6 months for tooling to stabilize |
| Feature visualization (synthetic max-activating inputs) | Mostly a vision technique; weak for text | Skip for LLM work |
| Mechanistic anomaly detection | Requires anomaly labels at scale | Skip unless there's a security application |

---

## 3. Suggested implementation order

**If the goal is research depth with manageable scope**:

1. Counterfactual retrieval (Tier 1A) — cheapest, directly relevant to the
   repo's RAG-grounding thesis
2. CoT faithfulness (Tier 1B) — exposes whether the *Constraint Validation*
   and *Evaluation Suggestions* hooks actually do what they claim
3. Interpretability-method evaluation (Tier 1E) — gives the whole stack
   credibility
4. HF client + Logit lens (Tier 2 setup + 2G) — first mechanistic addition,
   visually compelling
5. Activation patching (Tier 2F) — the workhorse causal method
6. Pre-trained SAE features (Tier 2J) — frontier method, paper-worthy

**If the goal is product** (better dashboard, more confidence per query):
stop at Tier 1, skip Tier 2 entirely. Tier 2 earns its keep only when writing
a paper or building tooling for other interpretability researchers.

---

## 4. Common module skeleton

Each new analyzer follows the pattern in
`interpretability/behavioral_analyzer.py`:

```python
class XAnalyzer:
    def __init__(self, config: dict): ...
    def analyze(self, **inputs) -> XReport: ...
    def to_json(self, report) -> dict: ...  # for output_*.json

# Register in interpretability_hooks.py
HOOKS = {
    "post_retrieval": [..., XAnalyzer().analyze],
    ...
}
```

Dashboard side: one new page in `dashboard/app.py` per analyzer, reading its
`output_*.json`. The existing 6 pages set the template.

---

## 5. References

- Adebayo et al. — *Sanity Checks for Saliency Maps* (faithfulness evaluation)
- Grosse et al. 2023 — *Studying Large Language Model Generalization with
  Influence Functions*
- Meng et al. — *Locating and Editing Factual Associations in GPT* (ROME,
  activation patching)
- Turpin et al. 2023 — *Language Models Don't Always Say What They Think*
  (CoT faithfulness)
- Anthropic — *Scaling Monosemanticity* (SAEs)
- Koh & Liang — *Understanding Black-box Predictions via Influence Functions*
- Olah et al. — *Feature Visualization*, *Circuits* thread
- Wachter et al. — *Counterfactual Explanations Without Opening the Black Box*
