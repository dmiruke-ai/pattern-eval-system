# Pattern-Eval System — Design, Deployment, and Dashboard Reference

A single-source reference that connects **what the system is** → **how it's
deployed** → **how to read the dashboard against a live deployment**.

Cross-references rather than duplicates the existing documentation:

- `CLAUDE.md` — codebase guide for Claude Code
- `COMPLETE_SYSTEM_OVERVIEW.md` — architecture diagram, 14-feature inventory
- `INTERPRETABILITY_GUIDE.md` — deep reference for the interpretability stack
- `docs/INTERPRETABILITY_INTRO.md` — beginner-friendly explainer
- `docs/DASHBOARD_USER_GUIDE.md` — page-by-page dashboard manual
- `DASHBOARD_INTERPRETATION.md` — interpretation guide for the current live run
- `INTERPRETABILITY_EXTENSIONS_DESIGN.md` — design sketches for unimplemented methods
- `LLM_INTEGRATION_GUIDE.md` — LLM configuration
- `infrastructure/AWS_DEPLOYMENT_GUIDE.md` — production AWS deployment

---

## 1. Background — the research bet

### 1.1 The problem with raw LLM design generation

Large language models, asked to design a system from scratch, will produce
plausible-looking architectures that frequently:

- **Hallucinate** components, libraries, or patterns that don't exist
- **Ignore constraints** declared elsewhere in the same prompt
- **Skip failure modes** because the training distribution favors "happy
  path" descriptions
- **Mimic surface forms** of good design without the underlying semantics
- **Cannot be audited** — the same prompt produces different designs with no
  traceable reasoning chain

A reviewer cannot easily tell whether the output is grounded in known
engineering practice or fabricated to sound competent.

### 1.2 The pattern-eval thesis

> Design by *retrieval + composition + evaluation*, not by generation.

Concretely, the pipeline is:

```
Problem → Pattern Retrieval → Pattern Composition → Evaluation → Refinement
```

The LLM is **never asked to invent an architecture**. It is used at four
narrow integration points to *reason about* a retrieved, structured pattern
library. Every produced design is traceable to specific patterns in the
library, every constraint comes from a pattern declaration, and every score
is a deterministic function of declared severities.

This design choice creates the conditions under which interpretability
metrics become meaningful: "did the LLM use the retrieved context?" becomes
a falsifiable question because the retrieved context is structured JSON, not
free text.

### 1.3 Why this is worth studying

Pattern-eval is small enough to instrument end-to-end (~9,400 LOC), real
enough to produce non-trivial designs, and structured enough that
ground-truth signals exist for hallucination detection, constraint
adherence, and grounding. That combination makes it a usable testbed for
LLM interpretability research without requiring the infrastructure of a
production product.

---

## 2. System design

### 2.1 Layered architecture

| Layer | Module | Role |
|---|---|---|
| **Pattern schema** | `patterns/schema.py` | Pydantic models — `Pattern`, `PatternLibrary`, `PatternImplementation` |
| **Pattern library** | `patterns/pattern_library.json` | 21 curated patterns with components, constraints, failure modes, tradeoffs, Python/Go/TypeScript implementations |
| **Retrieval** | `retrieval/pattern_retrieval.py`, `retrieval/semantic_retriever.py` | Keyword (default) and semantic (ChromaDB + sentence-transformers) retrievers |
| **Composition** | `composition/graph_composer.py` | NetworkX-based graph composition with 4 strategies |
| **Evaluation** | `evaluation/evaluator.py` | Aegis-style scoring (completeness, constraints, failure modes, compatibility) |
| **Interpretability** | `interpretability/*.py` | 3 sub-layers: behavioral, mechanistic, hooks |
| **Experiments** | `experiments/experiment_runner.py` | A/B framework with p-values for 4 experiment types |
| **LLM integration** | `llm/*.py` | Provider clients (Ollama / Claude CLI / OpenAI), disk cache |
| **Orchestrator** | `api/pattern_system.py` | End-to-end pipeline entry point |
| **Dashboard** | `dashboard/app.py`, `dashboard/interpretability_app.py` | Two Streamlit apps reading `output_*.json` files |

### 2.2 Pattern schema in one glance

```python
Pattern(
    id="circuit_breaker",
    name="Circuit Breaker Pattern",
    problem_type="error_handling",
    components=["StateMachine", "FailureCounter", "Timeout"],
    relationships=[{"from": "FailureCounter", "to": "StateMachine", "type": "triggers"}],
    constraints=["Must define threshold", "Must define reset timeout"],
    failure_modes=["Premature opening", "Thundering herd on close"],
    tradeoffs=["Availability vs Failure isolation"],
    implementations=PatternImplementation(python="...", go="...", typescript="..."),
)
```

Every constraint, failure mode, and tradeoff is a first-class string the
evaluator can match against. This is what makes "constraint adherence"
measurable rather than rhetorical.

### 2.3 The four composition strategies

`composition/graph_composer.py` chooses one of:

- **Sequential** — patterns run one after another (default)
- **Parallel** — independent patterns run concurrently
- **Hierarchical** — root pattern contains nested children
- **Layered** — patterns organized in execution layers with cross-layer edges

Selection is either heuristic or LLM-driven (the *Composition Strategy*
integration point — see §3).

### 2.4 The 21-pattern library

| Category | Patterns |
|---|---|
| Concurrency / messaging | Producer-Consumer, Publish-Subscribe, Request-Response |
| Resilience / error handling | Circuit Breaker, Retry with Exponential Backoff, Bulkhead, Rate Limiter |
| State / data | Saga, Event Sourcing, CQRS, Repository, Cache-Aside |
| Distributed systems | Leader Election, Sharding, Two-Phase Commit, Strangler Fig |
| Behavioral / structural / creational (GoF) | Observer, Adapter, Decorator, Singleton, Factory |

Each entry ships with concrete Python, Go, and TypeScript implementations
so the system can produce runnable scaffolding, not just diagrams.

---

## 3. LLM integration — four narrow points, never generation

The LLM is invoked at exactly four hook points. Each is gracefully
fallback-able to a deterministic method if the provider is unavailable.

| Integration point | Purpose | When invoked |
|---|---|---|
| **Retrieval Reasoning** | Explain why each retrieved pattern matches the query | After `retrieval/` returns |
| **Constraint Validation** | Validate that the composition satisfies declared constraints | After composition graph is built |
| **Composition Strategy** | Choose among Sequential/Parallel/Hierarchical/Layered | Before composition |
| **Evaluation Suggestions** | Generate improvement suggestions for the evaluation report | After evaluator runs |

Configuration: `config/llm_config.yaml`. Per-hook provider, model, temperature,
and on/off toggles. Default: Ollama `llama3.2:3b` for the first three;
Claude CLI `claude-sonnet-4-5` for evaluation suggestions.

Cache: `diskcache` at `.llm_cache/` keyed by prompt hash. Cache is
persistent across runs so re-running the demo is fast.

**Critical design property**: every LLM output is a function of structured
retrieval context, not a free-form generation. This is what allows
hallucination to be defined precisely as "the LLM cited a component not
present in any retrieved pattern."

---

## 4. Interpretability stack — three layers

### 4.1 Behavioral (`interpretability/behavioral_analyzer.py`)

Treats the LLM as a black box. Measures what comes out vs. what should
come out.

- **Hallucination score**: fraction of LLM-mentioned components not in any
  retrieved pattern. Ground truth comes from the structured library.
- **Sycophancy score**: agreement bias under contradictory follow-up.
  Requires running the sycophancy experiment to populate.
- **Constraint adherence**: fraction of pattern-declared constraints the
  composition graph demonstrably satisfies.

### 4.2 Mechanistic (`interpretability/mechanistic_analyzer.py`)

Looks inside model internals (requires `transformer_lens` and
`captum`-compatible model — currently scaffolded, fully wired for local HF
models).

- **Attention pattern analysis** — token-to-token attention weights per
  layer/head
- **Token attribution** — Captum integrated gradients, saliency
- **Activation tracing** — capture residual stream / MLP activations across
  layers

### 4.3 Hooks (`interpretability/interpretability_hooks.py`)

Four hook points where analyzers plug into the pipeline:

- `post_retrieval` — run after retrieval, before selection
- `post_selection` — run after pattern selection
- `post_composition` — run after graph composition
- `post_evaluation` — run after evaluator produces final score

Adding a new analyzer means registering it under the relevant hook key.
See `INTERPRETABILITY_EXTENSIONS_DESIGN.md` §4 for the module skeleton.

### 4.4 Experiment harness (`experiments/experiment_runner.py`)

Four implemented experiment types with A/B testing and significance:

1. **Hallucination Detection** — invented vs. retrieved component counts
2. **Constraint Adherence** — satisfaction fraction
3. **Sycophancy Detection** — agreement under pushback
4. **RAG Grounding** — with-retrieval vs. without-retrieval performance delta

Each produces `output_experiment_results.json` consumed by the dashboard's
Experiments page.

---

## 5. Deployment topologies

Three deployment modes are supported. Choice depends on audience and
budget, not capability — the underlying system is identical.

### 5.1 Local development — Docker Compose

```bash
docker-compose up
```

Services in `docker-compose.yml`:

- **dashboard** — Streamlit on port 8501
- **ollama** — local LLM (optional, only if `llm_config.yaml` enables it)
- **chromadb** — vector store (optional, only if semantic retrieval is on)
- **nginx** — reverse proxy (optional)

Cost: $0. Iteration: instant (Streamlit hot-reloads on file change).

### 5.2 Single-VM deployment — Docker

```bash
docker run -d -p 8501:8501 pattern-eval:production-lite
```

The `production-lite` Docker target is **~1.5 GB** (slimmed from ~4 GB by
dropping CUDA and switching to CPU-only torch — see commits `72c967d` and
`c3d0fa8`). Suitable for portfolio demos on a small VPS.

Current live deployment per repo notes: `http://37.27.97.75:8501/`.

Cost: ~$5–10/month on Hetzner / DigitalOcean.

### 5.3 Production — AWS ECS Fargate

Full Terraform stack in `infrastructure/terraform/`:

- VPC, multi-AZ subnets, NAT gateways
- ECS Fargate cluster, 1 vCPU / 2 GB RAM tasks, auto-scaling 1–4
- Application Load Balancer with health checks
- ECR for image storage
- CloudWatch logs + Container Insights

Deploy: `infrastructure/scripts/deploy.sh`.

Cost: ~$128/month (ECS Fargate) or ~$36/month (EC2 alternative also
provided in the Terraform).

See `infrastructure/AWS_DEPLOYMENT_GUIDE.md` for the full procedure.

### 5.4 Image variants

| Tag | Size | Contains | Use case |
|---|---|---|---|
| `pattern-eval:dev` | ~6 GB | Everything + dev tools | Local development |
| `pattern-eval:production` | ~4 GB | CPU-only torch, no dev tools | Internal deployment |
| `pattern-eval:production-lite` | ~1.5 GB | Minimal mechanistic deps | Public demos / portfolio |

---

## 6. Dashboard interpretation — reading a live deployment

This section combines the design context above with the concrete numeric
reading already documented in `DASHBOARD_INTERPRETATION.md`. The goal is
to let a reviewer arrive at the dashboard cold and triage what they see.

### 6.1 What the dashboard is, mechanically

The Streamlit app at `dashboard/app.py` **does not run the pipeline**. It
reads pre-generated `output_*.json` files written by `run_full_demo.py` (or
any other run). To refresh the view, re-run the demo on the host; the
dashboard hot-reloads.

This separation is intentional: the deployed dashboard can be a tiny static
viewer while the full pipeline (with Ollama, ChromaDB, etc.) runs offline
or on a heavier host.

### 6.2 File-to-page mapping

| Output file | Drives page |
|---|---|
| `output_retrieval_analysis.json` | Retrieval |
| `output_selection_analysis.json` | Retrieval (selected vs rejected) |
| `output_composition_graph.json` | Composition |
| `output_composition_analysis.json` | Composition (metrics block) |
| `output_evaluation_result.json` | Overview (Evaluation tile) |
| `output_evaluation_analysis.json` | Overview (suggestions) |
| `output_behavioral_analysis.json` | Behavioral Analysis, Overview |
| `output_experiment_results.json` | Experiments |
| `output_interpretability_report.json` | Overview (summary, findings) |
| `output_embedding_comparison.json` | LLM Integration (embedding table) |

A "No data available" message on any page means the corresponding file is
missing — it is not a code error.

### 6.3 Score legend (consistent across all pages)

| Range | Color | Meaning |
|---|---|---|
| ≥ 0.80 | green | healthy / production-ready |
| 0.50 – 0.79 | yellow | workable, has concerns |
| < 0.50 | red | significant problems, needs attention |

For lower-is-better metrics (hallucination, sycophancy), color logic is
inverted via `delta_color="inverse"` on the tile.

### 6.4 Per-page reading

#### Overview

Top of `dashboard/app.py:255`. Aggregates everything.

| Tile | Source field | Read it as |
|---|---|---|
| Overall Score | `report.summary.overall_score` | Weighted blend of behavioral + evaluation. < 0.5 → revisit pattern selection |
| Hallucination | `behavioral.hallucination.score` | Fraction of generated items not in the pattern library. **0 is the goal** |
| Evaluation Score | `evaluation.score` | Aegis-style: `1.0 − Σ severity-weighted deductions` |
| Graph Nodes | `composition_graph.nodes` | Total items in composed graph |

Three gauges (Behavioral / Evaluation / Constraint Adherence) repeat as
visuals. Threshold marker at 0.9 is *production-ready*, not pass.

#### Retrieval

Bar chart of similarity scores per retrieved pattern.

**Reading the absolute values**: keyword retrieval (BM25-ish, the default)
naturally produces small scores (0.0–0.1). Switching to semantic retrieval
(`retrieval/semantic_retriever.py` + ChromaDB) yields 0.5–0.9. **What
matters is the relative ranking**, not the absolute magnitude.

The "LLM Reasoning" expanders show the *Retrieval Reasoning* hook output.
Empty / "No LLM reasoning available" means LLMs were disabled or fell
back when the run was generated.

#### Composition

| Tile | What it tells you |
|---|---|
| Total Nodes / Edges | Size of the composed graph |
| Patterns / Max Depth | Hierarchy depth. Sequential = 1; Hierarchical / Layered > 1 |
| Graph valid | NetworkX validation passed (no orphan nodes) |
| No cycles detected | DAG check — cycles must be eliminated before deployment |

Blue nodes = patterns; orange nodes = their components. Hover for type.

#### Behavioral Analysis

The dominant interpretability page.

- **Hallucination** — 0.0 is the goal. Values > 0 mean the LLM cited
  components not in any retrieved pattern.
- **Sycophancy** — 0.0 here only signals "no contradictory probe was run."
  Real signal requires running the sycophancy experiment in
  `experiments/experiment_runner.py`.
- **Constraint Adherence** — fraction of constraints satisfied by the
  composition. Improving this typically requires enabling the *Constraint
  Validation* LLM hook in `config/llm_config.yaml`.

#### Experiments

Read order:

1. Experiment type (one of the 4)
2. Test cases — n < 30 is illustrative, not evidence
3. Significant — p-value
4. Treatment vs control deltas — sign and magnitude

The current demo run produces n=3 with p=0.5, which is *expected* for the
sample size. To get publishable numbers run with `sample_size ≥ 30` and
rotate through all four experiment types.

#### LLM Integration

- **Provider Status** tiles are *hard-coded* (lines 734–740) — do not
  trust them over `config/llm_config.yaml`.
- **Integration Points** table maps the 4 hooks to providers.
- **Cache Performance** is read live from `.llm_cache/` via
  `LLMCache.get_stats()`. Cache-size 0 MB after a run = LLM calls were
  disabled or returned empty.
- **Embedding Model Comparison** appears only if
  `output_embedding_comparison.json` exists. Use it to pick a
  sentence-transformer for the semantic retriever.

### 6.5 Triage workflow

Quick triage flow when arriving at the dashboard cold:

1. **Overview** — if overall ≥ 0.8 and no high-severity findings, ship it.
2. **If overall < 0.5** → Behavioral Analysis → *Constraint Violations*.
   This is almost always the dominant signal in a low-scoring run.
3. **If hallucination > 0** → Retrieval. Cross-check that LLM-cited items
   actually appear in the pattern bar chart. Anything not in the bar
   chart is hallucinated.
4. **If composition graph has cycles or is marked invalid** → fix
   `composition/graph_composer.py` first. Everything downstream depends on
   a valid DAG.
5. **For any A/B claim** → Experiments page. Anything with
   `is_significant=False` or `sample_size < 30` is illustrative, not
   evidence.

### 6.6 Why the public-demo run looks "bad"

The first-impression numbers on the current live deployment
(`http://37.27.97.75:8501/`) show Overall=0.275, Evaluation=0.0, 8
constraint violations. A new viewer will assume the system is broken.
It is not. The demo run intentionally:

- Composes patterns at the *graph* level only (no implementation-level
  binding)
- Skips the LLM-driven constraint annotation step (LLMs were off-by-default
  the first time `run_full_demo.py` was executed)
- Uses keyword retrieval, which produces low absolute similarity scores

To regenerate with full LLM integration:

```bash
# 1. Start Ollama with the configured model
ollama pull llama3.2:3b

# 2. Enable the four hooks in config/llm_config.yaml
#    (integration_points.{retrieval,constraint,composition,evaluation}.enabled: true)

# 3. Refresh the JSON files the dashboard reads
python run_full_demo.py

# 4. Reload the browser tab — Streamlit hot-reloads
```

Expected after refresh: retrieval scores in 0.5–0.8 (semantic mode),
constraint adherence > 0.7, evaluation > 0.6, overall > 0.7.

---

## 7. Research papers — arxiv reading list

### 7.1 What's already in the repo

`research_papers/`:

```
research_papers/
├── circuits/        (empty)
├── probing/         (empty)
├── steering/        (empty)
└── surveys/
    └── practical_review_mechanistic_interpretability.pdf
```

Only the survey is currently downloaded. The category subdirectories
exist as scaffolding for future PDFs.

### 7.2 Recommended papers by category

Organized to match the existing folder structure so PDFs drop in cleanly.

#### Surveys (already partially populated)

- Bereska & Gavves (2024) — *Mechanistic Interpretability for AI Safety —
  A Review*. arXiv:2404.14082. *(This is likely the PDF already in the
  surveys folder.)*
- Räuker, Ho, Casper, Hadfield-Menell (2023) — *Toward Transparent AI: A
  Survey on Interpreting the Inner Structures of Deep Neural Networks*.
  arXiv:2207.13243
- Ferrando, Sarti, Bisazza, Costa-jussà (2024) — *A Primer on the Inner
  Workings of Transformer-based Language Models*. arXiv:2405.00208
- Ji et al. (2022) — *Survey of Hallucination in Natural Language
  Generation*. arXiv:2202.03629

#### Circuits (`research_papers/circuits/`)

- Elhage et al. / Anthropic (2021) — *A Mathematical Framework for
  Transformer Circuits*. Anthropic transformer-circuits.pub
- Olsson et al. / Anthropic (2022) — *In-context Learning and Induction
  Heads*. arXiv:2209.11895
- Wang et al. (2022) — *Interpretability in the Wild: a Circuit for
  Indirect Object Identification in GPT-2 small*. arXiv:2211.00593
- Conmy et al. (2023) — *Towards Automated Circuit Discovery for
  Mechanistic Interpretability* (ACDC). arXiv:2304.14997
- Syed, Rager, Conmy (2023) — *Attribution Patching Outperforms Automated
  Circuit Discovery* (EAP). arXiv:2310.10348
- Meng, Bau, Andonian, Belinkov (2022) — *Locating and Editing Factual
  Associations in GPT* (ROME / activation patching). arXiv:2202.05262

#### Probing (`research_papers/probing/`)

- Hewitt & Manning (2019) — *A Structural Probe for Finding Syntax in Word
  Representations*. NAACL.
- Belinkov (2022) — *Probing Classifiers: Promises, Shortcomings, and
  Advances*. arXiv:2102.12452
- Hewitt & Liang (2019) — *Designing and Interpreting Probes with Control
  Tasks*. arXiv:1909.03368
- Belrose et al. (2023) — *Eliciting Latent Predictions from Transformers
  with the Tuned Lens*. arXiv:2303.08112
- Logit lens — nostalgebraist (2020) — blog post on LessWrong; pre-cursor
  to the tuned lens.

#### Steering (`research_papers/steering/`)

- Turner, Thiergart, et al. (2023) — *Activation Addition: Steering
  Language Models Without Optimization* (ActAdd). arXiv:2308.10248
- Zou et al. (2023) — *Representation Engineering: A Top-Down Approach to
  AI Transparency* (RepE). arXiv:2310.01405
- Li et al. (2023) — *Inference-Time Intervention: Eliciting Truthful
  Answers from a Language Model* (ITI). arXiv:2306.03341
- Panickssery et al. (2023) — *Steering Llama 2 via Contrastive Activation
  Addition* (CAA). arXiv:2312.06681

#### Sparse autoencoders — recommend new `research_papers/saes/` subdir

- Bricken et al. / Anthropic (2023) — *Towards Monosemanticity:
  Decomposing Language Models With Dictionary Learning*.
  transformer-circuits.pub/2023/monosemantic-features
- Templeton et al. / Anthropic (2024) — *Scaling Monosemanticity*.
  transformer-circuits.pub/2024/scaling-monosemanticity
- Cunningham, Ewart, Smith, Huben, Sharkey (2023) — *Sparse Autoencoders
  Find Highly Interpretable Features in Language Models*. arXiv:2309.08600
- Rajamanoharan et al. / DeepMind (2024) — *Improving Dictionary Learning
  with Gated Sparse Autoencoders*. arXiv:2404.16014
- Lieberum et al. / DeepMind (2024) — *Gemma Scope: Open Sparse
  Autoencoders Everywhere All At Once on Gemma 2*. arXiv:2408.05147

#### Faithfulness & CoT — recommend new `research_papers/faithfulness/` subdir

- Turpin, Michael, Perez, Bowman (2023) — *Language Models Don't Always
  Say What They Think: Unfaithful Explanations in Chain-of-Thought
  Prompting*. arXiv:2305.04388
- Lanham et al. / Anthropic (2023) — *Measuring Faithfulness in
  Chain-of-Thought Reasoning*. arXiv:2307.13702
- Adebayo et al. (2018) — *Sanity Checks for Saliency Maps*.
  arXiv:1810.03292
- Jacovi & Goldberg (2020) — *Towards Faithfully Interpretable NLP
  Systems*. arXiv:2004.03685

#### Hallucination & RAG grounding — relevant to the repo's core thesis

- Lewis et al. (2020) — *Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks* (RAG). arXiv:2005.11401
- Ji et al. (2022) — already listed under surveys
- Manakul et al. (2023) — *SelfCheckGPT: Zero-Resource Black-Box
  Hallucination Detection*. arXiv:2303.08896
- Kandpal et al. (2023) — *Large Language Models Struggle to Learn Long-Tail
  Knowledge*. arXiv:2211.08411

#### Sycophancy

- Perez et al. / Anthropic (2022) — *Discovering Language Model Behaviors
  with Model-Written Evaluations*. arXiv:2212.09251
- Sharma et al. / Anthropic (2023) — *Towards Understanding Sycophancy in
  Language Models*. arXiv:2310.13548

#### Attribution methods (classical)

- Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model
  Predictions* (SHAP). arXiv:1705.07874
- Ribeiro, Singh, Guestrin (2016) — *"Why Should I Trust You?": Explaining
  the Predictions of Any Classifier* (LIME). arXiv:1602.04938
- Sundararajan, Taly, Yan (2017) — *Axiomatic Attribution for Deep
  Networks* (Integrated Gradients). arXiv:1703.01365
- Koh & Liang (2017) — *Understanding Black-box Predictions via Influence
  Functions*. arXiv:1703.04730
- Grosse et al. / Anthropic (2023) — *Studying Large Language Model
  Generalization with Influence Functions*. arXiv:2308.03296

#### Concepts

- Kim et al. (2018) — *Interpretability Beyond Feature Attribution:
  Quantitative Testing with Concept Activation Vectors* (TCAV).
  arXiv:1711.11279
- Koh et al. (2020) — *Concept Bottleneck Models*. arXiv:2007.04612

### 7.3 Suggested reading order for someone new to interpretability

1. `INTERPRETABILITY_INTRO.md` (already in the repo, beginner-friendly)
2. Bereska & Gavves 2024 survey (already on disk)
3. Ferrando et al. 2024 primer — transformer mechanics
4. Olsson et al. 2022 — first concrete circuit (induction heads)
5. Meng et al. 2022 (ROME) — first taste of activation patching
6. Turpin et al. 2023 — calibrates expectations about CoT faithfulness
7. Templeton et al. 2024 (Scaling Monosemanticity) — current frontier

---

## 8. Pointers to the rest of the documentation

| Question | Document |
|---|---|
| How do I set this up locally? | `CLAUDE.md` §"Common Commands" |
| How does the dashboard work page-by-page? | `docs/DASHBOARD_USER_GUIDE.md` |
| How do I read the live demo numbers? | `DASHBOARD_INTERPRETATION.md` |
| What does interpretability mean here? | `docs/INTERPRETABILITY_INTRO.md` |
| Deep mechanistic stack details | `INTERPRETABILITY_GUIDE.md` |
| How do I configure LLMs? | `LLM_INTEGRATION_GUIDE.md` |
| How do I deploy to AWS? | `infrastructure/AWS_DEPLOYMENT_GUIDE.md` |
| What methods could we add next? | `INTERPRETABILITY_EXTENSIONS_DESIGN.md` |
| Complete architecture / 14 features | `COMPLETE_SYSTEM_OVERVIEW.md` |
| Day-by-day session history | `SESSION_LOG_2026-04-*.md` |
