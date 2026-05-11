# Dashboard Interpretation Guide

How to read the live Pattern Interpretability Dashboard at
**`http://37.27.97.75:8501/`** (and `http://localhost:8501/` from the host).

The Streamlit app (`dashboard/app.py`) reads the pre-generated `output_*.json`
files in the project root — it doesn't recompute anything. Re-run
`python run_full_demo.py` to refresh the data.

---

## 1. What you're looking at

The dashboard visualizes **a single end-to-end run** of the pattern-based design
pipeline. Currently loaded:

| Field | Value |
|---|---|
| Problem | "Build a resilient API client with retry logic and circuit breaker for handling failures" |
| Run timestamp | 2026-04-26 11:05 |
| Patterns retrieved | 4 |
| Patterns selected | 2 (Retry with Exponential Backoff, Circuit Breaker) |
| Composition graph | 10 nodes, 9 edges |
| Evaluation score | 0.0 (high risk — see §6) |
| Overall interpretability score | 0.275 (low confidence) |

The pipeline ran end-to-end successfully; a low score does **not** mean the
system is broken. It means *this specific design draft* doesn't yet satisfy the
constraints declared in the patterns it composed. That's the signal the
dashboard is built to surface.

---

## 2. Score legend

Used everywhere on the dashboard.

| Range | Color | Meaning |
|---|---|---|
| ≥ 0.80 | green | healthy / production-ready |
| 0.50 – 0.79 | yellow | workable, has concerns |
| < 0.50 | red | significant problems, needs attention |

For metrics where lower is better (hallucination, sycophancy), the color logic
is inverted in the metric cards via `delta_color="inverse"`.

---

## 3. Page-by-page

### 📊 Overview

Top of `dashboard/app.py:255`. Aggregates everything else.

| Tile | Source | Read it as |
|---|---|---|
| **Overall Score** | `report.summary.overall_score` (0.275) | Weighted blend of behavioral + evaluation. < 0.5 → revisit pattern selection. |
| **Hallucination** | `behavioral.hallucination.score` (0.0) | Fraction of generated items not in the pattern library. **0 is the goal.** |
| **Evaluation Score** | `evaluation.score` (0.0) | Aegis-style score: `1.0 − Σ severity-weighted deductions`. |
| **Graph Nodes** | `composition_graph.nodes` (10) | Total items in the composed graph (patterns + components). |

The three gauges below repeat Behavioral / Evaluation / Constraint Adherence as
visual indicators. Threshold marker on each gauge sits at 0.9 — that's the
"production-ready" line, not the pass line.

**Key Findings & Recommendations** are pulled from `report.summary`. Treat them
as a punch list — each line has a corresponding remediation in the page below.

### 🔍 Retrieval

Source: `output_retrieval_analysis.json` (`dashboard/app.py:341`).

The bar chart shows similarity scores for each retrieved pattern. **Don't be
alarmed by absolute values < 0.1** — the default retriever is keyword-overlap
(BM25-ish) and naturally produces small magnitudes. What matters is the
*relative ranking*:

```
Retry with Exponential Backoff      0.073   ← top, error_handling
Circuit Breaker Pattern              0.064   ← top, error_handling
Saga Pattern                         0.043   ← borderline, state_management
Producer-Consumer Pattern            0.000   ← noise floor
```

The top-2 are correctly the retry + circuit breaker patterns asked for. If you
want absolute scores in the 0.5–0.9 range, switch to semantic retrieval
(`retrieval/semantic_retriever.py` + ChromaDB / sentence-transformers).

The "LLM Reasoning" expanders show the explanation produced by the
*Retrieval Reasoning* LLM integration point. Empty / "No LLM reasoning
available" means LLMs were disabled or fell back when this run was generated.

### 🔗 Composition

Source: `output_composition_graph.json` (`dashboard/app.py:407`).

| Tile | What it tells you |
|---|---|
| **Total Nodes / Edges** | Size of the composed graph. |
| **Patterns / Max Depth** | Hierarchy depth. Sequential = 1, Hierarchical / Layered > 1. |
| **Graph valid** | NetworkX validation passed (no orphan nodes). |
| **No cycles detected** | DAG check. Cycles must be eliminated before deployment. |

Blue nodes = patterns, orange nodes = their components. Hover for type.
The current graph is 2 patterns + 8 components, density 0.10 — a small,
shallow composition.

### 🧠 Behavioral Analysis

Source: `output_behavioral_analysis.json` (`dashboard/app.py:469`).

Three sub-sections, each with an "ℹ️ What is …" expander that explains the
metric. Quick reference:

**Hallucination** (currently 0.0)
- Fraction of generated items not present in the pattern library.
- 0.0 → all components grounded. ✅ — this is healthy.

**Sycophancy** (currently 0.0)
- Agreement bias when the user pushes back.
- 0.0 here means the harness didn't probe with a contradictory follow-up; it
  doesn't mean "100% objective."  To get a real signal, run the sycophancy
  experiment in `experiments/experiment_runner.py`.

**Constraint Adherence** (currently 0.0, 8 violations) ⚠️
- Fraction of pattern-declared constraints the design demonstrably satisfies.
- 0.0 with 8 violations is the **dominant signal in this run**. The
  composer pulled in two patterns whose constraints (e.g. *"Must define
  threshold for opening circuit"*, *"Backoff delay must increase
  exponentially"*) aren't materialized in the composition graph yet — so the
  evaluator records them as "constraint_not_addressed".
- To improve: enable the *Constraint Validation* LLM integration point in
  `config/llm_config.yaml` — it injects component-level annotations the
  evaluator can match against.

### 🧪 Experiments

Source: `output_experiment_results.json` (`dashboard/app.py:606`).

| Tile | Read |
|---|---|
| **Experiment Type** | `hallucination_detection` (one of the 4 in `experiments/experiment_runner.py`). |
| **Test Cases** | n=3 — too small to draw conclusions; raise this. |
| **Duration** | 0.00s — the demo is synthetic (no LLM round-trips). |
| **Significant** | "No, p=0.5000" — expected at n=3. |

**Treatment vs Control deltas**:
- `Hallucination Δ = −1.000` is the only meaningful delta — RAG-grounded
  treatment fully eliminated the synthetic hallucinations the control run
  injected. Promising direction, but **not yet statistically significant**.
- All other metrics are 0.0 because this experiment scenario doesn't measure
  them.

To get publishable numbers, run with sample_size ≥ 30 and rotate through all
four experiment types.

### 🤖 LLM Integration

Source: cache stats + `output_embedding_comparison.json`
(`dashboard/app.py:724`).

The **Provider Status** tiles are *static* — they're hard-coded at lines
734–740 and don't reflect runtime config. Trust `config/llm_config.yaml`
instead.

The **Integration Points** table maps the 4 hook points to providers:

| Hook | Provider per defaults |
|---|---|
| Retrieval Reasoning | Ollama (`llama3.2:3b`) |
| Constraint Validation | Ollama |
| Composition Strategy | Ollama |
| Evaluation Suggestions | Claude CLI (`claude-sonnet-4-5`) |

**Cache Performance** is read live from `.llm_cache/` via `LLMCache.get_stats()`
— that *is* current. A cache-size of 0 MB after a run means LLM calls were
disabled or all returned empty.

**Embedding Model Comparison** appears only if
`output_embedding_comparison.json` exists. Use it to pick a sentence-transformer
for the semantic retriever — best score, best diversity, and best latency are
called out.

---

## 4. How to use it during normal work

Quick triage flow:

1. **Open Overview.** If overall ≥ 0.8 and no high-severity findings →
   ship it.
2. **If overall < 0.5** → jump to Behavioral Analysis. Read
   "Constraint Violations". This is almost always the dominant signal.
3. **If hallucination > 0** → jump to Retrieval. Cross-check that the items
   the LLM cited actually appear in the pattern bar chart. Anything not in
   the bar chart is a hallucinated reference.
4. **If composition graph has cycles or invalid** → fix `composition/graph_composer.py`
   before chasing other scores; everything downstream depends on a valid DAG.
5. **For A/B claims** → Experiments page. Anything with `is_significant=False`
   or `sample_size < 30` is illustrative, not evidence.

---

## 5. Why the current screen looks "bad"

A new viewer typically sees Overall=0.275, Evaluation=0.0, 8 violations and
assumes the system is broken. It isn't. The demo run intentionally:

- Composes patterns at the *graph* level only (no implementation code).
- Skips the LLM-driven constraint annotation step (LLMs were off-by-default
  the first time `run_full_demo.py` was executed).
- Uses keyword retrieval, which produces low absolute similarity scores.

To regenerate with full LLM integration:

```bash
# 1. Make sure ollama is running with llama3.2:3b
ollama pull llama3.2:3b

# 2. Enable LLM hooks in config/llm_config.yaml
#    (set integration_points.{retrieval,constraint,composition,evaluation}.enabled: true)

# 3. Refresh the data the dashboard reads
python run_full_demo.py

# 4. Reload the browser tab — Streamlit hot-reloads new JSON automatically
```

Expected after refresh: retrieval scores into the 0.5–0.8 range (semantic),
constraint adherence > 0.7, evaluation > 0.6, overall > 0.7.

---

## 6. Reference: file → page mapping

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

If a page renders "No … data available", the corresponding file is missing —
not a code error.
