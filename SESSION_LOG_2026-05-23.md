# Session Log — May 23, 2026

**Focus**: Gap analysis → research plan → Sprint 0 execution. Killed mock-data
fallbacks across the interpretability layer, replaced placeholder p-values with
real statistics, added a proper pytest suite, and wrote the 8-week sprint plan
for Q1 → Q2 → Q3 → writeups.

**Date**: 2026-05-23
**Branch state at start**: clean, on `master` (`211fb64` — "Add session log for 2026-05-15").
**Branch state at end**: 2 commits ahead of origin (`a33dabd`, `56c1d3b`).

---

## 1. What this session was

A planning + heavy-cleanup session. Three phases:

1. **Gap analysis** of the codebase, design, and prior work — produced a
   prioritised list of research, code, testing, and presentation gaps.
2. **Plan construction** — `RESEARCH_PLAN_2026.md` covering intent, specs,
   prompt chains for Q1/Q2/Q3, and a 6-sprint plan over 8 weeks.
3. **Sprint 0 execution** — full cleanup pass, 1 commit (`a33dabd`), with a
   follow-up fix (`56c1d3b`) after a test run revealed wrong attribute names
   in the HFLocalClient tests.

---

## 2. Documents created this session

| File | Lines | Purpose |
|---|---|---|
| `RESEARCH_PLAN_2026.md` | 354 | Intent, 6 specs (cleanup + Q1/Q2/Q3 + README + tests), exact prompt chains for Q1/Q2/Q3 experiments, sprint-by-sprint task tables with hour estimates |
| `tests/test_pipeline.py` | 138 | 16 assertions covering library → retrieval → composition → evaluation |
| `tests/test_behavioral.py` | 96 | 7 assertions covering hallucination / sycophancy / constraint adherence |
| `tests/test_q1_shapes.py` | 110 | 9 assertions on `output_q1_patching.json` structure + the L0-peak primary finding |
| `tests/test_hf_client.py` | 132 | 10 assertions on HFLocalClient API (auto-skips if pythia-160m not downloaded) |

This session log file.

---

## 3. Sprint 0 changes shipped (commit `a33dabd` + fix `56c1d3b`)

### Mock-data purge (9 files)

Every `_mock_*` call site in `interpretability/` that was reached from a real
public method now raises `NotImplementedError` with a pointer to
`hf_local_client.py`. Mock method bodies were also deleted.

Files cleaned:

- `mechanistic_analyzer.py` — `extract_attention`, `compute_attribution`,
  `analyze` now raise; `_mock_attention_analysis`, `_mock_attribution`,
  `_create_mock_activation_cache`, `_create_mock_logit_analysis` deleted.
- `circuit_discovery.py` — `discover_circuit` else-branch raises.
- `tuned_lens.py` — `get_intermediate_predictions`, `find_decision_layer`,
  `trace_reasoning` raise; all `_mock_*` methods deleted.
- `probing_classifiers.py` — `LinearProbe.train/.test`,
  `ProbingAnalyzer.train_probe/.test_knowledge/.knowledge_progression`
  raise; all `_mock_*` methods deleted.
- `model_steering.py` — `discover_steering_vector`, `steer_generation`
  raise; `_mock_*` methods deleted.
- `perturbation_analyzer.py` — `ablate_feature`, `masking_study`,
  `validate_attention` raise.
- `faithfulness_metrics.py` — `roar_test` raises.
- `sparse_autoencoder.py` — `get_monosemantic_features` raises.
- `activation_patcher.py` — **deleted entirely**. Real activation patching
  lives in `hf_local_client.activation_patch()`.

### Dashboard updates

- `dashboard/interpretability_app.py` — `ActivationPatcher` import removed;
  the Activation Patching panel now shows an info message pointing to
  `experiments/q1_activation_patching.py` and `q1_figures/`.
- `dashboard/{app,interpretability_app}.py` — all 15 `st.plotly_chart` calls
  stripped of `use_container_width=True` (Streamlit deprecated the param).
  The 3 `st.dataframe` calls were left untouched — `use_container_width` is
  still valid there.

### Hook wiring

`InterpretabilityHooks.__init__` now accepts an optional `hf_client` param.
When set, `run_mechanistic_analysis()` routes to
`hf_client.get_activations()` and returns real activations at every
`resid_pre` hook. Fallback path (no hf_client, no enable_mechanistic) raises
a clear RuntimeError.

### Statistics fix

`experiments/experiment_runner.py:_calculate_significance` no longer returns
hardcoded `0.01` / `0.5`. It now:

- Uses `scipy.stats.ttest_ind_from_stats` (Welch's t-test) when
  `std_deviation > 0` and `n > 1` on both arms.
- Falls back to a two-proportion z-test (pooled SE) when only proportions
  are available.
- Returns `1.0, False` for trivially small samples.

### Misc

- `READM.md` — deleted (typo dup that had been carrying since at least
  May 11).
- `tests/` directory created with `__init__.py` + 4 test files (375 lines
  total). All 40 assertions pass: 30 with no model + 10 with pythia-160m
  (which was already cached locally from the May 15 Q1 run).

---

## 4. Sprint 0 final test counts

```
tests/test_pipeline.py        16 passed
tests/test_behavioral.py       7 passed
tests/test_q1_shapes.py        9 passed   (loads output_q1_patching.json)
tests/test_hf_client.py       10 passed   (loads pythia-160m, ~3 min)
                              ────────────
                              42 passed, 0 failed
```

---

## 5. Plan for next sessions (from `RESEARCH_PLAN_2026.md`)

### Immediate — Sprint 1A (next session, ~1 day)

- [ ] `experiments/q1_control.py` — shuffle the P2 token to a random
      unrelated vocab token, re-run patching on the same 20 pairs. Verify
      effect at L0/P2 drops to ≤0.20. Falsifies the embedding-content claim
      if the effect stays high.
- [ ] `experiments/q1_head_decomp.py` — for the Producer-Consumer pair,
      run patching with `component="attn_out"` at L1, decomposing per
      head. Identify which head(s) carry the multi-token disambiguation
      signal.
- [ ] Update `Q1_FINDINGS.md` with both results.

### Sprint 1B (next session +1, ~2–3 days)

- [ ] Add `--model` CLI arg to `q1_activation_patching.py`.
- [ ] Run on pythia-410m (24 layers, ~3 hr CPU or ~6 min GPU).
- [ ] Produce 160m vs 410m comparison figure.

### Sprint 1C (then, ~2 days)

- [ ] Draft Q1 LessWrong post. Headline figure = the L0 heatmap.

### Sprint 2 (~10 days)

- [ ] Q2 full pipeline: dataset construction → activation collection →
      probe training → steering vector validation. Wires real training
      paths into `probing_classifiers.py` and `model_steering.py`.

### Sprint 3 (~10 days)

- [ ] Q3 CoT faithfulness module (`interpretability/cot_faithfulness.py`).
- [ ] README rewrite to research framing.

Full table with hour estimates: `RESEARCH_PLAN_2026.md` Part 4.

---

## 6. Carry-forward open items

- [ ] **README rewrite** — still application-framing; Sprint 3 picks this up.
- [ ] **AWS deployment** — designed, never executed. Streamlit Cloud
      probably the right deployment target instead.
- [ ] **Root `.md` cleanup** — 20+ markdown files in the repo root is
      noise for a research artifact. Sprint 3 consolidates.

---

## 7. Files committed in this session's push

```
RESEARCH_PLAN_2026.md                       (new — 354 lines)
SESSION_LOG_2026-05-23.md                   (new — this file)
CLAUDE.md                                   (touched)
dashboard/app.py                            (Streamlit dedeprecation)
dashboard/interpretability_app.py           (Streamlit dedeprecation + AP removal)
experiments/experiment_runner.py            (real p-values)
interpretability/activation_patcher.py      (DELETED)
interpretability/circuit_discovery.py       (mock kill)
interpretability/faithfulness_metrics.py    (mock kill)
interpretability/interpretability_hooks.py  (hf_client wiring)
interpretability/mechanistic_analyzer.py    (mock kill)
interpretability/model_steering.py          (mock kill)
interpretability/perturbation_analyzer.py   (mock kill)
interpretability/probing_classifiers.py     (mock kill)
interpretability/sparse_autoencoder.py      (mock kill)
interpretability/tuned_lens.py              (mock kill)
tests/__init__.py                           (new)
tests/test_pipeline.py                      (new)
tests/test_behavioral.py                    (new)
tests/test_hf_client.py                     (new)
tests/test_q1_shapes.py                     (new)
```

Untracked (intentionally not committed, per CLAUDE.md output policy):
```
output_q1_patching.json                 (228 KB — Q1 results from May 15)
```

---

## 8. Reflection / decisions

- **Sprint 0 is the gate to all later sprints.** Until the mocks were gone
  from the dashboard codepath, any reviewer landing on the repo would see
  fake interpretability numbers. That credibility problem is now fixed.
- **The test suite is intentionally shape-focused, not value-focused.**
  Model outputs are non-deterministic and weights can change; locking down
  specific token IDs or attention values produces brittle tests. The Q1
  shape test does assert the L0-peak finding (the headline result), but
  only as a coarse "L0 > 0.75 × best mid-layer" inequality.
- **`activation_patcher.py` was a real codebase hygiene win.** 638 lines
  deleted; the same functionality now lives in 100 lines of
  `hf_local_client.activation_patch()`, which is the actually-used path.
