# Session Log — 2026-06-01

## Q2 Coherent-But-Irrelevant Probe (top open issue)

**Question**: Does the L3 grounding probe (AUC=1.00 on grounded-vs-garbled)
also separate coherent-but-irrelevant context from grounded context?

**Script**: `experiments/q2_coherent_irrelevant.py` (new)
**Output**: `output_q2_coherent_irrelevant.json`, `q2_figures/q2_cbi_auc_vs_layer.png`
**Directive**: `AUTONOMOUS_DIRECTIVE_Q2_CBI.md`

**Result** (21 patterns × 5 problems × 2 conditions = 210 examples):

| Layer | CBI AUC | Garbled baseline |
|-------|---------|-----------------|
| L0    | 0.500   | 0.500           |
| L1    | 0.166   | 0.829           |
| L3    | 0.290   | 1.000           |
| L7    | **0.712** (peak) | 1.000  |
| L11   | 0.610   | 1.000           |

**Interpretation**: PARTIAL-RELEVANCE. L3 is a coherence gate (detects real
pattern text vs random tokens) not a relevance gate. Partial relevance signal
at L5-L7 (max 0.71) is substantially weaker than the coherence signal.

**Fixes during development**:
- `generate()` call removed — activations only, no text generation needed
- This eliminates the fp16 NaN issue entirely (no temperature sampling)

**Files updated**: `Q2_FINDINGS.md` (new section + table), `Q2_LESSWRONG_DRAFT.md`
(lines 180 + 215 updated with actual result). Committed `bb212f6`.

---

## Documentation sprint

### Project-wide documentation (`docs/PROJECT_DOCUMENTATION.md`)

857 lines, 110 code citations. 8 sections:
1. System overview + pipeline ASCII diagram
2. Package map + import dependency tree
3. Core data schemas (Pattern, DesignRequest, DesignResponse, EvaluationResult)
4. Feature-to-code map (10 subsections, every public feature cited)
5. Data flow end-to-end example
6. Configuration reference
7. Running the system (all 14 experiment commands)
8. **Interpretability theory & tools** — Q1/Q2/Q3 theory, findings, technique-to-code table

Committed `ac3cccf`.

### Docstrings across codebase

28 files, 381 insertions. Audit: 116 missing → 0 missing.

Key additions:
- `llm/`: `LatencyMeasurer`, all `HFLocalClient` properties, nested hook closures
- `interpretability/circuit_discovery.py`: `patch_hook` closure
- `experiments/`: all 20 scripts — full-form on orchestration functions,
  one-liners on helpers. Inline comments on complex logic blocks.
- `scripts/generate_report_pdf.py`: all 10 `page_*` functions
- `evaluation/evaluator.py`: already done in previous session (skipped)

Committed `6225c11`.

### Documentation directives (reusable)

Three directives committed `db51542`:
- `AUTONOMOUS_DIRECTIVE_DOCUMENTATION.md` — docstring directive for this repo
- `AUTONOMOUS_DIRECTIVE_PROJECT_DOCS.md` — project docs directive for this repo
- `AUTONOMOUS_DIRECTIVE_GENERIC_PROJECT_DOCS.md` — **reusable for any repo**
  (has Phase 1 discovery + Phase 2 write; works on Python/JS/TS/Go)

---

## Evaluation/docstring standard established

Tested the documentation approach on `evaluation/evaluator.py` before running
at scale. Standard confirmed:
- Module docstring: scoring formula, severity weights, risk thresholds, class inventory
- Class docstrings: entry points + LLM fallback behaviour
- Method docstrings: full-form for complex methods (enumerate checks, Args, Returns)
- Inline comments: three tiers (end-of-line for constants, above-line for steps,
  block for algorithms)

---

## Still pending

1. Post Q1/Q2/Q3 on LessWrong (drafts posting-ready)
2. Regenerate HF token (exposed 2026-05-30)
3. Submit fellowship application

## Commits this session

- `bb212f6` — Q2 coherent-but-irrelevant probe
- `ac3cccf` — Project-wide documentation
- `6225c11` — Docstrings across codebase
- `db51542` — Documentation directives
