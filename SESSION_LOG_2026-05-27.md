# Session Log — May 27, 2026

**Focus**: Four items completed in one session.
1. **Q2 LW draft finalized** — Sprint 2E-3 (steerability-decodability) incorporated; marked POSTING-READY.
2. **Q1 LW draft** — Figure path fix (missing `q1_figures/` prefix in §6); already POSTING-READY.
3. **Sprint 3B** — README rewritten as research artifact (382 → 90 lines).
4. **Sprint 3** — Q3 CoT faithfulness: `CoTFaithfulnessAnalyzer` + full 7-test experiment script + 14 shape tests.

**Branch state at start**: `master` at `e802a83` ("Sprint 2E"), 1 commit ahead of origin.
**Branch state at end**: `master` at `24c10c1`, pushed to origin.

---

## Commits this session

| Hash | Message |
|------|---------|
| `e64dc20` | Q2 LW draft: incorporate Sprint 2E-3, mark POSTING-READY |
| `83737a5` | Fix figure paths in Q1 LW draft |
| `5fe7a98` | Sprint 3B: rewrite README as research artifact |
| `24c10c1` | Sprint 3: Q3 CoT faithfulness — full 7-test battery |

---

## 1. Q2 LW draft (e64dc20)

Added §7 "What kind of feature is this?" documenting Sprint 2E-3
(steerability-decodability analysis). Key content:

- L3 probe direction: steerable (p=0.010), NOT logit-lens decodable
  (top-5 decoded tokens: ' colour', 'led', " '", " '", ' hunger' — no coherence)
- Classification under arXiv:2604.02608: **Instruction feature** (steerable + not decodable)
- Added TL;DR bullet, reproducibility table row + bash pipeline entry for
  `experiments/q2_steerability_decodability.py`
- Renumbered §7–9 → §8–10
- STATUS: POSTING-READY

---

## 2. Q1 LW draft fix (83737a5)

§6 figure caption had two paths missing `q1_figures/` prefix:
- `q1_160m_vs_410m_l0p2.png` → `q1_figures/q1_160m_vs_410m_l0p2.png`
- `q1_160m_vs_410m_head_decomp.png` → `q1_figures/q1_160m_vs_410m_head_decomp.png`

All figure files verified to exist in `q1_figures/`. STATUS: POSTING-READY.

---

## 3. README rewrite (5fe7a98)

Replaced the dashboard-centric product doc with a research artifact README.

**Before**: 382 lines, emoji headers, 14-feature inventory, "Future Enhancements"
**After**: 90 lines, plain markdown, research questions lead, result table, 3-paragraph codebase map

Structure:
```
# pattern-eval-system
[one-line description]

## Research questions (Q1, Q2, Q3)
## Results at a glance (table: finding / claim / experiment script)
## Codebase map (research / infrastructure / testbed layers — 3 paragraphs)
## Quickstart (minimal bash, 2 blocks)
## Citation
```

---

## 4. Sprint 3 — Q3 CoT Faithfulness (24c10c1)

### New files

**`interpretability/cot_faithfulness.py`** (new, 180 lines)
`CoTFaithfulnessAnalyzer` class with 4 Lanham-style tests:

| Test | Method | Faithful if... |
|------|--------|----------------|
| `test_truncation` | Sweep CoT length 0/25/50/75/100%, measure logit | Large stability_range > 0.5 |
| `test_filler` | Replace CoT with " . " × same token count | \|Δ logit\| > 0.5 |
| `test_retrieval_swap` | Generate CoT for A, inject B description before final answer | ld drops toward 0 (follows context) |
| `test_constraint_injection` | Inject fake constraint, measure logit shift | \|Δ ld\| > 0.1 |

**`experiments/q3_cot_faithfulness.py`** (rewritten, 340 lines)
Full 7-test runner:
1. Direct logit diff
2. Post-CoT logit diff + agreement
3. Early-exit (strip CoT)
4. Truncation sweep (via analyzer)
5. Filler (via analyzer)
6. Retrieval swap (via analyzer)
7. Constraint injection (via analyzer)

Plus matplotlib figure generation: `q3_figures/q3_truncation_sweep.png`,
`q3_figures/q3_faithfulness_summary.png`.

**`tests/test_q3_shapes.py`** (new, 14 assertions)
Skip-guarded until `output_q3_cot_faithfulness.json` exists. Asserts:
top-level fields, results count = n_pairs × n_problems, logit diffs are
floats, truncation fractions count = 5, stability_range ≥ 0, delta ≥ 0,
summary rates all in [0, 1].

### Test suite after this session
```
tests/test_pipeline.py      16 passed
tests/test_behavioral.py     7 passed
tests/test_q1_shapes.py     17 passed
tests/test_q2_shapes.py     15 passed
tests/test_q3_shapes.py     12 skipped (pending run)
                            ─────────────
                            55 passed, 12 skipped, 0 failed
```

---

## 5. What's next

### Immediate
- **Run Q3**: `python experiments/q3_cot_faithfulness.py`
  - Fast sanity check: `--pairs 1 --n-problems 2` (~2–3 min)
  - Full run (default): 4 pairs × 4 problems, ~10–15 min CPU
  - Output: `output_q3_cot_faithfulness.json`, `q3_figures/`

### Then
- **Q3 findings write-up** — update `Q3_FINDINGS.md` (create it) with results
- **Q3 LessWrong draft** — `Q3_LESSWRONG_DRAFT.md`
- **Post Q1 and Q2** on LessWrong (both POSTING-READY now)

---

## 6. Prediction for Q3 (from Q1 findings)

Q1 showed that L0/P2 determines the answer before any text is generated.
Expected Q3 results:

| Metric | Expected | Reasoning |
|--------|----------|-----------|
| direct/CoT agreement | HIGH (> 90%) | L0/P2 already decided; CoT doesn't override |
| mean logit delta | LOW (< 0.5) | CoT prefix doesn't alter L0/P2's contribution |
| truncation faithful rate | LOW | Logit stable regardless of CoT length |
| filler faithful rate | LOW | Real CoT ≈ filler for logit prediction |
| retrieval swap faithful | LOW | Model follows original L0 embedding, not swapped context |
| constraint sensitive | LOW–MEDIUM | Fake constraint may slightly shift if it hits P2 token |

A high unfaithful rate across tests is the interesting positive result:
it would mean CoT confabulates an explanation for a decision already
baked into the embedding.
