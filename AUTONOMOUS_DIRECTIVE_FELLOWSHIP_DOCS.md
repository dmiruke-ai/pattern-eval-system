# Autonomous Execution Directive — Fellowship Docs + Sprint 1C–3

**Date created**: 2026-05-26
**Authorized scope**: Tasks #1–5: Anthropic Fellowship docs, Sprint 1C (Q1 LW post),
Sprint 2E (Q2 LW draft), Sprint path-patch (L1/last-pos), Sprint 3 (Q3 CoT).
**Author / executor**: Claude (this session), proceeding without per-step confirmation
unless a stop condition fires.

---

## What "done" means

Session ends when ALL of:
- `Fellowship/` directory exists with 7 files (README.md, proposal/*, artifacts/*, appendix/*)
- `index.md` updated to reflect actual 2026 research results (sprints Q1/Q2)
- `Q1_LESSWRONG_DRAFT.md` reviewed, GitHub URL verified, ready-to-post note added
- `Q2_LESSWRONG_DRAFT.md` exists with full narrative arc
- `experiments/q1_path_patch.py` exists and produces a result JSON or documented null
- `experiments/q3_cot_faithfulness.py` exists with experiment skeleton + initial run
- All tasks #1–5 committed; session log updated

---

## Decision rules

### When to keep going
- Any script runs without crash OR produces a documented error with a clear fix path.
- Word count / quality of Fellowship docs is sufficient for a fellowship reviewer.

### When to STOP and document partial results
- Any Fellowship doc is blocked on missing data that can't be derived from existing JSONs.
  Write what's possible, note the gap, move on.
- A new TransformerLens API is required for path patching that isn't installed. Write
  the script as far as possible, document the blocker, commit.
- Q3 CoT experiment requires model inference that takes >30 min wall time. Write the
  design and scaffold; skip the actual run.
- A script crashes twice with different errors: commit what works, document blocker.

### When to ask the user
- GitHub repo URL for the public-facing version is ambiguous (mirdattamir vs dmiruke-ai).
- A required PyPI package is missing and cannot be installed without sudo.
- Disk usage for any single NPZ artifact would exceed 500 MB.

---

## Execution order

### Task 1 — Anthropic Fellowship docs (highest priority — gating for submission)

Sources to draw from:
- `Q1_FINDINGS.md` — all Q1 sprint results
- `Q2_FINDINGS.md` — all Q2 sprint results
- `output_q1_patching.json`, `output_q1_patching_410m.json` — raw Q1 numbers
- `output_q2_probe_results_v2.json` — raw Q2 probe AUC numbers
- `output_q2_steering.json` — raw steering results
- `RESEARCH_PLAN_2026.md` — 8-week plan for future work section
- `/home/damir/temp/aegis-certify-public/Fellowship/` — structural template

Files to produce:
1. `Fellowship/README.md` — Anthropic Fellowship overview (model: aegis README.md)
2. `Fellowship/proposal/EXECUTIVE_SUMMARY.md` — one page
3. `Fellowship/proposal/RESEARCH_PROPOSAL.md` — 2-3 pages
4. `Fellowship/artifacts/Q1_RESULTS.md` — Q1 activation patching writeup
5. `Fellowship/artifacts/Q2_RESULTS.md` — Q2 probe + steering writeup
6. `Fellowship/appendix/TECHNICAL_DETAILS.md` — implementation depth
7. `Fellowship/appendix/FUTURE_WORK.md` — Q3 + Q4 roadmap
8. Update `index.md` — refresh to 2026 results, add Fellowship section

### Task 2 — Sprint 1C: Q1 LessWrong review

Actions:
- Read `Q1_LESSWRONG_DRAFT.md` in full
- Verify GitHub URL (grep existing README/docs for the correct public URL)
- Add a `<!-- POSTING NOTE -->` header with: verified URL, any edits made, date
- Do NOT post to LW directly (user will post); mark the doc as posting-ready

### Task 3 — Sprint 2E: Q2 LessWrong draft

Actions:
- Write `Q2_LESSWRONG_DRAFT.md` using `Q2_FINDINGS.md` as source
- Same structure as `Q1_LESSWRONG_DRAFT.md`: abstract, narrative arc, methods, results, discussion
- Key story: length-confound trap → length-matched fix → causal validation (asymmetry)

### Task 4 — Path patching: L1/last-pos

Actions:
- Write `experiments/q1_path_patch.py`
- Target: Producer-Consumer pair, L1, last token; measure path contribution via
  TransformerLens `path_patch` or manual hook composition
- Output: `output_q1_path_patch.json` with path-specific effect sizes
- Update `Q1_FINDINGS.md` Sprint path-patch section

### Task 5 — Sprint 3: Q3 CoT faithfulness

Actions:
- Write `experiments/q3_cot_faithfulness.py`
- Design: generate CoT completions (pattern selection with reasoning), then apply
  activation patching to see if patching context in/out changes the stated reasoning
  AND the final answer in the expected direction (Lanham-style early-exit test)
- Output: `output_q3_cot_faithfulness.json`
- Add `Q3_FINDINGS.md` with initial scaffold

---

## Commit plan

- Commit A: Fellowship docs + updated index.md (Task 1)
- Commit B: Q1 LW review note + Q2 LW draft (Tasks 2–3)
- Commit C: Path patch script + Q3 scaffold (Tasks 4–5)
- Session log entry appended to `SESSION_LOG_2026-05-26.md`
