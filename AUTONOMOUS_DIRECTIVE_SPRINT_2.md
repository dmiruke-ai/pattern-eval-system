# Autonomous Execution Directive — Sprint 1A.5 + Sprint 2A/2B/2C

**Date created**: 2026-05-25
**Authorized scope**: Sprint 1A.5 (MLP follow-up) + Sprint 2A (Q2 dataset)
+ Sprint 2B (activation collection) + Sprint 2C (probe training).
**Author / executor**: Claude (this session), proceeding without per-step
confirmation unless a stop condition fires.

---

## What "done" means

The session ends when ALL of:
- `output_q1_mlp_producer.json` exists and `Q1_FINDINGS.md` has a Sprint 1A.5
  section, OR the experiment shows a null result with that documented.
- `output_q2_dataset.json` exists with ≥80 labeled examples after filtering.
- `output_q2_activations.npz` exists with the right shape.
- `output_q2_probe_results.json` exists with per-layer AUC values.
- `q2_figures/q2_auc_vs_layer.png` exists.
- `interpretability/probing_classifiers.py` has a real-training code path
  that replaces the previous NotImplementedError stub.
- `tests/test_q2_shapes.py` exists and passes.
- `Q2_FINDINGS.md` exists with the initial result.
- A single commit (or two — Sprint 1A.5 separate from Sprint 2) lands on
  `master` with a session log entry appended.

---

## Decision rules

### When to keep going
- LLM generation produces non-empty completions, even if low-quality.
- Hallucination score distribution shows some separation between conditions
  (mean(ablated) > mean(grounded) by any margin).
- Probe AUC at the best layer is >0.55 (i.e. above chance + noise floor).

### When to STOP and write up partial results
- LLM generation degenerates: all completions are repeats of the prompt,
  or empty, or fewer than 5 distinct tokens. Document, commit what you
  have, end session.
- Hallucination scores are identical between conditions (no separation).
  The dataset is unusable for probing; document, commit, end.
- Best-layer probe AUC ≤ 0.55 on real labels AND >0.55 on shuffled labels.
  This is the probing fallacy — the probe is learning something other
  than the label. Document, commit, end.
- A single experiment script crashes twice with different errors. Stop
  attempting; commit what works and document the blocker.

### When to ask the user
- A required dependency (e.g. scikit-learn for probes) is missing AND
  cannot be installed without sudo or a system change.
- A new tokenizer / model is required for the work to proceed.
- Disk usage will exceed 500 MB for any single artifact.
- Wall clock would exceed 6 hours of compute time.

---

## Stack of work

1. **Sprint 1A.5** — `experiments/q1_mlp_producer.py`. Already written.
   Wait for current run; update `Q1_FINDINGS.md` with the L0 mlp_out
   result (one paragraph + table); commit alongside Sprint 2 OR separately
   if Sprint 2 takes much longer.

2. **Sprint 2A — Dataset.** `experiments/q2_build_dataset.py`.
   - For each pattern (21), construct 5 problem prompts. Use a 5-problem
     template generator (don't hand-write 105 problems; derive from
     pattern fields).
   - Two conditions per problem:
     - GROUNDED: full pattern description + components + constraints in
       the prompt.
     - ABLATED: only the problem statement; no pattern context.
   - Generate completions with HFLocalClient.generate(max_tokens=60).
   - Label each output using BehavioralAnalyzer.detect_hallucinations or
     a substring-match shim if the API mismatches (the existing API
     expects a structured design_response; for free-text completions, use
     a simpler heuristic: count how many of the pattern's component names
     appear in the output for grounded condition; if zero AND condition
     is grounded, treat as failure to use the context).
   - Keep examples where:
     - condition == grounded AND hallucination_score < 0.2 → label 0 (grounded)
     - condition == ablated  AND hallucination_score > 0.6 → label 1 (hallucinated)
   - Discard the rest. Aim for ≥80 examples total post-filtering.

3. **Sprint 2B — Activations.** `experiments/q2_collect_activations.py`.
   - Load the dataset.
   - For each (prompt, completion) pair, run `collect_activations` for
     hook points `blocks.{l}.hook_resid_pre` for l in 0..n_layers-1.
   - Use last-token position of the *prompt* (not the completion) — this
     is the position that generates the first output token.
   - Store as np.savez with `activations` (shape [n_examples, n_layers, d_model])
     and `labels` (shape [n_examples]).

4. **Sprint 2C — Probes.** `experiments/q2_train_probes.py`.
   - For each layer, train a `sklearn.linear_model.LogisticRegression(C=1.0,
     max_iter=1000)` on activations[:, layer, :] → labels.
   - 80/20 stratified train/test split. Report AUC, accuracy.
   - Also train a CONTROL probe on `np.random.permutation(labels)` to
     guard against the probing fallacy.
   - Save: `output_q2_probe_results.json` with per-layer AUC for real
     and shuffled labels.
   - Render: `q2_figures/q2_auc_vs_layer.png` — two lines (real, shuffled).
   - Wire into `interpretability/probing_classifiers.py`: replace the
     `NotImplementedError` in `LinearProbe.train` and `.test` with the
     real sklearn-backed path.

5. **Wrap.**
   - `tests/test_q2_shapes.py` — shape tests for dataset, activations,
     probe results.
   - `Q2_FINDINGS.md` — short writeup: dataset filtering stats, AUC curve,
     best layer, content of best layer's separating direction (just the
     name of it; SAE work is Sprint 2D, out of scope).
   - Single commit per sprint group, separate session log entry.

---

## Anti-patterns to avoid (per past feedback + CLAUDE.md)

- No new docs unless asked. Q2_FINDINGS.md is requested by the plan;
  fine. Anything else stays in conversation.
- No backwards-compat shims. `probing_classifiers.py` real path replaces
  the stub outright; no flag, no fallback.
- No premature abstractions for "future patterns". 21 patterns is the
  whole library — write for what exists.
- No mock data. If a step can't produce real numbers, raise; don't
  fabricate.
- No `--no-verify` or `git push --force`.

---

## Stop and confirm before:
- Pushing to remote (only commit locally; user pushes via
  `~/bin/code-push.sh` per the [[push_workflow]] memory).
- Modifying `pyproject.toml`, `requirements*.txt`, or any other dep file.
- Anything that touches infrastructure code outside `experiments/`,
  `tests/`, `interpretability/probing_classifiers.py`, or doc files.

---

This document remains in the repo until Sprint 2 ships, then can be
deleted in the Sprint 3B repo-cleanup pass.
