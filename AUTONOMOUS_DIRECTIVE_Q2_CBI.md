# Autonomous Execution Directive — Q2 Coherent-But-Irrelevant Probe Test

**Date created**: 2026-05-31
**Authorized scope**: Run the full coherent-but-irrelevant probe experiment,
interpret the result, update Q2_FINDINGS.md and Q2_LESSWRONG_DRAFT.md,
commit. Proceed without per-step confirmation unless a stop condition fires.
**GPU venv**: `source .venv_gpu/bin/activate`

---

## Background (read this first)

The Q2 experiment trained a logistic-regression probe on pythia-160m to
distinguish *grounded* (correct pattern context) from *garbled* (random
tokens, length-matched). The probe achieves AUC=1.00 at L3+.

**Open question** (stated as a limit in Q2_LESSWRONG_DRAFT.md §8, line ~180):
> "The garbled condition is gibberish-but-structured. The probe might be
> detecting 'context tokens are semantically coherent' rather than 'context
> is relevant to this problem.' A harder test — context for a different
> pattern applied to the same problem — is a natural follow-up."

The new script `experiments/q2_coherent_irrelevant.py` implements this test.

Conditions:
- **grounded (label=0)**: correct pattern P context + problem X
- **coherent-but-irrelevant / CBI (label=1)**: different pattern Q's real
  context + same problem X

Pairing: `pattern[i]` paired with `pattern[(i + N//2) % N]`.

**Expected outcomes:**
- AUC near 1.0 → L3 feature encodes *relevance*, not just coherence.
  This STRENGTHENS the Q2 claim.
- AUC near 0.5 → L3 feature detects coherence only; can't distinguish
  relevant from irrelevant coherent context. This *limits* the claim
  (but is itself an interesting mechanistic finding).

---

## What "done" means

Session ends when ALL of:

1. `output_q2_coherent_irrelevant.json` exists with `n_examples=210`
   (21 patterns × 5 problems × 2 conditions).
2. `q2_figures/q2_cbi_auc_vs_layer.png` exists.
3. `Q2_FINDINGS.md` has a new section `## Coherent-But-Irrelevant Probe Test`
   with the numeric results and interpretation.
4. `Q2_LESSWRONG_DRAFT.md` lines 180 and 215 (the "open question" and
   "follow-up" mentions) are updated to report the actual finding.
5. A commit lands on `master` with message summarising the result.

---

## Execution steps

### Step 1 — Run the experiment

```bash
source .venv_gpu/bin/activate
python3 experiments/q2_coherent_irrelevant.py \
  --output output_q2_coherent_irrelevant.json \
  --figure q2_figures/q2_cbi_auc_vs_layer.png
```

Expected runtime: ~10-15 minutes (210 activation forward passes, no generation).
Output will print per-layer AUC and a final interpretation line.

**If it crashes** (CUDA OOM, import error, etc.):
- CUDA OOM: add `--model EleutherAI/pythia-160m` explicitly (should be default already)
- Import error: check `source .venv_gpu/bin/activate` was run
- Any other crash: diagnose, fix, re-run. Do not give up on first crash.

### Step 2 — Read the result

```bash
python3 -c "
import json
r = json.load(open('output_q2_coherent_irrelevant.json'))
print('n_examples:', r['n_examples'])
print('best_layer:', r['best_layer'], 'best_auc:', r['best_auc'])
print('baseline L3 (garbled):', r['baseline_aucs'][3] if r['baseline_aucs'] else 'N/A')
print('AUCs:', r['layer_aucs'])
print(r['interpretation'])
"
```

### Step 3 — Update Q2_FINDINGS.md

Append a new section at the end of `Q2_FINDINGS.md`:

```markdown
## Coherent-But-Irrelevant Probe Test (2026-05-31)

**Question**: Does the L3 retrieval-coherence probe (AUC=1.00 on
grounded-vs-garbled) also separate coherent-but-irrelevant context
from grounded context?

**Setup**: Same 21 patterns × 5 problems. CBI condition uses a different
pattern's real context block applied to the same problem.
Pairing: pattern[i] ↔ pattern[(i+10)%21].

**Results**:
- Best CBI probe AUC: L{best_layer} = {best_auc:.3f}
- Grounded-vs-garbled baseline L3: 1.000
- [full AUC curve as table]

**Interpretation**: [paste the interpretation string from the output]

**Implication for Q2**: [one of the two standard framings — see below]
```

**Standard framings based on result:**

If best_auc >= 0.90 (RELEVANCE-ENCODING):
> The L3 feature separates coherent-irrelevant from grounded with AUC={best_auc:.3f},
> only marginally below the grounded-vs-garbled baseline of 1.00. The probe
> detects content relevance, not just structural coherence. This strengthens
> the Q2 claim: the L3 direction is a *relevance* signal, not merely a
> coherence-detection circuit.

If best_auc between 0.70 and 0.90 (PARTIAL-RELEVANCE):
> The CBI probe AUC drops to {best_auc:.3f} from the garbled baseline of 1.00.
> The L3 feature partially encodes relevance beyond coherence, but with
> meaningful degradation. The probe is more sensitive to structural coherence
> than to content-level relevance.

If best_auc < 0.70 (COHERENCE-ONLY):
> The CBI probe AUC is {best_auc:.3f} — near or at chance — while the
> garbled baseline is 1.00. The L3 feature cannot distinguish a wrong-but-
> coherent context from the correct one. It detects structural coherence
> (real pattern text vs random tokens), not semantic relevance. This is
> itself an interesting finding: the grounding signal is coherence-typed,
> not relevance-typed.

### Step 4 — Update Q2_LESSWRONG_DRAFT.md

**Line ~180** (the limit paragraph). Replace:
```
"Garbled ≠ wrong retrieval. The hardest practical failure mode is ..."
```
With the actual finding. Example for COHERENCE-ONLY result:
```
**Garbled ≠ wrong retrieval.** We ran the harder test: replacing the
garbled condition with coherent-but-irrelevant context (a different
pattern's real description applied to the same problem). Probe AUC
at L3 drops to {best_auc:.3f} (from 1.00 on grounded-vs-garbled). The L3
feature is a coherence signal, not a relevance signal: it fires on any
real pattern text regardless of whether it matches the problem.
```

**Line ~215** (the "what I would do next" item). Replace the open-question
bullet with the result:
```
**Coherent-but-irrelevant retrieval (done).** Replaced the garbled condition
with a different pattern's real context applied to the same problem.
L3 probe AUC = {best_auc:.3f} (vs 1.00 for garbled). [interpretation sentence].
```

Adapt the wording to match the actual best_auc value.

### Step 5 — Commit

```bash
git add experiments/q2_coherent_irrelevant.py \
        output_q2_coherent_irrelevant.json \
        q2_figures/q2_cbi_auc_vs_layer.png \
        Q2_FINDINGS.md \
        Q2_LESSWRONG_DRAFT.md

git commit -m "Q2 coherent-but-irrelevant probe: AUC={best_auc:.3f} at L{best_layer}

[one-sentence interpretation of the result]

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

Push via:
```bash
bash scripts/code-push.sh mirdattamir/pattern-eval-system
```

---

## Stop conditions

Stop and document partial results if:
- `output_q2_coherent_irrelevant.json` is produced but `n_examples < 100`
  (too few patterns loaded — document what ran and why it stopped early)
- CUDA fails on 160m with any error that persists after one fix attempt
  (fall back to CPU: add `CUDA_VISIBLE_DEVICES=""` prefix — will be slower)
- Q2_FINDINGS.md or Q2_LESSWRONG_DRAFT.md cannot be located (check git)

---

## Key file locations

- Script: `experiments/q2_coherent_irrelevant.py`
- Output: `output_q2_coherent_irrelevant.json`
- Figure: `q2_figures/q2_cbi_auc_vs_layer.png`
- Baseline probe results: `output_q2_probe_results_v2.json`
- Findings: `Q2_FINDINGS.md`
- LW draft: `Q2_LESSWRONG_DRAFT.md`
- GPU venv: `.venv_gpu/` (activate before running)
- Pattern library: `patterns/pattern_library.json` (21 patterns)
