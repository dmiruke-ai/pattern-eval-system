# Session Log — May 11, 2026

**Focus**: Research positioning for Anthropic Fellowship; interpretability
method survey; consolidation docs.

**Date**: 2026-05-11
**Branch state at start**: 5 commits ahead of `origin/master` (the May 6 Docker
fixes — `c3d0fa8`, `2ceb0dc`, `72c967d`, `75b6cbb`, `23d4a61`).
**Branch state at end**: pushed + re-archived.

---

## 1. What this session was

A discussion-heavy session, not a coding one. The thread covered:

1. **Triage of carry-over work** — reviewed prior session logs and identified
   what was still open from April 30: unpushed Docker-fix commits, an
   untracked `DASHBOARD_INTERPRETATION.md` from May 7, and the Streamlit
   `use_container_width` deprecation (18 call sites in the dashboard).
2. **Frontend status** — confirmed the only UI is the Streamlit dashboard;
   no React/Next/Vue, no FastAPI layer.
3. **Project explanation** — produced a concise summary of what
   `pattern-eval-system` is and isn't.
4. **Interpretability landscape survey** — full taxonomy of methods for DNN
   / ML / LLM interpretability across 10 categories.
5. **Design sketches** for unimplemented interpretability methods — three
   feasibility tiers, 11 concrete modules with file paths, APIs, output
   schemas, and effort estimates.
6. **Fellowship positioning** — honest read on which parts of the repo play
   to or against an Anthropic Fellows application, and how to reframe.
7. **Three research questions** agreed as the work track for the next 2–4
   weeks (see §3 below).
8. **Field engagement plan** — concrete map of how to connect to the SAE /
   circuits community (Neuronpedia, AI Alignment Forum, MATS, OS interp
   Discord channels, open-source contributions).

---

## 2. Documents created this session

| File | Lines | Purpose |
|---|---|---|
| `INTERPRETABILITY_EXTENSIONS_DESIGN.md` | 478 | Taxonomy of interpretability methods + design sketches for what to add to the repo, organized by feasibility tier |
| `PATTERN_EVAL_DESIGN_AND_DASHBOARD.md` | 609 | Single-source design + deployment + dashboard reading guide; includes curated arxiv reading list (~35 papers) mapped to the empty `research_papers/{circuits,probing,steering}/` subdirs |
| `ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN.md` | 312 | Fellowship positioning, three research questions, per-question work scaffolding (hypothesis / dataset / intervention / metric / risks / deliverable) |

Plus this session log.

The previously untracked `DASHBOARD_INTERPRETATION.md` (May 7) is also being
committed in this push.

---

## 3. Three research questions agreed as the work track

These will be developed in `ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN.md` §5.

**Q1 — Where does retrieved context enter the residual stream?**
Activation patching on prompts with/without retrieved patterns. Identify
the layer/position where retrieval becomes causally available.

**Q2 — Mechanistic detection of parametric-memory confabulation.**
Train layer-wise probes (and optionally use pre-trained SAE features) to
distinguish grounded vs. hallucinated outputs. Validate causally via
patching and steering.

**Q3 — CoT faithfulness in retrieval-augmented design.**
Apply Lanham-style early-answering, paraphrase, and mistake-injection tests
to the *Constraint Validation* hook. Add retrieval-swap and constraint-
injection as pattern-eval-specific extensions.

**Suggested first**: Q1. Cleanest mechanistic question; no SAE or CoT
generation dependency.

---

## 4. Open items going into the next session

### Carried forward from prior sessions

- [ ] Streamlit `use_container_width` migration — 18 call sites
      (`dashboard/app.py`: 10, `dashboard/interpretability_app.py`: 8).
      Streamlit removes the parameter after 2025-12-31.
- [ ] `READM.md` (typo, untracked) — needs deletion or rename. **Not
      committed in this push.**
- [ ] Decide whether to publish the `GITHUB_GIST.md` (carry-over from
      April 30).
- [ ] AWS deployment is ready but unexecuted.

### New, from this session

- [ ] **Pick the target model** for Q1/Q2/Q3. Constraints: open weights,
      available pre-trained SAE (for Q2), runnable locally, large enough
      for retrieval circuits to exist. Candidates: `gemma-2-2b`,
      `llama-3.2-1b`, `pythia-1.4b`.
- [ ] **Build the HuggingFace LLM client** — `llm/hf_local_client.py`
      wrapping `transformer_lens.HookedTransformer`. Prerequisite for all
      three research questions.
- [ ] **Strip the repo's public framing** from "production system +
      dashboard" to "research testbed" — README rewrite.
- [ ] **Start lurking** in EleutherAI `#interpretability` and Neuronpedia
      Discord. Make a LessWrong account and build karma via comments.

---

## 5. Field engagement — concrete sequence agreed

Rough 8-week plan from the session discussion:

- Weeks 1–2: lurk Neuronpedia Discord + EleutherAI interp channel; read
  recent AF posts; create LessWrong account.
- Weeks 2–4: build HF client; run Q1 end-to-end on chosen model.
- Weeks 4–6: write up Q1 as a LessWrong post with code + figures.
- Week 6: apply to MATS next cohort, reference the writeup.
- Weeks 6–8: small TransformerLens PR / Neuronpedia feature labels /
  Apart hackathon.
- After Q1 writeup lands: pick Q2 or Q3 for the next paper-shaped piece.

---

## 6. Reflection / decisions

- **Reframe is decided.** Pattern-eval is going to be presented as
  *research instrumentation*, not as an *application*. The dashboard and
  AWS infra stay in the repo but are no longer the headline.
- **No code was written this session.** This was a planning/research-
  design session; next session should start the HF client.
- **The `INTERPRETABILITY_EXTENSIONS_DESIGN.md` document** is now the
  reference for what to implement; the **`ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN.md`**
  is the working plan for which subset to actually do.

---

## 7. Files committed in this session's push

```
ANTHROPIC_FELLOWSHIP_RESEARCH_PLAN.md       (new)
DASHBOARD_INTERPRETATION.md                  (new — actually May 7 work)
INTERPRETABILITY_EXTENSIONS_DESIGN.md        (new)
PATTERN_EVAL_DESIGN_AND_DASHBOARD.md         (new)
SESSION_LOG_2026-05-11.md                    (new — this file)
```

Excluded from the push: `READM.md` (accidental, needs user decision).
