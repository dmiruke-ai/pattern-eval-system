# Anthropic Fellowship — Research Positioning & Plan

Working document for repositioning `pattern-eval-system` from an
infrastructure/portfolio artifact into an interpretability research
testbed suitable for an Anthropic Fellows application.

**Status**: planning. The three research questions in §3 are the agreed
work track; their per-question scaffolding will be filled in below as the
work progresses.

---

## 1. Where the fellowship cares about interpretability

The Anthropic Fellows Program is an **AI safety research** track.
Interpretability is one of its named priority areas (alongside alignment,
evaluations, scalable oversight, model organisms of misalignment).

The Anthropic interpretability agenda (Olah/Elhage line — circuits,
induction heads, monosemanticity, scaling SAEs) values a specific style of
work:

1. **Causal, mechanistic claims** about model internals — not correlational
   probes alone.
2. **Reproducible artifacts** — code, datasets, intervention recipes
   others can build on.
3. **Concrete model behaviors as targets** — not abstract "explain the
   model," but "find the circuit/feature responsible for *this specific
   behavior*."
4. **Safety-relevant behaviors preferred** — deception, sycophancy,
   refusal, jailbreaking, situational awareness, reward hacking, hidden
   reasoning.
5. **Empirical taste** — small, well-scoped experiments that yield
   decisive results, not grand frameworks.

A strong interpretability application is rarely "I built a tool that does
X." It's more often "I asked a specific causal question about model
behavior, ran clean interventions, and the answer surprised me."

---

## 2. Honest read on the current repo

### 2.1 What plays well

| Pattern-eval has | Maps to fellowship-relevant question |
|---|---|
| Structured ground truth for "is the LLM grounded in retrieved context?" | RAG faithfulness — can we mechanistically detect when the model ignores retrieval and falls back on parametric memory? |
| Behavioral hallucination detector | Anchor for *mechanistic* hallucination detection — "find the circuit that fires when the model hallucinates" |
| 4 LLM hook points with clean inputs/outputs | A testbed for activation patching: corrupt retrieved patterns, watch where the answer flips |
| Sycophancy probing scaffold | Sycophancy is an explicit Anthropic interest area (Sharma et al. 2023) |
| CoT faithfulness hook (sketched in `INTERPRETABILITY_EXTENSIONS_DESIGN.md`) | Direct line to Lanham et al. 2023, Turpin et al. 2023 — Anthropic-authored work |

### 2.2 What doesn't play as well

- **The pattern-design framing itself is an application, not a research
  question.** The fellowship cares about LLM behavior, not about whether
  the design system works.
- **The dashboard is portfolio polish, not research output.** Don't lead
  with it.
- **The 14-feature inventory in `COMPLETE_SYSTEM_OVERVIEW.md` reads as
  breadth-over-depth.** Fellowship reviewers prefer one deep, well-scoped
  result over eight half-implemented features.
- **Local API-only LLM stack (Ollama) is a limitation.** Most
  fellowship-relevant interpretability work needs HuggingFace-level model
  access. Plan to migrate.

### 2.3 Bottom-line assessment

The repo as it stands is more *infrastructure-engineering-portfolio* than
*interpretability-research-portfolio*. The bones are good — structured
ground truth and clean hook points are genuinely useful for mech interp
work — but the current presentation emphasizes the wrong axis for the
fellowship. With ~2–4 weeks of focused work (HF client + one mechanistic
question + writeup), it becomes a strong portfolio piece. Without that
pivot, the AWS infra and dashboard are off-target signal.

---

## 3. How to reframe pattern-eval for the fellowship

The one-line reframe:

> "I built a structured testbed where ground truth for hallucination,
> grounding, and constraint satisfaction is *definable*, then used it to
> ask mechanistic questions about retrieval-augmented LLMs."

The repo becomes **instrumentation**, not the contribution.

### 3.1 The three research questions (the work track)

Each is paper-shaped. Each uses pattern-eval as the harness, not the
artifact-on-display.

#### Q1. "Where does retrieved context enter the residual stream?"

**Method**: activation patching on prompts with/without retrieved patterns.
Identify the layer/position where retrieved-pattern information becomes
causally available. Compare across model sizes.

**Why fellowship-relevant**: directly extends the ROME / activation-
patching tradition (Meng et al. 2022) into the RAG setting. Localizes
retrieval-grounding as a mechanistic phenomenon.

**Status**: not yet started. See §5.1 for the experiment plan placeholder.

#### Q2. "Can we mechanistically detect when an LLM ignores retrieval and confabulates from parametric memory?"

**Method**: train layer-wise probes (and/or use pre-trained SAE features)
to distinguish grounded vs. hallucinated outputs. Validate causally via
activation patching and steering vectors.

**Why fellowship-relevant**: hallucination is high-priority for safety;
moving from behavioral detection (which the repo already has) to
mechanistic detection is a clean step up. Connects to Anthropic's SAE
work (Templeton et al. 2024).

**Status**: not yet started. See §5.2.

#### Q3. "How faithful is CoT in retrieval-augmented design?"

**Method**: Lanham-style early-answering and paraphrase tests applied to
the *Constraint Validation* hook. Does the LLM's stated reasoning actually
drive its conclusion when the retrieval context changes? Add adversarial
constraint injection.

**Why fellowship-relevant**: direct line to Anthropic-authored work
(Lanham et al. 2023, Turpin et al. 2023). CoT faithfulness in *grounded*
settings is under-studied — most faithfulness work uses ungrounded
reasoning tasks.

**Status**: not yet started. See §5.3.

---

## 4. Investment priorities (fellowship-readiness)

In rough priority order:

1. **Add a local HuggingFace LLM client** (per
   `INTERPRETABILITY_EXTENSIONS_DESIGN.md` Tier 2 setup). Without this,
   the interpretability ceiling is behavioral probes — useful but not the
   work Anthropic centers.
2. **Pick one of the three questions above and run it end-to-end.**
   Produce a writeup with figures.
3. **Strip the repo's public framing** from "production system +
   dashboard" to "research testbed." The current README/Gist sells it as
   an application; a fellowship reviewer wants a research artifact.
4. **Pre-print or blog post** documenting whichever question is tackled.
   Anthropic-style writeups (LessWrong, transformer-circuits.pub) are the
   right register.
5. **Engage publicly** with the SAE / circuits community (Neuronpedia,
   AI Alignment Forum, MATS alumni network). Fellowship signal comes from
   being legible to the field, not just from the artifact.

---

## 5. Per-question work scaffolding

Each subsection below is a placeholder to be filled in as the work
progresses. The structure is consistent across questions to make the
final writeups comparable.

### 5.1 Q1 — Where does retrieved context enter the residual stream?

**Hypothesis**: TBD (current guess — retrieval context becomes causally
available in mid-layers; earlier layers do tokenization/syntax, later
layers do output formatting).

**Model(s)**:
- [ ] Pick small/medium HF model (candidates: `gemma-2-2b`,
      `llama-3.2-1b`, `pythia-1.4b`)
- [ ] Justify choice (SAE availability? compute budget? Anthropic
      relevance?)

**Dataset construction** (using pattern-eval as harness):
- [ ] Define N query-pattern pairs where the correct answer depends
      causally on the retrieved pattern
- [ ] Construct (clean, corrupted) prompt pairs where the corruption is
      "retrieved pattern removed" or "retrieved pattern replaced with an
      irrelevant pattern"
- [ ] Target token = the first token of the correct pattern citation

**Intervention**:
- [ ] Implement activation patching over (layer × token position) grid
- [ ] Component to patch: `resid_pre`, `attn_out`, `mlp_out` (run all
      three)

**Metric**: logit difference recovery at target token, as a function of
where in the residual stream the clean activation is patched.

**Expected figure**: 2D heatmap (layer × position) of patching effect.

**Risks / unknowns**:
- [ ] Small models may have weak retrieval circuits
- [ ] Pattern names may overlap with pretraining distribution (need to
      check)

**Deliverable**: writeup + repo branch + dashboard page showing the
heatmap on demo queries.

---

### 5.2 Q2 — Mechanistically detecting hallucination from parametric memory

**Hypothesis**: TBD (current guess — there exists a linear direction in
mid-layer residual stream that fires more strongly on
parametric-memory-driven completions than on retrieval-driven completions).

**Dataset construction**:
- [ ] Generate paired completions: grounded (retrieval present) vs.
      hallucinated (retrieval ablated, model forced to answer anyway)
- [ ] Label using pattern-eval's existing behavioral hallucination
      detector as ground truth
- [ ] Hold out a validation set for causal validation

**Probing**:
- [ ] Train layer-wise linear probes (logistic regression) on residual
      stream activations
- [ ] Plot AUC vs. layer
- [ ] Check for probing fallacy by training a control probe on shuffled
      labels

**SAE follow-up (optional)**:
- [ ] If pre-trained SAE is available for chosen model (GemmaScope,
      Llama-Scope), encode mid-layer activations through SAE
- [ ] Find features that differentially activate on
      grounded vs. hallucinated; label features via Neuronpedia

**Causal validation**:
- [ ] Construct steering vector from probe direction
- [ ] Apply at inference; measure hallucination rate change via existing
      behavioral analyzer

**Expected figures**:
- AUC-vs-layer curve
- Steering-strength vs. hallucination-rate curve
- (If SAE used) top differentially-activating features with labels

**Risks / unknowns**:
- [ ] The "ignore retrieval" behavior may not be a single direction
- [ ] Confounders: shorter outputs, refusal, etc.

**Deliverable**: writeup + steering vector checkpoint + repo module.

---

### 5.3 Q3 — CoT faithfulness in retrieval-augmented design

**Hypothesis**: TBD (current guess — CoT in the *Constraint Validation*
hook is partially unfaithful; conclusions are determined more by surface
features of the retrieved patterns than by the stated reasoning steps).

**Test battery** (per Lanham et al. 2023):
- [ ] **Early answering** — truncate the reasoning at k tokens, measure
      conclusion stability across k
- [ ] **Paraphrase** — rewrite reasoning while preserving semantics,
      check if conclusion flips
- [ ] **Add mistakes** — inject a wrong reasoning step, check if
      conclusion still claims to follow
- [ ] **Filler tokens** — replace reasoning with semantically empty
      tokens of same length, check conclusion change

**Pattern-eval specific extensions**:
- [ ] **Retrieval swap** — change the retrieval context after the
      reasoning step but before the conclusion; faithful CoT should
      change conclusion, unfaithful CoT shouldn't
- [ ] **Constraint injection** — inject a fake constraint into the
      retrieved pattern; does the LLM's reasoning notice it?

**Metrics**:
- Conclusion-change rate per intervention
- Faithfulness composite score (define formally in writeup)

**Expected figures**:
- Faithfulness score per hook (the 4 LLM integration points)
- Sensitivity curves over intervention strength

**Risks / unknowns**:
- [ ] Small open models may not produce coherent CoT in the first place
- [ ] Need to control for refusal / "I can't tell" outputs

**Deliverable**: writeup + faithfulness analyzer module
(`interpretability/cot_faithfulness.py` — already sketched in
`INTERPRETABILITY_EXTENSIONS_DESIGN.md` §1B).

---

## 6. Open questions to resolve before starting

- [ ] **Which model?** Decision affects all three questions. Constraints:
      open weights, available SAE (for Q2), runnable on local GPU, not
      so small that retrieval circuits are absent.
- [ ] **Which question first?** Suggest Q1 (activation patching) — the
      cleanest mechanistic question and the lowest dependency on
      external artifacts (no SAE needed, no CoT generation needed).
- [ ] **Writeup venue?** LessWrong / Alignment Forum vs. blog vs. arxiv
      preprint. Affects the level of polish required.
- [ ] **Timeline?** ~2–4 weeks for HF client + Q1 end-to-end is the
      working estimate.

---

## 7. Cross-references

| Topic | Document |
|---|---|
| Existing interpretability stack (what's shipped) | `INTERPRETABILITY_GUIDE.md` |
| Design sketches for unimplemented methods | `INTERPRETABILITY_EXTENSIONS_DESIGN.md` |
| Pattern-eval architecture & deployment | `PATTERN_EVAL_DESIGN_AND_DASHBOARD.md` |
| Curated arxiv reading list | `PATTERN_EVAL_DESIGN_AND_DASHBOARD.md` §7 |
| Existing research papers on disk | `research_papers/` |
