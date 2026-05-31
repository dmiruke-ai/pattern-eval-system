# Session Log — 2026-05-30

## What was done

### Documentation
- `INTERPRETABILITY_FOR_LAYMEN.md` — plain-English guide to Q1/Q2/Q3 findings, analogies, safety implications
- `INTERPRETABILITY_TECHNICAL.md` — full technical reference: hook names, patching metric formula, dataset construction, probe training, steering API, compute budget, open questions, code pointers, references

### HF Space deployed
- URL: https://huggingface.co/spaces/dmir/pattern-eval-system
- Files: app.py (path-fixed for HF root layout), all output_*.json, patterns/, Dockerfile, requirements.txt
- Dashboard only needs streamlit/pandas/plotly — no torch at runtime
- **HF token exposed in chat — must regenerate at huggingface.co/settings/tokens**

### LessWrong posting prep
- Q1 posting content extracted to `/tmp/q1_post.md` (219 lines)
- Q2 posting content extracted to `/tmp/q2_post.md` (213 lines)
- Q3 draft updated: GitHub file-path links replaced with `PLACEHOLDER_Q1_LW_URL` / `PLACEHOLDER_Q2_LW_URL` at lines 25 and 227

### GitHub push (latest commits)
- Pushed commits through `53b8da0` (interpretability docs) to mirdattamir/pattern-eval-system

---

## What remains (deadline: 2026-05-31)

1. Post Q1 on LessWrong → get URL
2. Post Q2 on LessWrong → get URL
3. Give Claude both URLs → update Q3 cross-links → post Q3
4. Regenerate HF token
5. Submit fellowship application (GitHub + HF Space URLs)

---

## Next session: model expansion

### pythia-1.4b (Q1/Q2/Q3, ~48 min GPU)
```bash
cd /home/damir/PORTFOLIOS/pattern-eval-system
source .venv_gpu/bin/activate  # RTX 2060, 6.2GB VRAM
MODEL=EleutherAI/pythia-1.4b SUFFIX=1.4b bash scripts/run_sprint_1b.sh
```

### Mistral-7B-Instruct (Q3 only, int4 quantization)
- Need to adapt q3_cot_faithfulness.py for 4-bit loading via bitsandbytes
- ~3.5GB VRAM, fits on RTX 2060
- Tests whether CoT faithfulness changes in an instruction-tuned model

### Model landscape (6.2GB VRAM)
- fp16: fits pythia up to ~1.4b comfortably, ~2.8b tight
- int4: fits any 7B model for inference (Q3 only — no activation patching)
- Activation patching needs fp16 → 7B models not feasible for Q1/Q2 on this hardware

---

## Session 2026-05-31 continuation

### Sprint 5 — Model Expansion (completed)

**pythia-1.4b Q1/Q2/Q3:**
- Q1: peak L1/P2, effect=0.826 (vs 160m L0/P2 0.901)
- Q2: probe AUC=1.00 at L2; steer p=0.048 at α=40
- Q3: 93.75% direct/CoT agreement

**Mistral-7B-Instruct-v0.2 (int4) Q3:**
- 100% agreement; CoT correct 75% (vs 6-19% for base models)
- Instruction tuning improves coherence, not causal structure

**Code fixes required during sprint:**
- fp16 loading added to `hf_local_client.py` (1.4b too large for fp32 on 6GB)
- temperature 1e-4 → 0.01 in q2_steer + q3 (fp16 NaN in TL generation)
- `--activations/--model/--probe-layer` args patched into q2_steerability_decodability.py

### Open questions — answered from existing data

- **L1 path patching**: ANSWERED — `output_q1_path_patch.json` already existed.
  L0 MLP at last pos (recovery=1.057) is the source; L0 attention contributes −0.067
- **Steerability asymmetry**: ANSWERED — genuine effect size drop r=0.575→0.442,
  not a noise/sample-size issue
- **CoT under ambiguity**: partial — one natural case found (1.4b, direct_ld=−1.72, CoT corrected)
- **Coherent-but-irrelevant**: partial — Q3 swap proxy exists; Q2 probe test still open

### New files committed (5e48736)

- `INTERPRETABILITY_PATTERNS.md` — 7 techniques with findings and numbers
- `SOFTWARE_DESIGN_PATTERNS.md` — 21-pattern reference
- `RESEARCH_REPORT.pdf` — 11-page Anthropic/MATS PDF
- `scripts/generate_report_pdf.py` — PDF generator

### Tomorrow

- Fellowship posting (Q1, Q2, Q3 on LW) — deadline TODAY
- Presentation polish: improve PDF, add abstract/open-questions slide
- Run coherent-but-irrelevant experiment (highest-value Q2 sharpening)
