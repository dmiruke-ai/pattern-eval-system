# Autonomous Execution Directive — Model Expansion Sprint

**Date created**: 2026-05-30  
**Authorized scope**: Replicate Q1/Q2/Q3 on pythia-1.4b; replicate Q3 on
Mistral-7B-Instruct (int4 quantization). Code patches required before runs.  
**Author / executor**: Claude, proceeding without per-step confirmation unless
a stop condition fires.  
**Session budget**: ~2.5 hours of wall clock. Optimise for throughput, not
explanation.

---

## Token efficiency rules (READ FIRST)

These rules govern every decision in this session. Violating them burns tokens
with no research value.

1. **Act, don't narrate.** Do not write out what you are about to do before
   doing it. Issue the tool call. Write text only when a step finishes, fails,
   or requires a decision.

2. **One Bash call per logical step.** Chain sub-commands with `&&` or `;`.
   Never issue two sequential Bash calls when one would do.

3. **Extract values with one-liners, not Read.** To get the best probe layer:
   ```bash
   python -c "
   import json, max
   d = json.load(open('output_q2_probe_results_1.4b.json'))
   best = max(d['per_layer'], key=lambda x: x['auc_real'])
   print(best['layer'], best['auc_real'])
   "
   ```
   Never use the Read tool on a JSON output file. Never read a log file unless
   a script exited non-zero.

4. **Trust exit codes.** If a script exits 0 and its output file is non-empty
   (`test -s <file>`), move to the next step immediately. Do not read the
   output to confirm.

5. **No mid-run summaries.** Do not write "I have completed step N" in
   conversation text. Move straight to step N+1.

6. **Edit files surgically.** Use Edit (not Write) for code patches. Target the
   exact lines; do not rewrite surrounding context.

7. **Skip optional verification passes.** If a step is idempotent and the
   output already exists (`-s` test), skip it with a single one-line note and
   move on.

8. **Batch the findings update.** Write all FINDINGS additions in a single Edit
   call per file after all runs complete — not incrementally after each step.

9. **No agent spawning.** Everything in this directive runs in the main session
   via Bash + Edit. Do not use the Agent tool.

10. **Long runs in foreground with tee.** Do not background GPU runs with
    `nohup &`. Run them in the foreground so exit code and last-line output are
    captured directly. Use `tee logs/<name>.log` so logs are available if
    needed without reading them into context.

---

## What "done" means

The session ends when ALL of:

### pythia-1.4b outputs exist and are non-empty
- `output_q1_patching_1.4b.json`
- `output_q1_control_1.4b.json`
- `output_q1_head_decomp_1.4b_L0.json`
- `output_q1_head_decomp_1.4b_L1.json`
- `output_q2_activations_1.4b.npz`
- `output_q2_activations_1.4b_meta.json`
- `output_q2_probe_results_1.4b.json`
- `q2_figures/q2_auc_vs_layer_1.4b.png`
- `output_q2_steer_decode_1.4b.json`
- `output_q2_steering_1.4b.json`
- `output_q3_cot_faithfulness_1.4b.json`

### Mistral-7B-Instruct output exists
- `output_q3_cot_faithfulness_mistral7b.json`

### Findings updated
- `Q1_FINDINGS.md` has a "Model Expansion — pythia-1.4b" section
- `Q2_FINDINGS.md` has a "Model Expansion — pythia-1.4b" section
- A "Q3 Model Expansion" section appended to `Q3_LESSWRONG_DRAFT.md` (not a new file)

### Committed
- Single commit on `master` with all outputs and code patches
- Session log appended to `SESSION_LOG_2026-05-30.md` (append, don't replace)

---

## Decision rules

### Keep going
- Script exits 0 and output JSON is non-empty.
- Probe AUC at best layer > 0.55 for real labels (above chance).
- Q3 agreement rate is measurable (at least 1 pair processed successfully).

### STOP and write up partial results
- A script crashes twice with different errors → commit what exists, document blocker.
- CUDA OOM on pythia-1.4b activation patching → try `PAIRS=4` subset run; if still OOM, document and skip Q1 for 1.4b only (Q2/Q3 still required).
- CUDA OOM on Mistral-7B (int4) → try `--pairs 2 --n-problems 2`; if still OOM, skip Mistral run and document.
- Wall clock exceeds 5 hours total → commit what is done, document remaining work.

### Ask the user (stop and surface, do not guess)
- A required dependency is missing AND cannot be `pip install`-ed within the existing venv.
- The HF model download requires authentication that isn't already cached.
- Disk usage of any single output file exceeds 2 GB.
- `output_q2_dataset_v2.json` is missing (needed for Q2 activations).

---

## Environment

```bash
# Always activate GPU venv first
source /home/damir/PORTFOLIOS/pattern-eval-system/.venv_gpu/bin/activate
cd /home/damir/PORTFOLIOS/pattern-eval-system

# Confirm GPU
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.memory_allocated()//1e6, 'MB used')"
```

GPU: RTX 2060, 6.2 GB VRAM.  
Python binary after activation: whichever `python` is on PATH (the venv's).

---

## Stack of work

Work in this order. Steps 1-3 are code patches (no GPU needed); Steps 4-9 are runs.

---

### Step 1 — Patch `q2_steer.py` to accept `--model`, `--activations`, `--dataset`

File: `experiments/q2_steer.py`

**What to change in `load_v2_data()`:**

The function currently hardcodes `output_q2_activations_v2.npz` and
`output_q2_dataset_v2.json`. Add parameters:

```python
def load_v2_data(
    acts_path: str = "output_q2_activations_v2.npz",
    dataset_path: str = "output_q2_dataset_v2.json",
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    acts_file = Path(acts_path)
    dataset_file = Path(dataset_path)
    ...  # rest unchanged
```

**What to change in `run_steering()`:** Add parameters:

```python
def run_steering(
    layer: int = 3,
    alphas: ...,
    n_per_class: ...,
    seed: ...,
    max_new_tokens: ...,
    output_path: ...,
    model_name: str = "EleutherAI/pythia-160m",
    acts_path: str = "output_q2_activations_v2.npz",
    dataset_path: str = "output_q2_dataset_v2.json",
) -> Dict:
    acts, labels, examples = load_v2_data(acts_path, dataset_path)
    ...
    # Replace the hardcoded model load block (lines ~243-252):
    cfg = LLMConfig(
        provider="hf_local",
        model=model_name,
        temperature=0.0,
        max_tokens=max_new_tokens,
        use_cache=False,
    )
    ...
    # Replace hardcoded "EleutherAI/pythia-160m" in the output dict (~line 385):
    output = {
        "experiment": "Q2_steering",
        "model": model_name,
        ...
    }
```

**What to change in `main()`:** Add args:

```python
ap.add_argument("--model",      default="EleutherAI/pythia-160m")
ap.add_argument("--activations", default="output_q2_activations_v2.npz")
ap.add_argument("--dataset",    default="output_q2_dataset_v2.json")
```

Pass them to `run_steering(model_name=args.model, acts_path=args.activations, dataset_path=args.dataset)`.

---

### Step 2 — Create `llm/hf_quantized_client.py`

This is a thin wrapper making a HuggingFace model look like `HFLocalClient` to
the Q3 experiment script. Create the file with this content:

```python
"""
HFQuantizedClient — wraps AutoModelForCausalLM with a TransformerLens-compatible
interface for scripts that directly access client._model.

Supports:
  - Optional 4-bit quantization via BitsAndBytesConfig (requires bitsandbytes)
  - Instruction-format chat template wrapping via apply_chat_template

Used by: experiments/q3_cot_faithfulness.py when --backend hf is passed.
"""
from __future__ import annotations

import torch
from types import SimpleNamespace
from typing import Optional


class _TLCompatWrapper:
    """
    Mimics the TransformerLens HookedTransformer API surface used by
    q3_cot_faithfulness.py:
      .to_tokens(text) → Tensor[1, seq]
      .__call__(toks)  → Tensor[1, seq, vocab]  (logits)
      .generate(toks, max_new_tokens, ...)  → Tensor[1, seq+n]
      .to_string(ids)  → str
      .cfg.n_layers / .cfg.d_model
    """

    def __init__(self, hf_model, tokenizer, device: str) -> None:
        self._hf = hf_model
        self._tok = tokenizer
        self._device = device
        self.cfg = SimpleNamespace(
            n_layers=hf_model.config.num_hidden_layers,
            d_model=hf_model.config.hidden_size,
        )

    def to_tokens(self, text: str, prepend_bos: bool = True) -> torch.Tensor:
        return self._tok(text, return_tensors="pt").input_ids.to(self._device)

    def __call__(self, toks: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self._hf(toks).logits

    def generate(
        self,
        toks: torch.Tensor,
        max_new_tokens: int = 40,
        temperature: float = 1e-4,
        verbose: bool = False,
    ) -> torch.Tensor:
        with torch.no_grad():
            return self._hf.generate(
                toks,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tok.eos_token_id,
            )

    def to_string(self, token_ids) -> str:
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.squeeze().tolist()
        else:
            ids = list(token_ids)
        if isinstance(ids, int):
            ids = [ids]
        return self._tok.decode(ids, skip_special_tokens=True)


class HFQuantizedClient:
    """
    Drop-in replacement for HFLocalClient in Q3 experiments.
    Loads via AutoModelForCausalLM with optional BitsAndBytesConfig (int4).
    """

    def __init__(
        self,
        model_name: str,
        quantize_4bit: bool = False,
        use_instruct_template: bool = False,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._use_instruct_template = use_instruct_template

        print(f"Loading {model_name} (4bit={quantize_4bit}) on {self._device} …")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_cfg = None
        if quantize_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            device_map="auto" if quantize_4bit else None,
            torch_dtype=torch.float16 if not quantize_4bit else None,
        )
        if not quantize_4bit:
            hf_model = hf_model.to(self._device)
        hf_model.eval()

        self._model = _TLCompatWrapper(hf_model, tokenizer, self._device)
        self._tokenizer = tokenizer

        self.n_layers = hf_model.config.num_hidden_layers
        self.d_model = hf_model.config.hidden_size

        print(f"  Loaded {self.n_layers}L {self.d_model}d on {self._device}")

    def get_token_id(self, text: str) -> int:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return int(ids[0])

    def apply_chat_template(self, prompt: str) -> str:
        """Wrap a raw prompt in the model's instruction format."""
        if not self._use_instruct_template:
            return prompt
        messages = [{"role": "user", "content": prompt}]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
```

---

### Step 3 — Patch `q3_cot_faithfulness.py` to accept `--backend hf`

File: `experiments/q3_cot_faithfulness.py`

**In `run_cot_faithfulness()` function (around line 295):** change the signature
and model-load block:

```python
def run_cot_faithfulness(
    n_pairs: int = 4,
    n_problems: int = 4,
    cot_tokens: int = 60,
    run_early_exit: bool = True,
    make_figs: bool = True,
    model_name: str = "EleutherAI/pythia-160m",
    output_path: str = "output_q3_cot_faithfulness.json",
    backend: str = "tl",          # "tl" = TransformerLens, "hf" = HFQuantizedClient
    quantize_4bit: bool = False,
    use_instruct: bool = False,
) -> Dict[str, Any]:
    ...
    if backend == "hf":
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from llm.hf_quantized_client import HFQuantizedClient
        client = HFQuantizedClient(
            model_name,
            quantize_4bit=quantize_4bit,
            use_instruct_template=use_instruct,
        )
    else:
        cfg = LLMConfig(provider="hf_local", model=model_name,
                        temperature=0.0, max_tokens=cot_tokens, use_cache=False)
        client = HFLocalClient(cfg)

    analyzer = CoTFaithfulnessAnalyzer(client)
    print(f"  Loaded {client.n_layers}L {client.d_model}d on {client._device}\n")
```

**When `use_instruct=True`, wrap prompts before passing to get_logits/generate_text.**
The cleanest place: in `analyse_problem()`, before building prompts, call
`client._model._use_instruct_template`-aware wrapping — OR simpler, patch
`build_direct_prompt`, `build_cot_setup`, `build_cot_final` to optionally
accept a `wrap_fn` parameter (default: identity). Pass `client.apply_chat_template`
as the `wrap_fn` when `use_instruct=True`. Apply `wrap_fn` to the *complete*
assembled prompt string before any tokenization.

**In `main()`, add to argparse:**

```python
ap.add_argument("--backend", default="tl", choices=["tl", "hf"],
                help="tl = TransformerLens (default), hf = HF transformers")
ap.add_argument("--quantize-4bit", action="store_true",
                help="Load model in 4-bit (requires bitsandbytes; implies --backend hf)")
ap.add_argument("--instruct", action="store_true",
                help="Apply chat template to prompts (for instruction-tuned models)")
```

Pass through to `run_cot_faithfulness(backend=args.backend, quantize_4bit=args.quantize_4bit, use_instruct=args.instruct)`.

---

### Step 4 — pythia-1.4b Q1

```bash
source .venv_gpu/bin/activate
MODEL=EleutherAI/pythia-1.4b SUFFIX=1.4b bash scripts/run_sprint_1b.sh
```

This runs Q1 activation patching, control, and head decomp.
Expected outputs: `output_q1_patching_1.4b.json`, `output_q1_control_1.4b.json`,
`output_q1_head_decomp_1.4b_L0.json`, `output_q1_head_decomp_1.4b_L1.json`.

If OOM: retry with `PAIRS=8 MODEL=EleutherAI/pythia-1.4b SUFFIX=1.4b bash scripts/run_sprint_1b.sh`.

---

### Step 5 — pythia-1.4b Q2 activations

```bash
python experiments/q2_collect_activations.py \
    --model  EleutherAI/pythia-1.4b \
    --dataset output_q2_dataset_v2.json \
    --output  output_q2_activations_1.4b.npz \
    --meta    output_q2_activations_1.4b_meta.json \
    2>&1 | tee logs/q2_collect_1.4b.log
```

---

### Step 6 — pythia-1.4b Q2 probes

```bash
python experiments/q2_train_probes.py \
    --activations output_q2_activations_1.4b.npz \
    --meta        output_q2_activations_1.4b_meta.json \
    --output      output_q2_probe_results_1.4b.json \
    --figure      q2_figures/q2_auc_vs_layer_1.4b.png \
    --concept     grounded_vs_garbled \
    2>&1 | tee logs/q2_probes_1.4b.log
```

Extract `BEST_LAYER` immediately after with a one-liner — do not open the file:
```bash
BEST_LAYER=$(python -c "
import json
d = json.load(open('output_q2_probe_results_1.4b.json'))
layers = d.get('per_layer') or d.get('layers') or []
best = max(layers, key=lambda x: x.get('auc_real', x.get('auc', 0)))
print(best.get('layer', best.get('layer_idx', 0)))
")
echo "Best layer: $BEST_LAYER"
```

If the JSON schema differs from the above (key names vary), inspect with:
```bash
python -c "import json; d=json.load(open('output_q2_probe_results_1.4b.json')); print(list(d.keys()))"
```
Adapt the extractor to match. Do not read the full file.

---

### Step 7 — pythia-1.4b Q2 steerability-decodability

```bash
python experiments/q2_steerability_decodability.py \
    --model  EleutherAI/pythia-1.4b \
    --output output_q2_steer_decode_1.4b.json \
    2>&1 | tee logs/q2_steer_decode_1.4b.log
```

---

### Step 8 — pythia-1.4b Q2 steering

```bash
python experiments/q2_steer.py \
    --model       EleutherAI/pythia-1.4b \
    --activations output_q2_activations_1.4b.npz \
    --dataset     output_q2_dataset_v2.json \
    --layer       $BEST_LAYER \
    --output      output_q2_steering_1.4b.json \
    2>&1 | tee logs/q2_steer_1.4b.log
```

---

### Step 9 — pythia-1.4b Q3

```bash
python experiments/q3_cot_faithfulness.py \
    --model  EleutherAI/pythia-1.4b \
    --pairs  4 \
    --n-problems 4 \
    --output output_q3_cot_faithfulness_1.4b.json \
    2>&1 | tee logs/q3_1.4b.log
```

---

### Step 10 — Mistral-7B-Instruct Q3

Check VRAM first:
```bash
python -c "import torch; print('Free VRAM:', round((torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated())/1e9, 2), 'GB')"
```

If free VRAM < 5 GB (model may still be in memory from 1.4b), run a garbage
collection probe:
```bash
python -c "import torch, gc; gc.collect(); torch.cuda.empty_cache(); print('Cache cleared')"
```

Then run:
```bash
python experiments/q3_cot_faithfulness.py \
    --model  mistralai/Mistral-7B-Instruct-v0.2 \
    --backend hf \
    --quantize-4bit \
    --instruct \
    --pairs  4 \
    --n-problems 4 \
    --output output_q3_cot_faithfulness_mistral7b.json \
    2>&1 | tee logs/q3_mistral7b.log
```

If OOM: retry with `--pairs 2 --n-problems 2`.

---

### Step 10.5 — Extract key numbers (one Bash call, no file reads)

Run this after all experiment outputs exist. Captures everything needed for
FINDINGS updates without reading any JSON in conversation context:

```bash
python -c "
import json, os

def safe(path, fn):
    if not os.path.exists(path): return 'MISSING'
    try: return fn(json.load(open(path)))
    except Exception as e: return f'ERR:{e}'

# Q1 1.4b
q1 = safe('output_q1_patching_1.4b.json', lambda d: (
    d.get('peak_layer', d.get('max_layer', '?')),
    d.get('peak_pos',   d.get('max_pos',   '?')),
    round(float(d.get('max_effect', d.get('peak_effect', 0))), 3)
))

# Q2 1.4b probes
q2p = safe('output_q2_probe_results_1.4b.json', lambda d: (
    max((d.get('per_layer') or d.get('layers') or []),
        key=lambda x: x.get('auc_real', x.get('auc', 0)),
        default={}).get('layer', '?'),
    round(max((x.get('auc_real', x.get('auc', 0))
               for x in (d.get('per_layer') or d.get('layers') or [])),
              default=0), 3)
))

# Q2 1.4b steering p-value
q2s = safe('output_q2_steering_1.4b.json', lambda d: min(
    (r.get('p_value', 1.0) for r in (d.get('summary') or [])),
    default='?'
))

# Q3 1.4b
q3a = safe('output_q3_cot_faithfulness_1.4b.json', lambda d:
    round(float(d.get('agreement_rate', d.get('direct_cot_agreement_rate', 0))), 3))

# Q3 Mistral
q3m = safe('output_q3_cot_faithfulness_mistral7b.json', lambda d:
    round(float(d.get('agreement_rate', d.get('direct_cot_agreement_rate', 0))), 3))

print(f'Q1_1.4b  peak={q1}')
print(f'Q2_1.4b  best_layer={q2p}  steer_p={q2s}')
print(f'Q3_1.4b  agreement={q3a}')
print(f'Q3_Mistral  agreement={q3m}')
"
```

Copy the printed values. Use them verbatim in Step 11.

---

### Step 11 — Update findings

**Q1_FINDINGS.md** — append a section:

```markdown
## Model Expansion — pythia-1.4b (Sprint 5)

Replicated Q1 on pythia-1.4b (24 layers, d_model=2048).

| Metric | 160m | 410m | 1.4b |
|---|---|---|---|
| Peak layer/pos | L0/P2 | TBD | <from output_q1_patching_1.4b.json: max_layer/max_pos> |
| Max effect size | 0.901 | TBD | <value> |

<one paragraph: does L0/P2 dominance hold? Any new layers active?>

- [ ] Sprint 5B — visualize 1.4b figures via q1_b_compare.py
```

**Q2_FINDINGS.md** — append a section:

```markdown
## Model Expansion — pythia-1.4b (Sprint 5)

| Metric | 160m v2 | 1.4b |
|---|---|---|
| Best probe layer | L3 | <from probe_results_1.4b.json: best layer> |
| Best probe AUC | 1.00 | <value> |
| Steer p-value | 0.010 | <from steering_1.4b.json: p-value at best alpha> |

<one paragraph: does L3-dominance generalise? Does AUC hold at scale?>
```

**Q3_LESSWRONG_DRAFT.md** — append at the end (do not rewrite the draft):

```markdown
---
## Replication: pythia-1.4b and Mistral-7B-Instruct

[One paragraph with 1.4b agreement rate from output_q3_cot_faithfulness_1.4b.json]

[One paragraph with Mistral results from output_q3_cot_faithfulness_mistral7b.json;
 note whether instruction tuning changes the faithfulness pattern]
```

---

### Step 12 — Commit

```bash
git add \
    experiments/q2_steer.py \
    llm/hf_quantized_client.py \
    experiments/q3_cot_faithfulness.py \
    output_q1_patching_1.4b.json \
    output_q1_control_1.4b.json \
    output_q1_head_decomp_1.4b_L0.json \
    output_q1_head_decomp_1.4b_L1.json \
    output_q2_activations_1.4b_meta.json \
    output_q2_probe_results_1.4b.json \
    output_q2_steer_decode_1.4b.json \
    output_q2_steering_1.4b.json \
    output_q3_cot_faithfulness_1.4b.json \
    output_q3_cot_faithfulness_mistral7b.json \
    q2_figures/q2_auc_vs_layer_1.4b.png \
    Q1_FINDINGS.md \
    Q2_FINDINGS.md \
    Q3_LESSWRONG_DRAFT.md \
    SESSION_LOG_2026-05-30.md

# output_q2_activations_1.4b.npz is likely >50MB — add only if under GitHub's 100MB limit
# Check: python -c "import os; print(os.path.getsize('output_q2_activations_1.4b.npz')//1e6, 'MB')"
# If >90MB: skip adding it to git (it's reproducible); add a .gitignore entry instead

git commit -m "$(cat <<'EOF'
Sprint 5: model expansion — pythia-1.4b Q1/Q2/Q3 + Mistral-7B-Instruct Q3

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
EOF
)"
```

Do NOT push. User pushes via `scripts/code-push.sh mirdattamir/pattern-eval-system`.

---

## Anti-patterns to avoid

- No invented numbers in FINDINGS updates — every cell must come from an actual output JSON.
- No new standalone `.md` files (updates go into existing FINDINGS/LW draft files).
- No `--no-verify` or `git push --force`.
- No modifying `requirements*.txt` or `pyproject.toml`.
- Do not touch Q1/Q2/Q3 experiment logic beyond the specified patches.
- The `.npz` activations file may exceed GitHub's 100MB limit — check before adding.

---

## Stop and confirm before:
- Pushing to remote (user handles this).
- Installing packages system-wide (pip install into `.venv_gpu` is fine).
- Modifying any existing test files.
- Anything outside `experiments/`, `llm/`, `Q*.md`, `SESSION_LOG_*.md`, output JSONs.
