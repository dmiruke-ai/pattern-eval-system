# pattern-eval-system

A mechanistic interpretability testbed for retrieval-augmented LLMs, built around a 21-pattern structured library and pythia-160m / 410m.

---

## Research questions

**Q1 — Where does retrieved context enter the residual stream?**
Activation patching on (clean-retrieval, corrupted-retrieval) prompt pairs localises the causal locus of context grounding. Result: L0/P2 (the pattern-name token embedding) dominates, with a ~50/50 content-specific / position-specific split. No mid-layer retrieval circuit emerges at 160m or 410m.
→ [LessWrong draft](Q1_LESSWRONG_DRAFT.md)

**Q2 — Can we read "did the model use its context?" from a single layer?**
Per-layer logistic-regression probes on the residual stream at the final prompt token distinguish grounded-from coherent-context vs. same-length garbled-token prompts. After fixing a length-confound artifact, the clean result is L0=0.50 (chance), L1=0.83, L3=1.00. Causal validation via steering vector: erasing the L3 direction from grounded prompts degrades component-reference output (p=0.010, dose-response); injecting into garbled prompts does nothing. The L3 direction is steerable-but-not-logit-lens-decodable → classified as an instruction feature under arXiv:2604.02608.
→ [LessWrong draft](Q2_LESSWRONG_DRAFT.md)

**Q3 — How faithful is chain-of-thought in retrieval-augmented design?** (in progress)
Six-test battery (early-answering, paraphrase, add-mistake, filler, retrieval-swap, constraint-injection) following Lanham et al. 2023.

---

## Results at a glance

| Finding | Claim | Experiment |
|---------|-------|-----------|
| Q1: embedding layer dominates | L0/P2 recovers 90% of clean-vs-corrupted logit difference | `experiments/q1_activation_patching.py` |
| Q1: content/position split | ~50% of L0/P2 effect is position-specific (any non-corrupted token at P2); ~50% content-specific | `experiments/q1_control.py` |
| Q1: scale-invariant | 410m shows same L0–L1 locus; slower decay, no new circuit | `scripts/run_sprint_1b.sh` |
| Q2: retrieval-coherence feature | L1=0.83, L3=1.00 AUC vs. length-matched garbled control | `experiments/q2_train_probes.py` |
| Q2: causal asymmetry | Erasing L3 direction degrades output; injecting into gibberish does nothing | `experiments/q2_steer.py` |
| Q2: instruction feature | L3 direction steerable, not logit-lens decodable | `experiments/q2_steerability_decodability.py` |

---

## Codebase map

**Research layer** (`experiments/`): all experiment scripts are self-contained runners that output JSON to `output_*.json`. Q1 scripts (`q1_activation_patching.py`, `q1_control.py`, `q1_head_decomp.py`, `q1_mlp_producer.py`) implement activation patching via TransformerLens hooks. Q2 scripts (`q2_build_dataset_lenmatched.py`, `q2_collect_activations.py`, `q2_train_probes.py`, `q2_steer.py`, `q2_steerability_decodability.py`, `q2_ffn_attn_decomp.py`) implement the probe-and-steer pipeline. Figures land in `q1_figures/` and `q2_figures/`.

**Infrastructure layer** (`interpretability/`): `hf_local_client.py` wraps HuggingFace + TransformerLens for activation capture and patching. `probing_classifiers.py` provides `LinearProbe` (used by Q2 experiment scripts). `behavioral_analyzer.py` provides hallucination and sycophancy detection (used by Q2 dataset construction to filter grounded examples). The other interpretability modules (`mechanistic_analyzer.py`, `circuit_discovery.py`, `model_steering.py`, `tuned_lens.py`) raise `NotImplementedError` at mock call sites; real implementations go via `hf_local_client`.

**Pattern testbed** (`patterns/`, `retrieval/`, `composition/`, `evaluation/`, `api/`): 21 patterns (concurrency, resilience, state, distributed, GoF) with Python/Go/TypeScript implementations. Retrieval, graph composition, and Aegis-style evaluation form the end-to-end workflow that generates the (clean-retrieval, corrupted-retrieval) prompt pairs used in Q1 and the grounded-vs-garbled dataset in Q2.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Q1 replication (160m, ~25 min CPU)
python experiments/q1_activation_patching.py

# Q2 full pipeline (~25 min CPU total)
python experiments/q2_build_dataset_lenmatched.py
python experiments/q2_collect_activations.py --dataset output_q2_dataset_v2.json
python experiments/q2_train_probes.py
python experiments/q2_steer.py
python experiments/q2_steerability_decodability.py

# Tests (no GPU required)
pytest tests/ -v
```

GPU is not required for 160m experiments. The 410m replication (`scripts/run_sprint_1b.sh`) runs in ~4 hr on CPU or ~20 min on GPU.

---

## Citation

Work in progress. If you use this codebase, please link to this repository and the relevant LessWrong posts above.

Model checkpoints: [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) and [EleutherAI/pythia-410m](https://huggingface.co/EleutherAI/pythia-410m). Mechanistic interpretability tooling: [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens).
