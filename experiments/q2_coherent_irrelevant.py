"""
Q2 Coherent-But-Irrelevant Probe Test.

Tests whether the L3 "retrieval-coherence" feature (AUC=1.00 on
grounded-vs-garbled) also separates COHERENT-BUT-IRRELEVANT context
from grounded context.

Conditions:
  grounded (0)            — correct pattern P, problem X
  coherent_irrelevant (1) — different pattern Q's real context, same problem X

Pairing: pattern[i] paired with pattern[(i + N//2) % N], maximising
index separation across the 21-pattern library.

The result disambiguates the L3 feature:
  AUC near 1.0  → feature encodes relevance (content match), not just coherence
  AUC near 0.5  → feature only detects coherence; cannot distinguish
                  relevant from irrelevant coherent context

Pipeline:
  1. Build dataset (grounded + coherent-irrelevant, no garbling)
  2. Collect resid_pre activations at last prompt token
  3. Train per-layer logistic-regression probes
  4. Generate comparison figure (grounded-vs-garbled baseline + new curve)
  5. Save output_q2_coherent_irrelevant.json

Usage:
    python experiments/q2_coherent_irrelevant.py
    python experiments/q2_coherent_irrelevant.py --patterns 5   # quick smoke test
    python experiments/q2_coherent_irrelevant.py --model EleutherAI/pythia-1.4b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


PATTERN_LIBRARY_PATH = "patterns/pattern_library.json"
GROUNDED_LABEL = 0
CBI_LABEL = 1          # coherent-but-irrelevant
RANDOM_SEED = 42
MAX_NEW_TOKENS = 40


# ---------------------------------------------------------------------------
# Prompt helpers (identical template to q2_build_dataset_lenmatched.py)
# ---------------------------------------------------------------------------

def build_context_block(p: Dict[str, Any]) -> str:
    """Return the context substring of a grounded prompt for pattern p."""
    return (
        f"Pattern: {p['name']}.\n"
        f"Components: {', '.join(p['components'])}.\n"
        f"Constraints: {'; '.join(p['constraints'][:2])}."
    )


def build_prompt(context_pattern: Dict[str, Any], problem: str) -> str:
    """Build prompt using context_pattern's context block and the given problem."""
    return (
        build_context_block(context_pattern)
        + f"\nProblem: {problem}.\n"
        + "Based on the above pattern, the key components needed are:"
    )


def make_problems(p: Dict[str, Any]) -> List[str]:
    """Generate five probe-training problem variants derived from pattern p's own fields."""
    use_cases = p.get("metadata", {}).get("use_cases", [])
    uc = use_cases[0] if use_cases else f"a {p['problem_type']} system"
    failure = p["failure_modes"][0] if p.get("failure_modes") else "common failures"
    constraint = p["constraints"][0] if p.get("constraints") else "standard constraints"
    tradeoff = p["tradeoffs"][0] if p.get("tradeoffs") else "common tradeoffs"
    return [
        f"implementing a system for {uc}",
        f"handling the failure mode: {failure}",
        f"satisfying the constraint that: {constraint}",
        f"building a robust solution for {p['problem_type'].replace('_', ' ')} concerns",
        f"managing the tradeoff: {tradeoff}",
    ]


def count_component_references(text: str, components: List[str]) -> int:
    """Count how many component names appear (case-insensitively) in text."""
    text = text.lower()
    return sum(1 for c in components if c.lower() in text)


# ---------------------------------------------------------------------------
# Probe helpers
# ---------------------------------------------------------------------------

def probe_one_layer(X: np.ndarray, y: np.ndarray) -> float:
    """Train a logistic probe on activations X with labels y; return ROC-AUC on a 20% held-out split."""
    if len(np.unique(y)) < 2:
        return 0.5
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(X_tr, y_tr)
    probs = lr.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y_te, probs))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Collect activations for coherent-but-irrelevant prompts, train probes, and save results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--patterns", type=int, default=None,
                    help="Limit to first N patterns (debug/smoke test)")
    ap.add_argument("--baseline", default="output_q2_probe_results_v2.json",
                    help="Grounded-vs-garbled probe results for comparison figure")
    ap.add_argument("--output", default="output_q2_coherent_irrelevant.json")
    ap.add_argument("--figure", default="q2_figures/q2_cbi_auc_vs_layer.png")
    args = ap.parse_args()

    library = json.load(open(PATTERN_LIBRARY_PATH))["patterns"]
    if args.patterns:
        library = library[: args.patterns]
    N = len(library)

    print(f"\nQ2 Coherent-But-Irrelevant Probe Test")
    print(f"  Model:    {args.model}")
    print(f"  Patterns: {N}")
    print(f"  Problems per pattern: 5")
    print(f"  Pairing:  pattern[i] ↔ pattern[(i + {N//2}) % {N}]")

    cfg = LLMConfig(
        provider="hf_local",
        model=args.model,
        temperature=0.01,
        max_tokens=1,       # generation not needed; only activations matter
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    tokenizer = client._model.tokenizer
    n_layers = client.n_layers
    d_model = client.d_model
    hook_names = [f"blocks.{l}.hook_resid_pre" for l in range(n_layers)]
    print(f"  Layers:   {n_layers}   d_model: {d_model}")
    print()

    # -----------------------------------------------------------------------
    # Build prompt pairs (no generation — activations only)
    # -----------------------------------------------------------------------
    examples: List[Dict[str, Any]] = []
    t_start = time.time()
    ex_id = 0

    for i, p in enumerate(library):
        j = (i + N // 2) % N
        q = library[j]      # coherent-but-irrelevant pattern

        problems = make_problems(p)
        for prob_idx, problem in enumerate(problems):
            for condition, label, ctx_pat in [
                ("grounded",             GROUNDED_LABEL, p),
                ("coherent_irrelevant",  CBI_LABEL,      q),
            ]:
                prompt = build_prompt(ctx_pat, problem)
                n_tok = len(tokenizer.encode(prompt))

                examples.append({
                    "example_id":           ex_id,
                    "pattern_id":           p["id"],
                    "pattern_name":         p["name"],
                    "context_pattern_id":   ctx_pat["id"],
                    "context_pattern_name": ctx_pat["name"],
                    "problem_idx":          prob_idx,
                    "problem":              problem,
                    "condition":            condition,
                    "label":                label,
                    "prompt":               prompt,
                    "prompt_n_tokens":      n_tok,
                    "n_components":         len(p["components"]),
                })
                ex_id += 1

    total = len(examples)
    print(f"  Built {total} prompts ({total//2} grounded + {total//2} coherent_irrelevant)")

    # -----------------------------------------------------------------------
    # Collect activations
    # -----------------------------------------------------------------------
    print(f"\nCollecting activations ({len(examples)} prompts × {n_layers} layers)…")
    acts = np.zeros((len(examples), n_layers, d_model), dtype=np.float32)
    labels = np.zeros(len(examples), dtype=np.int64)
    t_act = time.time()

    for i, ex in enumerate(examples):
        cache = client.get_activations(ex["prompt"], hook_names)
        for l, name in enumerate(hook_names):
            acts[i, l, :] = cache[name][0, -1, :].numpy()
        labels[i] = ex["label"]
        if (i + 1) % 50 == 0 or i + 1 == len(examples):
            elapsed = time.time() - t_act
            eta = (elapsed / (i + 1)) * (len(examples) - i - 1)
            print(f"  [{i+1:3d}/{len(examples)}] ETA {eta:.0f}s")

    act_time = time.time() - t_act
    print(f"Activations done in {act_time:.1f}s")

    # -----------------------------------------------------------------------
    # Train per-layer probes
    # -----------------------------------------------------------------------
    print("\nTraining probes (grounded=0 vs coherent_irrelevant=1):")
    rng = np.random.default_rng(RANDOM_SEED)
    y_shuf = rng.permutation(labels)

    layer_aucs: List[float] = []
    shuffled_aucs: List[float] = []

    for l in range(n_layers):
        X = acts[:, l, :]
        auc_real = probe_one_layer(X, labels)
        auc_shuf = probe_one_layer(X, y_shuf)
        layer_aucs.append(auc_real)
        shuffled_aucs.append(auc_shuf)
        bar = "█" * int(auc_real * 30)
        print(f"  L{l:2d}  AUC={auc_real:.3f}  shuffled={auc_shuf:.3f}  {bar}")

    best_layer = int(np.argmax(layer_aucs))
    best_auc = float(layer_aucs[best_layer])
    shuf_max = float(max(shuffled_aucs))

    # Interpret the result
    if best_auc >= 0.90:
        interpretation = (
            "RELEVANCE-ENCODING: probe separates coherent-irrelevant from grounded "
            "almost as well as it separates garbled — the L3 feature encodes "
            "content relevance, not just coherence."
        )
    elif best_auc >= 0.70:
        interpretation = (
            "PARTIAL-RELEVANCE: probe partially separates coherent-irrelevant from "
            "grounded — the feature encodes some relevance signal beyond mere coherence, "
            "but with meaningful degradation."
        )
    else:
        interpretation = (
            "COHERENCE-ONLY: probe cannot reliably separate coherent-irrelevant from "
            "grounded — the L3 feature detects structural coherence, not content relevance."
        )

    # -----------------------------------------------------------------------
    # Token-length comparison (grounded vs coherent-irrelevant)
    # -----------------------------------------------------------------------
    g_lens = [e["prompt_n_tokens"] for e in examples if e["label"] == GROUNDED_LABEL]
    c_lens = [e["prompt_n_tokens"] for e in examples if e["label"] == CBI_LABEL]
    len_delta_mean = float(np.mean(np.abs(np.array(g_lens) - np.array(c_lens))))

    total_time = time.time() - t_start
    print(f"\nBest layer: L{best_layer}  AUC={best_auc:.3f}  (shuffled max {shuf_max:.3f})")
    print(f"Mean |grounded_len - cbi_len|: {len_delta_mean:.1f} tokens")
    print(f"\nInterpretation: {interpretation}")

    # -----------------------------------------------------------------------
    # Figure
    # -----------------------------------------------------------------------
    fig_path = Path(args.figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    baseline_aucs = None
    if Path(args.baseline).exists():
        baseline = json.load(open(args.baseline))
        baseline_aucs = [r["auc"] for r in baseline["layer_results"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    layers = list(range(n_layers))

    if baseline_aucs is not None:
        bl = baseline_aucs[:n_layers]
        ax.plot(layers[:len(bl)], bl, marker="s", color="steelblue", lw=2, ls="--",
                label="grounded vs garbled (baseline, v2)")

    ax.plot(layers, layer_aucs, marker="o", color="crimson", lw=2,
            label=f"grounded vs coherent-irrelevant (best L{best_layer}={best_auc:.3f})")
    ax.plot(layers, shuffled_aucs, marker="x", color="gray", lw=1.5, alpha=0.7,
            label=f"shuffled labels (control, max {shuf_max:.3f})")

    ax.axhline(0.5, color="black", lw=0.6, ls=":", alpha=0.5)
    ax.axhline(0.9, color="orange", lw=0.6, ls=":", alpha=0.5, label="0.9 threshold")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe AUC")
    ax.set_title(
        f"Q2 Coherent-But-Irrelevant: grounded vs wrong-but-coherent context\n"
        f"{args.model.split('/')[-1]}  n={len(examples)} "
        f"({sum(labels==0)} grounded + {sum(labels==1)} cbi)"
    )
    ax.set_xticks(layers)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved figure → {fig_path}")

    # -----------------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------------
    n_grounded = int(sum(labels == GROUNDED_LABEL))
    n_cbi = int(sum(labels == CBI_LABEL))

    output = {
        "experiment":           "Q2_coherent_but_irrelevant",
        "model":                args.model,
        "n_patterns":           N,
        "problems_per_pattern": 5,
        "n_examples":           len(examples),
        "n_grounded":           n_grounded,
        "n_coherent_irrelevant": n_cbi,
        "pairing":              f"pattern[i] paired with pattern[(i+{N//2})%{N}]",
        "random_seed":          RANDOM_SEED,
        "best_layer":           best_layer,
        "best_auc":             best_auc,
        "shuffled_max_auc":     shuf_max,
        "auc_margin":           float(best_auc - shuf_max),
        "token_length": {
            "mean_grounded":     float(np.mean(g_lens)),
            "mean_cbi":          float(np.mean(c_lens)),
            "mean_abs_delta":    len_delta_mean,
        },
        "interpretation":       interpretation,
        "layer_aucs":           [round(a, 4) for a in layer_aucs],
        "shuffled_aucs":        [round(a, 4) for a in shuffled_aucs],
        "baseline_aucs":        [round(a, 4) for a in baseline_aucs] if baseline_aucs else None,
        "runtime_seconds":      round(total_time, 1),
        "examples":             examples,
    }

    Path(args.output).write_text(json.dumps(output, indent=2))
    print(f"Saved → {args.output}")
    print(f"\nDone in {total_time:.1f}s")
    print(f"\n{'='*60}")
    print(f"RESULT: best AUC L{best_layer} = {best_auc:.3f}")
    print(f"  grounded-vs-garbled baseline (L3): 1.000")
    print(f"  grounded-vs-coherent-irrelevant:   {best_auc:.3f}")
    print(f"  {interpretation}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
