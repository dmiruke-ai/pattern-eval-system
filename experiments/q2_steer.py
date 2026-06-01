"""
Q2 Sprint 2D — Steering vector causal validation.

The v2 probe finds that L3 resid_pre linearly encodes whether the prompt
contains coherent retrieved context (AUC 1.00). This script tests whether
that direction is *causally* upstream of the model's generation:

  Garbled  + add probe direction     → expect more component refs  (↑)
  Grounded − probe direction         → expect fewer component refs  (↓)

A monotonic dose-response across alpha values is the causal signature.

Probe direction: coef_ from LogisticRegression (label 1 = garbled).
  + direction → more "garbled" signal → fewer component refs
  − direction → more "grounded" signal → more component refs

Intervention target: blocks.{layer}.hook_resid_pre at the last prompt token.
The hook is stateful and fires only on the first decode step (prompt length
pass), leaving autoregressive continuation untouched.

Usage:
    python experiments/q2_steer.py
    python experiments/q2_steer.py --layer 1          # test L1 (0.83 AUC)
    python experiments/q2_steer.py --alpha 5 15 30
    python experiments/q2_steer.py --n 40             # larger sample per class

Output: output_q2_steering.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy import stats as scipy_stats
except ImportError as exc:
    raise SystemExit(f"Missing dependency: {exc}. Run: pip install scikit-learn scipy")


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def load_v2_data(
    acts_path: str = "output_q2_activations_v2.npz",
    dataset_path: str = "output_q2_dataset_v2.json",
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """Return activations [N, n_layers, d_model], labels [N], examples list."""
    acts_file = Path(acts_path)
    dataset_file = Path(dataset_path)

    if not acts_file.exists():
        raise FileNotFoundError(f"{acts_file} not found — run q2_collect_activations.py first")
    if not dataset_file.exists():
        raise FileNotFoundError(f"{dataset_file} not found — run q2_build_dataset_lenmatched.py first")

    data = np.load(acts_file)
    acts = data["activations"]    # [N, n_layers, d_model]
    labels = data["labels"]       # [N] — 0=grounded, 1=garbled

    ds = json.load(open(dataset_file))
    examples = ds["examples"]

    assert len(examples) == len(labels), \
        f"Mismatch: {len(examples)} examples vs {len(labels)} labels"

    return acts, labels, examples


def load_pattern_components() -> Dict[str, List[str]]:
    """Build pattern_id → flat component name list (splits on '/')."""
    lib = json.load(open("patterns/pattern_library.json"))
    result: Dict[str, List[str]] = {}
    for p in lib["patterns"]:
        comps: List[str] = []
        for c in p.get("components", []):
            for part in c.split("/"):
                part = part.strip()
                if part:
                    comps.append(part)
        result[p["id"]] = comps
    return result


def count_component_refs(text: str, components: List[str]) -> int:
    """Count how many component names appear (case-insensitively) in text."""
    t = text.lower()
    return sum(1 for c in components if c.lower() in t)


def train_probe(acts: np.ndarray, labels: np.ndarray, layer: int) -> Tuple[np.ndarray, float]:
    """
    Train L2-regularised LR on layer activations.
    Returns (unit-norm direction, training accuracy).
    Direction points toward label=1 (garbled).
    """
    X = acts[:, layer, :]    # [N, d_model]
    y = labels

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    clf.fit(X_s, y)
    acc = clf.score(X_s, y)

    # Coef in *scaled* space → transform back to raw residual-stream space
    # w_raw = w_scaled / scale_  (element-wise division by the scaler's std)
    w_raw = clf.coef_[0] / scaler.scale_
    w_norm = w_raw / (np.linalg.norm(w_raw) + 1e-12)
    return w_norm, acc


# ------------------------------------------------------------------ #
# Steering hook
# ------------------------------------------------------------------ #

def make_steer_hook(direction: torch.Tensor, alpha: float, prompt_len: int):
    """
    Stateful hook: adds alpha * direction to position -1 of resid_pre,
    but ONLY on the first forward pass (when seq_len == prompt_len).
    This steers the prompt representation without affecting autoregressive
    continuation steps.
    """
    applied = [False]

    def hook_fn(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        """Add alpha*direction to the last-token position on the first (prompt) forward pass."""
        if not applied[0] and activation.shape[1] == prompt_len:
            activation = activation.clone()
            activation[:, -1, :] = activation[:, -1, :] + alpha * direction.to(activation.device)
            applied[0] = True
        return activation

    return hook_fn


def generate_steered(
    client: HFLocalClient,
    prompt: str,
    layer: int,
    direction: torch.Tensor,
    alpha: float,
    max_new_tokens: int = 40,
) -> str:
    """Generate text with the probe direction injected at the specified layer and strength."""
    model = client._model
    tokens = model.to_tokens(prompt)
    prompt_len = tokens.shape[1]

    hook_name = f"blocks.{layer}.hook_resid_pre"
    hook_fn = make_steer_hook(direction, alpha, prompt_len)

    model.add_hook(hook_name, hook_fn)
    try:
        with torch.no_grad():
            output = model.generate(
                tokens,
                max_new_tokens=max_new_tokens,
                temperature=0.01,
                verbose=False,
            )
    finally:
        model.reset_hooks()

    new_tokens = output[0, tokens.shape[1]:]
    return model.to_string(new_tokens)


def generate_baseline(client: HFLocalClient, prompt: str, max_new_tokens: int = 40) -> str:
    """Generate text without any steering intervention."""
    model = client._model
    with torch.no_grad():
        tokens = model.to_tokens(prompt)
        output = model.generate(
            tokens,
            max_new_tokens=max_new_tokens,
            temperature=0.01,
            verbose=False,
        )
    new_tokens = output[0, tokens.shape[1]:]
    return model.to_string(new_tokens)


# ------------------------------------------------------------------ #
# Main experiment
# ------------------------------------------------------------------ #

def run_steering(
    layer: int = 3,
    alphas: List[float] = None,
    n_per_class: int = 20,
    seed: int = 42,
    max_new_tokens: int = 40,
    output_path: str = "output_q2_steering.json",
    model_name: str = "EleutherAI/pythia-160m",
    acts_path: str = "output_q2_activations_v2.npz",
    dataset_path: str = "output_q2_dataset_v2.json",
) -> Dict[str, Any]:
    """
    Train a probe, extract its direction, inject it at varying strengths, and
    measure whether component-reference counts increase (grounded steer) or decrease
    (garbled steer).

    Args:
        layer:        Layer at which to apply the steering hook.
        alphas:       List of steering strengths to test (default [10, 20, 40]).
        n_per_class:  Number of grounded and garbled examples to evaluate.
        seed:         Random seed for reproducible sampling.
        max_new_tokens: Generation budget per prompt.
        output_path:  Destination JSON path.
        model_name:   HuggingFace model ID.
        acts_path:    Path to the .npz activations file.
        dataset_path: Path to the Q2 dataset JSON.

    Returns:
        Dict with per-condition steering results and Wilcoxon p-values.
    """
    if alphas is None:
        alphas = [10.0, 20.0, 40.0]

    rng = random.Random(seed)

    print("Q2 Sprint 2D — Steering Vector Causal Validation")
    print(f"  Model       : {model_name}")
    print(f"  Probe layer : L{layer}")
    print(f"  Alphas      : {alphas}")
    print(f"  N per class : {n_per_class}")
    print()

    # --- 1. Load data -------------------------------------------------------
    print("Loading activations and dataset ...")
    acts, labels, examples = load_v2_data(acts_path, dataset_path)
    pattern_components = load_pattern_components()
    print(f"  {len(examples)} examples ({int((labels==0).sum())} grounded, "
          f"{int((labels==1).sum())} garbled)")

    # --- 2. Train probe + get direction ------------------------------------
    print(f"Training probe on L{layer} ...")
    direction_np, probe_acc = train_probe(acts, labels, layer)
    print(f"  Train accuracy: {probe_acc:.3f}")
    direction = torch.tensor(direction_np, dtype=torch.float32)
    # direction points toward garbled (label=1).
    # To steer toward grounded: subtract direction (alpha_effective = -alpha)
    # To steer toward garbled:  add    direction (alpha_effective = +alpha)

    # --- 3. Sample examples per class ---------------------------------------
    grounded_idxs = [i for i, l in enumerate(labels) if l == 0]
    garbled_idxs  = [i for i, l in enumerate(labels) if l == 1]
    rng.shuffle(grounded_idxs)
    rng.shuffle(garbled_idxs)
    grounded_sample = grounded_idxs[:n_per_class]
    garbled_sample  = garbled_idxs[:n_per_class]

    # --- 4. Load model -------------------------------------------------------
    print(f"Loading {model_name} ...")
    cfg = LLMConfig(
        provider="hf_local",
        model=model_name,
        temperature=0.0,
        max_tokens=max_new_tokens,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    print(f"  Loaded {client.n_layers}L {client.d_model}d on {client._device}")
    print()

    # --- 5. Run steering interventions ---------------------------------------
    results: List[Dict] = []
    t_start = time.time()

    def process_set(idxs: List[int], condition: str, steer_sign: float):
        """
        condition: "garbled" or "grounded"
        steer_sign: +1 steers toward grounded (garbled→grounded); -1 steers toward garbled
        """
        for rank, idx in enumerate(idxs):
            ex = examples[idx]
            comps = pattern_components.get(ex["pattern_id"], [])
            prompt = ex["prompt"]

            # Baseline
            t0 = time.time()
            baseline_text = generate_baseline(client, prompt, max_new_tokens)
            baseline_refs = count_component_refs(baseline_text, comps)

            baseline_row = {
                "example_id": ex["example_id"],
                "pattern_id": ex["pattern_id"],
                "condition": condition,
                "alpha": 0.0,
                "steer_sign": steer_sign,
                "n_components": len(comps),
                "component_refs": baseline_refs,
                "completion": baseline_text.strip()[:200],
                "is_baseline": True,
            }
            results.append(baseline_row)

            elapsed = time.time() - t0
            print(f"  [{condition:<8s} {rank+1:2d}/{len(idxs)}] baseline  "
                  f"refs={baseline_refs}  t={elapsed:.1f}s")

            # Steered at each alpha
            for alpha in alphas:
                effective_alpha = steer_sign * alpha   # sign controls direction
                t0 = time.time()
                steered_text = generate_steered(
                    client, prompt, layer, direction, effective_alpha, max_new_tokens
                )
                steered_refs = count_component_refs(steered_text, comps)
                elapsed = time.time() - t0

                results.append({
                    "example_id": ex["example_id"],
                    "pattern_id": ex["pattern_id"],
                    "condition": condition,
                    "alpha": alpha,
                    "effective_alpha": effective_alpha,
                    "steer_sign": steer_sign,
                    "n_components": len(comps),
                    "component_refs": steered_refs,
                    "completion": steered_text.strip()[:200],
                    "is_baseline": False,
                })

                delta = steered_refs - baseline_refs
                print(f"  [{condition:<8s} {rank+1:2d}/{len(idxs)}] α={alpha:4.0f}  "
                      f"refs={steered_refs}  Δ={delta:+d}  t={elapsed:.1f}s")

    # Garbled: steer_sign = -1 → effective alpha negative → subtract garbled direction
    # → moves toward "grounded" region → expect more component refs
    print("=== Garbled examples: steer toward grounded (−direction) ===")
    process_set(garbled_sample, "garbled", steer_sign=-1.0)
    print()

    # Grounded: steer_sign = +1 → effective alpha positive → add garbled direction
    # → moves toward "garbled" region → expect fewer component refs
    print("=== Grounded examples: steer toward garbled (+direction) ===")
    process_set(grounded_sample, "grounded", steer_sign=+1.0)

    total_time = time.time() - t_start

    # --- 6. Summary statistics ----------------------------------------------
    def summarise(cond: str, alpha: Optional[float]) -> Dict[str, Any]:
        """Return mean/std/n of component_refs for a condition and alpha (None = baseline)."""
        if alpha is None:
            rows = [r for r in results if r["condition"] == cond and r["is_baseline"]]
        else:
            rows = [r for r in results if r["condition"] == cond and r["alpha"] == alpha and not r["is_baseline"]]
        refs = [r["component_refs"] for r in rows]
        return {"n": len(refs), "mean": float(np.mean(refs)) if refs else 0.0,
                "std": float(np.std(refs)) if refs else 0.0}

    def paired_wilcoxon(cond: str, alpha: float):
        """Compute paired Wilcoxon signed-rank test between baseline and steered refs."""
        base_rows = {r["example_id"]: r["component_refs"]
                     for r in results if r["condition"] == cond and r["is_baseline"]}
        steer_rows = {r["example_id"]: r["component_refs"]
                      for r in results if r["condition"] == cond
                      and not r["is_baseline"] and r["alpha"] == alpha}
        common = sorted(set(base_rows) & set(steer_rows))
        if len(common) < 5:
            return {"n_pairs": len(common), "statistic": None, "p_value": None}
        base_vals  = [base_rows[eid] for eid in common]
        steer_vals = [steer_rows[eid] for eid in common]
        stat, p = scipy_stats.wilcoxon(steer_vals, base_vals, alternative="greater"
                                        if cond == "garbled" else "less",
                                        zero_method="zsplit")
        return {"n_pairs": len(common), "statistic": float(stat), "p_value": float(p)}

    summary: Dict[str, Any] = {}
    for cond in ("garbled", "grounded"):
        summary[cond] = {
            "baseline": summarise(cond, None),
            "steered_by_alpha": {
                str(a): {
                    "stats": summarise(cond, a),
                    "wilcoxon": paired_wilcoxon(cond, a),
                }
                for a in alphas
            },
        }

    print()
    print("=== Summary ===")
    for cond in ("garbled", "grounded"):
        b = summary[cond]["baseline"]
        print(f"  {cond} baseline: mean refs = {b['mean']:.2f} ± {b['std']:.2f}  (n={b['n']})")
        for a in alphas:
            s = summary[cond]["steered_by_alpha"][str(a)]
            w = s["wilcoxon"]
            delta = s["stats"]["mean"] - b["mean"]
            p_str = f"{w['p_value']:.4f}" if w["p_value"] is not None else "n/a"
            print(f"    α={a:4.0f}: mean refs = {s['stats']['mean']:.2f}  "
                  f"Δ={delta:+.2f}  p={p_str}")

    output = {
        "experiment": "Q2_steering",
        "model": model_name,
        "probe_layer": layer,
        "probe_train_accuracy": probe_acc,
        "direction_norm": float(np.linalg.norm(direction_np)),
        "alphas": alphas,
        "n_per_class": n_per_class,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "runtime_seconds": round(total_time, 1),
        "summary": summary,
        "results": results,
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}  (runtime {total_time:.0f}s)")
    return output


def main():
    """CLI entry point: parse arguments and invoke run_steering()."""
    ap = argparse.ArgumentParser(description="Q2 Sprint 2D: steering vector experiment")
    ap.add_argument("--layer", type=int, default=3,
                    help="Probe + steering layer (default: 3)")
    ap.add_argument("--alpha", type=float, nargs="+", default=[10.0, 20.0, 40.0],
                    help="Steering strengths to test (default: 10 20 40)")
    ap.add_argument("--n", type=int, default=20,
                    help="Max examples per class (default: 20)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--output", default="output_q2_steering.json")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--activations", default="output_q2_activations_v2.npz")
    ap.add_argument("--dataset", default="output_q2_dataset_v2.json")
    args = ap.parse_args()

    run_steering(
        layer=args.layer,
        alphas=args.alpha,
        n_per_class=args.n,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        output_path=args.output,
        model_name=args.model,
        acts_path=args.activations,
        dataset_path=args.dataset,
    )


if __name__ == "__main__":
    main()
