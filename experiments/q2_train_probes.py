"""
Q2 Sprint 2C — Probe training.

For each layer, train a logistic-regression probe (grounded vs. ablated)
on the resid_pre activation at the last prompt position. Also train a
shuffled-label control probe at every layer to guard against the probing
fallacy.

Output:
  output_q2_probe_results.json
    {
      layer_results: [{layer, auc, accuracy, n_train, n_test, classes}, ...],
      shuffled_results: [...]                  (same shape, shuffled labels)
      best_layer:           int,
      best_auc:             float,
      auc_above_chance:     bool,               (best - shuffled_best > 0.10)
      ...
    }

  q2_figures/q2_auc_vs_layer.png

Reuses interpretability.probing_classifiers.LinearProbe for training so
the experiment uses the same code path as the public API.

Usage:
    python experiments/q2_train_probes.py
    python experiments/q2_train_probes.py --activations output_q2_activations.npz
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

from interpretability.probing_classifiers import LinearProbe

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42


def train_and_score_one_layer(
    X: np.ndarray, y: np.ndarray, layer_idx: int, concept: str
) -> Dict[str, Any]:
    """Use the LinearProbe wrapper for the production code path, then
    re-fit a parallel sklearn pipeline only for the AUC (LinearProbe's
    result reports accuracy, not AUC)."""
    probe = LinearProbe(layer_idx=layer_idx, concept=concept)
    train_res = probe.train(X, y)

    # Parallel fit for AUC (LinearProbe doesn't expose predict_proba)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(X_train, y_train)
    probs = lr.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, probs))

    return {
        "layer":          layer_idx,
        "auc":            auc,
        "test_accuracy":  float(train_res.test_accuracy),
        "train_accuracy": float(train_res.train_accuracy),
        "n_train":        int(train_res.num_train_samples),
        "n_test":         int(train_res.num_test_samples),
        "classes":        [int(c) for c in train_res.classes],
    }


def main():
    """Train linear probes layer-by-layer on Q2 activations and save AUC results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations", default="output_q2_activations.npz")
    ap.add_argument("--meta", default="output_q2_activations_meta.json")
    ap.add_argument("--output", default="output_q2_probe_results.json")
    ap.add_argument("--figure", default="q2_figures/q2_auc_vs_layer.png")
    ap.add_argument("--concept", default="grounded_vs_ablated")
    args = ap.parse_args()

    data = np.load(args.activations)
    X_all = data["activations"]   # [n, n_layers, d_model]
    y = data["labels"]            # [n]
    meta = json.load(open(args.meta))
    n_examples, n_layers, d_model = X_all.shape

    print(f"\nQ2 Sprint 2C — probe training")
    print(f"  Activations: {args.activations}")
    print(f"  n_examples:  {n_examples}")
    print(f"  n_layers:    {n_layers}")
    print(f"  d_model:     {d_model}")
    print(f"  label counts: grounded={int((y == 0).sum())}  "
          f"ablated={int((y == 1).sum())}")
    print(f"  concept:     {args.concept}")
    print()

    if int((y == 0).sum()) < 5 or int((y == 1).sum()) < 5:
        raise RuntimeError(
            f"Too few examples per class for stable probing: "
            f"grounded={int((y == 0).sum())}, ablated={int((y == 1).sum())}. "
            f"Need ≥5 each. Aborting."
        )

    # Real probes
    print("  Real labels:")
    real_results: List[Dict[str, Any]] = []
    t0 = time.time()
    for l in range(n_layers):
        X = X_all[:, l, :]
        res = train_and_score_one_layer(X, y, l, args.concept)
        real_results.append(res)
        bar = "█" * int(res["auc"] * 30)
        print(f"    L{l:2d}  AUC={res['auc']:.3f}  acc={res['test_accuracy']:.3f}  {bar}")

    # Shuffled-label control
    print("\n  Shuffled labels (probing-fallacy control):")
    rng = np.random.default_rng(RANDOM_SEED)
    y_shuffled = rng.permutation(y)
    shuffled_results: List[Dict[str, Any]] = []
    for l in range(n_layers):
        X = X_all[:, l, :]
        res = train_and_score_one_layer(X, y_shuffled, l, args.concept + "_shuffled")
        shuffled_results.append(res)
        bar = "█" * int(res["auc"] * 30)
        print(f"    L{l:2d}  AUC={res['auc']:.3f}  acc={res['test_accuracy']:.3f}  {bar}")

    aucs_real = [r["auc"] for r in real_results]
    aucs_shuf = [r["auc"] for r in shuffled_results]
    best_layer = int(np.argmax(aucs_real))
    best_auc = float(aucs_real[best_layer])
    shuf_max = float(max(aucs_shuf))
    margin = best_auc - shuf_max
    above_chance = margin > 0.10

    total_time = time.time() - t0
    print(f"\nDone in {total_time:.1f}s")
    print(f"Best layer: L{best_layer}  AUC={best_auc:.3f}")
    print(f"Shuffled max: AUC={shuf_max:.3f}  (margin {margin:+.3f})")
    print(f"{'PASS' if above_chance else 'WARN'}: probe is {'above' if above_chance else 'near'} "
          f"the probing-fallacy floor.")

    output = {
        "experiment":          "Q2_probe_training",
        "model":               meta["model"],
        "dataset_meta":        args.meta,
        "n_examples":          int(n_examples),
        "n_layers":            int(n_layers),
        "d_model":             int(d_model),
        "concept":             args.concept,
        "random_seed":         RANDOM_SEED,
        "test_split":          0.2,
        "n_grounded":          int((y == 0).sum()),
        "n_ablated":           int((y == 1).sum()),
        "best_layer":          best_layer,
        "best_auc":            best_auc,
        "shuffled_max_auc":    shuf_max,
        "auc_above_chance":    bool(above_chance),
        "auc_margin":          float(margin),
        "runtime_seconds":     round(total_time, 1),
        "layer_results":       real_results,
        "shuffled_results":    shuffled_results,
    }
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {args.output}")

    # --- Figure --------------------------------------------------------
    fig_path = Path(args.figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    layers = list(range(n_layers))
    ax.plot(layers, aucs_real, marker="o", color="crimson", lw=2,
            label=f"real labels (best L{best_layer} = {best_auc:.3f})")
    ax.plot(layers, aucs_shuf, marker="s", color="gray", lw=2, alpha=0.7, ls="--",
            label=f"shuffled labels (control, max {shuf_max:.3f})")
    ax.axhline(0.5, color="black", lw=0.6, ls=":", alpha=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe test-set AUC (grounded vs. ablated)")
    ax.set_title(f"Q2 — AUC vs. layer  |  {meta['model'].split('/')[-1]}  |  "
                 f"n={n_examples}  ({int((y==0).sum())} g + {int((y==1).sum())} a)")
    ax.set_xticks(layers)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {fig_path}")


if __name__ == "__main__":
    main()
