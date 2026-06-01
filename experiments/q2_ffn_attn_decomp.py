"""
Q2 Extension: FFN vs Attention-Head Decomposition at L3

ReDeEP [arXiv:2410.11414] decomposes hallucination into two signals:
  - ECS (External Context Score):   how much attention heads "copy" from context
  - PKS (Parametric Knowledge Score): how much FFN layers inject parametric memory

This experiment replicates that decomposition at L3 (our probe's saturation layer)
by patching ONLY the attention output (attn_out) or ONLY the MLP output (mlp_out)
at L3 and measuring the causal effect on logit difference.

Dataset: same 5-pair × 4-problem setup as Q1.

Metrics per (layer, component):
    patch_effect_attn[l]  =  normalised effect from patching blocks.l.hook_attn_out
    patch_effect_mlp[l]   =  normalised effect from patching blocks.l.hook_mlp_out

Expected (if ReDeEP holds):
    - attn_out at early layers carries ECS (context signal)
    - mlp_out at middle layers carries PKS (parametric signal)
    - Their balance at L3 explains our Q2 probe result

Output:
    output_q2_ffn_attn_decomp.json
    q2_figures/q2_ffn_attn_l3_decomp.png   — L3 breakdown bar chart
    q2_figures/q2_ffn_attn_heatmaps.png    — full heatmaps for attn and mlp

Usage:
    python experiments/q2_ffn_attn_decomp.py
    python experiments/q2_ffn_attn_decomp.py --pairs 4  # fast sanity check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig

# ── same 5 pattern pairs as Q1 ─────────────────────────────────────── #
PATTERN_PAIRS: List[Dict[str, Any]] = [
    {
        "pair_id": "circuit_vs_retry",
        "clean_desc": "Circuit Breaker (stops calls on failure)",
        "clean_token": " Circuit",
        "corrupted_desc": "Retry Backoff (retries on failure)",
        "corrupted_token": " Retry",
        "problems": [
            "preventing cascade failures in distributed systems",
            "protecting services from downstream timeouts",
            "isolating a flaky third-party API dependency",
            "keeping a gateway stable when a backend is down",
        ],
    },
    {
        "pair_id": "saga_vs_2pc",
        "clean_desc": "Saga (events coordinate distributed transactions)",
        "clean_token": " Saga",
        "corrupted_desc": "Two Phase Commit (locks across all nodes)",
        "corrupted_token": " Two",
        "problems": [
            "managing multi-step transactions across microservices",
            "handling rollbacks when one service in a chain fails",
            "coordinating cross-service order and payment flows",
            "maintaining consistency without distributed locks",
        ],
    },
    {
        "pair_id": "eventsourcing_vs_cache",
        "clean_desc": "Event Sourcing (stores state as a stream of events)",
        "clean_token": " Event",
        "corrupted_desc": "Cache Aside (loads from database on a miss)",
        "corrupted_token": " Cache",
        "problems": [
            "maintaining a full audit trail of all state changes",
            "rebuilding the current state by replaying history",
            "enabling temporal queries over past system states",
            "capturing every domain change for downstream consumers",
        ],
    },
    {
        "pair_id": "producer_vs_pubsub",
        "clean_desc": "Producer Consumer (decouples via a bounded queue)",
        "clean_token": " Producer",
        "corrupted_desc": "Publish Subscribe (broadcasts events to subscribers)",
        "corrupted_token": " Publish",
        "problems": [
            "buffering work between a fast producer and slow consumer",
            "rate-matching data ingestion with processing pipelines",
            "processing tasks asynchronously from a work queue",
            "decoupling message generation from message handling",
        ],
    },
    {
        "pair_id": "observer_vs_adapter",
        "clean_desc": "Observer (notifies dependents on subject state change)",
        "clean_token": " Observer",
        "corrupted_desc": "Adapter (translates one interface to another format)",
        "corrupted_token": " Adapter",
        "problems": [
            "notifying multiple components when shared state changes",
            "keeping UI widgets in sync with an underlying data model",
            "propagating domain events to interested subscribers",
            "decoupling a model from its dependent view components",
        ],
    },
]


def build_prompt(desc: str, problem: str) -> str:
    """Return the standard prompt string for an FFN/attn-decomp experiment item."""
    return f"Pattern: {desc}. Problem: {problem}. Recommendation:"


def patch_single_component(
    client: HFLocalClient,
    clean_prompt: str,
    corrupted_prompt: str,
    positive_token: int,
    negative_token: int,
    hook_name: str,
) -> float:
    """
    Patch `hook_name` from clean→corrupted at ALL positions.
    Returns normalised patching effect (0=no effect, 1=full recovery).
    """
    model = client._model

    def ld(logits: torch.Tensor) -> float:
        """Return logit difference (positive - negative) at the last token position."""
        return float((logits[0, -1, positive_token] - logits[0, -1, negative_token]).item())

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(client.to_tokens(clean_prompt))
        corr_logits,  _           = model.run_with_cache(client.to_tokens(corrupted_prompt))

    clean_ld = ld(clean_logits)
    corr_ld  = ld(corr_logits)

    if abs(clean_ld - corr_ld) < 1e-6:
        return 0.0

    clean_act = clean_cache[hook_name]  # [1, seq, d_model]

    def patch_hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        """Replace all aligned positions with the clean activation."""
        # patch all positions from clean activation
        min_len = min(activation.shape[1], clean_act.shape[1])
        activation[:, :min_len, :] = clean_act[:, :min_len, :]
        return activation

    with torch.no_grad():
        patched_logits = model.run_with_hooks(
            client.to_tokens(corrupted_prompt),
            fwd_hooks=[(hook_name, patch_hook)],
        )

    patched_ld = ld(patched_logits)
    effect = (patched_ld - corr_ld) / (clean_ld - corr_ld)
    return float(effect)


def run_decomp(
    model_name: str = "EleutherAI/pythia-160m",
    max_pairs: int | None = None,
    output_path: str = "output_q2_ffn_attn_decomp.json",
    fig_dir: str = "q2_figures",
) -> Dict[str, Any]:
    """
    Decompose the patching effect at each layer into FFN (mlp_out) vs. attention (attn_out)
    contributions by patching each component independently.

    Args:
        model_name:  HuggingFace model ID.
        max_pairs:   Limit dataset size (None = all).
        output_path: Destination JSON path.
        fig_dir:     Directory for output figures.

    Returns:
        Dict with per-layer FFN/attn patching effects and summary statistics.
    """
    print(f"\nQ2 Extension — FFN vs Attn Decomposition")
    print(f"  Model:  {model_name}")

    cfg = LLMConfig(
        provider="hf_local",
        model=model_name,
        temperature=0.0,
        max_tokens=1,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    n_layers = client.n_layers
    print(f"  Layers: {n_layers}   d_model: {client.d_model}")

    dataset: List[Dict] = []
    for pair in PATTERN_PAIRS:
        for problem in pair["problems"]:
            dataset.append({
                "pair_id": pair["pair_id"],
                "clean_prompt": build_prompt(pair["clean_desc"], problem),
                "corrupted_prompt": build_prompt(pair["corrupted_desc"], problem),
                "clean_token": pair["clean_token"],
                "corrupted_token": pair["corrupted_token"],
                "problem": problem,
            })

    if max_pairs is not None:
        dataset = dataset[:max_pairs]

    print(f"  Items:  {len(dataset)}")
    print()

    results = []
    t_start = time.time()

    for i, item in enumerate(dataset):
        pos_tok = client.get_token_id(item["clean_token"])
        neg_tok = client.get_token_id(item["corrupted_token"])

        print(f"  [{i+1:2d}/{len(dataset)}] {item['pair_id']}")

        attn_effects = []
        mlp_effects  = []

        for l in range(n_layers):
            attn_hook = f"blocks.{l}.hook_attn_out"
            mlp_hook  = f"blocks.{l}.hook_mlp_out"

            e_attn = patch_single_component(
                client, item["clean_prompt"], item["corrupted_prompt"],
                pos_tok, neg_tok, attn_hook,
            )
            e_mlp = patch_single_component(
                client, item["clean_prompt"], item["corrupted_prompt"],
                pos_tok, neg_tok, mlp_hook,
            )

            attn_effects.append(round(e_attn, 4))
            mlp_effects.append(round(e_mlp, 4))

        print(f"         attn L3={attn_effects[3]:+.3f}  mlp L3={mlp_effects[3]:+.3f}")

        results.append({
            "pair_id":      item["pair_id"],
            "problem":      item["problem"],
            "clean_token":  item["clean_token"],
            "attn_effects": attn_effects,
            "mlp_effects":  mlp_effects,
        })

        elapsed = time.time() - t_start
        eta = (elapsed / (i + 1)) * (len(dataset) - i - 1)
        print(f"         ETA {eta:.0f}s")

    # ── aggregate ──────────────────────────────────────────────────── #
    attn_matrix = np.array([r["attn_effects"] for r in results])  # [N, L]
    mlp_matrix  = np.array([r["mlp_effects"]  for r in results])

    summary = {
        "model":          model_name,
        "n_layers":       n_layers,
        "n_items":        len(results),
        "mean_attn":      attn_matrix.mean(axis=0).tolist(),
        "std_attn":       attn_matrix.std(axis=0).tolist(),
        "mean_mlp":       mlp_matrix.mean(axis=0).tolist(),
        "std_mlp":        mlp_matrix.std(axis=0).tolist(),
        "l3_attn_mean":   float(attn_matrix[:, 3].mean()),
        "l3_mlp_mean":    float(mlp_matrix[:, 3].mean()),
        "peak_attn_layer": int(np.argmax(attn_matrix.mean(axis=0))),
        "peak_mlp_layer":  int(np.argmax(mlp_matrix.mean(axis=0))),
    }

    output = {"summary": summary, "per_item": results}
    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\n  Saved → {output_path}")

    _make_figures(results, summary, fig_dir, n_layers)

    return output


def _make_figures(results, summary, fig_dir, n_layers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    layers = list(range(n_layers))

    mean_attn = np.array(summary["mean_attn"])
    std_attn  = np.array(summary["std_attn"])
    mean_mlp  = np.array(summary["mean_mlp"])
    std_mlp   = np.array(summary["std_mlp"])

    # ── 1. side-by-side heatmaps ────────────────────────────────────── #
    attn_matrix = np.array([r["attn_effects"] for r in results])
    mlp_matrix  = np.array([r["mlp_effects"]  for r in results])
    pair_ids    = [f"{r['pair_id'][:12]}" for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(results) * 0.4 + 1)))
    fig.suptitle("FFN vs Attention: Patching Effect (0=none, 1=full recovery)", fontsize=12)

    vmin = min(attn_matrix.min(), mlp_matrix.min())
    vmax = max(attn_matrix.max(), mlp_matrix.max())

    for ax, mat, title in [(axes[0], attn_matrix, "Attention out (ECS proxy)"),
                           (axes[1], mlp_matrix,  "MLP out (PKS proxy)")]:
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
        ax.set_xlabel("Layer"); ax.set_ylabel("Item")
        ax.set_title(title)
        ax.set_xticks(layers)
        ax.set_xticklabels([str(l) for l in layers])
        ax.axvline(3 - 0.5, color="cyan", linewidth=1.5, linestyle="--", label="L3 (probe layer)")
        ax.legend(fontsize=8)

    plt.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    plt.tight_layout()
    path = os.path.join(fig_dir, "q2_ffn_attn_heatmaps.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {path}")

    # ── 2. L3 breakdown + mean trajectories ─────────────────────────── #
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("FFN vs Attn Decomposition (ReDeEP-style ECS/PKS)", fontsize=12)

    ax = axes[0]
    x = np.arange(n_layers)
    w = 0.35
    ax.bar(x - w/2, mean_attn, w, label="Attn (ECS)", color="steelblue", alpha=0.8,
           yerr=std_attn, capsize=3)
    ax.bar(x + w/2, mean_mlp,  w, label="MLP (PKS)",  color="darkorange", alpha=0.8,
           yerr=std_mlp, capsize=3)
    ax.axvline(3, color="gold", linestyle=":", linewidth=2, label="L3 probe layer")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Layer"); ax.set_ylabel("Normalised patching effect")
    ax.set_title("Mean attn vs MLP patching effect per layer")
    ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_xticks(layers)

    # zoom in on L3
    ax = axes[1]
    labels = ["Attn L3\n(ECS)", "MLP L3\n(PKS)"]
    vals   = [summary["l3_attn_mean"], summary["l3_mlp_mean"]]
    colors = ["steelblue", "darkorange"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.axhline(0, color="gray", linewidth=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01 * (1 if val >= 0 else -1),
                f"{val:+.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=12)
    ax.set_title("L3 decomposition: which mechanism carries the probe signal?")
    ax.set_ylabel("Normalised patching effect"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(fig_dir, "q2_ffn_attn_l3_decomp.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="EleutherAI/pythia-160m")
    parser.add_argument("--pairs", type=int, default=None)
    parser.add_argument("--output", default="output_q2_ffn_attn_decomp.json")
    parser.add_argument("--fig-dir", default="q2_figures")
    args = parser.parse_args()

    run_decomp(
        model_name=args.model,
        max_pairs=args.pairs,
        output_path=args.output,
        fig_dir=args.fig_dir,
    )
