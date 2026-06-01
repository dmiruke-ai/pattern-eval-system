"""
Q1 Extension: Logit Lens Trajectory

For each pattern pair, projects the residual stream at each layer through
the model's unembedding matrix (W_U) to read layer-by-layer token probabilities.
Tracks how the probability of the correct pattern token evolves L0 → L11.

Based on LogitLens4LLMs [arXiv:2503.11667]:
    logit_lens(l) = softmax(W_U @ LayerNorm(resid_pre[l]))

Two trajectories per pair:
    - P(correct token | resid_pre[l]) on the CLEAN prompt
    - P(correct token | resid_pre[l]) on the CORRUPTED prompt

Also reports entropy at each layer (Entropy-Lens [arXiv:2502.16570]):
    H(l) = -sum(p * log(p))  — low entropy = committed; high = uncertain

Figures:
    q1_figures/q1_logit_lens_trajectories.png  — per-pair probability curves
    q1_figures/q1_logit_lens_mean.png           — mean ± std across all pairs
    q1_figures/q1_logit_lens_entropy.png        — entropy profiles

Output: output_q1_logit_lens.json

Usage:
    python experiments/q1_logit_lens.py
    python experiments/q1_logit_lens.py --pairs 1   # single pair sanity check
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

# ── shared pattern pairs from Q1 ───────────────────────────────────── #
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
        ],
    },
]


def build_prompt(desc: str, problem: str) -> str:
    """Return the standard logit-lens prompt string for a description and problem."""
    return f"Pattern: {desc}. Problem: {problem}. Recommendation:"


def compute_logit_lens(
    client: HFLocalClient,
    prompt: str,
    positive_token_id: int,
    negative_token_id: int,
) -> Dict[str, Any]:
    """
    Run logit lens on `prompt`. Returns per-layer:
      - logit difference (positive_token - negative_token) — matches Q1's metric
      - entropy of the full distribution — Entropy-Lens signal
      - top-1 predicted token string

    Reads resid_pre[l] at the last prompt position, applies final LN + W_U.
    """
    model = client._model

    tokens = client.to_tokens(prompt)
    seq_len = tokens.shape[1]

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    n_layers = model.cfg.n_layers
    logit_diffs = []
    entropies = []
    top1_tokens = []

    W_U = model.W_U       # [d_model, d_vocab]
    b_U = model.b_U        # [d_vocab]
    ln_final = model.ln_final

    for l in range(n_layers):
        resid = cache[f"blocks.{l}.hook_resid_pre"]  # [1, seq, d_model]
        last = resid[0, -1, :]                        # [d_model]

        # raw logit lens: apply final LN + unembedding
        last_normed = ln_final(last.unsqueeze(0)).squeeze(0)
        logits = last_normed @ W_U + b_U              # [d_vocab]

        ld = float((logits[positive_token_id] - logits[negative_token_id]).item())

        probs = torch.softmax(logits, dim=-1)
        entropy = float((-probs * torch.log(probs.clamp(min=1e-10))).sum().item())
        top1 = int(probs.argmax().item())

        logit_diffs.append(ld)
        entropies.append(entropy)
        top1_tokens.append(model.to_str_tokens(torch.tensor([top1]))[0])

    # final layer output
    resid_final = cache["ln_final.hook_normalized"]
    last_final = resid_final[0, -1, :]
    logits_final = last_final @ W_U + b_U
    ld_final = float((logits_final[positive_token_id] - logits_final[negative_token_id]).item())
    probs_final = torch.softmax(logits_final, dim=-1)
    entropy_final = float((-probs_final * torch.log(probs_final.clamp(min=1e-10))).sum().item())
    top1_final = int(probs_final.argmax().item())

    return {
        "seq_len": seq_len,
        "logit_diffs_by_layer": logit_diffs,
        "entropies_by_layer": entropies,
        "top1_tokens_by_layer": top1_tokens,
        "logit_diff_final": ld_final,
        "entropy_final": entropy_final,
        "top1_final": model.to_str_tokens(torch.tensor([top1_final]))[0],
        "n_layers": n_layers,
    }


def run_logit_lens(
    model_name: str = "EleutherAI/pythia-160m",
    max_pairs: int | None = None,
    output_path: str = "output_q1_logit_lens.json",
    fig_dir: str = "q1_figures",
) -> Dict[str, Any]:
    """
    Run the logit-lens trajectory experiment and save figures + JSON results.

    For each (clean, corrupted) prompt pair, projects resid_pre at every layer
    through the unembedding matrix to track token-probability evolution.

    Args:
        model_name:  HuggingFace model ID.
        max_pairs:   Limit dataset size (None = all).
        output_path: Destination for JSON results.
        fig_dir:     Directory for output figures.

    Returns:
        Dict with per-item and averaged logit-diff / entropy trajectories.
    """
    print(f"\nQ1 Extension — Logit Lens Trajectory")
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

    # build flat dataset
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
        clean_tok_id = client.get_token_id(item["clean_token"])
        corr_tok_id  = client.get_token_id(item["corrupted_token"])

        print(f"  [{i+1:2d}/{len(dataset)}] {item['pair_id']}  "
              f"target={item['clean_token']!r} (id={clean_tok_id})")

        # clean prompt: logit_diff = logit(correct) - logit(incorrect)
        clean_lens = compute_logit_lens(client, item["clean_prompt"],
                                        clean_tok_id, corr_tok_id)
        # corrupted prompt: same metric — want to see how low it goes
        corr_lens  = compute_logit_lens(client, item["corrupted_prompt"],
                                        clean_tok_id, corr_tok_id)

        print(f"         clean_final_ld={clean_lens['logit_diff_final']:+.3f}  "
              f"corr_final_ld={corr_lens['logit_diff_final']:+.3f}  "
              f"L0_ld={clean_lens['logit_diffs_by_layer'][0]:+.3f}")

        results.append({
            "pair_id":     item["pair_id"],
            "problem":     item["problem"],
            "clean_token": item["clean_token"],
            "n_layers":    clean_lens["n_layers"],
            # per-layer logit difference on CLEAN prompt
            "clean_ld_traj":    clean_lens["logit_diffs_by_layer"],
            "clean_entropies":  clean_lens["entropies_by_layer"],
            "clean_top1":       clean_lens["top1_tokens_by_layer"],
            # per-layer logit difference on CORRUPTED prompt
            "corr_ld_traj":     corr_lens["logit_diffs_by_layer"],
            "corr_entropies":   corr_lens["entropies_by_layer"],
            "corr_top1":        corr_lens["top1_tokens_by_layer"],
            # final layer
            "clean_final_ld":   clean_lens["logit_diff_final"],
            "corr_final_ld":    corr_lens["logit_diff_final"],
        })

        elapsed = time.time() - t_start
        eta = (elapsed / (i + 1)) * (len(dataset) - i - 1)
        print(f"         ETA {eta:.0f}s")

    # ── aggregate ──────────────────────────────────────────────────── #
    clean_matrix = np.array([r["clean_ld_traj"] for r in results])   # [N, L]
    corr_matrix  = np.array([r["corr_ld_traj"]  for r in results])   # [N, L]
    gap_matrix   = clean_matrix - corr_matrix                         # [N, L]
    ent_matrix   = np.array([r["clean_entropies"] for r in results])

    summary = {
        "model": model_name,
        "n_layers": n_layers,
        "n_items": len(results),
        "mean_clean_ld":  clean_matrix.mean(axis=0).tolist(),
        "std_clean_ld":   clean_matrix.std(axis=0).tolist(),
        "mean_corr_ld":   corr_matrix.mean(axis=0).tolist(),
        "std_corr_ld":    corr_matrix.std(axis=0).tolist(),
        "mean_gap":       gap_matrix.mean(axis=0).tolist(),
        "mean_entropy":   ent_matrix.mean(axis=0).tolist(),
        "layer_of_max_gap":     int(np.argmax(gap_matrix.mean(axis=0))),
        "layer_of_min_entropy": int(np.argmin(ent_matrix.mean(axis=0))),
    }

    output = {"summary": summary, "per_item": results}

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\n  Saved → {output_path}")

    # ── figures ────────────────────────────────────────────────────── #
    _make_figures(results, summary, fig_dir, n_layers)

    return output


def _make_figures(results, summary, fig_dir, n_layers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    layers = list(range(n_layers))

    # ── 1. mean ± std logit difference trajectories ─────────────────── #
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Logit Lens: Logit Difference Trajectory L0→L11", fontsize=13)

    mean_c = np.array(summary["mean_clean_ld"])
    std_c  = np.array(summary["std_clean_ld"])
    mean_x = np.array(summary["mean_corr_ld"])
    std_x  = np.array(summary["std_corr_ld"])
    mean_d = np.array(summary["mean_gap"])

    ax = axes[0]
    ax.fill_between(layers, mean_c - std_c, mean_c + std_c, alpha=0.2, color="steelblue")
    ax.fill_between(layers, mean_x - std_x, mean_x + std_x, alpha=0.2, color="salmon")
    ax.plot(layers, mean_c, "o-", color="steelblue", label="Clean prompt", linewidth=2)
    ax.plot(layers, mean_x, "s--", color="salmon",   label="Corrupted prompt", linewidth=2)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.axvline(summary["layer_of_max_gap"], color="gold", linestyle=":", linewidth=1.5,
               label=f"Max gap @ L{summary['layer_of_max_gap']}")
    ax.set_xlabel("Layer"); ax.set_ylabel("Logit(correct) − Logit(incorrect)")
    ax.set_title("Logit difference by condition"); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    ax.set_xticks(layers)

    ax = axes[1]
    ax.bar(layers, mean_d, color=["steelblue" if v >= 0 else "salmon" for v in mean_d])
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Layer"); ax.set_ylabel("Clean LD − Corrupted LD")
    ax.set_title("Logit-diff gap (clean − corrupted)"); ax.grid(alpha=0.3)
    ax.set_xticks(layers)

    plt.tight_layout()
    path = os.path.join(fig_dir, "q1_logit_lens_mean.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {path}")

    # ── 2. per-pair trajectory grid ─────────────────────────────────── #
    n_pairs = len(set(r["pair_id"] for r in results))
    pair_ids = list(dict.fromkeys(r["pair_id"] for r in results))

    fig, axes = plt.subplots(1, n_pairs, figsize=(4 * n_pairs, 4), sharey=True)
    if n_pairs == 1:
        axes = [axes]
    fig.suptitle("Logit Lens per Pair — Logit Diff (solid=clean, dashed=corrupted)", fontsize=12)

    colors = plt.cm.tab10.colors
    for ax, pid in zip(axes, pair_ids):
        pair_results = [r for r in results if r["pair_id"] == pid]
        for j, r in enumerate(pair_results):
            ax.plot(layers, r["clean_ld_traj"], color=colors[j % 10], linewidth=1.5, alpha=0.8)
            ax.plot(layers, r["corr_ld_traj"], color=colors[j % 10], linewidth=1.0,
                    linestyle="--", alpha=0.5)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_title(pid.replace("_vs_", "\nvs\n"), fontsize=8)
        ax.set_xlabel("Layer"); ax.grid(alpha=0.3)
        ax.set_xticks(layers[::2])
    axes[0].set_ylabel("Logit(correct) − Logit(incorrect)")

    plt.tight_layout()
    path = os.path.join(fig_dir, "q1_logit_lens_trajectories.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {path}")

    # ── 3. entropy profiles ─────────────────────────────────────────── #
    mean_ent = np.array(summary["mean_entropy"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(layers, mean_ent, "o-", color="mediumpurple", linewidth=2)
    ax.axvline(summary["layer_of_min_entropy"], color="gold", linestyle=":",
               linewidth=1.5, label=f"Min entropy @ L{summary['layer_of_min_entropy']}")
    ax.set_xlabel("Layer"); ax.set_ylabel("Entropy (nats)")
    ax.set_title("Entropy-Lens: Model Uncertainty Across Layers (clean prompts)")
    ax.legend(); ax.grid(alpha=0.3); ax.set_xticks(layers)
    plt.tight_layout()
    path = os.path.join(fig_dir, "q1_logit_lens_entropy.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="EleutherAI/pythia-160m")
    parser.add_argument("--pairs", type=int, default=None,
                        help="Limit to first N dataset items (default: all)")
    parser.add_argument("--output", default="output_q1_logit_lens.json")
    parser.add_argument("--fig-dir", default="q1_figures")
    args = parser.parse_args()

    run_logit_lens(
        model_name=args.model,
        max_pairs=args.pairs,
        output_path=args.output,
        fig_dir=args.fig_dir,
    )
