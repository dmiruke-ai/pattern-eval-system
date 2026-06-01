"""
Q1 Visualisation — activation patching heatmap.

Reads output_q1_patching.json and renders:
  1. 2D heatmap  : averaged patching effect (layer × position)
  2. Layer profile: max effect per layer (which depth matters most)
  3. Position profile: max effect per position (which token carries the info)
  4. Per-pair bar chart: peak patching effect per prompt pair

Usage:
    python experiments/q1_visualize.py
    python experiments/q1_visualize.py --input output_q1_patching.json --save q1_figures/

Requires: matplotlib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless-safe; swap to "TkAgg" for interactive
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ------------------------------------------------------------------ #

def load(path: str) -> dict:
    """Load a JSON file from path and return the parsed dict."""
    with open(path) as f:
        return json.load(f)


def heatmap(data: dict, save_dir: Path | None) -> None:
    """Render and optionally save the 3-panel patching effect heatmap."""
    effect = np.array(data["avg_patching_effect"])     # [n_layers, seq_len]
    tokens = data.get("ref_tokens", [])
    n_layers, seq_len = effect.shape
    model_short = data["model"].split("/")[-1]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"Q1 — Activation Patching  |  {model_short}  |  "
        f"component: {data['component']}  |  {data['n_pairs']} pairs",
        fontsize=13, y=1.01
    )

    # ---- 1. 2D heatmap -----------------------------------------------
    ax = axes[0]
    im = ax.imshow(effect, aspect="auto", cmap="RdBu_r",
                   vmin=-0.5, vmax=1.0, origin="lower")
    ax.set_xlabel("Token position")
    ax.set_ylabel("Layer")
    ax.set_title("Avg normalised patching effect\n(layer × position)")
    ax.set_xticks(range(seq_len))
    if tokens:
        ax.set_xticklabels(
            [t.replace("▁", " ") for t in tokens[:seq_len]],
            rotation=45, ha="right", fontsize=7
        )
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([str(l) for l in range(n_layers)], fontsize=7)
    ax.axhline(data["peak_layer"] - 0.5, color="yellow", lw=1.5, ls="--", alpha=0.7)
    ax.axvline(data["peak_position"] - 0.5, color="yellow", lw=1.5, ls="--", alpha=0.7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ---- 2. Layer profile (max across positions) ----------------------
    ax = axes[1]
    layer_max = np.array(data["layer_max_profile"])
    bars = ax.barh(range(n_layers), layer_max, color="steelblue", alpha=0.8)
    bars[data["peak_layer"]].set_color("crimson")
    ax.set_xlabel("Max patching effect")
    ax.set_ylabel("Layer")
    ax.set_title("Layer profile\n(max effect per layer)")
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([str(l) for l in range(n_layers)], fontsize=7)
    ax.axvline(0, color="black", lw=0.5)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    # ---- 3. Position profile (max across layers) ----------------------
    ax = axes[2]
    pos_max = effect.max(axis=0)
    xpos = range(seq_len)
    bars = ax.bar(xpos, pos_max, color="steelblue", alpha=0.8)
    bars[data["peak_position"]].set_color("crimson")
    ax.set_xlabel("Token position")
    ax.set_ylabel("Max patching effect")
    ax.set_title("Position profile\n(max effect per position)")
    ax.set_xticks(xpos)
    if tokens:
        ax.set_xticklabels(
            [t.replace("▁", " ") for t in tokens[:seq_len]],
            rotation=45, ha="right", fontsize=7
        )
    ax.axhline(0, color="black", lw=0.5)

    plt.tight_layout()
    _save_or_show(fig, save_dir, "q1_heatmap.png")


def per_pair_bars(data: dict, save_dir: Path | None) -> None:
    """Render and optionally save the per-pair max-effect bar chart."""
    pairs = data["pair_results"]
    labels = [f"{p['clean_name'][:8]}\n{p['problem'][:20]}…" for p in pairs]
    max_effects = [p["max_effect"] for p in pairs]
    colors = ["steelblue" if v >= 0 else "tomato" for v in max_effects]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(pairs)), max_effects, color=colors, alpha=0.85)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Max patching effect (normalised)")
    ax.set_title(f"Q1 — Max patching effect per prompt pair  |  {data['model'].split('/')[-1]}")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(1, color="green", lw=0.8, ls="--", alpha=0.6, label="full recovery")
    ax.legend(fontsize=8)
    plt.tight_layout()
    _save_or_show(fig, save_dir, "q1_per_pair.png")


def print_summary(data: dict) -> None:
    """Print a formatted text summary of Q1 patching results to stdout."""
    print(f"\nQ1 Results summary")
    print(f"  Model:         {data['model']}")
    print(f"  Component:     {data['component']}")
    print(f"  Pairs:         {data['n_pairs']}")
    print(f"  Peak layer:    {data['peak_layer']}")
    print(f"  Peak position: {data['peak_position']}")
    tokens = data.get("ref_tokens", [])
    if tokens and data["peak_position"] < len(tokens):
        print(f"  Peak token:    {tokens[data['peak_position']]!r}")

    print(f"\n  Layer-max profile:")
    for i, v in enumerate(data["layer_max_profile"]):
        bar = "█" * int(v * 30)
        print(f"    L{i:2d}  {v:.3f}  {bar}")

    print(f"\n  Per-pair peaks:")
    for p in data["pair_results"]:
        print(f"    {p['pair_id'][:24]:24s}  "
              f"max={p['max_effect']:+.3f}  "
              f"L{p['peak_layer']}P{p['peak_position']}  "
              f"clean_ld={p['clean_logit_diff']:+.3f}")


def _save_or_show(fig, save_dir: Path | None, filename: str) -> None:
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / filename
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  Saved: {out}")
    else:
        plt.show()
    plt.close(fig)


def main():
    """Load Q1 JSON results and produce all visualisation figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="output_q1_patching.json")
    ap.add_argument("--save", default="q1_figures",
                    help="Directory to save PNG figures (default: q1_figures/)")
    args = ap.parse_args()

    data = load(args.input)
    save_dir = Path(args.save) if args.save else None

    print_summary(data)
    heatmap(data, save_dir)
    per_pair_bars(data, save_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
