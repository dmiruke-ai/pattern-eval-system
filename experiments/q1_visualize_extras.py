"""
Q1 Visualisation — Sprint 1A figures.

Renders the control-experiment heatmap (alongside the original for direct
comparison) and the L1 per-head decomposition bar chart.

Usage:
    python experiments/q1_visualize_extras.py
    python experiments/q1_visualize_extras.py --save q1_figures/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, save_dir: Path, name: str) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out}")
    plt.close(fig)


def control_heatmap(orig_path: str, ctrl_path: str, save_dir: Path) -> None:
    """Render and save the 3-panel control-vs-original patching heatmap."""
    orig = json.load(open(orig_path))
    ctrl = json.load(open(ctrl_path))

    orig_eff = np.array(orig["avg_patching_effect"])
    ctrl_eff = np.array(ctrl["avg_patching_effect"])

    # Align widths
    min_seq = min(orig_eff.shape[1], ctrl_eff.shape[1])
    orig_eff = orig_eff[:, :min_seq]
    ctrl_eff = ctrl_eff[:, :min_seq]
    diff = orig_eff - ctrl_eff

    tokens = orig.get("ref_tokens", [])[:min_seq]
    n_layers = orig_eff.shape[0]
    vmax = max(abs(orig_eff).max(), abs(ctrl_eff).max(), 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    fig.suptitle(
        f"Q1 Control — random-token patching at P2  |  "
        f"{ctrl['model'].split('/')[-1]}  |  {ctrl['n_pairs']} pairs",
        fontsize=13, y=1.02,
    )

    for ax, M, title in [
        (axes[0], orig_eff, "Original (clean → corrupted)"),
        (axes[1], ctrl_eff, "Control (random P2 → corrupted)"),
        (axes[2], diff,     "Original − Control\n(content-specific component)"),
    ]:
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_xlabel("Token position")
        ax.set_ylabel("Layer")
        ax.set_title(title)
        ax.set_xticks(range(min_seq))
        if tokens:
            ax.set_xticklabels(
                [t.replace("▁", " ") for t in tokens],
                rotation=45, ha="right", fontsize=7
            )
        ax.set_yticks(range(n_layers))
        ax.set_yticklabels([str(l) for l in range(n_layers)], fontsize=7)
        # Mark the L0/P2 cell (or wherever swap_index landed in the first pair)
        swap_idx = ctrl["pair_results"][0].get("swap_index", 2)
        if swap_idx < min_seq:
            ax.add_patch(plt.Rectangle((swap_idx - 0.5, -0.5), 1, 1,
                                       fill=False, edgecolor="yellow", lw=2))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    _save(fig, save_dir, "q1_control_heatmap.png")

    # Per-pair L0/P2 comparison
    pair_ids = [p["pair_id"] for p in ctrl["pair_results"]]
    ctrl_l0p2 = np.array([p["l0_p2_effect"] for p in ctrl["pair_results"]])

    orig_l0p2 = []
    for ctrl_p in ctrl["pair_results"]:
        match = next((p for p in orig["pair_results"]
                      if p["pair_id"] == ctrl_p["pair_id"]
                      and p["problem"] == ctrl_p["problem"]), None)
        if match is not None:
            eff = np.array(match["effect_matrix"])
            swap_idx = ctrl_p.get("swap_index", 2)
            orig_l0p2.append(float(eff[0, swap_idx])
                             if swap_idx < eff.shape[1] else float("nan"))
        else:
            orig_l0p2.append(float("nan"))
    orig_l0p2 = np.array(orig_l0p2)

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(pair_ids))
    w = 0.4
    ax.bar(x - w/2, orig_l0p2, w, color="steelblue", alpha=0.85,
           label=f"Original  (mean {np.nanmean(orig_l0p2):+.3f})")
    ax.bar(x + w/2, ctrl_l0p2, w, color="tomato", alpha=0.85,
           label=f"Control   (mean {np.nanmean(ctrl_l0p2):+.3f})")
    ax.axhline(0.20, color="black", ls=":", lw=1, alpha=0.5,
               label="0.20 control threshold")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    short = [f"{p['pair_id'][:14]}\n{p['problem'][:18]}…"
             for p in ctrl["pair_results"]]
    ax.set_xticklabels(short, rotation=60, ha="right", fontsize=6)
    ax.set_ylabel("Patching effect at L0 / P2 (normalised)")
    ax.set_title(f"L0/P2 effect: original vs. random-token control  |  "
                 f"{ctrl['model'].split('/')[-1]}")
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    _save(fig, save_dir, "q1_control_l0p2_per_pair.png")


def head_decomp_bars(path: str, save_dir: Path) -> None:
    """Render and save the per-head patching effect bar charts (last-pos and all-pos)."""
    data = json.load(open(path))
    n_heads = data["n_heads"]
    last = np.array(data["head_effects_last_pos_mean"])
    allp = np.array(data["head_effects_all_pos_mean"])
    all_heads = data["all_heads_last_pos_mean"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(
        f"Q1 Head Decomposition — L{data['layer']} attention heads  |  "
        f"{data['pair_id']}  |  {data['model'].split('/')[-1]}",
        fontsize=13, y=1.02,
    )

    # Mode A: last position only
    ax = axes[0]
    top = int(last.argmax())
    colors = ["crimson" if i == top else "steelblue" for i in range(n_heads)]
    ax.bar(range(n_heads), last, color=colors, alpha=0.85)
    ax.axhline(all_heads, color="green", ls="--", lw=1,
               label=f"all heads patched at last pos ({all_heads:+.3f})")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(n_heads))
    ax.set_xlabel("Head index")
    ax.set_ylabel("Mean patching effect")
    ax.set_title(f"Per-head effect, patch at LAST POSITION only\n"
                 f"(top head: H{top}, effect {last[top]:+.3f})")
    ax.legend(fontsize=9)

    # Mode B: all positions
    ax = axes[1]
    top = int(allp.argmax())
    colors = ["crimson" if i == top else "steelblue" for i in range(n_heads)]
    ax.bar(range(n_heads), allp, color=colors, alpha=0.85)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(n_heads))
    ax.set_xlabel("Head index")
    ax.set_ylabel("Mean patching effect")
    ax.set_title(f"Per-head effect, patch at ALL POSITIONS\n"
                 f"(top head: H{top}, effect {allp[top]:+.3f})")

    plt.tight_layout()
    _save(fig, save_dir, "q1_head_decomp_l1.png")


def main():
    """Load Q1 control and head-decomp JSON results and produce all extra figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="output_q1_patching.json")
    ap.add_argument("--control", default="output_q1_control.json")
    ap.add_argument("--head", default="output_q1_head_decomp.json")
    ap.add_argument("--save", default="q1_figures")
    args = ap.parse_args()

    save_dir = Path(args.save)
    if Path(args.control).exists():
        control_heatmap(args.orig, args.control, save_dir)
    else:
        print(f"  Skipping control heatmap — {args.control} not found")

    if Path(args.head).exists():
        head_decomp_bars(args.head, save_dir)
    else:
        print(f"  Skipping head decomp — {args.head} not found")


if __name__ == "__main__":
    main()
