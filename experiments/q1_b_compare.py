"""
Q1 Sprint 1B — pythia-160m vs. pythia-410m comparison figures.

Run AFTER all of:
    output_q1_patching.json                (160m original — May 15)
    output_q1_control.json                 (160m control  — May 25)
    output_q1_head_decomp.json             (160m L1 head decomp — May 25)
    output_q1_head_decomp_L0.json          (160m L0 head decomp — May 25)
    output_q1_patching_410m.json           (410m original)
    output_q1_control_410m.json            (410m control)
    output_q1_head_decomp_410m_L0.json     (410m L0 head decomp)
    output_q1_head_decomp_410m_L1.json     (410m L1 head decomp)

Produces three figures comparing the two scales:

    q1_figures/q1_160m_vs_410m_layer_max.png
        Layer-max profile (max over positions) for original + control,
        both models on one chart. Tests: does L0-dominance survive scale-up?

    q1_figures/q1_160m_vs_410m_l0p2.png
        Aggregate L0/P2 effect (original vs control) bars, side by side.
        Tests: does the content/position split shape persist?

    q1_figures/q1_160m_vs_410m_head_decomp.png
        Per-head effect at L0 and L1 (last-position), 4 panels.
        Tests: does the "no single head" null persist at 410m?

Usage:
    python experiments/q1_b_compare.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load(path: str) -> Dict[str, Any] | None:
    """Load a JSON file, returning None if the path does not exist."""
    if not Path(path).exists():
        print(f"  ! missing {path}")
        return None
    return json.load(open(path))


def layer_max_compare(orig_s: Dict, ctrl_s: Dict, orig_b: Dict, ctrl_b: Dict, out: Path) -> None:
    """Plot and save the layer-max profile comparison across model scales."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Q1 Sprint 1B — Layer-max profile across scales\n"
        "Each curve: max over positions of the per-layer patching effect, averaged across pairs",
        fontsize=12, y=1.02,
    )

    for ax, kind, s, b in [
        (axes[0], "Original (resid_pre)", orig_s, orig_b),
        (axes[1], "Control (resid_pre, P2 swap)", ctrl_s, ctrl_b),
    ]:
        s_prof = s["layer_max_profile"]
        b_prof = b["layer_max_profile"]
        ax.plot(range(len(s_prof)), s_prof, marker="o", lw=2,
                color="steelblue", label=f"pythia-160m ({len(s_prof)} L)")
        ax.plot(np.linspace(0, len(s_prof) - 1, len(b_prof)), b_prof,
                marker="s", lw=2, color="crimson",
                label=f"pythia-410m ({len(b_prof)} L)  [x-rescaled]")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("Layer (160m index; 410m linearly stretched)")
        ax.set_ylabel("Max effect across positions")
        ax.set_title(kind)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")


def l0p2_compare(orig_s: Dict, ctrl_s: Dict, orig_b: Dict, ctrl_b: Dict, out: Path) -> None:
    """Plot and save the L0/P2 effect bar chart comparing original vs. control across scales."""
    # Mean L0/P2 effect for each cell. The original (May 15) JSON does not
    # carry "l0_p2_mean" — derive from the avg_patching_effect matrix.
    def cell(d: Dict) -> float:
        """Extract the L0/P2 mean patching effect from a results dict."""
        if "l0_p2_mean" in d:
            return float(d["l0_p2_mean"])
        m = np.array(d["avg_patching_effect"])
        return float(m[0, 2])

    cells = {
        "160m original": cell(orig_s),
        "160m control":  cell(ctrl_s),
        "410m original": cell(orig_b),
        "410m control":  cell(ctrl_b),
    }
    delta_s = cells["160m original"] - cells["160m control"]
    delta_b = cells["410m original"] - cells["410m control"]

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(cells.keys())
    vals = [cells[k] for k in labels]
    colors = ["steelblue", "lightsteelblue", "crimson", "lightcoral"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                f"{v:+.3f}", ha="center", va="bottom", fontsize=10)

    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("Mean L0/P2 patching effect")
    ax.set_title(
        f"L0/P2 across scales  |  "
        f"160m content-specific Δ = {delta_s:+.3f}   "
        f"410m content-specific Δ = {delta_b:+.3f}"
    )
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")


def head_decomp_compare(
    s_L0: Dict, s_L1: Dict, b_L0: Dict, b_L1: Dict, out: Path
) -> None:
    """Plot and save per-head patching effects at L0 and L1 for both model scales."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "Q1 Sprint 1B — Per-head patching effect (last position) at L0 & L1, both scales\n"
        "Producer-Consumer vs Publish-Subscribe pair, 4 problems",
        fontsize=12, y=1.0,
    )

    for row, layer_label, s_data, b_data in [
        (0, "L0", s_L0, b_L0),
        (1, "L1", s_L1, b_L1),
    ]:
        for col, data, scale, color in [
            (0, s_data, "160m", "steelblue"),
            (1, b_data, "410m", "crimson"),
        ]:
            ax = axes[row, col]
            n_heads = data["n_heads"]
            last = np.array(data["head_effects_last_pos_mean"])
            all_heads = data["all_heads_last_pos_mean"]
            top = int(np.abs(last).argmax())
            bar_colors = [color if i == top else "lightgray" for i in range(n_heads)]
            ax.bar(range(n_heads), last, color=bar_colors, alpha=0.9)
            ax.axhline(all_heads, color="green", ls="--", lw=1,
                       label=f"all heads at last pos ({all_heads:+.3f})")
            ax.axhline(0, color="black", lw=0.5)
            ax.set_title(f"{scale}  {layer_label}  (n_heads={n_heads})  "
                         f"top |H{top}| = {last[top]:+.3f}")
            ax.set_xlabel("Head index")
            ax.set_ylabel("Per-head effect, last pos")
            ax.set_ylim(-0.05, 0.10)
            ax.set_xticks(range(0, n_heads, max(1, n_heads // 12)))
            ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")


def main():
    """Parse result-file arguments and produce all Q1-B comparison figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-orig",    default="output_q1_patching.json")
    ap.add_argument("--small-control", default="output_q1_control.json")
    ap.add_argument("--small-head-L0", default="output_q1_head_decomp_L0.json")
    ap.add_argument("--small-head-L1", default="output_q1_head_decomp.json")
    ap.add_argument("--big-orig",      default="output_q1_patching_410m.json")
    ap.add_argument("--big-control",   default="output_q1_control_410m.json")
    ap.add_argument("--big-head-L0",   default="output_q1_head_decomp_410m_L0.json")
    ap.add_argument("--big-head-L1",   default="output_q1_head_decomp_410m_L1.json")
    ap.add_argument("--save",          default="q1_figures")
    args = ap.parse_args()

    save = Path(args.save)
    save.mkdir(parents=True, exist_ok=True)

    orig_s = _load(args.small_orig)
    ctrl_s = _load(args.small_control)
    head_s_L0 = _load(args.small_head_L0)
    head_s_L1 = _load(args.small_head_L1)
    orig_b = _load(args.big_orig)
    ctrl_b = _load(args.big_control)
    head_b_L0 = _load(args.big_head_L0)
    head_b_L1 = _load(args.big_head_L1)

    if orig_s and ctrl_s and orig_b and ctrl_b:
        layer_max_compare(orig_s, ctrl_s, orig_b, ctrl_b,
                          save / "q1_160m_vs_410m_layer_max.png")
        l0p2_compare(orig_s, ctrl_s, orig_b, ctrl_b,
                     save / "q1_160m_vs_410m_l0p2.png")
    else:
        print("  Skipping layer-max & L0/P2 figures — missing inputs")

    if head_s_L0 and head_s_L1 and head_b_L0 and head_b_L1:
        head_decomp_compare(head_s_L0, head_s_L1, head_b_L0, head_b_L1,
                            save / "q1_160m_vs_410m_head_decomp.png")
    else:
        print("  Skipping head-decomp figure — missing inputs")


if __name__ == "__main__":
    main()
