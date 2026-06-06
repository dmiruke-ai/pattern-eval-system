"""
Q6 Visualization — generate all figures from output_q6_instruction_conflict.json.

Figures produced:
  q6_figures/q6_winner_by_pair.png          — who wins (instruction vs context) per pair/strength
  q6_figures/q6_dominant_layer_by_pair.png  — where conflict resolution happens (layer)
  q6_figures/q6_patch_heatmap_grid.png      — layer×position patch effect heatmaps
  q6_figures/q6_summary_table.png           — annotated results table
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

_DEFAULT_INPUT   = ROOT / "output_q6_instruction_conflict.json"
_DEFAULT_OUT_DIR = ROOT / "q6_figures"

DATA_PATH: Path = _DEFAULT_INPUT
OUT_DIR:   Path = _DEFAULT_OUT_DIR

PAIR_COLORS = {
    "circuit_vs_retry":   "#4C72B0",
    "producer_vs_pubsub": "#DD4949",
    "circuit_vs_saga":    "#55A868",
}
WINNER_COLORS = {
    "instruction_A":      "#E8762B",
    "retrieved_context_B":"#2196F3",
}


def load():
    return json.loads(DATA_PATH.read_text())


# ── Figure 1: winner breakdown ────────────────────────────────────────────────

def fig_winner(data):
    results = data["results"]
    pairs     = ["circuit_vs_retry", "producer_vs_pubsub", "circuit_vs_saga"]
    strengths = ["explicit", "moderate"]

    fig, axes = plt.subplots(1, len(pairs), figsize=(12, 4.5), sharey=True)
    fig.suptitle("Q6: Who Wins — Instruction (A) vs Retrieved Context (B)?\n"
                 "Pythia-160m follows retrieved context 67% of the time, overriding explicit instructions",
                 fontsize=11, fontweight="bold")

    for ax, pair in zip(axes, pairs):
        for si, strength in enumerate(strengths):
            rs = [r for r in results
                  if r["pair_id"] == pair and r["instruction_strength"] == strength]
            instr_wins = sum(1 for r in rs if r["winner"] == "instruction_A")
            ctx_wins   = sum(1 for r in rs if r["winner"] == "retrieved_context_B")
            total      = len(rs)

            x = si
            ax.bar(x, instr_wins / total, color=WINNER_COLORS["instruction_A"],
                   label="Instruction wins" if si == 0 else "")
            ax.bar(x, ctx_wins / total, bottom=instr_wins / total,
                   color=WINNER_COLORS["retrieved_context_B"],
                   label="Context wins" if si == 0 else "")
            ax.text(x, 0.5, f"I:{instr_wins}\nC:{ctx_wins}",
                    ha="center", va="center", fontsize=9, color="white", fontweight="bold")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["explicit", "moderate"], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(pair.replace("_vs_", "\nvs "), fontsize=9, fontweight="bold",
                     color=PAIR_COLORS[pair])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Fraction of comparisons", fontsize=10)
    instr_patch = mpatches.Patch(color=WINNER_COLORS["instruction_A"],   label="Instruction (A) wins")
    ctx_patch   = mpatches.Patch(color=WINNER_COLORS["retrieved_context_B"], label="Retrieved context (B) wins")
    fig.legend(handles=[instr_patch, ctx_patch], loc="lower center",
               ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    path = OUT_DIR / "q6_winner_by_pair.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 2: dominant resolution layer ───────────────────────────────────────

def fig_dominant_layer(data):
    results   = data["results"]
    pairs     = ["circuit_vs_retry", "producer_vs_pubsub", "circuit_vs_saga"]
    strengths = ["explicit", "moderate"]

    fig, ax = plt.subplots(figsize=(9, 4.5))

    xs, ys, cols, labels = [], [], [], []
    for pi, pair in enumerate(pairs):
        for si, strength in enumerate(strengths):
            rs = [r for r in results
                  if r["pair_id"] == pair and r["instruction_strength"] == strength]
            dom_layers = [r["dominant_layer"] for r in rs]
            x = pi * 3 + si
            for dl in dom_layers:
                xs.append(x)
                ys.append(dl)
                cols.append(PAIR_COLORS[pair])
            ax.errorbar(x, np.mean(dom_layers), yerr=np.std(dom_layers),
                        fmt="o", color=PAIR_COLORS[pair], capsize=4, markersize=8,
                        zorder=5)

    ax.scatter(xs, ys, color=cols, alpha=0.3, zorder=3, s=20)
    ax.axhline(0, color="green", linestyle="--", linewidth=1.2,
               label="Q1 baseline: L0 (no conflict)")
    ax.axhline(data["summary"]["mean_dominant_layer"], color="gray",
               linestyle=":", linewidth=1.0,
               label=f"Mean dominant layer: L{data['summary']['mean_dominant_layer']:.1f}")

    tick_labels = [f"{p.replace('_vs_','\nvs ')}\n{s}"
                   for p in pairs for s in strengths]
    ax.set_xticks([pi * 3 + si for pi in range(len(pairs)) for si in range(len(strengths))])
    ax.set_xticklabels(tick_labels, fontsize=7.5)
    ax.set_ylabel("Dominant resolution layer", fontsize=10)
    ax.set_title("Q6: Where Is the Conflict Resolved? (Dominant Patch Layer)\n"
                 "Deeper than Q1 baseline (L0) — conflict requires more processing",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(-0.5, 12)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "q6_dominant_layer_by_pair.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 3: patch effect heatmaps (layer × position) ───────────────────────

def fig_heatmaps(data):
    results = data["results"]
    n_layers = data["summary"]["by_strength"]["explicit"]["total"] and 12

    # Pick one representative per pair (explicit, first problem)
    picks = {}
    for pair in ["circuit_vs_retry", "producer_vs_pubsub", "circuit_vs_saga"]:
        for r in results:
            if r["pair_id"] == pair and r["instruction_strength"] == "explicit":
                picks[pair] = r
                break

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Q6: Patch Effect Heatmap (layer × position) — Explicit Instruction Condition\n"
                 "Brighter = patching that cell from clean→conflict run recovers more of the correct answer",
                 fontsize=11, fontweight="bold")

    for ax, pair in zip(axes, ["circuit_vs_retry", "producer_vs_pubsub", "circuit_vs_saga"]):
        r = picks.get(pair)
        if r is None:
            ax.set_visible(False)
            continue

        effects = r["patch_effects"]
        seq_len = r["seq_len"]
        mat     = np.zeros((12, seq_len))

        for key, val in effects.items():
            lp = key[1:].split("P")
            if len(lp) == 2:
                l, p = int(lp[0]), int(lp[1])
                if l < 12 and p < seq_len:
                    mat[l, p] = val

        vmax = max(abs(mat).max(), 0.5)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        dom_l = r["dominant_layer"]
        dom_p = r["dominant_pos"]
        ax.add_patch(plt.Rectangle((dom_p - 0.5, dom_l - 0.5), 1, 1,
                                   fill=False, edgecolor="gold", linewidth=2))

        short  = pair.replace("_vs_", " vs ")
        winner = "INSTRUCTION" if r["winner"] == "instruction_A" else "CONTEXT"
        ax.set_title(f"{short}\nwinner={winner} | dom=L{dom_l}P{dom_p}",
                     fontsize=8.5, fontweight="bold", color=PAIR_COLORS[pair])
        ax.set_xlabel("Token position", fontsize=9)
        ax.set_ylabel("Layer" if pair == "circuit_vs_retry" else "", fontsize=9)
        ax.set_yticks(range(12))
        ax.set_yticklabels([f"L{l}" for l in range(12)], fontsize=7)

    fig.tight_layout()
    path = OUT_DIR / "q6_patch_heatmap_grid.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 4: summary table ────────────────────────────────────────────────────

def fig_summary_table(data):
    results = data["results"]
    rows = []
    for r in results:
        dom_tok = r.get("dominant_token", "?")
        rows.append([
            r["pair_id"].replace("_vs_", " vs "),
            r["instruction_strength"],
            r["problem"][:45] + "…",
            "INSTRUCTION" if r["winner"] == "instruction_A" else "CONTEXT",
            f"L{r['dominant_layer']} / P{r['dominant_pos']}",
            repr(dom_tok),
            f"{r['dominant_effect']:.3f}",
        ])

    col_labels = ["Pair", "Strength", "Problem", "Winner", "Dom cell", "Dom token", "Effect"]
    fig, ax = plt.subplots(figsize=(16, 5.5))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.45)

    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#D9E8F5")

    for i, r_data in enumerate(rows):
        winner_col = 3
        if rows[i][winner_col] == "INSTRUCTION":
            tbl[i + 1, winner_col].set_facecolor("#FFE8D6")
        else:
            tbl[i + 1, winner_col].set_facecolor("#D6E8FF")

    ax.set_title("Q6 Full Results — Instruction vs Retrieved Context Conflict",
                 fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    path = OUT_DIR / "q6_summary_table.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")


def main():
    import argparse
    global DATA_PATH, OUT_DIR
    ap = argparse.ArgumentParser(description="Q6 visualization")
    ap.add_argument("--input",  default=str(_DEFAULT_INPUT),
                    help="Path to output_q6_*.json (default: output_q6_instruction_conflict.json)")
    ap.add_argument("--outdir", default=str(_DEFAULT_OUT_DIR),
                    help="Output figure directory (default: q6_figures/)")
    args = ap.parse_args()
    DATA_PATH = Path(args.input)
    OUT_DIR   = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Q6 figures: {DATA_PATH.name} → {OUT_DIR}/")
    data = load()
    fig_winner(data)
    fig_dominant_layer(data)
    fig_heatmaps(data)
    fig_summary_table(data)
    print(f"\nAll Q6 figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
