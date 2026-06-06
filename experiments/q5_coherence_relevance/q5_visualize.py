"""
Q5 Visualization — generate all figures from output_q5_coherence_relevance.json.

Figures produced:
  q5_figures/q5_auc_vs_layer.png          — AUC curves: coherence (AB) vs relevance (AC) per layer
  q5_figures/q5_cosine_heatmap.png        — 12×12 cosine similarity matrix AB[L] vs AC[L2]
  q5_figures/q5_cosine_same_layer.png     — cosine(AB[L], AC[L]) per layer (diagonal of heatmap)
  q5_figures/q5_ab_cross_layer.png        — cosine(AB[L1], AB[L2]) stability of coherence direction
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

_DEFAULT_INPUT   = ROOT / "output_q5_coherence_relevance.json"
_DEFAULT_OUT_DIR = ROOT / "q5_figures"

DATA_PATH: Path = _DEFAULT_INPUT
OUT_DIR:   Path = _DEFAULT_OUT_DIR


def load():
    return json.loads(DATA_PATH.read_text())


# ── Figure 1: AUC vs layer ────────────────────────────────────────────────────

def fig_auc_vs_layer(data):
    n = data["n_layers"]
    layers = list(range(n))
    auc_ab = [data["auc_per_layer"]["AB_coherence"][str(l)] for l in layers]
    auc_ac = [data["auc_per_layer"]["AC_relevance"][str(l)] for l in layers]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(layers, auc_ab, "o-", color="#2196F3", linewidth=2, markersize=6,
            label="Probe AB: grounded vs garbled (coherence gate)")
    ax.plot(layers, auc_ac, "s--", color="#FF6B35", linewidth=2, markersize=6,
            label="Probe AC: grounded vs coherent-but-wrong (relevance gate)")

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Chance (0.50)")
    ax.axhline(0.9, color="green", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.axvline(3, color="#2196F3", linestyle=":", alpha=0.4)
    ax.axvline(4, color="#FF6B35", linestyle=":", alpha=0.4)

    best_ac = max(range(n), key=lambda l: auc_ac[l])
    ax.annotate(f"Best relevance: L{best_ac}\nAUC={auc_ac[best_ac]:.3f}",
                xy=(best_ac, auc_ac[best_ac]),
                xytext=(best_ac + 0.5, auc_ac[best_ac] - 0.06),
                fontsize=8.5, color="#FF6B35",
                arrowprops=dict(arrowstyle="->", color="#FF6B35", lw=1))

    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel("AUC (in-sample, 40 examples)", fontsize=10)
    ax.set_title("Q5: Coherence Gate vs Relevance Gate — AUC by Layer\n"
                 "Are the same layers responsible for both?",
                 fontsize=11, fontweight="bold")
    ax.set_xticks(layers)
    ax.set_ylim(0.45, 1.05)
    ax.legend(fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    path = OUT_DIR / "q5_auc_vs_layer.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 2: cosine similarity heatmap (AB[L1] vs AC[L2]) ───────────────────

def fig_cosine_heatmap(data):
    n = data["n_layers"]
    mat = np.zeros((n, n))
    for l1 in range(n):
        for l2 in range(n):
            key = f"L{l1}_AB_vs_L{l2}_AC"
            mat[l1, l2] = data["cosine_AB_vs_AC"][key]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = plt.cm.RdBu_r
    im = ax.imshow(mat, cmap=cmap, vmin=-0.3, vmax=0.3, aspect="auto")

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Cosine similarity", fontsize=9)

    # Annotate the key cells
    l3_l7 = mat[3, 7]
    ax.add_patch(plt.Rectangle((6.5, 2.5), 1, 1, fill=False,
                                edgecolor="gold", linewidth=2.5, label=f"L3_AB vs L7_AC = {l3_l7:.3f}"))
    ax.text(7, 3, f"{l3_l7:.3f}", ha="center", va="center",
            fontsize=8.5, color="black", fontweight="bold")

    # Diagonal annotation
    for i in range(n):
        ax.text(i, i, f"{mat[i,i]:.2f}", ha="center", va="center",
                fontsize=7, color="white" if abs(mat[i,i]) > 0.15 else "black")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"L{i}" for i in range(n)], fontsize=8)
    ax.set_yticklabels([f"L{i}" for i in range(n)], fontsize=8)
    ax.set_xlabel("Relevance probe direction (AC): layer", fontsize=10)
    ax.set_ylabel("Coherence probe direction (AB): layer", fontsize=10)
    ax.set_title("Q5: Cosine Similarity — Coherence Direction vs Relevance Direction\n"
                 "Near zero everywhere → orthogonal features (not the same axis)",
                 fontsize=11, fontweight="bold")

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="none", edgecolor="gold", linewidth=2,
                             label=f"Key cell: L3_AB vs L7_AC = {l3_l7:.3f}")],
              loc="upper right", fontsize=9)
    fig.tight_layout()
    path = OUT_DIR / "q5_cosine_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 3: cosine(AB[L], AC[L]) per layer (diagonal) ──────────────────────

def fig_cosine_diagonal(data):
    n = data["n_layers"]
    layers = list(range(n))
    diag = [data["cosine_AB_vs_AC"][f"L{l}_AB_vs_L{l}_AC"] for l in layers]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(layers, diag,
                  color=["#DD4949" if abs(v) > 0.2 else "#6BAED6" for v in diag],
                  edgecolor="white", linewidth=0.8)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(0.2,  color="gray", linestyle="--", linewidth=0.8, alpha=0.5, label="±0.20 threshold")
    ax.axhline(-0.2, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    for i, v in enumerate(diag):
        ax.text(i, v + (0.005 if v >= 0 else -0.015), f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)

    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers], fontsize=9)
    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel("Cosine similarity (same layer)", fontsize=10)
    ax.set_title("Q5: cosine(AB_probe[L], AC_probe[L]) per Layer\n"
                 "Are coherence and relevance directions aligned at the same layer?",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(min(diag) - 0.08, max(diag) + 0.08)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "q5_cosine_same_layer.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 4: coherence direction stability AB[L1] vs AB[L2] ─────────────────

def fig_ab_cross_layer(data):
    n = data["n_layers"]
    mat = np.zeros((n, n))
    for l1 in range(n):
        for l2 in range(n):
            key = f"L{l1}_AB_vs_L{l2}_AB"
            mat[l1, l2] = data["cosine_AB_vs_AB"].get(key, 1.0 if l1 == l2 else 0.0)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Cosine similarity", fontsize=9)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if mat[i,j] > 0.6 else "black")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"L{i}" for i in range(n)], fontsize=8)
    ax.set_yticklabels([f"L{i}" for i in range(n)], fontsize=8)
    ax.set_xlabel("Layer L2", fontsize=10)
    ax.set_ylabel("Layer L1", fontsize=10)
    ax.set_title("Q5: Coherence Probe Direction Stability Across Layers\n"
                 "cosine(AB_probe[L1], AB_probe[L2]) — does the direction stay consistent?",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    path = OUT_DIR / "q5_ab_cross_layer.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


def main():
    import argparse
    global DATA_PATH, OUT_DIR
    ap = argparse.ArgumentParser(description="Q5 visualization")
    ap.add_argument("--input",  default=str(_DEFAULT_INPUT),
                    help="Path to output_q5_*.json (default: output_q5_coherence_relevance.json)")
    ap.add_argument("--outdir", default=str(_DEFAULT_OUT_DIR),
                    help="Output figure directory (default: q5_figures/)")
    args = ap.parse_args()
    DATA_PATH = Path(args.input)
    OUT_DIR   = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Q5 figures: {DATA_PATH.name} → {OUT_DIR}/")
    data = load()
    fig_auc_vs_layer(data)
    fig_cosine_heatmap(data)
    fig_cosine_diagonal(data)
    fig_ab_cross_layer(data)
    print(f"\nAll Q5 figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
