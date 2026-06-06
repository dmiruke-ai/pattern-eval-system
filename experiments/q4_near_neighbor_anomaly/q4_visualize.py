"""
Q4 Visualization — generate all figures from output_q4_path_patch_anomaly.json.

Figures produced:
  q4_figures/q4_attn_p2_by_pair.png        — attn→P2 bar chart, anomalous vs controls
  q4_figures/q4_source_recovery_profiles.png — per-pair source-position recovery curves
  q4_figures/q4_attn_weights_full.png       — full attention weight profile at last pos
  q4_figures/q4_summary_table.png           — annotated summary table figure
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

_DEFAULT_INPUT   = ROOT / "output_q4_path_patch_anomaly.json"
_DEFAULT_OUT_DIR = ROOT / "q4_figures"

# Set by main() — do not import these at module level
DATA_PATH: Path = _DEFAULT_INPUT
OUT_DIR:   Path = _DEFAULT_OUT_DIR

PAIR_LABELS = {
    "circuit_vs_retry":      "circuit_vs_retry\n(' Circuit')",
    "saga_vs_2pc":           "saga_vs_2pc\n(' S')",
    "eventsourcing_vs_cache":"eventsourcing\n_vs_cache\n(' Event')",
    "producer_vs_pubsub":    "producer_vs_pubsub\n(' Pro')  ★",
    "observer_vs_adapter":   "observer_vs_adapter\n(' Observer')",
}

PAIR_ORDER = [
    "circuit_vs_retry",
    "observer_vs_adapter",
    "eventsourcing_vs_cache",
    "saga_vs_2pc",
    "producer_vs_pubsub",
]

COLORS = {
    "control":   "#4C72B0",
    "anomalous": "#DD4949",
}


def load():
    return json.loads(DATA_PATH.read_text())


# ── Figure 1: attn→P2 bar chart ───────────────────────────────────────────────

def fig_attn_p2(data):
    by_pair = {}
    for r in data["results"]:
        pid = r["pair_id"]
        w   = r["attn_weights"]["clean"]["pos2_weight"]
        by_pair.setdefault(pid, []).append(w)

    means = {p: np.mean(v) for p, v in by_pair.items()}
    stds  = {p: np.std(v)  for p, v in by_pair.items()}

    ordered = PAIR_ORDER
    ys    = [means[p] for p in ordered]
    yerrs = [stds[p]  for p in ordered]
    cols  = [COLORS["anomalous"] if p == "producer_vs_pubsub" else COLORS["control"]
             for p in ordered]
    xlabels = [PAIR_LABELS[p] for p in ordered]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(ordered)), ys, yerr=yerrs, color=cols,
                  capsize=4, width=0.6, edgecolor="white", linewidth=0.8)

    # P2 token annotations above each bar
    p2_tokens = {"circuit_vs_retry": "' Circuit'", "saga_vs_2pc": "' S'",
                 "eventsourcing_vs_cache": "' Event'", "producer_vs_pubsub": "' Pro'",
                 "observer_vs_adapter": "' Observer'"}
    for i, (p, y) in enumerate(zip(ordered, ys)):
        ax.text(i, y + 0.002, p2_tokens[p], ha="center", va="bottom",
                fontsize=8.5, color="black", style="italic")

    ax.axhline(0.01, color="orange", linestyle="--", linewidth=1.2,
               label="attn→P2 = 0.01 (confusion threshold)")
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Mean attention weight: last token → P2", fontsize=10)
    ax.set_title("Q4: Attention to Pattern-Name Token (P2) by Pair\n"
                 "attn→P2 < 0.01 predicts disambiguation failure",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(ys) * 1.35)
    ax.legend(fontsize=9)

    ctrl_patch = mpatches.Patch(color=COLORS["control"],   label="Control pairs")
    anom_patch = mpatches.Patch(color=COLORS["anomalous"], label="Anomalous pair ★")
    ax.legend(handles=[ctrl_patch, anom_patch], loc="upper right", fontsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT_DIR / "q4_attn_p2_by_pair.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 2: source-position recovery profiles ───────────────────────────────

def fig_source_recovery(data):
    # Collect mean recovery per (pair, source_pos)
    pair_recoveries: dict[str, dict[int, list[float]]] = {}
    for r in data["results"]:
        pid = r["pair_id"]
        pair_recoveries.setdefault(pid, {})
        for rec in r["source_patch"]["recoveries"]:
            s, v = rec["src_pos"], rec["recovery"]
            pair_recoveries[pid].setdefault(s, []).append(v)

    pair_mean: dict[str, dict[int, float]] = {}
    for pid, pos_dict in pair_recoveries.items():
        pair_mean[pid] = {s: float(np.mean(v)) for s, v in pos_dict.items()}

    max_pos = max(max(d.keys()) for d in pair_mean.values())

    fig, axes = plt.subplots(len(PAIR_ORDER), 1, figsize=(11, 11), sharex=True)
    fig.suptitle("Q4: Source-Position Patching Recovery per Pair\n"
                 "Which position, when patched from clean→corrupted, recovers the correct answer?",
                 fontsize=11, fontweight="bold")

    for ax, pid in zip(axes, PAIR_ORDER):
        d    = pair_mean[pid]
        xs   = list(range(max_pos + 1))
        ys   = [d.get(x, 0.0) for x in xs]
        col  = COLORS["anomalous"] if pid == "producer_vs_pubsub" else COLORS["control"]
        ax.bar(xs, ys, color=col, alpha=0.75, width=0.8)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.axvline(2, color="green", linewidth=1.2, linestyle="--", label="P2 (pattern name)")

        # Dominant source
        dom = max(d, key=lambda k: abs(d[k]))
        ax.axvline(dom, color="red", linewidth=1.0, linestyle=":", label=f"dom P{dom}")

        short = pid.replace("_vs_", " vs ")
        ax.set_ylabel(short, fontsize=8, rotation=0, labelpad=90, va="center")
        ax.set_ylim(-0.3, max(max(ys) * 1.2, 0.5))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if pid == PAIR_ORDER[0]:
            ax.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlabel("Source position (token index)", fontsize=10)
    fig.tight_layout(rect=[0.12, 0, 1, 0.95])
    path = OUT_DIR / "q4_source_recovery_profiles.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 3: full attention weight profile at last position ──────────────────

def fig_attn_weights_full(data):
    # One row per pair: mean attention weight profile at last position (clean run)
    pair_attn: dict[str, list[list[float]]] = {}
    for r in data["results"]:
        pid  = r["pair_id"]
        w    = r["attn_weights"]["clean"]["mean_attn_weights"]
        pair_attn.setdefault(pid, []).append(w)

    # Pad all to same length
    max_len = max(len(w) for ws in pair_attn.values() for w in ws)

    fig, axes = plt.subplots(len(PAIR_ORDER), 1, figsize=(11, 10), sharex=True)
    fig.suptitle("Q4: Full Attention Weight Profile — Last Token → All Source Positions\n"
                 "Where does the model look just before generating its recommendation?",
                 fontsize=11, fontweight="bold")

    for ax, pid in zip(axes, PAIR_ORDER):
        rows = pair_attn[pid]
        padded = np.array([r + [0.0] * (max_len - len(r)) for r in rows])
        mean_w = padded.mean(axis=0)
        xs  = list(range(len(mean_w)))
        col = COLORS["anomalous"] if pid == "producer_vs_pubsub" else COLORS["control"]
        ax.bar(xs, mean_w, color=col, alpha=0.75, width=0.8)
        ax.axvline(2, color="green", linewidth=1.4, linestyle="--")

        short = pid.replace("_vs_", " vs ")
        ax.set_ylabel(short, fontsize=8, rotation=0, labelpad=90, va="center")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Source position (token index)", fontsize=10)
    # shared annotation
    axes[0].annotate("P2 = pattern\nname token", xy=(2, axes[0].get_ylim()[1] * 0.8),
                     fontsize=8, color="green", ha="left")
    fig.tight_layout(rect=[0.12, 0, 1, 0.95])
    path = OUT_DIR / "q4_attn_weights_full.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Figure 4: summary comparison table ───────────────────────────────────────

def fig_summary_table(data):
    rows = []
    by_pair: dict[str, list] = {}
    for r in data["results"]:
        by_pair.setdefault(r["pair_id"], []).append(r)

    p2_tokens = {"circuit_vs_retry": "' Circuit'", "saga_vs_2pc": "' S'",
                 "eventsourcing_vs_cache": "' Event'", "producer_vs_pubsub": "' Pro'",
                 "observer_vs_adapter": "' Observer'"}

    verdicts = {
        "circuit_vs_retry":       "Clean — P2 is dominant",
        "observer_vs_adapter":    "Clean — P2 is dominant",
        "eventsourcing_vs_cache": "Partial — late description",
        "saga_vs_2pc":            "No signal — ' S' too generic",
        "producer_vs_pubsub":     "ANOMALOUS — sub-token ambiguity",
    }

    for pid in PAIR_ORDER:
        rs = by_pair[pid]
        mean_p2 = np.mean([r["attn_weights"]["clean"]["pos2_weight"] for r in rs])
        dom_srcs = [r["source_patch"]["dominant_src"] for r in rs]
        from collections import Counter
        dom_str  = ", ".join(f"P{k}" for k, _ in Counter(dom_srcs).most_common(2))
        rows.append([pid.replace("_vs_", " vs "),
                     p2_tokens[pid],
                     f"{mean_p2:.4f}",
                     dom_str,
                     verdicts[pid]])

    col_labels = ["Pair", "P2 token", "mean attn→P2", "dom_src", "Verdict"]
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Color anomalous row
    for j in range(len(col_labels)):
        tbl[5, j].set_facecolor("#FFDCDC")
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#D9E8F5")

    ax.set_title("Q4 Results Summary — Sub-token Distinctiveness at P2 Predicts Disambiguation Success",
                 fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    path = OUT_DIR / "q4_summary_table.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")


def main():
    import argparse
    global DATA_PATH, OUT_DIR
    ap = argparse.ArgumentParser(description="Q4 visualization")
    ap.add_argument("--input",  default=str(_DEFAULT_INPUT),
                    help="Path to output_q4_*.json (default: output_q4_path_patch_anomaly.json)")
    ap.add_argument("--outdir", default=str(_DEFAULT_OUT_DIR),
                    help="Output figure directory (default: q4_figures/)")
    args = ap.parse_args()
    DATA_PATH = Path(args.input)
    OUT_DIR   = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Q4 figures: {DATA_PATH.name} → {OUT_DIR}/")
    data = load()
    fig_attn_p2(data)
    fig_source_recovery(data)
    fig_attn_weights_full(data)
    fig_summary_table(data)
    print(f"\nAll Q4 figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
