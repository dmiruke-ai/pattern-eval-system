"""
Generate Q5 conceptual architecture diagram:
"Q5: Coherence Feature Exists, Relevance Feature Does Not"
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import numpy as np
import os

# Output paths
OUT_DIR = "/home/damir/PORTFOLIOS/pattern-eval-system/figures"
os.makedirs(OUT_DIR, exist_ok=True)
PNG_PATH = os.path.join(OUT_DIR, "diagram5_q5_geometry.png")
SVG_PATH = os.path.join(OUT_DIR, "diagram5_q5_geometry.svg")

# Data
layers = list(range(12))
layer_labels = [f"L{i}" for i in layers]

coherence_auc = [0.999, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
relevance_auc = [0.233, 0.230, 0.214, 0.192, 0.172, 0.140, 0.141, 0.099, 0.076, 0.074, 0.069, 0.070]

# Prompt box contents
prompts = [
    {
        "label": "A: Grounded",
        "text": "\"Circuit Breaker\n(stops calls on failure).\nProblem: preventing\ncascades.\"",
        "color": "#1f77b4",
        "bg": "#e8f4fd",
    },
    {
        "label": "B: Garbled",
        "text": "\"##@! token soup\n@@ random 1234.\nProblem: preventing\ncascades.\"",
        "color": "#d62728",
        "bg": "#fde8e8",
    },
    {
        "label": "C: Coherent-but-Wrong",
        "text": "\"Saga (distributed\ntransactions).\nProblem: preventing\ncascades.\"",
        "color": "#ff7f0e",
        "bg": "#fff3e0",
    },
]

# ---- Figure layout ----
fig = plt.figure(figsize=(14, 10))
fig.patch.set_facecolor("#fafafa")

# Title
fig.text(
    0.5, 0.97,
    "Q5: Coherence Feature Exists, Relevance Feature Does Not",
    ha="center", va="top",
    fontsize=15, fontweight="bold", color="#1a1a2e",
)

# -----------------------------------------------------------------------
# TOP PANEL — three prompt boxes
# -----------------------------------------------------------------------
ax_top = fig.add_axes([0.05, 0.72, 0.90, 0.20])
ax_top.set_xlim(0, 1)
ax_top.set_ylim(0, 1)
ax_top.axis("off")
ax_top.text(0.5, 0.98, "Input Conditions", ha="center", va="top",
            fontsize=11, fontweight="bold", color="#333333",
            transform=ax_top.transAxes)

box_width = 0.26
box_height = 0.72
box_y = 0.08
centers = [0.14, 0.50, 0.86]

for i, (cx, p) in enumerate(zip(centers, prompts)):
    bx = cx - box_width / 2
    rect = patches.FancyBboxPatch(
        (bx, box_y), box_width, box_height,
        boxstyle="round,pad=0.01",
        linewidth=2,
        edgecolor=p["color"],
        facecolor=p["bg"],
        transform=ax_top.transData,
        clip_on=False,
    )
    ax_top.add_patch(rect)
    ax_top.text(
        cx, box_y + box_height - 0.04,
        p["label"],
        ha="center", va="top",
        fontsize=9.5, fontweight="bold", color=p["color"],
    )
    ax_top.text(
        cx, box_y + box_height * 0.48,
        p["text"],
        ha="center", va="center",
        fontsize=7.8, color="#333333",
        linespacing=1.4,
    )

# Connector labels between boxes
ax_top.annotate(
    "", xy=(0.36, 0.50), xytext=(0.24, 0.50),
    arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.5),
)
ax_top.text(0.30, 0.54, "AB:\nCoherence\nprobe", ha="center", va="bottom",
            fontsize=7.5, color="#1f77b4")

ax_top.annotate(
    "", xy=(0.63, 0.50), xytext=(0.75, 0.50),
    arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.5),
)
ax_top.text(0.70, 0.54, "AC:\nRelevance\nprobe", ha="center", va="bottom",
            fontsize=7.5, color="#d62728")

# -----------------------------------------------------------------------
# MIDDLE PANEL — AUC line chart
# -----------------------------------------------------------------------
ax_mid = fig.add_axes([0.10, 0.35, 0.82, 0.30])

ax_mid.plot(layers, coherence_auc, color="#1f77b4", lw=2.5,
            marker="o", markersize=5, label="Coherence (A vs B)")
ax_mid.plot(layers, relevance_auc, color="#d62728", lw=2.5,
            linestyle="--", marker="s", markersize=5, label="Relevance (A vs C)")
ax_mid.axhline(0.5, color="#888888", lw=1.5, linestyle=":", label="chance (0.5)")

ax_mid.set_xticks(layers)
ax_mid.set_xticklabels(layer_labels, fontsize=9)
ax_mid.set_ylim(-0.02, 1.08)
ax_mid.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_mid.set_xlabel("Layer", fontsize=10)
ax_mid.set_ylabel("Linear Probe AUC", fontsize=10)
ax_mid.set_title("Linear Probe AUC by Layer  (5-fold CV, N=126)", fontsize=11, fontweight="bold")
ax_mid.legend(loc="center right", fontsize=9, framealpha=0.9)
ax_mid.grid(axis="y", alpha=0.35, linestyle=":")
ax_mid.set_facecolor("#f8f9fa")

# Annotation: flat coherence
ax_mid.annotate(
    "Coherence: flat ~1.0\n(feature learned at L0)",
    xy=(1, 1.0), xytext=(4.5, 0.88),
    fontsize=8, color="#1f77b4",
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
)
# Annotation: declining relevance
ax_mid.annotate(
    "Relevance: below chance\n& declines further",
    xy=(7, 0.099), xytext=(6.5, 0.28),
    fontsize=8, color="#d62728",
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
)

# -----------------------------------------------------------------------
# BOTTOM PANEL — orthogonality visual
# -----------------------------------------------------------------------
ax_bot = fig.add_axes([0.15, 0.04, 0.70, 0.24])
ax_bot.set_xlim(-1.6, 1.6)
ax_bot.set_ylim(-1.2, 1.3)
ax_bot.axis("off")
ax_bot.set_facecolor("#f0f4ff")
ax_bot.patch.set_visible(True)

# Draw border
border = patches.FancyBboxPatch(
    (-1.55, -1.15), 3.10, 2.40,
    boxstyle="round,pad=0.02",
    linewidth=1.5, edgecolor="#aaaacc", facecolor="#f0f4ff",
)
ax_bot.add_patch(border)

ax_bot.text(0, 1.18, "Representation Geometry: Orthogonal Subspaces",
            ha="center", va="top", fontsize=10, fontweight="bold", color="#1a1a2e")

# Origin dot
ax_bot.plot(0, 0, "ko", markersize=6, zorder=5)

# Coherence arrow (horizontal, blue)
ax_bot.annotate(
    "", xy=(1.2, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle="-|>", color="#1f77b4", lw=3.0, mutation_scale=18),
)
ax_bot.text(1.25, 0.06, "Coherence\ndirection (L3)",
            ha="left", va="bottom", fontsize=9, color="#1f77b4", fontweight="bold")

# Relevance arrow (vertical, red)
ax_bot.annotate(
    "", xy=(0, 1.0), xytext=(0, 0),
    arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=3.0, mutation_scale=18),
)
ax_bot.text(0.07, 1.05, "Relevance\ndirection (L7)",
            ha="left", va="bottom", fontsize=9, color="#d62728", fontweight="bold")

# Right-angle marker
sq_size = 0.10
sq = patches.Rectangle((0, 0), sq_size, sq_size,
                         linewidth=1.2, edgecolor="#555555", facecolor="none")
ax_bot.add_patch(sq)

# Caption
ax_bot.text(0, -0.92,
            "cosine similarity = 0.0 — orthogonal subspaces",
            ha="center", va="center", fontsize=10,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffcc",
                      edgecolor="#999900", linewidth=1.2))

# -----------------------------------------------------------------------
# Dividers between panels
# -----------------------------------------------------------------------
for y in [0.70, 0.32]:
    fig.add_artist(
        plt.Line2D([0.05, 0.95], [y, y], transform=fig.transFigure,
                   color="#cccccc", lw=1.2, linestyle="--")
    )

# Panel labels
for y, label in [(0.935, "CONDITIONS"), (0.625, "PROBE AUC vs LAYER"), (0.26, "GEOMETRY")]:
    fig.text(0.015, y, label, va="center", ha="left",
             fontsize=7.5, color="#888888",
             rotation=90, fontweight="bold")

# -----------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------
plt.savefig(PNG_PATH, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.savefig(SVG_PATH, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

print(f"Saved PNG: {PNG_PATH}")
print(f"Saved SVG: {SVG_PATH}")
