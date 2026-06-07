"""
generate_diagram_q4.py
Generates a conceptual architecture diagram for Q4:
"Tokenization Artifact — P2 Attention Collapse"
Saves to figures/diagram4_q4_tokenization.png and .svg
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.gridspec as gridspec
import numpy as np

# ── Output paths ──────────────────────────────────────────────────────────────
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.path.join(REPO, "figures")
os.makedirs(FIGURES, exist_ok=True)
PNG_OUT = os.path.join(FIGURES, "diagram4_q4_tokenization.png")
SVG_OUT = os.path.join(FIGURES, "diagram4_q4_tokenization.svg")

# ── Colours (match repo palette) ──────────────────────────────────────────────
GREEN      = "#2ecc71"
GREEN_DARK = "#27ae60"
RED        = "#e74c3c"
RED_DARK   = "#c0392b"
GREY_LIGHT = "#ecf0f1"
GREY_MED   = "#bdc3c7"
GREY_DARK  = "#7f8c8d"
BG_WHITE   = "#ffffff"
TITLE_COL  = "#2c3e50"
BLUE       = "#2980b9"

# ── Helpers ───────────────────────────────────────────────────────────────────

def draw_token_sequence(ax, tokens, highlight_idx, color,
                        y_center=0.65, x_start=0.05, x_gap=0.145):
    """Draw a horizontal row of token boxes."""
    boxes = []
    for i, tok in enumerate(tokens):
        x = x_start + i * x_gap
        is_hl = (i == highlight_idx)
        face = color if is_hl else GREY_LIGHT
        edge = (GREEN_DARK if color == GREEN else RED_DARK) if is_hl else GREY_MED
        lw   = 2.5 if is_hl else 1.0
        fc_text = "white" if is_hl else TITLE_COL
        rect = FancyBboxPatch((x - 0.062, y_center - 0.055), 0.124, 0.11,
                              boxstyle="round,pad=0.012",
                              linewidth=lw, edgecolor=edge, facecolor=face,
                              transform=ax.transAxes, clip_on=False)
        ax.add_patch(rect)
        ax.text(x, y_center, tok, ha="center", va="center",
                fontsize=8.5, color=fc_text, fontweight="bold" if is_hl else "normal",
                transform=ax.transAxes, clip_on=False)
        boxes.append(x)
    return boxes


def draw_attention_arrow(ax, x_from, y_from, x_to, y_to, color, lw, label=None):
    """Draw a curved attention arrow."""
    ax.annotate("",
                xy=(x_to, y_to), xycoords="axes fraction",
                xytext=(x_from, y_from), textcoords="axes fraction",
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=lw,
                    connectionstyle="arc3,rad=-0.35",
                    mutation_scale=18,
                ))
    if label:
        mx = (x_from + x_to) / 2
        my = (y_from + y_to) / 2 - 0.10
        ax.text(mx, my, label, ha="center", va="center",
                fontsize=8, color=color, fontweight="bold",
                transform=ax.transAxes)


def panel_border(ax, color):
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2.5)


# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 8), facecolor=BG_WHITE)
fig.patch.set_facecolor(BG_WHITE)

# Title
fig.text(0.5, 0.965, "Q4: Tokenization Artifact — P2 Attention Collapse",
         ha="center", va="top", fontsize=17, fontweight="bold", color=TITLE_COL)
fig.text(0.5, 0.935,
         "Sub-word tokenization fragments multi-word pattern names,\n"
         "creating ambiguous P2 tokens that compete with unrelated patterns and collapse attention.",
         ha="center", va="top", fontsize=9.5, color=GREY_DARK, style="italic")

# Main grid:  [left panel] [right panel]
#             [     bar chart (bottom)      ]
outer = gridspec.GridSpec(2, 2, figure=fig,
                          top=0.91, bottom=0.03,
                          left=0.04, right=0.97,
                          hspace=0.38, wspace=0.10,
                          height_ratios=[1.55, 1.0])

ax_left  = fig.add_subplot(outer[0, 0])
ax_right = fig.add_subplot(outer[0, 1])
ax_bar   = fig.add_subplot(outer[1, :])

# ── LEFT PANEL — Control: Circuit Breaker ─────────────────────────────────────
ax_left.set_facecolor(BG_WHITE)
ax_left.set_xlim(0, 1)
ax_left.set_ylim(0, 1)
ax_left.set_xticks([])
ax_left.set_yticks([])
panel_border(ax_left, GREEN_DARK)
ax_left.set_title('Control pairs  (e.g. Circuit Breaker)',
                  fontsize=11, fontweight="bold", color=GREEN_DARK, pad=7)

tokens_left = ["Pattern:", "Circuit", "Breaker", "(stops", "calls…", "Problem:"]
# P2 = index 1 ("Circuit")
boxes_left = draw_token_sequence(ax_left, tokens_left, highlight_idx=1,
                                  color=GREEN, y_center=0.64)

# Index labels
for i, (x, tok) in enumerate(zip(boxes_left, tokens_left)):
    idx_label = f"T{i}" if i > 0 else "T0"
    ax_left.text(x, 0.515, idx_label, ha="center", va="center",
                 fontsize=7, color=GREY_DARK, transform=ax_left.transAxes)

# P2 annotation
ax_left.text(boxes_left[1], 0.82, "P2 — unambiguous",
             ha="center", va="center", fontsize=8.5, color=GREEN_DARK,
             fontweight="bold", transform=ax_left.transAxes)
ax_left.annotate("", xy=(boxes_left[1], 0.755), xycoords="axes fraction",
                 xytext=(boxes_left[1], 0.81), textcoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>", color=GREEN_DARK, lw=1.5))

# Attention arrow: last token → P2
#   x_from = boxes_left[-1] (last token), y at token level
#   x_to   = boxes_left[1]  (P2 token)
draw_attention_arrow(ax_left,
                     x_from=boxes_left[-1], y_from=0.64,
                     x_to=boxes_left[1],   y_to=0.64,
                     color=GREEN_DARK, lw=4.5,
                     label="attn = 0.015")

# Last-token label
ax_left.text(boxes_left[-1], 0.45, "last token\n(query)", ha="center",
             fontsize=7.5, color=GREY_DARK, transform=ax_left.transAxes)

# Caption
ax_left.text(0.5, 0.07,
             "P2 attention = 0.015  ✓\n"
             "\"Circuit\" is unambiguous — no tokenization split,\n"
             "attention concentrates correctly.",
             ha="center", va="center", fontsize=8.5, color=GREEN_DARK,
             transform=ax_left.transAxes,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#d5f5e3",
                       edgecolor=GREEN_DARK, linewidth=1.5))

# ── RIGHT PANEL — Anomalous: Producer-Consumer ────────────────────────────────
ax_right.set_facecolor(BG_WHITE)
ax_right.set_xlim(0, 1)
ax_right.set_ylim(0, 1)
ax_right.set_xticks([])
ax_right.set_yticks([])
panel_border(ax_right, RED_DARK)
ax_right.set_title('Anomalous pair  (Producer-Consumer)',
                   fontsize=11, fontweight="bold", color=RED_DARK, pad=7)

tokens_right = ["Pattern:", "Pro", "ducer", "-Consumer", "(queue…", "Problem:"]
# P2 = index 1 ("Pro")
boxes_right = draw_token_sequence(ax_right, tokens_right, highlight_idx=1,
                                   color=RED, y_center=0.64)

# Index labels
for i, x in enumerate(boxes_right):
    idx_label = f"T{i}"
    ax_right.text(x, 0.515, idx_label, ha="center", va="center",
                  fontsize=7, color=GREY_DARK, transform=ax_right.transAxes)

# P2 annotation
ax_right.text(boxes_right[1], 0.84, "P2 — AMBIGUOUS",
              ha="center", va="center", fontsize=8.5, color=RED_DARK,
              fontweight="bold", transform=ax_right.transAxes)
ax_right.annotate("", xy=(boxes_right[1], 0.755), xycoords="axes fraction",
                  xytext=(boxes_right[1], 0.83), textcoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color=RED_DARK, lw=1.5))

# Competing patterns annotation (faint, near P2)
competing = ["Protocol", "Proxy", "Professor"]
offsets = [-0.13, 0.0, 0.13]
for label, dx in zip(competing, offsets):
    ax_right.text(boxes_right[1] + dx, 0.91, label,
                  ha="center", va="center", fontsize=7.5,
                  color=RED, alpha=0.45, style="italic",
                  transform=ax_right.transAxes)
ax_right.text(boxes_right[1], 0.965, "shares prefix with:",
              ha="center", va="center", fontsize=7, color=GREY_DARK,
              transform=ax_right.transAxes)

# Attention arrow: last token → P2  (thin — weak attention)
draw_attention_arrow(ax_right,
                     x_from=boxes_right[-1], y_from=0.64,
                     x_to=boxes_right[1],   y_to=0.64,
                     color=RED_DARK, lw=1.5,
                     label="attn = 0.005")

# Last-token label
ax_right.text(boxes_right[-1], 0.45, "last token\n(query)", ha="center",
              fontsize=7.5, color=GREY_DARK, transform=ax_right.transAxes)

# Caption
ax_right.text(0.5, 0.07,
              "P2 attention = 0.005  ✗  (3× collapse)\n"
              "\"Pro\" is shared with Protocol / Proxy / Professor —\n"
              "attention disperses, pattern identity lost.",
              ha="center", va="center", fontsize=8.5, color=RED_DARK,
              transform=ax_right.transAxes,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#fadbd8",
                        edgecolor=RED_DARK, linewidth=1.5))

# ── BOTTOM: Bar chart ─────────────────────────────────────────────────────────
ax_bar.set_facecolor(BG_WHITE)
ax_bar.spines["top"].set_visible(False)
ax_bar.spines["right"].set_visible(False)
ax_bar.spines["left"].set_color(GREY_MED)
ax_bar.spines["bottom"].set_color(GREY_MED)

models   = ["160M", "410M"]
controls = [0.015, 0.015]   # mean_attn_P2 for controls
anomalous = [0.005, 0.005]  # mean_attn_P2 for anomalous

x = np.arange(len(models))
width = 0.32

bars_c = ax_bar.bar(x - width / 2, controls,  width, color=GREEN,      alpha=0.85,
                    edgecolor=GREEN_DARK, linewidth=1.2, label="Controls (unambiguous P2)")
bars_a = ax_bar.bar(x + width / 2, anomalous, width, color=RED,        alpha=0.85,
                    edgecolor=RED_DARK,   linewidth=1.2, label="Anomalous (fragmented P2)")

# Value labels
for bar in bars_c:
    ax_bar.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0004,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9,
                color=GREEN_DARK, fontweight="bold")

for bar in bars_a:
    ax_bar.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0004,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9,
                color=RED_DARK, fontweight="bold")

# 3× collapse annotation
for xi in x:
    ax_bar.annotate("",
                    xy=(xi + width / 2, anomalous[0]),
                    xytext=(xi - width / 2, controls[0]),
                    arrowprops=dict(arrowstyle="<->", color=GREY_DARK,
                                    lw=1.2, connectionstyle="arc3,rad=0"))
    ax_bar.text(xi, (controls[0] + anomalous[0]) / 2 + 0.001,
                "3× collapse", ha="center", va="bottom",
                fontsize=7.5, color=GREY_DARK, style="italic")

ax_bar.set_xticks(x)
ax_bar.set_xticklabels([f"Model size: {m}" for m in models], fontsize=10)
ax_bar.set_ylabel("mean_attn_P2  (last-token → P2)", fontsize=9, color=GREY_DARK)
ax_bar.set_ylim(0, 0.025)
ax_bar.yaxis.set_tick_params(labelsize=8)
ax_bar.set_title("Mean P2 attention weight by model size",
                 fontsize=11, color=TITLE_COL, pad=6)

# Threshold line
ax_bar.axhline(0.010, color=GREY_MED, linestyle="--", linewidth=1.0)
ax_bar.text(1.52, 0.0102, "collapse\nthreshold", fontsize=7,
            color=GREY_DARK, va="bottom", ha="left")

legend = ax_bar.legend(fontsize=9, loc="upper right",
                       framealpha=0.9, edgecolor=GREY_MED)

# ── Save ──────────────────────────────────────────────────────────────────────
for out_path in (PNG_OUT, SVG_OUT):
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=BG_WHITE, edgecolor="none")
    print(f"Saved: {out_path}")

plt.close(fig)
print("Done.")
