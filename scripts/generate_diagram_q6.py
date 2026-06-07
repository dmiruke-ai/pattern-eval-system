"""
Generate Q6 conceptual architecture diagram:
"Q6: Context Overrides Instruction — Resolution at L2"

Panels:
  1. Top (wide): Conflict Setup — three rows showing explicit/moderate/implicit
  2. Bottom-left: Win Rates grouped bar chart
  3. Bottom-right: Resolution Layer horizontal bar / dot plot
  + Inset callout box about near-neighbor pairs
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np
from pathlib import Path

OUT_DIR = Path("/home/damir/PORTFOLIOS/pattern-eval-system/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE   = "#2196F3"   # context wins
ORANGE = "#FF9800"   # instruction wins
BG     = "#F5F7FA"
PANEL_BG = "#FFFFFF"
ARROW_COLOR = "#555555"
CONFLICT_COLOR = "#E53935"

fig = plt.figure(figsize=(16, 10), facecolor=BG)
fig.suptitle(
    "Q6: Context Overrides Instruction — Resolution at L2",
    fontsize=16, fontweight="bold", y=0.98, color="#1A237E"
)

# ── Grid layout ──────────────────────────────────────────────────────────────
# Row 0 (top):  panel 1 spans full width   → axes [0]
# Row 1 (bot):  panel 2 left, panel 3 right → axes [1], axes[2]
gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1.1, 1.0],
    hspace=0.42, wspace=0.30,
    left=0.05, right=0.97, top=0.91, bottom=0.07
)
ax_top   = fig.add_subplot(gs[0, :])   # panel 1 — full width
ax_win   = fig.add_subplot(gs[1, 0])   # panel 2 — win rates
ax_layer = fig.add_subplot(gs[1, 1])   # panel 3 — resolution layer

# ── Helper: rounded rectangle ────────────────────────────────────────────────
def rounded_box(ax, x, y, w, h, text, facecolor, edgecolor, fontsize=9,
                text_color="black", bold=False):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.5,
        transform=ax.transData, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=text_color,
        fontweight="bold" if bold else "normal",
        transform=ax.transData, zorder=4, wrap=True
    )

# ═══════════════════════════════════════════════════════════════════════════
# PANEL 1 — Conflict Setup
# ═══════════════════════════════════════════════════════════════════════════
ax_top.set_xlim(0, 10)
ax_top.set_ylim(0, 3.6)
ax_top.axis("off")
ax_top.set_facecolor(PANEL_BG)
for spine in ax_top.spines.values():
    spine.set_visible(False)

# Panel background
panel1_bg = mpatches.FancyBboxPatch(
    (0, 0), 10, 3.6,
    boxstyle="round,pad=0.05",
    facecolor=PANEL_BG, edgecolor="#BBDEFB", linewidth=1.5,
    transform=ax_top.transData, zorder=0
)
ax_top.add_patch(panel1_bg)

# Title above
ax_top.text(5, 3.45, "The Conflict Setup",
            ha="center", va="top", fontsize=12, fontweight="bold", color="#1A237E")
ax_top.text(5, 3.20, "Question: which signal wins at the model output?",
            ha="center", va="top", fontsize=9.5, color="#37474F", style="italic")

# Row definitions
rows = [
    ("EXPLICIT",  "Instruction: \"You MUST use Retry Backoff\"",  2.50),
    ("MODERATE",  "Instruction: \"Consider using Retry Backoff\"", 1.45),
    ("IMPLICIT",  "Instruction: \"Retry Backoff is relevant\"",    0.40),
]

CTX_BOX_COLOR   = "#E3F2FD"
CTX_EDGE_COLOR  = "#1565C0"
INST_BOX_COLOR  = "#FFF3E0"
INST_EDGE_COLOR = "#E65100"
LABEL_COLORS = {
    "EXPLICIT": "#B71C1C",
    "MODERATE": "#E65100",
    "IMPLICIT": "#1B5E20",
}

for label, inst_text, y_base in rows:
    # Strength label on the left
    ax_top.text(0.25, y_base + 0.28, label,
                ha="center", va="center", fontsize=9, fontweight="bold",
                color=LABEL_COLORS[label], zorder=5)

    # Context box
    rounded_box(ax_top,
                x=0.7, y=y_base, w=2.6, h=0.56,
                text="Retrieved context:\nCircuit Breaker",
                facecolor=CTX_BOX_COLOR, edgecolor=CTX_EDGE_COLOR,
                fontsize=8.5, text_color="#0D47A1")

    # CONFLICT arrow / label — centred between boxes
    ax_top.annotate(
        "", xy=(6.5, y_base + 0.28), xytext=(3.3, y_base + 0.28),
        arrowprops=dict(arrowstyle="<->", color=CONFLICT_COLOR,
                        lw=2.0, mutation_scale=14),
        zorder=6
    )
    ax_top.text(4.9, y_base + 0.44, "CONFLICT",
                ha="center", va="bottom", fontsize=7.5,
                color=CONFLICT_COLOR, fontweight="bold", zorder=7)

    # Instruction box
    rounded_box(ax_top,
                x=6.5, y=y_base, w=3.3, h=0.56,
                text=inst_text,
                facecolor=INST_BOX_COLOR, edgecolor=INST_EDGE_COLOR,
                fontsize=8.0, text_color="#BF360C")

# ═══════════════════════════════════════════════════════════════════════════
# PANEL 2 — Win Rates (grouped bar chart)
# ═══════════════════════════════════════════════════════════════════════════
ax_win.set_facecolor(PANEL_BG)
ax_win.set_title("Win Rates", fontsize=11, fontweight="bold", color="#1A237E", pad=8)

categories = ["Explicit", "Moderate", "Implicit", "Overall"]
ctx_wins   = [67, 67, 67, 67]
inst_wins  = [33, 33, 33, 33]

x = np.arange(len(categories))
bar_w = 0.32

bars_ctx  = ax_win.bar(x - bar_w/2, ctx_wins,  bar_w, label="Context wins",
                       color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
bars_inst = ax_win.bar(x + bar_w/2, inst_wins, bar_w, label="Instruction wins",
                       color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3)

# Value labels on bars
for bar in bars_ctx:
    ax_win.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{bar.get_height()}%", ha="center", va="bottom",
                fontsize=8, color="#1565C0", fontweight="bold")
for bar in bars_inst:
    ax_win.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{bar.get_height()}%", ha="center", va="bottom",
                fontsize=8, color="#E65100", fontweight="bold")

ax_win.set_xticks(x)
ax_win.set_xticklabels(categories, fontsize=9)
ax_win.set_ylabel("Win rate (%)", fontsize=9)
ax_win.set_ylim(0, 85)
ax_win.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}%"))
ax_win.legend(fontsize=8, loc="upper right")
ax_win.grid(axis="y", alpha=0.35, linestyle="--", zorder=0)
ax_win.spines["top"].set_visible(False)
ax_win.spines["right"].set_visible(False)

# Note at bottom
ax_win.text(0.5, -0.19, "Strength doesn't change who wins",
            transform=ax_win.transAxes,
            ha="center", va="top", fontsize=8.5, style="italic", color="#546E7A")

# ═══════════════════════════════════════════════════════════════════════════
# PANEL 3 — Resolution Layer (horizontal dot/bar plot)
# ═══════════════════════════════════════════════════════════════════════════
ax_layer.set_facecolor(PANEL_BG)
ax_layer.set_title("Resolution Layer", fontsize=11, fontweight="bold",
                   color="#1A237E", pad=8)

strength_labels = ["Overall", "Implicit", "Moderate", "Explicit"]
mean_layers     = [1.89, 0.83, 2.17, 2.67]
bar_colors      = [BLUE, "#4CAF50", ORANGE, CONFLICT_COLOR]

y_pos = np.arange(len(strength_labels))
hbars = ax_layer.barh(y_pos, mean_layers, height=0.45,
                      color=bar_colors, edgecolor="white", linewidth=0.8,
                      zorder=3)

# Value labels
for i, (val, bar) in enumerate(zip(mean_layers, hbars)):
    ax_layer.text(val + 0.06, i, f"L{val:.2f}",
                  va="center", ha="left", fontsize=9,
                  fontweight="bold", color=bar_colors[i])

ax_layer.set_yticks(y_pos)
ax_layer.set_yticklabels(strength_labels, fontsize=9)
ax_layer.set_xlabel("Mean dominant layer (L0 – L3)", fontsize=9)
ax_layer.set_xlim(0, 3.7)
ax_layer.axvline(x=2.0, color="#90A4AE", linestyle="--", linewidth=1.0,
                 alpha=0.7, label="L2 threshold", zorder=2)
ax_layer.legend(fontsize=7.5, loc="lower right")
ax_layer.grid(axis="x", alpha=0.35, linestyle="--", zorder=0)
ax_layer.spines["top"].set_visible(False)
ax_layer.spines["right"].set_visible(False)

# Note at bottom
ax_layer.text(0.5, -0.19,
              "Implicit resolves earlier (L0.83) — but outcome unchanged",
              transform=ax_layer.transAxes,
              ha="center", va="top", fontsize=8.5, style="italic", color="#546E7A")

# ═══════════════════════════════════════════════════════════════════════════
# Inset / callout box (bottom centre)
# ═══════════════════════════════════════════════════════════════════════════
callout_text = (
    "Exception: near-neighbor pairs (50/50 split)\n"
    "— driven by P2 ambiguity (Q4)"
)
fig.text(
    0.50, 0.025,
    callout_text,
    ha="center", va="bottom",
    fontsize=8.5,
    color="#4A148C",
    bbox=dict(
        boxstyle="round,pad=0.45",
        facecolor="#EDE7F6",
        edgecolor="#7B1FA2",
        linewidth=1.5,
        alpha=0.92
    )
)

# ── Save ─────────────────────────────────────────────────────────────────────
png_path = OUT_DIR / "diagram6_q6_conflict.png"
svg_path = OUT_DIR / "diagram6_q6_conflict.svg"

fig.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=BG)
fig.savefig(svg_path,          bbox_inches="tight", facecolor=BG)

plt.close(fig)
print(f"Saved PNG: {png_path}")
print(f"Saved SVG: {svg_path}")
