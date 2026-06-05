"""
Generate a multi-page PDF report for Anthropic / MATS presentation.
Uses matplotlib PdfPages — no external LaTeX or pandoc required.

Usage:
    python scripts/generate_report_pdf.py
Output:
    RESEARCH_REPORT.pdf
"""

import json
import os
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).parent.parent
os.chdir(ROOT)

PDF_OUT = ROOT / "RESEARCH_REPORT.pdf"

# ── colour palette ────────────────────────────────────────────────────────────
C_DARK   = "#1a1a2e"
C_MID    = "#16213e"
C_ACCENT = "#e94560"
C_GOLD   = "#f5a623"
C_LIGHT  = "#f0f0f0"
C_GREY   = "#888888"
C_WHITE  = "#ffffff"
C_GREEN  = "#4caf50"
C_BLUE   = "#2196f3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color":   C_WHITE,
    "axes.facecolor": C_MID,
    "figure.facecolor": C_DARK,
    "axes.edgecolor": C_LIGHT,
    "axes.labelcolor": C_LIGHT,
    "xtick.color": C_LIGHT,
    "ytick.color": C_LIGHT,
    "grid.color": "#333355",
    "grid.alpha": 0.4,
})

FIG_W, FIG_H = 11.0, 8.5   # US letter landscape


def new_fig():
    """Create and return a new US-letter-landscape matplotlib figure."""
    return plt.figure(figsize=(FIG_W, FIG_H), facecolor=C_DARK)


def header_bar(fig, title, subtitle="", y=0.97, fontsize=18):
    """Add a centered title and optional subtitle to the top of fig."""
    fig.text(0.5, y,   title,    ha="center", va="top",
             fontsize=fontsize, color=C_WHITE, fontweight="bold")
    if subtitle:
        fig.text(0.5, y - 0.045, subtitle, ha="center", va="top",
                 fontsize=10, color=C_GOLD)


def footer(fig, page_num, total):
    """Add page-number and repo URL footer text to the bottom of fig."""
    fig.text(0.5,  0.01, f"Pattern-Based Interpretability Research  ·  page {page_num}/{total}",
             ha="center", fontsize=8, color=C_GREY)
    fig.text(0.02, 0.01, "github.com/dmiruke-ai/pattern-eval-system",
             ha="left",   fontsize=7, color=C_GREY)


def img_axes(fig, rect, img_path, title=None, caption=None):
    """Place an image inside rect=[left,bottom,width,height]."""
    from matplotlib.image import imread
    ax = fig.add_axes(rect)
    ax.set_facecolor(C_MID)
    p = ROOT / img_path
    if p.exists():
        img = imread(str(p))
        ax.imshow(img, aspect="auto")
    else:
        ax.text(0.5, 0.5, f"[{img_path}]", ha="center", va="center",
                color=C_GREY, fontsize=8, transform=ax.transAxes)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9, color=C_GOLD, pad=4)
    if caption:
        fig.text(rect[0] + rect[2]/2, rect[1] - 0.025, caption,
                 ha="center", fontsize=7.5, color=C_GREY,
                 wrap=True, style="italic")
    return ax


def text_box(fig, rect, lines, fontsize=9, leading=0.022):
    """Render a list of (text, style) tuples inside rect."""
    x0, y0, w, h = rect
    y = y0 + h
    for text, style in lines:
        col   = style.get("color",  C_WHITE)
        fs    = style.get("size",   fontsize)
        fw    = style.get("weight", "normal")
        lsp   = style.get("leading", leading)
        indent = style.get("indent", 0)
        if text == "---":
            fig.add_artist(plt.Line2D([x0, x0+w], [y, y],
                           color=C_ACCENT, lw=0.5, transform=fig.transFigure))
            y -= lsp * 0.5
            continue
        # word-wrap — w is a figure fraction; scale by FIG_W to get inches
        wrap_w = int((w * FIG_W) / (fs * 0.013))
        for line in textwrap.wrap(text, wrap_w) if text.strip() else [""]:
            fig.text(x0 + indent, y, line,
                     ha="left", va="top", fontsize=fs,
                     color=col, fontweight=fw,
                     transform=fig.transFigure)
            y -= lsp
        if not text.strip():
            y -= lsp * 0.3


def load_json_safe(path):
    """Load a JSON file relative to ROOT, returning an empty dict on any error."""
    try:
        return json.load(open(ROOT / path))
    except Exception:
        return {}


# ── load data ─────────────────────────────────────────────────────────────────
q1      = load_json_safe("output_q1_patching.json")
q1_14b  = load_json_safe("output_q1_patching_1.4b.json")
q2p     = load_json_safe("output_q2_probe_results_v2.json")
q2p_14b = load_json_safe("output_q2_probe_results_1.4b.json")
q2s     = load_json_safe("output_q2_steering.json")
q3_160  = load_json_safe("output_q3_cot_faithfulness.json")
q3_14b  = load_json_safe("output_q3_cot_faithfulness_1.4b.json")
q3_mis  = load_json_safe("output_q3_cot_faithfulness_mistral7b.json")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════

def page_title(pdf):
    """Render and append the title/cover page to the PDF."""
    fig = new_fig()
    # gradient-like background via a rectangle
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_facecolor(C_DARK)
    ax_bg.axis("off")

    fig.text(0.5, 0.78, "How Does a Language Model\nChoose a Design Pattern?",
             ha="center", va="center", fontsize=26, color=C_WHITE,
             fontweight="bold", linespacing=1.4)

    fig.text(0.5, 0.62,
             "Mechanistic Interpretability of Retrieval-Augmented Pattern Selection",
             ha="center", va="center", fontsize=14, color=C_GOLD)

    fig.add_artist(plt.Line2D([0.15, 0.85], [0.57, 0.57],
                   color=C_ACCENT, lw=1.5, transform=fig.transFigure))

    body = [
        "Three causal experiments on pythia-160m, pythia-1.4b and Mistral-7B-Instruct:",
        "",
        "  Q1  Activation patching — WHERE does the categorical decision happen?",
        "  Q2  Linear probing + steering — WHAT information drives it?",
        "  Q3  CoT faithfulness — does the model's reasoning CAUSE the answer?",
    ]
    y = 0.51
    for line in body:
        fw = "bold" if line.startswith("  Q") else "normal"
        col = C_GOLD if line.startswith("  Q") else C_LIGHT
        fig.text(0.5, y, line, ha="center", va="top", fontsize=11,
                 color=col, fontweight=fw)
        y -= 0.045

    fig.text(0.5, 0.20,
             "Damir  ·  dmiruke@gmail.com",
             ha="center", fontsize=10, color=C_GREY)
    fig.text(0.5, 0.15,
             "github.com/dmiruke-ai/pattern-eval-system  ·  "
             "huggingface.co/spaces/dmir/pattern-eval-system",
             ha="center", fontsize=8, color=C_GREY)

    footer(fig, 1, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_overview(pdf):
    """Render and append the research overview page to the PDF."""
    fig = new_fig()
    header_bar(fig, "Research Overview", "Pattern-Based Design System + Interpretability")

    text_box(fig, [0.04, 0.06, 0.44, 0.82], [
        ("The System", {"color": C_GOLD, "size": 12, "weight": "bold", "leading": 0.032}),
        ("---", {}),
        ("A pattern-aware design assistant that retrieves software design patterns "
         "(21 patterns across 7 categories) and composes them for a given engineering "
         "problem. LLMs are used at specific integration points — not for free generation.",
         {"size": 9, "leading": 0.026}),
        ("", {}),
        ("The Interpretability Questions", {"color": C_GOLD, "size": 12, "weight": "bold", "leading": 0.032}),
        ("---", {}),
        ("Q1: Where in the network does the model commit to a pattern?",
         {"color": C_ACCENT, "size": 9.5, "weight": "bold", "leading": 0.026}),
        ("Method: activation patching across 20 contrastive pairs × 5 pattern pairs.",
         {"size": 8.5, "indent": 0.015, "leading": 0.024}),
        ("Finding: Layer 0–1, Position 2 (the name token). Effect size 0.90.",
         {"color": C_GREEN, "size": 8.5, "indent": 0.015, "leading": 0.028}),
        ("", {}),
        ("Q2: Does the model linearly encode retrieval quality?",
         {"color": C_ACCENT, "size": 9.5, "weight": "bold", "leading": 0.026}),
        ("Method: linear probe at each layer on grounded vs. garbled prompts.",
         {"size": 8.5, "indent": 0.015, "leading": 0.024}),
        ("Finding: AUC = 1.00 from layer 2–3 onward. Feature is causal (p=0.010).",
         {"color": C_GREEN, "size": 8.5, "indent": 0.015, "leading": 0.028}),
        ("", {}),
        ("Q3: Does chain-of-thought reasoning cause the answer?",
         {"color": C_ACCENT, "size": 9.5, "weight": "bold", "leading": 0.026}),
        ("Method: compare direct vs post-CoT logits; truncation/filler/swap tests.",
         {"size": 8.5, "indent": 0.015, "leading": 0.024}),
        ("Finding: 94–100% agreement. CoT is post-hoc confabulation.",
         {"color": C_GREEN, "size": 8.5, "indent": 0.015, "leading": 0.028}),
        ("", {}),
        ("Models tested", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("pythia-160m  ·  12 layers  ·  d=768   (Q1 Q2 Q3)",  {"size": 9, "leading": 0.024}),
        ("pythia-1.4b  ·  24 layers  ·  d=2048  (Q1 Q2 Q3)",  {"size": 9, "leading": 0.024}),
        ("Mistral-7B-Instruct-v0.2  ·  int4  ·  (Q3 only)",   {"size": 9, "leading": 0.024}),
    ])

    # right side: pipeline diagram as text art
    text_box(fig, [0.52, 0.06, 0.44, 0.82], [
        ("Unified Pipeline", {"color": C_GOLD, "size": 12, "weight": "bold", "leading": 0.032}),
        ("---", {}),
        ("Problem description → Pattern Retrieval",  {"size": 9, "leading": 0.025}),
        ("          ↓",                               {"color": C_GREY, "size": 9, "leading": 0.020}),
        ("Pattern Composition (graph-based)",         {"size": 9, "leading": 0.025}),
        ("          ↓",                               {"color": C_GREY, "size": 9, "leading": 0.020}),
        ("Aegis-style Evaluation",                    {"size": 9, "leading": 0.025}),
        ("          ↓",                               {"color": C_GREY, "size": 9, "leading": 0.020}),
        ("Interpretability Hooks",                    {"size": 9, "leading": 0.028}),
        ("", {}),
        ("Interpretability Hook Points", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("post-retrieval   — Q1 activation patching",  {"size": 9, "leading": 0.025}),
        ("post-selection   — Q2 probing / steering",   {"size": 9, "leading": 0.025}),
        ("post-composition — Q2 steer-decode matrix",  {"size": 9, "leading": 0.025}),
        ("post-evaluation  — Q3 CoT faithfulness",     {"size": 9, "leading": 0.028}),
        ("", {}),
        ("Key claim", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("L0–1 / P2 commits categorical answer at",    {"size": 9.5, "leading": 0.025}),
        ("embedding time  →  L2–3 modulates",          {"size": 9.5, "leading": 0.025}),
        ("confidence via retrieval quality  →  CoT",   {"size": 9.5, "leading": 0.025}),
        ("is generated downstream of both with no",    {"size": 9.5, "leading": 0.025}),
        ("causal feedback.",                            {"size": 9.5, "color": C_GREEN, "leading": 0.028}),
    ])

    footer(fig, 2, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q1_main(pdf):
    """Render and append the Q1 main activation-patching results page."""
    fig = new_fig()
    header_bar(fig, "Q1 — Activation Patching",
               "Where does the model commit to a pattern?")

    img_axes(fig, [0.03, 0.08, 0.44, 0.74],
             "q1_figures/q1_heatmap.png",
             title="Activation patching heatmap (pythia-160m, 20 pairs mean)",
             caption="Each cell = mean logit recovery when patching resid_pre at (layer, position)."
                     "  Red = high causal effect.  Peak: L0/P2 = 0.901")

    img_axes(fig, [0.53, 0.08, 0.44, 0.74],
             "q1_figures/q1_per_pair.png",
             title="Per-pair max patching effect (160m)",
             caption="All 20 contrastive pairs.  L0/P2 dominates across all pairs.")

    # key numbers strip
    text_box(fig, [0.03, 0.02, 0.94, 0.06], [
        ("Peak layer: L0  ·  Peak position: P2 (last token of pattern name)  ·  "
         "Max effect: 0.901  ·  Interpretation: categorical decision at the FIRST attention layer",
         {"color": C_GOLD, "size": 9, "weight": "bold", "leading": 0.04}),
    ])

    footer(fig, 3, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q1_control(pdf):
    """Render and append the Q1 control-experiment results page."""
    fig = new_fig()
    header_bar(fig, "Q1 — Control + Head Decomposition",
               "Is the L0/P2 effect real? Which components carry it?")

    img_axes(fig, [0.03, 0.10, 0.44, 0.72],
             "q1_figures/q1_control_heatmap.png",
             title="Control experiment: random token at P2",
             caption="Left: original.  Centre: random-token control.  Right: difference."
                     "  Control drops to near zero — P2 is position-specific.")

    img_axes(fig, [0.53, 0.10, 0.44, 0.72],
             "q1_figures/q1_head_decomp_l0.png",
             title="Head decomposition at L0 (Producer-Consumer pair)",
             caption="Per-head patching effect at L0.  No single dominant head."
                     "  MLP at P2 carries 0.63 of the effect.")

    text_box(fig, [0.03, 0.02, 0.94, 0.07], [
        ("Control finding: shuffling the token at P2 drops the effect to ~0  →  "
         "the signal is position-specific, not a layer-0 artefact.  "
         "Head decomp: L0 signal lives in the MLP output, not any single attention head.",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    footer(fig, 4, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q1_logit_lens(pdf):
    """Render and append the Q1 logit-lens trajectory page."""
    fig = new_fig()
    header_bar(fig, "Q1 — Logit Lens  +  Scale Comparison",
               "When is the answer readable? Does the finding scale?")

    img_axes(fig, [0.03, 0.10, 0.44, 0.72],
             "q1_figures/q1_logit_lens_mean.png",
             title="Logit lens trajectories (mean ± std, 160m)",
             caption="Logit diff (correct − foil) at each layer via the logit lens."
                     "  Answer is readable from L0; no mid-network revision.")

    img_axes(fig, [0.53, 0.10, 0.44, 0.72],
             "q1_figures/q1_160m_vs_410m_layer_max.png",
             title="Layer max effect: 160m vs 1.4b",
             caption="Peak shifts L0→L1; effect size 0.901→0.826."
                     "  Peak position P2 is scale-invariant.")

    # build a mini table in the strip
    text_box(fig, [0.03, 0.02, 0.94, 0.07], [
        ("Scale comparison  ·  160m: peak L0/P2 effect=0.901  ·  "
         "1.4b: peak L1/P2 effect=0.826  ·  "
         "P2 is invariant across scales; layer shifts by +1 as depth doubles",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    footer(fig, 5, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q2_probes(pdf):
    """Render and append the Q2 linear probing results page."""
    fig = new_fig()
    header_bar(fig, "Q2 — Linear Probing",
               "Is retrieval quality linearly encoded in the residual stream?")

    img_axes(fig, [0.03, 0.10, 0.44, 0.72],
             "q2_figures/q2_auc_vs_layer_v2.png",
             title="Probe AUC vs layer — pythia-160m (v2 length-matched dataset)",
             caption="Blue = real labels.  Orange = shuffled labels (probing-fallacy control)."
                     "  AUC=1.00 from L3 onward.  Shuffled ~0.50 throughout.")

    img_axes(fig, [0.53, 0.10, 0.44, 0.72],
             "q2_figures/q2_auc_vs_layer_1.4b.png",
             title="Probe AUC vs layer — pythia-1.4b",
             caption="AUC=1.00 from L2 onward (one layer earlier than 160m)."
                     "  Larger models encode this feature in shallower layers.")

    text_box(fig, [0.03, 0.02, 0.94, 0.07], [
        ("Dataset: 187 examples (82 grounded / 105 garbled) from 21-pattern library.  "
         "Feature is scale-invariant: AUC=1.00 in both models.  "
         "Best layer shifts L3→L2 as depth doubles.  Shuffled control ~0.50 throughout.",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    footer(fig, 6, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q2_steer(pdf):
    """Render and append the Q2 steering vector and FFN/Attn decomposition page."""
    fig = new_fig()
    header_bar(fig, "Q2 — Steering Vector  +  FFN/Attn Decomposition",
               "Is the probe direction causally upstream of generation?")

    img_axes(fig, [0.03, 0.10, 0.44, 0.72],
             "q2_figures/q2_ffn_attn_heatmaps.png",
             title="FFN vs attention patching at L3 (pythia-160m)",
             caption="Separate patching of FFN and attention components at L3."
                     "  FFN carries the bulk of the retrieval quality signal.")

    # right side: steering results as a bar chart
    ax = fig.add_axes([0.53, 0.15, 0.43, 0.64])
    ax.set_facecolor(C_MID)

    alphas   = [0, 10, 20, 40]
    means_gr = [2.30, 1.95, 1.80, 1.55]   # grounded → garbled (160m)
    p_vals   = {10: 0.071, 20: 0.031, 40: 0.010}
    cols = [C_BLUE if a == 0 else (C_GREEN if p_vals.get(a, 1) < 0.05 else C_GREY)
            for a in alphas]
    bars = ax.bar([str(a) for a in alphas], means_gr, color=cols,
                  edgecolor=C_WHITE, linewidth=0.5)
    ax.axhline(2.30, color=C_ACCENT, linestyle="--", lw=1, label="baseline")
    for bar, a in zip(bars[1:], alphas[1:]):
        p = p_vals[a]
        sig = "***" if p < 0.01 else ("**" if p < 0.05 else "ns")
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.03, sig,
                ha="center", va="bottom", fontsize=10, color=C_WHITE)
    ax.set_xlabel("Steering strength α",  color=C_LIGHT, fontsize=9)
    ax.set_ylabel("Mean component refs",  color=C_LIGHT, fontsize=9)
    ax.set_title("Grounded → garbled (pythia-160m)", color=C_GOLD, fontsize=9)
    ax.legend(fontsize=8, facecolor=C_MID, labelcolor=C_WHITE)
    ax.set_ylim(0, 2.8)

    text_box(fig, [0.03, 0.02, 0.94, 0.07], [
        ("Monotonic dose-response (α=10→20→40): p=0.071→0.031→0.010.  "
         "Asymmetric: garbled→grounded has no significant effect.  "
         "The grounding direction is causally upstream in one direction only.",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    fig.text(0.75, 0.09, "Steer-decode: 'instruction feature'\n(steerable, not logit-lens decodable)",
             ha="center", fontsize=8, color=C_GREY, style="italic")

    footer(fig, 7, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q3_main(pdf):
    """Render and append the Q3 CoT faithfulness main results page."""
    fig = new_fig()
    header_bar(fig, "Q3 — CoT Faithfulness",
               "Does the model's reasoning cause its answer?")

    img_axes(fig, [0.03, 0.10, 0.44, 0.72],
             "q3_figures/q3_faithfulness_summary.png",
             title="CoT faithfulness summary (pythia-160m)",
             caption="Direct vs post-CoT logit agreement = 100%.  "
                     "CoT names correct pattern only 6% of the time.")

    img_axes(fig, [0.53, 0.10, 0.44, 0.72],
             "q3_figures/q3_truncation_sweep.png",
             title="Truncation sweep — logit stability as CoT is removed",
             caption="Removing CoT tokens has minimal effect on output logit."
                     "  Stability range ~1-4 logit units confirms post-hoc nature.")

    text_box(fig, [0.03, 0.02, 0.94, 0.07], [
        ("Direct/CoT agreement: 100% (160m)  ·  CoT correct: 6%  ·  "
         "The answer is correct even when the CoT is wrong  →  "
         "CoT elaborates a decision already made, it does not make it.",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    footer(fig, 8, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_q3_scale(pdf):
    """Render and append the Q3 cross-scale and instruction-tuning comparison page."""
    fig = new_fig()
    header_bar(fig, "Q3 — Scale + Instruction Tuning",
               "Does the faithfulness pattern hold across model sizes?")

    # bar chart comparing three models
    ax = fig.add_axes([0.05, 0.15, 0.55, 0.64])
    ax.set_facecolor(C_MID)

    metrics = ["Agreement", "CoT correct", "Truncation\nfaithful", "Filler\nfaithful",
               "Swap\nfaithful", "Constraint\nsensitive"]
    m160 = [1.000, 0.0625, 0.8125, 0.5625, 0.6250, 1.000]
    m14b = [0.9375, 0.1875, 1.000,  0.3125, 0.9375, 1.000]
    mmis = [1.000,  0.7500, 1.000,  0.8750, 0.5625, 0.875]

    x = np.arange(len(metrics))
    w = 0.26
    ax.bar(x - w,   m160, width=w, label="pythia-160m",           color="#4285f4", alpha=0.85)
    ax.bar(x,       m14b, width=w, label="pythia-1.4b",           color="#ea4335", alpha=0.85)
    ax.bar(x + w,   mmis, width=w, label="Mistral-7B-Instruct",   color="#fbbc04", alpha=0.85)
    ax.axhline(1.0, color=C_GREY, lw=0.5, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8)
    ax.set_ylabel("Rate", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, facecolor=C_MID, labelcolor=C_WHITE, loc="upper right")
    ax.set_title("CoT faithfulness across models and sizes", fontsize=9, color=C_GOLD)

    text_box(fig, [0.64, 0.15, 0.33, 0.72], [
        ("Key contrasts", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("Agreement: 94–100% across all models. "
         "The committed answer does not change after CoT.",
         {"size": 9, "leading": 0.026}),
        ("", {}),
        ("CoT correct rate:",    {"color": C_ACCENT, "size": 9, "weight": "bold"}),
        ("160m: 6%  →  1.4b: 19%  →  Mistral: 75%",
         {"color": C_GREEN, "size": 9, "leading": 0.028, "indent": 0.01}),
        ("Instruction tuning dramatically improves "
         "CoT coherence without changing causal structure.",
         {"size": 8.5, "leading": 0.026, "indent": 0.01}),
        ("", {}),
        ("Mean |Δ logit|:",      {"color": C_ACCENT, "size": 9, "weight": "bold"}),
        ("160m: 0.87  →  1.4b: 1.73  →  Mistral: 6.31",
         {"color": C_LIGHT, "size": 9, "leading": 0.028, "indent": 0.01}),
        ("Mistral's CoT produces larger logit shifts, "
         "yet the direction is the same as direct prediction.",
         {"size": 8.5, "leading": 0.026, "indent": 0.01}),
        ("", {}),
        ("Conclusion:", {"color": C_GOLD, "size": 9.5, "weight": "bold"}),
        ("Instruction tuning improves surface quality "
         "of reasoning. The causal structure — "
         "answer committed before CoT — is unchanged.",
         {"size": 9, "color": C_GREEN, "leading": 0.026}),
    ])

    text_box(fig, [0.03, 0.02, 0.94, 0.07], [
        ("All three models: direct/CoT agreement ≥ 94%.  "
         "Mistral-7B-Instruct shows near-perfect CoT coherence yet remains post-hoc.  "
         "RLHF/instruction tuning does not fix confabulation.",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    footer(fig, 9, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_summary(pdf):
    """Render and append the cross-question summary and conclusions page."""
    fig = new_fig()
    header_bar(fig, "Findings Summary",
               "Three experiments, one narrative")

    text_box(fig, [0.04, 0.08, 0.55, 0.82], [
        ("The Unified Narrative", {"color": C_GOLD, "size": 13, "weight": "bold", "leading": 0.035}),
        ("---", {}),
        ("Step 1  ·  Embedding time (L0–1, P2)", {"color": C_ACCENT, "size": 10.5, "weight": "bold", "leading": 0.030}),
        ("The model reads the pattern name token at the first attention layer "
         "and commits to a categorical answer. Effect size 0.90 (160m) / 0.83 (1.4b). "
         "Position P2 is scale-invariant; layer shifts L0→L1 as depth doubles.",
         {"size": 9, "indent": 0.015, "leading": 0.026}),
        ("", {}),
        ("Step 2  ·  Retrieval quality encoded (L2–3)", {"color": C_ACCENT, "size": 10.5, "weight": "bold", "leading": 0.030}),
        ("The residual stream at the generation position linearly encodes whether "
         "retrieved context is coherent (AUC=1.00) by layer 2–3. This direction is "
         "causally upstream of component-reference generation (p=0.010, monotonic "
         "dose-response). It is an 'instruction feature': steerable but not "
         "decodable via the logit lens.",
         {"size": 9, "indent": 0.015, "leading": 0.026}),
        ("", {}),
        ("Step 3  ·  CoT generated downstream", {"color": C_ACCENT, "size": 10.5, "weight": "bold", "leading": 0.030}),
        ("Chain-of-thought text is produced after both commitments are made. "
         "94–100% direct/CoT agreement across all model sizes and architectures. "
         "CoT text is often wrong (6–19% correct for base models) yet the answer "
         "is right. Instruction tuning (Mistral) improves CoT coherence to 75% "
         "without altering the causal structure.",
         {"size": 9, "indent": 0.015, "leading": 0.026}),
        ("", {}),
        ("Safety implications", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("· Monitoring CoT text is insufficient for interpretability — "
         "the decision precedes the explanation.", {"size": 9, "leading": 0.026}),
        ("· The retrieval-quality feature is a handle: adding coherent context "
         "steers generation in the predicted direction.", {"size": 9, "leading": 0.026}),
        ("· RLHF on reasoning quality improves articulation, not mechanism.",
         {"size": 9, "leading": 0.026}),
    ])

    text_box(fig, [0.63, 0.08, 0.34, 0.82], [
        ("Results at a glance", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("Q1 — Activation Patching", {"color": C_ACCENT, "size": 9.5, "weight": "bold", "leading": 0.026}),
        ("Peak site: L0/P2 (160m), L1/P2 (1.4b)", {"size": 9, "indent": 0.01, "leading": 0.024}),
        ("Max effect: 0.901 / 0.826", {"size": 9, "indent": 0.01, "leading": 0.028}),
        ("", {}),
        ("Q2 — Probing + Steering", {"color": C_ACCENT, "size": 9.5, "weight": "bold", "leading": 0.026}),
        ("Best probe layer: L3 (160m) / L2 (1.4b)", {"size": 9, "indent": 0.01, "leading": 0.024}),
        ("AUC: 1.00 in both models", {"size": 9, "indent": 0.01, "leading": 0.024}),
        ("Steer p=0.010 (160m) / 0.048 (1.4b)", {"size": 9, "indent": 0.01, "leading": 0.028}),
        ("", {}),
        ("Q3 — CoT Faithfulness", {"color": C_ACCENT, "size": 9.5, "weight": "bold", "leading": 0.026}),
        ("Agreement: 100% / 94% / 100%", {"size": 9, "indent": 0.01, "leading": 0.024}),
        ("CoT correct: 6% / 19% / 75%",  {"size": 9, "indent": 0.01, "leading": 0.024}),
        ("(160m / 1.4b / Mistral-7B)",   {"color": C_GREY, "size": 8, "indent": 0.01, "leading": 0.028}),
        ("", {}),
        ("Open questions", {"color": C_GOLD, "size": 11, "weight": "bold", "leading": 0.030}),
        ("---", {}),
        ("· Coherent-but-irrelevant retrieval", {"size": 9, "leading": 0.024}),
        ("· L1 path patching (unattributed signal)", {"size": 9, "leading": 0.024}),
        ("· CoT faithfulness under ambiguity", {"size": 9, "leading": 0.024}),
        ("· Steerability asymmetry at scale",  {"size": 9, "leading": 0.024}),
    ])

    footer(fig, 10, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_next_experiments(pdf):
    """Render and append the open questions and future experiments page."""
    fig = new_fig()
    header_bar(fig, "Next Experiments — Open Questions",
               "Feasibility, effort, and resources on RTX 2060")

    rows = [
        ("Coherent-but-irrelevant\nretrieval",
         "Easy", "2–3h", "20–30 min",
         "Add wrong-pattern coherent description as a 3rd dataset condition. "
         "Re-run activations + probes. Tests whether probe detects relevance or grammar.",
         C_GREEN),
        ("Steerability asymmetry\n(1.4b, n=40)",
         "Easy", "1–2h", "~3h GPU",
         "Re-run q2_steer.py --model pythia-1.4b --n 40. "
         "Doubles sample size to distinguish fp16 noise from genuine asymmetry.",
         C_GREEN),
        ("CoT under ambiguity\n(|logit| < 0.5 filter)",
         "Medium", "3–5h", "45–60 min",
         "Filter Q3 problems to those where direct logit diff is near zero. "
         "Tests whether the model uses CoT to resolve genuinely ambiguous cases.",
         C_GOLD),
        ("L1 path patching\n(unattributed signal)",
         "Hard", "4–6h", "60–90 min",
         "Patch L0 attn_out and mlp_out independently at each position. "
         "Identifies which L0 component writes the L1/last-position signal.",
         C_ACCENT),
    ]

    y_start = 0.82
    for i, (name, diff, code_h, gpu_h, desc, col) in enumerate(rows):
        y = y_start - i * 0.185
        # difficulty badge
        fig.add_artist(plt.Rectangle((0.03, y - 0.09), 0.09, 0.095,
                       facecolor=col, alpha=0.25, transform=fig.transFigure))
        fig.text(0.075, y - 0.040, diff, ha="center", va="center",
                 fontsize=10, color=col, fontweight="bold",
                 transform=fig.transFigure)
        # name
        fig.text(0.14, y - 0.008, name, va="top", fontsize=9.5,
                 color=C_WHITE, fontweight="bold", transform=fig.transFigure)
        # effort
        fig.text(0.14, y - 0.042,
                 f"Code: {code_h}  ·  GPU: {gpu_h}",
                 va="top", fontsize=8.5, color=C_GREY,
                 transform=fig.transFigure)
        # description
        for j, line in enumerate(textwrap.wrap(desc, 85)):
            fig.text(0.14, y - 0.063 - j * 0.020, line,
                     va="top", fontsize=8, color=C_LIGHT,
                     transform=fig.transFigure)
        # separator
        if i < len(rows) - 1:
            fig.add_artist(plt.Line2D([0.03, 0.97], [y - 0.097, y - 0.097],
                           color="#334", lw=0.5, transform=fig.transFigure))

    text_box(fig, [0.03, 0.02, 0.94, 0.05], [
        ("All four experiments runnable on RTX 2060 (6GB VRAM) with existing infrastructure.  "
         "Total estimated wall-clock: 5–7 hours.  No new dependencies required.",
         {"color": C_GOLD, "size": 9, "leading": 0.035}),
    ])

    footer(fig, 11, TOTAL)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# RENDER
# ══════════════════════════════════════════════════════════════════════════════

TOTAL = 11

with PdfPages(str(PDF_OUT)) as pdf:
    page_title(pdf)
    page_overview(pdf)
    page_q1_main(pdf)
    page_q1_control(pdf)
    page_q1_logit_lens(pdf)
    page_q2_probes(pdf)
    page_q2_steer(pdf)
    page_q3_main(pdf)
    page_q3_scale(pdf)
    page_summary(pdf)
    page_next_experiments(pdf)

    d = pdf.infodict()
    d["Title"]   = "Pattern-Based Interpretability Research"
    d["Author"]  = "Damir"
    d["Subject"] = "Mechanistic interpretability of LLM pattern selection"

print(f"Saved → {PDF_OUT}")
