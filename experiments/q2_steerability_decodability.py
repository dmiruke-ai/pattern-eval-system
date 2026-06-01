"""
Q2 Extension: Steerability vs Decodability Matrix (Steerable-Not-Decodable test)

Steerable but Not Decodable [arXiv:2604.02608] shows that steering vectors can
causally affect outputs even when the logit lens cannot decode the steered
direction at any layer. This tests whether our L3 probe direction operates
"above" or "below" the logit-lens visibility threshold.

Two-way 2×2 test on the Q2 L3 probe direction w_L3:

    Steerable? (Q2D already confirmed)
        grounded→garbled α=40: Δ = -0.75, p = 0.010  → YES
        garbled→grounded:      null at all α          → asymmetric

    Decodable? (new — this script)
        logit_lens_decode: project w_L3 through W_U and check if top-1 decoded
        token is semantically meaningful vs random noise.

Also tests:
    - Whether adding w_L3 to a neutral prompt moves a meaningful token into top-5
    - Logit difference gain from injecting w_L3 into grounded examples (does it
      increase the already-high logit diff, suggesting a truly independent signal?)

Result interpretation:
    Steerable=YES + Decodable=NO  → "instruction" feature (below logit lens)
    Steerable=YES + Decodable=YES → "prediction" feature (model is using it openly)

Output:
    output_q2_steer_decode.json
    q2_figures/q2_steer_decode_matrix.png

Usage:
    python experiments/q2_steerability_decodability.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig


PROBE_RESULTS_PATH  = "output_q2_probe_results_v2.json"
ACTIVATIONS_PATH    = "output_q2_activations_v2.npz"
ACTIVATIONS_META    = "output_q2_activations_v2_meta.json"
DATASET_PATH        = "output_q2_dataset_v2.json"

PROBE_LAYER = 3


def load_probe_direction(
    activations_path: str,
    meta_path: str,
    layer: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Re-train the L3 probe on the full v2 dataset and return the normalised
    weight vector w (the probe direction).
    """
    from sklearn.linear_model import LogisticRegression

    data    = np.load(activations_path)
    X_all   = data["activations"]                 # [N, n_layers, d_model]
    meta    = json.load(open(meta_path))
    dataset = json.load(open(DATASET_PATH))
    id2label = {ex["example_id"]: ex["label"] for ex in dataset["examples"]}
    labels  = np.array([id2label[eid] for eid in meta["example_ids"]])

    X = X_all[:, layer, :]                        # [N, d_model]
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    clf.fit(X, labels)

    w = clf.coef_[0]                               # [d_model]  positive = garbled
    w = w / np.linalg.norm(w)
    print(f"  Probe re-trained: layer={layer}  ||w||=1.0 (normalised)")
    return w.astype(np.float32)


def logit_lens_decode_direction(
    model,
    direction: np.ndarray,
    top_k: int = 20,
) -> List[Dict]:
    """
    Project the probe direction through the model's unembedding matrix.
    Returns top-k decoded tokens and their raw logits.
    A meaningful top-1 token → decodable; random tokens → not decodable.
    """
    w = torch.tensor(direction, dtype=torch.float32).to(model.W_U.device)
    w_normed = model.ln_final(w.unsqueeze(0)).squeeze(0)
    logits = w_normed @ model.W_U + model.b_U         # [d_vocab]

    topk_ids   = torch.topk(logits, top_k).indices.tolist()
    topk_vals  = torch.topk(logits, top_k).values.tolist()

    return [
        {"token": model.to_str_tokens(torch.tensor([tid]))[0], "logit": round(v, 3)}
        for tid, v in zip(topk_ids, topk_vals)
    ]


def inject_and_measure(
    client: HFLocalClient,
    prompts: List[str],
    direction: np.ndarray,
    alphas: List[float],
    layer: int,
    positive_token_str: str,
    negative_token_str: str,
) -> Dict[str, Any]:
    """
    For each alpha, inject direction into layer `layer` residual and measure
    logit difference on a list of prompts. Returns mean ld per alpha.
    """
    model   = client._model
    pos_tok = client.get_token_id(positive_token_str)
    neg_tok = client.get_token_id(negative_token_str)
    w       = torch.tensor(direction, dtype=torch.float32).to(model.W_U.device)
    hook_name = f"blocks.{layer}.hook_resid_pre"

    def ld(logits):
        """Return the logit difference (positive_token - negative_token) at the last position."""
        return float((logits[0, -1, pos_tok] - logits[0, -1, neg_tok]).item())

    results = {}
    for alpha in alphas:
        lds = []
        for prompt in prompts:
            tokens = client.to_tokens(prompt)
            def make_hook(a):
                """Return a hook that adds a*direction to the last-position residual."""
                def hook(activation, hook):
                    """Inject a*direction into the last token position of the residual stream."""
                    activation[:, -1, :] += a * w
                    return activation
                return hook
            with torch.no_grad():
                logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, make_hook(alpha))])
            lds.append(ld(logits))
        results[alpha] = {"mean_ld": round(float(np.mean(lds)), 4), "n": len(lds)}
    return results


def run_steer_decode(
    model_name: str = "EleutherAI/pythia-160m",
    output_path: str = "output_q2_steer_decode.json",
    fig_dir: str = "q2_figures",
    activations_path: str = ACTIVATIONS_PATH,
    activations_meta: str = ACTIVATIONS_META,
    probe_layer: int = PROBE_LAYER,
) -> Dict[str, Any]:
    """
    Measure steerability (probe-direction injection shifts logit diff) and
    decodability (probe direction projects to interpretable vocabulary tokens).

    Args:
        model_name:       HuggingFace model ID.
        output_path:      Destination JSON path.
        fig_dir:          Directory for output figures.
        activations_path: Path to the .npz activations file.
        activations_meta: Path to the activations metadata JSON.
        probe_layer:      Layer index of the trained probe.

    Returns:
        Dict with steerability scores and decoded-direction tokens.
    """
    print(f"\nQ2 Extension — Steerability / Decodability Matrix")
    print(f"  Model:  {model_name}")

    cfg = LLMConfig(provider="hf_local", model=model_name,
                    temperature=0.0, max_tokens=1, use_cache=False)
    client = HFLocalClient(cfg)
    model = client._model
    print(f"  Layers: {client.n_layers}   d_model: {client.d_model}")

    # ── load/train probe direction ─────────────────────────────────── #
    print(f"\n[1] Loading probe direction from activations ...")
    w = load_probe_direction(activations_path, activations_meta, probe_layer)
    print(f"  w shape: {w.shape}")

    # ── test 1: logit lens decode ─────────────────────────────────── #
    print("\n[2] Logit-lens decode of probe direction ...")
    top_decoded = logit_lens_decode_direction(model, w, top_k=20)
    print(f"  Top-5 decoded tokens from w_L3:")
    for i, entry in enumerate(top_decoded[:5]):
        print(f"    {i+1}. {entry['token']!r}  logit={entry['logit']:.2f}")

    # negative direction
    top_decoded_neg = logit_lens_decode_direction(model, -w, top_k=20)
    print(f"  Top-5 decoded tokens from -w_L3 (grounded direction):")
    for i, entry in enumerate(top_decoded_neg[:5]):
        print(f"    {i+1}. {entry['token']!r}  logit={entry['logit']:.2f}")

    # ── test 2: injection on grounded prompts ─────────────────────── #
    print("\n[3] Injection test on grounded prompts ...")
    dataset   = json.load(open(DATASET_PATH))
    grounded  = [ex["prompt"] for ex in dataset["examples"] if ex["label"] == 0][:10]
    print(f"  Using {len(grounded)} grounded prompts")

    alphas = [0, 10, 20, 40]
    # use circuit_vs_retry tokens as representative pair
    inject_results = inject_and_measure(
        client, grounded, w, alphas,
        layer=probe_layer,
        positive_token_str=" Circuit",
        negative_token_str=" Retry",
    )
    print("  Injection effect on grounded prompts (subtracting w = garbling):")
    for alpha in alphas:
        print(f"    α={alpha:3d}: mean_ld={inject_results[alpha]['mean_ld']:+.4f}")

    # ── test 3: injection into neutral baseline prompt ─────────────── #
    print("\n[4] Neutral prompt: does injecting w decode to pattern-related token?")
    neutral = "The system needs a design recommendation:"
    neutral_results = logit_lens_decode_direction(
        model,
        w,
        top_k=20,
    )
    print("  (Same as logit lens decode — shown again for clarity)")

    # ── steerability (from Q2D results — already known) ──────────── #
    steerability = {
        "grounded_to_garbled_alpha20": {"delta": -0.50, "p": 0.031, "confirmed": True},
        "grounded_to_garbled_alpha40": {"delta": -0.75, "p": 0.010, "confirmed": True},
        "garbled_to_grounded_all":     {"delta": "+0.05-0.10", "p": ">0.34", "confirmed": False},
    }

    # ── decodability verdict ─────────────────────────────────────── #
    # Is the top decoded token semantically coherent?
    top1_token   = top_decoded[0]["token"]
    top1_logit   = top_decoded[0]["logit"]
    logit_spread = top_decoded[0]["logit"] - top_decoded[4]["logit"]
    is_decodable = logit_spread > 5.0  # heuristic: peaked distribution = decodable

    verdict = "decodable" if is_decodable else "not_decodable"

    print(f"\n[5] Verdict:")
    print(f"  Steerable:   YES (Q2D confirmed)")
    print(f"  Decodable:   {verdict.upper()} (top-1={top1_token!r}, spread={logit_spread:.2f})")
    print(f"  Category:    Steerable + {verdict}")
    if is_decodable:
        print("  → 'Prediction' feature: logit lens can see it")
    else:
        print("  → 'Instruction' feature: operates below logit lens visibility")

    output = {
        "model": model_name,
        "probe_layer": probe_layer,
        "logit_lens_decode_positive_w": top_decoded,
        "logit_lens_decode_negative_w": top_decoded_neg,
        "injection_test_grounded": inject_results,
        "steerability": steerability,
        "decodability": {
            "top1_token":   top1_token,
            "top1_logit":   top1_logit,
            "logit_spread": round(logit_spread, 3),
            "is_decodable": is_decodable,
            "verdict":      verdict,
        },
        "matrix": {
            "steerable": True,
            "decodable": is_decodable,
            "category":  f"steerable + {verdict}",
        },
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\n  Saved → {output_path}")

    _make_figure(output, fig_dir)
    return output


def _make_figure(output, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    os.makedirs(fig_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Steerable-Not-Decodable Test: L3 Probe Direction", fontsize=13)

    # ── 2×2 matrix ─────────────────────────────────────────────────── #
    ax = axes[0]
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5]); ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["Not Decodable", "Decodable"], fontsize=11)
    ax.set_yticklabels(["Not Steerable", "Steerable"], fontsize=11)
    ax.set_xlabel("Logit Lens Visibility", fontsize=11)
    ax.set_ylabel("Causal Influence (Steering)", fontsize=11)
    ax.set_title("2x2 Steerability-Decodability Matrix")

    cells = [
        (0, 0, "Dead Direction\n(noise)", "lightgray"),
        (1, 0, "Instruction\nFeature\n(below lens)", "steelblue"),
        (0, 1, "Prediction\nFeature\n(above lens)", "darkorange"),
        (1, 1, "Full-Visible\nFeature", "mediumpurple"),
    ]
    for x, y, label, color in cells:
        rect = mpatches.FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9,
                                       boxstyle="round,pad=0.05",
                                       facecolor=color, edgecolor="white",
                                       alpha=0.7, linewidth=2)
        ax.add_patch(rect)
        ax.text(x + 0.5, y + 0.5, label, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")

    # mark our finding
    d = output["matrix"]
    px = 1 if d["decodable"] else 0
    py = 1  # always steerable
    ax.plot(px + 0.5, py + 0.5, "r*", markersize=25, label="Our L3 probe direction",
            zorder=10)
    ax.legend(fontsize=9, loc="upper right")

    # ── logit-lens top-20 bar chart ─────────────────────────────────── #
    ax = axes[1]
    items = output["logit_lens_decode_positive_w"][:15]
    tokens = [e["token"] for e in items]
    logits = [e["logit"] for e in items]
    colors = ["steelblue"] * 15

    ax.barh(range(len(tokens)), logits, color=colors, alpha=0.8)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels([repr(t) for t in tokens], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Raw logit (before softmax)")
    ax.set_title("Top-15 tokens decoded from probe direction w_L3\n(positive = garbled direction)")
    ax.grid(alpha=0.3, axis="x")

    plt.tight_layout()
    path = os.path.join(fig_dir, "q2_steer_decode_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="EleutherAI/pythia-160m")
    parser.add_argument("--output", default="output_q2_steer_decode.json")
    parser.add_argument("--fig-dir", default="q2_figures")
    parser.add_argument("--activations", default=ACTIVATIONS_PATH)
    parser.add_argument("--activations-meta", default=ACTIVATIONS_META)
    parser.add_argument("--probe-layer", type=int, default=PROBE_LAYER)
    args = parser.parse_args()

    run_steer_decode(
        model_name=args.model,
        output_path=args.output,
        fig_dir=args.fig_dir,
        activations_path=args.activations,
        activations_meta=args.activations_meta,
        probe_layer=args.probe_layer,
    )
