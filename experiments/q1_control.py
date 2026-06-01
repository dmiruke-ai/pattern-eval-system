"""
Q1 Control Experiment — token-content specificity of the L0/P2 finding.

The original Q1 result was: patching the clean residual stream at (L=0, P=2)
into the corrupted forward pass recovers ~90% of the clean-vs-corrupted logit
difference. P=2 is the first token of the pattern name (e.g. " Circuit").

Two competing interpretations:

  (A) Content-specific:  the pattern-name embedding carries enough information
                          to drive the correct continuation. Patching the
                          *pattern-name* embedding recovers the answer.

  (B) Position-specific:  position 2 is a privileged slot in the architecture;
                          patching *any* embedding there is what does the work.

This control discriminates between them. For each pair we replace the clean
prompt's position-2 token with a random unrelated single-token word
(e.g. " banana"), capture the activations from this perturbed prompt, and
patch them into the corrupted forward pass. We normalize using the ORIGINAL
clean and corrupted logit differences (so the metric is on the same scale
as the original experiment).

  (A) → control effect at L0/P2 drops sharply (≤0.20).
  (B) → control effect stays high (>0.5). Result would be falsified.

Usage:
    python experiments/q1_control.py
    python experiments/q1_control.py --pairs 4

Saves: output_q1_control.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.hf_local_client import HFLocalClient
from llm.base_client import LLMConfig
from experiments.q1_activation_patching import PATTERN_PAIRS, build_prompt


# One unrelated, content-neutral, single-token replacement per pair.
# Verified at runtime — if any of these tokenize to >1 token on the
# active tokenizer, the script aborts with a clear message.
CONTROL_TOKENS: Dict[str, str] = {
    "circuit_vs_retry":       " banana",
    "saga_vs_2pc":            " yellow",
    "eventsourcing_vs_cache": " tomato",
    "producer_vs_pubsub":     " mountain",
    "observer_vs_adapter":    " kitchen",
}

P2_INDEX = 2  # The pattern-name token position (after "Pattern", ":").


def run_q1_control(
    model_name: str = "EleutherAI/pythia-160m",
    component: str = "resid_pre",
    max_pairs: int | None = None,
    output_path: str = "output_q1_control.json",
) -> Dict[str, Any]:
    """
    Run the Q1 position-vs-content control experiment and save results.

    For each prompt pair, replaces the clean pattern-name token at position 2
    with a semantically unrelated token (e.g. " banana") and measures how much
    patching this perturbed activation recovers the clean logit difference.
    A drop vs. the original Q1 result confirms content-specificity.

    Args:
        model_name:  HuggingFace model ID.
        component:   Residual stream component to patch.
        max_pairs:   Limit dataset size (None = all).
        output_path: Destination for JSON results.

    Returns:
        Dict with per-pair control effects and summary statistics.
    """
    print(f"\nQ1 Control — random-token patching at P2")
    print(f"  Model:     {model_name}")
    print(f"  Component: {component}")

    cfg = LLMConfig(
        provider="hf_local",
        model=model_name,
        temperature=0.0,
        max_tokens=1,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    model = client._model
    n_layers = client.n_layers
    print(f"  Layers:    {n_layers}   d_model: {client.d_model}")

    # Verify each control token is a single token on this tokenizer
    control_ids: Dict[str, int] = {}
    for pair_id, ctrl in CONTROL_TOKENS.items():
        ids = model.to_tokens(ctrl, prepend_bos=False)[0]
        if ids.shape[0] != 1:
            raise RuntimeError(
                f"Control token {ctrl!r} for {pair_id} tokenizes to "
                f"{ids.shape[0]} tokens; pick a single-token replacement."
            )
        control_ids[pair_id] = int(ids[0].item())
        print(f"  control[{pair_id}] = {ctrl!r} → id={control_ids[pair_id]}")

    # Build dataset (matches q1_activation_patching.py order so per-pair rows
    # align with the original results for direct comparison).
    dataset: List[Dict] = []
    for pair in PATTERN_PAIRS:
        for problem in pair["problems"]:
            dataset.append({
                "pair_id": pair["pair_id"],
                "clean_prompt": build_prompt(pair["clean_desc"], problem),
                "corrupted_prompt": build_prompt(pair["corrupted_desc"], problem),
                "positive_token_str": pair["clean_token"],
                "negative_token_str": pair["corrupted_token"],
                "clean_name": pair["clean_name"],
                "corrupted_name": pair["corrupted_name"],
                "problem": problem,
                "control_token_str": CONTROL_TOKENS[pair["pair_id"]],
                "control_token_id":  control_ids[pair["pair_id"]],
            })

    if max_pairs is not None:
        dataset = dataset[:max_pairs]

    print(f"  Pairs:     {len(dataset)}")
    print()

    hook_names = [f"blocks.{l}.hook_{component}" for l in range(n_layers)]
    pair_results: List[Dict] = []
    all_effects: List[torch.Tensor] = []
    t_start = time.time()

    for i, item in enumerate(dataset):
        pos_tok = client.get_token_id(item["positive_token_str"])
        neg_tok = client.get_token_id(item["negative_token_str"])

        clean_tokens = model.to_tokens(item["clean_prompt"])
        corrupted_tokens = model.to_tokens(item["corrupted_prompt"])
        clean_str = model.to_str_tokens(clean_tokens[0])

        # The pattern-name token is the first token after "Pattern" and ":",
        # i.e. position P2_INDEX. For multi-token names (e.g. " Saga" →
        # [" S", "aga"]), this is the FIRST piece of the name — which is
        # exactly what the original Q1 experiment used as positive_token,
        # so the comparison stays aligned. (Sanity-check below.)
        swap_index = P2_INDEX
        p2_tok = clean_str[swap_index]
        if not p2_tok.startswith(" "):
            print(f"         WARNING: P{swap_index} token {p2_tok!r} is not "
                  f"space-prefixed; layout may differ from expected.")

        control_tokens = clean_tokens.clone()
        control_tokens[0, swap_index] = item["control_token_id"]

        clean_len = clean_tokens.shape[1]
        corr_len = corrupted_tokens.shape[1]
        max_patch_pos = min(clean_len, corr_len)

        print(f"  [{i+1:2d}/{len(dataset)}] {item['pair_id']} "
              f"pos={item['positive_token_str']!r} ctrl={item['control_token_str']!r} "
              f"swap_idx={swap_index}")

        # --- 1. Reference: clean + corrupted forward passes ---------------
        with torch.no_grad():
            clean_logits = model(clean_tokens)
            corrupted_logits = model(corrupted_tokens)

        def _ld(logits: torch.Tensor) -> float:
            row = logits[0, -1, :]
            return (row[pos_tok] - row[neg_tok]).item()

        clean_ld = _ld(clean_logits)
        corrupted_ld = _ld(corrupted_logits)
        denominator = clean_ld - corrupted_ld

        # --- 2. Cache from CONTROL (perturbed clean) ---------------------
        with torch.no_grad():
            _, control_cache = model.run_with_cache(
                control_tokens, names_filter=hook_names
            )

        # --- 3. Patch (L, P) from control_cache into corrupted ---------
        effect = torch.zeros(n_layers, corr_len)
        for layer_idx, hook_name in enumerate(hook_names):
            ctrl_act = control_cache[hook_name]  # [1, ctrl_seq, d_model]
            for pos in range(max_patch_pos):
                def make_hook(act, p):
                    """Return a hook that splices position p from the control cache into the corrupted stream."""
                    def patch_hook(activation: torch.Tensor, hook: Any):
                        """Replace position p with the control (perturbed-clean) activation."""
                        activation = activation.clone()
                        activation[:, p, :] = act[:, p, :]
                        return activation
                    return patch_hook

                with torch.no_grad():
                    patched_logits = model.run_with_hooks(
                        corrupted_tokens,
                        fwd_hooks=[(hook_name, make_hook(ctrl_act, pos))],
                    )
                patched_ld = (patched_logits[0, -1, pos_tok].item()
                              - patched_logits[0, -1, neg_tok].item())

                if abs(denominator) > 1e-8:
                    effect[layer_idx, pos] = (patched_ld - corrupted_ld) / denominator

        all_effects.append(effect)

        peak_layer = int((effect.argmax() // effect.shape[1]).item())
        peak_pos = int((effect.argmax() % effect.shape[1]).item())
        # The reference cell for the falsification test — same position
        # we swapped in the clean cache.
        l0_p2 = float(effect[0, swap_index].item())

        pair_results.append({
            "pair_id":             item["pair_id"],
            "problem":             item["problem"],
            "control_token_str":   item["control_token_str"],
            "control_token_id":    item["control_token_id"],
            "swap_index":          swap_index,
            "clean_logit_diff":    round(clean_ld, 4),
            "corrupted_logit_diff": round(corrupted_ld, 4),
            "max_effect":          round(float(effect.max()), 4),
            "peak_layer":          peak_layer,
            "peak_position":       peak_pos,
            "l0_p2_effect":        round(l0_p2, 4),
            "clean_tokens":        clean_str,
            "corrupted_tokens":    model.to_str_tokens(corrupted_tokens[0]),
            "control_tokens":      model.to_str_tokens(control_tokens[0]),
            "effect_matrix":       effect.tolist(),
        })

        elapsed = time.time() - t_start
        eta = (elapsed / (i + 1)) * (len(dataset) - i - 1)
        print(f"         clean_ld={clean_ld:+.3f}  corr_ld={corrupted_ld:+.3f}  "
              f"L0P2_effect={l0_p2:+.3f}  max={float(effect.max()):+.3f}  "
              f"peak=L{peak_layer}P{peak_pos}  ETA {eta:.0f}s")

    # ------------------------------------------------------------------ #
    # Aggregate
    # ------------------------------------------------------------------ #
    min_seq = min(e.shape[1] for e in all_effects)
    avg_effect = torch.zeros(n_layers, min_seq)
    for e in all_effects:
        avg_effect += e[:, :min_seq]
    avg_effect /= len(all_effects)

    layer_max = avg_effect.max(dim=1).values.tolist()
    peak_layer = int(avg_effect.max(dim=1).values.argmax().item())
    peak_pos = int(avg_effect[peak_layer].argmax().item())

    # Per-pair L0/P2 effects (each pair may have its own swap_index, but
    # within a pair the swap_index is fixed and equals P2_INDEX=2 for the
    # tokenization used in the original Q1 experiment).
    per_pair_l0p2 = [p["l0_p2_effect"] for p in pair_results]
    per_pair_l0p2_t = torch.tensor(per_pair_l0p2)
    l0p2_mean = float(per_pair_l0p2_t.mean().item())

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s")
    print(f"Avg L0/P2 (control)    : {l0p2_mean:.4f}")
    print(f"Per-pair L0/P2 spread  : "
          f"min={per_pair_l0p2_t.min().item():+.3f}  "
          f"mean={per_pair_l0p2_t.mean().item():+.3f}  "
          f"max={per_pair_l0p2_t.max().item():+.3f}  "
          f"std={per_pair_l0p2_t.std().item():.3f}")
    print(f"Peak effect (control)  : layer {peak_layer}, position {peak_pos} "
          f"({avg_effect[peak_layer, peak_pos]:.4f})")
    print(f"Layer-max profile      : {[round(v, 3) for v in layer_max]}")

    ref_tokens = pair_results[0]["corrupted_tokens"][:min_seq]

    output = {
        "experiment": "Q1_activation_patching_control",
        "model": model_name,
        "n_layers": n_layers,
        "d_model": client.d_model,
        "component": component,
        "n_pairs": len(dataset),
        "runtime_seconds": round(total_time, 1),
        "control_token_mapping": CONTROL_TOKENS,
        "p2_index_unbos": P2_INDEX,
        "avg_patching_effect": avg_effect.tolist(),
        "peak_layer": peak_layer,
        "peak_position": peak_pos,
        "layer_max_profile": [round(v, 4) for v in layer_max],
        "l0_p2_mean": round(l0p2_mean, 4),
        "l0_p2_per_pair": per_pair_l0p2,
        "ref_tokens": ref_tokens,
        "pair_results": pair_results,
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}")

    # Plain-English headline for terminal/log readers
    if l0p2_mean <= 0.20:
        verdict = "CONFIRMED — control L0/P2 effect ≤ 0.20; original finding is content-specific."
    elif l0p2_mean <= 0.50:
        verdict = "PARTIAL — control effect in (0.20, 0.50]; partial position-specificity."
    else:
        verdict = "FALSIFIED — control L0/P2 effect > 0.50; effect is position-specific, not content-specific."
    print(f"\n{verdict}")
    return output


def main():
    """CLI entry point: parse arguments and invoke run_q1_control()."""
    ap = argparse.ArgumentParser(description="Q1 control: random-token patching at P2")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--component", default="resid_pre",
                    choices=["resid_pre", "resid_post", "attn_out", "mlp_out"])
    ap.add_argument("--pairs", type=int, default=None,
                    help="Limit to first N pairs (default: all 20)")
    ap.add_argument("--output", default="output_q1_control.json")
    args = ap.parse_args()

    run_q1_control(
        model_name=args.model,
        component=args.component,
        max_pairs=args.pairs,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
