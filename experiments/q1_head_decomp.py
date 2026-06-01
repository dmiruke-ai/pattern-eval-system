"""
Q1 Head Decomposition — which L1 attention head carries multi-token
disambiguation for the Producer-Consumer pair?

Context (from Q1_FINDINGS.md):
  Most pairs have their causal peak at L0/P2 (the pattern-name embedding).
  The Producer-Consumer vs. Publish-Subscribe pair is the exception: its
  peak shifts to L1 at the last position, with avg max effect 0.937. The
  hypothesis is that " Pro" (Producer) and " Publ" (Publish-Subscribe)
  tokenize as ambiguous prefixes that need one attention layer to resolve.

This script decomposes that L1 effect by attention head. For each of the
n_heads heads at L1, patch only that head's z-output (per-head residual
contribution) from the clean run into the corrupted run, then measure
recovery.

Hook: blocks.1.attn.hook_z — shape [batch, seq, n_heads, d_head]

Two patching modes are run per head:
  - last-position only  (where the original L1 peak appeared)
  - all positions       (cumulative head contribution across the sequence)

If a small subset of heads (1-3) accounts for most of the recovery, those
are the disambiguation heads. If the effect is diffuse across all 12 heads,
the disambiguation is distributed.

Usage:
    python experiments/q1_head_decomp.py
    python experiments/q1_head_decomp.py --layer 1 --pair producer_vs_pubsub

Saves: output_q1_head_decomp.json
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


def run_head_decomp(
    pair_id: str = "producer_vs_pubsub",
    layer: int = 1,
    model_name: str = "EleutherAI/pythia-160m",
    output_path: str = "output_q1_head_decomp.json",
) -> Dict[str, Any]:
    """
    Decompose the L1 patching effect by attention head for a single pattern pair.

    Patches each head's z-output individually (last position, then all positions)
    to identify which heads carry the causal signal found at L1 in the Q1 main result.

    Args:
        pair_id:     Pattern pair to analyse (must be in PATTERN_PAIRS).
        layer:       Layer index to decompose (default 1 based on Q1 findings).
        model_name:  HuggingFace model ID.
        output_path: Destination for JSON results.

    Returns:
        Dict with per-head and averaged patching effects at last-pos and all-pos.
    """
    print(f"\nQ1 Head Decomposition")
    print(f"  Model:     {model_name}")
    print(f"  Layer:     {layer}")
    print(f"  Pair:      {pair_id}")

    target_pair = next((p for p in PATTERN_PAIRS if p["pair_id"] == pair_id), None)
    if target_pair is None:
        raise ValueError(f"unknown pair_id {pair_id!r}; available: "
                         f"{[p['pair_id'] for p in PATTERN_PAIRS]}")

    cfg = LLMConfig(
        provider="hf_local",
        model=model_name,
        temperature=0.0,
        max_tokens=1,
        use_cache=False,
    )
    client = HFLocalClient(cfg)
    model = client._model
    n_heads = model.cfg.n_heads
    d_head = model.cfg.d_head
    hook_name = f"blocks.{layer}.attn.hook_z"
    print(f"  n_heads:   {n_heads}   d_head: {d_head}")
    print(f"  hook:      {hook_name}")
    print()

    pos_tok = client.get_token_id(target_pair["clean_token"])
    neg_tok = client.get_token_id(target_pair["corrupted_token"])

    # Per-problem results, then averaged
    per_problem: List[Dict] = []
    t_start = time.time()

    # head_effects[mode][head_idx] accumulated across problems
    head_effects_last: List[List[float]] = []  # [problem][head] effect at last pos
    head_effects_all:  List[List[float]] = []  # [problem][head] effect across all pos

    for prob_idx, problem in enumerate(target_pair["problems"]):
        clean_prompt = build_prompt(target_pair["clean_desc"], problem)
        corrupted_prompt = build_prompt(target_pair["corrupted_desc"], problem)

        clean_tokens = model.to_tokens(clean_prompt)
        corrupted_tokens = model.to_tokens(corrupted_prompt)
        seq_len = min(clean_tokens.shape[1], corrupted_tokens.shape[1])

        with torch.no_grad():
            clean_logits, clean_cache = model.run_with_cache(
                clean_tokens, names_filter=[hook_name]
            )
            corrupted_logits = model(corrupted_tokens)

        def _ld(logits: torch.Tensor) -> float:
            row = logits[0, -1, :]
            return (row[pos_tok] - row[neg_tok]).item()

        clean_ld = _ld(clean_logits)
        corrupted_ld = _ld(corrupted_logits)
        denom = clean_ld - corrupted_ld

        clean_z = clean_cache[hook_name]  # [1, clean_seq, n_heads, d_head]

        print(f"  [{prob_idx+1}/{len(target_pair['problems'])}] {problem[:50]}")
        print(f"         clean_ld={clean_ld:+.3f}  corr_ld={corrupted_ld:+.3f}  denom={denom:+.3f}")

        eff_last = [0.0] * n_heads
        eff_all = [0.0] * n_heads

        for h in range(n_heads):
            # Mode A: patch head h at last position only
            def make_hook_last(act: torch.Tensor, head_idx: int):
                """Return a hook that splices head head_idx at the last position."""
                def patch_hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
                    """Replace the last-position z-output of a single head with the clean value."""
                    activation = activation.clone()
                    activation[:, -1, head_idx, :] = act[:, -1, head_idx, :]
                    return activation
                return patch_hook

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupted_tokens,
                    fwd_hooks=[(hook_name, make_hook_last(clean_z, h))],
                )
            patched_ld = (patched_logits[0, -1, pos_tok].item()
                          - patched_logits[0, -1, neg_tok].item())
            if abs(denom) > 1e-8:
                eff_last[h] = (patched_ld - corrupted_ld) / denom

            # Mode B: patch head h at all positions (up to min seq_len)
            def make_hook_all(act: torch.Tensor, head_idx: int, max_pos: int):
                """Return a hook that splices head head_idx across all positions 0..max_pos."""
                def patch_hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
                    """Replace z-output of a single head at all aligned positions."""
                    activation = activation.clone()
                    activation[:, :max_pos, head_idx, :] = act[:, :max_pos, head_idx, :]
                    return activation
                return patch_hook

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupted_tokens,
                    fwd_hooks=[(hook_name, make_hook_all(clean_z, h, seq_len))],
                )
            patched_ld = (patched_logits[0, -1, pos_tok].item()
                          - patched_logits[0, -1, neg_tok].item())
            if abs(denom) > 1e-8:
                eff_all[h] = (patched_ld - corrupted_ld) / denom

        # Sanity check: patch ALL heads at last position — should
        # approximately match the per-pair L1 last-position effect.
        def make_hook_all_heads_last(act: torch.Tensor):
            """Return a sanity-check hook that patches ALL heads at the last position."""
            def patch_hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
                """Replace z-outputs of every head at the last position (sanity check)."""
                activation = activation.clone()
                activation[:, -1, :, :] = act[:, -1, :, :]
                return activation
            return patch_hook

        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, make_hook_all_heads_last(clean_z))],
            )
        all_heads_last = (patched_logits[0, -1, pos_tok].item()
                          - patched_logits[0, -1, neg_tok].item())
        all_heads_last_eff = ((all_heads_last - corrupted_ld) / denom
                              if abs(denom) > 1e-8 else 0.0)

        per_problem.append({
            "problem": problem,
            "clean_logit_diff":     round(clean_ld, 4),
            "corrupted_logit_diff": round(corrupted_ld, 4),
            "all_heads_last_pos_effect": round(all_heads_last_eff, 4),
            "head_effects_last_pos":  [round(v, 4) for v in eff_last],
            "head_effects_all_pos":   [round(v, 4) for v in eff_all],
        })
        head_effects_last.append(eff_last)
        head_effects_all.append(eff_all)

        # Print top-3 heads by last-pos effect
        ranked = sorted(range(n_heads), key=lambda h: -eff_last[h])[:3]
        print(f"         top heads (last-pos): "
              + ", ".join(f"H{h}={eff_last[h]:+.3f}" for h in ranked))
        print(f"         all-heads@last-pos sanity check: {all_heads_last_eff:+.3f}")

    # ------------------------------------------------------------------ #
    # Aggregate per head across problems
    # ------------------------------------------------------------------ #
    last_mean = [sum(p[h] for p in head_effects_last) / len(head_effects_last)
                 for h in range(n_heads)]
    all_mean  = [sum(p[h] for p in head_effects_all)  / len(head_effects_all)
                 for h in range(n_heads)]
    all_heads_last_mean = sum(p["all_heads_last_pos_effect"]
                              for p in per_problem) / len(per_problem)

    ranked_last = sorted(range(n_heads), key=lambda h: -last_mean[h])
    top_head = ranked_last[0]
    top_head_share = last_mean[top_head] / all_heads_last_mean if all_heads_last_mean > 1e-8 else 0.0

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s")
    print(f"\nPer-head mean effect at L{layer} (last position), n_problems={len(per_problem)}:")
    for h in ranked_last:
        bar = "█" * max(0, int(round(last_mean[h] * 30)))
        print(f"  H{h:2d}  {last_mean[h]:+.3f}  {bar}")
    print(f"\nAll-heads@last-pos mean effect: {all_heads_last_mean:+.3f}")
    print(f"Top head (H{top_head}) carries {top_head_share*100:.1f}% of the all-heads effect")

    output = {
        "experiment": "Q1_head_decomposition",
        "model": model_name,
        "layer": layer,
        "n_heads": n_heads,
        "d_head": d_head,
        "pair_id": pair_id,
        "hook": hook_name,
        "n_problems": len(per_problem),
        "runtime_seconds": round(total_time, 1),
        "head_effects_last_pos_mean": [round(v, 4) for v in last_mean],
        "head_effects_all_pos_mean":  [round(v, 4) for v in all_mean],
        "all_heads_last_pos_mean":    round(all_heads_last_mean, 4),
        "top_head":            top_head,
        "top_head_share":      round(top_head_share, 4),
        "ranked_heads":        ranked_last,
        "per_problem":         per_problem,
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {output_path}")
    return output


def main():
    """CLI entry point: parse arguments and invoke run_head_decomp()."""
    ap = argparse.ArgumentParser(description="Q1 head decomposition")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--pair", default="producer_vs_pubsub")
    ap.add_argument("--output", default="output_q1_head_decomp.json")
    args = ap.parse_args()

    run_head_decomp(
        pair_id=args.pair,
        layer=args.layer,
        model_name=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
